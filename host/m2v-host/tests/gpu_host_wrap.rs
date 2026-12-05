//! Zero-copy host-pointer wrapping (VK_EXT_external_memory_host) vs the
//! allocate+memcpy fallback. Skips unless M2V_GPU=1 on a GPU host; on a
//! driver without the extension the wrap tests assert the UNSUPPORTED path
//! and the fallback test still runs.

use std::alloc::{alloc, dealloc, Layout};
use std::sync::Arc;
use std::time::{Duration, Instant};

use metal2vk::{Device, Error};

mod common;

struct HostPages {
    ptr: *mut u8,
    layout: Layout,
}

impl HostPages {
    fn new(size: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(size, align).expect("layout");
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null());
        unsafe { ptr.write_bytes(0, size) };
        HostPages { ptr, layout }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

unsafe impl Send for HostPages {}
unsafe impl Sync for HostPages {}

/// Copy `src` into `dst` on the GPU and wait for completion.
fn gpu_copy(device: &Arc<Device>, src: &Arc<metal2vk::Buffer>, dst: &Arc<metal2vk::Buffer>, size: u64) {
    let queue = device.create_queue().expect("queue");
    let cb = queue.new_command_buffer().expect("cmdbuf");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.copy(src, 0, dst, 0, size).expect("copy");
        enc.end().expect("encoder end");
    }
    cb.end().expect("cmdbuf end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(10));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
}

#[test]
fn wrap_host_exposes_caller_pages_to_gpu() {
    if !common::gpu_enabled() {
        eprintln!("SKIP gpu tests (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("Vulkan device");
    let align = device.host_ptr_alignment();
    if align == 0 {
        eprintln!("SKIP: {} has no VK_EXT_external_memory_host", device.name());
        return;
    }
    let size = 1 << 20; // 1 MiB
    let pages = HostPages::new(size, align as usize);
    unsafe {
        for i in 0..size {
            *pages.ptr.add(i) = (i % 251) as u8;
        }
    }

    let wrapped = match device.wrap_host_buffer(pages.ptr, size) {
        Ok(b) => b,
        Err(Error::Unsupported(m)) => {
            eprintln!("SKIP: import refused: {m}");
            return;
        }
        Err(e) => panic!("wrap_host_buffer: {e}"),
    };

    // Zero copy: the buffer IS the caller's pages.
    assert_eq!(wrapped.contents(), pages.ptr);
    assert_eq!(wrapped.len(), size);

    // Resolves through the shim VA map like an allocated buffer.
    let va = wrapped.gpu_address();
    let (owner, off) = device.resolve(va).expect("va resolves");
    assert_eq!(off, 0);
    assert!(Arc::ptr_eq(&owner, &wrapped));

    // The GPU sees the caller's bytes: copy wrapped -> allocated, read back.
    let dst = device.create_buffer(size).expect("dst");
    gpu_copy(&device, &wrapped, &dst, size as u64);
    let readback = unsafe { std::slice::from_raw_parts(dst.contents(), size) };
    let original = unsafe { std::slice::from_raw_parts(pages.ptr, size) };
    assert_eq!(readback, original, "GPU read different bytes than host wrote");

    // Caller still owns the pages after the buffer is released.
    drop(wrapped);
    unsafe {
        assert_eq!(*pages.ptr, 0);
        assert_eq!(*pages.ptr.add(size - 1), ((size - 1) % 251) as u8);
    }
}

#[test]
fn wrap_host_rejects_unusable_pointers() {
    if !common::gpu_enabled() {
        eprintln!("SKIP gpu tests (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("Vulkan device");
    let pages = HostPages::new(1 << 20, 0x10000);

    // Unaligned pointer: UNSUPPORTED on a driver with the extension (misses
    // minImportedHostPointerAlignment) and UNSUPPORTED without it too — the
    // caller falls back either way.
    match device.wrap_host_buffer(unsafe { pages.ptr.add(1) }, 1 << 20) {
        Err(Error::Unsupported(_)) => {}
        Err(e) => panic!("misaligned wrap: unexpected error {e}"),
        Ok(_) => panic!("misaligned wrap must not succeed"),
    }
    assert!(matches!(
        device.wrap_host_buffer(std::ptr::null_mut(), 1 << 20),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        device.wrap_host_buffer(pages.ptr, 0),
        Err(Error::Invalid(_))
    ));

    // A region smaller than minImportedHostPointerAlignment can never meet
    // VUID-01745's allocation-size multiple: the caller must see
    // UNSUPPORTED, not a raw Vulkan error.
    match device.wrap_host_buffer(pages.ptr, 128) {
        Err(Error::Unsupported(_)) => {}
        Err(e) => panic!("sub-alignment wrap: unexpected error {e}"),
        Ok(_) => panic!("sub-alignment wrap must not succeed"),
    }
}

#[test]
fn wrap_vs_copy_fallback_latency() {
    if !common::gpu_enabled() {
        eprintln!("SKIP gpu tests (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("Vulkan device");
    let align = device.host_ptr_alignment().max(0x10000) as usize;
    let size = 256 << 20; // 256 MiB, the weight-load shape fm_wrap hits
    let pages = HostPages::new(size, align);
    unsafe {
        pages.ptr.write_bytes(0x5a, size);
    }

    // Fallback path: allocate a device buffer and memcpy the pages in.
    let t0 = Instant::now();
    let copied = device.create_buffer(size).expect("copied buffer");
    unsafe {
        std::ptr::copy_nonoverlapping(pages.ptr, copied.contents(), size);
    }
    let copy_us = t0.elapsed().as_micros();

    match device.wrap_host_buffer(pages.ptr, size) {
        Ok(wrapped) => {
            let wrap_us = t0.elapsed().as_micros() - copy_us;
            eprintln!(
                "zero-copy wrap: {wrap_us}us vs alloc+memcpy: {copy_us}us for {size} bytes on {}",
                device.name()
            );
            assert_eq!(wrapped.contents(), pages.ptr);
            // Both paths must deliver identical bytes to the GPU.
            let (dst_wrap, dst_copy) = (
                device.create_buffer(size).expect("dst_wrap"),
                device.create_buffer(size).expect("dst_copy"),
            );
            gpu_copy(&device, &wrapped, &dst_wrap, size as u64);
            gpu_copy(&device, &copied, &dst_copy, size as u64);
            let a = unsafe { std::slice::from_raw_parts(dst_wrap.contents(), size) };
            let b = unsafe { std::slice::from_raw_parts(dst_copy.contents(), size) };
            assert_eq!(a, b, "zero-copy and fallback disagree");
        }
        Err(Error::Unsupported(m)) => {
            eprintln!("SKIP timing: {} cannot import host memory: {m}", device.name());
        }
        Err(e) => panic!("wrap_host_buffer: {e}"),
    }
}
