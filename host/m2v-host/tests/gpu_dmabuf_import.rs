//! Zero-copy dma-buf import: memfd -> udmabuf -> VkImportMemoryFdInfoKHR.
//! This is the no-kernel-change path for drivers like Borealis that cannot
//! import raw host pointers. Skips unless M2V_GPU=1 and /dev/udmabuf exists.

use std::time::{Duration, Instant};

use metal2vk::{Device, Error};

mod common;

/// _IOW('u', 0x42, struct udmabuf_create): dir=1, size=24, type=0x75, nr=0x42.
const UDMABUF_CREATE: libc::c_ulong = 0x4018_7542;
const UDMABUF_DEV: &std::ffi::CStr = c"/dev/udmabuf";

#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

/// A memfd whose pages are exported both as a MAP_SHARED mapping and as a
/// dma-buf fd. Both alias the same physical pages.
struct ExportedPages {
    memfd: i32,
    map: *mut u8,
    dmabuf: i32,
    size: usize,
}

impl ExportedPages {
    /// None when /dev/udmabuf or memfd sealing is unavailable.
    fn new(size: usize) -> Option<Self> {
        unsafe {
            let memfd = libc::memfd_create(c"w94import".as_ptr(), libc::MFD_ALLOW_SEALING);
            if memfd < 0 {
                return None;
            }
            if libc::ftruncate(memfd, size as libc::off_t) != 0 {
                libc::close(memfd);
                return None;
            }
            let map = libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                memfd,
                0,
            );
            if map == libc::MAP_FAILED {
                libc::close(memfd);
                return None;
            }
            // udmabuf insists the memfd cannot shrink: F_SEAL_SHRINK.
            if libc::fcntl(memfd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) < 0 {
                libc::munmap(map, size);
                libc::close(memfd);
                return None;
            }
            let ud = libc::open(UDMABUF_DEV.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            if ud < 0 {
                libc::munmap(map, size);
                libc::close(memfd);
                return None;
            }
            let mut create = UdmabufCreate {
                memfd: memfd as u32,
                flags: 0,
                offset: 0,
                size: size as u64,
            };
            let dmabuf = libc::ioctl(ud, UDMABUF_CREATE, &mut create);
            libc::close(ud);
            if dmabuf < 0 {
                libc::munmap(map, size);
                libc::close(memfd);
                return None;
            }
            Some(ExportedPages {
                memfd,
                map: map.cast(),
                dmabuf,
                size,
            })
        }
    }
}

impl Drop for ExportedPages {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.map.cast(), self.size);
            libc::close(self.dmabuf);
            libc::close(self.memfd);
        }
    }
}

/// Copy `src` into `dst` on the GPU and wait for completion.
fn gpu_copy(
    device: &std::sync::Arc<Device>,
    src: &std::sync::Arc<metal2vk::Buffer>,
    dst: &std::sync::Arc<metal2vk::Buffer>,
    size: u64,
) {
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
fn dmabuf_import_aliases_exporter_pages() {
    if !common::gpu_enabled() {
        eprintln!("SKIP gpu tests (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("Vulkan device");
    if !device.can_import_dmabuf() {
        eprintln!("SKIP: {} cannot import dma-bufs", device.name());
        return;
    }
    let size = 1 << 20;
    let Some(pages) = ExportedPages::new(size) else {
        eprintln!("SKIP: no /dev/udmabuf (or memfd sealing)");
        return;
    };
    unsafe {
        for i in 0..size {
            *pages.map.add(i) = (i % 251) as u8;
        }
    }

    eprintln!("marker: import start");
    let imported = match device.import_dmabuf(pages.dmabuf, size) {
        Ok(b) => b,
        Err(Error::Unsupported(m)) => {
            eprintln!("SKIP: import refused: {m}");
            return;
        }
        Err(e) => panic!("import_dmabuf: {e}"),
    };
    eprintln!("marker: import ok, contents={:p}", imported.contents());

    // Host aliasing: contents() sees the exporter's bytes, and writes through
    // contents() are visible through the memfd mapping. Same pages, no copy.
    let via_vk = unsafe { std::slice::from_raw_parts(imported.contents(), size) };
    let via_memfd = unsafe { std::slice::from_raw_parts(pages.map, size) };
    assert_eq!(via_vk, via_memfd);
    eprintln!("marker: host read ok");
    unsafe {
        *imported.contents().add(size - 1) = 0x5d;
        assert_eq!(*pages.map.add(size - 1), 0x5d);
    }
    eprintln!("marker: host write ok");

    // GPU sees the same bytes.
    let dst = device.create_buffer(size).expect("dst");
    gpu_copy(&device, &imported, &dst, size as u64);
    let readback = unsafe { std::slice::from_raw_parts(dst.contents(), size) };
    assert_eq!(readback, via_memfd, "GPU read different bytes than memfd held");
    eprintln!("marker: gpu copy ok");

    // The caller's fd and mapping are untouched by release.
    drop(imported);
    unsafe {
        assert_eq!(*pages.map.add(size - 1), 0x5d);
    }
}

#[test]
fn dmabuf_import_vs_copy_latency() {
    if !common::gpu_enabled() {
        eprintln!("SKIP gpu tests (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("Vulkan device");
    if !device.can_import_dmabuf() {
        eprintln!("SKIP: {} cannot import dma-bufs", device.name());
        return;
    }
    let size = 256 << 20;
    let Some(pages) = ExportedPages::new(size) else {
        eprintln!("SKIP: no /dev/udmabuf (or memfd sealing)");
        return;
    };
    unsafe {
        pages.map.write_bytes(0x5a, size);
    }

    let t0 = Instant::now();
    let copied = device.create_buffer(size).expect("copied buffer");
    unsafe {
        std::ptr::copy_nonoverlapping(pages.map, copied.contents(), size);
    }
    let copy_us = t0.elapsed().as_micros();

    match device.import_dmabuf(pages.dmabuf, size) {
        Ok(imported) => {
            let import_us = t0.elapsed().as_micros() - copy_us;
            eprintln!(
                "dmabuf import: {import_us}us vs alloc+memcpy: {copy_us}us for {size} bytes on {}",
                device.name()
            );
            let (a, b) = (
                unsafe { std::slice::from_raw_parts(imported.contents(), size) },
                unsafe { std::slice::from_raw_parts(copied.contents(), size) },
            );
            assert_eq!(a, b, "import and copy disagree");
        }
        Err(Error::Unsupported(m)) => {
            eprintln!("SKIP timing: {} import refused: {m}", device.name());
        }
        Err(e) => panic!("import_dmabuf: {e}"),
    }
}
