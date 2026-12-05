use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::Arc;

use ash::vk;

use crate::{DeviceInner, Error, Result};

/// A host-visible, persistently mapped storage/transfer buffer.
///
/// `gpu_address` is a VA in the shim-owned address space: 16 KiB aligned, unique,
/// never reused while the buffer lives (Metal contract: address + offset stays
/// inside one buffer). It is NOT the raw Vulkan device address; use
/// [`crate::Device::resolve`] to map it back to (VkBuffer, offset) at dispatch time.
pub struct Buffer {
    pub(crate) inner: BufferInner,
}

impl std::ops::Deref for Buffer {
    type Target = BufferInner;
    fn deref(&self) -> &BufferInner {
        &self.inner
    }
}

impl std::ops::DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut BufferInner {
        &mut self.inner
    }
}

#[doc(hidden)]
pub struct BufferInner {
    /// Weak: buffers must not keep the device alive past vkDestroyDevice.
    pub(crate) device: std::sync::Weak<DeviceInner>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
    pub(crate) va: u64,
    /// When `ptr` is a shim-created mmap (dma-buf imports), its length; 0 when
    /// `ptr` belongs to Vulkan (map_memory) or the caller (host wraps).
    pub(crate) map_len: usize,
    /// Dedicated allocations only: wraps/imports own foreign pages and must
    /// never re-enter the pool as a plain buffer.
    pub(crate) poolable: bool,
}

/// A released dedicated buffer's Vulkan objects, kept for exact-size reuse:
/// create_buffer + allocate_memory + map cost ~14us (4KiB) to ~1ms (16MiB) on
/// Borealis, while a pool hit is a hash pop.
pub(crate) struct PooledBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub va: u64,
    seq: u64,
}

unsafe impl Send for PooledBuffer {}

pub(crate) enum GiveResult {
    /// Entry stored, nothing evicted.
    Stored,
    /// Pool declined the entry; the caller destroys it as usual.
    Rejected,
    /// Entry stored by evicting the oldest pooled entry, returned here for
    /// the caller to destroy (each entry is a live VkDeviceMemory and counts
    /// against maxMemoryAllocationCount).
    Evicted(PooledBuffer),
}

pub(crate) struct BufferPool {
    by_size: std::collections::HashMap<u64, Vec<PooledBuffer>>,
    bytes: u64,
    entries: u64,
    next_seq: u64,
    /// Derived from the device's maxMemoryAllocationCount at open.
    max_entries: u64,
}

impl BufferPool {
    /// Bounds pooled memory: per-size depth and total bytes.
    const MAX_PER_SIZE: usize = 64;
    const MAX_BYTES: u64 = 256 * 1024 * 1024;

    pub(crate) fn new(max_entries: u64) -> Self {
        BufferPool {
            by_size: std::collections::HashMap::new(),
            bytes: 0,
            entries: 0,
            next_seq: 0,
            max_entries,
        }
    }

    fn take(&mut self, size: u64) -> Option<PooledBuffer> {
        let bucket = self.by_size.get_mut(&size)?;
        let p = bucket.pop();
        if bucket.is_empty() {
            self.by_size.remove(&size);
        }
        let p = p?;
        self.bytes -= size;
        self.entries -= 1;
        Some(p)
    }

    /// Remove the globally oldest pooled entry (smallest seq) and return it
    /// for the caller to destroy.
    fn evict_oldest(&mut self) -> Option<PooledBuffer> {
        let mut oldest: Option<(u64, u64)> = None;
        for (size, bucket) in &self.by_size {
            for p in bucket {
                if oldest.is_none_or(|(_, q)| p.seq < q) {
                    oldest = Some((*size, p.seq));
                }
            }
        }
        let (size, seq) = oldest?;
        let bucket = self.by_size.get_mut(&size)?;
        let idx = bucket.iter().position(|p| p.seq == seq)?;
        let p = bucket.remove(idx);
        if bucket.is_empty() {
            self.by_size.remove(&size);
        }
        self.bytes -= size;
        self.entries -= 1;
        Some(p)
    }

    /// `size` is the entry's allocation size. Evicts the oldest entry when the
    /// entry cap (not the byte cap) is the only thing in the way.
    fn give(&mut self, size: u64, mut entry: PooledBuffer) -> GiveResult {
        if self.bytes + size > Self::MAX_BYTES
            || self.by_size.get(&size).is_some_and(|b| b.len() >= Self::MAX_PER_SIZE)
        {
            return GiveResult::Rejected;
        }
        let mut evicted = None;
        if self.entries >= self.max_entries {
            match self.evict_oldest() {
                Some(p) => evicted = Some(p),
                None => return GiveResult::Rejected,
            }
        }
        entry.seq = self.next_seq;
        self.next_seq += 1;
        self.by_size.entry(size).or_default().push(entry);
        self.bytes += size;
        self.entries += 1;
        match evicted {
            Some(p) => GiveResult::Evicted(p),
            None => GiveResult::Stored,
        }
    }

    /// Device teardown: hand every pooled object to the caller for destroy.
    pub(crate) fn drain(&mut self) -> impl Iterator<Item = PooledBuffer> + '_ {
        self.bytes = 0;
        self.entries = 0;
        self.by_size.values_mut().flat_map(|v| v.drain(..))
    }
}

unsafe impl Send for BufferInner {}
unsafe impl Sync for BufferInner {}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if self.map_len > 0 {
            unsafe {
                libc::munmap(self.ptr.cast(), self.map_len);
            }
        }
        let Some(device) = self.device.upgrade() else {
            return; // device already gone; Vulkan teardown frees everything
        };
        device.map.remove(self.va);
        if self.poolable && self.memory != vk::DeviceMemory::null() {
            let outcome = device.buffer_pool.lock().give(
                self.len as u64,
                PooledBuffer {
                    buffer: self.buffer,
                    memory: self.memory,
                    ptr: self.ptr,
                    va: self.va,
                    seq: 0,
                },
            );
            match outcome {
                GiveResult::Stored => return,
                GiveResult::Rejected => {}
                GiveResult::Evicted(old) => {
                    unsafe {
                        device.device.destroy_buffer(old.buffer, None);
                        device.device.free_memory(old.memory, None);
                    }
                    return;
                }
            }
        }
        unsafe {
            device.device.destroy_buffer(self.buffer, None);
            device.device.free_memory(self.memory, None);
        }
    }
}

impl Buffer {
    pub(crate) fn allocate(device: &Arc<DeviceInner>, size: usize) -> Result<Arc<Buffer>> {
        if size == 0 {
            return Err(Error::Invalid("zero-size buffer".into()));
        }
        if let Some(p) = device.buffer_pool.lock().take(size as u64) {
            let buffer = Arc::new(Buffer {
                inner: BufferInner {
                    device: Arc::downgrade(device),
                    buffer: p.buffer,
                    memory: p.memory,
                    ptr: p.ptr,
                    len: size,
                    va: p.va,
                    map_len: 0,
                    poolable: true,
                },
            });
            // The VA stays reserved while pooled; re-register the live weak.
            device.map.register(p.va, &buffer, size as u64);
            return Ok(buffer);
        }
        unsafe {
            let buffer = device.device.create_buffer(
                &vk::BufferCreateInfo {
                    size: size as u64,
                    // No SHADER_DEVICE_ADDRESS: the shim's gpu_address() is a
                    // virtual VA resolved by Device::resolve, and honeykrisp
                    // segfaults at dispatch on device-address buffers
                    // (G13C, found against m2v-run, 2026-10-09).
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::INDIRECT_BUFFER,
                    ..Default::default()
                },
                None,
            )?;
            let reqs = device.device.get_buffer_memory_requirements(buffer);
            let memory_type = device.find_host_memory_type(reqs)?;
            let memory = device.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: reqs.size,
                    memory_type_index: memory_type,
                    ..Default::default()
                },
                None,
            )?;
            device.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = device
                .device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;

            let va = device.map.reserve(size as u64);
            let buffer = Arc::new(Buffer {
                inner: BufferInner {
                    device: Arc::downgrade(device),
                    buffer,
                    memory,
                    ptr: ptr.cast(),
                    len: size,
                    va,
                    map_len: 0,
                    poolable: true,
                },
            });
            device.map.register(va, &buffer, size as u64);
            Ok(buffer)
        }
    }

    /// The host-side contract a caller's pages must satisfy before Vulkan sees
    /// them: non-null, non-zero, aligned to minImportedHostPointerAlignment.
    fn check_host_ptr(has_ext: bool, min_alignment: u64, ptr: *mut u8, size: usize) -> Result<()> {
        if ptr.is_null() || size == 0 {
            return Err(Error::Invalid(
                "wrap needs a non-null pointer and a non-zero size".into(),
            ));
        }
        if !has_ext {
            return Err(Error::Unsupported("VK_EXT_external_memory_host not available".into()));
        }
        if (ptr as usize) % min_alignment.max(1) as usize != 0 {
            return Err(Error::Unsupported(format!(
                "host pointer {ptr:p} misses the required {min_alignment}-byte alignment"
            )));
        }
        Ok(())
    }

    /// Zero-copy wrap of a caller-owned host allocation
    /// (VK_EXT_external_memory_host). The caller owns the pages: they must
    /// stay mapped for `size` bytes for the buffer's life, and freeing the
    /// imported VkDeviceMemory detaches them, never frees them.
    pub(crate) fn wrap_host(
        device: &Arc<DeviceInner>,
        ptr: *mut u8,
        size: usize,
    ) -> Result<Arc<Buffer>> {
        Self::check_host_ptr(
            device.external_memory_host.is_some(),
            device.min_host_ptr_alignment,
            ptr,
            size,
        )?;
        unsafe {
            let host_ext = device.external_memory_host.as_ref().unwrap();
            let mut external = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let buffer = device.device.create_buffer(
                &vk::BufferCreateInfo {
                    p_next: &mut external as *mut _ as *const std::ffi::c_void,
                    size: size as u64,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::INDIRECT_BUFFER,
                    ..Default::default()
                },
                None,
            )?;
            // From here on, destroy `buffer` before returning an error.
            let mut reqs = device.device.get_buffer_memory_requirements(buffer);
            // VUID-vkAllocateMemory-pNext-01745: the imported range is rounded
            // to a multiple of minImportedHostPointerAlignment, and every
            // imported byte must lie inside the caller's region.
            let alignment = device.min_host_ptr_alignment.max(1);
            let alloc_size = reqs.size.div_ceil(alignment) * alignment;
            if alloc_size > size as u64 {
                device.device.destroy_buffer(buffer, None);
                return Err(Error::Unsupported(format!(
                    "driver needs {alloc_size} imported bytes behind a {size}-byte region"
                )));
            }
            let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
            let result = (host_ext.fp().get_memory_host_pointer_properties_ext)(
                device.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                ptr.cast(),
                &mut host_props,
            );
            if result != vk::Result::SUCCESS {
                device.device.destroy_buffer(buffer, None);
                return Err(Error::Vulkan(result));
            }
            reqs.memory_type_bits &= host_props.memory_type_bits;
            let memory_type = match device.find_host_memory_type(reqs) {
                Ok(t) => t,
                Err(e) => {
                    device.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(ptr.cast());
            let memory = match device.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    p_next: &mut import as *mut _ as *const std::ffi::c_void,
                    allocation_size: alloc_size,
                    memory_type_index: memory_type,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    device.device.destroy_buffer(buffer, None);
                    return Err(e.into());
                }
            };
            if let Err(e) = device.device.bind_buffer_memory(buffer, memory, 0) {
                device.device.destroy_buffer(buffer, None);
                device.device.free_memory(memory, None);
                return Err(e.into());
            }

            let va = device.map.reserve(size as u64);
            let buffer = Arc::new(Buffer {
                inner: BufferInner {
                    device: Arc::downgrade(device),
                    buffer,
                    memory,
                    ptr,
                    len: size,
                    va,
                    map_len: 0,
                    poolable: false,
                },
            });
            device.map.register(va, &buffer, size as u64);
            Ok(buffer)
        }
    }

    /// Zero-copy import of `size` bytes of dma-buf memory behind `fd`
    /// (VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf). `fd`
    /// stays owned by the caller — Vulkan consumes a duplicate. The imported
    /// memory is host-mapped, so `contents()` aliases the exporter's pages.
    /// dma-buf CPU/GPU coherency is the caller's contract: wrap host access
    /// through `contents()` in `DMA_BUF_IOCTL_SYNC` (START before writes /
    /// reads, END after) whenever another agent may touch the dma-buf.
    pub(crate) fn import_dmabuf(
        device: &Arc<DeviceInner>,
        fd: std::os::fd::RawFd,
        size: usize,
    ) -> Result<Arc<Buffer>> {
        if fd < 0 || size == 0 {
            return Err(Error::Invalid(
                "dmabuf import needs a valid fd and a non-zero size".into(),
            ));
        }
        if !device.has_dma_buf_import {
            return Err(Error::Unsupported(
                "driver cannot import dma-buf memory".into(),
            ));
        }
        let fd_ext = device.external_memory_fd.as_ref().unwrap();
        let owned_fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) }
            .try_clone_to_owned()
            .map_err(|e| Error::Invalid(format!("dup dma-buf fd {fd}: {e}")))?;
        unsafe {
            let mut external = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let buffer = device.device.create_buffer(
                &vk::BufferCreateInfo {
                    p_next: &mut external as *mut _ as *const std::ffi::c_void,
                    size: size as u64,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::INDIRECT_BUFFER,
                    ..Default::default()
                },
                None,
            )?;
            // From here on, destroy `buffer` before returning an error.
            let mut reqs = device.device.get_buffer_memory_requirements(buffer);
            let mut fd_props = vk::MemoryFdPropertiesKHR::default();
            let result = (fd_ext.fp().get_memory_fd_properties_khr)(
                device.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                fd,
                &mut fd_props,
            );
            if result != vk::Result::SUCCESS {
                device.device.destroy_buffer(buffer, None);
                return Err(Error::Vulkan(result));
            }
            reqs.memory_type_bits &= fd_props.memory_type_bits;
            let memory_type = match device.find_host_memory_type(reqs) {
                Ok(t) => t,
                Err(e) => {
                    device.device.destroy_buffer(buffer, None);
                    return Err(e);
                }
            };
            // Borrow the fd: Vulkan only takes ownership on success, so the
            // OwnedFd must still close itself when allocate fails.
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                .fd(owned_fd.as_raw_fd());
            let memory = match device.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    p_next: &mut import as *mut _ as *const std::ffi::c_void,
                    allocation_size: reqs.size,
                    memory_type_index: memory_type,
                    ..Default::default()
                },
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    device.device.destroy_buffer(buffer, None);
                    return Err(e.into());
                }
            };
            // The allocation owns a reference on the dma-buf now; leak the dup.
            let _ = owned_fd.into_raw_fd();
            // From here on, free `memory` too before returning an error.
            if let Err(e) = device.device.bind_buffer_memory(buffer, memory, 0) {
                device.device.destroy_buffer(buffer, None);
                device.device.free_memory(memory, None);
                return Err(e.into());
            }
            // Host access comes from mmap'ing the dma-buf fd, not vkMapMemory:
            // anv returns a mapping that SIGBUSes on access for foreign
            // dma-bufs (found on Arc B60, 2026-12-05). The exporter's own
            // mmap aliases the same pages.
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            let (ptr, map_len) = if ptr == libc::MAP_FAILED {
                // The exporter does not implement dma-buf mmap: the import
                // still works GPU-side; contents() is NULL.
                (std::ptr::null_mut(), 0)
            } else {
                (ptr.cast(), size)
            };

            let va = device.map.reserve(size as u64);
            let buffer = Arc::new(Buffer {
                inner: BufferInner {
                    device: Arc::downgrade(device),
                    buffer,
                    memory,
                    ptr,
                    len: size,
                    va,
                    map_len,
                    poolable: false,
                },
            });
            device.map.register(va, &buffer, size as u64);
            Ok(buffer)
        }
    }

    /// Persistently mapped host pointer; write through it directly.
    pub fn contents(&self) -> *mut u8 {
        self.ptr
    }

    /// Size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Shim-owned 16 KiB-aligned virtual address (stable for the buffer's lifetime).
    pub fn gpu_address(&self) -> u64 {
        self.va
    }

    /// Vulkan-side view used by the encoder at dispatch: buffer + offset.
    pub(crate) fn descriptor_range(&self, offset: u64) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo {
            buffer: self.buffer,
            offset,
            range: vk::WHOLE_SIZE,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_probe() -> BufferInner {
        // Address tests only exercise identity (Weak upgrade) and never touch
        // Vulkan state; every handle is null and the device link is empty.
        BufferInner {
            device: std::sync::Weak::new(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            len: 0,
            va: 0,
            map_len: 0,
            poolable: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Buffer, BufferPool, GiveResult, PooledBuffer};
    use crate::Error;
    use ash::vk;

    fn pooled(tag: u64) -> PooledBuffer {
        PooledBuffer {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            va: tag,
            seq: 0,
        }
    }

    /// Repro: N distinct small sizes each hold a dedicated VkDeviceMemory, so
    /// a byte-bounded pool alone can exhaust maxMemoryAllocationCount. At the
    /// entry cap the newest give must evict the oldest entry, not grow.
    #[test]
    fn pool_evicts_oldest_at_entry_cap() {
        let mut pool = BufferPool::new(3);
        for size in [1u64, 2, 3] {
            assert!(matches!(pool.give(size, pooled(size)), GiveResult::Stored));
        }
        // A fourth distinct size exceeds the cap: evict the oldest (size 1),
        // keep the entry count at the cap.
        let GiveResult::Evicted(old) = pool.give(4, pooled(4)) else {
            panic!("expected eviction at the entry cap");
        };
        assert_eq!(old.va, 1, "oldest entry should be evicted");
        assert_eq!(pool.entries, 3);
        assert_eq!(pool.bytes, 2 + 3 + 4);
        // The evicted entry was its bucket's only member: bucket removed.
        assert!(!pool.by_size.contains_key(&1));
        // take() then gives back the new oldest (size 2) on its own bucket.
        let next = pool.give(5, pooled(5));
        assert!(matches!(next, GiveResult::Evicted(_)));
        let GiveResult::Evicted(old) = next else { unreachable!() };
        assert_eq!(old.va, 2);
    }

    /// Repro: rejected gives must not insert empty buckets and take() must
    /// remove a bucket that drained to zero, or the size map grows forever.
    #[test]
    fn pool_leaves_no_empty_buckets() {
        let mut pool = BufferPool::new(64);
        // Byte-cap rejection for never-seen sizes must not create buckets.
        for i in 1..=64u64 {
            let size = BufferPool::MAX_BYTES + i;
            assert!(matches!(pool.give(size, pooled(i)), GiveResult::Rejected));
        }
        assert!(pool.by_size.is_empty(), "rejected gives left buckets");
        // give+take returns the bucket map to empty.
        assert!(matches!(pool.give(4096, pooled(7)), GiveResult::Stored));
        assert!(pool.take(4096).is_some());
        assert!(pool.by_size.is_empty(), "take left an empty bucket");
        assert_eq!(pool.entries, 0);
        assert_eq!(pool.bytes, 0);
        // A bucket at MAX_PER_SIZE rejects without growing other buckets.
        for _ in 0..BufferPool::MAX_PER_SIZE {
            assert!(matches!(pool.give(8, pooled(8)), GiveResult::Stored));
        }
        assert!(matches!(pool.give(8, pooled(8)), GiveResult::Rejected));
        assert_eq!(pool.by_size.len(), 1);
    }


    #[test]
    fn check_host_ptr_rejects_null_and_zero() {
        let p = 0x4000usize as *mut u8;
        assert!(matches!(
            Buffer::check_host_ptr(true, 4096, std::ptr::null_mut(), 4096),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Buffer::check_host_ptr(true, 4096, p, 0),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn check_host_ptr_rejects_when_extension_missing() {
        let p = 0x4000usize as *mut u8;
        assert!(matches!(
            Buffer::check_host_ptr(false, 4096, p, 4096),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn check_host_ptr_enforces_driver_alignment() {
        assert!(matches!(
            Buffer::check_host_ptr(true, 0x4000, 0x4001usize as *mut u8, 4096),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            Buffer::check_host_ptr(true, 0x4000, 0x6000usize as *mut u8, 4096),
            Err(Error::Unsupported(_))
        ));
        assert!(Buffer::check_host_ptr(true, 0x4000, 0x4000usize as *mut u8, 4096).is_ok());
        assert!(Buffer::check_host_ptr(true, 0x4000, 0x8000usize as *mut u8, 4096).is_ok());
    }
}
