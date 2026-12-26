use std::collections::HashMap;
use std::sync::{Arc, Weak};

use ash::vk;

#[cfg(test)]
use crate::ConstantValue;
use crate::{DeviceInner, Error, Pipeline, Result, TimestampPool};

/// A compute command encoder. Created from [`CommandBuffer::begin`]; close it
/// with [`Encoder::end`] before ending the command buffer.
pub struct Encoder {
    pub(crate) cb: Arc<crate::queue::CbInner>,
    pipeline: Option<Arc<Pipeline>>,
    addresses: Vec<(u32, u64)>,
    push_data: Vec<u8>,
    tg_lengths: Vec<(u32, u32)>,
    /// Inputs of the last dispatch's bind, kept so a dispatch repeating some or
    /// all of them can skip the matching state commands: Vulkan pipeline binds,
    /// pushed descriptors and push constants all persist in the command buffer
    /// until overwritten.
    bound: Option<BoundSig>,
    /// Set by every command that writes device memory. A barrier recorded
    /// with none pending orders no writes and is a spec no-op, so it is
    /// skipped — one driver call saved per redundant barrier. Starts true:
    /// the first barrier of a command buffer also orders writes recorded in
    /// earlier command buffers submitted to the same queue, which this flag
    /// cannot see.
    pending_writes: bool,
    /// Recently resolved (va base, len, buffer) regions. AddressMap lookups
    /// take a global device lock; engines bind a small working set of buffers
    /// so a hit skips the lock and the tree walk (the upgrade still checks
    /// liveness, matching AddressMap::resolve semantics).
    addr_memo: Vec<(u64, u64, Weak<crate::Buffer>)>,
    /// Driver barriers actually recorded. Test-only observability.
    #[cfg(feature = "test-hooks")]
    barriers_recorded: u32,
    /// bind_descriptors calls actually made. Test-only observability.
    #[cfg(feature = "test-hooks")]
    desc_binds: u32,
    /// cmd_push_constants calls actually made. Test-only observability.
    #[cfg(feature = "test-hooks")]
    pushes_recorded: u32,
}

struct BoundSig {
    /// The encoder's pipeline at bind time and the variant it resolved to
    /// (variant differs when threadgroup lengths are specialised).
    base: Arc<Pipeline>,
    resolved: Arc<Pipeline>,
    addresses: Vec<(u32, u64)>,
    push_data: Vec<u8>,
    tg_lengths: Vec<(u32, u32)>,
}

/// Single source of truth for push-vs-fallback descriptors: the queue creates
/// the fallback pool exactly when this returns false, and the encoder uses
/// push descriptors exactly when it returns true.
pub(crate) fn use_push_descriptors(device: &DeviceInner) -> bool {
    device.use_push_descriptor
}

/// Push ranges round sizes to 4-byte multiples (pipeline.rs), so push sizes
/// 5 and 7 declare the same 8-byte range.
fn push_ranges_equal(a_push_size: u32, b_push_size: u32) -> bool {
    a_push_size.div_ceil(4) == b_push_size.div_ceil(4)
}

/// Vulkan's "compatible for set 0" rule: identically-defined set layouts and
/// identical push-constant ranges. Set layouts are identical exactly when the
/// buffer binding tables match.
fn layout_compatible(
    a_bindings: &[(u32, u32, u32)],
    a_push_size: u32,
    b_bindings: &[(u32, u32, u32)],
    b_push_size: u32,
) -> bool {
    a_bindings == b_bindings && push_ranges_equal(a_push_size, b_push_size)
}

/// The vkCmdFillBuffer size for `range` on a `len`-byte buffer, or the error
/// to report. `end <= start` refuses: `end - start` would underflow and even
/// the empty case is an invalid command (VUID-vkCmdFillBuffer-size-00025;
/// Metal's own contract wants a non-empty range).
fn fill_size(range: &std::ops::Range<u64>, len: u64) -> Result<u64> {
    if range.start % 4 != 0 || range.end % 4 != 0 {
        return Err(Error::Invalid(format!(
            "fill: range {range:?} must be 4-byte aligned (Vulkan constraint; Metal allows any byte)"
        )));
    }
    if range.end <= range.start || range.end > len {
        return Err(Error::Invalid(format!(
            "fill: range {range:?} is empty or outside the buffer"
        )));
    }
    Ok(range.end - range.start)
}

/// The region checks for vkCmdCopyBuffer. `offset + size` must not wrap: an
/// offset near u64::MAX makes the sum wrap under the length bound and hands
/// the driver a wild copy region. A zero size is an invalid command
/// (VUID-VkBufferCopy-size-01988).
fn copy_size(
    src_offset: u64,
    dst_offset: u64,
    size: u64,
    src_len: u64,
    dst_len: u64,
) -> Result<()> {
    if src_offset % 4 != 0 || dst_offset % 4 != 0 || size % 4 != 0 {
        return Err(Error::Invalid("copy: offsets and size must be 4-byte aligned".into()));
    }
    if size == 0
        || src_offset.checked_add(size).unwrap_or(u64::MAX) > src_len
        || dst_offset.checked_add(size).unwrap_or(u64::MAX) > dst_len
    {
        return Err(Error::Invalid("copy: range outside a buffer".into()));
    }
    Ok(())
}

/// Cached pipelines specialised for one base pipeline's dynamic threadgroup
/// lengths. The entry pins the base `Arc` so the pointer key cannot be
/// recycled by a new allocation while the entry lives.
pub(crate) struct VariantEntry {
    _base: Arc<Pipeline>,
    /// Keyed by the encoder's (argument, length) list sorted by argument, so
    /// lookups borrow `tg_lengths` directly and need no key allocation.
    by_lengths: HashMap<Vec<(u32, u32)>, Arc<Pipeline>>,
}

#[cfg(test)]
fn constant_bits(value: &ConstantValue) -> u32 {
    match *value {
        ConstantValue::Bool(b) => b as u32,
        ConstantValue::U32(v) => v,
        ConstantValue::I32(v) => v as u32,
        ConstantValue::F32(v) => v.to_bits(),
    }
}

impl Encoder {
pub(crate) fn new(cb: Arc<crate::queue::CbInner>) -> Self {
        Encoder {
            cb,
            pipeline: None,
            addresses: Vec::new(),
            push_data: Vec::new(),
            tg_lengths: Vec::new(),
            bound: None,
            pending_writes: true,
            addr_memo: Vec::new(),
            #[cfg(feature = "test-hooks")]
            barriers_recorded: 0,
            #[cfg(feature = "test-hooks")]
            desc_binds: 0,
            #[cfg(feature = "test-hooks")]
            pushes_recorded: 0,
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &Arc<Pipeline>) -> Result<()> {
        if self.pipeline.as_ref().map(|p| Arc::ptr_eq(p, pipeline)) != Some(true) {
            self.pipeline = Some(pipeline.clone());
            self.push_data = vec![0; pipeline.push_size as usize];
            self.addresses.clear();
            self.tg_lengths.clear();
        }
        Ok(())
    }

    /// Metal 4 argument-table semantics: slot -> shim GPU address. Resolved to
    /// (VkBuffer, offset) and written as a push descriptor set at dispatch time.
    pub fn set_address(&mut self, index: u32, gpu_address: u64) -> Result<()> {
        match self.addresses.iter_mut().find(|(a, _)| *a == index) {
            Some(slot) => slot.1 = gpu_address,
            None => self.addresses.push((index, gpu_address)),
        }
        Ok(())
    }

    /// Small POD constants into the push-constant block (clspv layout: after the
    /// 16-byte group/region offsets block, which stays zero, offsets from the
    /// library's push words).
    pub fn set_bytes(&mut self, index: u32, bytes: &[u8]) -> Result<()> {
        let pipeline = self.pipeline()?;
        let Some((_, offset, size)) = pipeline.push_words.iter().find(|(a, _, _)| *a == index) else {
            return Err(Error::Invalid(format!(
                "set_bytes: argument {index} is not a POD push-constant argument of {:?}",
                pipeline.name
            )));
        };
        if bytes.len() as u32 > *size {
            return Err(Error::Invalid(format!(
                "set_bytes: {} bytes for argument {index} exceeds the declared {size}",
                bytes.len()
            )));
        }
        let offset = *offset as usize;
        self.push_data[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Dynamic threadgroup memory length for an OpenCL local pointer argument.
    /// Applied when the dispatch is recorded: the matching pipeline variant is
    /// specialised with the length as a u32 spec constant (clspv ArgumentWorkgroup).
    pub fn set_threadgroup_memory_length(&mut self, index: u32, bytes: u32) -> Result<()> {
        if bytes % 4 != 0 {
            return Err(Error::Invalid(format!(
                "threadgroup memory length {bytes} must be a multiple of 4"
            )));
        }
        match self.tg_lengths.iter_mut().find(|(a, _)| *a == index) {
            Some(slot) => slot.1 = bytes,
            None => {
                self.tg_lengths.push((index, bytes));
                // Sorted by argument so resolve_pipeline can borrow this list
                // directly as the variant cache key.
                self.tg_lengths.sort_unstable_by_key(|(a, _)| *a);
            }
        }
        Ok(())
    }

    pub fn dispatch_threadgroups(&mut self, grid: [u32; 3], _threads_per_threadgroup: [u32; 3]) -> Result<()> {
        let pipeline = self.resolve_pipeline()?;
        unsafe { self.record_dispatch(&pipeline, grid) }
    }

    /// Non-uniform dispatch: rounds up to whole threadgroups; kernels bounds-check,
    /// as in Metal.
    pub fn dispatch_threads(&mut self, threads: [u32; 3], threads_per_threadgroup: [u32; 3]) -> Result<()> {
        let pipeline = self.resolve_pipeline()?;
        let mut grid = [0u32; 3];
        for i in 0..3 {
            let tpt = threads_per_threadgroup[i].max(1);
            grid[i] = threads[i].div_ceil(tpt);
        }
        unsafe { self.record_dispatch(&pipeline, grid) }
    }

    /// Indirect dispatch: `gpu_address` points at 3 x u32 {threadgroups x,y,z}.
    pub fn dispatch_indirect(&mut self, gpu_address: u64, threads_per_threadgroup: [u32; 3]) -> Result<()> {
        let _ = threads_per_threadgroup; // already baked into the pipeline's spec constants
        let pipeline = self.resolve_pipeline()?;
        let (buffer, offset) = self
            .resolve_addr(gpu_address)
            .ok_or_else(|| Error::Invalid(format!("dispatch_indirect: no buffer at address {gpu_address:#x}")))?;
        if offset % 4 != 0 || buffer.len() < (offset as usize + 12) {
            return Err(Error::Invalid(format!(
                "dispatch_indirect: address {gpu_address:#x} does not cover 3 x u32"
            )));
        }
        unsafe {
            self.bind_for_dispatch(&pipeline)?;
            self.cb.device.device.cmd_dispatch_indirect(self.cb.raw, buffer.buffer, offset);
            self.pending_writes = true;
        }
        Ok(())
    }

    /// vkCmdFillBuffer; the Vulkan command requires 4-byte-aligned offset/size.
    pub fn fill(&mut self, dst: &Arc<crate::Buffer>, range: std::ops::Range<u64>, value: u8) -> Result<()> {
        let size = fill_size(&range, dst.len() as u64)?;
        unsafe {
            self.cb.device.device.cmd_fill_buffer(
                self.cb.raw,
                dst.buffer,
                range.start,
                size,
                u32::from_ne_bytes([value; 4]),
            );
        }
        self.pending_writes = true;
        Ok(())
    }

    /// vkCmdCopyBuffer; 4-byte-aligned offsets and size.
    pub fn copy(
        &mut self,
        src: &Arc<crate::Buffer>,
        src_offset: u64,
        dst: &Arc<crate::Buffer>,
        dst_offset: u64,
        size: u64,
    ) -> Result<()> {
        copy_size(src_offset, dst_offset, size, src.len() as u64, dst.len() as u64)?;
        unsafe {
            self.cb.device.device.cmd_copy_buffer(
                self.cb.raw,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy { src_offset, dst_offset, size }],
            );
        }
        self.pending_writes = true;
        Ok(())
    }

    /// Compute -> compute and transfer memory barrier (device visibility).
    /// The first barrier of a command buffer always records: it may also
    /// order writes an earlier command buffer submitted to the same queue.
    /// Later barriers with no intervening writes in this encoder are skipped:
    /// ordering no writes is a no-op, and the driver call is ~1-10us each.
    pub fn barrier(&mut self) -> Result<()> {
        if !self.pending_writes {
            return Ok(());
        }
        self.pending_writes = false;
        #[cfg(feature = "test-hooks")]
        {
            self.barriers_recorded += 1;
        }
        unsafe {
            self.cb.device.device.cmd_pipeline_barrier(
                self.cb.raw,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::INDIRECT_COMMAND_READ,
                    ..Default::default()
                }],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Barriers actually emitted to the driver (elided ones don't count).
    /// Compiled only with --features test-hooks.
    #[cfg(feature = "test-hooks")]
    pub fn barriers_recorded(&self) -> u32 {
        self.barriers_recorded
    }

    /// Descriptor binds actually performed (layout-compatible rebinds skipped
    /// by the bound-state signature don't count).
    /// Compiled only with --features test-hooks.
    #[cfg(feature = "test-hooks")]
    pub fn descriptor_binds(&self) -> u32 {
        self.desc_binds
    }

    /// vkCmdPushConstants calls actually recorded (layout-compatible repushes
    /// skipped by the bound-state signature don't count).
    /// Compiled only with --features test-hooks.
    #[cfg(feature = "test-hooks")]
    pub fn pushes_recorded(&self) -> u32 {
        self.pushes_recorded
    }

    /// VK_EXT_debug_utils named group when the instance has it; documented no-op otherwise.
    pub fn push_debug_group(&mut self, name: &str) {
        if !self.cb.device.has_debug_utils {
            return;
        }
        let c = std::ffi::CString::new(name).unwrap_or_default();
        unsafe {
            self.cb.device.debug_utils.cmd_begin_debug_utils_label(
                self.cb.raw,
                &vk::DebugUtilsLabelEXT {
                    p_label_name: c.as_ptr(),
                    ..Default::default()
                },
            );
        }
    }

    pub fn pop_debug_group(&mut self) {
        if !self.cb.device.has_debug_utils {
            return;
        }
        unsafe {
            self.cb.device.debug_utils.cmd_end_debug_utils_label(self.cb.raw);
        }
    }

    /// Records a GPU timestamp into a user pool when the GPU reaches this point.
    /// The query is reset just before the write: Vulkan creates queries uninitialized, and a reset write can repeat.
    pub fn write_timestamp(&mut self, pool: &TimestampPool, index: u32) -> Result<()> {
        if index >= pool.count {
            return Err(Error::Invalid(format!(
                "write_timestamp: index {index} outside pool of {} queries",
                pool.count
            )));
        }
        unsafe {
            self.cb.device.device.cmd_reset_query_pool(self.cb.raw, **pool, index, 1);
            self.cb.device.device.cmd_write_timestamp(
                self.cb.raw,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                **pool,
                index,
            );
        }
        Ok(())
    }

    /// Close the encoder (its `Drop` does the work); the command buffer stays open until [`CommandBuffer::end`].
    pub fn end(self) -> Result<()> {
        Ok(())
    }

    fn pipeline(&self) -> Result<&Arc<Pipeline>> {
        self.pipeline
            .as_ref()
            .ok_or_else(|| Error::Invalid("no pipeline set (call set_pipeline first)".into()))
    }

    fn resolve_pipeline(&mut self) -> Result<Arc<Pipeline>> {
        let base = self.pipeline()?.clone();
        if let Some(s) = &self.bound {
            if Arc::ptr_eq(&s.base, &base) && s.tg_lengths == self.tg_lengths {
                return Ok(s.resolved.clone());
            }
        }
        if base.threadgroup.is_empty() {
            return Ok(base);
        }
        // Dynamic threadgroup memory: the lengths must be specialised into the
        // pipeline (u32 spec constants). Variant pipelines are cached on the
        // queue, keyed by base pipeline then the sorted (argument, length)
        // list — hits need no key allocation.
        let queue = self
            .cb
            .queue
            .upgrade()
            .ok_or_else(|| Error::Invalid("queue is gone".into()))?;
        let ptr = Arc::as_ptr(&base) as usize;
        if let Some(p) = queue
            .variants
            .lock()
            .get(&ptr)
            .and_then(|e| e.by_lengths.get(self.tg_lengths.as_slice()))
            .cloned()
        {
            return Ok(p);
        }
        // The lengths are spec ids, not declared function constants, so they
        // travel to Pipeline::create separately. Keep `queue.variants` unlocked
        // across compilation/device-cache lookup so distinct encoders don't
        // serialize on the queue mutex and so the device-wide pipeline cache
        // shares variants across queues.
        let mut lengths: Vec<(u32, u32)> = Vec::with_capacity(base.threadgroup.len());
        for (arg, spec_id) in &base.threadgroup {
            let len = self
                .tg_lengths
                .iter()
                .find(|(a, _)| a == arg)
                .map(|(_, l)| *l)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "argument {arg} needs set_threadgroup_memory_length before dispatch"
                    ))
                })?;
            lengths.push((*spec_id, len));
        }
        let variant =
            Pipeline::create(&self.cb.device, &base.library, &base.name, &base.constants, &lengths)?;
        let replaced = queue
            .variants
            .lock()
            .entry(ptr)
            .or_insert_with(|| VariantEntry {
                _base: base.clone(),
                by_lengths: HashMap::new(),
            })
            .by_lengths
            .insert(self.tg_lengths.clone(), variant.clone());
        drop(replaced);
        Ok(variant)
    }

    /// addr -> (buffer, offset) via the per-encoder memo, falling back to the
    /// device's locked AddressMap. A dead weak entry falls through to the map,
    /// which reports dropped buffers exactly like an unmemorised lookup.
    fn resolve_addr(&mut self, addr: u64) -> Option<(Arc<crate::Buffer>, u64)> {
        if let Some(i) = self
            .addr_memo
            .iter()
            .position(|(va, len, _)| (*va..*va + *len).contains(&addr))
        {
            match self.addr_memo[i].2.upgrade() {
                Some(buffer) => return Some((buffer, addr - self.addr_memo[i].0)),
                None => {
                    self.addr_memo.remove(i);
                }
            }
        }
        let (buffer, va, len) = self.cb.device.map.resolve_entry(addr)?;
        if self.addr_memo.len() >= 16 {
            self.addr_memo.remove(0);
        }
        self.addr_memo.push((va, len, Arc::downgrade(&buffer)));
        Some((buffer, addr - va))
    }

    fn bind_descriptors(&mut self, pipeline: &Arc<Pipeline>) -> Result<()> {
        #[cfg(feature = "test-hooks")]
        {
            self.desc_binds += 1;
        }
        // Honeykrisp on M2 Max (G14C) segfaults in vkCmdPushDescriptorSetKHR at
        // record time (2026-10-09); M2V_NO_PUSH_DESCRIPTOR=1 forces the plain
        // descriptor-set path on such drivers.
        let use_push = use_push_descriptors(&self.cb.device);
        let max_range = self.cb.device.max_storage_buffer_range;
        let mut infos = Vec::with_capacity(pipeline.buffer_bindings.len());
        for (arg, _binding, _set) in &pipeline.buffer_bindings {
            let addr = self
                .addresses
                .iter()
                .find(|(a, _)| a == arg)
                .map(|(_, v)| *v)
                .ok_or_else(|| {
                    Error::Invalid(format!("dispatch: no address bound for argument {arg}"))
                })?;
            let (buffer, offset) = self.resolve_addr(addr).ok_or_else(|| {
                Error::Invalid(format!("dispatch: address {addr:#x} (argument {arg}) is not a live buffer"))
            })?;
            if buffer.len() as u64 > max_range {
                return Err(Error::Invalid(format!(
                    "buffer for argument {arg} is {} bytes, above maxStorageBufferRange ({})",
                    buffer.len(),
                    max_range
                )));
            }
            infos.push(buffer.descriptor_range(offset));
        }
        let device: &DeviceInner = &self.cb.device;
        unsafe {
            if use_push {
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .zip(&pipeline.buffer_bindings)
                    .map(|(info, (_, binding, _))| vk::WriteDescriptorSet {
                        dst_set: vk::DescriptorSet::null(),
                        dst_binding: *binding,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                        p_buffer_info: info,
                        ..Default::default()
                    })
                    .collect();
                device.push_descriptor.as_ref().expect("push descriptor loader").cmd_push_descriptor_set(
                    self.cb.raw,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &writes,
                );
            } else if !infos.is_empty() {
                // Every dispatch gets its own descriptor set: a set that an
                // earlier dispatch bound is not snapshotted, so updating it
                // for a later dispatch would change the earlier one too.
                let pool = self.cb.desc_pool.ok_or_else(|| {
                    Error::Unsupported("no push descriptors and no fallback pool".into())
                })?;
                let set_layouts = [pipeline.desc_layout.expect("set layout")];
                let set = device
                    .device
                    .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                        descriptor_pool: pool,
                        descriptor_set_count: 1,
                        p_set_layouts: set_layouts.as_ptr(),
                        ..vk::DescriptorSetAllocateInfo::default()
                    })?[0];
                let writes: Vec<vk::WriteDescriptorSet> = infos
                    .iter()
                    .zip(&pipeline.buffer_bindings)
                    .map(|(info, (_, binding, _))| vk::WriteDescriptorSet {
                        dst_set: set,
                        dst_binding: *binding,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                        p_buffer_info: info,
                        ..Default::default()
                    })
                    .collect();
                device.device.update_descriptor_sets(&writes, &[]);
                device.device.cmd_bind_descriptor_sets(
                    self.cb.raw,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[set],
                    &[],
                );
            }
        }
        Ok(())
    }

    unsafe fn record_dispatch(&mut self, pipeline: &Arc<Pipeline>, grid: [u32; 3]) -> Result<()> {
        self.bind_for_dispatch(pipeline)?;
        self.cb.device.device.cmd_dispatch(self.cb.raw, grid[0], grid[1], grid[2]);
        self.pending_writes = true;
        Ok(())
    }

    /// Pipeline, descriptors and push constants for the next dispatch, direct or indirect.
    unsafe fn bind_for_dispatch(&mut self, pipeline: &Arc<Pipeline>) -> Result<()> {
        // Skip every state command the previous dispatch already recorded with
        // identical inputs; all of this state persists in the command buffer.
        let (same_pipeline, same_desc, same_push) = match &self.bound {
            Some(s) => {
                let same = Arc::ptr_eq(&s.resolved, pipeline);
                (
                    same,
                    // Descriptors persist in the command buffer across
                    // pipelines that are compatible for set 0 — Vulkan
                    // requires both identically-defined set layouts and
                    // identical push-constant ranges — so a variant switch
                    // with unchanged addresses needs no re-resolve or
                    // re-push.
                    layout_compatible(
                        &s.resolved.buffer_bindings,
                        s.resolved.push_size,
                        &pipeline.buffer_bindings,
                        pipeline.push_size,
                    ) && s.addresses == self.addresses,
                    // A bound pipeline must have a push range compatible with
                    // the layout the last push was recorded under; identical
                    // ranges keep previously pushed values valid, so an
                    // equal byte block needs no repush.
                    push_ranges_equal(s.resolved.push_size, pipeline.push_size)
                        && s.push_data == self.push_data,
                )
            }
            None => (false, false, false),
        };
        if same_pipeline && same_desc && same_push {
            return Ok(());
        }
        // A failure below (e.g. bind_descriptors) must not leave a signature
        // that no longer matches the recorded state; force a full rebind.
        // take() keeps the signature's allocations for reuse after success.
        let old = self.bound.take();
        if !same_pipeline {
            self.cb.device.device.cmd_bind_pipeline(
                self.cb.raw,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
        }
        if !same_desc {
            self.bind_descriptors(pipeline)?;
        }
        // Kernels without POD arguments have an empty push block; do not call
        // vkCmdPushConstants with a zero-size range (honeykrisp G13C/G14C
        // segfault on it, 2026-10-09).
        if !same_push && !self.push_data.is_empty() {
            #[cfg(feature = "test-hooks")]
            {
                self.pushes_recorded += 1;
            }
            self.cb.device.device.cmd_push_constants(
                self.cb.raw,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &self.push_data,
            );
        }
        let base = self.pipeline()?.clone();
        self.bound = Some(match old {
            // clone_from keeps the vectors' capacity across rebinding churn.
            Some(mut s) => {
                s.base = base;
                s.resolved = pipeline.clone();
                s.addresses.clone_from(&self.addresses);
                s.push_data.clone_from(&self.push_data);
                s.tg_lengths.clone_from(&self.tg_lengths);
                s
            }
            None => BoundSig {
                base,
                resolved: pipeline.clone(),
                addresses: self.addresses.clone(),
                push_data: self.push_data.clone(),
                tg_lengths: self.tg_lengths.clone(),
            },
        });
        Ok(())
    }


}

impl Drop for Encoder {
    fn drop(&mut self) {
        // If the user dropped the encoder without end(), close the state so the
        // command buffer reports a clear error instead of hanging in "open".
        let mut st = self.cb.state.lock();
        st.encoder_open = false;
    }
}

#[cfg(test)]
mod tests {
    use super::{constant_bits, copy_size, fill_size, layout_compatible};
    use crate::ConstantValue;

    /// A reversed or empty range must refuse before `end - start` runs:
    /// `8..4` underflows u64 into a ~2^64-byte vkCmdFillBuffer (release) or a
    /// panic across the FFI boundary (debug), and `4..4` is an invalid
    /// zero-size command either way. This is the arg order of the neighbouring
    /// copy entry point (offset, length), so a caller that mixes the two
    /// conventions lands here.
    #[test]
    fn fill_size_refuses_reversed_and_empty_ranges() {
        assert!(fill_size(&(8..4), 4096).is_err(), "reversed range");
        assert!(fill_size(&(4..4), 4096).is_err(), "empty range");
        assert!(fill_size(&(4096..4), 4096).is_err(), "reversed, start in bounds");
        assert!(fill_size(&(0..8192), 4096).is_err(), "end past the buffer");
        assert_eq!(fill_size(&(8..16), 4096).unwrap(), 8);
        assert_eq!(fill_size(&(0..4096), 4096).unwrap(), 4096);
        // unaligned ends refuse before any length math
        assert!(fill_size(&(1..4), 4096).is_err());
        assert!(fill_size(&(0..4098), 8192).is_err());
    }

    /// `offset + size` near u64::MAX wraps under the length bound: the release
    /// build would then record a vkCmdCopyBuffer with a wild offset instead of
    /// refusing. A zero size is invalid Vulkan too.
    #[test]
    fn copy_size_refuses_wrapping_offsets_and_zero_size() {
        // 2^64 - 4 is 4-aligned and +8 wraps to 4: under the old `offset + size > len`
        // check both of these passed and reached vkCmdCopyBuffer.
        assert!(copy_size(u64::MAX - 3, 0, 8, 4096, 4096).is_err(), "src end wraps to 4");
        assert!(copy_size(0, u64::MAX - 3, 8, 4096, 4096).is_err(), "dst end wraps");
        assert!(copy_size(0, 0, 0, 4096, 4096).is_err(), "zero size");
        assert!(copy_size(4, 0, 4096, 4096, 4096).is_err(), "src end past len");
        assert!(copy_size(0, 8, 4096, 4096, 4096).is_err(), "dst end past len");
        copy_size(0, 4, 4096, 4096, 8192).unwrap();
        copy_size(4092, 0, 4, 4096, 4096).unwrap();
    }

    /// Set-0 compatibility needs identical binding tables AND identical
    /// push-constant ranges — a binding-table match alone lets a variant
    /// switch skip a descriptor rebind under an incompatible layout (UB).
    #[test]
    fn layout_compat_requires_matching_push_ranges() {
        let table = [(0u32, 0u32, 0u32), (1, 0, 0)];
        assert!(layout_compatible(&table, 16, &table, 16));
        // Push sizes rounding to the same 4-byte range stay compatible.
        assert!(layout_compatible(&table, 5, &table, 7));
        // Differing ranges make the layouts incompatible even when the
        // binding tables match — this forces the descriptor rebind.
        assert!(!layout_compatible(&table, 4, &table, 8));
        assert!(!layout_compatible(&table, 16, &table, 20));
        assert!(!layout_compatible(&table, 0, &table, 4));
        // A differing binding table is incompatible regardless of push size.
        let other = [(0u32, 0u32, 0u32)];
        assert!(!layout_compatible(&table, 16, &other, 16));
    }

    /// Pins the 32-bit spec-constant packing: f32 keeps its IEEE bit pattern
    /// (0.5/-0.0 must not collapse onto small or zero integers), bool packs
    /// like u32, i32 wraps onto the same word.
    #[test]
    fn constant_bits_pack_exact_words() {
        assert_ne!(
            constant_bits(&ConstantValue::F32(0.5)),
            constant_bits(&ConstantValue::F32(0.25))
        );
        assert_ne!(
            constant_bits(&ConstantValue::F32(-0.0)),
            constant_bits(&ConstantValue::F32(0.0))
        );
        assert_eq!(
            constant_bits(&ConstantValue::Bool(true)),
            constant_bits(&ConstantValue::U32(1))
        );
        assert_eq!(
            constant_bits(&ConstantValue::Bool(false)),
            constant_bits(&ConstantValue::U32(0))
        );
        assert_eq!(
            constant_bits(&ConstantValue::I32(-1)),
            constant_bits(&ConstantValue::U32(u32::MAX))
        );
    }
}
