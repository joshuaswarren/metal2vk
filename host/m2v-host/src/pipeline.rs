use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use ash::vk;

use crate::library::{ConstantType, ConstantValue, FunctionJson, Library};
use crate::{DeviceInner, Error, Result};

/// Canonical lookup key for a compiled compute pipeline on a device.
///
/// Function constants carry `(index, type_tag, raw_u32_bits)` stably sorted by
/// index: permuted constant lists hit the same entry, while `+0.0` vs `-0.0`,
/// `Bool(true)` vs `U32(1)`, `I32(-1)` vs `U32(u32::MAX)`, and duplicate
/// indices remain distinct. Dynamic threadgroup lengths are stably sorted by
/// spec id.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    library_id: u64,
    name: String,
    constants: Vec<(u32, u8, u32)>,
    threadgroup: Vec<(u32, u32)>,
}

impl PipelineKey {
    pub(crate) fn new(
        library_id: u64,
        name: &str,
        constants: &[(u32, ConstantValue)],
        threadgroup: &[(u32, u32)],
    ) -> Self {
        let mut canon_constants: Vec<(u32, u8, u32)> = constants
            .iter()
            .map(|(idx, val)| {
                let (tag, bits) = match *val {
                    ConstantValue::Bool(b) => (0u8, b as u32),
                    ConstantValue::U32(v) => (1u8, v),
                    ConstantValue::I32(v) => (2u8, v as u32),
                    ConstantValue::F32(v) => (3u8, v.to_bits()),
                };
                (*idx, tag, bits)
            })
            .collect();
        canon_constants.sort_by_key(|(idx, _, _)| *idx);

        let mut canon_tg: Vec<(u32, u32)> = threadgroup.to_vec();
        canon_tg.sort_by_key(|(spec_id, _)| *spec_id);

        PipelineKey {
            library_id,
            name: name.to_owned(),
            constants: canon_constants,
            threadgroup: canon_tg,
        }
    }
}

/// Shared immutable `VkShaderModule` cached per `(library_id, spv_offset, spv_len)`
/// on `DeviceInner` via `Weak<OwnedShaderModule>`. Destroyed automatically when
/// the last pipeline referencing it drops — zero cycles and zero unbounded growth.
pub(crate) struct OwnedShaderModule {
    device: Arc<DeviceInner>,
    key: (u64, u64, u64),
    pub(crate) module: vk::ShaderModule,
}

impl Drop for OwnedShaderModule {
    fn drop(&mut self) {
        {
            let mut modules = self.device.shader_modules.lock();
            if modules.get(&self.key).is_some_and(|w| w.strong_count() == 0) {
                modules.remove(&self.key);
            }
        }
        unsafe { self.device.device.destroy_shader_module(self.module, None) };
    }
}

/// Device-owned cache of immutable `VkDescriptorSetLayout` and `VkPipelineLayout`
/// handles keyed by sorted set-0 binding numbers and 4-byte-rounded push range.
/// All handles are destroyed in `DeviceInner::drop` (after every `Pipeline` has
/// dropped, since every `PipelineInner` holds `Arc<DeviceInner>`).
pub(crate) struct LayoutCache {
    desc_layouts: HashMap<Vec<u32>, vk::DescriptorSetLayout>,
    pipeline_layouts: HashMap<(Vec<u32>, u32), vk::PipelineLayout>,
}

impl LayoutCache {
    pub(crate) fn new() -> Self {
        LayoutCache {
            desc_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
        }
    }

    pub(crate) fn get_or_create(
        &mut self,
        device: &DeviceInner,
        sorted_bindings: &[u32],
        rounded_push_size: u32,
    ) -> Result<(Option<vk::DescriptorSetLayout>, vk::PipelineLayout)> {
        let use_push = crate::encoder::use_push_descriptors(device);
        let needs_set0 = !sorted_bindings.is_empty() || use_push;
        let desc_layout = if needs_set0 {
            if let Some(&existing) = self.desc_layouts.get(sorted_bindings) {
                Some(existing)
            } else {
                let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = sorted_bindings
                    .iter()
                    .map(|&binding| vk::DescriptorSetLayoutBinding {
                        binding,
                        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                        descriptor_count: 1,
                        stage_flags: vk::ShaderStageFlags::COMPUTE,
                        ..Default::default()
                    })
                    .collect();
                let created = unsafe {
                    device.device.create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo {
                            flags: if use_push {
                                vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
                            } else {
                                vk::DescriptorSetLayoutCreateFlags::empty()
                            },
                            binding_count: vk_bindings.len() as u32,
                            p_bindings: vk_bindings.as_ptr(),
                            ..Default::default()
                        },
                        None,
                    )?
                };
                self.desc_layouts.insert(sorted_bindings.to_vec(), created);
                Some(created)
            }
        } else {
            None
        };

        let key = (sorted_bindings.to_vec(), rounded_push_size);
        let pipeline_layout = if let Some(&existing) = self.pipeline_layouts.get(&key) {
            existing
        } else {
            let push_ranges = if rounded_push_size > 0 {
                [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: rounded_push_size,
                }]
            } else {
                [vk::PushConstantRange::default()]
            };
            let set_layouts: Vec<vk::DescriptorSetLayout> = desc_layout.into_iter().collect();
            let created = unsafe {
                device.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo {
                        set_layout_count: set_layouts.len() as u32,
                        p_set_layouts: set_layouts.as_ptr(),
                        push_constant_range_count: if rounded_push_size > 0 { 1 } else { 0 },
                        p_push_constant_ranges: push_ranges.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )?
            };
            #[cfg(feature = "test-hooks")]
            device.pipeline_layout_creates.fetch_add(1, Ordering::Relaxed);
            self.pipeline_layouts.insert(key, created);
            created
        };
        Ok((desc_layout, pipeline_layout))
    }

    pub(crate) unsafe fn destroy_all(&mut self, device: &ash::Device) {
        // Pipeline layouts reference descriptor set layouts; destroy them first.
        for (_, layout) in self.pipeline_layouts.drain() {
            device.destroy_pipeline_layout(layout, None);
        }
        for (_, dsl) in self.desc_layouts.drain() {
            device.destroy_descriptor_set_layout(dsl, None);
        }
    }
}

/// Bounded FIFO retention ring for recently created `Arc<Pipeline>` handles.
/// Lives on the outer `Device` (never `DeviceInner`), so dropping `Device`
/// releases every retained handle with zero `Arc` reference cycles.
pub(crate) struct PipelineRetention<T> {
    cap: usize,
    order: VecDeque<Arc<T>>,
    present: HashSet<usize>,
}

impl<T> PipelineRetention<T> {
    pub(crate) const DEFAULT_CAP: usize = 512;

    pub(crate) fn new(cap: usize) -> Self {
        PipelineRetention {
            cap: cap.max(1),
            order: VecDeque::new(),
            present: HashSet::new(),
        }
    }

    /// Retain `item` if not already present. Returns any evicted `Arc<T>` so
    /// the caller can drop it outside the mutex guard.
    pub(crate) fn retain(&mut self, item: &Arc<T>) -> Option<Arc<T>> {
        let ptr = Arc::as_ptr(item) as usize;
        if self.present.contains(&ptr) {
            return None;
        }
        let evicted = if self.order.len() >= self.cap {
            let old = self.order.pop_front();
            if let Some(ref old_arc) = old {
                self.present.remove(&(Arc::as_ptr(old_arc) as usize));
            }
            old
        } else {
            None
        };
        self.present.insert(ptr);
        self.order.push_back(Arc::clone(item));
        evicted
    }
}

/// A compiled compute pipeline: one SPIR-V entry point with specialization applied.
pub struct Pipeline {
    pub(crate) inner: PipelineInner,
}

impl std::ops::Deref for Pipeline {
    type Target = PipelineInner;
    fn deref(&self) -> &PipelineInner {
        &self.inner
    }
}

#[doc(hidden)]
pub struct PipelineInner {
    pub(crate) device: Arc<DeviceInner>,
    pub(crate) library: Arc<Library>,
    /// Metal function name this pipeline was built from (variant key part).
    pub(crate) name: String,
    /// Function constants the pipeline was specialised with (variant key part).
    pub(crate) constants: Vec<(u32, ConstantValue)>,
    /// Canonical cache key for self-cleanup in `Drop`.
    key: PipelineKey,
    pub(crate) pipeline: vk::Pipeline,
    /// Shared immutable layout owned by `DeviceInner::layouts`.
    pub(crate) layout: vk::PipelineLayout,
    /// Shared immutable shader module; dropped when the last pipeline using it drops.
    _module: Arc<OwnedShaderModule>,
    /// Set 0 layout (storage buffers), owned by `DeviceInner::layouts`; `None`
    /// when the kernel has no buffers and push descriptors are unavailable.
    pub(crate) desc_layout: Option<vk::DescriptorSetLayout>,
    pub(crate) push_size: u32,
    pub(crate) push_words: Vec<(u32, u32, u32)>, // (arg, offset, size)
    pub(crate) buffer_bindings: Vec<(u32, u32, u32)>, // (arg, binding, set)
    pub(crate) threadgroup: Vec<(u32, u32)>,     // (arg, spec_id)
    pub(crate) workgroup_size: [u32; 3],
}

impl Drop for PipelineInner {
    fn drop(&mut self) {
        unsafe {
            self.device.device.destroy_pipeline(self.pipeline, None);
        }
        let mut cache = self.device.pipelines.lock();
        if cache.get(&self.key).is_some_and(|w| w.strong_count() == 0) {
            cache.remove(&self.key);
        }
    }
}

impl Pipeline {
    pub fn max_threads_per_threadgroup(&self) -> u32 {
        self.workgroup_size.iter().product()
    }

    /// Metal threadExecutionWidth (the device subgroup size).
    pub fn thread_execution_width(&self) -> u32 {
        self.device.info.subgroup_size
    }

    /// Threadgroup memory the pipeline declares statically. clspv lowers all
    /// OpenCL local pointers to spec-sized dynamic arrays, so this is 0 unless a
    /// future emitter adds fixed shared memory; dynamic lengths come through
    /// `Encoder::set_threadgroup_memory_length`.
    pub fn static_threadgroup_memory(&self) -> u32 {
        0
    }

    pub(crate) fn create(
        device: &Arc<DeviceInner>,
        library: &Arc<Library>,
        name: &str,
        constants: &[(u32, ConstantValue)],
        threadgroup: &[(u32, u32)],
    ) -> Result<Arc<Pipeline>> {
        let f = library.function(name)?;
        let key = PipelineKey::new(library.id, name, constants, threadgroup);
        if let Some(hit) = device.pipelines.lock().get(&key).and_then(Weak::upgrade) {
            #[cfg(feature = "test-hooks")]
            device.pipeline_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        let spv = library.spv_blob(f)?;
        let created = unsafe { create_pipeline(device, library, f, spv, constants, threadgroup, key.clone()) }?;
        let (winner, loser) = {
            let mut cache = device.pipelines.lock();
            if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
                #[cfg(feature = "test-hooks")]
                device.pipeline_cache_hits.fetch_add(1, Ordering::Relaxed);
                (existing, Some(created))
            } else {
                cache.insert(key, Arc::downgrade(&created));
                (created, None)
            }
        };
        // Drop any racing duplicate outside the lock so PipelineInner::drop
        // never re-enters `device.pipelines`.
        drop(loser);
        Ok(winner)
    }
}

fn get_or_create_shader_module(
    device: &Arc<DeviceInner>,
    library: &Arc<Library>,
    f: &FunctionJson,
    spv: &[u8],
) -> Result<Arc<OwnedShaderModule>> {
    let key = (library.id, f.spv.offset, f.spv.len);
    if let Some(hit) = device.shader_modules.lock().get(&key).and_then(Weak::upgrade) {
        return Ok(hit);
    }
    let module = unsafe {
        device.device.create_shader_module(
            &vk::ShaderModuleCreateInfo {
                code_size: spv.len(),
                p_code: spv.as_ptr().cast(),
                ..Default::default()
            },
            None,
        )?
    };
    #[cfg(feature = "test-hooks")]
    device.shader_module_creates.fetch_add(1, Ordering::Relaxed);
    let created = Arc::new(OwnedShaderModule {
        device: Arc::clone(device),
        key,
        module,
    });
    let (winner, loser) = {
        let mut modules = device.shader_modules.lock();
        if let Some(existing) = modules.get(&key).and_then(Weak::upgrade) {
            (existing, Some(created))
        } else {
            modules.insert(key, Arc::downgrade(&created));
            (created, None)
        }
    };
    drop(loser);
    Ok(winner)
}

/// Pure packing of Metal function constants + workgroup size into Vulkan
/// specialization data. GPU-free and unit tested.
pub(crate) fn pack_spec_data(
    workgroup_size: [u32; 3],
    workgroup_size_spec_ids: Option<[u32; 3]>,
    available: &[crate::ConstantJson],
    requested: &[(u32, ConstantValue)],
    threadgroup: &[(u32, u32)],
) -> Result<(Vec<vk::SpecializationMapEntry>, Vec<u8>)> {
    // clspv always emits spec constants 0..2 for the workgroup size (defaults 1,1,1).
    let wg_ids = workgroup_size_spec_ids.unwrap_or([0, 1, 2]);
    let mut data = Vec::with_capacity(16 + 4 * requested.len());
    let mut entries = Vec::with_capacity(3 + requested.len());
    for (i, id) in wg_ids.into_iter().enumerate() {
        entries.push(vk::SpecializationMapEntry {
            constant_id: id,
            offset: (i * 4) as u32,
            size: 4,
        });
    }
    data.extend_from_slice(&workgroup_size[0].to_le_bytes());
    data.extend_from_slice(&workgroup_size[1].to_le_bytes());
    data.extend_from_slice(&workgroup_size[2].to_le_bytes());

    for (index, value) in requested {
        let c = available.iter().find(|c| c.index == *index).ok_or_else(|| {
            Error::Invalid(format!(
                "function constant {index} is not declared by this kernel (declared: {:?})",
                available.iter().map(|c| c.index).collect::<Vec<_>>()
            ))
        })?;
        let ok = matches!(
            (c.ty, value),
            (ConstantType::Bool, ConstantValue::Bool(_))
                | (ConstantType::U32, ConstantValue::U32(_))
                | (ConstantType::I32, ConstantValue::I32(_))
                | (ConstantType::F32, ConstantValue::F32(_))
        );
        if !ok {
            return Err(Error::Invalid(format!(
                "function constant {index} is {:?} but a {value:?} was passed",
                c.ty
            )));
        }
        let off = data.len() as u32;
        match *value {
            ConstantValue::Bool(b) => data.extend_from_slice(&(b as u32).to_le_bytes()),
            ConstantValue::U32(v) => data.extend_from_slice(&v.to_le_bytes()),
            ConstantValue::I32(v) => data.extend_from_slice(&v.to_le_bytes()),
            ConstantValue::F32(v) => data.extend_from_slice(&v.to_le_bytes()),
        }
        entries.push(vk::SpecializationMapEntry { constant_id: c.spec_id, offset: off, size: 4 });
    }
    // Dynamic threadgroup memory lengths are raw spec constants specialised by
    // spec id. They are not Metal function constants and must not go through
    // the declared-constants table.
    for (spec_id, value) in threadgroup {
        let off = data.len() as u32;
        data.extend_from_slice(&value.to_le_bytes());
        entries.push(vk::SpecializationMapEntry { constant_id: *spec_id, offset: off, size: 4 });
    }
    Ok((entries, data))
}

unsafe fn create_pipeline(
    device: &Arc<DeviceInner>,
    library: &Arc<Library>,
    f: &FunctionJson,
    spv: &[u8],
    constants: &[(u32, ConstantValue)],
    threadgroup: &[(u32, u32)],
    key: PipelineKey,
) -> Result<Arc<Pipeline>> {
    let (spec_entries, spec_data) = pack_spec_data(
        f.workgroup_size,
        f.workgroup_size_spec_ids,
        &f.constants,
        constants,
        threadgroup,
    )?;
    let entry = std::ffi::CString::new(f.entry.as_str())
        .map_err(|_| Error::Invalid(format!("entry name {:?} has a NUL byte", f.entry)))?;

    let max_push = device.max_push_constants_size;
    let push_size = f.push.size;
    if push_size > max_push {
        return Err(Error::Unsupported(format!(
            "push constant block {push_size} bytes exceeds the device maximum {max_push}"
        )));
    }
    let rounded_push_size = if push_size > 0 {
        (push_size + 3) & !3 // range sizes are 4-byte multiples
    } else {
        0
    };

    let spec_info = vk::SpecializationInfo {
        map_entry_count: spec_entries.len() as u32,
        p_map_entries: spec_entries.as_ptr(),
        data_size: spec_data.len(),
        p_data: spec_data.as_ptr().cast(),
        ..Default::default()
    };

    let shared_module = get_or_create_shader_module(device, library, f, spv)?;

    let mut sorted_bindings: Vec<u32> = f.buffers.iter().map(|b| b.binding).collect();
    sorted_bindings.sort_unstable();
    let (desc_layout, layout) =
        device.layouts.lock().get_or_create(device, &sorted_bindings, rounded_push_size)?;

    let stage = vk::PipelineShaderStageCreateInfo {
        stage: vk::ShaderStageFlags::COMPUTE,
        module: shared_module.module,
        p_name: entry.as_ptr(),
        p_specialization_info: &spec_info,
        ..Default::default()
    };
    let pipeline = device
        .device
        .create_compute_pipelines(
            device.vk_pipeline_cache,
            &[vk::ComputePipelineCreateInfo {
                stage,
                layout,
                ..Default::default()
            }],
            None,
        )
        .map_err(|(_, e)| e)?[0];
    device.pipeline_cache_dirty.store(true, Ordering::Relaxed);
    #[cfg(feature = "test-hooks")]
    device.pipeline_compiles.fetch_add(1, Ordering::Relaxed);

    Ok(Arc::new(Pipeline {
        inner: PipelineInner {
            device: device.clone(),
            library: library.clone(),
            name: f.name.clone(),
            constants: constants.to_vec(),
            key,
            pipeline,
            layout,
            _module: shared_module,
            desc_layout,
            push_size,
            push_words: f.push.words.iter().map(|w| (w.arg, w.offset, w.size)).collect(),
            buffer_bindings: f.buffers.iter().map(|b| (b.arg, b.binding, b.set)).collect(),
            threadgroup: f.threadgroup.iter().map(|t| (t.arg, t.spec_id)).collect(),
            workgroup_size: f.workgroup_size,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConstantJson;

    fn c(index: u32, spec_id: u32, ty: ConstantType) -> ConstantJson {
        ConstantJson { index, spec_id, ty }
    }

    #[test]
    fn workgroup_size_is_always_packed_at_ids_0_to_2() {
        let (entries, data) = pack_spec_data([32, 4, 1], None, &[], &[], &[]).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(data[8..12].try_into().unwrap()), 1);
        assert!(entries[..3].iter().all(|e| e.size == 4));
        assert_eq!(entries[0].constant_id, 0);
        assert_eq!(entries[1].constant_id, 1);
        assert_eq!(entries[2].constant_id, 2);
    }

    #[test]
    fn constants_pack_after_the_workgroup_block() {
        let available = [c(0, 7, ConstantType::F32), c(3, 9, ConstantType::I32)];
        let (entries, data) = pack_spec_data(
            [1, 1, 1],
            None,
            &available,
            &[(3, ConstantValue::I32(-5)), (0, ConstantValue::F32(1.5))],
            &[],
        )
        .unwrap();
        assert_eq!(entries.len(), 5);
        assert_eq!(u32::from_le_bytes(data[12..16].try_into().unwrap()), -5i32 as u32);
        assert_eq!(f32::from_le_bytes(data[16..20].try_into().unwrap()), 1.5);
        assert_eq!(entries[3].constant_id, 9);
        assert_eq!(entries[3].offset, 12);
        assert_eq!(entries[4].constant_id, 7);
        assert_eq!(entries[4].offset, 16);
    }

    #[test]
    fn unknown_or_mistyped_constants_are_clear_errors() {
        let available = [c(0, 7, ConstantType::F32)];
        let e = pack_spec_data([1, 1, 1], None, &available, &[(5, ConstantValue::U32(1))], &[])
            .unwrap_err()
            .to_string();
        assert!(e.contains("not declared"), "{e}");
        assert!(e.contains("5"), "{e}");
        let e = pack_spec_data([1, 1, 1], None, &available, &[(0, ConstantValue::U32(1))], &[])
            .unwrap_err()
            .to_string();
        assert!(e.contains("F32") && e.contains("U32"), "{e}");
    }

    #[test]
    fn threadgroup_lengths_pack_by_spec_id_after_the_constants() {
        let available = [c(0, 7, ConstantType::F32)];
        let (entries, data) = pack_spec_data(
            [1, 1, 1],
            None,
            &available,
            &[(0, ConstantValue::F32(2.0))],
            &[(11, 256), (12, 64)],
        )
        .unwrap();
        assert_eq!(entries.len(), 6);
        assert_eq!(data.len(), 24);
        assert_eq!((entries[4].constant_id, entries[4].offset), (11, 16));
        assert_eq!((entries[5].constant_id, entries[5].offset), (12, 20));
        assert_eq!(u32::from_le_bytes(data[16..20].try_into().unwrap()), 256);
        assert_eq!(u32::from_le_bytes(data[20..24].try_into().unwrap()), 64);
        // A threadgroup id that is not a declared constant index is still accepted.
        assert!(pack_spec_data([1, 1, 1], None, &[], &[], &[(99, 8)]).is_ok());
    }

    #[test]
    fn pipeline_key_canonicalizes_order_and_distinguishes_bits_and_types() {
        let a = PipelineKey::new(
            1,
            "k",
            &[(3, ConstantValue::I32(-5)), (0, ConstantValue::F32(1.5))],
            &[(12, 64), (11, 256)],
        );
        let b = PipelineKey::new(
            1,
            "k",
            &[(0, ConstantValue::F32(1.5)), (3, ConstantValue::I32(-5))],
            &[(11, 256), (12, 64)],
        );
        assert_eq!(a, b, "permuted constant and threadgroup orders must match");

        // Signed zero, type tags, library ids, function names, and duplicate indices stay distinct.
        assert_ne!(
            PipelineKey::new(1, "k", &[(0, ConstantValue::F32(0.0))], &[]),
            PipelineKey::new(1, "k", &[(0, ConstantValue::F32(-0.0))], &[])
        );
        assert_ne!(
            PipelineKey::new(1, "k", &[(0, ConstantValue::Bool(true))], &[]),
            PipelineKey::new(1, "k", &[(0, ConstantValue::U32(1))], &[])
        );
        assert_ne!(
            PipelineKey::new(1, "k", &[(0, ConstantValue::I32(-1))], &[]),
            PipelineKey::new(1, "k", &[(0, ConstantValue::U32(u32::MAX))], &[])
        );
        assert_ne!(
            PipelineKey::new(1, "k", &[], &[]),
            PipelineKey::new(2, "k", &[], &[])
        );
        assert_ne!(
            PipelineKey::new(1, "k1", &[], &[]),
            PipelineKey::new(1, "k2", &[], &[])
        );
        assert_ne!(
            PipelineKey::new(1, "k", &[(0, ConstantValue::U32(1)), (0, ConstantValue::U32(2))], &[]),
            PipelineKey::new(1, "k", &[(0, ConstantValue::U32(1))], &[])
        );
    }

    #[test]
    fn retention_deduplicates_and_evicts_oldest_at_cap() {
        let mut ring = PipelineRetention::new(2);
        let a = Arc::new(1u32);
        let b = Arc::new(2u32);
        let c = Arc::new(3u32);

        assert!(ring.retain(&a).is_none());
        assert!(ring.retain(&a).is_none(), "duplicate retain must not consume a second slot");
        assert!(ring.retain(&b).is_none());
        assert_eq!(ring.order.len(), 2);
        assert_eq!(ring.present.len(), 2);

        let evicted = ring.retain(&c).expect("third distinct item evicts oldest");
        assert!(Arc::ptr_eq(&evicted, &a));
        assert_eq!(ring.order.len(), 2);
        assert_eq!(ring.present.len(), 2);

        // Re-retaining `a` after eviction works cleanly (its pointer was removed from `present`).
        let evicted2 = ring.retain(&a).expect("re-retaining evicts b");
        assert!(Arc::ptr_eq(&evicted2, &b));
    }
}
