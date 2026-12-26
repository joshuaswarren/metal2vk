//! Device-level pipeline cache: `VkPipelineCache`, shared `VkShaderModule` and
//! layouts, canonical compiled-pipeline deduplication across `Device::create_pipeline`
//! and multi-queue `Encoder::resolve_pipeline`, policy-gate preservation, and
//! optional `M2V_PIPELINE_CACHE` disk persistence.
//!
//! Skips GPU cases unless `M2V_GPU=1`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use metal2vk::{ConstantValue, Device, Error, Fallback, Library};

const N: usize = 256;
const GROUPS: u32 = 4;
const THREADS: u32 = 64;
const LEN_64: u32 = 64;
const LEN_128: u32 = 128;

fn want_vary(input: &[f32], k: f32, len: u32) -> Vec<f32> {
    input.iter().map(|v| v + k + len as f32).collect()
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() < 1e-3 * w.abs().max(1.0),
            "{label} at {i}: got {g}, want {w}"
        );
    }
}

fn run_vary(
    device: &Arc<Device>,
    queue: &Arc<metal2vk::Queue>,
    pipeline: &Arc<metal2vk::Pipeline>,
    input: &[f32],
    tg_len: u32,
) -> Vec<f32> {
    let buf = device.create_buffer(N * 4).expect("buffer");
    common::fill_f32(&buf, input);
    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("enc");
        enc.set_pipeline(pipeline).expect("set_pipeline");
        enc.set_address(0, buf.gpu_address()).expect("set_address");
        enc.set_threadgroup_memory_length(1, tg_len).expect("tg len");
        enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1])
            .expect("dispatch");
        enc.end().expect("enc end");
    }
    cb.end().expect("cb end");
    let c = common::submit_and_wait(queue, &[&cb], Duration::from_secs(60));
    assert!(c.error.is_none(), "GPU error: {:?}", c.error);
    common::read_f32(&buf, N)
}

#[test]
fn cached_create_deduplicates_and_preserves_parity() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "vary_add.m2vlib");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");

    let p1 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("p1");
    let p1_again = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("p1_again");
    assert!(
        Arc::ptr_eq(&p1, &p1_again),
        "identical create_pipeline calls must return the cached Arc<Pipeline>"
    );

    // Dropping caller references still hits the outer Device retention ring.
    drop(p1_again);
    {
        let temp = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(5.0))])
            .expect("temp 5.0");
        drop(temp);
    }
    #[cfg(feature = "test-hooks")]
    let compiles_before_recreate = device.pipeline_compiles();
    let p5 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(5.0))])
        .expect("p5 recreate");
    #[cfg(feature = "test-hooks")]
    assert_eq!(
        device.pipeline_compiles(),
        compiles_before_recreate,
        "dropped recent pipeline must hit retention cache without recompiling"
    );

    // Distinct constants (including +0.0 vs -0.0) stay distinct while sharing
    // the single VkShaderModule and single VkPipelineLayout.
    let p_pos0 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(0.0))])
        .expect("+0.0");
    let p_neg0 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(-0.0))])
        .expect("-0.0");
    assert!(!Arc::ptr_eq(&p_pos0, &p_neg0), "+0.0 and -0.0 must stay distinct");
    assert!(!Arc::ptr_eq(&p1, &p5), "1.0 and 5.0 must stay distinct");

    #[cfg(feature = "test-hooks")]
    {
        assert_eq!(
            device.shader_module_creates(),
            1,
            "all specializations of one SPIR-V blob must share one VkShaderModule"
        );
        assert_eq!(
            device.pipeline_layout_creates(),
            1,
            "all specializations of one kernel must share one VkPipelineLayout"
        );
        assert!(device.pipeline_cache_hits() >= 2);
    }

    let input: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    assert_close("k=1.0", &run_vary(&device, &queue, &p1, &input, LEN_64), &want_vary(&input, 1.0, LEN_64));
    assert_close("k=5.0", &run_vary(&device, &queue, &p5, &input, LEN_64), &want_vary(&input, 5.0, LEN_64));
    assert_close("k=+0.0", &run_vary(&device, &queue, &p_pos0, &input, LEN_64), &want_vary(&input, 0.0, LEN_64));
    assert_close("k=-0.0", &run_vary(&device, &queue, &p_neg0, &input, LEN_64), &want_vary(&input, -0.0, LEN_64));
}

#[test]
fn cross_queue_threadgroup_variants_share_compiled_pipeline() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "vary_add.m2vlib");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let q1 = device.create_queue().expect("q1");
    let q2 = device.create_queue().expect("q2");
    let p = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(3.0))])
        .expect("pipeline");

    let input: Vec<f32> = (0..N).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let out1_64 = run_vary(&device, &q1, &p, &input, LEN_64);
    let out1_128 = run_vary(&device, &q1, &p, &input, LEN_128);
    assert_close("q1 len=64", &out1_64, &want_vary(&input, 3.0, LEN_64));
    assert_close("q1 len=128", &out1_128, &want_vary(&input, 3.0, LEN_128));

    #[cfg(feature = "test-hooks")]
    let compiles_after_q1 = device.pipeline_compiles();
    let out2_64 = run_vary(&device, &q2, &p, &input, LEN_64);
    let out2_128 = run_vary(&device, &q2, &p, &input, LEN_128);
    assert_close("q2 len=64", &out2_64, &want_vary(&input, 3.0, LEN_64));
    assert_close("q2 len=128", &out2_128, &want_vary(&input, 3.0, LEN_128));
    #[cfg(feature = "test-hooks")]
    assert_eq!(
        device.pipeline_compiles(),
        compiles_after_q1,
        "second queue must hit device pipeline cache for already-compiled threadgroup variants"
    );
}

#[test]
fn distinct_libraries_and_failed_policy_never_collide_or_bypass_gate() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let bytes = std::fs::read(common::fixture("vary_add.m2vlib")).expect("read fixture");
    let lib_a = Library::from_bytes(&device, &bytes).expect("lib_a");
    let lib_b = Library::from_bytes(&device, &bytes).expect("lib_b");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));

    let pa = device
        .create_pipeline(&lib_a, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pa");
    let pb = device
        .create_pipeline(&lib_b, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pb");
    assert!(
        !Arc::ptr_eq(&pa, &pb),
        "distinct Library instances must keep distinct cache keys"
    );

    // Marking the kernel Failed in policy must immediately refuse future
    // create_pipeline calls even when an entry is already warm in the cache.
    device
        .policy()
        .report_check("vary", false, "simulated mismatch");
    match device.create_pipeline(&lib_a, "vary", &[(0, ConstantValue::F32(1.0))]) {
        Err(Error::Refused(msg)) => assert!(msg.contains("vary"), "unexpected refusal: {msg}"),
        Err(other) => panic!("expected Error::Refused after policy failure, got Err({other:?})"),
        Ok(_) => panic!("expected Error::Refused after policy failure, got cached Ok(Pipeline)"),
    }
}

#[test]
fn shared_layouts_and_duplicate_handles_elide_encoder_binds() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", Fallback::Cpu("cpu_add".into()));
    device
        .policy()
        .set_fallback("mul_scalar", Fallback::Cpu("cpu_mul".into()));
    let queue = device.create_queue().expect("queue");

    let p_add_1 = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("add 1");
    let p_add_2 = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("add 2");
    let p_mul = device
        .create_pipeline(&library, "mul_scalar", &[])
        .expect("mul");
    assert!(Arc::ptr_eq(&p_add_1, &p_add_2));
    assert!(!Arc::ptr_eq(&p_add_1, &p_mul));
    #[cfg(feature = "test-hooks")]
    assert_eq!(
        device.pipeline_layout_creates(),
        1,
        "add_scalar and mul_scalar share identical bindings + push size and must share one VkPipelineLayout"
    );

    let input = device.create_buffer(N * 4).expect("in");
    let out = device.create_buffer(N * 4).expect("out");
    let vals: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    common::fill_f32(&input, &vals);
    common::fill_f32(&out, &vec![0.0f32; N]);

    let cb = queue.new_command_buffer().expect("cb");
    #[cfg(feature = "test-hooks")]
    let (binds, pushes);
    {
        let mut enc = cb.begin().expect("enc");
        for p in [&p_add_1, &p_add_2, &p_add_1, &p_add_2] {
            enc.set_pipeline(p).expect("set_pipeline");
            enc.set_address(0, input.gpu_address()).expect("arg 0");
            enc.set_address(1, out.gpu_address()).expect("arg 1");
            enc.set_bytes(2, &4.0f32.to_le_bytes()).expect("arg 2");
            enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1])
                .expect("dispatch");
            enc.barrier().expect("barrier");
        }
        #[cfg(feature = "test-hooks")]
        {
            binds = enc.descriptor_binds();
            pushes = enc.pushes_recorded();
        }
        enc.end().expect("enc end");
    }
    cb.end().expect("cb end");
    let c = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(c.error.is_none(), "GPU error: {:?}", c.error);
    #[cfg(feature = "test-hooks")]
    {
        assert_eq!(binds, 1);
        assert_eq!(pushes, 1);
    }
    let want: Vec<f32> = vals.iter().map(|v| v + 4.0).collect();
    assert_close("add_scalar", &common::read_f32(&out, N), &want);
}

#[test]
fn concurrent_create_pipeline_returns_identical_arcs_and_valid_results() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "vary_add.m2vlib");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");

    let handles: Vec<_> = (0..8u32)
        .map(|tid| {
            let dev = Arc::clone(&device);
            let lib = Arc::clone(&library);
            std::thread::spawn(move || {
                let mut out = Vec::new();
                for k in 0..4u32 {
                    let val = ((tid + k) % 4) as f32 + 1.0;
                    let p = dev
                        .create_pipeline(&lib, "vary", &[(0, ConstantValue::F32(val))])
                        .expect("concurrent create_pipeline");
                    out.push((val as u32, p));
                }
                out
            })
        })
        .collect();

    let mut by_k: std::collections::HashMap<u32, Arc<metal2vk::Pipeline>> =
        std::collections::HashMap::new();
    for h in handles {
        for (k, p) in h.join().expect("worker panicked") {
            let first = by_k.entry(k).or_insert_with(|| Arc::clone(&p));
            assert!(
                Arc::ptr_eq(first, &p),
                "concurrent threads compiling k={k} must converge on one Arc<Pipeline>"
            );
        }
    }

    let input: Vec<f32> = (0..N).map(|i| i as f32).collect();
    for (k, p) in by_k {
        assert_close(
            &format!("concurrent k={k}"),
            &run_vary(&device, &queue, &p, &input, LEN_64),
            &want_vary(&input, k as f32, LEN_64),
        );
    }
}

#[test]
fn child_disk_pipeline_cache_and_validation() {
    if !common::is_child("child_disk_pipeline_cache_and_validation") {
        return;
    }
    let cache_path = std::env::var("M2V_PIPELINE_CACHE").expect("M2V_PIPELINE_CACHE set by parent");
    let input: Vec<f32> = (0..N).map(|i| i as f32 + 2.0).collect();

    // Run 1: cold compile -> drop Device -> writes cache file atomically.
    {
        let device = Device::new().expect("device 1");
        let library = common::load(&device, "vary_add.m2vlib");
        device
            .policy()
            .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
        let queue = device.create_queue().expect("queue 1");
        let p = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(7.0))])
            .expect("p 1");
        assert_close("cold", &run_vary(&device, &queue, &p, &input, LEN_64), &want_vary(&input, 7.0, LEN_64));
    }
    let bytes = std::fs::read(&cache_path).expect("pipeline cache file should be saved on Device drop");
    assert!(!bytes.is_empty(), "saved pipeline cache file should be non-empty");

    // Run 2: warm cache load -> exact parity.
    {
        let device = Device::new().expect("device 2");
        let library = common::load(&device, "vary_add.m2vlib");
        device
            .policy()
            .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
        let queue = device.create_queue().expect("queue 2");
        let p = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(7.0))])
            .expect("p 2");
        assert_close("warm", &run_vary(&device, &queue, &p, &input, LEN_64), &want_vary(&input, 7.0, LEN_64));
    }

    // Run 3: corrupt cache file -> graceful fallback to empty cache -> exact parity.
    std::fs::write(&cache_path, b"corrupt_pipeline_cache_bytes").expect("write corrupt cache");
    {
        let device = Device::new().expect("device 3");
        let library = common::load(&device, "vary_add.m2vlib");
        device
            .policy()
            .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
        let queue = device.create_queue().expect("queue 3");
        let p = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(7.0))])
            .expect("p 3");
        assert_close("corrupt fallback", &run_vary(&device, &queue, &p, &input, LEN_64), &want_vary(&input, 7.0, LEN_64));
    }
}

#[test]
fn disk_pipeline_cache_round_trip_and_clean_validation() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "m2v-pcache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cache_file = dir.join("vk-cache.bin");
    let cache_str = cache_file.to_string_lossy().into_owned();

    let outcome = common::run_child(
        "child_disk_pipeline_cache_and_validation",
        &[("M2V_PIPELINE_CACHE", &cache_str), ("M2V_VALIDATION", "1")],
        Duration::from_secs(120),
    );
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("read_dir")
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(!outcome.timed_out, "child timed out:\n{}", outcome.output);
    assert!(outcome.success, "child failed:\n{}", outcome.output);
    assert_eq!(
        entries,
        vec!["vk-cache.bin".to_string()],
        "atomic save must not leave temp files behind"
    );

    let pipeline_validation_errors: Vec<&str> = outcome
        .output
        .lines()
        .filter(|l| {
            l.contains("m2v-validation:")
                && (l.contains("VkPipeline")
                    || l.contains("VkShaderModule")
                    || l.contains("VkDescriptorSetLayout"))
        })
        .collect();
    assert!(
        pipeline_validation_errors.is_empty(),
        "pipeline cache reported Vulkan validation errors:\n{}",
        pipeline_validation_errors.join("\n")
    );
}
