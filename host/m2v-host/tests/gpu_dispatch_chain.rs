//! Variant-cache lookup: dispatches alternating between pipelines with
//! dynamic threadgroup lengths resolve through the queue's variant cache on
//! every call. Asserts correct results across the churn (the cache must key
//! on the base pipeline + length list, not insertion order) and prints the
//! per-dispatch encode cost. Skips unless M2V_GPU=1.

use std::time::{Duration, Instant};

use metal2vk::{ConstantValue, Device, Fallback};

mod common;

#[test]
fn alternating_variant_dispatches_resolve_correctly() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");
    let library = common::load(&device, "vary_add.m2vlib");
    let p1 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pipeline k=1");
    let p2 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(2.0))])
        .expect("pipeline k=2");
    const N: usize = 256;
    const LEN: u32 = 64;
    let bufs: Vec<_> = (0..4)
        .map(|_| device.create_buffer(N * 4).expect("buf"))
        .collect();
    for b in &bufs {
        common::fill_f32(b, &vec![1.0f32; N]);
    }

    // 10 alternating dispatches per cb; barriers after every third keep each
    // buffer's dependent passes serialized. vary: out[i] = in[i] + k + len.
    let cb = queue.new_command_buffer().expect("cb");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("enc");
        for i in 0..10usize {
            let p = if i % 2 == 0 { &p1 } else { &p2 };
            enc.set_pipeline(p).expect("pipeline");
            enc.set_address(0, bufs[i % 4].gpu_address()).expect("address");
            enc.set_threadgroup_memory_length(1, LEN).expect("len");
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
                .expect("dispatch");
            if i % 3 == 2 {
                enc.barrier().expect("barrier");
            }
        }
        enc.end().expect("enc end");
    }
    let encode = t.elapsed();
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);

    // Each buffer's passes: buf0 i=0,4,8 (k=1 x3), buf1 i=1,5,9 (k=2 x3),
    // buf2 i=2,6 (k=1 x2), buf3 i=3,7 (k=2 x2).
    let want: Vec<(usize, f32)> = vec![
        (0, 1.0 + 3.0 * (1.0 + LEN as f32)),
        (1, 1.0 + 3.0 * (2.0 + LEN as f32)),
        (2, 1.0 + 2.0 * (1.0 + LEN as f32)),
        (3, 1.0 + 2.0 * (2.0 + LEN as f32)),
    ];
    for (i, v) in want {
        assert_eq!(common::read_f32(&bufs[i], N), vec![v; N], "buf {i}");
    }
    eprintln!("10 alternating-variant dispatches encode on {}: {encode:?}", device.name());
}

/// A failed bind must invalidate the bound-state signature: after
/// cmd_bind_pipeline(p2) is recorded and bind_descriptors fails, a stale
/// signature for p1 would make the next p1 dispatch skip re-binding — the cb
/// still holds p2, so the wrong kernel runs.
#[test]
fn failed_bind_forces_rebind() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");
    let library = common::load(&device, "vary_add.m2vlib");
    let p1 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pipeline k=1");
    let p2 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(2.0))])
        .expect("pipeline k=2");
    const N: usize = 256;
    const LEN: u32 = 64;
    let buf = device.create_buffer(N * 4).expect("buf");
    common::fill_f32(&buf, &vec![1.0f32; N]);

    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("enc");
        // Dispatch p1: bound sig now describes the v1 variant.
        enc.set_pipeline(&p1).expect("pipeline");
        enc.set_address(0, buf.gpu_address()).expect("address");
        enc.set_threadgroup_memory_length(1, LEN).expect("len");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("dispatch p1");
        // Serialise the in-place buffer: the p1 passes are dependent.
        enc.barrier().expect("barrier");
        // p2 + an address that resolves to nothing: cmd_bind_pipeline(p2)
        // records, then bind_descriptors fails on map.resolve. The length is
        // re-set because set_pipeline clears it.
        enc.set_pipeline(&p2).expect("pipeline");
        enc.set_address(0, 0xdead_0000).expect("address");
        enc.set_threadgroup_memory_length(1, LEN).expect("len");
        assert!(
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
                .is_err(),
            "dispatch with unresolvable address must fail"
        );
        // Back to p1 with a real address. If the failed bind left the stale
        // sig, this skips cmd_bind_pipeline and runs p2's kernel (+66) instead
        // of p1's (+65).
        enc.set_pipeline(&p1).expect("pipeline");
        enc.set_address(0, buf.gpu_address()).expect("address");
        enc.set_threadgroup_memory_length(1, LEN).expect("len");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("dispatch p1 again");
        enc.end().expect("enc end");
    }
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    // Two real p1 passes of +65; a stale signature reads back 1+65+66 = 132.
    assert_eq!(common::read_f32(&buf, N), vec![131.0f32; N]);
}

/// Switching between variants of one base pipeline with unchanged addresses
/// must not re-bind descriptors: the variants' set-0 layouts are identically
/// defined, so the pushed/bound descriptors persist. The counter proves the
/// skip; the readback proves both kernels still saw the right buffer.
/// Needs --features test-hooks. Skips unless M2V_GPU=1.
#[test]
fn variant_switch_skips_descriptor_rebind() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    assert!(
        cfg!(feature = "test-hooks"),
        "needs --features test-hooks (descriptor_binds counter)"
    );
    let device = Device::new().expect("device");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");
    let library = common::load(&device, "vary_add.m2vlib");
    let p1 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pipeline k=1");
    let p2 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(2.0))])
        .expect("pipeline k=2");
    const N: usize = 256;
    const LEN: u32 = 64;
    let buf = device.create_buffer(N * 4).expect("buf");
    common::fill_f32(&buf, &vec![1.0f32; N]);

    let cb = queue.new_command_buffer().expect("cb");
    #[cfg(feature = "test-hooks")]
    let binds;
    {
        let mut enc = cb.begin().expect("enc");
        for p in [&p1, &p2, &p1, &p2] {
            enc.set_pipeline(p).expect("pipeline");
            enc.set_address(0, buf.gpu_address()).expect("address");
            enc.set_threadgroup_memory_length(1, LEN).expect("len");
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
                .expect("dispatch");
            enc.barrier().expect("barrier");
        }
        #[cfg(feature = "test-hooks")]
        {
            binds = enc.descriptor_binds();
        }
        enc.end().expect("enc end");
    }
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    #[cfg(feature = "test-hooks")]
    assert_eq!(
        binds, 1,
        "variant switches with unchanged addresses must not re-bind"
    );
    // 1.0 + (1+64) + (2+64) + (1+64) + (2+64) = 263; only correct if every
    // variant still saw buf's data through the persisted descriptors.
    assert_eq!(common::read_f32(&buf, N), vec![263.0f32; N]);

    // Steady-state cost of the skipped rebind path.
    let cb = queue.new_command_buffer().expect("timing cb");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("enc");
        for i in 0..200usize {
            let p = if i % 2 == 0 { &p1 } else { &p2 };
            enc.set_pipeline(p).expect("pipeline");
            enc.set_address(0, buf.gpu_address()).expect("address");
            enc.set_threadgroup_memory_length(1, LEN).expect("len");
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
                .expect("dispatch");
            enc.barrier().expect("barrier");
        }
        enc.end().expect("enc end");
    }
    let per_dispatch = t.elapsed() / 200;
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    eprintln!(
        "variant-switch same-address encode on {}: {per_dispatch:?}/dispatch",
        device.name()
    );
}
