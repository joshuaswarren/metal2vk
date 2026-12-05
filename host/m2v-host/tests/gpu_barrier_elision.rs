//! Barrier elision: a barrier() with no writes recorded since the last one
//! orders nothing and is a spec no-op, so the encoder skips the driver call.
//! Real barriers (writes pending) must still serialize. Skips unless M2V_GPU=1.

use std::time::{Duration, Instant};

use metal2vk::Device;

mod common;

#[test]
fn redundant_barriers_stay_correct_and_cheap() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", metal2vk::Fallback::Cpu("cpu_add_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("pipeline add_scalar");
    const N: usize = 256;
    let buf = device.create_buffer(N * 4).expect("buf");
    common::fill_f32(&buf, &vec![1.0f32; N]);

    // Real barriers between dependent dispatches, plus redundant extra
    // barriers that carry no writes and should be elided by the encoder.
    // add_scalar(a, out, k): out[i] = a[i] + k; same buffer in/out adds 5/pass.
    let cb = queue.new_command_buffer().expect("cb");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("encoder");
        // First barrier of the cb always records (may order prior submits).
        enc.barrier().expect("barrier before writes");
        for _ in 0..4 {
            enc.set_pipeline(&p).expect("pipeline");
            enc.set_address(0, buf.gpu_address()).expect("address 0");
            enc.set_address(1, buf.gpu_address()).expect("address 1");
            enc.set_bytes(2, &5.0f32.to_le_bytes()).expect("k");
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1]).expect("dispatch");
            enc.barrier().expect("real barrier");
            // Three defensive barriers in a row: two carry no writes.
            enc.barrier().expect("redundant barrier 1");
            enc.barrier().expect("redundant barrier 2");
        }
        enc.end().expect("enc end");
    }
    let encode = t.elapsed();
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    // 4 serialized passes of +5 on top of 1.0 — only correct if the real
    // barriers still serialized each dispatch before the next read it.
    assert_eq!(common::read_f32(&buf, N), vec![21.0f32; N]);
    eprintln!(
        "encode 4 dispatches + 13 barrier() calls on {}: {encode:?}",
        device.name()
    );

    // K barriers with no writes at all: the first records, the rest elide.
    const K: usize = 50;
    let cb = queue.new_command_buffer().expect("cb2");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("encoder");
        for _ in 0..K {
            enc.barrier().expect("redundant barrier");
        }
        enc.end().expect("enc end");
    }
    let elided = t.elapsed() / K as u32;
    cb.end().expect("cb2 end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    eprintln!("redundant barrier encode avg on {}: {elided:?}", device.name());
}

/// The first barrier() of a command buffer must always reach the driver: it
/// may order writes recorded by an earlier command buffer submitted to the
/// same queue, which the encoder's per-cb write flag cannot see. Regression
/// test for eliding that barrier — verified via the test-hooks counter plus
/// a producer/consumer readback. Needs --features test-hooks.
#[test]
fn first_barrier_orders_prior_command_buffers() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    assert!(
        cfg!(feature = "test-hooks"),
        "needs --features test-hooks (barrier counter)"
    );
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", metal2vk::Fallback::Cpu("cpu_add_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("pipeline add_scalar");
    const N: usize = 256;
    let buf = device.create_buffer(N * 4).expect("buf");
    common::fill_f32(&buf, &vec![1.0f32; N]);

    // CB1 produces: one in-place add_scalar pass, 1.0 -> 6.0.
    let cb1 = queue.new_command_buffer().expect("cb1");
    {
        let mut enc = cb1.begin().expect("encoder");
        enc.set_pipeline(&p).expect("pipeline");
        enc.set_address(0, buf.gpu_address()).expect("address 0");
        enc.set_address(1, buf.gpu_address()).expect("address 1");
        enc.set_bytes(2, &5.0f32.to_le_bytes()).expect("k");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("dispatch");
        enc.end().expect("enc end");
    }
    cb1.end().expect("cb1 end");
    let completion = common::submit_and_wait(&queue, &[&cb1], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);

    // CB2 consumes: this encoder records no writes before barrier(), so an
    // encoder-local flag would elide it — but it orders CB1's writes.
    let cb2 = queue.new_command_buffer().expect("cb2");
    {
        let mut enc = cb2.begin().expect("encoder");
        enc.barrier().expect("first barrier");
        #[cfg(feature = "test-hooks")]
        assert_eq!(
            enc.barriers_recorded(),
            1,
            "first barrier of a command buffer must always record"
        );
        // The immediate second barrier still carries no writes: elided.
        enc.barrier().expect("second barrier");
        #[cfg(feature = "test-hooks")]
        assert_eq!(enc.barriers_recorded(), 1, "no-write barrier should elide");
        enc.set_pipeline(&p).expect("pipeline");
        enc.set_address(0, buf.gpu_address()).expect("address 0");
        enc.set_address(1, buf.gpu_address()).expect("address 1");
        enc.set_bytes(2, &5.0f32.to_le_bytes()).expect("k");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("dispatch");
        enc.end().expect("enc end");
    }
    cb2.end().expect("cb2 end");
    let completion = common::submit_and_wait(&queue, &[&cb2], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    // Producer 6.0 + consumer pass 5.0 — the consumer must have seen CB1's
    // writes to land on 11.0.
    assert_eq!(common::read_f32(&buf, N), vec![11.0f32; N]);
}
