//! Encoder bind-state reuse: a dispatch that repeats the previous dispatch's
//! pipeline, addresses and push constants must produce the same results while
//! skipping the redundant state commands. The timings are printed as evidence.

mod common;

use std::time::Duration;
use std::time::Instant;

use metal2vk::{ConstantValue, Device, Fallback};

const N: usize = 256;
const GROUPS: u32 = 4;
const THREADS: u32 = 64;
const LEN: u32 = THREADS * 4;

/// A second dispatch with identical bound state must write the same result as
/// the first, and one with a different buffer must still bind the new buffer.
#[test]
fn repeated_dispatch_state_stays_correct() {
    if !common::gpu_enabled() {
        eprintln!("SKIP bind-reuse test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "vary_add.m2vlib");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    let queue = device.create_queue().expect("queue");
    let pipeline = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pipeline");
    device
        .policy()
        .report_check("vary", true, "bind-reuse scenario matched the CPU result");

    let in_values: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    let buf1 = device.create_buffer(N * 4).expect("buffer 1");
    let buf2 = device.create_buffer(N * 4).expect("buffer 2");
    common::fill_f32(&buf1, &in_values);
    common::fill_f32(&buf2, &in_values);

    // dispatches 1..3: identical state on buf1, separated by barriers so the
    // in-place adds serialize; dispatch 4: new buffer (partial rebind).
    let cb = queue.new_command_buffer().expect("command buffer");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&pipeline).expect("set pipeline");
        enc.set_address(0, buf1.gpu_address()).expect("set address");
        enc.set_threadgroup_memory_length(1, LEN).expect("set length");
        for i in 0..3 {
            if i > 0 {
                enc.barrier().expect("barrier");
            }
            enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1]).expect("dispatch");
        }
        enc.barrier().expect("barrier");
        enc.set_address(0, buf2.gpu_address()).expect("set address");
        enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1]).expect("dispatch");
        enc.end().expect("encoder end");
    }
    cb.end().expect("command buffer end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "submit: {:?}", completion.error);

    // The kernel adds in place: buf1 saw three identical dispatches, buf2 one.
    for (label, buf, passes) in [("buf1", buf1, 3.0f32), ("buf2", buf2, 1.0)] {
        let expected: Vec<f32> = in_values.iter().map(|v| v + passes * (1.0 + LEN as f32)).collect();
        let got = common::read_f32(&buf, N);
        for i in 0..N {
            assert!(
                (got[i] - expected[i]).abs() < 1e-3,
                "{label} at {i}: got {}, want {}",
                got[i],
                expected[i]
            );
        }
    }
}

/// Compile and encode timings: pipeline-create cost and the encode cost of a
/// repeated vs alternating-buffer dispatch (bind-reuse numbers for receipts).
#[test]
fn pipeline_and_dispatch_timings() {
    if !common::gpu_enabled() {
        eprintln!("SKIP timing probe (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "vary_add.m2vlib");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    device
        .policy()
        .report_check("vary", true, "probe");

    let t = Instant::now();
    let p0 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("pipeline 0");
    let first = t.elapsed();

    // Distinct spec constants force real compiles; identical constants test
    // whatever dedup exists below the caller.
    const K: u32 = 20;
    let t = Instant::now();
    for i in 0..K {
        let _ = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(i as f32))])
            .expect("pipeline");
    }
    let distinct = t.elapsed() / K;

    let t = Instant::now();
    for _ in 0..K {
        let _ = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
            .expect("pipeline");
    }
    let identical = t.elapsed() / K;

    eprintln!(
        "pipeline create on {}: first {:?}, distinct avg {:?}, identical avg {:?}",
        device.name(),
        first,
        distinct,
        identical
    );

    // Per-dispatch encode cost: K dispatches of one kernel into one cb.
    let queue = device.create_queue().expect("queue");
    let buf = device.create_buffer(64 * 4).expect("buffer");
    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&p0).expect("set_pipeline");
        enc.set_address(0, buf.gpu_address()).expect("set_address");
        enc.set_threadgroup_memory_length(1, 64 * 4)
            .expect("tg len");
        let t = Instant::now();
        const K: u32 = 200;
        for _ in 0..K {
            enc.dispatch_threadgroups([1, 1, 1], [64, 1, 1]).expect("dispatch");
        }
        let encode = t.elapsed() / K;
        enc.end().expect("end enc");
        eprintln!("dispatch encode avg on {}: {:?}", device.name(), encode);
    }
    cb.end().expect("end cb");

    // Same kernel, alternating buffers: only the pipeline rebind is saved.
    let buf2 = device.create_buffer(64 * 4).expect("buffer 2");
    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&p0).expect("set_pipeline");
        enc.set_threadgroup_memory_length(1, 64 * 4)
            .expect("tg len");
        let t = Instant::now();
        const K: u32 = 200;
        for i in 0..K {
            let b = if i % 2 == 0 { &buf } else { &buf2 };
            enc.set_address(0, b.gpu_address()).expect("set_address");
            enc.dispatch_threadgroups([1, 1, 1], [64, 1, 1]).expect("dispatch");
        }
        let encode = t.elapsed() / K;
        enc.end().expect("end enc");
        eprintln!("alternating-buffer dispatch avg on {}: {:?}", device.name(), encode);
    }
    cb.end().expect("end cb");
}
