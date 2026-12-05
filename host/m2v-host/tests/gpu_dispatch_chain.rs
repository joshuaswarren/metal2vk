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
