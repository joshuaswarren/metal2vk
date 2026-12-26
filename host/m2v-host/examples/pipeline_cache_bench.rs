//! Matched-API benchmark driver for `m2v-host` pipeline creation, cross-queue
//! dynamic threadgroup specialization, and duplicate-handle encoder bind reuse.
//!
//! Uses only the stable public `metal2vk` API so the exact same source compiles
//! cleanly against both baseline (`origin/main`) and candidate commits. Prints
//! one JSON object with device identity, per-workload timings in microseconds,
//! and an independent bit-exact FNV-1a digest of every GPU readback buffer.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use metal2vk::{ConstantValue, Device, Fallback, Library};

const N: usize = 256;
const GROUPS: u32 = 4;
const THREADS: u32 = 64;

fn fnv1a_f32_words(acc: &mut u64, values: &[f32]) {
    for &v in values {
        for b in v.to_bits().to_le_bytes() {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x100000001b3);
        }
    }
}

fn fill_f32(buf: &metal2vk::Buffer, vals: &[f32]) {
    assert!(buf.len() >= vals.len() * 4);
    unsafe {
        std::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), buf.contents(), vals.len() * 4);
    }
}

fn read_f32(buf: &metal2vk::Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents(), out.as_mut_ptr().cast::<u8>(), n * 4);
    }
    out
}

fn submit_and_wait(queue: &metal2vk::Queue, cb: &metal2vk::CommandBuffer) {
    let (tx, rx) = std::sync::mpsc::channel();
    queue
        .submit(&[cb], Some(Box::new(move |c| { let _ = tx.send(c); })))
        .expect("submit");
    let c = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("completion timeout");
    assert!(c.error.is_none(), "GPU error: {:?}", c.error);
}

fn verify_vary(got: &[f32], input: &[f32], k: f32, tg_len: u32, passes: u32, label: &str) {
    for (i, (&g, &x)) in got.iter().zip(input).enumerate() {
        let want = x + (k + tg_len as f32) * passes as f32;
        assert_eq!(
            g.to_bits(),
            want.to_bits(),
            "{label} mismatch at {i}: got {g} ({:#x}), want {want} ({:#x})",
            g.to_bits(),
            want.to_bits()
        );
    }
}

fn dispatch_vary(
    device: &Device,
    queue: &Arc<metal2vk::Queue>,
    pipeline: &Arc<metal2vk::Pipeline>,
    input: &[f32],
    tg_len: u32,
) -> Vec<f32> {
    let buf = device.create_buffer(N * 4).expect("buffer");
    fill_f32(&buf, input);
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
    submit_and_wait(queue, &cb);
    read_f32(&buf, N)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let fixture = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "m2v-host/tests/fixtures/vary_add.m2vlib".into()),
    );
    let repeats: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(32);
    let distinct_n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(24);
    let queues_n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(4);

    let device = Device::new().expect("Vulkan 1.3 device");
    let bytes = std::fs::read(&fixture).expect("read vary_add.m2vlib");
    let library = Library::from_bytes(&device, &bytes).expect("parse library");
    device
        .policy()
        .set_fallback("vary", Fallback::Cpu("cpu_vary".into()));
    device.policy().report_check("vary", true, "bench");

    // Exact integer-representable f32 inputs keep GPU readbacks bit-exact.
    let input: Vec<f32> = (0..N).map(|i| (i + 1) as f32).collect();
    let mut digest: u64 = 0xcbf29ce484222325;

    // Equal warmup (8 distinct compiles + 1 dispatch) so both arms enter
    // timed regions with identical driver/CPU state.
    let warm_q = device.create_queue().expect("warm queue");
    let mut warm_keep = Vec::with_capacity(8);
    for i in 0..8 {
        warm_keep.push(
            device
                .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(500.0 + i as f32))])
                .expect("warm pipeline"),
        );
    }
    let warm_out = dispatch_vary(&device, &warm_q, &warm_keep[0], &input, 64);
    verify_vary(&warm_out, &input, 500.0, 64, 1, "warm");

    // Workload 1: distinct specialization constants (zero PipelineKey hits;
    // verifies the miss path has no regression and measures shared module/layout + VkPipelineCache).
    let mut distinct_keep = Vec::with_capacity(distinct_n);
    let t_distinct = Instant::now();
    for i in 0..distinct_n {
        let k = 200.0 + i as f32;
        let p = device
            .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(k))])
            .expect("distinct create_pipeline");
        distinct_keep.push((k, p));
    }
    let distinct_create_us = t_distinct.elapsed().as_secs_f64() * 1e6;
    let (k_last, p_last) = distinct_keep.last().expect("distinct_n >= 1");
    let got_last = dispatch_vary(&device, &warm_q, p_last, &input, 64);
    verify_vary(&got_last, &input, *k_last, 64, 1, "distinct_create");
    fnv1a_f32_words(&mut digest, &got_last);

    // Workload 2: repeated create_pipeline across 4 specialization constants x `repeats` layers.
    let layer_ks = [1.0f32, 2.0, 3.0, 4.0];
    let t_rep = Instant::now();
    let mut layer_pipes = Vec::with_capacity(layer_ks.len());
    for r in 0..repeats {
        for &k in &layer_ks {
            let p = device
                .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(k))])
                .expect("repeated create_pipeline");
            if r == repeats - 1 {
                layer_pipes.push((k, p));
            }
        }
    }
    let repeated_create_us = t_rep.elapsed().as_secs_f64() * 1e6;
    for (k, p) in &layer_pipes {
        let got = dispatch_vary(&device, &warm_q, p, &input, 64);
        verify_vary(&got, &input, *k, 64, 1, "repeated_create");
        fnv1a_f32_words(&mut digest, &got);
    }

    // Workload 3: multi-queue dynamic threadgroup specialization across `queues_n` queues x 4 lengths.
    let queues: Vec<_> = (0..queues_n)
        .map(|_| device.create_queue().expect("queue"))
        .collect();
    let tg_base = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(9.0))])
        .expect("tg base");
    let tg_lens = [64u32, 128, 192, 256];
    let buf = device.create_buffer(N * 4).expect("tg buf");
    let t_tg = Instant::now();
    for q in &queues {
        for &len in &tg_lens {
            let cb = q.new_command_buffer().expect("cb");
            {
                let mut enc = cb.begin().expect("enc");
                enc.set_pipeline(&tg_base).expect("set_pipeline");
                enc.set_address(0, buf.gpu_address()).expect("set_address");
                enc.set_threadgroup_memory_length(1, len).expect("tg len");
                enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1])
                    .expect("dispatch");
                enc.end().expect("enc end");
            }
            cb.end().expect("cb end");
        }
    }
    let cross_queue_tg_us = t_tg.elapsed().as_secs_f64() * 1e6;
    for &len in &tg_lens {
        let got = dispatch_vary(&device, &queues[queues_n - 1], &tg_base, &input, len);
        verify_vary(&got, &input, 9.0, len, 1, "cross_queue_tg");
        fnv1a_f32_words(&mut digest, &got);
    }

    // Workload 4: alternating two independently fetched handles for the same kernel in one encoder.
    // On baseline the handles are distinct Arcs, defeating Encoder's Arc::ptr_eq bind elision.
    let h1 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("h1");
    let h2 = device
        .create_pipeline(&library, "vary", &[(0, ConstantValue::F32(1.0))])
        .expect("h2");
    // Pre-warm threadgroup variant for both handles on `warm_q` so only encode cost is timed.
    let _ = dispatch_vary(&device, &warm_q, &h1, &input, 64);
    let _ = dispatch_vary(&device, &warm_q, &h2, &input, 64);

    let enc_buf = device.create_buffer(N * 4).expect("enc buf");
    fill_f32(&enc_buf, &input);
    let cb = warm_q.new_command_buffer().expect("enc cb");
    const ENC_DISPATCHES: u32 = 200;
    let t_enc = Instant::now();
    {
        let mut enc = cb.begin().expect("enc");
        for i in 0..ENC_DISPATCHES {
            let p = if i % 2 == 0 { &h1 } else { &h2 };
            enc.set_pipeline(p).expect("set_pipeline");
            enc.set_address(0, enc_buf.gpu_address()).expect("set_address");
            enc.set_threadgroup_memory_length(1, 64).expect("tg len");
            enc.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1])
                .expect("dispatch");
            enc.barrier().expect("barrier");
        }
        enc.end().expect("enc end");
    }
    let dup_handle_encode_us = t_enc.elapsed().as_secs_f64() * 1e6;
    cb.end().expect("cb end");
    submit_and_wait(&warm_q, &cb);
    let got_enc = read_f32(&enc_buf, N);
    verify_vary(&got_enc, &input, 1.0, 64, ENC_DISPATCHES, "dup_handle_encode");
    fnv1a_f32_words(&mut digest, &got_enc);

    let dev_name = device.name().replace('\\', "\\\\").replace('"', "\\\"");
    println!(
        "{{\"device\":\"{dev_name}\",\"repeats\":{repeats},\"distinct_n\":{distinct_n},\"queues_n\":{queues_n},\"distinct_create_us\":{distinct_create_us:.3},\"repeated_create_us\":{repeated_create_us:.3},\"cross_queue_tg_us\":{cross_queue_tg_us:.3},\"dup_handle_encode_us\":{dup_handle_encode_us:.3},\"output_fnv1a\":\"{digest:016x}\"}}"
    );
}
