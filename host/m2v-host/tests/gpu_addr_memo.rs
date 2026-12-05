//! Address-resolve memo: dispatches re-binding addresses across a working
//! set of buffers resolve through the encoder's memo on every call. Asserts
//! each repeat and offset bind lands on the right buffer, that a dropped
//! buffer still fails to resolve (the memo's dead weak falls through to the
//! device map), and prints the per-dispatch encode cost.
//! Skips unless M2V_GPU=1.

use std::time::{Duration, Instant};

use metal2vk::Fallback;

mod common;

#[test]
fn alternating_addresses_resolve_correctly() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = metal2vk::Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", Fallback::Cpu("cpu_add_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("pipeline add_scalar");
    const N: usize = 256;
    // Eight buffers, dispatches cycle over all of them three times: every
    // repeat resolve after the first is a memo hit.
    let bufs: Vec<_> = (0..8)
        .map(|_| device.create_buffer(N * 4).expect("buf"))
        .collect();
    for b in &bufs {
        common::fill_f32(b, &vec![1.0f32; N]);
    }

    // Warm cb: first-use CPU verification and cold pipeline costs stay out of
    // the measured encode below.
    let warm = queue.new_command_buffer().expect("warm cb");
    {
        let mut enc = warm.begin().expect("encoder");
        enc.set_pipeline(&p).expect("pipeline");
        enc.set_address(0, bufs[0].gpu_address()).expect("address 0");
        enc.set_address(1, bufs[0].gpu_address()).expect("address 1");
        enc.set_bytes(2, &0.0f32.to_le_bytes()).expect("k");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("warm dispatch");
        enc.end().expect("enc end");
    }
    warm.end().expect("warm end");
    let completion = common::submit_and_wait(&queue, &[&warm], Duration::from_secs(60));
    assert!(completion.error.is_none());

    let cb = queue.new_command_buffer().expect("cb");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("encoder");
        for i in 0..24usize {
            let va = bufs[i % 8].gpu_address();
            enc.set_pipeline(&p).expect("pipeline");
            enc.set_address(0, va).expect("address 0");
            enc.set_address(1, va).expect("address 1");
            enc.set_bytes(2, &1.0f32.to_le_bytes()).expect("k");
            enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
                .expect("dispatch");
            enc.barrier().expect("barrier");
        }
        // Offset bind: va+256 lands 64 elements into buf0; the memo must
        // compute the offset from the region base, not from the address.
        let va = bufs[0].gpu_address() + 256;
        enc.set_address(0, va).expect("address 0");
        enc.set_address(1, va).expect("address 1");
        enc.set_bytes(2, &1.0f32.to_le_bytes()).expect("k");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("offset dispatch");
        enc.end().expect("enc end");
    }
    let encode = t.elapsed();
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);

    // Three in-place +1 passes per buffer: 1.0 -> 4.0. buf0 also caught the
    // offset pass: +1 to elements 64..256.
    for (i, b) in bufs.iter().enumerate().skip(1) {
        assert_eq!(common::read_f32(b, N), vec![4.0f32; N], "buf {i}");
    }
    let b0 = common::read_f32(&bufs[0], N);
    assert_eq!(&b0[..64], &[4.0f32; 64], "buf0 head untouched by offset pass");
    assert_eq!(&b0[64..], &[5.0f32; 192], "buf0 offset tail must be 5.0");
    eprintln!(
        "25 alternating-address dispatches encode on {}: {encode:?}",
        device.name()
    );

    // Steady-state cost of the resolve path: 200 dispatches cycling the same
    // eight-buffer working set — repeat resolves are memo hits.
    let cb = queue.new_command_buffer().expect("timing cb");
    let t = Instant::now();
    {
        let mut enc = cb.begin().expect("encoder");
        for i in 0..200usize {
            let va = bufs[i % 8].gpu_address();
            enc.set_pipeline(&p).expect("pipeline");
            enc.set_address(0, va).expect("address 0");
            enc.set_address(1, va).expect("address 1");
            enc.set_bytes(2, &1.0f32.to_le_bytes()).expect("k");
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
        "alternating-address encode on {}: {per_dispatch:?}/dispatch",
        device.name()
    );
}

#[test]
fn dropped_buffer_still_fails_to_resolve() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = metal2vk::Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", Fallback::Cpu("cpu_add_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("pipeline add_scalar");
    const N: usize = 256;
    let buf = device.create_buffer(N * 4).expect("buf");
    let buf2 = device.create_buffer(N * 4).expect("buf2");
    let buf3 = device.create_buffer(N * 4).expect("buf3");
    common::fill_f32(&buf, &vec![1.0f32; N]);
    let va = buf.gpu_address();
    let va2 = buf2.gpu_address();
    let va3 = buf3.gpu_address();

    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&p).expect("pipeline");
        enc.set_address(0, va).expect("address 0");
        enc.set_address(1, va2).expect("address 1");
        enc.set_bytes(2, &1.0f32.to_le_bytes()).expect("k");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect("dispatch on live buffer");
        // The memo now holds buf's region; dropping the buffer kills the
        // weak, so the next dispatch must fall through to the device map and
        // fail there — same as an unmemorised dead address. Changing arg 1
        // forces the rebind (an identical dispatch would skip binding).
        drop(buf);
        enc.set_address(1, va3).expect("address 1");
        let err = enc
            .dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1])
            .expect_err("dead VA must not resolve");
        assert!(
            format!("{err:?}").contains("not a live buffer"),
            "unexpected error: {err:?}"
        );
        enc.end().expect("enc end");
    }
    cb.end().expect("cb end");
}
