//! Submit pipelining: consecutive command buffers must keep the GPU fed.
//! The wall time of N tiny submits should scale with the GPU work plus one
//! round trip, not with N round trips through the queue waiter.

mod common;

use std::sync::mpsc;
use std::time::{Duration, Instant};

use metal2vk::Device;

#[test]
fn back_to_back_submits_do_not_stack_round_trips() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    let device = Device::new().expect("Vulkan 1.3 device");
    let queue = device.create_queue().expect("queue");

    const N: usize = 200;
    let (tx, rx) = mpsc::channel();
    let start = Instant::now();
    for _ in 0..N {
        let cb = queue.new_command_buffer().unwrap();
        let enc = cb.begin().unwrap();
        enc.end().unwrap();
        cb.end().unwrap();
        let tx = tx.clone();
        queue
            .submit(&[&cb], Some(Box::new(move |c| {
                assert!(c.error.is_none(), "submit error: {:?}", c.error);
                let _ = tx.send(());
            })))
            .unwrap();
    }
    let encode_done = Instant::now();
    for _ in 0..N {
        rx.recv_timeout(Duration::from_secs(60)).expect("completion");
    }
    let total = start.elapsed();
    eprintln!(
        "{N} empty submits: encoded in {:?}, all complete in {:?} ({:.1}us/submit) on {}",
        encode_done - start,
        total,
        total.as_secs_f64() * 1e6 / N as f64,
        device.name()
    );
    // Loose bound: pipelined submits need well under 1ms each even on the
    // slowest supported driver; the serialized waiter needed several hundred.
    assert!(
        total < Duration::from_millis(N as u64),
        "{N} empty submits took {total:?}: submits still stack a fence wait each"
    );
}
