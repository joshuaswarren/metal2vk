//! A timestamp pool reports `None` for a slot the GPU never wrote, and returns
//! instead of waiting for it.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use metal2vk::Device;

#[test]
fn unwritten_slot_is_none_and_results_return() {
    if !common::gpu_enabled() {
        eprintln!("SKIP timestamp pool test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let queue = device.create_queue().expect("queue");
    let pool = device.create_timestamp_pool(2).expect("timestamp pool");
    let cb = queue.new_command_buffer().expect("command buffer");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.write_timestamp(&pool, 0).expect("write slot 0");
        enc.end().expect("encoder end");
    }
    cb.end().expect("command buffer end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(30));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(pool.results().map_err(|e| e.to_string()));
    });
    let results = rx.recv_timeout(Duration::from_secs(10)).expect("results() returned within 10 s").expect("results");
    assert!(results[0].is_some(), "slot 0 was written: {results:?}");
    assert_eq!(results[1], None, "slot 1 was never written");
}
