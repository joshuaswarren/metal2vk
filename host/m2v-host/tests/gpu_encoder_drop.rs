//! An encoder dropped without `end()` must still leave the command buffer's end
//! timestamp written: the waiter thread reads it with WAIT, which can block forever
//! on a query that was never written.

mod common;

use std::time::Duration;

use metal2vk::Device;

#[test]
fn dropped_encoder_still_reports_the_gpu_span() {
    if !common::gpu_enabled() {
        eprintln!("SKIP encoder drop test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let queue = device.create_queue().expect("queue");
    let cb = queue.new_command_buffer().expect("command buffer");
    drop(cb.begin().expect("encoder"));
    cb.end().expect("command buffer end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(30));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    #[cfg(feature = "test-hooks")]
    if queue.timestamps_enabled() {
        assert!(completion.gpu_start_ns > 0, "start timestamp missing");
        assert!(
            completion.gpu_end_ns >= completion.gpu_start_ns,
            "end timestamp {} before start {}",
            completion.gpu_end_ns,
            completion.gpu_start_ns
        );
    } else {
        // The queue-creation probe found a constant device clock, so no
        // timestamp commands were recorded and the span reports 0.
        assert_eq!(
            (completion.gpu_start_ns, completion.gpu_end_ns),
            (0, 0),
            "disabled timestamps must report 0, not partial data"
        );
    }
    #[cfg(not(feature = "test-hooks"))]
    assert!(completion.gpu_end_ns >= completion.gpu_start_ns);
}
