//! Interleaved submit + signal-event stress (the Arc Pro B60 waiter crash).
//!
//! Queue::signal_event used to call queue_submit2 on the VkQueue from the
//! caller's thread while the queue's waiter thread submitted on the same
//! queue. Vulkan requires external synchronisation on a queue object, and
//! the unsynchronised pair segfaulted inside the driver about one run in
//! four. The signal now rides the same channel every other submit does, so
//! queue access stays serialised and GPU-ordered behind queued work.
//!
//! The child repeats the racing pattern; the parent bounds it and requires
//! a clean exit, so a crash or a wedge fails instead of passing quietly.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use metal2vk::Device;

const DEADLINE: Duration = Duration::from_secs(120);

/// Child: interleave real submits with queue-side event signals, then wait
/// for the last signalled value. Pre-fix builds crashed inside the driver.
#[test]
fn child_submit_signal_event() {
    if !common::is_child("child_submit_signal_event") {
        return;
    }
    const ROUNDS: u64 = 96;
    let device = Device::new().expect("device");
    let queue = device.create_queue().expect("queue");
    let event = device.create_event();

    for i in 1..=ROUNDS {
        let cb = queue.new_command_buffer().expect("command buffer");
        {
            let enc = cb.begin().expect("encoder");
            enc.end().expect("encoder end");
        }
        cb.end().expect("command buffer end");
        let (tx, rx) = mpsc::channel();
        queue
            .submit(&[&cb], Some(Box::new(move |c| {
                let _ = tx.send(c);
            })))
            .expect("submit");
        // The crash window: the caller's signal submit raced the waiter's
        // job submit on the same VkQueue.
        queue.signal_event(&event, i).expect("signal event");
        let completion = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("completion callback");
        assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
        drop(cb);
    }
    event.wait(ROUNDS, Duration::from_secs(30)).expect("event wait");
    assert_eq!(event.signaled_value().expect("signaled value"), ROUNDS);

    drop(event);
    drop(queue);
    drop(device);
}

/// Parent: run the interleave under a deadline; a crash or a wedge fails.
#[test]
fn submit_signal_event_interleave_exits_cleanly() {
    if !common::gpu_enabled() {
        eprintln!("SKIP queue signal-event stress (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let outcome = common::run_child("child_submit_signal_event", &[], DEADLINE);
    assert!(!outcome.timed_out, "child timed out:\n{}", outcome.output);
    assert!(outcome.success, "child did not exit normally:\n{}", outcome.output);
}

#[test]
fn submit_packets_can_shrink_and_grow() {
    if !common::gpu_enabled() {
        return;
    }
    let device = Device::new().expect("device");
    let queue = device.create_queue().expect("queue");
    let buffer = device.create_buffer(16).expect("buffer");
    let gate = device.create_event();
    let second_gate = device.create_event();
    let done = device.create_event();
    let timeout = Duration::from_secs(30);

    let record = |word, byte| {
        let cb = queue.new_command_buffer().unwrap();
        let mut enc = cb.begin().unwrap();
        enc.fill(&buffer, word * 4..(word + 1) * 4, byte).unwrap();
        enc.end().unwrap();
        cb.end().unwrap();
        cb
    };

    for (round, count) in [4u64, 1, 3, 2].into_iter().enumerate() {
        let value = round as u64 + 1;
        let byte = 0x10 + round as u8;
        let cbs: Vec<_> = (0..count).map(|word| record(word, byte)).collect();
        let refs: Vec<_> = cbs.iter().collect();
        if round % 2 == 0 {
            gate.signal(value).unwrap();
            second_gate.signal(value).unwrap();
            queue.wait_event(&gate, value).unwrap();
            queue.wait_event(&second_gate, value).unwrap();
        }
        let completion = common::submit_and_wait(&queue, &refs, timeout);
        assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
        for word in 0..count {
            // The fence has completed every fill in the packet.
            let actual = unsafe { buffer.contents().cast::<u32>().add(word as usize).read() };
            assert_eq!(actual, u32::from_ne_bytes([byte; 4]));
        }

        // Signal-only submit shrinks the command-buffer array to zero; the
        // next real submit must grow it without replaying the signal.
        queue.signal_event(&done, value).unwrap();
        done.wait(value, timeout).unwrap();
        assert_eq!(done.signaled_value().unwrap(), value);
    }
}
