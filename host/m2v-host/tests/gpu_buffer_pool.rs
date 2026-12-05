//! Exact-size buffer pool: dropping a dedicated buffer returns its Vulkan
//! objects to a device free list, and the next same-size create_buffer reuses
//! them instead of paying create_buffer + allocate_memory + map again.
//! Skips unless M2V_GPU=1.

use std::sync::Arc;
use std::time::{Duration, Instant};

use metal2vk::Device;

mod common;

#[test]
fn released_buffer_is_reused() {
    if !common::gpu_enabled() {
        eprintln!("SKIP buffer pool test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    const N: usize = 256;

    // Live same-size buffers stay distinct.
    let a = device.create_buffer(N * 4).expect("a");
    let b = device.create_buffer(N * 4).expect("b");
    assert_ne!(a.contents(), b.contents(), "live buffers must not alias");
    common::fill_f32(&a, &vec![3.25f32; N]);
    let a_ptr = a.contents();
    let a_va = a.gpu_address();
    drop(a);
    drop(b);

    // A same-size alloc reuses the last released mapping.
    let c = device.create_buffer(N * 4).expect("c");
    let c_ptr = c.contents();
    let d = device.create_buffer(N * 4).expect("d");
    let d_ptr = d.contents();
    assert_ne!(c_ptr, d_ptr, "pooled buffers must not alias");
    assert!(
        c_ptr == a_ptr || d_ptr == a_ptr,
        "a released buffer's mapping should come back from the pool"
    );
    // The reused object keeps its VA and its data (same VkDeviceMemory).
    let reused = if c_ptr == a_ptr { &c } else { &d };
    assert_eq!(reused.gpu_address(), a_va, "pooled VA should be stable");
    assert_eq!(common::read_f32(reused, N), vec![3.25f32; N]);

    // A different size must not hit the same-size bucket.
    let e = device.create_buffer(N * 8).expect("e");
    assert_ne!(e.contents(), c_ptr, "other sizes come from other buckets");
    assert_ne!(e.contents(), d_ptr, "other sizes come from other buckets");
}

#[test]
fn pooled_buffer_runs_kernel() {
    if !common::gpu_enabled() {
        eprintln!("SKIP buffer pool kernel test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", metal2vk::Fallback::Cpu("cpu_add_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p_add = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("pipeline add_scalar");
    const N: usize = 256;

    // Cycle a buffer through the pool, then run a kernel on the reused object.
    let dead = device.create_buffer(N * 4).expect("dead");
    drop(dead);
    let a: Arc<metal2vk::Buffer> = device.create_buffer(N * 4).expect("a");
    let dead_out = device.create_buffer(N * 4).expect("dead_out");
    drop(dead_out);
    let out = device.create_buffer(N * 4).expect("out");
    common::fill_f32(&a, &vec![10.0f32; N]);
    common::fill_f32(&out, &vec![-1.0f32; N]);

    let cb = queue.new_command_buffer().expect("cb");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&p_add).expect("set pipeline");
        enc.set_address(0, a.gpu_address()).expect("set address 0");
        enc.set_address(1, out.gpu_address()).expect("set address 1");
        enc.set_bytes(2, &5.0f32.to_le_bytes()).expect("set bytes 2");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1]).expect("dispatch");
        enc.end().expect("encoder end");
    }
    cb.end().expect("cb end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);
    assert_eq!(common::read_f32(&out, N), vec![15.0f32; N]);
}

#[test]
fn churn_alloc_timing() {
    if !common::gpu_enabled() {
        eprintln!("SKIP buffer pool timing (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    for size in [4096usize, 256 * 1024, 16 * 1024 * 1024] {
        // Cold: K live buffers, every one a dedicated Vulkan allocation.
        let t = Instant::now();
        const K: usize = 30;
        let bufs: Vec<_> = (0..K).map(|_| device.create_buffer(size).expect("buffer")).collect();
        let cold = t.elapsed() / K as u32;
        drop(bufs);
        // Warm: alloc+drop churn hits the pool every time after the first.
        let t = Instant::now();
        for _ in 0..K {
            drop(device.create_buffer(size).expect("buffer"));
        }
        let warm = t.elapsed() / K as u32;
        eprintln!(
            "buffer alloc {size} B on {}: cold {cold:?} warm {warm:?}",
            device.name()
        );
        assert!(warm < cold, "pool hit should beat dedicated alloc");
    }
}
