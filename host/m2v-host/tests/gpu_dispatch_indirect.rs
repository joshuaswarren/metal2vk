//! An indirect dispatch runs the pipeline set for it, not the last one a direct
//! dispatch bound, and reads its push constants.

mod common;

use std::time::Duration;

use metal2vk::{Device, Fallback};

const N: usize = 256;

#[test]
fn dispatch_indirect_uses_its_own_pipeline() {
    if !common::gpu_enabled() {
        eprintln!("SKIP indirect dispatch test (set M2V_GPU=1 on a GPU host)");
        return;
    }
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device.policy().set_fallback("add_scalar", Fallback::Cpu("cpu_add_scalar".into()));
    device.policy().set_fallback("mul_scalar", Fallback::Cpu("cpu_mul_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p_add = device.create_pipeline(&library, "add_scalar", &[]).expect("pipeline add_scalar");
    let p_mul = device.create_pipeline(&library, "mul_scalar", &[]).expect("pipeline mul_scalar");

    let a = device.create_buffer(N * 4).expect("buffer a");
    let out_add = device.create_buffer(N * 4).expect("buffer out_add");
    let out_mul = device.create_buffer(N * 4).expect("buffer out_mul");
    let args = device.create_buffer(12).expect("indirect args");
    let input: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    common::fill_f32(&a, &input);
    common::fill_f32(&out_add, &[0.0; N]);
    common::fill_f32(&out_mul, &[0.0; N]);
    unsafe {
        let p = args.contents() as *mut u32;
        for (i, v) in [(N / 64) as u32, 1, 1].into_iter().enumerate() {
            *p.add(i) = v;
        }
    }

    let cb = queue.new_command_buffer().expect("command buffer");
    {
        let mut enc = cb.begin().expect("encoder");
        enc.set_pipeline(&p_add).expect("set pipeline add");
        enc.set_address(0, a.gpu_address()).expect("set address 0");
        enc.set_address(1, out_add.gpu_address()).expect("set address 1");
        enc.set_bytes(2, &7.0f32.to_le_bytes()).expect("set bytes 2");
        enc.dispatch_threadgroups([(N / 64) as u32, 1, 1], [64, 1, 1]).expect("direct dispatch");
        enc.set_pipeline(&p_mul).expect("set pipeline mul");
        enc.set_address(0, a.gpu_address()).expect("set address 0");
        enc.set_address(1, out_mul.gpu_address()).expect("set address 1");
        enc.set_bytes(2, &3.0f32.to_le_bytes()).expect("set bytes 2");
        enc.dispatch_indirect(args.gpu_address(), [64, 1, 1]).expect("indirect dispatch");
        enc.end().expect("encoder end");
    }
    cb.end().expect("command buffer end");
    let completion = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(60));
    assert!(completion.error.is_none(), "GPU error: {:?}", completion.error);

    let got_add = common::read_f32(&out_add, N);
    let got_mul = common::read_f32(&out_mul, N);
    for i in 0..N {
        assert_eq!(got_add[i], input[i] + 7.0, "direct add at {i}");
        assert_eq!(got_mul[i], input[i] * 3.0, "indirect mul at {i}");
    }
}
