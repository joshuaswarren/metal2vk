// GPU: a decode-step shaped submission — one command buffer of dependent
// small dispatches submitted and waited per step — exercises the per-buffer
// timestamp probe: when the device reports a constant clock (Borealis), the
// queue stops recording the reset + two timestamp writes and completions
// report gpu_start_ns/gpu_end_ns = 0.
mod common;
use metal2vk::{Device, Fallback};
use std::time::{Duration, Instant};

const N: usize = 256;
const STEPS: usize = 60;
const DISPATCHES: usize = 32;

#[test]
fn decode_step() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    assert!(
        cfg!(feature = "test-hooks"),
        "needs --features test-hooks (timestamps_enabled)"
    );
    let device = Device::new().expect("device");
    let library = common::load(&device, "descriptors.m2vlib");
    device
        .policy()
        .set_fallback("add_scalar", Fallback::Cpu("cpu_add_scalar".into()));
    device
        .policy()
        .set_fallback("mul_scalar", Fallback::Cpu("cpu_mul_scalar".into()));
    let queue = device.create_queue().expect("queue");
    let p_add = device
        .create_pipeline(&library, "add_scalar", &[])
        .expect("add pipeline");
    let p_mul = device
        .create_pipeline(&library, "mul_scalar", &[])
        .expect("mul pipeline");
    let input = device.create_buffer(N * 4).expect("input");
    let out = device.create_buffer(N * 4).expect("out");
    common::fill_f32(&input, &(0..N).map(|i| i as f32 + 1.0).collect::<Vec<_>>());
    common::fill_f32(&out, &vec![0.0f32; N]);

    let mut step_total = Duration::ZERO;
    let mut step_min = Duration::MAX;
    let mut step_max = Duration::ZERO;
    for _ in 0..STEPS {
        let step = Instant::now();
        let cb = queue.new_command_buffer().expect("cb");
        {
            let mut enc = cb.begin().expect("enc");
            for i in 0..DISPATCHES {
                let p = if i % 2 == 0 { &p_add } else { &p_mul };
                enc.set_pipeline(p).expect("pipeline");
                enc.set_address(0, input.gpu_address()).expect("in address");
                enc.set_address(1, out.gpu_address()).expect("out address");
                enc.set_bytes(2, &1.0f32.to_le_bytes()).expect("scalar");
                enc.dispatch_threadgroups([4, 1, 1], [64, 1, 1])
                    .expect("dispatch");
                enc.barrier().expect("barrier");
            }
            enc.end().expect("enc end");
        }
        cb.end().expect("cb end");
        let c = common::submit_and_wait(&queue, &[&cb], Duration::from_secs(30));
        assert!(c.error.is_none(), "GPU error: {:?}", c.error);
        #[cfg(feature = "test-hooks")]
        if !queue.timestamps_enabled() {
            assert_eq!(c.gpu_start_ns, 0, "disabled timestamps must read 0");
            assert_eq!(c.gpu_end_ns, 0, "disabled timestamps must read 0");
        }
        let el = step.elapsed();
        step_total += el;
        step_min = step_min.min(el);
        step_max = step_max.max(el);
    }
    let per_step = step_total / STEPS as u32;
    #[cfg(feature = "test-hooks")]
    let timestamps = queue.timestamps_enabled();
    #[cfg(not(feature = "test-hooks"))]
    let timestamps = false;
    eprintln!(
        "decode-step on {}: {per_step:?}/step ({:.1} steps/s); step min {step_min:?} max {step_max:?}; timestamps={timestamps}",
        device.name(),
        1e9 / per_step.as_nanos() as f64,
    );
    // Last dispatch is mul_scalar by 1.0: out = in * 1 = in.
    let want: Vec<f32> = (0..N).map(|i| i as f32 + 1.0).collect();
    assert_eq!(common::read_f32(&out, N), want);
}
