// GPU: concurrent Device::new. The Vulkan loader's lazy ICD/layer
// discovery segfaults when two threads enumerate instance extensions
// concurrently on a multi-ICD host (asahi + intel + lvp through
// MESA_device_select); open() serialises the loader surface under a
// process-wide lock, so parallel device creation must be clean.
mod common;
use metal2vk::Device;

#[test]
fn parallel_device_new_is_clean() {
    if !common::gpu_enabled() {
        eprintln!("skip (M2V_GPU!=1)");
        return;
    }
    for round in 0..3 {
        let mut threads = Vec::new();
        for _ in 0..4 {
            threads.push(std::thread::spawn(|| {
                let device = Device::new().expect("device");
                // A queue per device proves creation finished, not just
                // instance enumeration.
                let _queue = device.create_queue().expect("queue");
                device.name().to_string()
            }));
        }
        for t in threads {
            t.join().expect("device thread panicked");
        }
        eprintln!("parallel Device::new round {round}: 4/4 clean");
    }
}
