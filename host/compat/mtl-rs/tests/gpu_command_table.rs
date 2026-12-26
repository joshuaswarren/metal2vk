use std::sync::mpsc;
use std::time::{Duration, Instant};

use metal::*;
use objc2::{ProtocolObject, Retained};

const THREADS: MTLSize = MTLSize {
    width: 64,
    height: 1,
    depth: 1,
};
const GROUPS: MTLSize = MTLSize {
    width: 1,
    height: 1,
    depth: 1,
};
const BYTES: usize = 64 * size_of::<f32>();

type Table = Retained<ProtocolObject<dyn MTL4ArgumentTable>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

struct Fixture {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    add: Pipeline,
    mul: Pipeline,
}

impl Fixture {
    fn new() -> Self {
        let device = system_default_device().unwrap();
        let library = device.new_library_with_data(&test_library()).unwrap();
        let compiler = device
            .new_compiler_with_descriptor(&MTL4CompilerDescriptor::new())
            .unwrap();
        let pipeline = |name| {
            let function = MTL4FunctionDescriptor::new();
            function.set_library(Some(&library));
            function.set_name(Some(name));
            let desc = MTL4ComputePipelineDescriptor::new();
            desc.set_compute_function_descriptor(Some(&function));
            compiler
                .new_compute_pipeline_state_with_descriptor_compiler_task_options_error(&desc, None)
                .unwrap()
        };
        Self {
            queue: device.new_mtl4_command_queue().unwrap(),
            add: pipeline("add_scalar"),
            mul: pipeline("mul_scalar"),
            device,
        }
    }

    fn buffer(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes, MTLResourceOptions(0))
            .unwrap()
    }

    fn table(&self) -> Table {
        self.device
            .new_argument_table_with_descriptor(&MTL4ArgumentTableDescriptor::new())
            .unwrap()
    }

    fn submit(&self, cb: &ProtocolObject<dyn MTL4CommandBuffer>) {
        let opts = MTL4CommitOptions::new();
        let (tx, rx) = mpsc::channel();
        opts.add_feedback_handler(&MTL4CommitFeedbackHandler::new(move |feedback| {
            tx.send(feedback.error().map(|e| e.to_string())).unwrap();
        }));
        self.queue.commit_with_options(&[cb], &opts);
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), None);
    }
}

// Reuse the descriptor test shaders with a gate scoped to this test library.
// The GPU parity test checks both entry points against a CPU oracle.
fn test_library() -> Vec<u8> {
    let spv = include_bytes!("../../../m2v-host/tests/fixtures/descriptors.spv");
    const OFFSET: usize = 1024;
    let function = |name| {
        format!(
            r#"{{"name":"{name}","entry":"{name}","spv":{{"offset":{OFFSET},"len":{}}},
             "workgroup_size":[64,1,1],
             "buffers":[{{"arg":0,"set":0,"binding":0}},{{"arg":1,"set":0,"binding":1}}],
             "push":{{"size":20,"words":[{{"arg":2,"offset":16,"size":4}}]}},
             "gate":{{"state":"verified","evidence":"table_replay_parity"}}}}"#,
            spv.len()
        )
    };
    let manifest = format!(
        r#"{{"functions":[{},{}]}}"#,
        function("add_scalar"),
        function("mul_scalar")
    );
    let mut bytes = b"M2VL".to_vec();
    bytes.extend(1u32.to_le_bytes());
    bytes.extend((manifest.len() as u32).to_le_bytes());
    bytes.extend(manifest.as_bytes());
    bytes.resize(OFFSET, 0);
    bytes.extend(spv);
    bytes
}

fn barrier(enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>) {
    enc.barrier_after_encoder_stages_before_encoder_stages_visibility_options(
        MTLStages::empty(),
        MTLStages::empty(),
        MTL4VisibilityOptions::empty(),
    );
}

fn write_word(buffer: &Buffer, index: usize, bits: u32) {
    unsafe {
        buffer
            .contents()
            .cast::<u32>()
            .as_ptr()
            .add(index)
            .write(bits)
    }
}

fn assert_row(buffer: &Buffer, row: usize, expected: impl Fn(usize) -> f32) {
    let ptr = buffer.contents().cast::<u32>().as_ptr();
    for i in 0..64 {
        assert_eq!(
            unsafe { ptr.add(row * 64 + i).read() },
            expected(i).to_bits(),
            "row {row}, lane {i}"
        );
    }
}

#[test]
fn table_replay_parity() {
    if std::env::var("M2V_GPU").as_deref() != Ok("1") {
        eprintln!("SKIP (set M2V_GPU=1)");
        return;
    }
    let f = Fixture::new();
    let (x, y, out, receipt, indirect) = (
        f.buffer(BYTES),
        f.buffer(BYTES),
        f.buffer(BYTES),
        f.buffer(BYTES * 6),
        f.buffer(12),
    );
    for i in 0..64 {
        write_word(&x, i, (i as f32 + 1.0).to_bits());
        write_word(&y, i, (i as f32 + 100.0).to_bits());
    }
    for i in 0..3 {
        write_word(&indirect, i, 1);
    }
    for i in 0..6 * 64 {
        write_word(&receipt, i, u32::MAX);
    }
    let (a, b) = (f.table(), f.table());
    a.set_address_at_index(y.gpu_address(), 0);
    a.set_address_at_index(out.gpu_address(), 1);
    b.set_address_at_index(y.gpu_address(), 0); // partial table: keep the output binding

    let cb = f.device.new_mtl4_command_buffer().unwrap();
    let enc = cb.compute_command_encoder().unwrap();
    let copy_result = |row| {
        barrier(&enc);
        enc.copy_from_buffer_source_offset_to_buffer_destination_offset_size(
            &out,
            0,
            &receipt,
            row * BYTES,
            BYTES,
        );
        barrier(&enc);
    };
    enc.set_compute_pipeline_state(&f.add);
    enc.set_argument_table(Some(&a));
    enc.dispatch_threads_threads_per_threadgroup(THREADS, THREADS);
    copy_result(0);
    enc.set_compute_pipeline_state(&f.add); // same pipeline, same table
    enc.dispatch_threadgroups_threads_per_threadgroup(GROUPS, THREADS);
    copy_result(1);
    enc.set_argument_table(Some(&b));
    enc.dispatch_threadgroups_with_indirect_buffer_threads_per_threadgroup(
        indirect.gpu_address(),
        THREADS,
    );
    copy_result(2);
    enc.set_argument_table(Some(&a));
    enc.dispatch_threadgroups_threads_per_threadgroup(GROUPS, THREADS);
    copy_result(3);
    enc.set_compute_pipeline_state(&f.mul);
    enc.dispatch_threadgroups_threads_per_threadgroup(GROUPS, THREADS);
    copy_result(4);
    enc.set_compute_pipeline_state(&f.add);
    enc.set_compute_pipeline_state(&f.mul);
    enc.set_compute_pipeline_state(&f.add); // real changes clear host addresses even without dispatch
    enc.dispatch_threadgroups_threads_per_threadgroup(GROUPS, THREADS);
    copy_result(5);
    a.set_address_at_index(x.gpu_address(), 0); // latest bindings at flush, not at record time
    enc.end_encoding();
    f.submit(&cb);

    for row in [0, 1, 3, 5] {
        assert_row(&receipt, row, |i| i as f32 + 1.0);
    }
    assert_row(&receipt, 2, |i| i as f32 + 100.0);
    assert_row(&receipt, 4, |_| 0.0); // the fixture's push constant is zero
}

#[test]
#[ignore = "release-mode ABBA benchmark; requires a Vulkan device"]
fn table_replay_bench() {
    let f = Fixture::new();
    let (input, out) = (f.buffer(BYTES), f.buffer(BYTES));
    for i in 0..64 {
        write_word(&input, i, (i as f32 + 1.0).to_bits());
    }
    const DISPATCHES: usize = 128;
    const SAMPLES: usize = 80;
    const WARMUP: usize = 12;
    println!(
        "\nconfig\t{}\t{DISPATCHES}\t{SAMPLES}\t{WARMUP}",
        f.device.name()
    );
    for slots in [2, 24] {
        let table = f.table();
        table.set_address_at_index(input.gpu_address(), 0);
        table.set_address_at_index(out.gpu_address(), 1);
        // Model a shared table containing slots also used by other kernels.
        for slot in 2..slots {
            table.set_address_at_index(input.gpu_address(), slot);
        }
        let mut timings = [[Duration::ZERO; SAMPLES]; 3];
        for sample in 0..WARMUP + SAMPLES {
            write_word(&out, 0, u32::MAX);
            let start = Instant::now();
            let cb = f.device.new_mtl4_command_buffer().unwrap();
            let enc = cb.compute_command_encoder().unwrap();
            enc.set_compute_pipeline_state(&f.add);
            enc.set_argument_table(Some(&table));
            for _ in 0..DISPATCHES {
                enc.dispatch_threadgroups_threads_per_threadgroup(GROUPS, THREADS);
                barrier(&enc);
            }
            let recorded = Instant::now();
            enc.end_encoding();
            let encoded = Instant::now();
            f.submit(&cb);
            let completed = Instant::now();
            if sample >= WARMUP {
                let i = sample - WARMUP;
                timings[0][i] = encoded - recorded;
                timings[1][i] = encoded - start;
                timings[2][i] = completed - start;
            }
            assert_row(&out, 0, |i| i as f32 + 1.0);
        }
        let [flush, encode, complete] = timings.map(|mut durations| {
            durations.sort_unstable();
            (durations[SAMPLES / 2 - 1] + durations[SAMPLES / 2]).as_secs_f64() * 0.5e6
        });
        println!("sample\t{slots}\t{flush:.3}\t{encode:.3}\t{complete:.3}");
    }
}
