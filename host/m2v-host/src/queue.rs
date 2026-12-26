use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Weak};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;

use crate::{DeviceInner, Error, Result};

/// A compute queue: owns the VkQueue, its command pool, and its waiter thread.
pub struct Queue {
    pub(crate) inner: Arc<QueueInner>,
}

impl std::ops::Deref for Queue {
    type Target = QueueInner;
    fn deref(&self) -> &QueueInner {
        &self.inner
    }
}

/// An in-flight or recorded command buffer. Pooled per queue; reset on reuse.
/// Cheap to clone (shared inner handle) so the encoder and the submit list can
/// both refer to it.
#[derive(Clone)]
pub struct CommandBuffer {
    pub(crate) inner: Arc<CbInner>,
}

impl std::ops::Deref for CommandBuffer {
    type Target = CbInner;
    fn deref(&self) -> &CbInner {
        &self.inner
    }
}

impl CommandBuffer {
    /// Start recording. One compute encoder per buffer is enough.
    pub fn begin(&self) -> Result<crate::Encoder> {
        let device = &self.inner.device;
        let mut st = self.inner.state.lock();
        if st.recording || st.ended {
            return Err(Error::Invalid(
                "command buffer is already recorded; take a new one from the queue".into(),
            ));
        }
        unsafe {
            device.device.begin_command_buffer(
                self.inner.raw,
                &vk::CommandBufferBeginInfo::default(),
            )?;
            if self.inner.timestamps {
                device.device.cmd_reset_query_pool(
                    self.inner.raw,
                    self.inner.query_pool,
                    self.inner.first_query,
                    2,
                );
                device.device.cmd_write_timestamp(
                    self.inner.raw,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.inner.query_pool,
                    self.inner.first_query,
                );
            }
        }
        st.recording = true;
        st.encoder_open = true;
        st.ended = false;
        Ok(crate::Encoder::new(self.inner.clone()))
    }

    /// Alias of [`CommandBuffer::begin`] (a compute encoder is all this crate offers).
    pub fn compute_encoder(&self) -> Result<crate::Encoder> {
        self.begin()
    }

    /// Finish recording. The buffer must not be submitted twice; take a fresh
    /// one from the queue for the next round.
    pub fn end(&self) -> Result<()> {
        let device = &self.inner.device;
        let mut st = self.inner.state.lock();
        if st.encoder_open {
            return Err(Error::Invalid("end(): the compute encoder is still open".into()));
        }
        if !st.recording {
            return Err(Error::Invalid("end(): begin() was never called".into()));
        }
        if st.ended {
            return Err(Error::Invalid("end(): already ended".into()));
        }
        // The end timestamp is written here, not by the encoder: an encoder dropped without end() would leave
        // query 1 unwritten, and the waiter reads it with WAIT.
        unsafe {
            if self.inner.timestamps {
                device.device.cmd_write_timestamp(
                    self.inner.raw,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.inner.query_pool,
                    self.inner.first_query + 1,
                );
            }
            device.device.end_command_buffer(self.inner.raw)?
        };
        st.ended = true;
        st.recording = false;
        Ok(())
    }
}

#[doc(hidden)]
pub struct QueueInner {
    pub(crate) device: Arc<DeviceInner>,
    pub(crate) vk_queue: vk::Queue,
    pub(crate) pool: Mutex<vk::CommandPool>,
    pub(crate) free_cbs: Mutex<Vec<FreeCb>>,
    /// Batch-created timestamp pools; each covers CB_BATCH command buffers.
    /// Queue-lifetime objects, destroyed in Drop.
    pub(crate) query_pools: Mutex<Vec<vk::QueryPool>>,
    /// Waits applied to the next real submit. The Arc keeps the semaphore
    /// alive if the caller releases the event before the submit drains it.
    pub(crate) pending_waits: Mutex<Vec<(Arc<Event>, u64)>>,
    /// Pipeline variants specialised for dynamic threadgroup lengths, keyed by
    /// base pipeline pointer then sorted (argument, length) list.
    /// See Encoder::resolve_pipeline.
    pub(crate) variants: Mutex<HashMap<usize, crate::encoder::VariantEntry>>,
    /// Closed (taken) by Drop before the waiter is joined.
    tx: Option<Sender<SubmitJob>>,
    /// Set right after spawn (the join handle cannot exist before the Arc).
    waiter: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Thread id of the finisher the waiter spawned; Drop must not join the
    /// waiter from it either (the waiter joins the finisher — circular join).
    finisher_tid: Mutex<Option<std::thread::ThreadId>>,
    /// False when the queue-creation probe found the device accepts timestamp
    /// writes but leaves the queries at 0 (Borealis on Apple silicon): the
    /// per-buffer reset + two writes cost real command time and produce
    /// nothing, so recording them is skipped.
    timestamps_ok: AtomicBool,
}

pub(crate) struct FreeCb {
    raw: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first_query: u32,
    desc_pool: Option<vk::DescriptorPool>,
}

/// Reported to the `on_complete` callback of [`Queue::submit`].
/// GPU start/end are device timestamps converted to nanoseconds.
pub struct Completion {
    pub error: Option<Error>,
    pub gpu_start_ns: u64,
    pub gpu_end_ns: u64,
}

pub(crate) struct SubmitJob {
    pub(crate) vk_queue: vk::Queue,
    pub(crate) cbs: Vec<Arc<CbInner>>,
    /// Timeline signals applied to this submit. The Arc keeps the semaphore
    /// alive if the caller releases the event while the job is queued.
    pub(crate) signals: Vec<(Arc<Event>, u64)>,
    pub(crate) on_complete: Option<Box<dyn FnOnce(crate::Completion) + Send>>,
}

pub(crate) struct CbState {
    pub(crate) recording: bool,
    pub(crate) encoder_open: bool,
    pub(crate) ended: bool,
}

#[doc(hidden)]
pub struct CbInner {
    pub(crate) queue: Weak<QueueInner>,
    pub(crate) device: Arc<DeviceInner>,
    pub(crate) raw: vk::CommandBuffer,
    pub(crate) query_pool: vk::QueryPool,
    /// This buffer's two timestamp slots inside the shared `query_pool`.
    pub(crate) first_query: u32,
    /// Fallback descriptor pool when VK_KHR_push_descriptor is unavailable.
    pub(crate) desc_pool: Option<vk::DescriptorPool>,
    /// Snapshot of the queue's timestamp-usability flag at creation. False
    /// skips the per-buffer reset + two timestamp writes (and the read that
    /// would WAIT on queries nothing wrote).
    pub(crate) timestamps: bool,
    pub(crate) state: Mutex<CbState>,
}

impl Drop for QueueInner {
    fn drop(&mut self) {
        // Close the channel so the waiter drains the queued jobs and exits; join
        // before releasing anything so it never touches a half-dropped queue.
        drop(self.tx.take());
        let current = std::thread::current().id();
        let on_waiter =
            self.waiter.lock().as_ref().is_some_and(|h| h.thread().id() == current);
        let on_finisher = *self.finisher_tid.lock() == Some(current);
        if let Some(h) = self.waiter.lock().take() {
            // The last strong reference can be the waiter's (or its finisher's)
            // own while a job is still in flight, so this can run on a worker
            // thread; joining it there is EDEADLK or a circular join. The
            // channel close above ends the loop right after, so the thread
            // still exits.
            if !on_waiter && !on_finisher {
                let _ = h.join();
            }
        }
        let pool = *self.pool.lock();
        let frees: Vec<FreeCb> = self.free_cbs.lock().drain(..).collect();
        unsafe {
            self.device.device.destroy_command_pool(pool, None);
            for free in frees {
                if let Some(p) = free.desc_pool {
                    self.device.device.destroy_descriptor_pool(p, None);
                }
            }
            for qp in self.query_pools.lock().drain(..) {
                self.device.device.destroy_query_pool(qp, None);
            }
        }
    }
}

impl Queue {
    pub(crate) fn create(device: &Arc<DeviceInner>) -> Result<Arc<Queue>> {
        unsafe {
            let pool = device.device.create_command_pool(
                &vk::CommandPoolCreateInfo {
                    flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    queue_family_index: device.queue_family,
                    ..Default::default()
                },
                None,
            )?;
            let (tx, rx) = std::sync::mpsc::channel::<SubmitJob>();
            let vk_queue = device.device.get_device_queue(device.queue_family, 0);
            let inner = Arc::new(QueueInner {
                device: device.clone(),
                vk_queue,
                pool: Mutex::new(pool),
                free_cbs: Mutex::new(Vec::new()),
                query_pools: Mutex::new(Vec::new()),
                pending_waits: Mutex::new(Vec::new()),
                variants: Mutex::new(HashMap::new()),
                tx: Some(tx),
                waiter: Mutex::new(None),
                finisher_tid: Mutex::new(None),
                timestamps_ok: AtomicBool::new(true),
            });
            let waiter = {
                let device = device.clone();
                let queue = Arc::downgrade(&inner);
                std::thread::Builder::new()
                    .name("m2v-queue".into())
                    .spawn(move || waiter_loop(device, queue, rx))
                    .map_err(|e| Error::Invalid(format!("queue thread: {e}")))?
            };
            *inner.waiter.lock() = Some(waiter);
            let queue = Arc::new(Queue { inner });
            // Self-test the timestamp path: each probe buffer fills real GPU
            // work between its TOP and BOTTOM timestamps, so a clock that
            // measures execution must show end > start. Borealis stamps every
            // query with the submit-time clock — the span is always 0 no
            // matter how much work ran — so the per-buffer writes are pure
            // cost and disabling them changes nothing the caller can observe.
            let probe_buf = crate::buffer::Buffer::allocate(device, 32 << 20)?;
            let mut spans = Vec::new();
            for _ in 0..2 {
                let probe = queue.new_command_buffer()?;
                {
                    let enc = probe.begin()?;
                    drop(enc);
                    device.device.cmd_fill_buffer(
                        probe.inner.raw,
                        probe_buf.inner.buffer,
                        0,
                        vk::WHOLE_SIZE,
                        0,
                    );
                }
                probe.end()?;
                let (done_tx, done_rx) = std::sync::mpsc::channel();
                queue.submit(
                    &[&probe],
                    Some(Box::new(move |c| {
                        let _ = done_tx.send(c);
                    })),
                )?;
                match done_rx.recv_timeout(Duration::from_secs(15)) {
                    // A wedged probe leaves the flag on: the caller's own
                    // submits surface that device failure either way.
                    Ok(c) if c.error.is_none() => {
                        spans.push((c.gpu_start_ns, c.gpu_end_ns));
                    }
                    _ => break,
                }
            }
            if spans.len() == 2 && !timestamps_useful(&spans) {
                queue.inner.timestamps_ok.store(false, Ordering::Relaxed);
                eprintln!(
                    "m2v: device returns constant GPU timestamps; skipping per-buffer \
                     timestamp writes (gpu_start_ns/gpu_end_ns report 0)"
                );
            }
            Ok(queue)
        }
    }

    pub fn new_command_buffer(self: &Arc<Self>) -> Result<CommandBuffer> {
        let q_arc: Arc<QueueInner> = self.inner.clone();
        let q: &QueueInner = &q_arc;
        unsafe {
            /// Command buffers are allocated in batches: one
            /// vkAllocateCommandBuffers + one vkCreateQueryPool covers CB_BATCH
            /// buffers, which amortises ~10-20us per call on honeykrisp across
            /// submit bursts that drain the free list.
            const CB_BATCH: u32 = 8;
            let free = q.free_cbs.lock().pop();
            let (raw, query_pool, first_query, mut desc_pool) = match free {
                Some(f) => {
                    // No vkResetCommandBuffer: the pool was created with
                    // RESET_COMMAND_BUFFER, so vkBeginCommandBuffer resets the
                    // recycled buffer implicitly — that call is ~10-20us on
                    // honeykrisp and was pure overhead per submit.
                    if let Some(p) = f.desc_pool {
                        q.device.device.reset_descriptor_pool(
                            p,
                            vk::DescriptorPoolResetFlags::empty(),
                        )?;
                    }
                    (f.raw, f.query_pool, f.first_query, f.desc_pool)
                }
                None => {
                    let raws = q
                        .device
                        .device
                        .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                            command_pool: *q.pool.lock(),
                            level: vk::CommandBufferLevel::PRIMARY,
                            command_buffer_count: CB_BATCH,
                            ..Default::default()
                        })?;
                    let query_pool = q.device.device.create_query_pool(
                        &vk::QueryPoolCreateInfo {
                            query_type: vk::QueryType::TIMESTAMP,
                            query_count: CB_BATCH * 2,
                            ..Default::default()
                        },
                        None,
                    )?;
                    q.query_pools.lock().push(query_pool);
                    let mut free = q.free_cbs.lock();
                    for (i, raw) in raws.iter().enumerate().skip(1) {
                        free.push(FreeCb {
                            raw: *raw,
                            query_pool,
                            first_query: i as u32 * 2,
                            desc_pool: None,
                        });
                    }
                    (raws[0], query_pool, 0, None)
                }
            };
            // Fallback only: each command buffer owns a pool sized for several
            // encoders. Created whenever dispatch will use plain descriptor
            // sets (no extension, or the M2V_NO_PUSH_DESCRIPTOR override).
            if desc_pool.is_none() && !crate::encoder::use_push_descriptors(q.device.as_ref()) {
                let sizes = [vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 2048,
                }];
                desc_pool = Some(
                    q.device
                        .device
                        .create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo {
                                max_sets: 256,
                                pool_size_count: 1,
                                p_pool_sizes: sizes.as_ptr(),
                                ..Default::default()
                            },
                            None,
                        )
                        .expect("descriptor pool"),
                );
            }
            Ok(CommandBuffer {
                inner: Arc::new(CbInner {
                    queue: Arc::downgrade(&q_arc),
                    device: q.device.clone(),
                    raw,
                    query_pool,
                    first_query,
                    desc_pool,
                    timestamps: q.timestamps_ok.load(Ordering::Relaxed),
                    state: Mutex::new(CbState {
                        recording: false,
                        encoder_open: false,
                        ended: false,
                    }),
                }),
            })
        }
    }

    /// Test hook: whether the queue records per-buffer GPU timestamps.
    /// False when the creation probe found the device reports a constant.
    #[cfg(feature = "test-hooks")]
    pub fn timestamps_enabled(&self) -> bool {
        self.inner.timestamps_ok.load(Ordering::Relaxed)
    }

    pub fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        on_complete: Option<Box<dyn FnOnce(crate::Completion) + Send>>,
    ) -> Result<()> {
        if command_buffers.is_empty() {
            return Err(Error::Invalid("submit of zero command buffers".into()));
        }
        for cb in command_buffers {
            let st = cb.inner.state.lock();
            if st.recording || st.encoder_open || !st.ended {
                return Err(Error::Invalid(
                    "submit: command buffer is not ended (call end() first)".into(),
                ));
            }
        }
        let job = SubmitJob {
            vk_queue: self.inner.vk_queue,
            cbs: command_buffers.iter().map(|c| c.inner.clone()).collect(),
            signals: Vec::new(),
            on_complete,
        };
        self.inner
            .tx
            .as_ref()
            .ok_or_else(|| Error::Invalid("queue is shutting down".into()))?
            .send(job)
            .map_err(|_| Error::Invalid("queue thread is gone".into()))
    }

    /// Signal a timeline event on the GPU side, in submit order: a consumer
    /// waiting on the timeline observes `value` only after previously queued
    /// work. Returns once the signal is queued; wait on the event itself for
    /// completion. The job rides the queue thread: the `VkQueue` may only be
    /// submitted on from one thread at a time, so callers never submit
    /// directly (a caller-thread submit raced the waiter on Arc Pro B60 and
    /// segfaulted inside the driver).
    pub fn signal_event(self: &Arc<Self>, event: &Arc<Event>, value: u64) -> Result<()> {
        let job = SubmitJob {
            vk_queue: self.inner.vk_queue,
            cbs: Vec::new(),
            signals: vec![(event.clone(), value)],
            on_complete: None,
        };
        self.inner
            .tx
            .as_ref()
            .ok_or_else(|| Error::Invalid("queue is shutting down".into()))?
            .send(job)
            .map_err(|_| Error::Invalid("queue thread is gone".into()))
    }

    /// Make the NEXT submit on this queue wait until the event reaches `value`
    /// (Metal-style: the wait is queued on the GPU timeline, not host-blocking).
    pub fn wait_event(&self, event: &Arc<Event>, value: u64) -> Result<()> {
        self.inner
            .pending_waits
            .lock()
            .push((event.clone(), value));
        Ok(())
    }
}

struct InFlight {
    job: SubmitJob,
    /// Strong reference held until the GPU fence completes: dropping the
    /// caller's queue handle while a job is in flight must never destroy the
    /// command pool underneath executing command buffers.
    queue: Option<Arc<QueueInner>>,
    fence: vk::Fence,
    waits: Vec<(Arc<Event>, u64)>,
}

/// Two threads per queue: the waiter submits every job as it arrives and never
/// blocks on GPU completion; the finisher waits each fence in submit order,
/// converts the timestamps, recycles the command buffers and runs the
/// completion callback. Keeping the wait out of the submit path lets the GPU
/// stay fed while the caller is already encoding the next buffers — a single
/// round trip per burst instead of one per command buffer.
fn waiter_loop(device: Arc<DeviceInner>, queue: Weak<QueueInner>, rx: Receiver<SubmitJob>) {
    let (done_tx, done_rx) = std::sync::mpsc::channel::<InFlight>();
    let finisher = {
        let device = device.clone();
        std::thread::Builder::new()
            .name("m2v-finish".into())
            .spawn(move || finish_loop(device, done_rx))
            .expect("m2v-finish thread")
    };
    if let Some(q) = queue.upgrade() {
        *q.finisher_tid.lock() = Some(finisher.thread().id());
    }
    // Vulkan consumes these arrays during queue_submit2. Keep their storage
    // on the submitter; only the owning job and waits travel to the finisher.
    let mut cb_infos = Vec::new();
    let mut wait_infos = Vec::new();
    let mut signal_infos = Vec::new();
    while let Ok(job) = rx.recv() {
        let queue = job.cbs.first().and_then(|cb| cb.queue.upgrade());
        // Test-only delay so lifecycle tests can land a caller-side drop while
        // a job is in flight. Compiled only with --features test-hooks.
        #[cfg(feature = "test-hooks")]
        if let Ok(ms) = std::env::var("M2V_TEST_WAITER_DELAY_MS") {
            if let Ok(ms) = ms.parse::<u64>() {
                std::thread::sleep(Duration::from_millis(ms));
            }
        }
        let deadline_ns = device.submit_seconds_ns();
        let fence = device.fence_pool.lock().pop().map(Ok).unwrap_or_else(|| unsafe {
            device.device.create_fence(&vk::FenceCreateInfo::default(), None)
        });
        let fence = match fence {
            Ok(f) => f,
            Err(e) => {
                finish_with_error(job, e.into());
                continue;
            }
        };
        let waits: Vec<(Arc<Event>, u64)> = queue
            .as_ref()
            .map(|q| std::mem::take(&mut *q.pending_waits.lock()))
            .unwrap_or_default();
        cb_infos.clear();
        cb_infos.extend(job.cbs.iter().map(|cb| {
            vk::CommandBufferSubmitInfo::default().command_buffer(cb.raw)
        }));
        wait_infos.clear();
        wait_infos.extend(waits.iter().map(|(event, value)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(event.semaphore)
                .value(*value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        }));
        signal_infos.clear();
        signal_infos.extend(job.signals.iter().map(|(event, value)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(event.semaphore)
                .value(*value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        }));
        let submit_infos = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .signal_semaphore_infos(&signal_infos)
            .command_buffer_infos(&cb_infos)];
        let submit_result =
            unsafe { device.device.queue_submit2(job.vk_queue, &submit_infos, fence) };
        if let Err(e) = submit_result {
            unsafe { device.device.destroy_fence(fence, None) };
            finish_with_error(job, e.into());
            continue;
        }
        // The finisher outlives this channel (dropped below after the loop); a
        // dead finisher (panicked callback) fails the job loudly instead of
        // leaving its wait unreaped.
        if let Err(std::sync::mpsc::SendError(flight)) =
            done_tx.send(InFlight { job, queue, fence, waits })
        {
            unsafe {
                let _ = device
                    .device
                    .wait_for_fences(&[flight.fence], true, deadline_ns);
                device.device.destroy_fence(flight.fence, None);
            }
            finish_with_error(flight.job, Error::Invalid("queue finisher is gone".into()));
            break;
        }
    }
    drop(done_tx);
    let _ = finisher.join();
}

/// Waits each submitted job's fence in order and finishes it: timestamps,
/// command-buffer recycling, completion callback. GPU-bound waits only ever
/// happen here, so the submitter above never stalls behind execution.
fn finish_loop(device: Arc<DeviceInner>, rx: Receiver<InFlight>) {
    while let Ok(flight) = rx.recv() {
        let InFlight { job, queue, fence, waits } = flight;
        // Test-only delay so lifecycle tests can land a caller-side drop while
        // a job is in flight. Compiled only with --features test-hooks.
        #[cfg(feature = "test-hooks")]
        if let Ok(ms) = std::env::var("M2V_TEST_WAITER_DELAY_MS") {
            if let Ok(ms) = ms.parse::<u64>() {
                std::thread::sleep(Duration::from_millis(ms));
            }
        }
        let deadline_ns = device.submit_seconds_ns();
        let outcome = unsafe { device.device.wait_for_fences(&[fence], true, deadline_ns) };
        // `completed`: the fence signaled, so the command buffers may be
        // recycled; a job that survives two waits stays unrecycled (leaked,
        // never reused while possibly still executing).
        let (error, completed) = match outcome {
            Ok(()) => (None, true),
            Err(vk::Result::TIMEOUT) => {
                // Standing rule: every submit must finish inside the limit.
                #[cfg(debug_assertions)]
                eprintln!(
                    "m2v: submit exceeded the {:.1}s limit (M2V_MAX_SUBMIT_MS); waiting idle",
                    deadline_ns as f64 / 1e9
                );
                // A submit that waits on a timeline value nobody signals can
                // not be waited out: the queue stays blocked and the fence
                // would never signal. Cancel only this job's waits (signal
                // the values it asked for), then wait its own fence again —
                // never the whole device, which would hang on a pipelined
                // sibling submit's unsatisfied timeline wait.
                for (event, value) in &waits {
                    let _ = unsafe {
                        device.device.signal_semaphore(
                            &vk::SemaphoreSignalInfo::default()
                                .semaphore(event.semaphore)
                                .value(*value),
                        )
                    };
                }
                let done = unsafe {
                    device.device.wait_for_fences(&[fence], true, deadline_ns).is_ok()
                };
                (
                    Some(Error::Invalid(format!(
                        "submit exceeded M2V_MAX_SUBMIT_MS ({:.1}s)",
                        deadline_ns as f64 / 1e9
                    ))),
                    done,
                )
            }
            Err(e) => (Some(e.into()), true),
        };
        // Recycle only a fence the wait resolved; a timed-out or failed
        // submit leaves its state uncertain, so that one is destroyed.
        if error.is_none() {
            match unsafe { device.device.reset_fences(&[fence]) } {
                Ok(()) => device.fence_pool.lock().push(fence),
                Err(_) => unsafe { device.device.destroy_fence(fence, None) },
            }
        } else {
            unsafe { device.device.destroy_fence(fence, None) };
        }

        // GPU timestamps: TOP of the first buffer to BOTTOM of the last.
        // With timestamps disabled nothing wrote the queries, and a WAIT read
        // on an unwritten query would park the finisher forever.
        let (gpu_start_ns, gpu_end_ns) =
            if error.is_none() && !job.cbs.is_empty() && job.cbs[0].timestamps {
                unsafe { read_span_ns(&device, &job.cbs) }
            } else {
                (0, 0)
            };

        if let (Some(q), true) = (queue, completed) {
            recycle(&q, job.cbs);
        }
        if let Some(cb) = job.on_complete {
            cb(crate::Completion { error, gpu_start_ns, gpu_end_ns });
        }
    }
}

fn finish_with_error(job: SubmitJob, error: Error) {
    if let Some(cb) = job.on_complete {
        cb(crate::Completion { error: Some(error), gpu_start_ns: 0, gpu_end_ns: 0 });
    }
}

/// Whether the creation probes showed a clock worth recording: any probe
/// with `end > start`. The probe buffers carry a large fill, so a clock
/// that measures execution always spans; a constant or submit-time clock
/// shows 0 no matter what ran between the stamps.
fn timestamps_useful(spans: &[(u64, u64)]) -> bool {
    spans.iter().any(|&(start, end)| end > start)
}

#[cfg(test)]
mod tests {
    use super::timestamps_useful;

    #[test]
    fn constant_clock_is_useless() {
        // Borealis: every query stamped with the same submit-time value.
        assert!(!timestamps_useful(&[
            (5896974725750, 5896974725750),
            (5896974725750, 5896974725750)
        ]));
        // A submit-time clock advances between submissions but never spans.
        assert!(!timestamps_useful(&[(100, 100), (105, 105)]));
        assert!(!timestamps_useful(&[(0, 0), (0, 0)]));
        assert!(!timestamps_useful(&[]));
    }

    #[test]
    fn spanning_clock_is_useful() {
        assert!(timestamps_useful(&[(100, 104), (104, 104)]));
        assert!(timestamps_useful(&[(100, 100), (100, 103)]));
    }
}

unsafe fn read_span_ns(device: &DeviceInner, cbs: &[Arc<CbInner>]) -> (u64, u64) {
    let read = |pool: vk::QueryPool, idx: u32| -> u64 {
        let mut v = [0u64; 1];
        let _ = device.device.get_query_pool_results(
            pool,
            idx,
            &mut v,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
        v[0]
    };
    let start = read(cbs[0].query_pool, cbs[0].first_query);
    let end = read(cbs[cbs.len() - 1].query_pool, cbs[cbs.len() - 1].first_query + 1);
    let p = device.timestamp_period as f64;
    ((start as f64 * p) as u64, (end as f64 * p) as u64)
}

fn recycle(queue: &QueueInner, cbs: Vec<Arc<CbInner>>) {
    let mut free = queue.free_cbs.lock();
    for cb in cbs {
        free.push(FreeCb {
            raw: cb.raw,
            query_pool: cb.query_pool,
            first_query: cb.first_query,
            desc_pool: cb.desc_pool,
        });
    }
}

/// Timeline semaphore. Values are monotonic; `wait` blocks the host.
pub struct Event {
    pub(crate) device: Weak<DeviceInner>,
    pub(crate) semaphore: vk::Semaphore,
}

impl Event {
    pub(crate) fn create(device: &Arc<DeviceInner>) -> Arc<Event> {
        let semaphore = unsafe {
            let mut ty = vk::SemaphoreTypeCreateInfo {
                semaphore_type: vk::SemaphoreType::TIMELINE,
                initial_value: 0,
                ..Default::default()
            };
            device.device.create_semaphore(
                &vk::SemaphoreCreateInfo {
                    p_next: &mut ty as *mut _ as *mut std::ffi::c_void,
                    ..Default::default()
                },
                None,
            )
        }
        .expect("timeline semaphore");
        Arc::new(Event { device: Arc::downgrade(device), semaphore })
    }

    /// Signal the semaphore from the host (vkSignalSemaphore). Releases any
    /// queued `wait_event` for `value` or lower without GPU work — the
    /// MTLSharedEvent `signaledValue` setter equivalent. `value` must exceed
    /// the current counter (Vulkan requires monotonic timeline signals).
    pub fn signal(&self, value: u64) -> Result<()> {
        let device = self
            .device
            .upgrade()
            .ok_or_else(|| Error::Invalid("device is gone".into()))?;
        unsafe {
            device.device.signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(self.semaphore)
                    .value(value),
            )?;
        }
        Ok(())
    }

    /// Last signalled value (0 if never signalled).
    pub fn signaled_value(&self) -> Result<u64> {
        let device = self
            .device
            .upgrade()
            .ok_or_else(|| Error::Invalid("device is gone".into()))?;
        unsafe { Ok(device.device.get_semaphore_counter_value(self.semaphore)?) }
    }

    /// Block until the semaphore reaches `value` or `timeout` elapses.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<()> {
        let device = self
            .device
            .upgrade()
            .ok_or_else(|| Error::Invalid("device is gone".into()))?;
        unsafe {
            device.device.wait_semaphores(
                &vk::SemaphoreWaitInfo {
                    semaphore_count: 1,
                    p_semaphores: &self.semaphore,
                    p_values: &value,
                    ..Default::default()
                },
                timeout.as_nanos() as u64,
            )?;
        }
        Ok(())
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Some(device) = self.device.upgrade() {
            unsafe { device.device.destroy_semaphore(self.semaphore, None) };
        }
    }
}
