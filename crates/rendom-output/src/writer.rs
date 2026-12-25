use crate::{
    ExrWriteOptions, OutputError, OutputErrorCode, PngWriteOptions, write_exr, write_exr_image,
    write_png,
};
use crossbeam_channel::{Receiver, Sender};
use rendom_image::Frame;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Configuration for the bounded off-thread [`FrameWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameWriterConfig {
    /// Number of background writer threads.
    pub workers: usize,
    /// Strict upper bound on frames held simultaneously by the writer (waiting + actively writing).
    /// When this limit is reached, [`FrameWriter::submit`] blocks until a worker finishes a frame.
    pub max_waiting_frames: usize,
}

impl Default for FrameWriterConfig {
    fn default() -> Self {
        Self {
            workers: 2,
            max_waiting_frames: 4,
        }
    }
}

/// Destination artifact to write for a submitted [`Frame`].
#[derive(Debug, Clone)]
pub enum OutputTarget {
    /// Write a single layer (or the primary `"color"` layer when `layer_name` is `None`) as PNG.
    Png {
        path: PathBuf,
        layer_name: Option<String>,
        options: PngWriteOptions,
    },
    /// Write the full multi-layer [`Frame`] as an OpenEXR file.
    Exr {
        path: PathBuf,
        options: ExrWriteOptions,
    },
    /// Write one named layer from the [`Frame`] as a single-layer OpenEXR file.
    ExrLayer {
        path: PathBuf,
        layer_name: String,
        options: ExrWriteOptions,
    },
}

/// A unit of work accepted by [`FrameWriter::submit`].
#[derive(Debug, Clone)]
pub struct FrameWriteJob {
    pub frame: Frame,
    pub targets: Vec<OutputTarget>,
}

/// Snapshot of [`FrameWriter`] activity for monitoring and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameWriterStats {
    pub submitted: usize,
    pub completed: usize,
    pub failed: usize,
    pub in_flight: usize,
    pub peak_in_flight: usize,
    pub blocked_submits: usize,
}

/// Pluggable sink that executes one [`FrameWriteJob`] on a worker thread.
///
/// The default [`DiskWriteBackend`] writes PNG/EXR atomically to disk. Tests can inject custom
/// backends to simulate slow storage or disk-full errors deterministically without touching 200+ GB of disk.
pub trait WriteBackend: Send + Sync + 'static {
    fn write_job(&self, job: &FrameWriteJob) -> Result<(), OutputError>;
}

/// Production backend writing PNG and EXR files atomically to disk.
#[derive(Debug, Default, Clone, Copy)]
pub struct DiskWriteBackend;

impl WriteBackend for DiskWriteBackend {
    fn write_job(&self, job: &FrameWriteJob) -> Result<(), OutputError> {
        for target in &job.targets {
            match target {
                OutputTarget::Png {
                    path,
                    layer_name,
                    options,
                } => {
                    let layer = match layer_name {
                        Some(name) => job.frame.layer(name).ok_or_else(|| {
                            OutputError::new(
                                OutputErrorCode::OutputInvalidImage,
                                format!("frame has no layer named '{name}' for PNG output"),
                                "Pass an existing layer name or None to write the primary colour layer.",
                                Some(path.clone()),
                            )
                        })?,
                        None => job.frame.color().ok_or_else(|| {
                            OutputError::new(
                                OutputErrorCode::OutputInvalidImage,
                                "frame has no colour layer for PNG output",
                                "Add a Layer::color to the Frame or specify a layer name.",
                                Some(path.clone()),
                            )
                        })?,
                    };
                    write_png(path, layer.image(), *options)?;
                }
                OutputTarget::Exr { path, options } => {
                    write_exr(path, &job.frame, *options)?;
                }
                OutputTarget::ExrLayer {
                    path,
                    layer_name,
                    options,
                } => {
                    let layer = job.frame.layer(layer_name).ok_or_else(|| {
                        OutputError::new(
                            OutputErrorCode::OutputInvalidImage,
                            format!("frame has no layer named '{layer_name}' for EXR output"),
                            "Pass an existing layer name present on the Frame.",
                            Some(path.clone()),
                        )
                    })?;
                    write_exr_image(path, layer.name(), layer.kind(), layer.image(), *options)?;
                }
            }
        }
        Ok(())
    }
}

/// Per-frame completion receipt returned by [`FrameWriter::submit`] and
/// [`FrameWriter::submit_with_callback`].
///
/// Resolves only after every target of that frame has been renamed to its final path on disk
/// (or after writing that frame fails or panics). Never waits forever if the writer closes.
#[derive(Debug)]
pub struct FrameWriteReceipt {
    frame_index: u32,
    rx: Receiver<Result<(), OutputError>>,
}

impl FrameWriteReceipt {
    /// The frame index of the submitted [`FrameWriteJob`].
    pub const fn frame_index(&self) -> u32 {
        self.frame_index
    }

    /// Waits until this frame has been committed to its final path on disk or failed.
    pub fn wait(self) -> Result<(), OutputError> {
        match self.rx.recv() {
            Ok(res) => res,
            Err(_) => Err(OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                format!(
                    "writer stopped before reporting result for frame {}",
                    self.frame_index
                ),
                "Inspect writer errors and resubmit the frame.",
                None,
            )),
        }
    }

    /// Returns `Some(result)` if this frame has already finished, or `None` if it is still queued
    /// or being written.
    pub fn try_wait(&self) -> Option<Result<(), OutputError>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(Err(OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                format!(
                    "writer stopped before reporting result for frame {}",
                    self.frame_index
                ),
                "Inspect writer errors and resubmit the frame.",
                None,
            ))),
        }
    }
}

type FrameDoneCallback = Box<dyn FnOnce(u32, &Result<(), OutputError>) + Send + 'static>;

struct QueuedJob {
    job: FrameWriteJob,
    reply: Sender<Result<(), OutputError>>,
    on_done: Option<FrameDoneCallback>,
}

struct SharedState {
    max_waiting_frames: usize,
    in_flight_lock: Mutex<usize>,
    in_flight_cv: Condvar,
    alive_workers: AtomicUsize,
    submitted: AtomicUsize,
    completed: AtomicUsize,
    failed: AtomicUsize,
    peak_in_flight: AtomicUsize,
    blocked_submits: AtomicUsize,
    first_error: Mutex<Option<OutputError>>,
}

impl SharedState {
    fn acquire_slot(&self) -> Result<(), OutputError> {
        let mut guard = self
            .in_flight_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        while *guard >= self.max_waiting_frames {
            if self.alive_workers.load(Ordering::Acquire) == 0 {
                return Err(self.take_error().unwrap_or_else(|| {
                    OutputError::new(
                        OutputErrorCode::OutputWriterClosed,
                        "all output worker threads exited unexpectedly",
                        "Inspect worker errors and recreate FrameWriter.",
                        None,
                    )
                }));
            }
            if !waited {
                self.blocked_submits.fetch_add(1, Ordering::Relaxed);
                waited = true;
            }
            guard = self
                .in_flight_cv
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        if self.alive_workers.load(Ordering::Acquire) == 0 {
            return Err(self.take_error().unwrap_or_else(|| {
                OutputError::new(
                    OutputErrorCode::OutputWriterClosed,
                    "all output worker threads exited unexpectedly",
                    "Inspect worker errors and recreate FrameWriter.",
                    None,
                )
            }));
        }
        *guard += 1;
        let current = *guard;
        self.peak_in_flight.fetch_max(current, Ordering::Relaxed);
        Ok(())
    }

    fn release_slot(&self) {
        let mut guard = self
            .in_flight_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = guard.saturating_sub(1);
        self.in_flight_cv.notify_one();
    }

    fn worker_exited(&self) {
        self.alive_workers.fetch_sub(1, Ordering::AcqRel);
        let _guard = self
            .in_flight_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.in_flight_cv.notify_all();
    }

    fn snapshot(&self) -> FrameWriterStats {
        let in_flight = *self
            .in_flight_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        FrameWriterStats {
            submitted: self.submitted.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            in_flight,
            peak_in_flight: self.peak_in_flight.load(Ordering::Relaxed),
            blocked_submits: self.blocked_submits.load(Ordering::Relaxed),
        }
    }

    fn record_error(&self, err: OutputError) {
        let mut guard = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(err);
        }
    }

    fn take_error(&self) -> Option<OutputError> {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

struct SlotGuard<'a> {
    state: &'a SharedState,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.state.release_slot();
    }
}

struct WorkerExitGuard {
    state: Arc<SharedState>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.state.worker_exited();
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Bounded off-thread frame writer that never holds more than `max_waiting_frames` frames in memory.
pub struct FrameWriter {
    tx: Option<Sender<QueuedJob>>,
    workers: Vec<JoinHandle<()>>,
    state: Arc<SharedState>,
}

impl FrameWriter {
    /// Starts a writer pool using the default atomic disk backend.
    pub fn new(config: FrameWriterConfig) -> Result<Self, OutputError> {
        Self::with_backend(config, Arc::new(DiskWriteBackend))
    }

    /// Starts a writer pool with a custom [`WriteBackend`].
    pub fn with_backend(
        config: FrameWriterConfig,
        backend: Arc<dyn WriteBackend>,
    ) -> Result<Self, OutputError> {
        if config.workers == 0 || config.max_waiting_frames == 0 {
            return Err(OutputError::new(
                OutputErrorCode::OutputInvalidImage,
                format!(
                    "FrameWriterConfig requires workers >= 1 and max_waiting_frames >= 1 (got workers={}, max_waiting_frames={})",
                    config.workers, config.max_waiting_frames
                ),
                "Set both workers and max_waiting_frames to at least 1.",
                None,
            ));
        }

        let (tx, rx): (Sender<QueuedJob>, Receiver<QueuedJob>) =
            crossbeam_channel::bounded(config.max_waiting_frames);

        let state = Arc::new(SharedState {
            max_waiting_frames: config.max_waiting_frames,
            in_flight_lock: Mutex::new(0),
            in_flight_cv: Condvar::new(),
            alive_workers: AtomicUsize::new(0),
            submitted: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            blocked_submits: AtomicUsize::new(0),
            first_error: Mutex::new(None),
        });

        let mut workers = Vec::with_capacity(config.workers);
        for worker_idx in 0..config.workers {
            let rx = rx.clone();
            let worker_state = Arc::clone(&state);
            let backend = Arc::clone(&backend);
            state.alive_workers.fetch_add(1, Ordering::AcqRel);
            let handle = thread::Builder::new()
                .name(format!("rendom-output-{worker_idx}"))
                .spawn(move || {
                    let state = worker_state;
                    let _exit_guard = WorkerExitGuard {
                        state: Arc::clone(&state),
                    };
                    while let Ok(task) = rx.recv() {
                        let slot_guard = SlotGuard { state: &state };
                        let frame_index = task.job.frame.metadata().frame_index;
                        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                            || backend.write_job(&task.job),
                        )) {
                            Ok(r) => r,
                            Err(payload) => {
                                let msg = panic_payload_message(&*payload);
                                Err(OutputError::new(
                                    OutputErrorCode::OutputIoError,
                                    format!(
                                        "output worker panicked while writing frame {frame_index}: {msg}"
                                    ),
                                    "Inspect the panic cause and resubmit the affected frame.",
                                    None,
                                ))
                            }
                        };
                        // Drop frame buffers before releasing the slot so memory stays strictly bounded.
                        drop(task.job);
                        match &res {
                            Ok(()) => {
                                state.completed.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(err) => {
                                state.failed.fetch_add(1, Ordering::Relaxed);
                                state.record_error(err.clone());
                            }
                        }
                        if let Some(cb) = task.on_done {
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                cb(frame_index, &res);
                            }));
                        }
                        drop(slot_guard);
                        let _ = task.reply.send(res);
                    }
                })
                .map_err(|e| {
                    state.worker_exited();
                    OutputError::from_io(e, "<thread>", "spawn output worker thread")
                })?;
            workers.push(handle);
        }

        Ok(Self {
            tx: Some(tx),
            workers,
            state,
        })
    }

    /// Submits a frame for off-thread writing and returns a [`FrameWriteReceipt`] that resolves
    /// only after every target file for that frame has its final name on disk.
    ///
    /// Blocks when `max_waiting_frames` frames are already held by the writer so memory stays
    /// bounded and no frames are dropped on a slow disk.
    pub fn submit(&self, job: FrameWriteJob) -> Result<FrameWriteReceipt, OutputError> {
        self.submit_inner(job, None)
    }

    /// Submits a frame for off-thread writing with a completion callback invoked on the worker
    /// thread immediately after that frame reaches its final path on disk (or fails).
    pub fn submit_with_callback<F>(
        &self,
        job: FrameWriteJob,
        on_done: F,
    ) -> Result<FrameWriteReceipt, OutputError>
    where
        F: FnOnce(u32, &Result<(), OutputError>) + Send + 'static,
    {
        self.submit_inner(job, Some(Box::new(on_done)))
    }

    fn submit_inner(
        &self,
        job: FrameWriteJob,
        on_done: Option<FrameDoneCallback>,
    ) -> Result<FrameWriteReceipt, OutputError> {
        let tx = self.tx.as_ref().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "cannot submit frame after FrameWriter has been closed",
                "Create a new FrameWriter before submitting additional frames.",
                None,
            )
        })?;

        self.state.acquire_slot()?;
        self.state.submitted.fetch_add(1, Ordering::Relaxed);
        let frame_index = job.frame.metadata().frame_index;
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        let queued = QueuedJob {
            job,
            reply: reply_tx,
            on_done,
        };
        if tx.send(queued).is_err() {
            self.state.release_slot();
            return Err(self.state.take_error().unwrap_or_else(|| {
                OutputError::new(
                    OutputErrorCode::OutputWriterClosed,
                    "output worker channel closed unexpectedly",
                    "Check worker error logs and recreate FrameWriter.",
                    None,
                )
            }));
        }
        Ok(FrameWriteReceipt {
            frame_index,
            rx: reply_rx,
        })
    }

    /// Returns a live snapshot of writer counters.
    pub fn stats(&self) -> FrameWriterStats {
        self.state.snapshot()
    }

    /// Waits for all queued frames to finish writing and joins all worker threads.
    ///
    /// Returns the first [`OutputError`] encountered by any worker (including panics), if any occurred.
    pub fn finish(mut self) -> Result<FrameWriterStats, OutputError> {
        self.tx.take();
        for handle in self.workers.drain(..) {
            if let Err(payload) = handle.join() {
                let msg = panic_payload_message(&*payload);
                self.state.record_error(OutputError::new(
                    OutputErrorCode::OutputIoError,
                    format!("output worker thread panicked: {msg}"),
                    "Inspect the panic cause and retry.",
                    None,
                ));
            }
        }
        if let Some(err) = self.state.take_error() {
            return Err(err);
        }
        Ok(self.state.snapshot())
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}
