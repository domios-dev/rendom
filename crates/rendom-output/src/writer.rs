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

struct SharedState {
    max_waiting_frames: usize,
    in_flight_lock: Mutex<usize>,
    in_flight_cv: Condvar,
    submitted: AtomicUsize,
    completed: AtomicUsize,
    failed: AtomicUsize,
    peak_in_flight: AtomicUsize,
    blocked_submits: AtomicUsize,
    first_error: Mutex<Option<OutputError>>,
}

impl SharedState {
    fn acquire_slot(&self) {
        let mut guard = self.in_flight_lock.lock().unwrap();
        let mut waited = false;
        while *guard >= self.max_waiting_frames {
            if !waited {
                self.blocked_submits.fetch_add(1, Ordering::Relaxed);
                waited = true;
            }
            guard = self.in_flight_cv.wait(guard).unwrap();
        }
        *guard += 1;
        let current = *guard;
        self.peak_in_flight.fetch_max(current, Ordering::Relaxed);
    }

    fn release_slot(&self) {
        let mut guard = self.in_flight_lock.lock().unwrap();
        *guard = guard.saturating_sub(1);
        self.in_flight_cv.notify_one();
    }

    fn snapshot(&self) -> FrameWriterStats {
        let in_flight = *self.in_flight_lock.lock().unwrap();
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
        let mut guard = self.first_error.lock().unwrap();
        if guard.is_none() {
            *guard = Some(err);
        }
    }

    fn take_error(&self) -> Option<OutputError> {
        self.first_error.lock().unwrap().clone()
    }
}

/// Bounded off-thread frame writer that never holds more than `max_waiting_frames` frames in memory.
pub struct FrameWriter {
    tx: Option<Sender<FrameWriteJob>>,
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

        let (tx, rx): (Sender<FrameWriteJob>, Receiver<FrameWriteJob>) =
            crossbeam_channel::bounded(config.max_waiting_frames);

        let state = Arc::new(SharedState {
            max_waiting_frames: config.max_waiting_frames,
            in_flight_lock: Mutex::new(0),
            in_flight_cv: Condvar::new(),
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
            let state = Arc::clone(&state);
            let backend = Arc::clone(&backend);
            let handle = thread::Builder::new()
                .name(format!("rendom-output-{worker_idx}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let res = backend.write_job(&job);
                        // Drop frame buffers before releasing the slot so memory stays strictly bounded.
                        drop(job);
                        match res {
                            Ok(()) => {
                                state.completed.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(err) => {
                                state.failed.fetch_add(1, Ordering::Relaxed);
                                state.record_error(err);
                            }
                        }
                        state.release_slot();
                    }
                })
                .map_err(|e| OutputError::from_io(e, "<thread>", "spawn output worker thread"))?;
            workers.push(handle);
        }

        Ok(Self {
            tx: Some(tx),
            workers,
            state,
        })
    }

    /// Submits a frame for off-thread writing.
    ///
    /// Blocks when `max_waiting_frames` frames are already held by the writer so memory stays
    /// bounded and no frames are dropped on a slow disk.
    pub fn submit(&self, job: FrameWriteJob) -> Result<(), OutputError> {
        if let Some(err) = self.state.take_error() {
            return Err(err);
        }
        let tx = self.tx.as_ref().ok_or_else(|| {
            OutputError::new(
                OutputErrorCode::OutputWriterClosed,
                "cannot submit frame after FrameWriter has been closed",
                "Create a new FrameWriter before submitting additional frames.",
                None,
            )
        })?;

        self.state.acquire_slot();
        self.state.submitted.fetch_add(1, Ordering::Relaxed);
        if tx.send(job).is_err() {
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
        Ok(())
    }

    /// Returns a live snapshot of writer counters.
    pub fn stats(&self) -> FrameWriterStats {
        self.state.snapshot()
    }

    /// Waits for all queued frames to finish writing and joins all worker threads.
    ///
    /// Returns the first [`OutputError`] encountered by any worker, if any occurred.
    pub fn finish(mut self) -> Result<FrameWriterStats, OutputError> {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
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
