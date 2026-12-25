//! Public data types for `rendom-jobs`.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::sys::StopSignal;

/// A single frame to be rendered, identified by its frame number and opaque identity bytes.
///
/// The queue never inspects or interprets `identity`. If the recorded identity for a
/// frame matches `identity` (and any output verifier reports the result intact), that
/// frame is considered up to date and is not drawn again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameSpec {
    pub frame: u32,
    pub identity: Vec<u8>,
}

impl FrameSpec {
    /// Create a frame specification from a frame number and opaque identity bytes.
    pub fn new(frame: u32, identity: impl Into<Vec<u8>>) -> Self {
        Self {
            frame,
            identity: identity.into(),
        }
    }
}

/// Execution mode passed through to the drawing function or ticket for every frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobMode {
    /// Run at full speed.
    Full,
    /// Be gentle to the desktop / shared machine.
    Gentle,
}

impl JobMode {
    pub(crate) fn to_u8(self) -> u8 {
        match self {
            JobMode::Full => 0,
            JobMode::Gentle => 1,
        }
    }

    pub(crate) fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(JobMode::Full),
            1 => Some(JobMode::Gentle),
            _ => None,
        }
    }
}

/// Order in which open frames are handed out by the queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameOrder {
    /// Ascending frame number order.
    Sequential,
    /// First draw a coarse set spanning the whole film, then fill gaps in halving passes.
    ///
    /// When `initial_stride` is `None`, the queue picks a power-of-two stride based on
    /// the frame count so the first pass samples across the entire range.
    CoarseToFine { initial_stride: Option<u32> },
    /// Exact caller-supplied list of frame numbers. Any frames in the job spec omitted
    /// from the list are appended in ascending order.
    Custom(Vec<u32>),
}

impl FrameOrder {
    /// Convenience constructor for automatic coarse-to-fine ordering.
    pub fn coarse_to_fine() -> Self {
        Self::CoarseToFine {
            initial_stride: None,
        }
    }

    /// Convenience constructor for coarse-to-fine ordering with an explicit initial stride.
    pub fn coarse_to_fine_with_stride(stride: u32) -> Self {
        Self::CoarseToFine {
            initial_stride: Some(stride),
        }
    }
}

/// Configuration for a frame job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobConfig {
    /// Mode forwarded to the drawing function (`Full` or `Gentle`).
    pub mode: JobMode,
    /// Order in which frames are handed out.
    pub order: FrameOrder,
    /// Maximum number of draw attempts per frame before marking it permanently failed.
    /// Defaults to `3` (1 initial try + 2 retries). Must be at least `1`.
    pub max_attempts: u32,
    /// Time without completion or heartbeat before a live process holding a frame is
    /// reported as hung and its frame is handed to another worker. The hung process is
    /// never killed by the queue, and its result still counts if it comes first.
    ///
    /// A frame is handed on for this reason only once: if the second worker is slow as well,
    /// that is reported, and the queue waits until one of the two finishes or its process
    /// ends. Otherwise slow frames would be drawn again and again.
    ///
    /// If the second worker gives no sign for [`JobConfig::STUCK_AFTER`] times this limit, the
    /// others stop waiting: the frame fails with `job.frame_stuck`, which names the frame and
    /// the workers. A result that comes later still counts. Defaults to 120 seconds.
    pub hang_timeout: Duration,
    /// Maximum number of frames one process may hold under way at once via [`crate::FrameTicket`]s.
    /// Defaults to `3` so rendering frame N+1 can overlap readback and disk write of frame N.
    /// Must be at least `1`.
    pub max_in_flight_per_worker: usize,
}

impl JobConfig {
    /// After how many times `hang_timeout` without a sign a frame that was already handed on
    /// once is given up.
    pub const STUCK_AFTER: u32 = 10;
}

impl Default for JobConfig {
    fn default() -> Self {
        Self {
            mode: JobMode::Full,
            order: FrameOrder::Sequential,
            max_attempts: 3,
            hang_timeout: Duration::from_secs(120),
            max_in_flight_per_worker: 3,
        }
    }
}

/// Complete specification of a job opened in a job directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobSpec {
    pub frames: Vec<FrameSpec>,
    pub config: JobConfig,
}

impl JobSpec {
    /// Create a job specification with default configuration.
    pub fn new(frames: Vec<FrameSpec>) -> Self {
        Self {
            frames,
            config: JobConfig::default(),
        }
    }

    /// Set the job configuration.
    pub fn with_config(mut self, config: JobConfig) -> Self {
        self.config = config;
        self
    }

    /// Set the execution mode (`Full` or `Gentle`).
    pub fn with_mode(mut self, mode: JobMode) -> Self {
        self.config.mode = mode;
        self
    }

    /// Set the frame ordering.
    pub fn with_order(mut self, order: FrameOrder) -> Self {
        self.config.order = order;
        self
    }

    /// Set the maximum draw attempts per frame.
    pub fn with_max_attempts(mut self, max_attempts: u32) -> Self {
        self.config.max_attempts = max_attempts;
        self
    }

    /// Set the hang detection timeout.
    pub fn with_hang_timeout(mut self, hang_timeout: Duration) -> Self {
        self.config.hang_timeout = hang_timeout;
        self
    }

    /// Set how many tickets one process may hold simultaneously (default 3).
    pub fn with_max_in_flight_per_worker(mut self, max_in_flight: usize) -> Self {
        self.config.max_in_flight_per_worker = max_in_flight;
        self
    }
}

/// Structured error codes returned by `rendom-jobs` (lowercase dot-separated RENDOM style).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    InvalidSpec,
    DuplicateFrame,
    InvalidOrder,
    UnknownFrameInOrder,
    DuplicateFrameInOrder,
    ConcurrentSpecMismatch,
    IoError,
    StateDamaged,
    RecordDamaged,
    FrameFailed,
    FrameStuck,
}

impl ErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidSpec => "job.invalid_spec",
            Self::DuplicateFrame => "job.duplicate_frame",
            Self::InvalidOrder => "job.invalid_order",
            Self::UnknownFrameInOrder => "job.unknown_frame_in_order",
            Self::DuplicateFrameInOrder => "job.duplicate_frame_in_order",
            Self::ConcurrentSpecMismatch => "job.concurrent_spec_mismatch",
            Self::IoError => "job.io_error",
            Self::StateDamaged => "job.state_damaged",
            Self::RecordDamaged => "job.record_damaged",
            Self::FrameFailed => "job.frame_failed",
            Self::FrameStuck => "job.frame_stuck",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured queue error carrying a code, human-readable message, and concrete next step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobError {
    pub code: ErrorCode,
    pub message: String,
    pub next_step: String,
}

impl JobError {
    pub fn new(code: ErrorCode, message: impl Into<String>, next_step: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            next_step: next_step.into(),
        }
    }

    pub(crate) fn io(
        context: impl fmt::Display,
        err: std::io::Error,
        next_step: impl Into<String>,
    ) -> Self {
        Self::new(ErrorCode::IoError, format!("{context}: {err}"), next_step)
    }
}

impl fmt::Display for JobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} Next step: {}",
            self.code, self.message, self.next_step
        )
    }
}

impl std::error::Error for JobError {}

/// Failure returned by a caller's drawing function or ticket failure report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrawError {
    pub code: String,
    pub message: String,
    pub next_step: String,
}

impl DrawError {
    /// Create a draw failure with default code (`job.frame_failed`) and default next step.
    pub fn new(message: impl Into<String>) -> Self {
        let message = message.into();
        Self {
            code: ErrorCode::FrameFailed.as_str().to_string(),
            message,
            next_step:
                "Inspect the frame draw failure, fix the underlying issue, and re-run the job."
                    .to_string(),
        }
    }

    /// Create a draw failure with explicit code, message, and next step.
    pub fn with_details(
        code: impl Into<String>,
        message: impl Into<String>,
        next_step: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            next_step: next_step.into(),
        }
    }

    /// Override the error code.
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = code.into();
        self
    }

    /// Override the next step.
    pub fn with_next_step(mut self, next_step: impl Into<String>) -> Self {
        self.next_step = next_step.into();
        self
    }
}

impl From<String> for DrawError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for DrawError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl fmt::Display for DrawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} Next step: {}",
            self.code, self.message, self.next_step
        )
    }
}

impl std::error::Error for DrawError {}

/// Context passed to the drawing function for one frame inside [`crate::JobQueue::run`].
pub struct DrawContext<'a> {
    /// Frame number to draw.
    pub frame: u32,
    /// Opaque frame identity bytes supplied by the caller.
    pub identity: &'a [u8],
    /// Job execution mode (`Full` or `Gentle`).
    pub mode: JobMode,
    /// 1-based draw attempt number for this frame.
    pub attempt: u32,
    /// Maximum allowed draw attempts for this frame.
    pub max_attempts: u32,
    stop: &'a StopHandle,
    heartbeat: &'a dyn Fn() -> Result<(), JobError>,
}

impl<'a> DrawContext<'a> {
    pub(crate) fn new(
        frame: u32,
        identity: &'a [u8],
        mode: JobMode,
        attempt: u32,
        max_attempts: u32,
        stop: &'a StopHandle,
        heartbeat: &'a dyn Fn() -> Result<(), JobError>,
    ) -> Self {
        Self {
            frame,
            identity,
            mode,
            attempt,
            max_attempts,
            stop,
            heartbeat,
        }
    }

    /// Returns `true` if a graceful stop has been requested for this worker.
    pub fn is_stop_requested(&self) -> bool {
        self.stop.is_requested()
    }

    /// Refresh this frame's lease heartbeat to indicate active progress on a long frame.
    pub fn heartbeat(&self) -> Result<(), JobError> {
        (self.heartbeat)()
    }
}

/// Handle used to request a graceful stop of a running worker after the frame(s) at hand.
#[derive(Clone)]
pub struct StopHandle {
    requested: Arc<AtomicBool>,
    signal: Arc<StopSignal>,
}

impl StopHandle {
    /// Create a new stop handle.
    pub fn new() -> Self {
        Self {
            requested: Arc::new(AtomicBool::new(false)),
            signal: Arc::new(StopSignal::new()),
        }
    }

    /// Request that the worker finish the frame(s) at hand and then stop cleanly.
    pub fn request_stop(&self) {
        self.requested.store(true, Ordering::Release);
        self.signal.signal();
    }

    /// Returns `true` if stop has been requested.
    pub fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    pub(crate) fn signal(&self) -> &StopSignal {
        &self.signal
    }
}

impl Default for StopHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for StopHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StopHandle")
            .field("requested", &self.is_requested())
            .finish()
    }
}

/// Result returned by a caller-supplied output verifier on [`crate::JobQueue::open_with_verify`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputCheck {
    /// The rendered result for this frame is still present and intact.
    Valid,
    /// The rendered result is missing or damaged, with an explanation for the plan.
    Missing(String),
}

impl From<bool> for OutputCheck {
    fn from(ok: bool) -> Self {
        if ok {
            Self::Valid
        } else {
            Self::Missing("recorded output is missing or damaged".to_string())
        }
    }
}

impl From<Result<(), String>> for OutputCheck {
    fn from(res: Result<(), String>) -> Self {
        match res {
            Ok(()) => Self::Valid,
            Err(reason) => Self::Missing(reason),
        }
    }
}

/// A previously recorded frame whose rendered output was reported missing or damaged on open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingOutput {
    pub frame: u32,
    pub reason: String,
}

/// Plain-value progress snapshot of a job.
#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    /// Total frames in the job.
    pub total: u64,
    /// Frames recorded as finished with matching identity.
    pub done: u64,
    /// Frames still open (includes unclaimed frames and frames currently in flight).
    /// Always satisfies `done + open + failed == total`.
    pub open: u64,
    /// Subset of `open` currently claimed by live workers.
    pub in_flight: u64,
    /// Frames that exhausted all retry attempts.
    pub failed: u64,
    /// Throughput in frames per hour for the current session.
    pub frames_per_hour: f64,
    /// Estimated seconds remaining until all open frames finish, or `None` if no
    /// frames have completed yet in this session while frames remain open.
    pub time_left_secs: Option<f64>,
}

/// Durable completion record stored on disk for a single finished frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRecord {
    pub frame: u32,
    pub identity: Vec<u8>,
    pub attempt: u32,
    pub duration: Duration,
    pub finished_unix_ns: u64,
    pub worker_id: u64,
    pub pid: u32,
}

/// Report of a truncated or damaged record detected on disk (`job.record_damaged`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorruptRecord {
    /// Frame number the damaged record belonged to, when recoverable from the header.
    pub frame: Option<u32>,
    pub path: PathBuf,
    pub byte_offset: u64,
    pub code: ErrorCode,
    pub reason: String,
}

/// Report of a frame that permanently failed after exhausting all retry attempts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedFrame {
    pub frame: u32,
    pub attempts: u32,
    pub code: String,
    pub message: String,
    pub next_step: String,
}

impl fmt::Display for FailedFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "frame {} failed after {} attempts [{}]: {} Next step: {}",
            self.frame, self.attempts, self.code, self.message, self.next_step
        )
    }
}

/// Report of a live worker that exceeded `hang_timeout` without finishing or heartbeating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HangEvent {
    pub frame: u32,
    pub worker_id: u64,
    pub pid: u32,
    pub elapsed: Duration,
    pub claimed_at_unix_ns: u64,
    pub detected_at_unix_ns: u64,
}

/// Plan summary computed when opening a job against recorded frames and output verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobPlan {
    pub total: usize,
    pub up_to_date: usize,
    /// Frames scheduled to be drawn because they have no valid record, had a damaged record,
    /// or failed the caller's output verifier.
    pub missing: Vec<u32>,
    /// Frames scheduled to be drawn because their recorded identity differs from `JobSpec`.
    pub out_of_date: Vec<u32>,
    /// Damaged/truncated record entries detected on disk.
    pub corrupt_records: Vec<CorruptRecord>,
    /// Recorded frames whose output file was reported missing/damaged by the caller's verifier.
    /// These frames are also included in `missing`.
    pub missing_outputs: Vec<MissingOutput>,
    pub nothing_to_draw: bool,
    pub summary_message: String,
}

/// Outcome of finishing a [`crate::FrameTicket`].
#[derive(Debug, Clone, PartialEq)]
pub enum TicketFinish {
    /// Frame was recorded as done and counted once.
    Committed { progress: Progress },
    /// Another worker had finished the frame first (e.g. after hang timeout); this result was
    /// ignored. A late result of a frame that is not done yet is `Committed`.
    LateIgnored,
}

/// Outcome of failing a [`crate::FrameTicket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TicketFail {
    /// Frame was returned to the queue for another attempt.
    WillRetry { attempt: u32, max_attempts: u32 },
    /// Frame exhausted `max_attempts` and is now permanently failed.
    PermanentlyFailed(FailedFrame),
    /// Ticket was stale (already reassigned); late failure was ignored.
    LateIgnored,
}

/// Events emitted to an optional observer while running a job.
#[derive(Debug, Clone)]
pub enum JobEvent {
    FrameCompleted {
        frame: u32,
        attempt: u32,
        duration: Duration,
        progress: Progress,
    },
    FrameFailedAttempt {
        frame: u32,
        attempt: u32,
        max_attempts: u32,
        error: DrawError,
    },
    FramePermanentlyFailed(FailedFrame),
    DeadWorkerReclaimed {
        frame: u32,
        dead_worker_id: u64,
        dead_pid: u32,
    },
    HangDetected(HangEvent),
    LateResultIgnored {
        frame: u32,
        worker_id: u64,
        pid: u32,
    },
    CorruptRecordDetected(CorruptRecord),
    NothingToDraw {
        up_to_date: usize,
    },
    StopRequested,
}

/// Measured per-frame overhead of the queue itself (claim + commit), excluding draw time.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueueTiming {
    pub frames_measured: u64,
    pub total_overhead: Duration,
    pub mean_overhead: Duration,
    pub median_overhead: Duration,
    pub p95_overhead: Duration,
    pub max_overhead: Duration,
}

impl QueueTiming {
    pub(crate) fn from_samples(mut samples_ns: Vec<u64>) -> Self {
        if samples_ns.is_empty() {
            return Self::default();
        }
        samples_ns.sort_unstable();
        let n = samples_ns.len() as u64;
        let total: u64 = samples_ns.iter().copied().sum();
        let mean = total / n;
        let median = samples_ns[samples_ns.len() / 2];
        let p95_idx = ((samples_ns.len() - 1) * 95) / 100;
        let p95 = samples_ns[p95_idx];
        let max = *samples_ns.last().unwrap_or(&0);
        Self {
            frames_measured: n,
            total_overhead: Duration::from_nanos(total),
            mean_overhead: Duration::from_nanos(mean),
            median_overhead: Duration::from_nanos(median),
            p95_overhead: Duration::from_nanos(p95),
            max_overhead: Duration::from_nanos(max),
        }
    }
}

/// Summary returned when [`crate::JobQueue::run`] or [`crate::JobQueue::run_with_observer`] finishes.
#[derive(Debug, Clone)]
pub struct RunReport {
    pub worker_id: u64,
    pub pid: u32,
    pub mode: JobMode,
    pub plan_at_start: JobPlan,
    pub drawn_by_this_worker: u64,
    pub nothing_to_draw: bool,
    pub status_message: String,
    pub stopped_early: bool,
    pub progress: Progress,
    pub failed_frames: Vec<FailedFrame>,
    pub hang_events: Vec<HangEvent>,
    pub corrupt_records: Vec<CorruptRecord>,
    pub reclaimed_from_dead: u64,
    pub late_results_ignored: u64,
    pub queue_timing: QueueTiming,
}
