//! Core multi-process crash-safe frame queue with pipelined [`FrameTicket`]s and high-level `run`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::crc::{Hasher128, hash64};
use crate::order::compute_order;
use crate::record::{
    PersistedEvent, append_event, append_record_to_file, decode_failure, encode_failure,
    events_file_len, fail_path, fail_temp_path, read_events, scan_records_log,
    truncate_records_log,
};
use crate::state::{
    FrameSlot, HEADER_SIZE, QueueHeader, SLOT_SIZE, SlotState, count_slots, open_state_rw,
    read_full_state, read_header_only, read_raw_state, read_slot, read_state_bytes,
    write_full_state_in_place, write_header, write_slot,
};
use crate::sys::{
    JobNotifyEvent, current_process_start_time, is_process_alive, now_unix_ns, write_all,
};
use crate::types::{
    DrawContext, DrawError, ErrorCode, FailedFrame, FrameRecord, FrameSpec, HangEvent, JobConfig,
    JobError, JobEvent, JobMode, JobPlan, JobSpec, MissingOutput, OutputCheck, Progress,
    QueueTiming, RunReport, StopHandle, TicketFail, TicketFinish,
};

/// Result of attempting to claim a frame ticket from a [`JobQueue`].
pub enum ClaimStatus {
    /// A frame was claimed. Finish, fail, release, or drop the ticket.
    Claimed(FrameTicket),
    /// This worker already holds `max_in_flight_per_worker` active tickets.
    AtCapacity { held: usize, limit: usize },
    /// No open frames are currently unclaimed; frames remain in flight.
    Waiting {
        own_in_flight: usize,
        peer_in_flight: u64,
    },
    /// Every frame in the job is either `Done` or permanently `Failed`.
    Finished,
    /// A graceful stop was requested.
    Stopped,
}

/// This worker's `workers/w<id>.lock`, locked while at least one ticket is held or `run` is
/// active. The OS releases the lock the moment the process exits or is killed.
///
/// The file stays between two tickets and is deleted only together with the queue handle:
/// others keep it open to see whether this worker lives, and a lock on a new file of the same
/// name would not reach them.
struct WorkerLock {
    path: PathBuf,
    file: Option<File>,
    held: bool,
}

impl WorkerLock {
    /// Must be called while holding `queue.lock`.
    fn acquire(&mut self) -> Result<(), JobError> {
        if self.held {
            return Ok(());
        }
        // Whoever opens the job deletes the files of idle workers, and a lock on a deleted
        // file protects nothing.
        let file = match self.file.take() {
            Some(file) if self.path.exists() => file,
            _ => OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&self.path)
                .map_err(|e| {
                    JobError::io(
                        format!("Failed to create worker lock file {}", self.path.display()),
                        e,
                        "Check write permissions in the job directory.",
                    )
                })?,
        };
        lock_file(&file)?;
        self.file = Some(file);
        self.held = true;
        Ok(())
    }

    fn release(&mut self) {
        if self.held
            && let Some(file) = &self.file
        {
            let _ = file.unlock();
        }
        self.held = false;
    }
}

impl Drop for WorkerLock {
    fn drop(&mut self) {
        self.release();
        if self.file.take().is_some() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct LocalWorkerState {
    /// Persistent open handle to `queue.state` (avoids per-frame CreateFile overhead).
    state_file: File,
    /// Persistent open append handle to `records.log` (avoids per-frame CreateFile overhead).
    records_file: File,
    /// Number of currently live `FrameTicket`s held by this worker process.
    held_tickets: usize,
    /// True while `JobQueue::run_with_observer` is active.
    run_active: bool,
    /// Exclusive OS worker lock held whenever `held_tickets > 0 || run_active`.
    worker_lock: WorkerLock,
    /// Cached open handles to peer `workers/w<id>.lock` files so checking peer liveness
    /// uses a single in-memory `try_lock()` without per-frame NTFS opens. A handle on which
    /// the lock is held proves that the peer lives; a free one proves nothing.
    peer_lock_handles: HashMap<u64, File>,
}

struct SharedQueue {
    dir: PathBuf,
    records_log_path: PathBuf,
    failures_dir: PathBuf,
    workers_dir: PathBuf,
    events_path: PathBuf,
    spec: JobSpec,
    ordered_specs: Vec<FrameSpec>,
    identity_hashes: Vec<u64>,
    spec_hash_lo: u64,
    spec_hash_hi: u64,
    worker_id: u64,
    pid: u32,
    process_start_time: u64,
    queue_lock_file: File,
    notify_event: JobNotifyEvent,
    stop_handle: StopHandle,
    local: Mutex<LocalWorkerState>,
}

/// Ticket representing one claimed frame in flight.
///
/// `FrameTicket` is [`Send`], so a render thread may claim frame N+1 while a background
/// I/O thread finishes writing and calls [`FrameTicket::finish`] on frame N.
///
/// A frame counts as done only when [`FrameTicket::finish`] (or
/// [`FrameTicket::finish_with_duration`]) succeeds. Dropping a ticket without calling
/// `finish`, `fail`, or `release` automatically returns the frame to the queue as open.
pub struct FrameTicket {
    inner: Arc<SharedQueue>,
    slot_index: usize,
    frame: u32,
    identity: Vec<u8>,
    mode: JobMode,
    claim_token: u64,
    attempt: u32,
    max_attempts: u32,
    claimed_instant: Instant,
    claim_overhead_ns: u64,
    consumed: bool,
}

impl FrameTicket {
    /// Frame number assigned to this ticket.
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// Opaque frame identity bytes supplied by the caller.
    pub fn identity(&self) -> &[u8] {
        &self.identity
    }

    /// Execution mode (`Full` or `Gentle`) for this job.
    pub fn mode(&self) -> JobMode {
        self.mode
    }

    /// 1-based draw attempt number for this frame.
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// Maximum allowed draw attempts for this frame.
    pub fn max_attempts(&self) -> u32 {
        self.max_attempts
    }

    /// Elapsed time since this ticket was claimed.
    pub fn elapsed(&self) -> Duration {
        self.claimed_instant.elapsed()
    }

    /// Returns `true` if a graceful stop has been requested for this worker.
    pub fn is_stop_requested(&self) -> bool {
        self.inner.stop_handle.is_requested()
    }

    /// Refresh this ticket's lease heartbeat so a long healthy frame is not reported as hung.
    pub fn heartbeat(&self) -> Result<(), JobError> {
        self.inner
            .refresh_heartbeat(self.slot_index, self.claim_token)
    }

    /// Mark this frame done (after its output is safely written) using elapsed ticket time.
    pub fn finish(self) -> Result<TicketFinish, JobError> {
        let elapsed = self.claimed_instant.elapsed();
        self.finish_with_duration(elapsed)
    }

    /// Mark this frame done (after its output is safely written) with an explicit draw duration.
    pub fn finish_with_duration(mut self, duration: Duration) -> Result<TicketFinish, JobError> {
        self.consumed = true;
        let (outcome, _) = self.inner.commit_success(
            self.slot_index,
            self.frame,
            self.claim_token,
            self.attempt,
            duration,
        )?;
        Ok(outcome)
    }

    /// Record a failed draw attempt for this frame. Retries up to `max_attempts`, then marks failed.
    pub fn fail(mut self, error: DrawError) -> Result<TicketFail, JobError> {
        self.consumed = true;
        let (outcome, _) =
            self.inner
                .commit_failure(self.slot_index, self.frame, self.claim_token, error)?;
        Ok(outcome)
    }

    /// Explicitly return this frame to the queue as open without counting a draw failure.
    pub fn release(mut self) -> Result<(), JobError> {
        self.consumed = true;
        self.inner.release_ticket(self.slot_index, self.claim_token)
    }

    fn finish_measured(mut self, duration: Duration) -> Result<(TicketFinish, u64), JobError> {
        self.consumed = true;
        let (outcome, commit_ns) = self.inner.commit_success(
            self.slot_index,
            self.frame,
            self.claim_token,
            self.attempt,
            duration,
        )?;
        Ok((outcome, self.claim_overhead_ns.saturating_add(commit_ns)))
    }

    fn fail_measured(mut self, error: DrawError) -> Result<(TicketFail, u64), JobError> {
        self.consumed = true;
        let (outcome, commit_ns) =
            self.inner
                .commit_failure(self.slot_index, self.frame, self.claim_token, error)?;
        Ok((outcome, self.claim_overhead_ns.saturating_add(commit_ns)))
    }
}

impl Drop for FrameTicket {
    fn drop(&mut self) {
        if !self.consumed {
            self.consumed = true;
            let _ = self.inner.release_ticket(self.slot_index, self.claim_token);
        }
    }
}

/// Multi-process crash-safe job queue backed by a directory on disk.
///
/// Offers two layers:
/// - **Pipelined ticket layer** ([`JobQueue::claim`], [`JobQueue::try_claim`], [`FrameTicket`]):
///   hold up to `max_in_flight_per_worker` (default 3) frames in flight at once in one process,
///   sending tickets across threads so rendering overlaps readback and disk writes.
/// - **Simple synchronous layer** ([`JobQueue::run`], [`JobQueue::run_with_observer`]):
///   built directly on top of the ticket layer for one-frame-at-a-time callers.
pub struct JobQueue {
    inner: Arc<SharedQueue>,
    plan_at_start: JobPlan,
    events_start_offset: usize,
}

enum InternalClaim {
    Claimed {
        ticket: FrameTicket,
        reclaimed_events: Vec<JobEvent>,
    },
    AtCapacity {
        held: usize,
        limit: usize,
        reclaimed_events: Vec<JobEvent>,
    },
    WaitForPeers {
        own_in_flight: usize,
        peer_in_flight: u64,
        other_pids: Vec<u32>,
        wait_timeout: Duration,
        reclaimed_events: Vec<JobEvent>,
    },
    WaitingForOwnOnly {
        own_in_flight: usize,
        reclaimed_events: Vec<JobEvent>,
    },
    AllFinished {
        reclaimed_events: Vec<JobEvent>,
    },
    Stopped {
        reclaimed_events: Vec<JobEvent>,
    },
}

impl JobQueue {
    /// Open or join a job queue in `dir` for the given `spec`, trusting recorded frames on disk.
    ///
    /// To also verify that each recorded frame's external output file is still present and
    /// whole on disk, use [`JobQueue::open_with_verify`].
    pub fn open(dir: impl AsRef<Path>, spec: JobSpec) -> Result<Self, JobError> {
        Self::open_with_verify(dir, spec, |_| OutputCheck::Valid)
    }

    /// Open or join a job queue in `dir` for `spec`, asking `verify_output` for every
    /// up-to-date recorded frame whether its rendered result is still present and intact.
    ///
    /// When `verify_output` returns `false` / `Err(reason)` / `OutputCheck::Missing(reason)`,
    /// that frame counts as missing in [`JobQueue::plan`] (with the reason recorded in
    /// `plan.missing_outputs`) and will be drawn again.
    pub fn open_with_verify<V, R>(
        dir: impl AsRef<Path>,
        spec: JobSpec,
        mut verify_output: V,
    ) -> Result<Self, JobError>
    where
        V: FnMut(&FrameRecord) -> R,
        R: Into<OutputCheck>,
    {
        validate_spec(&spec)?;

        let order_indices = compute_order(&spec.frames, &spec.config.order)?;
        let ordered_specs: Vec<FrameSpec> = order_indices
            .iter()
            .map(|&i| spec.frames[i].clone())
            .collect();
        let identity_hashes: Vec<u64> = ordered_specs.iter().map(|f| hash64(&f.identity)).collect();
        let (spec_hash_lo, spec_hash_hi) = compute_spec_hash(&spec, &ordered_specs);

        let dir = dir.as_ref().to_path_buf();
        let failures_dir = dir.join("failures");
        let workers_dir = dir.join("workers");
        let lock_path = dir.join("queue.lock");
        let state_path = dir.join("queue.state");
        let records_log_path = dir.join("records.log");
        let events_path = dir.join("events.log");

        for d in [&dir, &failures_dir, &workers_dir] {
            fs::create_dir_all(d).map_err(|e| {
                JobError::io(
                    format!("Failed to create job directory {}", d.display()),
                    e,
                    "Verify the path is valid and writable.",
                )
            })?;
        }

        let queue_lock_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| {
                JobError::io(
                    format!("Failed to open queue lock {}", lock_path.display()),
                    e,
                    "Check directory permissions for the job directory.",
                )
            })?;

        let pid = std::process::id();
        let process_start_time = current_process_start_time();
        let notify_event = JobNotifyEvent::open_for_dir(&dir);

        lock_file(&queue_lock_file)?;
        let open_res = (|| -> Result<(u64, JobPlan, usize, File, File), JobError> {
            let live_workers = scan_and_clean_workers(&workers_dir);
            let mut state_file = open_state_rw(&state_path)?;
            let existing_state = read_full_state(&mut state_file)?;

            let events_start_offset;
            let (worker_id, plan_at_start) = if live_workers > 0 {
                let Some((mut header, slots)) = existing_state else {
                    return Err(JobError::new(
                        ErrorCode::StateDamaged,
                        "Active workers detected, but queue.state is missing or unreadable.",
                        "Wait for active workers to finish or stop them, then re-open the job to rebuild queue.state from records.log.",
                    ));
                };
                if header.spec_hash_lo != spec_hash_lo || header.spec_hash_hi != spec_hash_hi {
                    return Err(JobError::new(
                        ErrorCode::ConcurrentSpecMismatch,
                        "Another live process is running a different JobSpec in this job directory.",
                        "Use the exact same JobSpec to join the running job, wait for it to finish, or choose a separate job directory.",
                    ));
                }

                events_start_offset = events_file_len(&events_path);
                let my_worker_id = header.next_worker_id.max(1);
                header.next_worker_id = my_worker_id + 1;
                header.state_gen = header.state_gen.wrapping_add(1);
                write_header(&mut state_file, &header)?;

                let mut up_to_date = 0usize;
                let mut missing = Vec::new();
                for (i, opt_slot) in slots.iter().enumerate() {
                    match opt_slot {
                        Some(s) if s.state == SlotState::Done => up_to_date += 1,
                        _ => missing.push(ordered_specs[i].frame),
                    }
                }
                let nothing_to_draw = missing.is_empty();
                let summary_message =
                    build_plan_summary(ordered_specs.len(), up_to_date, missing.len(), 0, 0, 0);
                let plan = JobPlan {
                    total: ordered_specs.len(),
                    up_to_date,
                    missing,
                    out_of_date: Vec::new(),
                    corrupt_records: Vec::new(),
                    missing_outputs: Vec::new(),
                    nothing_to_draw,
                    summary_message,
                };
                (my_worker_id, plan)
            } else {
                // No other live workers: reconcile authoritatively against `records.log`
                // and invoke `verify_output` on each identity-matching recorded frame.
                clean_temp_files(&failures_dir);
                clear_failure_files(&failures_dir);

                let prev_next_worker_id = existing_state
                    .as_ref()
                    .map(|(h, _)| h.next_worker_id)
                    .unwrap_or(1)
                    .max(1);
                let prev_next_claim_token = existing_state
                    .as_ref()
                    .map(|(h, _)| h.next_claim_token)
                    .unwrap_or(1)
                    .max(1);

                events_start_offset = events_file_len(&events_path);

                let scan = scan_records_log(&records_log_path)?;
                if scan.needs_truncate && records_log_path.exists() {
                    truncate_records_log(&records_log_path, scan.valid_end_offset)?;
                }
                for c in &scan.corrupt {
                    let _ = append_event(&events_path, &PersistedEvent::Corrupt(c.clone()));
                }

                let mut slots = Vec::with_capacity(ordered_specs.len());
                let mut up_to_date = 0usize;
                let mut missing = Vec::new();
                let mut out_of_date = Vec::new();
                let mut missing_outputs = Vec::new();

                for (idx, fspec) in ordered_specs.iter().enumerate() {
                    let id_hash = identity_hashes[idx];
                    match scan.records.get(&fspec.frame) {
                        Some(rec) if rec.identity == fspec.identity => {
                            match verify_output(rec).into() {
                                OutputCheck::Valid => {
                                    up_to_date += 1;
                                    slots.push(FrameSlot::new_done(
                                        fspec.frame,
                                        id_hash,
                                        rec.worker_id,
                                        rec.pid,
                                        rec.duration.as_nanos() as u64,
                                        rec.attempt,
                                    ));
                                }
                                OutputCheck::Missing(reason) => {
                                    missing.push(fspec.frame);
                                    missing_outputs.push(MissingOutput {
                                        frame: fspec.frame,
                                        reason,
                                    });
                                    slots.push(FrameSlot::new_open(fspec.frame, id_hash));
                                }
                            }
                        }
                        Some(_) => {
                            out_of_date.push(fspec.frame);
                            slots.push(FrameSlot::new_open(fspec.frame, id_hash));
                        }
                        None => {
                            missing.push(fspec.frame);
                            slots.push(FrameSlot::new_open(fspec.frame, id_hash));
                        }
                    }
                }

                let my_worker_id = prev_next_worker_id;
                let header = QueueHeader {
                    mode: spec.config.mode,
                    job_stop_requested: false,
                    num_frames: ordered_specs.len() as u32,
                    max_attempts: spec.config.max_attempts,
                    hang_timeout_ns: spec.config.hang_timeout.as_nanos() as u64,
                    spec_hash_lo,
                    spec_hash_hi,
                    state_gen: 1,
                    next_worker_id: my_worker_id + 1,
                    next_claim_token: prev_next_claim_token,
                    done_count: up_to_date as u64,
                    failed_count: 0,
                    in_flight_count: 0,
                    session_start_unix_ns: 0,
                    session_last_done_unix_ns: 0,
                    session_done_count: 0,
                    late_results_ignored: 0,
                    reclaimed_from_dead: 0,
                    hang_events_count: 0,
                    next_scan_cursor: 0,
                };

                write_full_state_in_place(&mut state_file, &header, &slots)?;

                let nothing_to_draw = missing.is_empty() && out_of_date.is_empty();
                let summary_message = build_plan_summary(
                    ordered_specs.len(),
                    up_to_date,
                    missing.len(),
                    out_of_date.len(),
                    scan.corrupt.len(),
                    missing_outputs.len(),
                );
                let plan = JobPlan {
                    total: ordered_specs.len(),
                    up_to_date,
                    missing,
                    out_of_date,
                    corrupt_records: scan.corrupt,
                    missing_outputs,
                    nothing_to_draw,
                    summary_message,
                };
                (my_worker_id, plan)
            };

            let records_file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&records_log_path)
                .map_err(|e| {
                    JobError::io(
                        format!("Failed to open record log {}", records_log_path.display()),
                        e,
                        "Check write permissions in the job directory.",
                    )
                })?;

            Ok((
                worker_id,
                plan_at_start,
                events_start_offset,
                state_file,
                records_file,
            ))
        })();
        let _ = queue_lock_file.unlock();

        let (worker_id, plan_at_start, events_start_offset, state_file, records_file) = open_res?;

        let worker_lock = WorkerLock {
            path: worker_lock_file_path(&workers_dir, worker_id),
            file: None,
            held: false,
        };
        let inner = Arc::new(SharedQueue {
            dir,
            records_log_path,
            failures_dir,
            workers_dir,
            events_path,
            spec,
            ordered_specs,
            identity_hashes,
            spec_hash_lo,
            spec_hash_hi,
            worker_id,
            pid,
            process_start_time,
            queue_lock_file,
            notify_event,
            stop_handle: StopHandle::new(),
            local: Mutex::new(LocalWorkerState {
                state_file,
                records_file,
                held_tickets: 0,
                run_active: false,
                worker_lock,
                peer_lock_handles: HashMap::new(),
            }),
        });

        Ok(Self {
            inner,
            plan_at_start,
            events_start_offset,
        })
    }

    /// Returns the job directory path.
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    /// Returns the path of the durable CRC32-framed record log (`records.log`).
    pub fn records_log_path(&self) -> &Path {
        &self.inner.records_log_path
    }

    /// Returns this worker's unique ID within the job.
    pub fn worker_id(&self) -> u64 {
        self.inner.worker_id
    }

    /// Returns the plan computed when opening this job (up-to-date, missing, out-of-date,
    /// damaged records, and missing outputs).
    pub fn plan(&self) -> &JobPlan {
        &self.plan_at_start
    }

    /// Returns the number of [`FrameTicket`]s currently held in flight by this worker.
    pub fn held_tickets(&self) -> usize {
        self.inner.local.lock().unwrap().held_tickets
    }

    /// Returns a cloneable [`StopHandle`] that requests this worker to stop cleanly after
    /// finishing the frame(s) currently in hand.
    pub fn stop_handle(&self) -> StopHandle {
        self.inner.stop_handle.clone()
    }

    /// Request a graceful stop across all processes sharing this job directory.
    pub fn request_job_stop(&self) -> Result<(), JobError> {
        self.inner.stop_handle.request_stop();
        let mut local = self.inner.local.lock().unwrap();
        lock_file(&self.inner.queue_lock_file)?;
        let res = (|| -> Result<(), JobError> {
            let mut header = self.inner.load_header(&mut local.state_file)?;
            header.job_stop_requested = true;
            header.state_gen = header.state_gen.wrapping_add(1);
            write_header(&mut local.state_file, &header)
        })();
        let _ = self.inner.queue_lock_file.unlock();
        self.inner.notify_event.notify();
        res
    }

    /// Non-blocking lower-layer claim: immediately returns a [`FrameTicket`] if an open
    /// frame is available and this worker is below `max_in_flight_per_worker`, or returns
    /// `AtCapacity`, `Waiting`, `Finished`, or `Stopped`.
    pub fn try_claim(&self) -> Result<ClaimStatus, JobError> {
        if self.inner.stop_handle.is_requested() {
            return Ok(ClaimStatus::Stopped);
        }
        match self.inner.claim_once()? {
            InternalClaim::Claimed { ticket, .. } => Ok(ClaimStatus::Claimed(ticket)),
            InternalClaim::AtCapacity { held, limit, .. } => {
                Ok(ClaimStatus::AtCapacity { held, limit })
            }
            InternalClaim::WaitForPeers {
                own_in_flight,
                peer_in_flight,
                ..
            } => Ok(ClaimStatus::Waiting {
                own_in_flight,
                peer_in_flight,
            }),
            InternalClaim::WaitingForOwnOnly { own_in_flight, .. } => Ok(ClaimStatus::Waiting {
                own_in_flight,
                peer_in_flight: 0,
            }),
            InternalClaim::AllFinished { .. } => {
                self.inner.notify_event.notify();
                Ok(ClaimStatus::Finished)
            }
            InternalClaim::Stopped { .. } => {
                self.inner.notify_event.notify();
                Ok(ClaimStatus::Stopped)
            }
        }
    }

    /// Lower-layer claim: returns a [`FrameTicket`] immediately when an open frame exists.
    ///
    /// If no open frames exist right now while other live peer processes hold in-flight frames,
    /// waits using OS events (zero fixed polling sleep) until a peer finishes, dies, hangs,
    /// or stop is requested. If only this worker's own tickets remain in flight, returns
    /// [`ClaimStatus::Waiting`] immediately without blocking.
    pub fn claim(&self) -> Result<ClaimStatus, JobError> {
        loop {
            if self.inner.stop_handle.is_requested() {
                return Ok(ClaimStatus::Stopped);
            }
            match self.inner.claim_once()? {
                InternalClaim::Claimed { ticket, .. } => return Ok(ClaimStatus::Claimed(ticket)),
                InternalClaim::AtCapacity { held, limit, .. } => {
                    return Ok(ClaimStatus::AtCapacity { held, limit });
                }
                InternalClaim::WaitForPeers {
                    other_pids,
                    wait_timeout,
                    ..
                } => {
                    self.inner.notify_event.wait_for_change(
                        self.inner.stop_handle.signal(),
                        &other_pids,
                        wait_timeout,
                    );
                }
                InternalClaim::WaitingForOwnOnly { own_in_flight, .. } => {
                    return Ok(ClaimStatus::Waiting {
                        own_in_flight,
                        peer_in_flight: 0,
                    });
                }
                InternalClaim::AllFinished { .. } => {
                    self.inner.notify_event.notify();
                    return Ok(ClaimStatus::Finished);
                }
                InternalClaim::Stopped { .. } => {
                    self.inner.notify_event.notify();
                    return Ok(ClaimStatus::Stopped);
                }
            }
        }
    }

    /// Read a plain-value [`Progress`] snapshot from the shared job state.
    pub fn progress(&self) -> Result<Progress, JobError> {
        let mut local = self.inner.local.lock().unwrap();
        lock_file(&self.inner.queue_lock_file)?;
        let res = (|| -> Result<Progress, JobError> {
            let mut header = self.inner.load_header(&mut local.state_file)?;
            // The slots count: a process may have died before it wrote the header.
            if let Some((_, bytes)) = read_raw_state(&mut local.state_file)? {
                (
                    header.done_count,
                    header.failed_count,
                    header.in_flight_count,
                ) = count_slots(&bytes);
            }
            Ok(compute_progress(&header, now_unix_ns()))
        })();
        let _ = self.inner.queue_lock_file.unlock();
        res
    }

    /// Read all valid recorded frames currently stored in `records.log`, sorted by frame number.
    pub fn recorded_frames(&self) -> Result<Vec<FrameRecord>, JobError> {
        let _local = self.inner.local.lock().unwrap();
        lock_file(&self.inner.queue_lock_file)?;
        let res = (|| -> Result<Vec<FrameRecord>, JobError> {
            let scan = scan_records_log(&self.inner.records_log_path)?;
            let mut out: Vec<FrameRecord> = self
                .inner
                .ordered_specs
                .iter()
                .filter_map(|f| scan.records.get(&f.frame).cloned())
                .collect();
            out.sort_unstable_by_key(|r| r.frame);
            Ok(out)
        })();
        let _ = self.inner.queue_lock_file.unlock();
        res
    }

    /// Read all permanently failed frame reports stored in `failures/`, sorted by frame number.
    pub fn failed_frames(&self) -> Result<Vec<FailedFrame>, JobError> {
        let mut local = self.inner.local.lock().unwrap();
        lock_file(&self.inner.queue_lock_file)?;
        let res = (|| -> Result<Vec<FailedFrame>, JobError> {
            // A report may be left over from a process that died before it marked the frame,
            // or a late result may have come in after it.
            let not_failed: HashSet<u32> = read_full_state(&mut local.state_file)?
                .map(|(_, slots)| slots)
                .unwrap_or_default()
                .into_iter()
                .flatten()
                .filter(|slot| slot.state != SlotState::Failed)
                .map(|slot| slot.frame)
                .collect();
            let mut out = Vec::new();
            let entries = fs::read_dir(&self.inner.failures_dir).map_err(|e| {
                JobError::io(
                    format!("Failed to list {}", self.inner.failures_dir.display()),
                    e,
                    "Check read permissions in the job directory.",
                )
            })?;
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("fail")
                    && let Ok(bytes) = fs::read(&path)
                    && let Some(fail) = decode_failure(&bytes)
                    && !not_failed.contains(&fail.frame)
                {
                    out.push(fail);
                }
            }
            out.sort_unstable_by_key(|f| f.frame);
            Ok(out)
        })();
        let _ = self.inner.queue_lock_file.unlock();
        res
    }

    /// Read all hang events persisted in `events.log` for this job.
    pub fn hang_events(&self) -> Vec<HangEvent> {
        read_events(&self.inner.events_path, 0)
            .into_iter()
            .filter_map(|e| match e {
                PersistedEvent::Hang(h) => Some(h),
                _ => None,
            })
            .collect()
    }

    /// Run this worker one frame at a time until all frames finish (or fail) or stop is requested.
    ///
    /// Built on top of the lower [`JobQueue::claim`] / [`FrameTicket`] layer.
    pub fn run<F>(&mut self, draw_fn: F) -> Result<RunReport, JobError>
    where
        F: FnMut(&DrawContext<'_>) -> Result<(), DrawError>,
    {
        self.run_with_observer(draw_fn, |_| {})
    }

    /// Run this worker one frame at a time with a live event observer callback.
    pub fn run_with_observer<F, O>(
        &mut self,
        mut draw_fn: F,
        mut observer: O,
    ) -> Result<RunReport, JobError>
    where
        F: FnMut(&DrawContext<'_>) -> Result<(), DrawError>,
        O: FnMut(&JobEvent),
    {
        for corrupt in &self.plan_at_start.corrupt_records {
            observer(&JobEvent::CorruptRecordDetected(corrupt.clone()));
        }

        if self.plan_at_start.nothing_to_draw {
            observer(&JobEvent::NothingToDraw {
                up_to_date: self.plan_at_start.up_to_date,
            });
            let progress = self.progress()?;
            let status_message = if self.inner.ordered_specs.is_empty() {
                "Job has 0 frames; nothing to draw.".to_string()
            } else {
                format!(
                    "All {} frames are already up to date; nothing to draw.",
                    self.plan_at_start.up_to_date
                )
            };
            return Ok(RunReport {
                worker_id: self.inner.worker_id,
                pid: self.inner.pid,
                mode: self.inner.spec.config.mode,
                plan_at_start: self.plan_at_start.clone(),
                drawn_by_this_worker: 0,
                nothing_to_draw: true,
                status_message,
                stopped_early: false,
                progress,
                failed_frames: Vec::new(),
                hang_events: Vec::new(),
                corrupt_records: self.plan_at_start.corrupt_records.clone(),
                reclaimed_from_dead: 0,
                late_results_ignored: 0,
                queue_timing: QueueTiming::default(),
            });
        }

        // Keep this worker's exclusive lock active for the duration of `run_with_observer`.
        struct RunActiveGuard(Arc<SharedQueue>);
        impl Drop for RunActiveGuard {
            fn drop(&mut self) {
                let mut local = self.0.local.lock().unwrap();
                local.run_active = false;
                if local.held_tickets == 0 {
                    local.worker_lock.release();
                }
            }
        }
        {
            let mut local = self.inner.local.lock().unwrap();
            lock_file(&self.inner.queue_lock_file)?;
            let guard_res = local.worker_lock.acquire();
            let _ = self.inner.queue_lock_file.unlock();
            guard_res?;
            local.run_active = true;
        }
        let _run_guard = RunActiveGuard(Arc::clone(&self.inner));

        let mut drawn_by_this_worker: u64 = 0;
        let mut stopped_early = false;
        let mut overhead_samples_ns: Vec<u64> = Vec::new();
        let mut local_late_ignored: u64 = 0;

        loop {
            if self.inner.stop_handle.is_requested() {
                stopped_early = true;
                observer(&JobEvent::StopRequested);
                break;
            }

            match self.inner.claim_once()? {
                InternalClaim::Claimed {
                    ticket,
                    reclaimed_events,
                } => {
                    for ev in &reclaimed_events {
                        observer(ev);
                    }

                    let frame = ticket.frame();
                    let attempt = ticket.attempt();
                    let max_attempts = ticket.max_attempts();
                    let mode = ticket.mode();
                    let heartbeat_cb = || ticket.heartbeat();
                    let draw_res;
                    let draw_duration;
                    {
                        let ctx = DrawContext::new(
                            frame,
                            ticket.identity(),
                            mode,
                            attempt,
                            max_attempts,
                            &self.inner.stop_handle,
                            &heartbeat_cb,
                        );
                        let t_draw = Instant::now();
                        draw_res = draw_fn(&ctx);
                        draw_duration = t_draw.elapsed();
                    }

                    match draw_res {
                        Ok(()) => {
                            let (outcome, overhead_ns) = ticket.finish_measured(draw_duration)?;
                            overhead_samples_ns.push(overhead_ns);
                            match outcome {
                                TicketFinish::Committed { progress } => {
                                    drawn_by_this_worker += 1;
                                    observer(&JobEvent::FrameCompleted {
                                        frame,
                                        attempt,
                                        duration: draw_duration,
                                        progress,
                                    });
                                }
                                TicketFinish::LateIgnored => {
                                    local_late_ignored += 1;
                                    observer(&JobEvent::LateResultIgnored {
                                        frame,
                                        worker_id: self.inner.worker_id,
                                        pid: self.inner.pid,
                                    });
                                }
                            }
                        }
                        Err(err) => {
                            let (outcome, overhead_ns) = ticket.fail_measured(err.clone())?;
                            overhead_samples_ns.push(overhead_ns);
                            match outcome {
                                TicketFail::WillRetry { attempt, .. } => {
                                    observer(&JobEvent::FrameFailedAttempt {
                                        frame,
                                        attempt,
                                        max_attempts,
                                        error: err,
                                    });
                                }
                                TicketFail::PermanentlyFailed(failed) => {
                                    observer(&JobEvent::FrameFailedAttempt {
                                        frame,
                                        attempt: failed.attempts,
                                        max_attempts,
                                        error: err,
                                    });
                                    observer(&JobEvent::FramePermanentlyFailed(failed));
                                }
                                TicketFail::LateIgnored => {
                                    local_late_ignored += 1;
                                    observer(&JobEvent::LateResultIgnored {
                                        frame,
                                        worker_id: self.inner.worker_id,
                                        pid: self.inner.pid,
                                    });
                                }
                            }
                        }
                    }

                    if self.inner.stop_handle.is_requested() {
                        stopped_early = true;
                        observer(&JobEvent::StopRequested);
                        break;
                    }
                }
                InternalClaim::AtCapacity {
                    reclaimed_events, ..
                }
                | InternalClaim::WaitingForOwnOnly {
                    reclaimed_events, ..
                } => {
                    for ev in &reclaimed_events {
                        observer(ev);
                    }
                    break;
                }
                InternalClaim::WaitForPeers {
                    other_pids,
                    wait_timeout,
                    reclaimed_events,
                    ..
                } => {
                    for ev in &reclaimed_events {
                        observer(ev);
                    }
                    self.inner.notify_event.wait_for_change(
                        self.inner.stop_handle.signal(),
                        &other_pids,
                        wait_timeout,
                    );
                }
                InternalClaim::AllFinished { reclaimed_events } => {
                    for ev in &reclaimed_events {
                        observer(ev);
                    }
                    self.inner.notify_event.notify();
                    break;
                }
                InternalClaim::Stopped { reclaimed_events } => {
                    for ev in &reclaimed_events {
                        observer(ev);
                    }
                    stopped_early = true;
                    observer(&JobEvent::StopRequested);
                    self.inner.notify_event.notify();
                    break;
                }
            }
        }

        let progress = self.progress()?;
        let failed_frames = self.failed_frames()?;
        let session_events = read_events(&self.inner.events_path, self.events_start_offset);

        let mut hang_events = Vec::new();
        let mut corrupt_records = self.plan_at_start.corrupt_records.clone();
        let mut reclaimed_from_dead: u64 = 0;
        let mut logged_late: u64 = 0;

        for ev in session_events {
            match ev {
                PersistedEvent::Hang(h) => hang_events.push(h),
                PersistedEvent::DeadReclaim { .. } => reclaimed_from_dead += 1,
                PersistedEvent::LateIgnored { .. } => logged_late += 1,
                PersistedEvent::Corrupt(c) => {
                    if !corrupt_records
                        .iter()
                        .any(|x| x.frame == c.frame && x.byte_offset == c.byte_offset)
                    {
                        corrupt_records.push(c);
                    }
                }
            }
        }

        let late_results_ignored = logged_late.max(local_late_ignored);
        let status_message = if stopped_early {
            format!(
                "Stopped cleanly after {} frames drawn by this worker ({}/{} done, {} open, {} failed).",
                drawn_by_this_worker, progress.done, progress.total, progress.open, progress.failed
            )
        } else if !failed_frames.is_empty() {
            format!(
                "Completed with {} done and {} failed frames (this worker drew {}).",
                progress.done, progress.failed, drawn_by_this_worker
            )
        } else {
            format!(
                "Finished {}/{} frames (this worker drew {}).",
                progress.done, progress.total, drawn_by_this_worker
            )
        };

        Ok(RunReport {
            worker_id: self.inner.worker_id,
            pid: self.inner.pid,
            mode: self.inner.spec.config.mode,
            plan_at_start: self.plan_at_start.clone(),
            drawn_by_this_worker,
            nothing_to_draw: false,
            status_message,
            stopped_early,
            progress,
            failed_frames,
            hang_events,
            corrupt_records,
            reclaimed_from_dead,
            late_results_ignored,
            queue_timing: QueueTiming::from_samples(overhead_samples_ns),
        })
    }
}

impl SharedQueue {
    fn claim_once(self: &Arc<Self>) -> Result<InternalClaim, JobError> {
        let t_claim = Instant::now();
        let mut local = self.local.lock().unwrap();

        let limit = self.spec.config.max_in_flight_per_worker;
        if local.held_tickets >= limit {
            return Ok(InternalClaim::AtCapacity {
                held: local.held_tickets,
                limit,
                reclaimed_events: Vec::new(),
            });
        }

        lock_file(&self.queue_lock_file)?;
        let res = self.claim_once_locked(&mut local, t_claim);
        let _ = self.queue_lock_file.unlock();
        res
    }

    fn claim_once_locked(
        self: &Arc<Self>,
        local: &mut LocalWorkerState,
        t_claim: Instant,
    ) -> Result<InternalClaim, JobError> {
        let mut header = self.load_header(&mut local.state_file)?;

        if header.spec_hash_lo != self.spec_hash_lo || header.spec_hash_hi != self.spec_hash_hi {
            return Err(JobError::new(
                ErrorCode::ConcurrentSpecMismatch,
                "queue.state was updated with a different JobSpec while this handle was idle.",
                "Re-open JobQueue with the current JobSpec before claiming frames.",
            ));
        }

        if header.job_stop_requested {
            return Ok(InternalClaim::Stopped {
                reclaimed_events: Vec::new(),
            });
        }

        let num_frames = header.num_frames as usize;
        if num_frames == 0 {
            return Ok(InternalClaim::AllFinished {
                reclaimed_events: Vec::new(),
            });
        }

        let now = now_unix_ns();

        // Fast path: 0 frames in flight across the entire job -> read only 1 slot from `next_scan_cursor`!
        if header.in_flight_count == 0 {
            let cursor = (header.next_scan_cursor as usize).min(num_frames);
            'search: for pass in 0..2 {
                let start = if pass == 0 { cursor } else { 0 };
                let end = if pass == 0 { num_frames } else { cursor };
                for idx in start..end {
                    let mut slot = match read_slot(&mut local.state_file, idx)? {
                        Some(s) => s,
                        None => self.recover_corrupt_slot(idx, &header)?,
                    };
                    if slot.state == SlotState::Claimed {
                        break 'search;
                    }
                    if slot.state == SlotState::Open {
                        local.worker_lock.acquire()?;

                        let claim_token = header.next_claim_token.max(1);
                        header.next_claim_token = claim_token + 1;
                        header.in_flight_count += 1;
                        header.state_gen = header.state_gen.wrapping_add(1);
                        if header.session_start_unix_ns == 0 {
                            header.session_start_unix_ns = now;
                        }
                        header.next_scan_cursor = ((idx + 1) % num_frames) as u32;

                        slot.state = SlotState::Claimed;
                        slot.worker_id = self.worker_id;
                        slot.pid = self.pid;
                        slot.process_start_time = self.process_start_time;
                        slot.claim_token = claim_token;
                        slot.claimed_at_unix_ns = now;
                        slot.last_heartbeat_unix_ns = now;
                        slot.total_attempts = slot.total_attempts.saturating_add(1);
                        let attempt = slot.draw_failures + 1;

                        write_slot(&mut local.state_file, idx, &slot)?;
                        write_header(&mut local.state_file, &header)?;

                        local.held_tickets += 1;
                        let ticket = FrameTicket {
                            inner: Arc::clone(self),
                            slot_index: idx,
                            frame: slot.frame,
                            identity: self.ordered_specs[idx].identity.clone(),
                            mode: self.spec.config.mode,
                            claim_token,
                            attempt,
                            max_attempts: self.spec.config.max_attempts,
                            claimed_instant: Instant::now(),
                            claim_overhead_ns: t_claim.elapsed().as_nanos() as u64,
                            consumed: false,
                        };
                        return Ok(InternalClaim::Claimed {
                            ticket,
                            reclaimed_events: Vec::new(),
                        });
                    }
                }
            }
            // Nothing is open, or a slot is claimed although the header knows of none: its
            // process died before it wrote the header. Only the slots can say what is left.
        }

        // General path: at least one frame is in flight (either ours or peers'), or none is open.
        // Read raw bytes once and decode+CRC only active `Claimed` slots and the chosen `Open` slot.
        let Some((mut header, raw_bytes)) = read_raw_state(&mut local.state_file)? else {
            return Err(JobError::new(
                ErrorCode::StateDamaged,
                "queue.state is truncated or damaged during multi-worker claim.",
                "Stop active workers and re-open the job to rebuild queue.state from records.log.",
            ));
        };

        let mut reclaimed_events = Vec::new();
        let mut worker_alive_cache: HashMap<u64, bool> = HashMap::new();
        let mut modified_slots: Vec<(usize, FrameSlot)> = Vec::new();
        let mut first_open: Option<(usize, FrameSlot)> = None;
        let mut live_peer_pids: Vec<u32> = Vec::new();
        let mut earliest_peer_deadline_ns: Option<u64> = None;
        let mut records_cache: Option<HashMap<u32, FrameRecord>> = None;

        let mut actual_done: u64 = 0;
        let mut actual_failed: u64 = 0;
        let mut actual_in_flight: u64 = 0;
        let mut own_in_flight: usize = 0;
        let mut peer_in_flight: u64 = 0;

        for idx in 0..num_frames {
            let start = HEADER_SIZE + idx * SLOT_SIZE;
            let slice = &raw_bytes[start..start + SLOT_SIZE];
            let state_byte = slice[4];

            if state_byte == SlotState::Done as u8 {
                actual_done += 1;
                continue;
            }
            if state_byte == SlotState::Failed as u8 {
                actual_failed += 1;
                continue;
            }
            if state_byte == SlotState::Open as u8 {
                if first_open.is_none() {
                    let slot = match FrameSlot::decode(slice) {
                        Some(s) => s,
                        None => {
                            let recovered = self.recover_corrupt_slot(idx, &header)?;
                            modified_slots.push((idx, recovered.clone()));
                            recovered
                        }
                    };
                    match slot.state {
                        SlotState::Open => first_open = Some((idx, slot)),
                        SlotState::Done => actual_done += 1,
                        SlotState::Failed => actual_failed += 1,
                        SlotState::Claimed => actual_in_flight += 1,
                    }
                }
                continue;
            }

            let mut slot = match FrameSlot::decode(slice) {
                Some(s) => s,
                None => {
                    let recovered = self.recover_corrupt_slot(idx, &header)?;
                    modified_slots.push((idx, recovered.clone()));
                    recovered
                }
            };

            if slot.state == SlotState::Claimed {
                let alive = if slot.worker_id == self.worker_id {
                    // Without a ticket nobody here works on it: an earlier write has failed.
                    local.held_tickets > 0
                } else {
                    *worker_alive_cache.entry(slot.worker_id).or_insert_with(|| {
                        is_worker_alive_cached(
                            &mut local.peer_lock_handles,
                            &self.workers_dir,
                            slot.worker_id,
                            slot.pid,
                            slot.process_start_time,
                        )
                    })
                };

                if !alive {
                    // Dead worker! Check `records.log` first in case it crashed between
                    // record append and queue.state update. A record older than the claim does
                    // not count: its output may be the missing one that is being redrawn.
                    let dead_worker_id = slot.worker_id;
                    let dead_pid = slot.pid;
                    let rec_map = match records_cache.as_ref() {
                        Some(m) => m,
                        None => {
                            let scan = scan_records_log(&self.records_log_path)?;
                            records_cache = Some(scan.records);
                            records_cache.as_ref().unwrap()
                        }
                    };
                    if let Some(rec) = rec_map.get(&slot.frame)
                        && rec.identity == self.ordered_specs[idx].identity
                        && rec.finished_unix_ns >= slot.claimed_at_unix_ns
                    {
                        slot.state = SlotState::Done;
                        slot.worker_id = rec.worker_id;
                        slot.pid = rec.pid;
                        slot.duration_ns = rec.duration.as_nanos() as u64;
                        slot.total_attempts = rec.attempt;
                        header.session_done_count += 1;
                        header.session_last_done_unix_ns = now;
                        modified_slots.push((idx, slot.clone()));
                    } else {
                        slot.state = SlotState::Open;
                        slot.worker_id = 0;
                        slot.pid = 0;
                        slot.process_start_time = 0;
                        // The next worker may be reported as hung again.
                        slot.hangs = slot.hangs.min(1);
                        header.reclaimed_from_dead += 1;
                        let _ = append_event(
                            &self.events_path,
                            &PersistedEvent::DeadReclaim {
                                frame: slot.frame,
                                dead_worker_id,
                                dead_pid,
                                detected_at_unix_ns: now,
                            },
                        );
                        reclaimed_events.push(JobEvent::DeadWorkerReclaimed {
                            frame: slot.frame,
                            dead_worker_id,
                            dead_pid,
                        });
                        modified_slots.push((idx, slot.clone()));
                    }
                } else {
                    let elapsed_ns = now.saturating_sub(slot.last_heartbeat_unix_ns);
                    let hung = elapsed_ns >= header.hang_timeout_ns;
                    if hung && slot.hangs < 2 {
                        // Live worker hung past timeout: report and reclaim without killing!
                        let hang = HangEvent {
                            frame: slot.frame,
                            worker_id: slot.worker_id,
                            pid: slot.pid,
                            elapsed: Duration::from_nanos(elapsed_ns),
                            claimed_at_unix_ns: slot.claimed_at_unix_ns,
                            detected_at_unix_ns: now,
                        };
                        header.hang_events_count += 1;
                        let _ =
                            append_event(&self.events_path, &PersistedEvent::Hang(hang.clone()));
                        reclaimed_events.push(JobEvent::HangDetected(hang));

                        // Hand the frame on once. If the second worker is slow too, the frame
                        // takes that long, and a third one would not be faster.
                        slot.hangs += 1;
                        if slot.hangs == 1 {
                            slot.state = SlotState::Open;
                            slot.worker_id = 0;
                            slot.pid = 0;
                            slot.process_start_time = 0;
                        }
                        modified_slots.push((idx, slot.clone()));
                    }
                    let patience_ns = if slot.hangs < 2 {
                        header.hang_timeout_ns
                    } else {
                        header
                            .hang_timeout_ns
                            .saturating_mul(u64::from(JobConfig::STUCK_AFTER))
                    };
                    if slot.hangs >= 2
                        && slot.worker_id != self.worker_id
                        && elapsed_ns >= patience_ns
                    {
                        // Two living workers are stuck on it. Give it up, so that nobody waits
                        // for ever; a late result still counts.
                        let failed = self.give_up_stuck_frame(&slot, &header)?;
                        slot.state = SlotState::Failed;
                        slot.worker_id = 0;
                        slot.pid = 0;
                        header.state_gen = header.state_gen.wrapping_add(1);
                        write_slot(&mut local.state_file, idx, &slot)?;
                        write_header(&mut local.state_file, &header)?;
                        reclaimed_events.push(JobEvent::FramePermanentlyFailed(failed));
                        self.notify_event.notify();
                    }
                    if matches!(slot.state, SlotState::Open | SlotState::Failed) {
                        // Handed on, or given up.
                    } else if slot.worker_id == self.worker_id {
                        own_in_flight += 1;
                    } else {
                        peer_in_flight += 1;
                        let deadline = slot.last_heartbeat_unix_ns.saturating_add(patience_ns);
                        earliest_peer_deadline_ns = Some(match earliest_peer_deadline_ns {
                            Some(cur) => cur.min(deadline),
                            None => deadline,
                        });
                        if slot.pid != self.pid && !live_peer_pids.contains(&slot.pid) {
                            live_peer_pids.push(slot.pid);
                        }
                    }
                }
            }

            match slot.state {
                SlotState::Open => {
                    if first_open.is_none() {
                        first_open = Some((idx, slot));
                    }
                }
                SlotState::Claimed => actual_in_flight += 1,
                SlotState::Done => actual_done += 1,
                SlotState::Failed => actual_failed += 1,
            }
        }

        let counts_were_wrong = (
            header.done_count,
            header.failed_count,
            header.in_flight_count,
        ) != (actual_done, actual_failed, actual_in_flight);
        header.done_count = actual_done;
        header.failed_count = actual_failed;
        header.in_flight_count = actual_in_flight;

        if let Some((idx, mut slot)) = first_open {
            local.worker_lock.acquire()?;

            let claim_token = header.next_claim_token.max(1);
            header.next_claim_token = claim_token + 1;
            header.in_flight_count += 1;
            header.state_gen = header.state_gen.wrapping_add(1);
            if header.session_start_unix_ns == 0 {
                header.session_start_unix_ns = now;
            }
            header.next_scan_cursor = ((idx + 1) % num_frames) as u32;

            slot.state = SlotState::Claimed;
            slot.worker_id = self.worker_id;
            slot.pid = self.pid;
            slot.process_start_time = self.process_start_time;
            slot.claim_token = claim_token;
            slot.claimed_at_unix_ns = now;
            slot.last_heartbeat_unix_ns = now;
            slot.total_attempts = slot.total_attempts.saturating_add(1);
            let attempt = slot.draw_failures + 1;

            for (m_idx, m_slot) in modified_slots {
                if m_idx != idx {
                    write_slot(&mut local.state_file, m_idx, &m_slot)?;
                }
            }
            write_slot(&mut local.state_file, idx, &slot)?;
            write_header(&mut local.state_file, &header)?;

            local.held_tickets += 1;
            let ticket = FrameTicket {
                inner: Arc::clone(self),
                slot_index: idx,
                frame: slot.frame,
                identity: self.ordered_specs[idx].identity.clone(),
                mode: self.spec.config.mode,
                claim_token,
                attempt,
                max_attempts: self.spec.config.max_attempts,
                claimed_instant: Instant::now(),
                claim_overhead_ns: t_claim.elapsed().as_nanos() as u64,
                consumed: false,
            };
            return Ok(InternalClaim::Claimed {
                ticket,
                reclaimed_events,
            });
        }

        if counts_were_wrong || !modified_slots.is_empty() {
            header.state_gen = header.state_gen.wrapping_add(1);
            for (m_idx, m_slot) in modified_slots {
                write_slot(&mut local.state_file, m_idx, &m_slot)?;
            }
            write_header(&mut local.state_file, &header)?;
        }

        if header.in_flight_count == 0 {
            return Ok(InternalClaim::AllFinished { reclaimed_events });
        }

        if peer_in_flight == 0 {
            return Ok(InternalClaim::WaitingForOwnOnly {
                own_in_flight,
                reclaimed_events,
            });
        }

        let wait_ns = earliest_peer_deadline_ns
            .map(|d| d.saturating_sub(now))
            .unwrap_or(header.hang_timeout_ns);
        Ok(InternalClaim::WaitForPeers {
            own_in_flight,
            peer_in_flight,
            other_pids: live_peer_pids,
            wait_timeout: Duration::from_nanos(wait_ns),
            reclaimed_events,
        })
    }

    /// Reads the header; if a process died while writing it, makes it anew from the slots.
    /// Must be called while holding `queue.lock`.
    fn load_header(&self, state_file: &mut File) -> Result<QueueHeader, JobError> {
        match read_header_only(state_file)? {
            Some(header) => Ok(header),
            None => rebuild_header(state_file, self),
        }
    }

    /// Makes a damaged slot anew from `records.log`. Only a record of the running session
    /// counts: the output of an older one may be missing, and the slot can no longer tell.
    fn recover_corrupt_slot(
        &self,
        slot_index: usize,
        header: &QueueHeader,
    ) -> Result<FrameSlot, JobError> {
        let fspec = &self.ordered_specs[slot_index];
        let id_hash = self.identity_hashes[slot_index];
        let scan = scan_records_log(&self.records_log_path)?;
        if let Some(rec) = scan.records.get(&fspec.frame)
            && rec.identity == fspec.identity
            && header.session_start_unix_ns > 0
            && rec.finished_unix_ns >= header.session_start_unix_ns
        {
            return Ok(FrameSlot::new_done(
                fspec.frame,
                id_hash,
                rec.worker_id,
                rec.pid,
                rec.duration.as_nanos() as u64,
                rec.attempt,
            ));
        }
        Ok(FrameSlot::new_open(fspec.frame, id_hash))
    }

    /// Writes the report of a frame on which two living workers are stuck, and names them.
    fn give_up_stuck_frame(
        &self,
        slot: &FrameSlot,
        header: &QueueHeader,
    ) -> Result<FailedFrame, JobError> {
        let mut stuck: Vec<(u64, u32)> = read_events(&self.events_path, 0)
            .into_iter()
            .filter_map(|event| match event {
                PersistedEvent::Hang(hang)
                    if hang.frame == slot.frame
                        && hang.claimed_at_unix_ns >= header.session_start_unix_ns =>
                {
                    Some((hang.worker_id, hang.pid))
                }
                _ => None,
            })
            .collect();
        stuck.push((slot.worker_id, slot.pid));
        stuck.sort_unstable();
        stuck.dedup();
        let names: Vec<String> = stuck
            .iter()
            .map(|(worker, pid)| format!("worker {worker} (process {pid})"))
            .collect();
        let limit = Duration::from_nanos(header.hang_timeout_ns);
        let failed = FailedFrame {
            frame: slot.frame,
            attempts: slot.total_attempts,
            code: ErrorCode::FrameStuck.as_str().to_string(),
            message: format!(
                "Frame {} is stuck: {} took it and gave no result, the last of them for {:?} without a sign (limit {limit:?}).",
                slot.frame,
                names.join(" and "),
                limit * JobConfig::STUCK_AFTER,
            ),
            next_step: "Look at these processes and end those that do nothing, then run the job again: only the missing frames are drawn. If one of them still finishes the frame, its result counts."
                .to_string(),
        };
        let tmp = fail_temp_path(
            &self.failures_dir,
            slot.frame,
            self.worker_id,
            slot.claim_token,
        );
        write_failure_report(&tmp, &fail_path(&self.failures_dir, slot.frame), &failed)?;
        Ok(failed)
    }

    fn refresh_heartbeat(&self, slot_index: usize, claim_token: u64) -> Result<(), JobError> {
        let mut local = self.local.lock().unwrap();
        lock_file(&self.queue_lock_file)?;
        let res = (|| -> Result<(), JobError> {
            if let Some(mut slot) = read_slot(&mut local.state_file, slot_index)?
                && slot.state == SlotState::Claimed
                && slot.claim_token == claim_token
            {
                slot.last_heartbeat_unix_ns = now_unix_ns();
                write_slot(&mut local.state_file, slot_index, &slot)?;
            }
            Ok(())
        })();
        let _ = self.queue_lock_file.unlock();
        res
    }

    fn release_ticket(&self, slot_index: usize, claim_token: u64) -> Result<(), JobError> {
        let mut local = self.local.lock().unwrap();
        lock_file(&self.queue_lock_file)?;
        let res = (|| -> Result<(), JobError> {
            let mut header = self.load_header(&mut local.state_file)?;
            if let Some(mut slot) = read_slot(&mut local.state_file, slot_index)?
                && slot.state == SlotState::Claimed
                && slot.claim_token == claim_token
            {
                slot.state = SlotState::Open;
                slot.worker_id = 0;
                slot.pid = 0;
                slot.process_start_time = 0;
                header.in_flight_count = header.in_flight_count.saturating_sub(1);
                header.state_gen = header.state_gen.wrapping_add(1);
                if (slot_index as u32) < header.next_scan_cursor {
                    header.next_scan_cursor = slot_index as u32;
                }
                write_slot(&mut local.state_file, slot_index, &slot)?;
                write_header(&mut local.state_file, &header)?;
            }
            Ok(())
        })();
        let _ = self.queue_lock_file.unlock();

        release_local_ticket(&mut local);
        self.notify_event.notify();
        res
    }

    fn commit_success(
        &self,
        slot_index: usize,
        frame: u32,
        claim_token: u64,
        attempt: u32,
        draw_duration: Duration,
    ) -> Result<(TicketFinish, u64), JobError> {
        let t_commit = Instant::now();
        let mut rec = FrameRecord {
            frame,
            identity: self.ordered_specs[slot_index].identity.clone(),
            attempt,
            duration: draw_duration,
            finished_unix_ns: 0,
            worker_id: self.worker_id,
            pid: self.pid,
        };

        let mut local = self.local.lock().unwrap();
        lock_file(&self.queue_lock_file)?;
        // Taken under the lock, so that it is never earlier than the claim it belongs to.
        let finished_unix_ns = now_unix_ns();
        rec.finished_unix_ns = finished_unix_ns;
        let res = (|| -> Result<TicketFinish, JobError> {
            let mut header = self.load_header(&mut local.state_file)?;
            let mut slot = match read_slot(&mut local.state_file, slot_index)? {
                Some(slot) => slot,
                None => self.recover_corrupt_slot(slot_index, &header)?,
            };

            // The first result of a frame counts, also from a worker that was given up as hung:
            // with the same JobSpec it is the same picture. Every later one is ignored.
            let same_job = header.spec_hash_lo == self.spec_hash_lo
                && header.spec_hash_hi == self.spec_hash_hi;
            if slot.state == SlotState::Done || !same_job {
                header.late_results_ignored += 1;
                header.state_gen = header.state_gen.wrapping_add(1);
                write_header(&mut local.state_file, &header)?;
                let _ = append_event(
                    &self.events_path,
                    &PersistedEvent::LateIgnored {
                        frame,
                        worker_id: self.worker_id,
                        pid: self.pid,
                        detected_at_unix_ns: finished_unix_ns,
                    },
                );
                return Ok(TicketFinish::LateIgnored);
            }

            let before = slot.clone();
            let late = slot.state != SlotState::Claimed || slot.claim_token != claim_token;
            if late {
                // Take the frame back first. If this process dies right after the record is
                // written, the others look for a record only where a dead worker holds a frame.
                slot.state = SlotState::Claimed;
                slot.worker_id = self.worker_id;
                slot.pid = self.pid;
                slot.process_start_time = self.process_start_time;
                slot.claim_token = claim_token;
                slot.claimed_at_unix_ns = finished_unix_ns;
                slot.last_heartbeat_unix_ns = finished_unix_ns;
                write_slot(&mut local.state_file, slot_index, &slot)?;
            }

            // Append CRC32-framed record to already-open records.log (~10 us!).
            if let Err(error) =
                append_record_to_file(&mut local.records_file, &self.records_log_path, &rec)
            {
                // Nobody works on the frame any more, unless it had gone to another worker.
                if late {
                    slot = before;
                } else {
                    slot.state = SlotState::Open;
                    header.in_flight_count = header.in_flight_count.saturating_sub(1);
                }
                write_slot(&mut local.state_file, slot_index, &slot)?;
                write_header(&mut local.state_file, &header)?;
                return Err(error);
            }

            slot.state = SlotState::Done;
            slot.duration_ns = draw_duration.as_nanos() as u64;
            header.done_count += 1;
            match before.state {
                SlotState::Claimed => {
                    header.in_flight_count = header.in_flight_count.saturating_sub(1);
                }
                SlotState::Failed => header.failed_count = header.failed_count.saturating_sub(1),
                SlotState::Open | SlotState::Done => {}
            }
            header.session_done_count += 1;
            header.session_last_done_unix_ns = finished_unix_ns;
            header.state_gen = header.state_gen.wrapping_add(1);

            write_slot(&mut local.state_file, slot_index, &slot)?;
            write_header(&mut local.state_file, &header)?;

            let progress = compute_progress(&header, finished_unix_ns);
            Ok(TicketFinish::Committed { progress })
        })();
        let _ = self.queue_lock_file.unlock();

        release_local_ticket(&mut local);
        self.notify_event.notify();
        let commit_ns = t_commit.elapsed().as_nanos() as u64;
        res.map(|outcome| (outcome, commit_ns))
    }

    fn commit_failure(
        &self,
        slot_index: usize,
        frame: u32,
        claim_token: u64,
        err: DrawError,
    ) -> Result<(TicketFail, u64), JobError> {
        let t_commit = Instant::now();
        let now = now_unix_ns();

        let mut local = self.local.lock().unwrap();
        lock_file(&self.queue_lock_file)?;
        let res = (|| -> Result<TicketFail, JobError> {
            let mut header = self.load_header(&mut local.state_file)?;
            let mut slot = match read_slot(&mut local.state_file, slot_index)? {
                Some(slot) => slot,
                None => self.recover_corrupt_slot(slot_index, &header)?,
            };

            if slot.state != SlotState::Claimed || slot.claim_token != claim_token {
                header.late_results_ignored += 1;
                header.state_gen = header.state_gen.wrapping_add(1);
                write_header(&mut local.state_file, &header)?;
                let _ = append_event(
                    &self.events_path,
                    &PersistedEvent::LateIgnored {
                        frame,
                        worker_id: self.worker_id,
                        pid: self.pid,
                        detected_at_unix_ns: now,
                    },
                );
                return Ok(TicketFail::LateIgnored);
            }

            slot.draw_failures = slot.draw_failures.saturating_add(1);
            slot.hangs = 0;
            header.in_flight_count = header.in_flight_count.saturating_sub(1);
            header.state_gen = header.state_gen.wrapping_add(1);

            if slot.draw_failures >= header.max_attempts {
                slot.state = SlotState::Failed;
                slot.worker_id = 0;
                slot.pid = 0;
                header.failed_count += 1;

                let failed = FailedFrame {
                    frame,
                    attempts: slot.draw_failures,
                    code: err.code,
                    message: err.message,
                    next_step: err.next_step,
                };
                let tmp = fail_temp_path(&self.failures_dir, frame, self.worker_id, claim_token);
                let dst = fail_path(&self.failures_dir, frame);
                write_failure_report(&tmp, &dst, &failed)?;

                write_slot(&mut local.state_file, slot_index, &slot)?;
                write_header(&mut local.state_file, &header)?;
                Ok(TicketFail::PermanentlyFailed(failed))
            } else {
                slot.state = SlotState::Open;
                slot.worker_id = 0;
                slot.pid = 0;
                slot.process_start_time = 0;
                if (slot_index as u32) < header.next_scan_cursor {
                    header.next_scan_cursor = slot_index as u32;
                }
                write_slot(&mut local.state_file, slot_index, &slot)?;
                write_header(&mut local.state_file, &header)?;
                Ok(TicketFail::WillRetry {
                    attempt: slot.draw_failures,
                    max_attempts: header.max_attempts,
                })
            }
        })();
        let _ = self.queue_lock_file.unlock();

        release_local_ticket(&mut local);
        self.notify_event.notify();
        let commit_ns = t_commit.elapsed().as_nanos() as u64;
        res.map(|outcome| (outcome, commit_ns))
    }
}

fn release_local_ticket(local: &mut LocalWorkerState) {
    local.held_tickets = local.held_tickets.saturating_sub(1);
    if local.held_tickets == 0 && !local.run_active {
        local.worker_lock.release();
    }
}

fn validate_spec(spec: &JobSpec) -> Result<(), JobError> {
    if spec.config.max_attempts == 0 {
        return Err(JobError::new(
            ErrorCode::InvalidSpec,
            "JobConfig::max_attempts must be at least 1.",
            "Set max_attempts to 1 or greater (default is 3).",
        ));
    }
    if spec.config.hang_timeout.is_zero() {
        return Err(JobError::new(
            ErrorCode::InvalidSpec,
            "JobConfig::hang_timeout must be greater than zero.",
            "Set hang_timeout to a positive Duration (for example, Duration::from_secs(120)).",
        ));
    }
    if spec.config.max_in_flight_per_worker == 0 {
        return Err(JobError::new(
            ErrorCode::InvalidSpec,
            "JobConfig::max_in_flight_per_worker must be at least 1.",
            "Set max_in_flight_per_worker to 1 or greater (default is 3).",
        ));
    }
    Ok(())
}

fn compute_spec_hash(spec: &JobSpec, ordered_specs: &[FrameSpec]) -> (u64, u64) {
    let mut h = Hasher128::new();
    h.write_u8(spec.config.mode.to_u8());
    h.write_u32(spec.config.max_attempts);
    h.write_u64(spec.config.hang_timeout.as_nanos() as u64);
    h.write_u64(ordered_specs.len() as u64);
    for f in ordered_specs {
        h.write_u32(f.frame);
        h.write_bytes(&f.identity);
    }
    h.finish()
}

fn compute_progress(header: &QueueHeader, now_ns: u64) -> Progress {
    let total = header.num_frames as u64;
    let done = header.done_count.min(total);
    let failed = header.failed_count.min(total.saturating_sub(done));
    let open = total.saturating_sub(done).saturating_sub(failed);
    let in_flight = header.in_flight_count.min(open);

    let (frames_per_hour, time_left_secs) = if open == 0 {
        let fph = if header.session_done_count > 0 && header.session_start_unix_ns > 0 {
            let elapsed_ns = header
                .session_last_done_unix_ns
                .saturating_sub(header.session_start_unix_ns);
            if elapsed_ns > 0 {
                (header.session_done_count as f64) * 3_600_000_000_000.0 / (elapsed_ns as f64)
            } else {
                0.0
            }
        } else {
            0.0
        };
        (fph, Some(0.0))
    } else if header.session_done_count > 0 && header.session_start_unix_ns > 0 {
        let elapsed_ns = now_ns
            .max(header.session_last_done_unix_ns)
            .saturating_sub(header.session_start_unix_ns);
        if elapsed_ns > 0 {
            let elapsed_secs = (elapsed_ns as f64) / 1_000_000_000.0;
            let fps = (header.session_done_count as f64) / elapsed_secs;
            let fph = fps * 3600.0;
            let eta = (open as f64) / fps;
            (fph, Some(eta))
        } else {
            (0.0, None)
        }
    } else {
        (0.0, None)
    };

    Progress {
        total,
        done,
        open,
        in_flight,
        failed,
        frames_per_hour,
        time_left_secs,
    }
}

fn worker_lock_file_path(workers_dir: &Path, worker_id: u64) -> PathBuf {
    workers_dir.join(format!("w{worker_id}.lock"))
}

fn is_worker_alive_cached(
    cache: &mut HashMap<u64, File>,
    workers_dir: &Path,
    worker_id: u64,
    pid: u32,
    process_start_time: u64,
) -> bool {
    if let Some(file) = cache.get(&worker_id) {
        match file.try_lock() {
            Err(TryLockError::WouldBlock) => return true,
            Ok(()) => {
                // Dead, or the file was deleted and made anew: the file of that name decides.
                let _ = file.unlock();
                cache.remove(&worker_id);
            }
            Err(_) => return is_process_alive(pid, process_start_time),
        }
    }

    let path = worker_lock_file_path(workers_dir, worker_id);
    match OpenOptions::new().read(true).write(true).open(&path) {
        Ok(file) => match file.try_lock() {
            Err(TryLockError::WouldBlock) => {
                cache.insert(worker_id, file);
                true
            }
            Ok(()) => {
                let _ = file.unlock();
                drop(file);
                let _ = fs::remove_file(&path);
                false
            }
            Err(_) => is_process_alive(pid, process_start_time),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => is_process_alive(pid, process_start_time),
    }
}

fn scan_and_clean_workers(workers_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(workers_dir) else {
        return 0;
    };
    let mut live = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("lock") {
            continue;
        }
        match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(file) => match file.try_lock() {
                Err(TryLockError::WouldBlock) => live += 1,
                Ok(()) => {
                    let _ = file.unlock();
                    drop(file);
                    let _ = fs::remove_file(&path);
                }
                Err(_) => live += 1,
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => live += 1,
        }
    }
    live
}

fn clean_temp_files(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|s| s.to_str())
            && name.contains(".tmp.")
        {
            let _ = fs::remove_file(&path);
        }
    }
}

fn clear_failure_files(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("fail") {
            let _ = fs::remove_file(&path);
        }
    }
}

fn lock_file(file: &File) -> Result<(), JobError> {
    file.lock().map_err(|e| {
        JobError::io(
            "Failed to acquire OS file lock",
            e,
            "Check file system support for file locks and directory permissions.",
        )
    })
}

/// Writes the report of a failed frame, whole or not at all.
fn write_failure_report(tmp: &Path, dst: &Path, failed: &FailedFrame) -> Result<(), JobError> {
    let write = || {
        write_all(&mut File::create(tmp)?, &encode_failure(failed))?;
        #[cfg(test)]
        crate::crash_tests::before_rename()?;
        rendom_files::replace(tmp, dst)
    };
    write().map_err(|e| {
        let _ = fs::remove_file(tmp);
        JobError::io(
            format!("Failed to write failure record {}", dst.display()),
            e,
            "Check free disk space and permissions, and whether another program holds the file.",
        )
    })
}

/// Makes a new header from the slots after a process died while writing the old one.
/// Must be called while holding `queue.lock`.
fn rebuild_header(file: &mut File, queue: &SharedQueue) -> Result<QueueHeader, JobError> {
    let bytes = read_state_bytes(file)?;
    let frames = &queue.ordered_specs;
    let slots: Vec<Option<FrameSlot>> = bytes
        .get(HEADER_SIZE..)
        .unwrap_or_default()
        .chunks(SLOT_SIZE)
        .map(FrameSlot::decode)
        .collect();
    // The digest of the job was in the lost header, so the slots must show that it is ours.
    let ours = slots.len() == frames.len()
        && slots.iter().any(Option::is_some)
        && slots.iter().enumerate().all(|(i, slot)| {
            slot.as_ref().is_none_or(|s| {
                s.frame == frames[i].frame && s.identity_hash == queue.identity_hashes[i]
            })
        });
    if !ours {
        return Err(JobError::new(
            ErrorCode::StateDamaged,
            "queue.state header is missing or damaged, and its slots do not belong to this JobSpec.",
            "Stop active workers and re-open the job to rebuild queue.state from records.log.",
        ));
    }

    let now = now_unix_ns();
    let claims = || slots.iter().flatten().filter(|s| s.claimed_at_unix_ns > 0);
    let session_start = claims().map(|s| s.claimed_at_unix_ns).min().unwrap_or(0);
    let done_now = claims().filter(|s| s.state == SlotState::Done).count() as u64;
    let (done_count, failed_count, in_flight_count) = count_slots(&bytes);
    let config = &queue.spec.config;
    let header = QueueHeader {
        mode: config.mode,
        job_stop_requested: false,
        num_frames: frames.len() as u32,
        max_attempts: config.max_attempts,
        hang_timeout_ns: config.hang_timeout.as_nanos() as u64,
        spec_hash_lo: queue.spec_hash_lo,
        spec_hash_hi: queue.spec_hash_hi,
        state_gen: 1,
        // The clock in nanoseconds is far above every number counted up from 1.
        next_worker_id: now,
        next_claim_token: now,
        done_count,
        failed_count,
        in_flight_count,
        session_start_unix_ns: session_start,
        session_last_done_unix_ns: if done_now > 0 { now } else { 0 },
        session_done_count: done_now,
        late_results_ignored: 0,
        reclaimed_from_dead: 0,
        hang_events_count: 0,
        next_scan_cursor: 0,
    };
    write_header(file, &header)?;
    Ok(header)
}

fn build_plan_summary(
    total: usize,
    up_to_date: usize,
    missing: usize,
    out_of_date: usize,
    corrupt: usize,
    missing_outputs: usize,
) -> String {
    if total == 0 {
        return "Job has 0 frames; nothing to draw.".to_string();
    }
    if missing == 0 && out_of_date == 0 {
        return format!("All {up_to_date} frames are already up to date; nothing to draw.");
    }
    let mut parts = Vec::new();
    parts.push(format!("{up_to_date}/{total} up to date"));
    if missing > 0 {
        if missing_outputs > 0 {
            parts.push(format!(
                "{missing} missing ({missing_outputs} output missing/damaged)"
            ));
        } else {
            parts.push(format!("{missing} missing"));
        }
    }
    if out_of_date > 0 {
        parts.push(format!("{out_of_date} out of date"));
    }
    if corrupt > 0 {
        parts.push(format!("{corrupt} damaged record(s) scheduled for redraw"));
    }
    parts.join(", ")
}
