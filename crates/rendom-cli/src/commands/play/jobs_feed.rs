//! Off-thread unified jobs feed for the Play window and agents (`rendom play state|show`).
//!
//! Merges local in-process Play work (final renders, frame caching, scene/shader reloads),
//! per-scene external `.job.json` files (e.g. `rendom bake scene` running in another terminal),
//! and remote farm snapshots (`rendom.farm.status/1` at `default_farm_status_path()`) on a
//! background thread so the window thread NEVER reads disk or spawns subprocesses.

use rendom_jobs::{
    BoardSnapshot, FirstAction, JobBoard, JobEntry, JobKind, JobStage, JobState, StopAction,
    default_farm_status_path, now_unix_ms, scene_jobs_dir,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::io::{self, Read};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Pending in-flight action on a specific stable job ID (prevents duplicate activation until
/// acknowledged by the source).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PendingJobAction {
    Stopping,
    Prioritizing,
}

impl PendingJobAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::Stopping => "Stopping…",
            Self::Prioritizing => "Updating queue…",
        }
    }
}

/// Lightweight UI/JSON snapshot delivered from the background feed thread to the window thread.
#[derive(Clone)]
pub(super) struct JobsView {
    pub snapshot: BoardSnapshot,
    pub json: Arc<Value>,
    pub pending: BTreeMap<String, PendingJobAction>,
    pub row_errors: BTreeMap<String, String>,
}

impl Default for JobsView {
    fn default() -> Self {
        let snapshot = BoardSnapshot {
            now_ms: now_unix_ms(),
            jobs: Vec::new(),
            machines: Vec::new(),
            active_count: 0,
            local_active: 0,
            remote_active: 0,
            failed_count: 0,
            distinct_objects: Vec::new(),
            elapsed_seconds: 0,
            summary_line: None,
            fault_line: None,
        };
        let json = Arc::new(snapshot_to_value(&snapshot));
        Self {
            snapshot,
            json,
            pending: BTreeMap::new(),
            row_errors: BTreeMap::new(),
        }
    }
}

/// Asynchronous event from [`JobsFeed`] to the Play window loop (polled via `try_recv`, < 0.01 ms).
pub(super) enum JobsEvent {
    /// Updated unified jobs snapshot (emitted on state change or at 1 Hz while active).
    Snapshot(JobsView),
    /// An external bake/render job finished cleanly — reload the scene so what is ready appears
    /// in the picture by itself!
    ReadyReload { what: String },
    /// User/agent requested stopping a local Play-owned job (`local:render`, `local:frame_cache`).
    CancelLocal(String),
    /// Result of an async Stop or First-in-line action (for per-row feedback + pending CLI reply).
    ControlDone {
        job_id: String,
        message: String,
        ok: bool,
        control_id: Option<u64>,
    },
}

enum FeedCmd {
    UpsertLocal(JobEntry),
    RegisterCancel {
        id: String,
        flag: Arc<AtomicBool>,
    },
    UpdateProgress {
        id: String,
        done: u64,
        total: u64,
        seconds_left: Option<f64>,
        detail: Option<String>,
    },
    SetState {
        id: String,
        state: JobState,
    },
    RemoveLocal(String),
    StopJob {
        id: String,
        control_id: Option<u64>,
    },
    FirstJob {
        id: String,
        control_id: Option<u64>,
    },
    #[cfg(test)]
    Sync(mpsc::Sender<()>),
    Shutdown,
}

/// Off-thread owner of the Play window's unified [`JobBoard`].
pub(super) struct JobsFeed {
    tx: mpsc::Sender<FeedCmd>,
    rx: mpsc::Receiver<JobsEvent>,
    pub view: JobsView,
    thread: Option<thread::JoinHandle<()>>,
    stopping: Arc<AtomicBool>,
}

impl JobsFeed {
    pub fn start(scene_path: &Path) -> Self {
        Self::start_with_sources(Some(scene_jobs_dir(scene_path)), default_farm_status_path())
    }

    pub fn start_with_sources(
        external_dir: Option<PathBuf>,
        farm_status_path: Option<PathBuf>,
    ) -> Self {
        let board = JobBoard::with_sources(external_dir, farm_status_path);
        let initial_snap = board.snapshot(now_unix_ms());
        let initial_view = JobsView {
            json: Arc::new(snapshot_to_value(&initial_snap)),
            snapshot: initial_snap,
            pending: BTreeMap::new(),
            row_errors: BTreeMap::new(),
        };
        let (tx, cmd_rx) = mpsc::channel::<FeedCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<JobsEvent>();
        let stopping = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stopping);
        let handle = thread::Builder::new()
            .name("play jobs feed".into())
            .spawn(move || feed_loop(board, cmd_rx, ev_tx, worker_stop))
            .ok();
        Self {
            tx,
            rx: ev_rx,
            view: initial_view,
            thread: handle,
            stopping,
        }
    }

    pub fn request_stop(&self) {
        self.stopping.store(true, Ordering::Release);
        let _ = self.tx.send(FeedCmd::Shutdown);
    }

    /// Publish or update an in-process local job (non-blocking, < 0.01 ms on window thread).
    pub fn upsert_local(&self, entry: JobEntry) {
        let _ = self.tx.send(FeedCmd::UpsertLocal(entry));
    }

    /// Attach a cancellation `AtomicBool` to a local job.
    pub fn register_cancel(&self, id: impl Into<String>, flag: Arc<AtomicBool>) {
        let _ = self.tx.send(FeedCmd::RegisterCancel {
            id: id.into(),
            flag,
        });
    }

    /// Update progress of a local job.
    pub fn update_progress(
        &self,
        id: impl Into<String>,
        done: u64,
        total: u64,
        seconds_left: Option<f64>,
        detail: Option<String>,
    ) {
        let _ = self.tx.send(FeedCmd::UpdateProgress {
            id: id.into(),
            done,
            total,
            seconds_left,
            detail,
        });
    }

    /// Change lifecycle state of a local job.
    #[allow(dead_code)]
    pub fn set_state(&self, id: impl Into<String>, state: JobState) {
        let _ = self.tx.send(FeedCmd::SetState {
            id: id.into(),
            state,
        });
    }

    /// Remove a finished/idle local job from the board.
    pub fn remove_local(&self, id: impl Into<String>) {
        let _ = self.tx.send(FeedCmd::RemoveLocal(id.into()));
    }

    /// Request stopping job `id` (or `"all"`), off-thread. Marks the row as `Stopping…`
    /// immediately until acknowledged (preventing duplicate activation on the same job ID).
    pub fn stop_job(&mut self, id: impl Into<String>, control_id: Option<u64>) {
        let id = id.into();
        if self.view.pending.contains_key(&id) {
            return;
        }
        if id != "all" {
            self.view.pending.insert(id.clone(), PendingJobAction::Stopping);
            self.view.row_errors.remove(&id);
        }
        let _ = self.tx.send(FeedCmd::StopJob { id, control_id });
    }

    /// Bump queued job `id` to first-in-line, off-thread. Marks the row as `Updating queue…`
    /// immediately until acknowledged.
    pub fn first_job(&mut self, id: impl Into<String>, control_id: Option<u64>) {
        let id = id.into();
        if self.view.pending.contains_key(&id) {
            return;
        }
        self.view
            .pending
            .insert(id.clone(), PendingJobAction::Prioritizing);
        self.view.row_errors.remove(&id);
        let _ = self.tx.send(FeedCmd::FirstJob { id, control_id });
    }

    /// Drain all ready feed events without blocking (< 0.01 ms).
    pub fn drain_events(&mut self) -> Vec<JobsEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            match &ev {
                JobsEvent::Snapshot(view) => {
                    let pending = self.view.pending.clone();
                    let row_errors = self.view.row_errors.clone();
                    self.view = JobsView {
                        snapshot: view.snapshot.clone(),
                        json: Arc::clone(&view.json),
                        pending,
                        row_errors,
                    };
                    // Drop pending/error entries only for jobs that have left the visible feed.
                    let live_ids: BTreeSet<&str> = self
                        .view
                        .snapshot
                        .jobs
                        .iter()
                        .map(|j| j.id.as_str())
                        .collect();
                    self.view
                        .pending
                        .retain(|id, _| live_ids.contains(id.as_str()));
                    self.view
                        .row_errors
                        .retain(|id, _| live_ids.contains(id.as_str()));
                }
                JobsEvent::ControlDone {
                    job_id,
                    message,
                    ok,
                    ..
                } => {
                    self.view.pending.remove(job_id);
                    if *ok {
                        self.view.row_errors.remove(job_id);
                    } else if job_id != "all" {
                        self.view.row_errors.insert(job_id.clone(), message.clone());
                    }
                }
                _ => {}
            }
            out.push(ev);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn sync(&self) {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(FeedCmd::Sync(tx)).is_ok() {
            let _ = rx.recv();
        }
    }
}

impl JobsFeed {
    pub fn finish(&mut self) -> Result<(), rendom_core::Error> {
        self.request_stop();
        if let Some(handle) = self.thread.take() {
            handle.join().map_err(|_| super::player::shutdown_error("The jobs feed panicked"))?;
        }
        Ok(())
    }
}

impl Drop for JobsFeed {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Helper to build a local Play job entry (render, cache, or shader/scene reload).
pub(super) fn local_play_job(
    id: &str,
    what: &str,
    kind: JobKind,
    done: u64,
    total: u64,
    started_at_ms: u64,
    detail: Option<String>,
) -> JobEntry {
    let mut entry = JobEntry::new_local(id, what, None, kind, JobStage::Single, total);
    entry.state = JobState::Running;
    entry.done = done;
    entry.started_at_ms = started_at_ms;
    entry.detail = detail;
    entry
}

fn snapshot_to_value(snap: &BoardSnapshot) -> Value {
    serde_json::from_str(&snap.to_json()).unwrap_or_else(|_| {
        json!({
            "active": snap.active_count,
            "local_active": snap.local_active,
            "remote_active": snap.remote_active,
            "failed": snap.failed_count,
            "elapsed_s": snap.elapsed_seconds,
            "summary": snap.summary_line,
            "fault": snap.fault_line,
            "items": [],
            "machines": [],
        })
    })
}

fn feed_loop(
    board: JobBoard,
    cmd_rx: mpsc::Receiver<FeedCmd>,
    ev_tx: mpsc::Sender<JobsEvent>,
    stopping: Arc<AtomicBool>,
) {
    let mut last_poll = Instant::now()
        .checked_sub(POLL_INTERVAL)
        .unwrap_or_else(Instant::now);
    let mut last_emitted_sig: String = String::new();
    let mut active_external_ids: BTreeSet<(String, String)> = BTreeSet::new();

    let emit_snapshot = |board: &JobBoard,
                         last_sig: &mut String,
                         active_ext: &mut BTreeSet<(String, String)>,
                         ev_tx: &mpsc::Sender<JobsEvent>,
                         force: bool| {
        let now_ms = now_unix_ms();
        let snap = board.snapshot(now_ms);

        // Detect external jobs (bakes / farm outputs) that were active and have now completed
        // so the window reloads automatically and shows what is ready by itself!
        let current_active_ext: BTreeSet<(String, String)> = snap
            .jobs
            .iter()
            .filter(|j| j.state.is_active() && !j.id.starts_with("local:"))
            .map(|j| (j.id.clone(), j.what.clone()))
            .collect();
        let failed_ids: BTreeSet<&str> = snap
            .jobs
            .iter()
            .filter(|j| j.state.is_failed())
            .map(|j| j.id.as_str())
            .collect();
        for (old_id, old_what) in active_ext.iter() {
            let still_active = current_active_ext.iter().any(|(id, _)| id == old_id);
            if !still_active && !failed_ids.contains(old_id.as_str()) {
                let _ = ev_tx.send(JobsEvent::ReadyReload {
                    what: old_what.clone(),
                });
            }
        }
        *active_ext = current_active_ext;

        let sig = snap.to_json();
        if force || sig != *last_sig {
            let val = serde_json::from_str(&sig).unwrap_or_else(|_| snapshot_to_value(&snap));
            *last_sig = sig;
            let _ = ev_tx.send(JobsEvent::Snapshot(JobsView {
                snapshot: snap,
                json: Arc::new(val),
                pending: BTreeMap::new(),
                row_errors: BTreeMap::new(),
            }));
        }
    };

    let mut helpers = Vec::new();
    while !stopping.load(Ordering::Acquire) {
        helpers.retain(|helper: &thread::JoinHandle<()>| !helper.is_finished());
        let mut dirty = false;
        match cmd_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(FeedCmd::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            #[cfg(test)]
            Ok(FeedCmd::Sync(done)) => {
                emit_snapshot(&board, &mut last_emitted_sig, &mut active_external_ids, &ev_tx, true);
                let _ = done.send(());
                continue;
            }
            Ok(FeedCmd::UpsertLocal(entry)) => {
                board.upsert(entry);
                dirty = true;
            }
            Ok(FeedCmd::RegisterCancel { id, flag }) => {
                board.register_cancel(id, flag);
            }
            Ok(FeedCmd::UpdateProgress {
                id,
                done,
                total,
                seconds_left,
                detail,
            }) => {
                board.update_progress(&id, done, total, seconds_left, detail);
                dirty = true;
            }
            Ok(FeedCmd::SetState { id, state }) => {
                board.set_state(&id, state);
                dirty = true;
            }
            Ok(FeedCmd::RemoveLocal(id)) => {
                board.remove(&id);
                dirty = true;
            }
            Ok(FeedCmd::StopJob { id, control_id }) => {
                if id == "all" {
                    let snap = board.snapshot(now_unix_ms());
                    let mut stopped_local = 0usize;
                    let mut has_farm = false;
                    for j in &snap.jobs {
                        if !j.state.is_active() {
                            continue;
                        }
                        if j.is_farm {
                            has_farm = true;
                        } else if matches!(board.request_stop(&j.id), StopAction::StoppedLocal(_)) {
                            stopped_local += 1;
                            let _ = ev_tx.send(JobsEvent::CancelLocal(j.id.clone()));
                        }
                    }
                    if has_farm {
                        if let Some(helper) = farm_helper(&stopping, &ev_tx, "stop", "all".into(), control_id) {
                            helpers.push(helper);
                        }
                    } else {
                        let msg = if stopped_local > 0 {
                            format!("Stopped {stopped_local} job(s)")
                        } else {
                            "No running jobs to stop".into()
                        };
                        let _ = ev_tx.send(JobsEvent::ControlDone {
                            job_id: "all".into(),
                            message: msg,
                            ok: true,
                            control_id,
                        });
                    }
                    dirty = true;
                } else {
                    match board.request_stop(&id) {
                        StopAction::StoppedLocal(stopped_id) => {
                            let _ = ev_tx.send(JobsEvent::CancelLocal(stopped_id.clone()));
                            let _ = ev_tx.send(JobsEvent::ControlDone {
                                job_id: stopped_id.clone(),
                                message: format!("Stopped {stopped_id}"),
                                ok: true,
                                control_id,
                            });
                            dirty = true;
                        }
                        StopAction::ForwardFarm(farm_id) => {
                            if let Some(helper) = farm_helper(&stopping, &ev_tx, "stop", farm_id, control_id) {
                                helpers.push(helper);
                            }
                        }
                        StopAction::NotFound => {
                            let _ = ev_tx.send(JobsEvent::ControlDone {
                                job_id: id.clone(),
                                message: format!("Job {id} is no longer active"),
                                ok: false,
                                control_id,
                            });
                        }
                    }
                }
            }
            Ok(FeedCmd::FirstJob { id, control_id }) => match board.bump_first(&id) {
                FirstAction::BumpedLocal { id: bumped, .. } => {
                    let _ = ev_tx.send(JobsEvent::ControlDone {
                        job_id: bumped.clone(),
                        message: format!("Moved {bumped} first in line"),
                        ok: true,
                        control_id,
                    });
                    dirty = true;
                }
                FirstAction::ForwardFarm(farm_id) => {
                    if let Some(helper) = farm_helper(&stopping, &ev_tx, "first", farm_id, control_id) {
                        helpers.push(helper);
                    }
                }
                FirstAction::NotQueued(job_id) => {
                    let _ = ev_tx.send(JobsEvent::ControlDone {
                        job_id: job_id.clone(),
                        message: "Already running".into(),
                        ok: false,
                        control_id,
                    });
                }
                FirstAction::NotFound => {
                    let _ = ev_tx.send(JobsEvent::ControlDone {
                        job_id: id.clone(),
                        message: "Job is no longer queued".into(),
                        ok: false,
                        control_id,
                    });
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }

        if !stopping.load(Ordering::Acquire) && (dirty || last_poll.elapsed() >= POLL_INTERVAL) {
            last_poll = Instant::now();
            emit_snapshot(&board, &mut last_emitted_sig, &mut active_external_ids, &ev_tx, false);
        }
    }
    for helper in helpers {
        let _ = helper.join();
    }
}

fn farm_helper(
    stopping: &Arc<AtomicBool>,
    events: &mpsc::Sender<JobsEvent>,
    action: &'static str,
    id: String,
    control_id: Option<u64>,
) -> Option<thread::JoinHandle<()>> {
    let stopping = Arc::clone(stopping);
    let events = events.clone();
    thread::Builder::new().name("play farm control".into()).spawn(move || {
        let target = if id == "all" { "--all" } else { &id };
        let (ok, error) = run_farm_control(&["farm", action, target, "--json"], &stopping);
        let message = if !ok { error } else if id == "all" {
            "Stopped running jobs".into()
        } else if action == "first" {
            format!("Moved {id} first in line")
        } else {
            format!("Stopped {id}")
        };
        let _ = events.send(JobsEvent::ControlDone { job_id: id, message, ok, control_id });
    }).ok()
}

fn managed_output(mut command: Command, stopping: &AtomicBool) -> io::Result<Output> {
    if stopping.load(Ordering::Acquire) {
        return Err(io::Error::from(io::ErrorKind::Interrupted));
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    fn drain(mut stream: impl Read + Send + 'static) -> thread::JoinHandle<io::Result<Vec<u8>>> {
        thread::spawn(move || {
            let mut data = Vec::new();
            stream.read_to_end(&mut data)?;
            Ok(data)
        })
    }
    let stdout = drain(child.stdout.take().expect("farm stdout"));
    let stderr = drain(child.stderr.take().expect("farm stderr"));
    let status = loop {
        if stopping.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            break Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(error);
            }
        }
    };
    let stdout = stdout.join().map_err(|_| io::Error::other("Farm stdout reader stopped"))?;
    let stderr = stderr.join().map_err(|_| io::Error::other("Farm stderr reader stopped"))?;
    Ok(Output { status: status?, stdout: stdout?, stderr: stderr? })
}

#[cfg(test)]
#[test]
fn shutdown_reaps_a_waiting_farm_helper() {
    let stop = AtomicBool::new(false);
    #[cfg(windows)]
    let command = {
        let mut command = Command::new("powershell.exe");
        command.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 30"]);
        command
    };
    #[cfg(not(windows))]
    let command = {
        let mut command = Command::new("sleep");
        command.arg("30");
        command
    };
    thread::scope(|scope| {
        scope.spawn(|| {
            thread::sleep(Duration::from_millis(200));
            stop.store(true, Ordering::Release);
        });
        assert_eq!(managed_output(command, &stop).unwrap_err().kind(), io::ErrorKind::Interrupted);
    });
}

fn run_farm_control(args: &[&str], stopping: &AtomicBool) -> (bool, String) {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("rendom"));
    let mut command = Command::new(exe);
    command.args(args);
    match managed_output(command, stopping) {
        Ok(out) if out.status.success() => (true, "ok".into()),
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Ok(v) = serde_json::from_str::<Value>(&text)
                && let Some(msg) = v
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
            {
                return (false, msg.to_string());
            }
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            (
                false,
                if err.is_empty() {
                    "Farm command unavailable".into()
                } else {
                    err
                },
            )
        }
        Err(e) => (false, format!("Could not reach farm: {e}")),
    }
}

/// Format remaining duration cleanly for the Jobs popover (`42 s`, `2m 15s`, `1h 04m`).
pub(super) fn format_duration_short(secs: u64) -> String {
    if secs < 60 {
        format!("{secs} s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_jobs::{remove_external_job_file, write_external_job_file};
    use std::sync::atomic::Ordering;

    #[test]
    fn jobs_feed_merges_local_external_farm_emits_ready_reload_and_handles_stop_first() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-jobs-feed-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let jobs_dir = dir.join("jobs");
        std::fs::create_dir_all(&jobs_dir).unwrap();
        let farm_file = dir.join("status.json");
        let now_ms = now_unix_ms();
        std::fs::write(
            &farm_file,
            format!(
                r#"{{"schema":"rendom.farm.status/1","updated_at_ms":{now_ms},"store_kind":"dir","machines":[{{"name":"second-pc","local":false,"connected":true,"state":"busy","reason":"","card":null,"job_id":"f1","disk_free_gb":100,"farm_dir_gb":1,"farm_cap_gb":50,"user_idle_s":10,"last_seen_s":0.2,"done_total":5}}],"jobs":[{{"id":"f1","kind":"farm_render","by":"anna","what":"shot1","object":null,"scene":"a.scene.json","quality":"film","command":"render","state":"running","machines":["second-pc"],"done":5,"total":20,"frames_done":5,"frames_total":20,"rate_fps":1.0,"seconds_left":15.0,"priority":0,"last_good_kept":true,"started_at_ms":{now_ms},"updated_at_ms":{now_ms},"error":null}}]}}"#
            ),
        )
        .unwrap();

        let mut feed = JobsFeed::start_with_sources(Some(jobs_dir.clone()), Some(farm_file));

        // 1. Add external bake job file -> appears in unified view alongside farm job.
        let mut ext = JobEntry::new_local(
            "bake:pillar",
            "pillar",
            Some("pillar".into()),
            JobKind::FormBake,
            JobStage::Full,
            10,
        );
        ext.state = JobState::Running;
        ext.done = 4;
        write_external_job_file(&jobs_dir, &ext).unwrap();

        // 2. Add two local queued jobs + one running local job with cancel flag.
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut r = JobEntry::new_local(
            "local:render",
            "final preview",
            None,
            JobKind::Other("render".into()),
            JobStage::Single,
            64,
        );
        r.state = JobState::Running;
        r.done = 8;
        feed.upsert_local(r);
        feed.register_cancel("local:render", cancel_flag.clone());

        let q1 = JobEntry::new_local("local:q1", "rock", Some("rock".into()), JobKind::FormBake, JobStage::Full, 10);
        let q2 = JobEntry::new_local("local:q2", "tree", Some("tree".into()), JobKind::FormBake, JobStage::Full, 10);
        feed.upsert_local(q1);
        feed.upsert_local(q2);
        feed.sync();
        let _ = feed.drain_events();

        assert_eq!(feed.view.snapshot.active_count, 5);
        assert_eq!(feed.view.snapshot.remote_active, 1);
        assert_eq!(feed.view.snapshot.local_active, 4);
        assert_eq!(feed.view.snapshot.machines.len(), 1);

        // 3. First-in-line bumps local:q2 ahead of local:q1!
        feed.first_job("local:q2", Some(1));
        feed.sync();
        let events = feed.drain_events();
        assert!(events
            .iter()
            .any(|e| matches!(e, JobsEvent::ControlDone { ok: true, control_id: Some(1), .. })));
        let q2_pos = feed
            .view
            .snapshot
            .jobs
            .iter()
            .position(|j| j.id == "local:q2")
            .unwrap();
        let q1_pos = feed
            .view
            .snapshot
            .jobs
            .iter()
            .position(|j| j.id == "local:q1")
            .unwrap();
        assert!(q2_pos < q1_pos, "local:q2 should be first in line ahead of local:q1");

        // 4. Stop local:render signals its AtomicBool and emits CancelLocal!
        feed.stop_job("local:render", Some(2));
        feed.sync();
        let events2 = feed.drain_events();
        assert!(cancel_flag.load(Ordering::Acquire));
        assert!(events2
            .iter()
            .any(|e| matches!(e, JobsEvent::CancelLocal(id) if id == "local:render")));

        // 5. External bake finishes (removes its file) -> JobsFeed emits ReadyReload automatically!
        remove_external_job_file(&jobs_dir, "bake:pillar");
        feed.sync();
        let events3 = feed.drain_events();
        assert!(
            events3
                .iter()
                .any(|e| matches!(e, JobsEvent::ReadyReload { what } if what == "pillar")),
            "completed external bake must emit ReadyReload so the picture updates by itself"
        );

        drop(feed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
