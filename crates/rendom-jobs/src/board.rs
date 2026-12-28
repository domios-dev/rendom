//! Unified source of running jobs ("what, whose, where, how far, how long still") for local
//! background work (bakes, moving-form moments, simulations, maps, frame cache, shader builds)
//! and remote farm workers (`rendom.farm.status/1`) alike.
//!
//! One [`JobBoard`] merges:
//! 1. In-process local jobs (with per-job `Stop` handles and `First`-in-line priority ordering),
//! 2. Optional per-scene atomic `.job.json` files in `<scene_dir>/.rendom/jobs/`, and
//! 3. Optional farm status snapshots (`rendom.farm.status/1`) written atomically by `rendom farm`
//!    to [`default_farm_status_path`].
//!
//! Zero external dependencies beyond `rendom-files` so `rendom-jobs` keeps its crate border clean.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::types::Progress;

/// Maximum age of a farm `status.json` before active jobs are treated as unresponsive ("no answer").
pub const STALE_FARM_STATUS_MS: u64 = 30_000;

/// Maximum age of a PID-less external `.job.json` before it is discarded as abandoned.
pub const STALE_LOCAL_JOB_MS: u64 = 120_000;

/// Schema version shared with `rendom farm status --json` and `status.json`.
pub const FARM_STATUS_SCHEMA: &str = "rendom.farm.status/1";

/// Schema version for individual external `.job.json` files in `<scene_dir>/.rendom/jobs/`.
pub const JOB_ENTRY_SCHEMA: &str = "rendom.job/1";

/// Default path for the atomic `rendom.farm.status/1` file written by `rendom farm`:
/// - `RENDOM_FARM_STATUS` env override if set, else
/// - Windows: `%LOCALAPPDATA%/rendom/farm/status.json`
/// - Unix/macOS: `$XDG_CACHE_HOME/rendom/farm/status.json` (fallback `$HOME/.cache/rendom/farm/status.json`)
pub fn default_farm_status_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("RENDOM_FARM_STATUS") {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .map(|dir| PathBuf::from(dir).join("rendom").join("farm").join("status.json"))
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("rendom").join("farm").join("status.json"));
            }
        }
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("rendom")
                .join("farm")
                .join("status.json")
        })
    }
}

/// Default per-scene directory for atomic external `.job.json` files (`<scene_dir>/.rendom/jobs`).
pub fn scene_jobs_dir(scene_path: &Path) -> PathBuf {
    scene_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".rendom")
        .join("jobs")
}

/// Where a job is running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobWhere {
    /// Running inside this machine / play process.
    Local,
    /// Running on one or more remote farm machines.
    Remote {
        host: String,
        worker: Option<String>,
    },
}

impl JobWhere {
    pub fn is_local(&self) -> bool {
        matches!(self, Self::Local)
    }

    pub fn label(&self) -> String {
        match self {
            Self::Local => "local".to_string(),
            Self::Remote {
                host,
                worker: Some(worker),
            } => format!("{host}/{worker}"),
            Self::Remote { host, worker: None } => host.clone(),
        }
    }
}

/// Kind of background or farm work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobKind {
    FormBake,
    MovingFormBake,
    Simulation,
    MapBake,
    FrameCache,
    ShaderBuild,
    FarmRender,
    FarmBake,
    Other(String),
}

impl JobKind {
    pub fn as_str(&self) -> &str {
        match self {
            Self::FormBake => "form_bake",
            Self::MovingFormBake => "moving_form_bake",
            Self::Simulation => "simulation",
            Self::MapBake => "map_bake",
            Self::FrameCache => "frame_cache",
            Self::ShaderBuild => "shader_build",
            Self::FarmRender => "farm_render",
            Self::FarmBake => "farm_bake",
            Self::Other(s) => s.as_str(),
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "form_bake" => Self::FormBake,
            "moving_form_bake" => Self::MovingFormBake,
            "simulation" => Self::Simulation,
            "map_bake" => Self::MapBake,
            "frame_cache" => Self::FrameCache,
            "shader_build" => Self::ShaderBuild,
            "farm_render" | "farm_frame" | "render" => Self::FarmRender,
            "farm_bake" | "bake" => Self::FarmBake,
            other => Self::Other(other.to_string()),
        }
    }

    /// True if this job refines scene geometry/simulation/maps rather than generic updating.
    pub fn is_refinement(&self) -> bool {
        matches!(
            self,
            Self::FormBake | Self::MovingFormBake | Self::Simulation | Self::MapBake | Self::FarmBake
        )
    }
}

/// Quality ladder stage of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStage {
    Coarse,
    Light,
    Full,
    Single,
}

impl JobStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Coarse => "coarse",
            Self::Light => "light",
            Self::Full => "full",
            Self::Single => "single",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "coarse" => Self::Coarse,
            "light" => Self::Light,
            "full" => Self::Full,
            _ => Self::Single,
        }
    }
}

/// Lifecycle state of one job entry (exact match with `rendom.farm.status/1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Paused,
    Done,
    Cancelled,
    Failed {
        message: String,
        last_good_kept: bool,
    },
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Failed { .. } => "failed",
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Queued | Self::Running | Self::Paused)
    }

    pub fn is_queued(&self) -> bool {
        matches!(self, Self::Queued)
    }

    pub fn is_failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }
}

/// GPU card info reported by a farm machine (`rendom.farm.status/1`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FarmCard {
    pub name: String,
    pub driver: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub vram_free_mb: u64,
    pub gpu_util_pct: u64,
    pub temp_c: u64,
}

/// One machine in the farm status feed (`rendom.farm.status/1`).
#[derive(Debug, Clone, PartialEq)]
pub struct FarmMachine {
    pub name: String,
    pub local: bool,
    pub connected: bool,
    pub state: String,
    pub reason: String,
    pub card: Option<FarmCard>,
    pub job_id: Option<String>,
    pub disk_free_gb: f64,
    pub farm_dir_gb: f64,
    pub farm_cap_gb: f64,
    pub user_idle_s: f64,
    pub last_seen_s: f64,
    pub done_total: u64,
}

/// Parsed `rendom.farm.status/1` snapshot.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FarmStatusSnapshot {
    pub updated_at_ms: u64,
    pub store_kind: String,
    pub machines: Vec<FarmMachine>,
    pub jobs: Vec<JobEntry>,
}

/// One running, queued, paused, done, cancelled, or failed job in the unified feed.
#[derive(Debug, Clone, PartialEq)]
pub struct JobEntry {
    pub id: String,
    pub what: String,
    pub object: Option<String>,
    pub kind: JobKind,
    pub stage: JobStage,
    pub where_: JobWhere,
    pub machines: Vec<String>,
    pub by: String,
    pub scene: Option<String>,
    pub quality: Option<String>,
    pub command: Option<String>,
    pub state: JobState,
    pub done: u64,
    pub total: u64,
    pub rate_fps: Option<f64>,
    pub seconds_left: Option<f64>,
    pub priority: i32,
    pub started_at_ms: u64,
    pub updated_at_ms: u64,
    pub detail: Option<String>,
    /// OS process id of the external local writer (for dead-process cleanup on crash).
    pub pid: Option<u32>,
    /// Creation timestamp of `pid` (prevents PID reuse confusion).
    pub pid_start_time: u64,
    /// True when this entry came from `rendom.farm.status/1` (remote/farm controlled via `rendom farm`).
    pub is_farm: bool,
}

impl JobEntry {
    pub fn new_local(
        id: impl Into<String>,
        what: impl Into<String>,
        object: Option<String>,
        kind: JobKind,
        stage: JobStage,
        total: u64,
    ) -> Self {
        let now = now_unix_ms();
        Self {
            id: id.into(),
            what: what.into(),
            object,
            kind,
            stage,
            where_: JobWhere::Local,
            machines: Vec::new(),
            by: "owner".to_string(),
            scene: None,
            quality: None,
            command: None,
            state: JobState::Queued,
            done: 0,
            total,
            rate_fps: None,
            seconds_left: None,
            priority: 0,
            started_at_ms: now,
            updated_at_ms: now,
            detail: None,
            pid: None,
            pid_start_time: 0,
            is_farm: false,
        }
    }

    /// Translate a frame-queue [`Progress`] snapshot into a unified [`JobEntry`].
    pub fn from_queue_progress(
        id: impl Into<String>,
        what: impl Into<String>,
        by: impl Into<String>,
        where_: JobWhere,
        progress: &Progress,
        started_at_ms: u64,
    ) -> Self {
        let now = now_unix_ms();
        let state = if progress.failed > 0 && progress.open == 0 {
            JobState::Failed {
                message: format!("{} frame(s) failed", progress.failed),
                last_good_kept: true,
            }
        } else if progress.open == 0 {
            JobState::Done
        } else if progress.in_flight > 0 {
            JobState::Running
        } else {
            JobState::Queued
        };
        let machines = match &where_ {
            JobWhere::Local => Vec::new(),
            JobWhere::Remote { host, .. } => vec![host.clone()],
        };
        let is_farm = !where_.is_local();
        let rate_fps = (progress.frames_per_hour > 0.0).then_some(progress.frames_per_hour / 3600.0);
        Self {
            id: id.into(),
            what: what.into(),
            object: None,
            kind: JobKind::FarmRender,
            stage: JobStage::Full,
            where_,
            machines,
            by: by.into(),
            scene: None,
            quality: None,
            command: None,
            state,
            done: progress.done,
            total: progress.total,
            rate_fps,
            seconds_left: progress.time_left_secs,
            priority: 0,
            started_at_ms,
            updated_at_ms: now,
            detail: Some(format!(
                "{}/{} frames ({} in flight)",
                progress.done, progress.total, progress.in_flight
            )),
            pid: None,
            pid_start_time: 0,
            is_farm,
        }
    }

    /// Fraction in `[0.0, 1.0]`.
    pub fn fraction(&self) -> f64 {
        if self.total == 0 {
            if matches!(self.state, JobState::Done) {
                1.0
            } else {
                0.0
            }
        } else {
            (self.done.min(self.total) as f64) / (self.total as f64)
        }
    }

    pub fn elapsed_s(&self, now_ms: u64) -> u64 {
        now_ms.saturating_sub(self.started_at_ms) / 1000
    }

    /// Serialize to compact JSON matching the agreed unified schema.
    pub fn to_json(&self) -> String {
        self.to_json_at(now_unix_ms())
    }

    pub fn to_json_at(&self, now_ms: u64) -> String {
        let mut s = String::with_capacity(384);
        s.push('{');
        push_str_field(&mut s, "schema", JOB_ENTRY_SCHEMA, true);
        push_str_field(&mut s, "id", &self.id, false);
        push_str_field(&mut s, "what", &self.what, false);
        push_opt_str_field(&mut s, "object", self.object.as_deref());
        push_str_field(&mut s, "kind", self.kind.as_str(), false);
        push_str_field(&mut s, "stage", self.stage.as_str(), false);
        push_str_field(&mut s, "where", &self.where_.label(), false);
        push_bool_field(&mut s, "local", self.where_.is_local());
        push_bool_field(&mut s, "is_farm", self.is_farm);
        push_str_array_field(&mut s, "machines", &self.machines);
        push_str_field(&mut s, "by", &self.by, false);
        push_opt_str_field(&mut s, "scene", self.scene.as_deref());
        push_opt_str_field(&mut s, "quality", self.quality.as_deref());
        push_opt_str_field(&mut s, "command", self.command.as_deref());
        push_str_field(&mut s, "state", self.state.as_str(), false);
        push_u64_field(&mut s, "done", self.done);
        push_u64_field(&mut s, "total", self.total);
        push_u64_field(&mut s, "frames_done", self.done);
        push_u64_field(&mut s, "frames_total", self.total);
        push_f64_field(&mut s, "fraction", self.fraction());
        push_opt_f64_field(&mut s, "rate_fps", self.rate_fps);
        push_u64_field(&mut s, "elapsed_s", self.elapsed_s(now_ms));
        push_opt_f64_field(&mut s, "seconds_left", self.seconds_left);
        push_i32_field(&mut s, "priority", self.priority);
        push_u64_field(&mut s, "started_at_ms", self.started_at_ms);
        push_u64_field(&mut s, "updated_at_ms", self.updated_at_ms);
        push_opt_str_field(&mut s, "detail", self.detail.as_deref());
        if let Some(pid) = self.pid {
            push_u64_field(&mut s, "pid", u64::from(pid));
            push_u64_field(&mut s, "pid_start_time", self.pid_start_time);
        }
        match &self.state {
            JobState::Failed {
                message,
                last_good_kept,
            } => {
                push_opt_str_field(&mut s, "error", Some(message.as_str()));
                push_bool_field(&mut s, "last_good_kept", *last_good_kept);
            }
            _ => {
                push_opt_str_field(&mut s, "error", None);
                push_bool_field(&mut s, "last_good_kept", true);
            }
        }
        s.push('}');
        s
    }

    /// Parse a single [`JobEntry`] from JSON (accepts both `rendom.job/1` and an item from
    /// `rendom.farm.status/1` `jobs[]`). Returns `None` on truncated or malformed JSON.
    pub fn from_json(text: &str) -> Option<Self> {
        let trimmed = text.trim();
        if extract_bracketed_slice(trimmed, 0, b'{', b'}') != Some(trimmed) {
            return None;
        }
        let id = extract_json_str(trimmed, "id")?;
        let scene = extract_json_str(text, "scene");
        let kind_str = extract_json_str(text, "kind").unwrap_or_else(|| "other".to_string());
        let kind = JobKind::from_str_lossy(&kind_str);
        let object = extract_json_str(text, "object");
        let what = extract_json_str(text, "what")
            .or_else(|| object.clone())
            .or_else(|| {
                scene.as_deref().and_then(|p| {
                    Path::new(p)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                })
            })
            .unwrap_or_else(|| id.clone());
        let stage = extract_json_str(text, "stage")
            .map(|s| JobStage::from_str_lossy(&s))
            .unwrap_or(JobStage::Full);
        let machines = extract_json_str_array(text, "machines");
        let is_farm = extract_json_bool(text, "is_farm").unwrap_or(false)
            || (!machines.is_empty() && extract_json_bool(text, "local") != Some(true));
        let where_str = extract_json_str(text, "where");
        let local_flag = extract_json_bool(text, "local");
        let where_ = if local_flag == Some(true) || where_str.as_deref() == Some("local") {
            JobWhere::Local
        } else if let Some(w) = where_str {
            if let Some((h, wk)) = w.split_once('/') {
                JobWhere::Remote {
                    host: h.to_string(),
                    worker: Some(wk.to_string()),
                }
            } else {
                JobWhere::Remote {
                    host: w,
                    worker: None,
                }
            }
        } else if let Some(first) = machines.first() {
            JobWhere::Remote {
                host: first.clone(),
                worker: None,
            }
        } else {
            JobWhere::Local
        };
        let by = extract_json_str(text, "by").unwrap_or_else(|| "owner".to_string());
        let quality = extract_json_str(text, "quality");
        let command = extract_json_str(text, "command");
        let state_str = extract_json_str(text, "state").unwrap_or_else(|| "running".to_string());
        let error_msg = extract_json_str(text, "error");
        let last_good_kept = extract_json_bool(text, "last_good_kept").unwrap_or(true);
        let state = match state_str.as_str() {
            "queued" => JobState::Queued,
            "running" => JobState::Running,
            "paused" => JobState::Paused,
            "done" => JobState::Done,
            "cancelled" => JobState::Cancelled,
            "failed" | "error" => JobState::Failed {
                message: error_msg.unwrap_or_else(|| "job failed".to_string()),
                last_good_kept,
            },
            _ => JobState::Running,
        };
        let done = extract_json_u64(text, "done")
            .or_else(|| extract_json_u64(text, "frames_done"))
            .unwrap_or(0);
        let total = extract_json_u64(text, "total")
            .or_else(|| extract_json_u64(text, "frames_total"))
            .unwrap_or(0);
        let rate_fps = extract_json_f64(text, "rate_fps");
        let seconds_left = extract_json_f64(text, "seconds_left")
            .or_else(|| extract_json_f64(text, "eta_seconds"));
        let priority = extract_json_i32(text, "priority").unwrap_or(0);
        let started_at_ms = extract_json_u64(text, "started_at_ms")
            .or_else(|| extract_json_u64(text, "started_unix_ms"))
            .unwrap_or_else(now_unix_ms);
        let updated_at_ms = extract_json_u64(text, "updated_at_ms")
            .or_else(|| extract_json_u64(text, "updated_unix_ms"))
            .unwrap_or(started_at_ms);
        let detail = extract_json_str(text, "detail");
        let pid = extract_json_u64(text, "pid").and_then(|v| u32::try_from(v).ok());
        let pid_start_time = extract_json_u64(text, "pid_start_time").unwrap_or(0);
        Some(Self {
            id,
            what,
            object,
            kind,
            stage,
            where_,
            machines,
            by,
            scene,
            quality,
            command,
            state,
            done,
            total,
            rate_fps,
            seconds_left,
            priority,
            started_at_ms,
            updated_at_ms,
            detail,
            pid,
            pid_start_time,
            is_farm,
        })
    }
}

/// Parse a `rendom.farm.status/1` JSON document into machines and unified [`JobEntry`]s.
/// Returns `None` cleanly on half-written or truncated JSON.
pub fn parse_farm_status_json(text: &str) -> Option<FarmStatusSnapshot> {
    let trimmed = text.trim();
    if extract_bracketed_slice(trimmed, 0, b'{', b'}') != Some(trimmed) {
        return None;
    }
    let updated_at_ms = extract_json_u64(trimmed, "updated_at_ms").unwrap_or(0);
    let store_kind = extract_json_str(text, "store_kind").unwrap_or_default();

    let mut machines = Vec::new();
    if let Some(arr_slice) = extract_json_array_slice(text, "machines") {
        for obj in split_top_level_objects(arr_slice) {
            if let Some(m) = parse_farm_machine(obj) {
                machines.push(m);
            }
        }
    }

    let mut jobs = Vec::new();
    if let Some(arr_slice) = extract_json_array_slice(text, "jobs") {
        for obj in split_top_level_objects(arr_slice) {
            if let Some(mut j) = JobEntry::from_json(obj) {
                j.is_farm = true;
                if j.machines.is_empty() {
                    if let JobWhere::Remote { host, .. } = &j.where_ {
                        j.machines.push(host.clone());
                    }
                }
                jobs.push(j);
            }
        }
    }

    Some(FarmStatusSnapshot {
        updated_at_ms,
        store_kind,
        machines,
        jobs,
    })
}

fn parse_farm_machine(obj: &str) -> Option<FarmMachine> {
    let name = extract_json_str(obj, "name")?;
    let local = extract_json_bool(obj, "local").unwrap_or(false);
    let connected = extract_json_bool(obj, "connected").unwrap_or(true);
    let state = extract_json_str(obj, "state").unwrap_or_else(|| "free".to_string());
    let reason = extract_json_str(obj, "reason").unwrap_or_default();
    let job_id = extract_json_str(obj, "job_id");
    let disk_free_gb = extract_json_f64(obj, "disk_free_gb").unwrap_or(0.0);
    let farm_dir_gb = extract_json_f64(obj, "farm_dir_gb").unwrap_or(0.0);
    let farm_cap_gb = extract_json_f64(obj, "farm_cap_gb").unwrap_or(0.0);
    let user_idle_s = extract_json_f64(obj, "user_idle_s").unwrap_or(0.0);
    let last_seen_s = extract_json_f64(obj, "last_seen_s").unwrap_or(0.0);
    let done_total = extract_json_u64(obj, "done_total").unwrap_or(0);
    let card = extract_json_object_slice(obj, "card").map(|c| FarmCard {
        name: extract_json_str(c, "name").unwrap_or_default(),
        driver: extract_json_str(c, "driver").unwrap_or_default(),
        vram_total_mb: extract_json_u64(c, "vram_total_mb").unwrap_or(0),
        vram_used_mb: extract_json_u64(c, "vram_used_mb").unwrap_or(0),
        vram_free_mb: extract_json_u64(c, "vram_free_mb").unwrap_or(0),
        gpu_util_pct: extract_json_u64(c, "gpu_util_pct").unwrap_or(0),
        temp_c: extract_json_u64(c, "temp_c").unwrap_or(0),
    });
    Some(FarmMachine {
        name,
        local,
        connected,
        state,
        reason,
        card,
        job_id,
        disk_free_gb,
        farm_dir_gb,
        farm_cap_gb,
        user_idle_s,
        last_seen_s,
        done_total,
    })
}

/// Outcome of requesting a job stop on [`JobBoard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopAction {
    /// Local job stop handle was signalled (and queued job marked cancelled).
    StoppedLocal(String),
    /// Remote farm job: caller should execute `rendom farm stop <id> --json`.
    ForwardFarm(String),
    /// No job with that id was found.
    NotFound,
}

/// Outcome of bumping a job to first-in-line on [`JobBoard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FirstAction {
    /// Local queued job priority was raised above all other queued jobs.
    BumpedLocal { id: String, priority: i32 },
    /// Remote farm job: caller should execute `rendom farm first <id> --json`.
    ForwardFarm(String),
    /// Job exists but is not queued (already running or finished).
    NotQueued(String),
    /// No job with that id was found.
    NotFound,
}

/// Snapshot of all running, queued, paused, and failed jobs for the Play window and agents.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardSnapshot {
    pub now_ms: u64,
    pub jobs: Vec<JobEntry>,
    pub machines: Vec<FarmMachine>,
    pub active_count: usize,
    pub local_active: usize,
    pub remote_active: usize,
    pub failed_count: usize,
    pub distinct_objects: Vec<String>,
    pub elapsed_seconds: u64,
    /// Quiet summary line for the bottom-left dock (e.g. `"Refining 3 objects · 40 s"`).
    pub summary_line: Option<String>,
    /// Quiet fault clause (`"1 failed"` while active, `"1 not updated · last good kept"` when idle).
    pub fault_line: Option<String>,
}

impl BoardSnapshot {
    pub fn is_healthy_idle(&self) -> bool {
        self.active_count == 0 && self.failed_count == 0
    }

    /// Serialize the full unified snapshot to JSON (embedded under `"jobs"` in `play state`).
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(512 + self.jobs.len() * 320);
        s.push('{');
        push_u64_field_first(&mut s, "active", self.active_count as u64);
        push_u64_field(&mut s, "local_active", self.local_active as u64);
        push_u64_field(&mut s, "remote_active", self.remote_active as u64);
        push_u64_field(&mut s, "failed", self.failed_count as u64);
        push_u64_field(&mut s, "elapsed_s", self.elapsed_seconds);
        push_opt_str_field(&mut s, "summary", self.summary_line.as_deref());
        push_opt_str_field(&mut s, "fault", self.fault_line.as_deref());
        s.push_str(",\"items\":[");
        for (idx, job) in self.jobs.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push_str(&job.to_json_at(self.now_ms));
        }
        s.push_str("],\"machines\":[");
        for (idx, m) in self.machines.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            push_machine_json(&mut s, m);
        }
        s.push_str("]}");
        s
    }
}

fn push_machine_json(s: &mut String, m: &FarmMachine) {
    s.push('{');
    push_str_field(s, "name", &m.name, true);
    push_bool_field(s, "local", m.local);
    push_bool_field(s, "connected", m.connected);
    push_str_field(s, "state", &m.state, false);
    push_str_field(s, "reason", &m.reason, false);
    push_opt_str_field(s, "job_id", m.job_id.as_deref());
    push_f64_field(s, "disk_free_gb", m.disk_free_gb);
    push_f64_field(s, "farm_dir_gb", m.farm_dir_gb);
    push_f64_field(s, "farm_cap_gb", m.farm_cap_gb);
    push_f64_field(s, "user_idle_s", m.user_idle_s);
    push_f64_field(s, "last_seen_s", m.last_seen_s);
    push_u64_field(s, "done_total", m.done_total);
    if let Some(c) = &m.card {
        s.push_str(",\"card\":{");
        push_str_field(s, "name", &c.name, true);
        push_str_field(s, "driver", &c.driver, false);
        push_u64_field(s, "vram_total_mb", c.vram_total_mb);
        push_u64_field(s, "vram_used_mb", c.vram_used_mb);
        push_u64_field(s, "vram_free_mb", c.vram_free_mb);
        push_u64_field(s, "gpu_util_pct", c.gpu_util_pct);
        push_u64_field(s, "temp_c", c.temp_c);
        s.push('}');
    } else {
        s.push_str(",\"card\":null");
    }
    s.push('}');
}

#[derive(Default)]
struct Inner {
    local: BTreeMap<String, JobEntry>,
    cancel_flags: BTreeMap<String, Arc<AtomicBool>>,
    external_dir: Option<PathBuf>,
    farm_status_path: Option<PathBuf>,
    next_priority: i32,
}

/// Thread-safe unified running-jobs board shared by local workers, the Play window, agents,
/// and the farm feed (`rendom.farm.status/1`).
#[derive(Clone, Default)]
pub struct JobBoard {
    inner: Arc<Mutex<Inner>>,
}

impl JobBoard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a board that also merges `.job.json` files from `external_dir`.
    pub fn with_external_dir(dir: PathBuf) -> Self {
        Self::with_sources(Some(dir), None)
    }

    /// Create a board merging local jobs + optional per-scene `.job.json` dir + optional
    /// `rendom.farm.status/1` atomic status file.
    pub fn with_sources(external_dir: Option<PathBuf>, farm_status_path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                local: BTreeMap::new(),
                cancel_flags: BTreeMap::new(),
                external_dir,
                farm_status_path,
                next_priority: 1,
            })),
        }
    }

    pub fn upsert(&self, mut entry: JobEntry) {
        entry.updated_at_ms = now_unix_ms();
        if let Ok(mut guard) = self.inner.lock() {
            if entry.priority >= guard.next_priority {
                guard.next_priority = entry.priority.saturating_add(1);
            }
            guard.local.insert(entry.id.clone(), entry);
        }
    }

    /// Register a cancellation flag for a local job so clicking Stop or running `--job-stop`
    /// cancels it immediately without blocking.
    pub fn register_cancel(&self, id: impl Into<String>, flag: Arc<AtomicBool>) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.cancel_flags.insert(id.into(), flag);
        }
    }

    pub fn update_progress(
        &self,
        id: &str,
        done: u64,
        total: u64,
        seconds_left: Option<f64>,
        detail: Option<String>,
    ) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.local.get_mut(id)
        {
            entry.done = done;
            entry.total = total;
            entry.seconds_left = seconds_left;
            if detail.is_some() {
                entry.detail = detail;
            }
            if matches!(entry.state, JobState::Queued) {
                entry.state = JobState::Running;
            }
            entry.updated_at_ms = now_unix_ms();
        }
    }

    pub fn set_state(&self, id: &str, state: JobState) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.local.get_mut(id)
        {
            if matches!(state, JobState::Done) && entry.total > 0 {
                entry.done = entry.total;
                entry.seconds_left = Some(0.0);
            }
            entry.state = state;
            entry.updated_at_ms = now_unix_ms();
        }
    }

    pub fn remove(&self, id: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.local.remove(id);
            guard.cancel_flags.remove(id);
        }
    }

    /// Clear any persisted fault entry for `object` (called once that object updates cleanly).
    pub fn clear_fault_for_object(&self, object: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.local.retain(|_, e| {
                !(e.state.is_failed() && e.object.as_deref() == Some(object))
            });
        }
    }

    /// Request stopping job `id`: signals local `AtomicBool` / cancels local queued job, or
    /// returns [`StopAction::ForwardFarm`] for remote farm jobs.
    pub fn request_stop(&self, id: &str) -> StopAction {
        let farm_path = {
            let Ok(mut guard) = self.inner.lock() else {
                return StopAction::NotFound;
            };
            if let Some(flag) = guard.cancel_flags.get(id) {
                flag.store(true, Ordering::Release);
            }
            if let Some(entry) = guard.local.get_mut(id) {
                if entry.is_farm {
                    return StopAction::ForwardFarm(id.to_string());
                }
                entry.state = JobState::Cancelled;
                entry.updated_at_ms = now_unix_ms();
                return StopAction::StoppedLocal(id.to_string());
            }
            guard.farm_status_path.clone()
        };
        if let Some(path) = farm_path
            && let Ok(text) = fs::read_to_string(path)
            && let Some(farm) = parse_farm_status_json(&text)
            && farm.jobs.iter().any(|j| j.id == id)
        {
            return StopAction::ForwardFarm(id.to_string());
        }
        StopAction::NotFound
    }

    /// Bump queued job `id` to the front of the queue (highest `priority`), or return
    /// [`FirstAction::ForwardFarm`] for remote farm jobs.
    pub fn bump_first(&self, id: &str) -> FirstAction {
        let farm_path = {
            let Ok(mut guard) = self.inner.lock() else {
                return FirstAction::NotFound;
            };
            if let Some(entry) = guard.local.get(id) {
                if entry.is_farm {
                    return FirstAction::ForwardFarm(id.to_string());
                }
                if !entry.state.is_queued() {
                    return FirstAction::NotQueued(id.to_string());
                }
                let prio = guard.next_priority;
                guard.next_priority = prio.saturating_add(1);
                if let Some(e) = guard.local.get_mut(id) {
                    e.priority = prio;
                    e.updated_at_ms = now_unix_ms();
                }
                return FirstAction::BumpedLocal {
                    id: id.to_string(),
                    priority: prio,
                };
            }
            guard.farm_status_path.clone()
        };
        if let Some(path) = farm_path
            && let Ok(text) = fs::read_to_string(path)
            && let Some(farm) = parse_farm_status_json(&text)
            && let Some(j) = farm.jobs.iter().find(|j| j.id == id)
        {
            return if j.state.is_queued() {
                FirstAction::ForwardFarm(id.to_string())
            } else {
                FirstAction::NotQueued(id.to_string())
            };
        }
        FirstAction::NotFound
    }

    /// Return local queued job ids ordered first-in-line (`priority DESC, started_at_ms ASC`).
    pub fn ordered_queued_ids(&self) -> Vec<String> {
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        let mut queued: Vec<&JobEntry> = guard
            .local
            .values()
            .filter(|e| e.state.is_queued())
            .collect();
        queued.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.started_at_ms.cmp(&b.started_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        queued.into_iter().map(|e| e.id.clone()).collect()
    }

    /// Produce a consistent merged snapshot of local + external `.job.json` + farm status jobs.
    pub fn snapshot(&self, now_ms: u64) -> BoardSnapshot {
        let (local_entries, ext_dir, farm_path) = match self.inner.lock() {
            Ok(guard) => (
                guard.local.values().cloned().collect::<Vec<_>>(),
                guard.external_dir.clone(),
                guard.farm_status_path.clone(),
            ),
            Err(_) => (Vec::new(), None, None),
        };

        let mut merged: BTreeMap<String, JobEntry> = BTreeMap::new();
        for e in local_entries {
            merged.insert(e.id.clone(), e);
        }
        if let Some(dir) = ext_dir
            && let Ok(entries) = fs::read_dir(&dir)
        {
            for item in entries.flatten() {
                let path = item.path();
                if path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".job.json"))
                    && let Ok(text) = fs::read_to_string(&path)
                    && let Some(job) = JobEntry::from_json(&text)
                {
                    // Clean up local .job.json files left behind by crashed processes or abandoned runs.
                    if job.where_.is_local() {
                        if let Some(pid) = job.pid {
                            if !crate::sys::is_process_alive(pid, job.pid_start_time) {
                                let _ = fs::remove_file(&path);
                                continue;
                            }
                        } else if job.state.is_active()
                            && job.updated_at_ms > 0
                            && now_ms.saturating_sub(job.updated_at_ms) > STALE_LOCAL_JOB_MS
                        {
                            let _ = fs::remove_file(&path);
                            continue;
                        }
                    }
                    merged.insert(job.id.clone(), job);
                }
            }
        }
        let mut machines = Vec::new();
        if let Some(path) = farm_path
            && let Ok(text) = fs::read_to_string(&path)
            && let Some(farm) = parse_farm_status_json(&text)
        {
            let farm_stale = farm.updated_at_ms > 0
                && now_ms.saturating_sub(farm.updated_at_ms) > STALE_FARM_STATUS_MS;
            machines = farm.machines;
            if farm_stale {
                for m in &mut machines {
                    if m.state == "busy" || m.state == "free" {
                        m.state = "no answer".to_string();
                    }
                }
            }
            for mut job in farm.jobs {
                let job_stale = farm_stale
                    || (job.updated_at_ms > 0
                        && now_ms.saturating_sub(job.updated_at_ms) > STALE_FARM_STATUS_MS);
                if job_stale && job.state.is_active() {
                    job.state = JobState::Failed {
                        message: "No answer from farm".to_string(),
                        last_good_kept: true,
                    };
                    job.seconds_left = None;
                }
                merged.insert(job.id.clone(), job);
            }
        }

        // Visible items: active + failed (sort running first, then queued by priority DESC, then failed).
        let mut jobs: Vec<JobEntry> = merged
            .into_values()
            .filter(|e| e.state.is_active() || e.state.is_failed())
            .collect();
        jobs.sort_by(|a, b| {
            let rank = |st: &JobState| match st {
                JobState::Running => 0u8,
                JobState::Queued => 1,
                JobState::Paused => 2,
                JobState::Failed { .. } => 3,
                JobState::Done | JobState::Cancelled => 4,
            };
            rank(&a.state)
                .cmp(&rank(&b.state))
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| a.started_at_ms.cmp(&b.started_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut active_count = 0usize;
        let mut running_count = 0usize;
        let mut queued_count = 0usize;
        let mut local_active = 0usize;
        let mut remote_active = 0usize;
        let mut failed_count = 0usize;
        let mut earliest_active_start: Option<u64> = None;
        let mut all_refinement = true;
        let mut all_have_object = true;
        let mut objects: BTreeSet<String> = BTreeSet::new();
        let mut failed_entries: Vec<&JobEntry> = Vec::new();

        for job in &jobs {
            if job.state.is_active() {
                active_count += 1;
                if matches!(job.state, JobState::Running) {
                    running_count += 1;
                } else if matches!(job.state, JobState::Queued) {
                    queued_count += 1;
                }
                if job.where_.is_local() {
                    local_active += 1;
                } else {
                    remote_active += 1;
                }
                earliest_active_start = Some(match earliest_active_start {
                    Some(prev) => prev.min(job.started_at_ms),
                    None => job.started_at_ms,
                });
                if !job.kind.is_refinement() {
                    all_refinement = false;
                }
                match &job.object {
                    Some(obj) if !obj.is_empty() => {
                        objects.insert(obj.clone());
                    }
                    _ => all_have_object = false,
                }
            } else if job.state.is_failed() {
                failed_count += 1;
                failed_entries.push(job);
            }
        }

        let elapsed_seconds = earliest_active_start
            .map(|start| now_ms.saturating_sub(start) / 1000)
            .unwrap_or(0);

        let distinct_objects: Vec<String> = objects.into_iter().collect();

        // Quiet summary line for the bottom-left dock:
        // - Keep running and queued counts distinct (`2 running · 1 queued · 40 s`).
        // - Only say `Refining N objects · Xs` when all active items are running object refinements.
        // - Elapsed seconds (never ETA) on the quiet line.
        let summary_line = if active_count == 0 {
            None
        } else if queued_count == 0 && running_count == active_count && all_have_object && !distinct_objects.is_empty() {
            let verb = if all_refinement { "Refining" } else { "Updating" };
            let n = distinct_objects.len();
            let noun = if n == 1 { "object" } else { "objects" };
            Some(format!("{verb} {n} {noun} · {elapsed_seconds} s"))
        } else if running_count > 0 && queued_count > 0 {
            Some(format!(
                "{running_count} running · {queued_count} queued · {elapsed_seconds} s"
            ))
        } else if running_count > 0 {
            Some(format!("{running_count} running · {elapsed_seconds} s"))
        } else if queued_count > 0 {
            Some(format!("{queued_count} queued · {elapsed_seconds} s"))
        } else {
            let noun = if active_count == 1 { "job" } else { "jobs" };
            Some(format!("{active_count} {noun} · {elapsed_seconds} s"))
        };

        // Quiet fault line for the bottom-left dock:
        let fault_line = if failed_count == 0 {
            None
        } else if active_count > 0 {
            Some(format!("{failed_count} failed"))
        } else {
            let any_kept = failed_entries.iter().any(|e| {
                matches!(
                    e.state,
                    JobState::Failed {
                        last_good_kept: true,
                        ..
                    }
                )
            });
            if any_kept {
                Some(format!("{failed_count} not updated · last good kept"))
            } else if failed_count == 1 {
                let name = failed_entries[0]
                    .object
                    .as_deref()
                    .unwrap_or(&failed_entries[0].what);
                Some(format!("{name} unavailable"))
            } else {
                Some(format!("{failed_count} unavailable"))
            }
        };

        BoardSnapshot {
            now_ms,
            jobs,
            machines,
            active_count,
            local_active,
            remote_active,
            failed_count,
            distinct_objects,
            elapsed_seconds,
            summary_line,
            fault_line,
        }
    }
}

/// Atomically publish a single external job entry into `dir/<sanitized_id>.job.json` using
/// `rendom_files::replace` so readers never see half-written JSON. Stamps the current OS PID
/// and process creation time on local entries so dead/crashed jobs are cleaned up automatically.
pub fn write_external_job_file(dir: &Path, entry: &JobEntry) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let mut stamped = entry.clone();
    if stamped.where_.is_local() && stamped.pid.is_none() {
        stamped.pid = Some(std::process::id());
        stamped.pid_start_time = crate::sys::current_process_start_time();
    }
    let safe = sanitize_id(&stamped.id);
    let target = dir.join(format!("{safe}.job.json"));
    let tmp = dir.join(format!("{safe}.job.tmp.{}", std::process::id()));
    let mut bytes = stamped.to_json().into_bytes();
    bytes.push(b'\n');
    fs::write(&tmp, &bytes)?;
    rendom_files::replace(&tmp, &target)?;
    Ok(target)
}

/// Remove a published external job file when a remote/external worker finishes cleanly.
pub fn remove_external_job_file(dir: &Path, id: &str) {
    let safe = sanitize_id(id);
    let _ = fs::remove_file(dir.join(format!("{safe}.job.json")));
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ── Minimal zero-dependency JSON emit/parse helpers ──────────────────────────────────────────────

fn push_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_str_field(out: &mut String, key: &str, val: &str, first: bool) {
    if !first {
        out.push(',');
    }
    push_escaped(out, key);
    out.push(':');
    push_escaped(out, val);
}

fn push_opt_str_field(out: &mut String, key: &str, val: Option<&str>) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    match val {
        Some(v) => push_escaped(out, v),
        None => out.push_str("null"),
    }
}

fn push_str_array_field(out: &mut String, key: &str, vals: &[String]) {
    out.push(',');
    push_escaped(out, key);
    out.push_str(":[");
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped(out, v);
    }
    out.push(']');
}

fn push_u64_field_first(out: &mut String, key: &str, val: u64) {
    push_escaped(out, key);
    out.push(':');
    out.push_str(&val.to_string());
}

fn push_u64_field(out: &mut String, key: &str, val: u64) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    out.push_str(&val.to_string());
}

fn push_i32_field(out: &mut String, key: &str, val: i32) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    out.push_str(&val.to_string());
}

fn push_bool_field(out: &mut String, key: &str, val: bool) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    out.push_str(if val { "true" } else { "false" });
}

fn push_f64_field(out: &mut String, key: &str, val: f64) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    if val.is_finite() {
        out.push_str(&format!("{val:.4}"));
    } else {
        out.push_str("0");
    }
}

fn push_opt_f64_field(out: &mut String, key: &str, val: Option<f64>) {
    out.push(',');
    push_escaped(out, key);
    out.push(':');
    match val {
        Some(v) if v.is_finite() => out.push_str(&format!("{v:.3}")),
        _ => out.push_str("null"),
    }
}

/// Find the byte offset of the value for a top-level key inside a JSON object string.
fn find_json_value_start(text: &str, key: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' if depth == 1 => {
                let (decoded, end_quote) = read_json_string(text, i)?;
                let mut j = end_quote + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if decoded == key {
                        return Some(j);
                    }
                }
                i = end_quote + 1;
            }
            b'"' => {
                in_str = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn read_json_string(text: &str, quote_start: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(quote_start) != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = quote_start + 1;
    let mut escape = false;
    while i < bytes.len() {
        let ch = text[i..].chars().next()?;
        let len = ch.len_utf8();
        if escape {
            match ch {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex = text.get(i + 1..i + 5)?;
                    if let Ok(code) = u32::from_str_radix(hex, 16)
                        && let Some(c) = char::from_u32(code)
                    {
                        out.push(c);
                    }
                    i += 4;
                }
                other => out.push(other),
            }
            escape = false;
            i += len;
        } else if ch == '\\' {
            escape = true;
            i += 1;
        } else if ch == '"' {
            return Some((out, i));
        } else {
            out.push(ch);
            i += len;
        }
    }
    None
}

fn extract_json_str(text: &str, key: &str) -> Option<String> {
    let start = find_json_value_start(text, key)?;
    let rest = &text[start..];
    if rest.starts_with("null") {
        return None;
    }
    read_json_string(text, start).map(|(s, _)| s)
}

fn extract_json_u64(text: &str, key: &str) -> Option<u64> {
    let start = find_json_value_start(text, key)?;
    let rest = &text[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn extract_json_i32(text: &str, key: &str) -> Option<i32> {
    let start = find_json_value_start(text, key)?;
    let rest = &text[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '-'))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn extract_json_f64(text: &str, key: &str) -> Option<f64> {
    let start = find_json_value_start(text, key)?;
    let rest = &text[start..];
    if rest.starts_with("null") {
        return None;
    }
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn extract_json_bool(text: &str, key: &str) -> Option<bool> {
    let start = find_json_value_start(text, key)?;
    let rest = &text[start..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_bracketed_slice(text: &str, start: usize, open: u8, close: u8) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&open) {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (offset, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(&text[start..=start + offset]);
            }
        }
    }
    None
}

fn extract_json_array_slice<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let start = find_json_value_start(text, key)?;
    extract_bracketed_slice(text, start, b'[', b']')
}

fn extract_json_object_slice<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let start = find_json_value_start(text, key)?;
    extract_bracketed_slice(text, start, b'{', b'}')
}

fn extract_json_str_array(text: &str, key: &str) -> Vec<String> {
    let Some(arr) = extract_json_array_slice(text, key) else {
        return Vec::new();
    };
    let bytes = arr.as_bytes();
    let mut out = Vec::new();
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'"'
            && let Some((s, end_q)) = read_json_string(arr, i)
        {
            out.push(s);
            i = end_q + 1;
        } else {
            i += 1;
        }
    }
    out
}

fn split_top_level_objects(array_slice: &str) -> Vec<&str> {
    let bytes = array_slice.as_bytes();
    let mut out = Vec::new();
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(obj) = extract_bracketed_slice(array_slice, i, b'{', b'}') {
                out.push(obj);
                i += obj.len();
                continue;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_merges_local_external_and_farm_status_and_handles_stop_and_first() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-job-board-unified-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let jobs_dir = dir.join("jobs");
        fs::create_dir_all(&jobs_dir).unwrap();
        let farm_file = dir.join("status.json");

        // Write a `rendom.farm.status/1` status file.
        let farm_json = r#"{
            "schema": "rendom.farm.status/1",
            "updated_at_ms": 1700000040000,
            "store_kind": "dir",
            "machines": [
                {
                    "name": "second-pc",
                    "local": false,
                    "connected": true,
                    "state": "busy",
                    "reason": "",
                    "card": {"name": "GPU-0", "driver": "560.94", "vram_total_mb": 24564, "vram_used_mb": 8100, "vram_free_mb": 16464, "gpu_util_pct": 94, "temp_c": 67},
                    "job_id": "farm-job-1",
                    "disk_free_gb": 420.5,
                    "farm_dir_gb": 12.2,
                    "farm_cap_gb": 100.0,
                    "user_idle_s": 300.0,
                    "last_seen_s": 0.4,
                    "done_total": 128
                }
            ],
            "jobs": [
                {
                    "id": "farm-job-1",
                    "kind": "farm_render",
                    "by": "anna",
                    "what": "shot_01",
                    "object": null,
                    "scene": "scene.json",
                    "quality": "film",
                    "command": "render film --range 0f..48f",
                    "state": "running",
                    "machines": ["second-pc"],
                    "done": 12,
                    "total": 48,
                    "frames_done": 12,
                    "frames_total": 48,
                    "rate_fps": 0.5,
                    "seconds_left": 72.0,
                    "priority": 0,
                    "last_good_kept": true,
                    "started_at_ms": 1700000000000,
                    "updated_at_ms": 1700000040000,
                    "error": null
                }
            ]
        }"#;
        fs::write(&farm_file, farm_json).unwrap();

        let board = JobBoard::with_sources(Some(jobs_dir.clone()), Some(farm_file.clone()));
        let t0 = 1_700_000_000_000u64;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut j1 = JobEntry::new_local(
            "form:pillar:full",
            "pillar",
            Some("pillar".into()),
            JobKind::FormBake,
            JobStage::Full,
            100,
        );
        j1.state = JobState::Running;
        j1.done = 35;
        j1.started_at_ms = t0;
        board.upsert(j1);
        board.register_cancel("form:pillar:full", cancel_flag.clone());

        let mut j2 = JobEntry::new_local(
            "sim:cape:full",
            "cape",
            Some("cape".into()),
            JobKind::Simulation,
            JobStage::Full,
            24,
        );
        j2.state = JobState::Queued;
        j2.started_at_ms = t0 + 500;
        board.upsert(j2);

        let mut j3 = JobEntry::new_local(
            "form:statue:full",
            "statue",
            Some("statue".into()),
            JobKind::FormBake,
            JobStage::Full,
            40,
        );
        j3.state = JobState::Queued;
        j3.started_at_ms = t0 + 1000;
        board.upsert(j3);

        // First-in-line: bump j3 ahead of j2!
        assert_eq!(board.ordered_queued_ids(), vec!["sim:cape:full", "form:statue:full"]);
        let bumped = board.bump_first("form:statue:full");
        assert!(matches!(bumped, FirstAction::BumpedLocal { .. }));
        assert_eq!(board.ordered_queued_ids(), vec!["form:statue:full", "sim:cape:full"]);

        let snap = board.snapshot(t0 + 40_000);
        assert_eq!(snap.active_count, 4);
        assert_eq!(snap.local_active, 3);
        assert_eq!(snap.remote_active, 1);
        assert_eq!(snap.machines.len(), 1);
        assert_eq!(snap.machines[0].name, "second-pc");
        assert_eq!(
            snap.summary_line.as_deref(),
            Some("2 running · 2 queued · 40 s")
        );
        let json_text = snap.to_json();
        assert!(json_text.contains("\"by\":\"anna\""));
        assert!(json_text.contains("\"second-pc\""));

        // Stop local job -> signals AtomicBool; stop farm job -> ForwardFarm!
        assert_eq!(
            board.request_stop("form:pillar:full"),
            StopAction::StoppedLocal("form:pillar:full".into())
        );
        assert!(cancel_flag.load(Ordering::Acquire));
        assert_eq!(
            board.request_stop("farm-job-1"),
            StopAction::ForwardFarm("farm-job-1".into())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fault_lines_and_json_round_trips() {
        let board = JobBoard::new();
        let t0 = 1_700_000_000_000u64;

        let mut j = JobEntry::new_local(
            "form:pillar:full",
            "pillar",
            Some("pillar".into()),
            JobKind::FormBake,
            JobStage::Full,
            10,
        );
        j.state = JobState::Running;
        j.started_at_ms = t0;
        board.upsert(j);

        let s1 = board.snapshot(t0 + 12_000);
        assert_eq!(s1.summary_line.as_deref(), Some("Refining 1 object · 12 s"));
        assert!(s1.fault_line.is_none());

        board.set_state(
            "form:pillar:full",
            JobState::Failed {
                message: "SDF \"overflow\"".into(),
                last_good_kept: true,
            },
        );
        let s2 = board.snapshot(t0 + 15_000);
        assert!(s2.summary_line.is_none());
        assert_eq!(
            s2.fault_line.as_deref(),
            Some("1 not updated · last good kept")
        );

        let entry = &s2.jobs[0];
        let decoded = JobEntry::from_json(&entry.to_json_at(t0 + 15_000)).unwrap();
        assert_eq!(decoded.id, entry.id);
        assert_eq!(decoded.state, entry.state);

        board.clear_fault_for_object("pillar");
        assert!(board.snapshot(t0 + 16_000).is_healthy_idle());
    }

    #[test]
    fn stale_farm_status_reports_no_answer_and_half_written_json_is_ignored() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-job-board-stale-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let jobs_dir = dir.join("jobs");
        fs::create_dir_all(&jobs_dir).unwrap();
        let farm_file = dir.join("status.json");

        // 1. Half-written / truncated JSON must return None and never panic or pollute the board.
        fs::write(&farm_file, "{\"schema\":\"rendom.farm.status/1\",\"jobs\":[{\"id\":\"x").unwrap();
        fs::write(jobs_dir.join("broken.job.json"), "{\"schema\":\"rendom.job/1\",\"id\":\"b").unwrap();
        let board = JobBoard::with_sources(Some(jobs_dir.clone()), Some(farm_file.clone()));
        assert!(board.snapshot(1_700_000_050_000).is_healthy_idle());

        // 2. Farm status older than STALE_FARM_STATUS_MS must NOT show as "running" — marks "No answer".
        let stale_t = 1_700_000_000_000u64;
        fs::write(
            &farm_file,
            format!(
                r#"{{"schema":"rendom.farm.status/1","updated_at_ms":{stale_t},"store_kind":"dir","machines":[{{"name":"second-pc","local":false,"connected":true,"state":"busy","reason":"","card":null,"job_id":"f1","disk_free_gb":100,"farm_dir_gb":1,"farm_cap_gb":50,"user_idle_s":10,"last_seen_s":1,"done_total":2}}],"jobs":[{{"id":"f1","kind":"farm_render","by":"anna","what":"shot1","object":null,"scene":"a.scene.json","quality":"film","command":"render","state":"running","machines":["second-pc"],"done":3,"total":20,"frames_done":3,"frames_total":20,"rate_fps":1.0,"seconds_left":17.0,"priority":0,"last_good_kept":true,"started_at_ms":{stale_t},"updated_at_ms":{stale_t},"error":null}}]}}"#
            ),
        )
        .unwrap();
        let snap = board.snapshot(stale_t + 3_600_000); // 1 hour later!
        assert_eq!(snap.active_count, 0, "stale farm job must NOT appear as running");
        assert_eq!(snap.failed_count, 1);
        assert_eq!(snap.machines[0].state, "no answer");
        assert!(matches!(
            &snap.jobs[0].state,
            JobState::Failed { message, last_good_kept: true } if message.contains("No answer")
        ));

        // 3. Crashed local .job.json with a dead PID is automatically removed from disk.
        let dead_file = jobs_dir.join("crashed_bake.job.json");
        fs::write(
            &dead_file,
            format!(
                r#"{{"schema":"rendom.job/1","id":"bake:dead","what":"pillar","object":"pillar","kind":"form_bake","stage":"full","where":"local","local":true,"is_farm":false,"machines":[],"by":"owner","state":"running","done":2,"total":10,"priority":0,"started_at_ms":{stale_t},"updated_at_ms":{stale_t},"pid":99999999,"pid_start_time":12345}}"#
            ),
        )
        .unwrap();
        let snap2 = board.snapshot(stale_t + 1_000);
        assert!(
            !snap2.jobs.iter().any(|j| j.id == "bake:dead"),
            "dead-PID local job must be discarded"
        );
        assert!(!dead_file.exists(), "dead-PID .job.json must be cleaned up from disk");

        let _ = fs::remove_dir_all(&dir);
    }
}
