//! Shared wire and config types for `rendom farm`.
//!
//! Aligned byte-for-byte with `rendom.farm.status/1` so the CLI, remote nodes,
//! and the play window read and write one exact status and job format.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const STATUS_SCHEMA: &str = "rendom.farm.status/1";
pub const DEFAULT_PREFIX: &str = "rendom-farm/";

/// Pluggable farm transport configuration (loaded from flags, env, or an external config file).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreConfig {
    /// `"dir"` (shared folder, default) or `"s3"` (S3-compatible object store).
    pub kind: String,
    /// Shared folder path when `kind == "dir"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<String>,
    /// Object store HTTP endpoint (e.g. `http://host:9000`) when `kind == "s3"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Bucket name when `kind == "s3"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bucket: Option<String>,
    /// Key prefix inside the bucket (trailing `/` normalized automatically).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    /// Region name for SigV4 (default `"us-east-1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Direct access key (prefer env vars or `access_key_cmd` over putting keys in files).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_key: Option<String>,
    /// Direct secret key (prefer env vars or `secret_key_cmd` over putting keys in files).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_key: Option<String>,
    /// Optional command run once before reading credentials (e.g. to sync a local secret vault).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_cmd: Option<Vec<String>>,
    /// Optional command whose stdout provides the S3 access key (never logged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_key_cmd: Option<Vec<String>>,
    /// Optional command whose stdout provides the S3 secret key (never logged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_key_cmd: Option<Vec<String>>,
}

impl StoreConfig {
    pub fn dir_store(path: impl Into<String>) -> Self {
        Self {
            kind: "dir".into(),
            dir: Some(path.into()),
            endpoint: None,
            bucket: None,
            prefix: None,
            region: None,
            access_key: None,
            secret_key: None,
            sync_cmd: None,
            access_key_cmd: None,
            secret_key_cmd: None,
        }
    }

    pub fn normalized_prefix(&self) -> String {
        let raw = self.prefix.as_deref().unwrap_or(DEFAULT_PREFIX).trim_start_matches('/');
        if raw.is_empty() {
            String::new()
        } else if raw.ends_with('/') {
            raw.to_owned()
        } else {
            format!("{raw}/")
        }
    }
}

/// GPU telemetry for one machine.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CardInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub driver: String,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub vram_used_mb: u64,
    #[serde(default)]
    pub vram_free_mb: u64,
    #[serde(default)]
    pub gpu_util_pct: u32,
    #[serde(default)]
    pub temp_c: u32,
}

/// One machine's live status inside `rendom.farm.status/1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineStatus {
    pub name: String,
    pub local: bool,
    pub connected: bool,
    /// `"free" | "busy" | "paused" | "offline"`
    pub state: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub card: CardInfo,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub disk_free_gb: Option<f64>,
    #[serde(default)]
    pub farm_dir_gb: Option<f64>,
    #[serde(default)]
    pub farm_cap_gb: Option<f64>,
    #[serde(default)]
    pub user_idle_s: Option<f64>,
    #[serde(default)]
    pub last_seen_s: Option<f64>,
    #[serde(default)]
    pub exes_cached: Vec<String>,
    #[serde(default)]
    pub done_total: u64,
}

/// Unified job record shared with the play-window job board (`rendom.farm.status/1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub kind: String,
    #[serde(default = "default_by")]
    pub by: String,
    #[serde(default)]
    pub what: String,
    #[serde(default)]
    pub object: Option<String>,
    #[serde(default)]
    pub scene: String,
    #[serde(default)]
    pub quality: String,
    #[serde(default)]
    pub command: String,
    /// `"queued" | "running" | "paused" | "done" | "cancelled" | "failed"`
    pub state: String,
    #[serde(default)]
    pub machines: Vec<String>,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub frames_done: u64,
    #[serde(default)]
    pub frames_total: u64,
    #[serde(default)]
    pub rate_fps: Option<f64>,
    #[serde(default)]
    pub seconds_left: Option<f64>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub last_good_kept: bool,
    #[serde(default)]
    pub started_at_ms: u64,
    #[serde(default)]
    pub updated_at_ms: u64,
    #[serde(default)]
    pub stage_s: Option<f64>,
    #[serde(default)]
    pub render_s: Option<f64>,
    #[serde(default)]
    pub fetch_s: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
}

fn default_by() -> String {
    "owner".into()
}

fn default_true() -> bool {
    true
}

/// Top-level `rendom.farm.status/1` snapshot (stdout of `status --json` and atomic `status.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FarmStatus {
    pub schema: String,
    pub updated_at_ms: u64,
    pub store_kind: String,
    pub machines: Vec<MachineStatus>,
    pub jobs: Vec<JobRecord>,
}

/// Node heartbeat written to `state/<machine>.json` in the farm store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHeartbeat {
    pub name: String,
    /// Epoch seconds (0.0 when cleanly ended).
    pub time: f64,
    /// `"free" | "busy" | "paused" | "ended"`
    pub state: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub job: String,
    #[serde(default)]
    pub done: u64,
    /// Compact 3-tuple `[free_mb, util_pct, temp_c]` for lightweight readers.
    #[serde(default)]
    pub card: [u64; 3],
    #[serde(default)]
    pub card_detail: CardInfo,
    #[serde(default)]
    pub job_detail: Option<JobRecord>,
    #[serde(default)]
    pub disk_free_gb: f64,
    #[serde(default)]
    pub farm_dir_gb: f64,
    #[serde(default)]
    pub farm_cap_gb: f64,
    #[serde(default)]
    pub user_idle_s: Option<f64>,
    #[serde(default)]
    pub exes_cached: Vec<String>,
    #[serde(default)]
    pub self_exe_sha256: String,
    #[serde(default)]
    pub warm: bool,
}

/// Job slip placed under `jobs/<machine>/<key>.json` in the farm store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSlip {
    pub job_id: String,
    /// Parent job id when part of a `split` range (lets UI group blocks into one job).
    #[serde(default)]
    pub parent_id: Option<String>,
    pub exe_sha256: String,
    #[serde(default)]
    pub tools_sha256: Option<String>,
    /// Allowlisted `rendom` CLI arguments after the program name.
    pub args: Vec<String>,
    /// Relative posix asset path -> SHA-256 hex in `files/<sha256>`.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// Allowlisted environment variables (protected cache/tool/temp keys are refused).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Relative scene path inside `files` (enables warm in-process session reuse).
    #[serde(default)]
    pub scene: Option<String>,
    /// Relative time/clock path inside `files`.
    #[serde(default)]
    pub time: Option<String>,
    /// Quality name for warm in-process render/frame jobs.
    #[serde(default)]
    pub quality: Option<String>,
    /// Optional sample override for warm jobs.
    #[serde(default)]
    pub samples: Option<u32>,
    /// Optional explicit frame numbers for warm in-process execution.
    #[serde(default)]
    pub frames: Vec<u32>,
    /// Whether static-camera light memory is enabled (default true).
    #[serde(default = "default_true")]
    pub memory: bool,
    #[serde(default = "default_timeout")]
    pub timeout_s: u64,
    #[serde(default = "default_wait_idle")]
    pub wait_idle_s: u64,
    #[serde(default = "default_min_vram")]
    pub min_vram_mb: u64,
    #[serde(default)]
    pub frames_total: u64,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_by")]
    pub by: String,
    #[serde(default)]
    pub what: String,
    #[serde(default)]
    pub scene_label: String,
    #[serde(default)]
    pub command_label: String,
    #[serde(default)]
    pub submitted_at: f64,
}

fn default_timeout() -> u64 {
    900
}
fn default_wait_idle() -> u64 {
    300
}
fn default_min_vram() -> u64 {
    2500
}

/// One output file produced by a job and uploaded to `out/<job_id>/<rel>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputFileEntry {
    pub rel: String,
    pub key: String,
    pub size: u64,
    pub sha256: String,
}

/// Final completion manifest written to `done/<job_id>.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoneManifest {
    pub job_id: String,
    pub machine: String,
    /// `"done" | "failed" | "cancelled" | "paused" | "timeout"`
    pub status: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub exit_code: i32,
    #[serde(default)]
    pub wall_s: f64,
    #[serde(default)]
    pub gpu_ms: f64,
    #[serde(default)]
    pub upload_s: f64,
    #[serde(default)]
    pub warm_reused: bool,
    #[serde(default)]
    pub new_files: usize,
    #[serde(default)]
    pub files: Vec<OutputFileEntry>,
    #[serde(default)]
    pub stdout_tail: String,
    #[serde(default)]
    pub stderr_tail: String,
}

/// Locally pinned program and tools allowlist persisted at `<farm_root>/allowed.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AllowedRegistry {
    #[serde(default)]
    pub exes: Vec<AllowedEntry>,
    #[serde(default)]
    pub tools: Vec<AllowedEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllowedEntry {
    pub sha256: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub added_at_ms: u64,
}

/// Shutdown control notice written to `control/shutdown.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShutdownNotice {
    pub action: String,
    pub targets: Vec<String>,
    pub remove_folders: bool,
    pub time: f64,
}

pub fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
