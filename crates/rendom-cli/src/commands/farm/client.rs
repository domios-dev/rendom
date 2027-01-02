//! Client commands for `rendom farm`: status, allow, start, watch, run, split, stop, first, clean.
//!
//! Coordinates warm peer nodes and a warm local renderer through any `FarmStore`
//! (shared folder by default, or S3-compatible store from external config/environment).
//! Publishes atomic `rendom.farm.status/1` snapshots for live UI readers.

use super::bundle::{SceneBundle, collect_scene_bundle};
use super::guard::{
    add_allowed_digest, is_valid_id, is_valid_node_name, is_valid_sha256, load_allowed, query_gpu,
    remove_allowed_digest,
};
use super::store::{FarmStore, open_store, sha256_file_hex};
use super::types::{
    DoneManifest, FarmStatus, JobRecord, JobSlip, MachineStatus, NodeHeartbeat, OutputFileEntry,
    STATUS_SCHEMA, ShutdownNotice, StoreConfig, now_ms, now_secs,
};
use super::warm::{WarmEngine, format_ext_for_quality, run_warm_chain};
use crate::commands::{load_time, log, parse_frame_filename, parse_range, shown, total_frames};
use rendom_core::{Digest, Error, Failure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const HEARTBEAT_FRESH_S: f64 = 60.0;
const DEFAULT_STORE_DIR: &str = "farm_store";

/// Local machine display label (from environment hostname, falling back to `"local"`).
pub fn local_machine_name() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local".into())
}

/// Default atomic status file path for live play-window readers.
pub fn status_file_path() -> PathBuf {
    if let Ok(p) = std::env::var("RENDOM_FARM_STATUS")
        && !p.trim().is_empty()
    {
        return PathBuf::from(p);
    }
    #[cfg(windows)]
    {
        if let Ok(base) = std::env::var("LOCALAPPDATA")
            && !base.trim().is_empty()
        {
            return PathBuf::from(base)
                .join("rendom")
                .join("farm")
                .join("status.json");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg)
            .join("rendom")
            .join("farm")
            .join("status.json");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("rendom")
            .join("farm")
            .join("status.json");
    }
    PathBuf::from(DEFAULT_STORE_DIR).join("status.json")
}

/// Atomically write `rendom.farm.status/1` to disk so UI readers never see a torn file.
pub fn write_atomic_status(status: &FarmStatus) {
    let dst = status_file_path();
    let Some(parent) = dst.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let Ok(bytes) = serde_json::to_vec_pretty(status) else {
        return;
    };
    let tmp = parent.join(format!(".status.{}.{}.tmp", std::process::id(), now_ms()));
    if fs::write(&tmp, &bytes).is_ok() {
        let _ = rendom_files::replace(&tmp, &dst);
        let _ = fs::remove_file(&tmp);
    }
}

/// Resolve transport configuration from CLI flags, environment, or default shared folder.
pub fn resolve_store_config(
    store_flag: Option<&str>,
    config_flag: Option<&Path>,
) -> Result<StoreConfig, Error> {
    if let Some(cfg_path) = config_flag {
        return load_config_file(cfg_path);
    }
    if let Some(spec) = store_flag {
        return parse_store_spec(spec);
    }
    if let Ok(cfg_env) = std::env::var("RENDOM_FARM_CONFIG")
        && !cfg_env.trim().is_empty()
    {
        return load_config_file(Path::new(cfg_env.trim()));
    }
    if let Ok(store_env) = std::env::var("RENDOM_FARM_STORE")
        && !store_env.trim().is_empty()
    {
        return parse_store_spec(store_env.trim());
    }
    Ok(StoreConfig::dir_store(DEFAULT_STORE_DIR))
}

fn load_config_file(path: &Path) -> Result<StoreConfig, Error> {
    let raw = fs::read_to_string(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "farm.no_config",
            format!("cannot read farm config {}: {e}", shown(path)),
            "pass a valid --config FILE or --store DIR",
        )
    })?;
    serde_json::from_str::<StoreConfig>(raw.trim_start_matches('\u{feff}')).map_err(|e| {
        Error::new(
            Failure::Refused,
            "farm.bad_config",
            format!("invalid farm config {}: {e}", shown(path)),
            "write valid JSON with kind \"dir\" or \"s3\"",
        )
    })
}

fn parse_store_spec(spec: &str) -> Result<StoreConfig, Error> {
    if let Some(rest) = spec.strip_prefix("s3://") {
        let (bucket, prefix) = match rest.split_once('/') {
            Some((b, p)) => (b.to_owned(), Some(p.to_owned())),
            None => (rest.to_owned(), None),
        };
        if bucket.is_empty() {
            return Err(Error::new(
                Failure::Usage,
                "farm.bad_store",
                format!("missing bucket in s3 spec \"{spec}\""),
                "use s3://<bucket>/<prefix> with RENDOM_FARM_ENDPOINT and credentials in env",
            ));
        }
        return Ok(StoreConfig {
            kind: "s3".into(),
            dir: None,
            endpoint: std::env::var("RENDOM_FARM_ENDPOINT").ok(),
            bucket: Some(bucket),
            prefix,
            region: std::env::var("RENDOM_FARM_REGION").ok(),
            access_key: std::env::var("RENDOM_FARM_ACCESS_KEY").ok(),
            secret_key: std::env::var("RENDOM_FARM_SECRET_KEY").ok(),
            sync_cmd: None,
            access_key_cmd: None,
            secret_key_cmd: None,
        });
    }
    Ok(StoreConfig::dir_store(spec))
}

pub fn open_configured_store(
    store_flag: Option<&str>,
    config_flag: Option<&Path>,
) -> Result<Arc<dyn FarmStore>, Error> {
    let cfg = resolve_store_config(store_flag, config_flag)?;
    Ok(Arc::from(open_store(&cfg)?))
}

fn new_job_id(prefix: &str) -> String {
    let seed = format!(
        "{}-{}-{}-{}",
        prefix,
        now_ms(),
        std::process::id(),
        std::time::Instant::now().elapsed().as_nanos()
    );
    let h = Digest::of(seed.as_bytes()).to_string();
    format!("{prefix}_{}", &h[..12])
}

// ============================================================================
// status
// ============================================================================

pub fn build_status(store: &dyn FarmStore) -> Result<FarmStatus, Error> {
    let now = now_secs();
    let mut machines = Vec::new();

    // Local machine entry first
    let local_card = query_gpu();
    let local_busy = local_card.gpu_util_pct >= 25;
    machines.push(MachineStatus {
        name: local_machine_name(),
        local: true,
        connected: true,
        state: if local_busy { "busy".into() } else { "free".into() },
        reason: String::new(),
        card: local_card,
        job_id: None,
        disk_free_gb: None,
        farm_dir_gb: None,
        farm_cap_gb: None,
        user_idle_s: None,
        last_seen_s: Some(0.0),
        exes_cached: Vec::new(),
        done_total: 0,
    });

    // Remote peers from `state/*.json`
    let mut active_jobs: BTreeMap<String, JobRecord> = BTreeMap::new();
    for obj in store.list_prefix("state/")? {
        if !obj.key.ends_with(".json") {
            continue;
        }
        let Ok(Some(bytes)) = store.get_bytes(&obj.key) else {
            continue;
        };
        let Ok(hb) = serde_json::from_slice::<NodeHeartbeat>(&bytes) else {
            continue;
        };
        let age = if hb.time > 0.0 {
            ((now - hb.time).max(0.0) * 10.0).round() / 10.0
        } else {
            9999.0
        };
        let connected = hb.time > 0.0 && age <= HEARTBEAT_FRESH_S && hb.state != "ended";
        let st = if connected {
            hb.state.clone()
        } else {
            "offline".into()
        };
        if connected && let Some(jd) = hb.job_detail.clone() {
            active_jobs.insert(jd.id.clone(), jd);
        }
        machines.push(MachineStatus {
            name: hb.name,
            local: false,
            connected,
            state: st,
            reason: hb.reason,
            card: hb.card_detail,
            job_id: if hb.job.is_empty() { None } else { Some(hb.job) },
            disk_free_gb: Some(hb.disk_free_gb),
            farm_dir_gb: Some(hb.farm_dir_gb),
            farm_cap_gb: Some(hb.farm_cap_gb),
            user_idle_s: hb.user_idle_s,
            last_seen_s: Some(age),
            exes_cached: hb.exes_cached,
            done_total: hb.done,
        });
    }

    // Active progress snapshots (including split jobs)
    for obj in store.list_prefix("progress/")? {
        if !obj.key.ends_with(".json") {
            continue;
        }
        if let Ok(Some(bytes)) = store.get_bytes(&obj.key)
            && let Ok(rec) = serde_json::from_slice::<JobRecord>(&bytes)
        {
            // Keep fresh entries (< 5 min old)
            if now_ms().saturating_sub(rec.updated_at_ms) < 300_000 {
                active_jobs.insert(rec.id.clone(), rec);
            }
        }
    }

    // Waiting slips under `jobs/`
    for obj in store.list_prefix("jobs/")? {
        if !obj.key.ends_with(".json") {
            continue;
        }
        let Ok(Some(bytes)) = store.get_bytes(&obj.key) else {
            continue;
        };
        let Ok(slip) = serde_json::from_slice::<JobSlip>(&bytes) else {
            continue;
        };
        let id = slip.parent_id.clone().unwrap_or_else(|| slip.job_id.clone());
        if active_jobs.contains_key(&id) {
            continue;
        }
        let peer = obj
            .key
            .split('/')
            .nth(1)
            .unwrap_or("")
            .to_owned();
        let total = if slip.frames_total > 0 {
            slip.frames_total
        } else {
            slip.frames.len() as u64
        };
        active_jobs.insert(
            id.clone(),
            JobRecord {
                id,
                kind: slip.args.first().cloned().unwrap_or_else(|| "render".into()),
                by: slip.by,
                what: if slip.what.is_empty() {
                    slip.scene_label.clone()
                } else {
                    slip.what
                },
                object: None,
                scene: slip.scene_label,
                quality: slip.quality.unwrap_or_default(),
                command: slip.command_label,
                state: "queued".into(),
                machines: if peer.is_empty() { vec![] } else { vec![peer] },
                done: 0,
                total,
                frames_done: 0,
                frames_total: total,
                rate_fps: None,
                seconds_left: None,
                priority: slip.priority,
                last_good_kept: true,
                started_at_ms: (slip.submitted_at * 1000.0) as u64,
                updated_at_ms: now_ms(),
                stage_s: None,
                render_s: None,
                fetch_s: None,
                error: None,
            },
        );
    }

    let mut jobs: Vec<JobRecord> = active_jobs.into_values().collect();
    jobs.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.started_at_ms.cmp(&b.started_at_ms))
    });

    Ok(FarmStatus {
        schema: STATUS_SCHEMA.into(),
        updated_at_ms: now_ms(),
        store_kind: store.kind().into(),
        machines,
        jobs,
    })
}

pub fn cmd_status(store: &dyn FarmStore, write_file: bool) -> Result<Value, Error> {
    let status = build_status(store)?;
    if write_file {
        write_atomic_status(&status);
    }
    serde_json::to_value(&status).map_err(|e| {
        Error::new(Failure::Engine, "farm.json", format!("serialize status failed: {e}"), "retry")
    })
}

// ============================================================================
// allow
// ============================================================================

pub fn cmd_allow(
    action: &str,
    dir: &Path,
    kind: &str,
    exe_file: Option<&Path>,
    sha_arg: Option<&str>,
    label: Option<&str>,
) -> Result<Value, Error> {
    if !matches!(kind, "exe" | "tools") {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_kind",
            format!("unknown allowlist kind \"{kind}\""),
            "use --kind exe or --kind tools",
        ));
    }
    match action {
        "list" => {
            let reg = load_allowed(dir);
            Ok(json!({
                "dir": shown(dir),
                "exes": reg.exes,
                "tools": reg.tools,
            }))
        }
        "add" => {
            let (sha, auto_label) = if let Some(path) = exe_file {
                let h = sha256_file_hex(path)?;
                let lbl = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("binary")
                    .to_owned();
                (h, lbl)
            } else if let Some(h) = sha_arg {
                (h.to_ascii_lowercase(), String::new())
            } else {
                let self_exe = std::env::current_exe().map_err(|e| {
                    Error::new(Failure::Engine, "farm.io", format!("locate self exe: {e}"), "pass --exe or --sha")
                })?;
                (sha256_file_hex(&self_exe)?, "self".into())
            };
            if !is_valid_sha256(&sha) {
                return Err(Error::new(
                    Failure::Usage,
                    "farm.bad_digest",
                    format!("expected 64-character lowercase hex sha256, got \"{sha}\""),
                    "pass a valid --sha HEX or --exe FILE",
                ));
            }
            let lbl = label.unwrap_or(&auto_label);
            let reg = add_allowed_digest(dir, kind, &sha, lbl)?;
            Ok(json!({
                "action": "added",
                "dir": shown(dir),
                "kind": kind,
                "sha256": sha,
                "exes": reg.exes,
                "tools": reg.tools,
            }))
        }
        "remove" => {
            let sha = sha_arg.ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "cli.usage",
                    "missing --sha HEX to remove",
                    "pass --sha <64-hex-digest>",
                )
            })?;
            let (reg, removed) = remove_allowed_digest(dir, kind, sha)?;
            Ok(json!({
                "action": "removed",
                "removed": removed,
                "dir": shown(dir),
                "kind": kind,
                "sha256": sha.to_ascii_lowercase(),
                "exes": reg.exes,
                "tools": reg.tools,
            }))
        }
        other => Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("unknown allow action \"{other}\""),
            "use list, add, or remove",
        )),
    }
}

// ============================================================================
// stop / first / clean
// ============================================================================

pub fn cmd_stop(
    store: &dyn FarmStore,
    job_id: Option<&str>,
    all: bool,
    keep_folders: bool,
) -> Result<Value, Error> {
    if all {
        let notice = ShutdownNotice {
            action: "shutdown".into(),
            targets: vec!["all".into()],
            remove_folders: !keep_folders,
            time: now_secs(),
        };
        let bytes = serde_json::to_vec(&notice).unwrap();
        store.put_bytes("control/shutdown.json", &bytes)?;
        return Ok(json!({
            "action": "shutdown_all",
            "remove_folders": !keep_folders,
        }));
    }
    let id = job_id.ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "cli.usage",
            "pass a job ID or --all",
            "rendom farm stop <job_id> or rendom farm stop --all",
        )
    })?;
    if !is_valid_id(id) {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_id",
            format!("invalid job ID \"{id}\""),
            "copy a job ID from `rendom farm status`",
        ));
    }
    let mut removed_slips = Vec::new();
    let mut cancelled_ids = BTreeSet::new();
    cancelled_ids.insert(id.to_owned());

    for obj in store.list_prefix("jobs/")? {
        if !obj.key.ends_with(".json") {
            continue;
        }
        if let Ok(Some(bytes)) = store.get_bytes(&obj.key)
            && let Ok(slip) = serde_json::from_slice::<JobSlip>(&bytes)
            && (slip.job_id == id || slip.parent_id.as_deref() == Some(id))
        {
            cancelled_ids.insert(slip.job_id);
            let _ = store.delete(&obj.key);
            removed_slips.push(obj.key);
        }
    }
    let payload = serde_json::to_vec(&json!({"job_id": id, "time": now_secs()})).unwrap();
    for cid in &cancelled_ids {
        store.put_bytes(&format!("cancel/{cid}.json"), &payload)?;
    }
    Ok(json!({
        "action": "stop",
        "job_id": id,
        "removed_slips": removed_slips,
        "cancelled_ids": cancelled_ids.into_iter().collect::<Vec<_>>(),
    }))
}

pub fn cmd_first(store: &dyn FarmStore, job_id: &str) -> Result<Value, Error> {
    if !is_valid_id(job_id) {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_id",
            format!("invalid job ID \"{job_id}\""),
            "copy a job ID from `rendom farm status`",
        ));
    }
    let objs = store.list_prefix("jobs/")?;
    let mut max_prio = 0i32;
    let mut matching: Vec<(String, JobSlip)> = Vec::new();
    for obj in objs {
        if !obj.key.ends_with(".json") {
            continue;
        }
        if let Ok(Some(bytes)) = store.get_bytes(&obj.key)
            && let Ok(slip) = serde_json::from_slice::<JobSlip>(&bytes)
        {
            if slip.priority > max_prio {
                max_prio = slip.priority;
            }
            if slip.job_id == job_id || slip.parent_id.as_deref() == Some(job_id) {
                matching.push((obj.key, slip));
            }
        }
    }
    if matching.is_empty() {
        return Err(Error::new(
            Failure::NotFound,
            "farm.job_not_found",
            format!("no queued job found with ID \"{job_id}\""),
            "run `rendom farm status` to inspect queued jobs",
        ));
    }
    let new_prio = max_prio.saturating_add(10);
    let mut bumped = 0usize;
    for (key, mut slip) in matching {
        slip.priority = new_prio;
        let bytes = serde_json::to_vec(&slip).unwrap();
        store.put_bytes(&key, &bytes)?;
        bumped += 1;
    }
    Ok(json!({
        "action": "first",
        "job_id": job_id,
        "priority": new_prio,
        "slips_updated": bumped,
    }))
}

pub fn cmd_clean(store: &dyn FarmStore, max_age_s: f64) -> Result<Value, Error> {
    let cutoff = now_secs() - max_age_s.max(0.0);
    let mut removed = 0usize;
    for prefix in ["out/", "done/", "cancel/", "progress/", "jobs/"] {
        for obj in store.list_prefix(prefix)? {
            if obj.last_modified_s <= cutoff || max_age_s <= 0.0 {
                let _ = store.delete(&obj.key);
                removed += 1;
            }
        }
    }
    Ok(json!({
        "action": "clean",
        "max_age_s": max_age_s,
        "removed": removed,
    }))
}

// ============================================================================
// Staging helpers (content-addressed parallel upload + verified download)
// ============================================================================

fn stage_exe(store: &dyn FarmStore, exe: &Path) -> Result<(String, bool), Error> {
    let sha = sha256_file_hex(exe)?;
    let bin_name = if cfg!(windows) { "rendom.exe" } else { "rendom" };
    let key = format!("exes/{sha}/{bin_name}");
    if store.head_size(&key)?.is_some() {
        return Ok((sha, false));
    }
    store.put_file(&key, exe)?;
    Ok((sha, true))
}

fn stage_bundle(
    store: &Arc<dyn FarmStore>,
    bundle: &SceneBundle,
) -> Result<(BTreeMap<String, String>, usize, f64), Error> {
    let t0 = Instant::now();
    let mut files_map = BTreeMap::new();
    let mut by_sha: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (rel, (abs, sha)) in &bundle.files {
        files_map.insert(rel.clone(), sha.clone());
        by_sha.entry(sha.clone()).or_insert_with(|| abs.clone());
    }

    let items: Vec<(String, PathBuf)> = by_sha.into_iter().collect();
    let queue = Arc::new(Mutex::new(VecDeque::from(items)));
    let uploaded = Arc::new(AtomicU64::new(0));
    let first_err = Arc::new(Mutex::new(None::<Error>));
    let workers = 4usize.min(queue.lock().unwrap().len().max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            let q = queue.clone();
            let st = store.clone();
            let up = uploaded.clone();
            let err = first_err.clone();
            s.spawn(move || {
                loop {
                    if err.lock().unwrap().is_some() {
                        break;
                    }
                    let next = q.lock().unwrap().pop_front();
                    let Some((sha, path)) = next else { break };
                    let key = format!("files/{sha}");
                    match st.head_size(&key) {
                        Ok(Some(_)) => continue,
                        Ok(None) => {
                            if let Err(e) = st.put_file(&key, &path) {
                                *err.lock().unwrap() = Some(e);
                                break;
                            }
                            up.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            *err.lock().unwrap() = Some(e);
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.lock().unwrap().take() {
        return Err(e);
    }
    let dt = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    Ok((files_map, uploaded.load(Ordering::Relaxed) as usize, dt))
}

fn download_verified_outputs(
    store: &Arc<dyn FarmStore>,
    files: &[OutputFileEntry],
    out_dir: &Path,
) -> Result<(Vec<PathBuf>, u64, f64), Error> {
    if files.is_empty() {
        return Ok((Vec::new(), 0, 0.0));
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "farm.io",
            format!("cannot create output folder {}: {e}", shown(out_dir)),
            "check disk permissions",
        )
    })?;
    let t0 = Instant::now();
    let queue = Arc::new(Mutex::new(VecDeque::from(files.to_vec())));
    let saved = Arc::new(Mutex::new(Vec::<PathBuf>::with_capacity(files.len())));
    let bytes_total = Arc::new(AtomicU64::new(0));
    let first_err = Arc::new(Mutex::new(None::<Error>));
    let workers = files.len().min(4);

    std::thread::scope(|s| {
        for _ in 0..workers {
            let q = queue.clone();
            let sv = saved.clone();
            let bt = bytes_total.clone();
            let err = first_err.clone();
            let st = store.clone();
            s.spawn(move || {
                loop {
                    if err.lock().unwrap().is_some() {
                        break;
                    }
                    let next = q.lock().unwrap().pop_front();
                    let Some(entry) = next else { break };
                    if entry.rel.starts_with('/')
                        || entry.rel.contains('\\')
                        || entry.rel.contains(':')
                        || entry.rel.split('/').any(|p| p.is_empty() || p == "." || p == "..")
                    {
                        *err.lock().unwrap() = Some(Error::new(
                            Failure::Refused,
                            "farm.unsafe_path",
                            format!("refused unsafe output relative path \"{}\"", entry.rel),
                            "inspect remote node",
                        ));
                        break;
                    }
                    let dst = out_dir.join(&entry.rel);
                    if let Some(p) = dst.parent() {
                        let _ = fs::create_dir_all(p);
                    }
                    let part = dst.with_extension(format!("part.{}.{}", std::process::id(), now_ms()));
                    match st.get_file(&entry.key, &part) {
                        Ok(true) => {}
                        Ok(false) => {
                            *err.lock().unwrap() = Some(Error::new(
                                Failure::NotFound,
                                "farm.missing_output",
                                format!("missing output object {}", entry.key),
                                "re-run the job",
                            ));
                            break;
                        }
                        Err(e) => {
                            *err.lock().unwrap() = Some(e);
                            break;
                        }
                    }
                    let sz = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                    let got_sha = match sha256_file_hex(&part) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = fs::remove_file(&part);
                            *err.lock().unwrap() = Some(e);
                            break;
                        }
                    };
                    if sz != entry.size || got_sha != entry.sha256 {
                        let _ = fs::remove_file(&part);
                        *err.lock().unwrap() = Some(Error::new(
                            Failure::Engine,
                            "farm.digest_mismatch",
                            format!(
                                "output {} failed integrity check (size {sz}/{} sha {} / {})",
                                entry.rel,
                                entry.size,
                                &got_sha[..12],
                                &entry.sha256[..12.min(entry.sha256.len())]
                            ),
                            "re-run the affected frames",
                        ));
                        break;
                    }
                    if let Err(e) = rendom_files::replace(&part, &dst) {
                        let _ = fs::remove_file(&part);
                        *err.lock().unwrap() = Some(Error::new(
                            Failure::Engine,
                            "farm.io",
                            format!("atomic place failed for {}: {e}", entry.rel),
                            "check output directory",
                        ));
                        break;
                    }
                    bt.fetch_add(sz, Ordering::Relaxed);
                    sv.lock().unwrap().push(dst);
                }
            });
        }
    });

    if let Some(e) = first_err.lock().unwrap().take() {
        return Err(e);
    }
    let mut out = Arc::try_unwrap(saved).unwrap().into_inner().unwrap();
    out.sort();
    let dt = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    Ok((out, bytes_total.load(Ordering::Relaxed), dt))
}

fn pick_connected_peers(store: &dyn FarmStore, filter: Option<&[String]>) -> Result<Vec<MachineStatus>, Error> {
    let status = build_status(store)?;
    let mut peers: Vec<MachineStatus> = status
        .machines
        .into_iter()
        .filter(|m| !m.local && m.connected && matches!(m.state.as_str(), "free" | "busy"))
        .filter(|m| match filter {
            Some(list) if !list.is_empty() => list.iter().any(|w| w.eq_ignore_ascii_case(&m.name)),
            _ => true,
        })
        .collect();
    // Prefer free peers with more free VRAM first.
    peers.sort_by(|a, b| {
        let a_free = a.state == "free";
        let b_free = b.state == "free";
        b_free
            .cmp(&a_free)
            .then_with(|| b.card.vram_free_mb.cmp(&a.card.vram_free_mb))
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok(peers)
}

// ============================================================================
// start / watch / run
// ============================================================================

pub struct SingleJobOptions {
    pub on: String,
    pub exe: Option<PathBuf>,
    pub scene: Option<PathBuf>,
    pub time: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub wait_s: u64,
    pub timeout_s: u64,
    pub by: String,
    pub what: String,
    pub priority: i32,
    pub cmd_args: Vec<String>,
}

pub fn cmd_start(store: &Arc<dyn FarmStore>, opts: &SingleJobOptions) -> Result<Value, Error> {
    if opts.cmd_args.is_empty() {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            "missing command after `--` (for example: `-- frame --at 0f --quality fast`)",
            "pass a rendom subcommand after `--`",
        ));
    }
    let peer = if opts.on == "any" {
        let peers = pick_connected_peers(store.as_ref(), None)?;
        peers
            .first()
            .map(|p| p.name.clone())
            .ok_or_else(|| {
                Error::new(
                    Failure::NotFound,
                    "farm.no_peers",
                    "no connected peer nodes found in the farm store",
                    "start a peer with `rendom farm node --name a --dir DIR --store STORE` or run locally",
                )
            })?
    } else {
        if !is_valid_node_name(&opts.on) {
            return Err(Error::new(
                Failure::Usage,
                "farm.bad_name",
                format!("invalid peer name \"{}\"", opts.on),
                "pass a connected peer name from `rendom farm status` or `any`",
            ));
        }
        opts.on.clone()
    };

    let exe_path = match &opts.exe {
        Some(p) => p.clone(),
        None => std::env::current_exe().map_err(|e| {
            Error::new(Failure::Engine, "farm.io", format!("locate self exe: {e}"), "pass --exe FILE")
        })?,
    };
    let (exe_sha, exe_uploaded) = stage_exe(store.as_ref(), &exe_path)?;

    let (files_map, new_files, stage_s, rel_scene, rel_time, scene_label) =
        if let Some(sc) = &opts.scene {
            let bundle = collect_scene_bundle(sc, opts.time.as_deref())?;
            let (fmap, nf, st_s) = stage_bundle(store, &bundle)?;
            let label = sc
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("scene.json")
                .to_owned();
            (fmap, nf, st_s, Some(bundle.rel_scene), bundle.rel_time, label)
        } else {
            (BTreeMap::new(), 0, 0.0, None, None, String::new())
        };

    // Rewrite command args with contained placeholders for remote execution
    let mut remote_args = rewrite_remote_args(&opts.cmd_args, rel_scene.as_deref(), rel_time.as_deref());
    let (quality, samples, frames, memory) =
        extract_warm_hints(&opts.cmd_args, opts.scene.as_deref(), opts.time.as_deref());
    let cmd_word = opts.cmd_args.first().map(String::as_str).unwrap_or("");
    if matches!(cmd_word, "frame" | "render" | "sheet")
        && !remote_args.iter().any(|a| a == "--out")
    {
        if cmd_word == "render" {
            remote_args.push("--out".into());
            remote_args.push("__OUT_DIR__".into());
        } else if cmd_word == "sheet" {
            remote_args.push("--out".into());
            remote_args.push("__OUT_FILE__/sheet.png".into());
        } else {
            let ext = quality.as_deref().map(format_ext_for_quality).unwrap_or("png");
            remote_args.push("--out".into());
            remote_args.push(format!("__OUT_FILE__/f_{{frame}}.{ext}"));
        }
    }

    let job_id = new_job_id("job");
    let slip = JobSlip {
        job_id: job_id.clone(),
        parent_id: None,
        exe_sha256: exe_sha,
        tools_sha256: None,
        args: remote_args,
        files: files_map,
        env: BTreeMap::new(),
        scene: rel_scene,
        time: rel_time,
        quality,
        samples,
        frames: frames.clone(),
        memory,
        timeout_s: opts.timeout_s,
        wait_idle_s: opts.wait_s.min(600),
        min_vram_mb: 2500,
        frames_total: frames.len() as u64,
        priority: opts.priority,
        by: opts.by.clone(),
        what: if opts.what.is_empty() { scene_label.clone() } else { opts.what.clone() },
        scene_label,
        command_label: opts.cmd_args.join(" "),
        submitted_at: now_secs(),
    };
    let key = format!(
        "jobs/{peer}/{:04}-{:.3}-{job_id}.json",
        (1000 - opts.priority).clamp(0, 9999),
        slip.submitted_at
    );
    let body = serde_json::to_vec(&slip).unwrap();
    store.put_bytes(&key, &body)?;

    Ok(json!({
        "job_id": job_id,
        "peer": peer,
        "slip_key": key,
        "exe_uploaded": exe_uploaded,
        "new_files": new_files,
        "stage_s": stage_s,
    }))
}

pub fn cmd_watch(
    store: &Arc<dyn FarmStore>,
    job_id: &str,
    out_dir: Option<&Path>,
    wait_s: u64,
) -> Result<Value, Error> {
    if !is_valid_id(job_id) {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_id",
            format!("invalid job ID \"{job_id}\""),
            "pass a job ID returned by `rendom farm start`",
        ));
    }
    let deadline = Instant::now() + Duration::from_secs(wait_s);
    let done_key = format!("done/{job_id}.json");
    let manifest: DoneManifest = loop {
        if let Some(bytes) = store.get_bytes(&done_key)? {
            break serde_json::from_slice::<DoneManifest>(&bytes).map_err(|e| {
                Error::new(Failure::Engine, "farm.json", format!("bad done manifest: {e}"), "retry")
            })?;
        }
        if Instant::now() >= deadline {
            return Err(Error::new(
                Failure::Engine,
                "farm.timeout",
                format!("timed out waiting {wait_s}s for job {job_id}"),
                format!("inspect with `rendom farm status` or cancel with `rendom farm stop {job_id}`"),
            ));
        }
        std::thread::sleep(Duration::from_millis(500));
    };

    let (saved, bytes_dl, fetch_s) = if let Some(odir) = out_dir {
        download_verified_outputs(store, &manifest.files, odir)?
    } else {
        (Vec::new(), 0, 0.0)
    };
    let ok = manifest.status == "done" && manifest.exit_code == 0;
    if !ok {
        let (msg, next) = format_remote_failure(&manifest);
        return Err(Error::new(
            Failure::Engine,
            "farm.remote_failed",
            msg,
            next,
        ));
    }
    Ok(json!({
        "job_id": manifest.job_id,
        "machine": manifest.machine,
        "status": manifest.status,
        "wall_s": manifest.wall_s,
        "gpu_ms": manifest.gpu_ms,
        "upload_s": manifest.upload_s,
        "warm_reused": manifest.warm_reused,
        "fetch_s": fetch_s,
        "bytes_downloaded": bytes_dl,
        "files": saved.iter().map(|p| shown(p)).collect::<Vec<_>>(),
        "stdout_tail": manifest.stdout_tail,
    }))
}

fn clip_tail(s: &str, max: usize) -> &str {
    let t = s.trim();
    if t.len() <= max {
        return t;
    }
    let mut idx = t.len() - max;
    while !t.is_char_boundary(idx) {
        idx += 1;
    }
    t[idx..].trim()
}

fn parse_remote_json_error(stdout_tail: &str) -> Option<(String, String, String)> {
    for line in stdout_tail.lines().rev() {
        let t = line.trim();
        if !t.starts_with('{') {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(t) else {
            continue;
        };
        if let Some(err) = v.get("error").and_then(Value::as_object) {
            let code = err.get("code").and_then(Value::as_str).unwrap_or("").to_owned();
            let message = err.get("message").and_then(Value::as_str).unwrap_or("").to_owned();
            let next = err.get("next").and_then(Value::as_str).unwrap_or("").to_owned();
            if !code.is_empty() || !message.is_empty() {
                return Some((code, message, next));
            }
        }
    }
    None
}

fn format_remote_failure(manifest: &DoneManifest) -> (String, String) {
    let mut msg = format!(
        "job {} on {} ended with {} ({})",
        manifest.job_id, manifest.machine, manifest.status, manifest.reason
    );
    let mut next = String::new();
    if let Some((code, rmsg, rnext)) = parse_remote_json_error(&manifest.stdout_tail) {
        if !rmsg.is_empty() && !msg.contains(&rmsg) {
            if code.is_empty() {
                msg.push_str(&format!("; remote: {rmsg}"));
            } else {
                msg.push_str(&format!("; remote [{code}]: {rmsg}"));
            }
        }
        if !rnext.is_empty() {
            next = rnext;
        }
    } else {
        let out_tail = clip_tail(&manifest.stdout_tail, 1000);
        if !out_tail.is_empty() {
            msg.push_str(&format!("; stdout: {out_tail}"));
        }
    }
    let err_tail = clip_tail(&manifest.stderr_tail, 1200);
    if !err_tail.is_empty() {
        msg.push_str(&format!("; stderr: {err_tail}"));
    }
    if next.is_empty() {
        next = "fix the remote failure reported above and retry".into();
    }
    (msg, next)
}

pub fn cmd_run(store: &Arc<dyn FarmStore>, opts: &SingleJobOptions) -> Result<Value, Error> {
    if opts.on.eq_ignore_ascii_case("local") {
        return run_single_local(opts);
    }
    let started = cmd_start(store, opts)?;
    let job_id = started["job_id"].as_str().unwrap().to_owned();
    let mut watched = cmd_watch(store, &job_id, opts.out_dir.as_deref(), opts.wait_s)?;
    if let Some(obj) = watched.as_object_mut() {
        obj.insert("stage_s".into(), started["stage_s"].clone());
        obj.insert("new_files".into(), started["new_files"].clone());
    }
    Ok(watched)
}

fn run_single_local(opts: &SingleJobOptions) -> Result<Value, Error> {
    let scene = opts.scene.as_deref().ok_or_else(|| {
        Error::new(Failure::Usage, "cli.usage", "--scene FILE is required for local run", "pass --scene FILE")
    })?;
    let out_dir = opts
        .out_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("out/farm"));
    let (quality, samples, frames, memory) =
        extract_warm_hints(&opts.cmd_args, Some(scene), opts.time.as_deref());
    let qname = quality.unwrap_or_else(|| "fast".into());
    let draw_frames = if frames.is_empty() { vec![0] } else { frames };
    let t0 = Instant::now();
    let mut engine = WarmEngine::default();
    let stop = Arc::new(AtomicBool::new(false));
    let done_cnt = Arc::new(AtomicU64::new(0));
    let mut written = Vec::new();
    let mut gpu_ms = 0.0;
    run_warm_chain(
        &mut engine,
        scene,
        opts.time.as_deref(),
        &qname,
        samples,
        memory,
        draw_frames,
        out_dir,
        &stop,
        &done_cnt,
        |sum| {
            gpu_ms += sum.gpu_ms;
            written.extend(sum.written_files);
            Ok(())
        },
        || None,
    )?;
    Ok(json!({
        "job_id": new_job_id("local"),
        "machine": local_machine_name(),
        "status": "done",
        "wall_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "gpu_ms": (gpu_ms * 100.0).round() / 100.0,
        "files": written.iter().map(|p| shown(p)).collect::<Vec<_>>(),
    }))
}

fn rewrite_remote_args(
    args: &[String],
    rel_scene: Option<&str>,
    rel_time: Option<&str>,
) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len() + 4);
    let mut i = 0usize;
    let mut saw_scene = false;
    let mut saw_time = false;
    while i < args.len() {
        let a = &args[i];
        if a == "--scene" && i + 1 < args.len() {
            saw_scene = true;
            out.push("--scene".into());
            out.push(rel_scene.unwrap_or(&args[i + 1]).to_owned());
            i += 2;
        } else if a == "--time" && i + 1 < args.len() {
            saw_time = true;
            out.push("--time".into());
            out.push(rel_time.unwrap_or(&args[i + 1]).to_owned());
            i += 2;
        } else if a == "--out" && i + 1 < args.len() {
            let cmd = args.first().map(String::as_str).unwrap_or("");
            out.push("--out".into());
            if cmd == "render" {
                out.push("__OUT_DIR__".into());
            } else {
                let name = Path::new(&args[i + 1])
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("frame.png");
                out.push(format!("__OUT_FILE__/{name}"));
            }
            i += 2;
        } else {
            out.push(a.clone());
            i += 1;
        }
    }
    if !saw_scene && let Some(s) = rel_scene {
        out.push("--scene".into());
        out.push(s.to_owned());
    }
    if !saw_time && let Some(t) = rel_time {
        out.push("--time".into());
        out.push(t.to_owned());
    }
    out
}

fn extract_warm_hints(
    args: &[String],
    scene: Option<&Path>,
    time: Option<&Path>,
) -> (Option<String>, Option<u32>, Vec<u32>, bool) {
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let mut quality = None;
    let mut samples = None;
    let mut range_str = None;
    let mut at_list = Vec::new();
    let mut memory = true;
    let mut i = 1usize;
    if cmd == "render" && i < args.len() && !args[i].starts_with('-') {
        quality = Some(args[i].clone());
        i += 1;
    }
    while i < args.len() {
        match args[i].as_str() {
            "--quality" if i + 1 < args.len() => {
                quality = Some(args[i + 1].clone());
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                samples = args[i + 1].parse::<u32>().ok();
                i += 2;
            }
            "--memory" if i + 1 < args.len() => {
                memory = !args[i + 1].eq_ignore_ascii_case("off");
                i += 2;
            }
            "--range" if i + 1 < args.len() => {
                range_str = Some(args[i + 1].clone());
                i += 2;
            }
            "--at" if i + 1 < args.len() => {
                for tok in args[i + 1].split(',') {
                    if let Some(d) = tok.trim().strip_suffix('f')
                        && let Ok(f) = d.parse::<u32>()
                    {
                        at_list.push(f);
                    }
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    let frames = if !at_list.is_empty() {
        at_list
    } else if let (Some(r), Some(sc)) = (range_str, scene) {
        if let Ok(lt) = load_time(Some(sc), time, "rendom farm")
            && let Ok((a, b)) = parse_range(&r, &lt.time, "rendom farm")
        {
            (a..b).collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    (quality, samples, frames, memory)
}

// ============================================================================
// split: Warm multi-machine range rendering with measured-speed break-even gate
// ============================================================================

pub struct SplitOptions {
    pub scene: PathBuf,
    pub time: Option<PathBuf>,
    pub quality: String,
    pub range: Option<String>,
    pub out_dir: PathBuf,
    pub samples: Option<u32>,
    pub memory: bool,
    pub pace: String,
    pub peers_filter: Vec<String>,
    pub block_size: usize,
    pub no_local: bool,
    pub force_remote: bool,
    pub wait_s: u64,
    pub by: String,
    pub what: String,
    pub priority: i32,
}

/// Measured-speed break-even decision: only engage remote peers when measured local speed
/// shows genuine wall-time savings over one-time remote startup + transfer overhead.
#[derive(Debug, Clone)]
pub struct BreakEvenDecision {
    pub use_farm: bool,
    #[allow(dead_code)]
    pub est_local_s: f64,
    #[allow(dead_code)]
    pub est_farm_s: f64,
    pub block_size: usize,
    pub reason: String,
}

pub fn decide_break_even(
    local_spf: f64,
    avg_frame_bytes: u64,
    remaining_frames: usize,
    peer_count: usize,
    is_dir_store: bool,
    manual_block: usize,
    force_remote: bool,
) -> BreakEvenDecision {
    let spf = local_spf.max(0.01);
    let est_local_s = spf * remaining_frames as f64;
    // Target ~22 s of GPU work per block so per-block overhead is negligible while keeping tail small.
    let auto_block = ((22.0 / spf).round() as usize).clamp(4, 48);
    let block_size = if manual_block > 0 {
        manual_block.clamp(1, 64)
    } else {
        auto_block
    };

    if peer_count == 0 {
        return BreakEvenDecision {
            use_farm: false,
            est_local_s,
            est_farm_s: est_local_s,
            block_size,
            reason: "no connected peer nodes available; drawing at home".into(),
        };
    }
    if remaining_frames < 8 && !force_remote {
        return BreakEvenDecision {
            use_farm: false,
            est_local_s,
            est_farm_s: est_local_s,
            block_size,
            reason: format!("only {remaining_frames} frames left; drawing at home"),
        };
    }

    // One-time warm startup on a peer: 3s quiet probe + ~5s scene/shader load + ~4s first-block pipeline.
    let peer_startup_s = if is_dir_store { 9.0 } else { 13.0 };
    let net_mb_s = if is_dir_store { 200.0 } else { 24.0 };
    let frame_mb = avg_frame_bytes as f64 / (1024.0 * 1024.0);
    let xfer_spf = frame_mb / net_mb_s;
    let peer_spf = (spf / 0.65).max(xfer_spf * 1.15);
    let cluster_fps = (1.0 / spf) + (peer_count as f64 / peer_spf);
    let est_farm_s = peer_startup_s + (remaining_frames as f64 / cluster_fps);
    let savings_s = est_local_s - est_farm_s;

    if force_remote || (est_farm_s < est_local_s * 0.85 && savings_s >= 5.0) {
        BreakEvenDecision {
            use_farm: true,
            est_local_s: (est_local_s * 10.0).round() / 10.0,
            est_farm_s: (est_farm_s * 10.0).round() / 10.0,
            block_size,
            reason: format!(
                "measured {:.2}s/f: local ~{:.1}s vs {}+1 machines ~{:.1}s (block={block_size})",
                spf, est_local_s, peer_count, est_farm_s
            ),
        }
    } else {
        BreakEvenDecision {
            use_farm: false,
            est_local_s: (est_local_s * 10.0).round() / 10.0,
            est_farm_s: (est_farm_s * 10.0).round() / 10.0,
            block_size,
            reason: format!(
                "measured {:.2}s/f: local ~{:.1}s does not beat {}+1 machines ~{:.1}s (startup {:.0}s + xfer {:.2}s/f); drawing at home",
                spf, est_local_s, peer_count, est_farm_s, peer_startup_s, xfer_spf
            ),
        }
    }
}

struct InFlightBlock {
    sub_job_id: String,
    #[allow(dead_code)]
    peer: String,
    frames: Vec<u32>,
    submitted_at: Instant,
    speculative: bool,
}

struct SplitState {
    pending: VecDeque<u32>,
    completed: BTreeSet<u32>,
    in_flight: BTreeMap<String, InFlightBlock>,
    per_machine: BTreeMap<String, u64>,
    spec_wins: u64,
    block_size: usize,
    total_frames: usize,
    cancelled: bool,
    error: Option<String>,
}

impl SplitState {
    fn current_chunk_size(&self) -> usize {
        let left = self.total_frames.saturating_sub(self.completed.len());
        if left * 4 <= self.total_frames {
            (self.block_size / 2).max(2)
        } else {
            self.block_size
        }
    }

    fn take_work(&mut self, max_frames: usize) -> Option<(Vec<u32>, bool)> {
        if self.cancelled {
            return None;
        }
        if !self.pending.is_empty() {
            let take = max_frames.min(self.pending.len()).max(1);
            let mut chunk = Vec::with_capacity(take);
            for _ in 0..take {
                if let Some(f) = self.pending.pop_front() {
                    chunk.push(f);
                }
            }
            return Some((chunk, false));
        }
        // Speculative tail duplication: pick longest-running non-speculative in-flight block
        // whose frames are not yet completed and not already duplicated.
        let mut candidate: Option<Vec<u32>> = None;
        let mut oldest = Instant::now();
        for blk in self.in_flight.values() {
            if blk.speculative {
                continue;
            }
            let rem: Vec<u32> = blk
                .frames
                .iter()
                .copied()
                .filter(|f| !self.completed.contains(f))
                .collect();
            if rem.is_empty() {
                continue;
            }
            // Check if already duplicated in another in-flight block
            let dup_exists = self.in_flight.values().any(|other| {
                other.sub_job_id != blk.sub_job_id
                    && other.frames.iter().any(|f| rem.contains(f))
            });
            if !dup_exists && blk.submitted_at < oldest {
                oldest = blk.submitted_at;
                candidate = Some(rem);
            }
        }
        candidate.map(|c| (c, true))
    }
}

pub fn cmd_split(store: &Arc<dyn FarmStore>, opts: &SplitOptions) -> Result<Value, Error> {
    let t_total = Instant::now();
    let loaded_time = load_time(Some(&opts.scene), opts.time.as_deref(), "rendom farm split")?;
    let (start_f, end_f) = match &opts.range {
        Some(r) => parse_range(r, &loaded_time.time, "rendom farm split")?,
        None => (0, total_frames(&loaded_time.time)?),
    };
    let all_frames: Vec<u32> = (start_f..end_f).collect();
    if all_frames.is_empty() {
        return Err(Error::new(
            Failure::Usage,
            "farm.empty_range",
            "frame range is empty",
            "pass a non-empty --range A..B",
        ));
    }
    fs::create_dir_all(&opts.out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "farm.io",
            format!("cannot create {}: {e}", shown(&opts.out_dir)),
            "check output directory",
        )
    })?;

    let parent_id = new_job_id("split");
    let local_name = local_machine_name();
    let peers_filter = if opts.peers_filter.is_empty() {
        None
    } else {
        Some(opts.peers_filter.as_slice())
    };
    let peers = pick_connected_peers(store.as_ref(), peers_filter)?;
    let peer_names: Vec<String> = peers.iter().map(|p| p.name.clone()).collect();
    let polite = opts.pace.eq_ignore_ascii_case("polite");
    let started_ms = now_ms();
    let scene_label = opts
        .scene
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("scene.json")
        .to_owned();
    let what_label = if opts.what.is_empty() {
        scene_label.clone()
    } else {
        opts.what.clone()
    };

    // If `--no-local`, run strictly on remote peers without starting local WarmEngine.
    if opts.no_local {
        if peer_names.is_empty() {
            return Err(Error::new(
                Failure::NotFound,
                "farm.no_peers",
                "--no-local requested, but no connected peers are available",
                "start peer nodes or omit --no-local",
            ));
        }
        return run_split_remote_only(store, opts, &parent_id, &peer_names, all_frames, started_ms, &scene_label, &what_label);
    }

    // Start ONE warm local `WarmEngine` + `Renderer`!
    // Block 0 draws 2 probe frames (kept as real output!), measures true local warm speed + frame size,
    // decides by measured speed whether remote peers pay, and if so launches the remote coordinator
    // on a background thread while the SAME warm local `Renderer` pulls blocks with 0 reload!
    let probe_n = all_frames.len().min(2);
    let probe_frames = all_frames[..probe_n].to_vec();
    let rest_frames = all_frames[probe_n..].to_vec();

    let state = Arc::new(Mutex::new(SplitState {
        pending: VecDeque::from(rest_frames),
        completed: BTreeSet::new(),
        in_flight: BTreeMap::new(),
        per_machine: BTreeMap::new(),
        spec_wins: 0,
        block_size: if opts.block_size > 0 { opts.block_size } else { 12 },
        total_frames: all_frames.len(),
        cancelled: false,
        error: None,
    }));

    let decision_slot: Arc<Mutex<Option<BreakEvenDecision>>> = Arc::new(Mutex::new(None));
    let remote_metrics: Arc<Mutex<(f64, f64, f64, u64)>> = Arc::new(Mutex::new((0.0, 0.0, 0.0, 0))); // (stage_s, dl_bg_s, dl_tail_s, dl_bytes)
    let remote_handle: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let local_done_counter = Arc::new(AtomicU64::new(0));
    let current_local_block: Arc<Mutex<(Vec<u32>, bool, String)>> =
        Arc::new(Mutex::new((probe_frames.clone(), false, format!("{parent_id}_local_probe"))));
    let probe_done = Arc::new(AtomicBool::new(false));

    let mut engine = WarmEngine::default();
    let t_render = Instant::now();

    let st_done = state.clone();
    let cur_blk_done = current_local_block.clone();
    let dec_done = decision_slot.clone();
    let p_done = probe_done.clone();
    let rem_handle_done = remote_handle.clone();
    let rem_metrics_done = remote_metrics.clone();
    let store_done = store.clone();
    let stop_done = stop_flag.clone();
    let local_name_done = local_name.clone();
    let peer_names_done = peer_names.clone();
    let scene_clone = opts.scene.clone();
    let time_clone = opts.time.clone();
    let quality_clone = opts.quality.clone();
    let samples_opt = opts.samples;
    let memory_flag = opts.memory;
    let out_dir_clone = opts.out_dir.clone();
    let wait_s = opts.wait_s;
    let manual_block = opts.block_size;
    let force_remote = opts.force_remote;
    let parent_id_done = parent_id.clone();
    let by_clone = opts.by.clone();
    let what_clone = what_label.clone();
    let scene_label_clone = scene_label.clone();
    let prio_val = opts.priority;

    let st_next = state.clone();
    let cur_blk_next = current_local_block.clone();
    let dec_next = decision_slot.clone();
    let local_name_next = local_name.clone();
    let parent_id_next = parent_id.clone();
    let out_dir_next = opts.out_dir.clone();
    let next_seq = Arc::new(AtomicU64::new(0));
    let next_seq_c = next_seq.clone();

    run_warm_chain(
        &mut engine,
        &opts.scene,
        opts.time.as_deref(),
        &opts.quality,
        opts.samples,
        opts.memory,
        probe_frames,
        opts.out_dir.clone(),
        &stop_flag,
        &local_done_counter,
        move |summary| {
            let (blk_frames, was_spec, blk_id) = cur_blk_done.lock().unwrap().clone();
            let mut newly_claimed = 0u64;
            {
                let mut st = st_done.lock().unwrap();
                st.in_flight.remove(&blk_id);
                for f in &blk_frames {
                    if st.completed.insert(*f) {
                        newly_claimed += 1;
                    }
                }
                if newly_claimed > 0 {
                    *st.per_machine.entry(local_name_done.clone()).or_insert(0) += newly_claimed;
                    if was_spec {
                        st.spec_wins += 1;
                        // Cancel slower duplicate on remote peer
                        let dups: Vec<String> = st
                            .in_flight
                            .values()
                            .filter(|b| b.frames.iter().any(|f| blk_frames.contains(f)))
                            .map(|b| b.sub_job_id.clone())
                            .collect();
                        for cid in dups {
                            let body = serde_json::to_vec(&json!({"job_id": cid, "time": now_secs()})).unwrap();
                            let _ = store_done.put_bytes(&format!("cancel/{cid}.json"), &body);
                        }
                    }
                }
            }

            if !p_done.swap(true, Ordering::AcqRel) {
                // Probe finished: evaluate measured-speed break-even!
                let avg_bytes = if summary.written_files.is_empty() {
                    2 * 1024 * 1024
                } else {
                    let sum: u64 = summary
                        .written_files
                        .iter()
                        .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
                        .sum();
                    sum / summary.written_files.len() as u64
                };
                let spf = (summary.draw_wall_s / summary.frames_drawn.max(1) as f64).max(0.02);
                let rem_n = st_done.lock().unwrap().pending.len();
                let dec = decide_break_even(
                    spf,
                    avg_bytes,
                    rem_n,
                    peer_names_done.len(),
                    store_done.kind() == "dir",
                    manual_block,
                    force_remote,
                );
                log("farm", format!("split decision: {}", dec.reason));
                st_done.lock().unwrap().block_size = dec.block_size;
                let use_farm = dec.use_farm;
                *dec_done.lock().unwrap() = Some(dec);

                if use_farm {
                    // Launch remote dispatcher + background downloader while local Renderer stays hot!
                    let st_rem = st_done.clone();
                    let store_rem = store_done.clone();
                    let metrics_rem = rem_metrics_done.clone();
                    let stop_rem = stop_done.clone();
                    let peers_rem = peer_names_done.clone();
                    let sc_rem = scene_clone.clone();
                    let tm_rem = time_clone.clone();
                    let q_rem = quality_clone.clone();
                    let od_rem = out_dir_clone.clone();
                    let pid_rem = parent_id_done.clone();
                    let by_rem = by_clone.clone();
                    let what_rem = what_clone.clone();
                    let slbl_rem = scene_label_clone.clone();
                    let h = std::thread::Builder::new()
                        .name("farm-split-remote".into())
                        .spawn(move || {
                            run_remote_coordinator(
                                store_rem,
                                st_rem,
                                metrics_rem,
                                stop_rem,
                                peers_rem,
                                sc_rem,
                                tm_rem,
                                q_rem,
                                samples_opt,
                                memory_flag,
                                od_rem,
                                wait_s,
                                pid_rem,
                                by_rem,
                                what_rem,
                                slbl_rem,
                                prio_val,
                                started_ms,
                            );
                        })
                        .expect("spawn remote coordinator");
                    *rem_handle_done.lock().unwrap() = Some(h);
                }
            }
            Ok(())
        },
        move || {
            let use_farm = dec_next.lock().unwrap().as_ref().is_some_and(|d| d.use_farm);
            if !use_farm {
                // Draw all remaining frames right here in the SAME warm Renderer!
                let mut st = st_next.lock().unwrap();
                if st.pending.is_empty() {
                    return None;
                }
                let rest: Vec<u32> = st.pending.drain(..).collect();
                let bid = format!("{parent_id_next}_local_rest");
                *cur_blk_next.lock().unwrap() = (rest.clone(), false, bid);
                return Some((rest, out_dir_next.clone()));
            }
            if polite {
                // Polite mode yields briefly so local desktop stays responsive while peers do heavy lifting.
                std::thread::sleep(Duration::from_millis(250));
            }
            let mut st = st_next.lock().unwrap();
            let chunk_sz = st.current_chunk_size();
            let (frames, is_spec) = st.take_work(chunk_sz)?;
            let seq = next_seq_c.fetch_add(1, Ordering::Relaxed);
            let bid = format!("{parent_id_next}_l{seq}");
            st.in_flight.insert(
                bid.clone(),
                InFlightBlock {
                    sub_job_id: bid.clone(),
                    peer: local_name_next.clone(),
                    frames: frames.clone(),
                    submitted_at: Instant::now(),
                    speculative: is_spec,
                },
            );
            *cur_blk_next.lock().unwrap() = (frames.clone(), is_spec, bid);
            Some((frames, out_dir_next.clone()))
        },
    )?;

    // Wait for remote coordinator & background downloads to finish cleanly.
    if let Some(h) = remote_handle.lock().unwrap().take() {
        let _ = h.join();
    }

    let render_s = (t_render.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let wall_s = (t_total.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let (stage_s, dl_bg_s, dl_tail_s, dl_bytes) = *remote_metrics.lock().unwrap();
    let dec = decision_slot.lock().unwrap().clone();
    let st = state.lock().unwrap();

    // Update atomic status.json with completed split job record
    if let Ok(mut fs_now) = build_status(store.as_ref()) {
        fs_now.jobs.push(JobRecord {
            id: parent_id.clone(),
            kind: "render".into(),
            by: opts.by.clone(),
            what: what_label,
            object: None,
            scene: scene_label,
            quality: opts.quality.clone(),
            command: format!("render {} --range {}f..{}f", opts.quality, start_f, end_f),
            state: if st.completed.len() == st.total_frames {
                "done".into()
            } else {
                "failed".into()
            },
            machines: st.per_machine.keys().cloned().collect(),
            done: st.completed.len() as u64,
            total: st.total_frames as u64,
            frames_done: st.completed.len() as u64,
            frames_total: st.total_frames as u64,
            rate_fps: Some(((st.completed.len() as f64 / wall_s.max(0.01)) * 1000.0).round() / 1000.0),
            seconds_left: Some(0.0),
            priority: opts.priority,
            last_good_kept: true,
            started_at_ms: started_ms,
            updated_at_ms: now_ms(),
            stage_s: Some(stage_s),
            render_s: Some(render_s),
            fetch_s: Some(dl_tail_s),
            error: st.error.clone(),
        });
        write_atomic_status(&fs_now);
    }

    if let Some(err_msg) = &st.error
        && st.completed.len() < st.total_frames
    {
        return Err(Error::new(
            Failure::Engine,
            "farm.split_incomplete",
            format!("split rendered {}/{} frames: {err_msg}", st.completed.len(), st.total_frames),
            "check peer status and retry",
        ));
    }

    Ok(json!({
        "job_id": parent_id,
        "mode": if dec.as_ref().is_some_and(|d| d.use_farm) { "farm" } else { "local" },
        "decision": dec.as_ref().map(|d| d.reason.clone()).unwrap_or_default(),
        "pace": opts.pace,
        "frames_done": st.completed.len(),
        "frames_total": st.total_frames,
        "wall_s": wall_s,
        "fps": ((st.completed.len() as f64 / wall_s.max(0.01)) * 1000.0).round() / 1000.0,
        "stage_s": stage_s,
        "render_s": render_s,
        "dl_bg_s": dl_bg_s,
        "dl_tail_s": dl_tail_s,
        "dl_mb": ((dl_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "block_size": st.block_size,
        "spec_wins": st.spec_wins,
        "per_machine": st.per_machine,
        "out": shown(&opts.out_dir),
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_split_remote_only(
    store: &Arc<dyn FarmStore>,
    opts: &SplitOptions,
    parent_id: &str,
    peer_names: &[String],
    all_frames: Vec<u32>,
    started_ms: u64,
    scene_label: &str,
    what_label: &str,
) -> Result<Value, Error> {
    let t0 = Instant::now();
    let state = Arc::new(Mutex::new(SplitState {
        pending: VecDeque::from(all_frames.clone()),
        completed: BTreeSet::new(),
        in_flight: BTreeMap::new(),
        per_machine: BTreeMap::new(),
        spec_wins: 0,
        block_size: if opts.block_size > 0 { opts.block_size } else { 12 },
        total_frames: all_frames.len(),
        cancelled: false,
        error: None,
    }));
    let metrics = Arc::new(Mutex::new((0.0, 0.0, 0.0, 0u64)));
    let stop_flag = Arc::new(AtomicBool::new(false));
    run_remote_coordinator(
        store.clone(),
        state.clone(),
        metrics.clone(),
        stop_flag,
        peer_names.to_vec(),
        opts.scene.clone(),
        opts.time.clone(),
        opts.quality.clone(),
        opts.samples,
        opts.memory,
        opts.out_dir.clone(),
        opts.wait_s,
        parent_id.to_owned(),
        opts.by.clone(),
        what_label.to_owned(),
        scene_label.to_owned(),
        opts.priority,
        started_ms,
    );
    let wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let (stage_s, dl_bg_s, dl_tail_s, dl_bytes) = *metrics.lock().unwrap();
    let st = state.lock().unwrap();
    Ok(json!({
        "job_id": parent_id,
        "mode": "remote_only",
        "frames_done": st.completed.len(),
        "frames_total": st.total_frames,
        "wall_s": wall_s,
        "fps": ((st.completed.len() as f64 / wall_s.max(0.01)) * 1000.0).round() / 1000.0,
        "stage_s": stage_s,
        "dl_bg_s": dl_bg_s,
        "dl_tail_s": dl_tail_s,
        "dl_mb": ((dl_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "block_size": st.block_size,
        "spec_wins": st.spec_wins,
        "per_machine": st.per_machine,
        "out": shown(&opts.out_dir),
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_remote_coordinator(
    store: Arc<dyn FarmStore>,
    state: Arc<Mutex<SplitState>>,
    metrics: Arc<Mutex<(f64, f64, f64, u64)>>,
    stop_flag: Arc<AtomicBool>,
    peers: Vec<String>,
    scene_path: PathBuf,
    time_path: Option<PathBuf>,
    quality: String,
    samples: Option<u32>,
    memory: bool,
    out_dir: PathBuf,
    wait_s: u64,
    parent_id: String,
    by: String,
    what: String,
    scene_label: String,
    priority: i32,
    started_ms: u64,
) {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            state.lock().unwrap().error = Some(format!("self exe: {e}"));
            return;
        }
    };
    let t_stage = Instant::now();
    let exe_sha = match stage_exe(store.as_ref(), &exe) {
        Ok((sha, _)) => sha,
        Err(e) => {
            state.lock().unwrap().error = Some(e.message);
            return;
        }
    };
    let bundle = match collect_scene_bundle(&scene_path, time_path.as_deref()) {
        Ok(b) => b,
        Err(e) => {
            state.lock().unwrap().error = Some(e.message);
            return;
        }
    };
    let (files_map, _new_files, _) = match stage_bundle(&store, &bundle) {
        Ok(x) => x,
        Err(e) => {
            state.lock().unwrap().error = Some(e.message);
            return;
        }
    };
    let stage_s = (t_stage.elapsed().as_secs_f64() * 100.0).round() / 100.0;

    // Background download thread pool ("frames go home while the next ones are drawn")
    struct DlTask {
        sub_job_id: String,
        peer: String,
        frames: Vec<u32>,
        speculative: bool,
        files: Vec<OutputFileEntry>,
    }
    let (dl_tx, dl_rx) = mpsc::channel::<DlTask>();
    let dl_bg_ms = Arc::new(AtomicU64::new(0));
    let dl_bytes = Arc::new(AtomicU64::new(0));
    let dl_pending = Arc::new(AtomicU64::new(0));
    let dl_store = store.clone();
    let dl_state = state.clone();
    let dl_out = out_dir.clone();
    let dl_bg_c = dl_bg_ms.clone();
    let dl_bytes_c = dl_bytes.clone();
    let dl_pend_c = dl_pending.clone();
    let dl_thread = std::thread::Builder::new()
        .name("farm-split-dl".into())
        .spawn(move || {
            while let Ok(task) = dl_rx.recv() {
                let res = download_verified_outputs(&dl_store, &task.files, &dl_out);
                match res {
                    Ok((saved, nbytes, dt_s)) => {
                        dl_bg_c.fetch_add((dt_s * 1000.0) as u64, Ordering::Relaxed);
                        dl_bytes_c.fetch_add(nbytes, Ordering::Relaxed);
                        let mut got_frames = BTreeSet::new();
                        for p in &saved {
                            if let Some(name) = p.file_name().and_then(|n| n.to_str())
                                && let Some((f, _)) = parse_frame_filename(name)
                            {
                                got_frames.insert(f);
                            }
                        }
                        let mut st = dl_state.lock().unwrap();
                        let mut claimed = 0u64;
                        for &f in &got_frames {
                            if st.completed.insert(f) {
                                claimed += 1;
                            }
                        }
                        if claimed > 0 {
                            *st.per_machine.entry(task.peer.clone()).or_insert(0) += claimed;
                            if task.speculative {
                                st.spec_wins += 1;
                            }
                        }
                        // Re-queue any missing frames from a paused/partial block
                        for &f in &task.frames {
                            if !got_frames.contains(&f) && !st.completed.contains(&f) {
                                st.pending.push_front(f);
                            }
                        }
                        // Cancel any duplicate in-flight jobs covering these finished frames
                        let dups: Vec<String> = st
                            .in_flight
                            .values()
                            .filter(|b| {
                                b.sub_job_id != task.sub_job_id
                                    && b.frames.iter().any(|f| got_frames.contains(f))
                            })
                            .map(|b| b.sub_job_id.clone())
                            .collect();
                        drop(st);
                        for cid in dups {
                            let body = serde_json::to_vec(&json!({"job_id": cid, "time": now_secs()})).unwrap();
                            let _ = dl_store.put_bytes(&format!("cancel/{cid}.json"), &body);
                        }
                    }
                    Err(e) => {
                        log("farm", format!("download failed for {}: {}", task.sub_job_id, e.message));
                        let mut st = dl_state.lock().unwrap();
                        for &f in &task.frames {
                            if !st.completed.contains(&f) {
                                st.pending.push_front(f);
                            }
                        }
                    }
                }
                dl_pend_c.fetch_sub(1, Ordering::AcqRel);
            }
        })
        .expect("spawn split downloader");

    // 2-deep pipelining per peer so warm peers chain immediately without waiting for network RTT!
    const PIPELINE_DEPTH: usize = 2;
    let mut peer_active: BTreeMap<String, Vec<String>> = peers
        .iter()
        .map(|p| (p.clone(), Vec::new()))
        .collect();
    let mut peer_backoff_until: BTreeMap<String, Instant> = BTreeMap::new();
    let mut seq = 0u64;
    let deadline = Instant::now() + Duration::from_secs(wait_s);
    let mut last_pub = Instant::now();

    loop {
        if Instant::now() >= deadline {
            state.lock().unwrap().error = Some(format!("split timed out after {wait_s}s"));
            break;
        }
        // Check if all frames are completed (and no remote blocks still running)
        {
            let st = state.lock().unwrap();
            let all_done = st.completed.len() >= st.total_frames;
            let any_remote = peer_active.values().any(|v| !v.is_empty());
            if all_done && !any_remote {
                break;
            }
            if st.pending.is_empty() && st.in_flight.is_empty() && dl_pending.load(Ordering::Acquire) == 0 {
                break;
            }
        }

        // 1. Poll completed remote blocks first so slots reopen immediately
        let all_remote_ids: Vec<(String, String)> = peer_active
            .iter()
            .flat_map(|(p, ids)| ids.iter().map(move |id| (p.clone(), id.clone())))
            .collect();
        for (peer, sub_id) in all_remote_ids {
            let done_key = format!("done/{sub_id}.json");
            let Ok(Some(bytes)) = store.get_bytes(&done_key) else {
                continue;
            };
            let _ = store.delete(&done_key);
            if let Some(v) = peer_active.get_mut(&peer) {
                v.retain(|x| x != &sub_id);
            }
            let blk = state.lock().unwrap().in_flight.remove(&sub_id);
            let Some(blk) = blk else { continue };
            let Ok(manifest) = serde_json::from_slice::<DoneManifest>(&bytes) else {
                let mut st = state.lock().unwrap();
                for f in blk.frames {
                    if !st.completed.contains(&f) {
                        st.pending.push_front(f);
                    }
                }
                continue;
            };
            if manifest.status == "paused" || manifest.status == "failed" || manifest.status == "timeout" {
                log(
                    "farm",
                    format!("peer {peer} yielded/paused on {sub_id} ({}); backing off 20s", manifest.reason),
                );
                peer_backoff_until.insert(peer.clone(), Instant::now() + Duration::from_secs(20));
            }
            if !manifest.files.is_empty() {
                dl_pending.fetch_add(1, Ordering::AcqRel);
                let _ = dl_tx.send(DlTask {
                    sub_job_id: sub_id,
                    peer,
                    frames: blk.frames,
                    speculative: blk.speculative,
                    files: manifest.files,
                });
            } else {
                // Re-queue unfinished frames immediately
                let mut st = state.lock().unwrap();
                for f in blk.frames {
                    if !st.completed.contains(&f) {
                        st.pending.push_front(f);
                    }
                }
            }
        }

        // 2. Keep every ready peer filled up to PIPELINE_DEPTH (2 slips: 1 drawing + 1 queued warm!)
        for peer in &peers {
            if let Some(until) = peer_backoff_until.get(peer)
                && Instant::now() < *until
            {
                continue;
            }
            let cur_len = peer_active.get(peer).map_or(0, Vec::len);
            let want_depth = {
                let st = state.lock().unwrap();
                if st.pending.is_empty() { 1 } else { PIPELINE_DEPTH }
            };
            if cur_len >= want_depth {
                continue;
            }
            let work = {
                let mut st = state.lock().unwrap();
                if st.completed.len() >= st.total_frames {
                    None
                } else {
                    let csz = st.current_chunk_size();
                    st.take_work(csz)
                }
            };
            let Some((frames, is_spec)) = work else { continue };
            seq += 1;
            let sub_id = format!("{parent_id}_b{seq:03}");
            let mut args = vec![
                "render".into(),
                quality.clone(),
                "--scene".into(),
                bundle.rel_scene.clone(),
                "--out".into(),
                "__OUT_DIR__".into(),
            ];
            if let Some(t) = &bundle.rel_time {
                args.push("--time".into());
                args.push(t.clone());
            }
            if let Some(s) = samples {
                args.push("--samples".into());
                args.push(s.to_string());
            }
            if !memory {
                args.push("--memory".into());
                args.push("off".into());
            }
            let first_f = *frames.first().unwrap_or(&0);
            let last_f = *frames.last().unwrap_or(&0);
            args.push("--range".into());
            args.push(format!("{first_f}f..={}f", last_f));

            let slip = JobSlip {
                job_id: sub_id.clone(),
                parent_id: Some(parent_id.clone()),
                exe_sha256: exe_sha.clone(),
                tools_sha256: None,
                args,
                files: files_map.clone(),
                env: BTreeMap::new(),
                scene: Some(bundle.rel_scene.clone()),
                time: bundle.rel_time.clone(),
                quality: Some(quality.clone()),
                samples,
                frames: frames.clone(),
                memory,
                timeout_s: 900,
                wait_idle_s: 120,
                min_vram_mb: 2500,
                frames_total: frames.len() as u64,
                priority,
                by: by.clone(),
                what: what.clone(),
                scene_label: scene_label.clone(),
                command_label: format!("render {quality} {first_f}f..={last_f}f"),
                submitted_at: now_secs(),
            };
            let slip_key = format!(
                "jobs/{peer}/{:04}-{:.3}-{sub_id}.json",
                (1000 - priority).clamp(0, 9999),
                slip.submitted_at
            );
            let bytes = serde_json::to_vec(&slip).unwrap();
            if store.put_bytes(&slip_key, &bytes).is_ok() {
                state.lock().unwrap().in_flight.insert(
                    sub_id.clone(),
                    InFlightBlock {
                        sub_job_id: sub_id.clone(),
                        peer: peer.clone(),
                        frames,
                        submitted_at: Instant::now(),
                        speculative: is_spec,
                    },
                );
                peer_active.entry(peer.clone()).or_default().push(sub_id);
            }
        }

        // 3. Publish live split progress every ~1 s for `status.json` & Play window
        if last_pub.elapsed() >= Duration::from_secs(1) {
            last_pub = Instant::now();
            let (done_n, tot_n, machs) = {
                let st = state.lock().unwrap();
                (
                    st.completed.len() as u64,
                    st.total_frames as u64,
                    st.per_machine.keys().cloned().collect::<Vec<_>>(),
                )
            };
            let elapsed = now_ms().saturating_sub(started_ms) as f64 / 1000.0;
            let fps = if done_n > 0 && elapsed > 0.5 {
                Some(((done_n as f64 / elapsed) * 1000.0).round() / 1000.0)
            } else {
                None
            };
            let eta = fps.map(|r| ((((tot_n.saturating_sub(done_n)) as f64) / r.max(0.001)) * 10.0).round() / 10.0);
            let rec = JobRecord {
                id: parent_id.clone(),
                kind: "render".into(),
                by: by.clone(),
                what: what.clone(),
                object: None,
                scene: scene_label.clone(),
                quality: quality.clone(),
                command: format!("render {quality} ({tot_n}f)"),
                state: "running".into(),
                machines: machs,
                done: done_n,
                total: tot_n,
                frames_done: done_n,
                frames_total: tot_n,
                rate_fps: fps,
                seconds_left: eta,
                priority,
                last_good_kept: true,
                started_at_ms: started_ms,
                updated_at_ms: now_ms(),
                stage_s: Some(stage_s),
                render_s: Some((elapsed * 10.0).round() / 10.0),
                fetch_s: None,
                error: None,
            };
            if let Ok(body) = serde_json::to_vec(&rec) {
                let _ = store.put_bytes(&format!("progress/{parent_id}.json"), &body);
            }
        }

        std::thread::sleep(Duration::from_millis(250));
    }

    stop_flag.store(true, Ordering::Release);
    let t_tail = Instant::now();
    drop(dl_tx);
    let _ = dl_thread.join();
    let dl_tail_s = (t_tail.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let dl_bg_s = ((dl_bg_ms.load(Ordering::Relaxed) as f64 / 1000.0) * 100.0).round() / 100.0;
    let _ = store.delete(&format!("progress/{parent_id}.json"));

    *metrics.lock().unwrap() = (stage_s, dl_bg_s, dl_tail_s, dl_bytes.load(Ordering::Relaxed));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::farm::store::DirStore;

    #[test]
    fn break_even_draws_short_fast_job_at_home_and_splits_heavy_job() {
        // Short 24-frame fast job at 0.15 s/f (3.6 s total): must draw at home!
        let short = decide_break_even(0.15, 1_500_000, 24, 2, false, 0, false);
        assert!(!short.use_farm, "short fast job should stay local: {:?}", short);
        assert!(short.reason.contains("drawing at home"));

        // Heavy 240-frame 4K job at 1.6 s/f (384 s total): must engage 2 peers!
        let heavy = decide_break_even(1.6, 10_000_000, 238, 2, false, 0, false);
        assert!(heavy.use_farm, "heavy 4K job should engage farm: {:?}", heavy);
        assert!(heavy.est_farm_s < heavy.est_local_s * 0.6);
        assert!((8..=20).contains(&heavy.block_size));
    }

    #[test]
    fn status_allow_first_stop_clean_roundtrip_on_dir_store() {
        let tmp = tempfile::tempdir().unwrap();
        let store_dir = tmp.path().join("store");
        let node_dir = tmp.path().join("node_a");
        let store: Arc<dyn FarmStore> = Arc::new(DirStore::open(&store_dir).unwrap());

        // Seed a fresh peer heartbeat for peer `a`
        let hb = NodeHeartbeat {
            name: "a".into(),
            time: now_secs(),
            state: "free".into(),
            reason: String::new(),
            job: String::new(),
            done: 12,
            card: [12000, 3, 40],
            card_detail: Default::default(),
            job_detail: None,
            disk_free_gb: 200.0,
            farm_dir_gb: 1.2,
            farm_cap_gb: 15.0,
            user_idle_s: Some(600.0),
            exes_cached: vec!["aabbccddeeff".into()],
            self_exe_sha256: "a".repeat(64),
            warm: true,
        };
        store
            .put_bytes("state/a.json", &serde_json::to_vec(&hb).unwrap())
            .unwrap();

        // Seed two waiting slips
        let slip1 = JobSlip {
            job_id: "job_1111".into(),
            parent_id: None,
            exe_sha256: "a".repeat(64),
            tools_sha256: None,
            args: vec!["doctor".into()],
            files: BTreeMap::new(),
            env: BTreeMap::new(),
            scene: None,
            time: None,
            quality: None,
            samples: None,
            frames: vec![],
            memory: true,
            timeout_s: 60,
            wait_idle_s: 30,
            min_vram_mb: 1000,
            frames_total: 0,
            priority: 0,
            by: "owner".into(),
            what: "check".into(),
            scene_label: String::new(),
            command_label: "doctor".into(),
            submitted_at: now_secs(),
        };
        store
            .put_bytes("jobs/a/1000-job_1111.json", &serde_json::to_vec(&slip1).unwrap())
            .unwrap();

        let st = cmd_status(store.as_ref(), false).unwrap();
        assert_eq!(st["schema"], STATUS_SCHEMA);
        assert_eq!(st["machines"].as_array().unwrap().len(), 2);
        assert_eq!(st["jobs"].as_array().unwrap().len(), 1);
        assert_eq!(st["jobs"][0]["state"], "queued");

        // Bump job_1111 to front of queue
        let bumped = cmd_first(store.as_ref(), "job_1111").unwrap();
        assert_eq!(bumped["priority"], 10);

        // Stop job_1111
        let stopped = cmd_stop(store.as_ref(), Some("job_1111"), false, false).unwrap();
        assert_eq!(stopped["removed_slips"].as_array().unwrap().len(), 1);
        assert!(store.head_size("cancel/job_1111.json").unwrap().is_some());

        // Allowlist add / list / remove
        let sha = "1".repeat(64);
        let added = cmd_allow("add", &node_dir, "exe", None, Some(&sha), Some("build-1")).unwrap();
        assert_eq!(added["exes"].as_array().unwrap().len(), 1);
        let removed = cmd_allow("remove", &node_dir, "exe", None, Some(&sha), None).unwrap();
        assert_eq!(removed["removed"], true);
        assert_eq!(removed["exes"].as_array().unwrap().len(), 0);

        // Clean store
        let cleaned = cmd_clean(store.as_ref(), 0.0).unwrap();
        assert!(cleaned["removed"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn watch_remote_failure_carries_remote_error_and_stderr() {
        let tmp = tempfile::tempdir().unwrap();
        let store: Arc<dyn FarmStore> = Arc::new(DirStore::open(tmp.path()).unwrap());
        let manifest = DoneManifest {
            job_id: "job_fail01".into(),
            machine: "peer_a".into(),
            status: "failed".into(),
            reason: "exit_5".into(),
            exit_code: 5,
            wall_s: 2.5,
            gpu_ms: 0.0,
            upload_s: 0.0,
            warm_reused: false,
            new_files: 0,
            files: Vec::new(),
            stdout_tail: "{\"command\":\"render fast\",\"error\":{\"code\":\"tools.missing\",\"message\":\"The shader compiler slang-compiler.dll is missing\",\"next\":\"Put slang-2026.24.2 beside the program\"},\"ok\":false}\n".into(),
            stderr_tail: "gpu test card, driver 610.88\n".into(),
        };
        store
            .put_bytes("done/job_fail01.json", &serde_json::to_vec(&manifest).unwrap())
            .unwrap();
        let err = cmd_watch(&store, "job_fail01", None, 5).unwrap_err();
        assert_eq!(err.code, "farm.remote_failed");
        assert!(
            err.message.contains("tools.missing") && err.message.contains("slang-compiler.dll is missing"),
            "remote JSON error must appear in message: {}",
            err.message
        );
        assert!(
            err.message.contains("driver 610.88"),
            "stderr_tail must appear in message: {}",
            err.message
        );
        assert!(
            err.next.contains("Put slang-2026.24.2 beside the program"),
            "remote next step must propagate: {}",
            err.next
        );

        // Unapproved exe refusal propagates both full digest and ready `farm allow add` command.
        let digest = "b".repeat(64);
        let refuse_env = serde_json::json!({
            "command": "render fast",
            "ok": false,
            "error": {
                "code": "farm.exe_not_allowed",
                "message": format!("program digest {digest} is not in local allowlist on peer_a"),
                "next": format!("ask peer_a's agent to run: rendom farm allow add --dir /farm --sha {digest} --label build-bbbbbbbbbbbb")
            }
        })
        .to_string();
        let manifest2 = DoneManifest {
            job_id: "job_refuse".into(),
            machine: "peer_a".into(),
            status: "failed".into(),
            reason: format!("program digest {digest} is not in local allowlist on peer_a"),
            exit_code: -1,
            wall_s: 0.1,
            gpu_ms: 0.0,
            upload_s: 0.0,
            warm_reused: false,
            new_files: 0,
            files: Vec::new(),
            stdout_tail: refuse_env,
            stderr_tail: String::new(),
        };
        store
            .put_bytes("done/job_refuse.json", &serde_json::to_vec(&manifest2).unwrap())
            .unwrap();
        let err2 = cmd_watch(&store, "job_refuse", None, 5).unwrap_err();
        assert!(err2.message.contains(&digest), "full digest must appear: {}", err2.message);
        assert!(
            err2.next.contains(&format!("farm allow add --dir /farm --sha {digest} --label")),
            "ready allow command must propagate: {}",
            err2.next
        );
    }
}
