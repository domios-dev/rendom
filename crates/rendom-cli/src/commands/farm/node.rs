//! `rendom farm node`: guarded warm peer worker.
//!
//! Keeps GPU device, shaders, meshes, BLASes, and static-camera light memory resident across
//! consecutive blocks, streams outputs in the background (`BackgroundUploader`), probes for a
//! quiet card ONCE at job start and then continuously watches every 1.5 s (VRAM > 80 %, new or
//! waking foreign GPU compute process, human return, cancel slip, local STOP file, or shutdown).

use super::guard::{
    add_allowed_digest, collect_dir_files, dir_size_bytes, disk_free_gb, enforce_disk_cap,
    get_proc_cpu_seconds, get_user_idle_s, is_contained_in, is_valid_node_name, is_valid_sha256,
    load_allowed, query_compute_apps, query_gpu, resolve_contained_args, resolve_node_tools_dir,
    validate_job_slip,
};
use super::store::{FarmStore, sha256_file_hex};
use super::types::{
    DoneManifest, JobRecord, JobSlip, NodeHeartbeat, OutputFileEntry, ShutdownNotice, now_ms,
    now_secs,
};
use super::warm::{
    BackgroundUploader, SessionKey, UploadBlockTask, WarmEngine, is_warm_render_slip,
    run_warm_chain,
};
use crate::commands::log;
use fs2::FileExt;
use rendom_core::{Error, Failure};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct NodeOptions {
    pub name: String,
    pub root: PathBuf,
    pub max_gb: f64,
    pub idle_hours: f64,
    pub user_idle_min: f64,
    pub ignore_user_idle: bool,
    pub allow_exes: Vec<String>,
    pub allow_tools: Vec<String>,
    pub tools_dir: Option<PathBuf>,
    pub once: bool,
}

struct LiveState {
    state: String,
    reason: String,
    job: String,
    done: u64,
    job_detail: Option<JobRecord>,
}

struct NodeCtx {
    name: String,
    root: PathBuf,
    max_gb: f64,
    user_idle_min: f64,
    ignore_user_idle: bool,
    self_exe_sha: String,
    tools_dir: Option<PathBuf>,
    started_at: f64,
    store: Arc<dyn FarmStore>,
    state: Mutex<LiveState>,
    remove_on_exit: AtomicBool,
    stop_all: AtomicBool,
    in_flight_slips: Mutex<BTreeSet<String>>,
}

impl NodeCtx {
    fn exes_dir(&self) -> PathBuf {
        self.root.join("exes")
    }
    fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }
    fn work_dir(&self) -> PathBuf {
        self.root.join("work")
    }
    fn retained_dir(&self) -> PathBuf {
        self.root.join("retained")
    }
    fn shader_cache_dir(&self) -> PathBuf {
        self.root.join("shader-cache")
    }

    fn protected_paths(&self) -> Vec<PathBuf> {
        self.tools_dir
            .as_deref()
            .filter(|d| is_contained_in(d, &self.root))
            .map(collect_dir_files)
            .unwrap_or_default()
    }

    fn cached_exes(&self) -> Vec<String> {
        let mut out = vec![self.self_exe_sha[..12.min(self.self_exe_sha.len())].to_owned()];
        if let Ok(rd) = fs::read_dir(self.exes_dir()) {
            for e in rd.flatten() {
                if e.path().join("rendom.exe").is_file() || e.path().join("rendom").is_file() {
                    let n = e.file_name().to_string_lossy().into_owned();
                    let short = n[..12.min(n.len())].to_owned();
                    if !out.contains(&short) {
                        out.push(short);
                    }
                }
            }
        }
        out.sort();
        out
    }

    fn publish_state(&self, override_time: Option<f64>) {
        let g = query_gpu();
        let uidle = get_user_idle_s();
        let (st_str, reason, job, done, jd) = {
            let s = self.state.lock().unwrap();
            (
                s.state.clone(),
                s.reason.clone(),
                s.job.clone(),
                s.done,
                s.job_detail.clone(),
            )
        };
        let hb = NodeHeartbeat {
            name: self.name.clone(),
            time: override_time.unwrap_or_else(now_secs),
            state: st_str.clone(),
            reason: reason.clone(),
            job,
            done,
            card: [g.vram_free_mb, g.gpu_util_pct as u64, g.temp_c as u64],
            card_detail: g,
            job_detail: jd.clone(),
            disk_free_gb: disk_free_gb(&self.root),
            farm_dir_gb: ((dir_size_bytes(&self.root) as f64 / (1024.0 * 1024.0 * 1024.0)) * 1000.0).round() / 1000.0,
            farm_cap_gb: self.max_gb,
            user_idle_s: uidle,
            exes_cached: self.cached_exes(),
            self_exe_sha256: self.self_exe_sha.clone(),
            warm: true,
        };
        if let Ok(bytes) = serde_json::to_vec(&hb) {
            let _ = self.store.put_bytes(&format!("state/{}.json", self.name), &bytes);
        }
        if let Some(j) = jd
            && let Ok(bytes) = serde_json::to_vec(&j)
        {
            let _ = self.store.put_bytes(&format!("progress/{}.json", j.id), &bytes);
        }
    }

    fn check_shutdown(&self) -> bool {
        let Ok(Some(bytes)) = self.store.get_bytes("control/shutdown.json") else {
            return false;
        };
        let Ok(notice) = serde_json::from_slice::<ShutdownNotice>(&bytes) else {
            return false;
        };
        if notice.time >= self.started_at - 5.0
            && (notice.targets.iter().any(|t| t == "all")
                || notice.targets.iter().any(|t| t == &self.name))
        {
            if notice.remove_folders {
                self.remove_on_exit.store(true, Ordering::Release);
            }
            return true;
        }
        false
    }

    fn is_cancelled(&self, job_id: &str) -> bool {
        if self.root.join("STOP").exists() || self.check_shutdown() {
            return true;
        }
        self.store
            .head_size(&format!("cancel/{job_id}.json"))
            .ok()
            .flatten()
            .is_some()
    }

    /// Quiet-card check run ONCE at the start of a warm session (3 samples, 1 s apart).
    fn card_ready_reason(&self, min_vram_mb: u64) -> String {
        if disk_free_gb(&self.root) < 15.0 {
            return format!("low_disk({:.1}GB)", disk_free_gb(&self.root));
        }
        if !self.ignore_user_idle {
            match get_user_idle_s() {
                None => return "user_idle_unknown".into(),
                Some(u) if u < self.user_idle_min => return format!("user_active({u:.0}s)"),
                _ => {}
            }
        }
        for i in 0..3 {
            let g = query_gpu();
            if g.vram_total_mb == 0 {
                return "gpu_query_failed".into();
            }
            let used_share = g.vram_used_mb as f64 / g.vram_total_mb as f64;
            if g.gpu_util_pct >= 20 {
                return format!("gpu_busy({}%)", g.gpu_util_pct);
            }
            if used_share >= 0.65 {
                return format!("vram_high({:.0}%)", used_share * 100.0);
            }
            if g.vram_free_mb < min_vram_mb {
                return format!("vram_low({}MB<{}MB)", g.vram_free_mb, min_vram_mb);
            }
            if i < 2 {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        String::new()
    }

    fn wait_for_idle_card(&self, job_id: &str, min_vram_mb: u64, wait_limit_s: u64) -> String {
        let deadline = Instant::now() + Duration::from_secs(wait_limit_s);
        loop {
            if self.is_cancelled(job_id) {
                return "cancelled".into();
            }
            let reason = self.card_ready_reason(min_vram_mb);
            if reason.is_empty() {
                return String::new();
            }
            {
                let mut s = self.state.lock().unwrap();
                s.state = "paused".into();
                s.reason = format!("waiting:{reason}");
            }
            if Instant::now() >= deadline {
                return format!("wait_timeout:{reason}");
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    }

    fn stage_files(&self, files: &BTreeMap<String, String>, job_work: &Path) -> Result<usize, Error> {
        if files.is_empty() {
            return Ok(0);
        }
        let mut missing_shas: BTreeSet<String> = BTreeSet::new();
        for sha in files.values() {
            if !self.cache_dir().join(sha).is_file() {
                missing_shas.insert(sha.clone());
            }
        }
        if !missing_shas.is_empty() {
            let mut incoming = 0u64;
            for sha in &missing_shas {
                if let Some(sz) = self.store.head_size(&format!("files/{sha}"))? {
                    incoming = incoming.saturating_add(sz);
                }
            }
            let protect = self.protected_paths();
            enforce_disk_cap(&self.root, self.max_gb, &protect, incoming)?;
        }

        let mut downloaded = 0usize;
        for (rel, sha) in files {
            let cached = self.cache_dir().join(sha);
            if !cached.is_file() {
                let part = self.cache_dir().join(format!("{sha}.part.{}", std::process::id()));
                let ok = self.store.get_file(&format!("files/{sha}"), &part)?;
                if !ok {
                    let _ = fs::remove_file(&part);
                    return Err(Error::new(
                        Failure::NotFound,
                        "farm.missing_object",
                        format!("store missing asset {rel} ({})", &sha[..12]),
                        "re-submit the job",
                    ));
                }
                let got = sha256_file_hex(&part)?;
                if got != *sha {
                    let _ = fs::remove_file(&part);
                    return Err(Error::new(
                        Failure::Engine,
                        "farm.digest_mismatch",
                        format!("hash mismatch fetching {rel}"),
                        "re-submit the job",
                    ));
                }
                rendom_files::replace(&part, &cached).map_err(|e| {
                    let _ = fs::remove_file(&part);
                    Error::new(Failure::Engine, "farm.io", format!("cache place failed: {e}"), "check disk")
                })?;
                downloaded += 1;
            }
            let dst = job_work.join(rel);
            if !is_contained_in(&dst, job_work) {
                return Err(Error::new(
                    Failure::Refused,
                    "farm.unsafe_path",
                    format!("staged file \"{rel}\" escaped work folder"),
                    "check scene paths",
                ));
            }
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p).map_err(|e| {
                    Error::new(Failure::Engine, "farm.io", format!("mkdir failed: {e}"), "check disk")
                })?;
            }
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
            if fs::hard_link(&cached, &dst).is_err() {
                fs::copy(&cached, &dst).map_err(|e| {
                    Error::new(Failure::Engine, "farm.io", format!("copy failed for {rel}: {e}"), "check disk")
                })?;
            }
        }
        Ok(downloaded)
    }

    fn is_exe_allowed(&self, sha: &str) -> bool {
        if sha.eq_ignore_ascii_case(&self.self_exe_sha) {
            return true;
        }
        let reg = load_allowed(&self.root);
        reg.exes.iter().any(|e| e.sha256.eq_ignore_ascii_case(sha))
    }

    fn ensure_pinned_exe(&self, exe_sha: &str) -> Result<PathBuf, Error> {
        if exe_sha.eq_ignore_ascii_case(&self.self_exe_sha) {
            return std::env::current_exe().map_err(|e| {
                Error::new(Failure::Engine, "farm.io", format!("cannot resolve self exe: {e}"), "retry")
            });
        }
        if !self.is_exe_allowed(exe_sha) {
            let short = &exe_sha[..12.min(exe_sha.len())];
            return Err(Error::new(
                Failure::Refused,
                "farm.exe_not_allowed",
                format!("program digest {exe_sha} is not in local allowlist on {}", self.name),
                format!(
                    "ask {}'s agent to run: rendom farm allow add --dir {} --sha {exe_sha} --label build-{short}",
                    self.name,
                    self.root.display()
                ),
            ));
        }
        let bin_name = if cfg!(windows) { "rendom.exe" } else { "rendom" };
        let target = self.exes_dir().join(exe_sha).join(bin_name);
        if target.is_file() && sha256_file_hex(&target).ok().as_deref() == Some(exe_sha) {
            return Ok(target);
        }
        let key = format!("exes/{exe_sha}/{bin_name}");
        let sz = self.store.head_size(&key)?.ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "farm.missing_exe",
                format!("store missing pinned binary {key}"),
                "re-submit job",
            )
        })?;
        let protect = self.protected_paths();
        enforce_disk_cap(&self.root, self.max_gb, &protect, sz)?;
        if let Some(p) = target.parent() {
            fs::create_dir_all(p).map_err(|e| {
                Error::new(Failure::Engine, "farm.io", format!("mkdir exes failed: {e}"), "check disk")
            })?;
        }
        let part = target.with_extension("part");
        self.store.get_file(&key, &part)?;
        let got = sha256_file_hex(&part)?;
        if got != exe_sha {
            let _ = fs::remove_file(&part);
            return Err(Error::new(
                Failure::Engine,
                "farm.digest_mismatch",
                format!("downloaded binary digest mismatch ({})", &got[..12]),
                "re-upload binary",
            ));
        }
        rendom_files::replace(&part, &target).map_err(|e| {
            let _ = fs::remove_file(&part);
            Error::new(Failure::Engine, "farm.io", format!("place exe failed: {e}"), "check disk")
        })?;
        Ok(target)
    }

    fn list_ready_slips(&self) -> Vec<(String, JobSlip)> {
        let Ok(objs) = self.store.list_prefix(&format!("jobs/{}/", self.name)) else {
            return Vec::new();
        };
        let in_flight = self.in_flight_slips.lock().unwrap().clone();
        let mut slips = Vec::new();
        for o in objs {
            if !o.key.ends_with(".json") || in_flight.contains(&o.key) {
                continue;
            }
            if let Ok(Some(bytes)) = self.store.get_bytes(&o.key)
                && let Ok(slip) = serde_json::from_slice::<JobSlip>(&bytes)
            {
                slips.push((o.key, slip));
            }
        }
        // Higher priority first (`rendom farm first`), then earliest submission time.
        slips.sort_by(|a, b| {
            b.1.priority
                .cmp(&a.1.priority)
                .then_with(|| {
                    a.1.submitted_at
                        .partial_cmp(&b.1.submitted_at)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.0.cmp(&b.0))
        });
        slips
    }

    fn finish_error(&self, slip_key: &str, job_id: &str, status: &str, reason: String, wall_s: f64) {
        self.finish_error_tails(slip_key, job_id, status, reason, wall_s, String::new(), String::new());
    }

    fn finish_error_err(
        &self,
        slip_key: &str,
        job_id: &str,
        command_label: &str,
        status: &str,
        err: &Error,
        wall_s: f64,
    ) {
        let env_json = serde_json::json!({
            "command": command_label,
            "ok": false,
            "error": {
                "code": err.code,
                "message": err.message,
                "next": err.next,
            }
        })
        .to_string();
        self.finish_error_tails(slip_key, job_id, status, err.message.clone(), wall_s, env_json, String::new());
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_error_tails(
        &self,
        slip_key: &str,
        job_id: &str,
        status: &str,
        reason: String,
        wall_s: f64,
        stdout_tail: String,
        stderr_tail: String,
    ) {
        let done = DoneManifest {
            job_id: job_id.to_owned(),
            machine: self.name.clone(),
            status: status.to_owned(),
            reason: reason.clone(),
            exit_code: -1,
            wall_s,
            gpu_ms: 0.0,
            upload_s: 0.0,
            warm_reused: false,
            new_files: 0,
            files: Vec::new(),
            stdout_tail,
            stderr_tail,
        };
        if let Ok(body) = serde_json::to_vec(&done) {
            let _ = self.store.put_bytes(&format!("done/{job_id}.json"), &body);
        }
        let _ = self.store.delete(slip_key);
        let _ = self.store.delete(&format!("cancel/{job_id}.json"));
        let _ = self.store.delete(&format!("progress/{job_id}.json"));
        {
            let mut s = self.state.lock().unwrap();
            s.state = "free".into();
            s.reason.clear();
            s.job.clear();
            s.job_detail = None;
        }
        self.publish_state(None);
        log("farm", format!("job {job_id} -> {status} ({wall_s:.1}s) {reason}"));
    }
}

/// Entry point for `rendom farm node`.
pub fn run_node(opts: NodeOptions, store: Arc<dyn FarmStore>) -> Result<i32, Error> {
    if !is_valid_node_name(&opts.name) {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_name",
            format!("invalid node name \"{}\"", opts.name),
            "use 1..24 letters, digits, '-' or '_' (for example: a, b, c)",
        ));
    }
    fs::create_dir_all(&opts.root).map_err(|e| {
        Error::new(
            Failure::Engine,
            "farm.io",
            format!("cannot create farm folder {}: {e}", opts.root.display()),
            "choose a writable data folder with --dir",
        )
    })?;
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(opts.root.join("farm.lock"))
        .map_err(|e| Error::new(Failure::Engine, "farm.lock", format!("cannot open farm.lock: {e}"), "check permissions"))?;
    if lock_file.try_lock_exclusive().is_err() {
        return Err(Error::new(
            Failure::Refused,
            "farm.already_running",
            format!("another farm node already owns {}", opts.root.display()),
            "stop the existing node first or pick another folder",
        ));
    }

    let self_exe = std::env::current_exe().map_err(|e| {
        Error::new(Failure::Engine, "farm.io", format!("cannot locate current binary: {e}"), "retry")
    })?;
    let self_exe_sha = sha256_file_hex(&self_exe)?;

    // Persist any CLI --allow-exe / --allow-tools pins into local allowed.json alongside self digest.
    let _ = add_allowed_digest(&opts.root, "exe", &self_exe_sha, "self");
    for h in &opts.allow_exes {
        if is_valid_sha256(&h.to_ascii_lowercase()) {
            let _ = add_allowed_digest(&opts.root, "exe", h, "cli-pin");
        }
    }
    for h in &opts.allow_tools {
        if is_valid_sha256(&h.to_ascii_lowercase()) {
            let _ = add_allowed_digest(&opts.root, "tools", h, "cli-pin");
        }
    }

    for sub in ["exes", "cache", "work", "retained", "shader-cache"] {
        let _ = fs::create_dir_all(opts.root.join(sub));
    }
    cleanup_work_on_startup(&opts.root);
    let resolved_tools = resolve_node_tools_dir(&opts.root, opts.tools_dir.as_deref(), Some(&self_exe));
    // Keep RENDOM_CACHE (and resolved RENDOM_TOOLS) locked inside our single farm folder.
    // SAFETY: set once at node startup before worker threads spawn.
    unsafe {
        std::env::set_var("RENDOM_CACHE", opts.root.join("shader-cache"));
        if let Some(tdir) = &resolved_tools {
            std::env::set_var("RENDOM_TOOLS", tdir);
        }
    }

    let ctx = Arc::new(NodeCtx {
        name: opts.name.clone(),
        root: opts.root.clone(),
        max_gb: opts.max_gb.min(29.0),
        user_idle_min: opts.user_idle_min,
        ignore_user_idle: opts.ignore_user_idle,
        self_exe_sha: self_exe_sha.clone(),
        tools_dir: resolved_tools.clone(),
        started_at: now_secs(),
        store: store.clone(),
        state: Mutex::new(LiveState {
            state: "free".into(),
            reason: String::new(),
            job: String::new(),
            done: 0,
            job_detail: None,
        }),
        remove_on_exit: AtomicBool::new(false),
        stop_all: AtomicBool::new(false),
        in_flight_slips: Mutex::new(BTreeSet::new()),
    });

    // Heartbeat thread (5 s while busy, 15 s while free)
    let hb_ctx = ctx.clone();
    let hb_handle = std::thread::Builder::new()
        .name("farm-heartbeat".into())
        .spawn(move || {
            while !hb_ctx.stop_all.load(Ordering::Acquire) {
                hb_ctx.publish_state(None);
                let busy = hb_ctx.state.lock().unwrap().state == "busy";
                let wait_ms = if busy { 5000 } else { 15000 };
                let steps = wait_ms / 500;
                for _ in 0..steps {
                    if hb_ctx.stop_all.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(500));
                }
            }
        })
        .expect("spawn heartbeat");

    let uploader = BackgroundUploader::start(store.clone());
    let mut warm_engine = WarmEngine::default();
    let idle_limit = Duration::from_secs_f64((opts.idle_hours * 3600.0).max(60.0));
    let mut last_activity = Instant::now();

    let tools_note = resolved_tools
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "MISSING".into());
    log(
        "farm",
        format!(
            "warm node {} ready in {} (cap={:.1} GB, idle_exit={:.1}h, self={}, tools={tools_note})",
            opts.name,
            opts.root.display(),
            ctx.max_gb,
            opts.idle_hours,
            &self_exe_sha[..12]
        ),
    );
    if resolved_tools.is_none() {
        log(
            "farm",
            format!(
                "warning: shader compiler not found under {}; uncached shaders will fail with tools.missing",
                opts.root.display()
            ),
        );
    }

    if opts.once {
        ctx.publish_state(None);
        if let Some((slip_key, slip)) = ctx.list_ready_slips().into_iter().next() {
            handle_slip(&ctx, &mut warm_engine, &uploader, slip_key, slip);
            let protect = ctx.protected_paths();
            let _ = enforce_disk_cap(&ctx.root, ctx.max_gb, &protect, 0);
        }
    } else {
        while last_activity.elapsed() < idle_limit && !opts.root.join("STOP").exists() {
            if ctx.check_shutdown() {
                log("farm", "received farm shutdown notice");
                break;
            }
            let slips = ctx.list_ready_slips();
            if let Some((slip_key, slip)) = slips.into_iter().next() {
                last_activity = Instant::now();
                handle_slip(&ctx, &mut warm_engine, &uploader, slip_key, slip);
                let protect = ctx.protected_paths();
                let _ = enforce_disk_cap(&ctx.root, ctx.max_gb, &protect, 0);
            } else {
                std::thread::sleep(Duration::from_millis(400));
            }
        }
    }

    uploader.flush();
    ctx.stop_all.store(true, Ordering::Release);
    let _ = hb_handle.join();
    {
        let mut s = ctx.state.lock().unwrap();
        s.state = "ended".into();
        s.reason = if ctx.remove_on_exit.load(Ordering::Acquire) {
            "shutdown_removed".into()
        } else if opts.root.join("STOP").exists() {
            "stop_file".into()
        } else {
            "idle_exit".into()
        };
        s.job.clear();
        s.job_detail = None;
    }
    ctx.publish_state(Some(0.0));
    let remove = ctx.remove_on_exit.load(Ordering::Acquire);
    drop(lock_file);
    if remove {
        schedule_self_remove(&opts.root);
    }
    log("farm", "node stopped cleanly");
    Ok(0)
}

fn handle_slip(
    ctx: &Arc<NodeCtx>,
    warm_engine: &mut WarmEngine,
    uploader: &BackgroundUploader,
    slip_key: String,
    slip: JobSlip,
) {
    let t0 = Instant::now();
    if let Err(e) = validate_job_slip(&slip) {
        let safe_id = if super::guard::is_valid_id(&slip.job_id) {
            slip.job_id.clone()
        } else {
            format!("invalid_{}", now_ms())
        };
        ctx.finish_error(&slip_key, &safe_id, "failed", e.message, 0.0);
        return;
    }
    if ctx.is_cancelled(&slip.job_id) {
        ctx.finish_error(&slip_key, &slip.job_id, "cancelled", "cancelled_before_start".into(), 0.0);
        return;
    }

    // Probe quiet card ONCE at the start of the job/session (not between consecutive warm blocks!).
    let wait_fail = ctx.wait_for_idle_card(&slip.job_id, slip.min_vram_mb, slip.wait_idle_s);
    if !wait_fail.is_empty() {
        let status = if wait_fail == "cancelled" { "cancelled" } else { "paused" };
        ctx.finish_error(
            &slip_key,
            &slip.job_id,
            status,
            wait_fail,
            t0.elapsed().as_secs_f64(),
        );
        return;
    }

    if is_warm_render_slip(&slip, &ctx.self_exe_sha) {
        run_warm_session_chain(ctx, warm_engine, uploader, slip_key, slip);
    } else {
        run_pinned_subprocess(ctx, uploader, slip_key, slip);
    }
}

/// Runs one or more consecutive compatible render/frame blocks inside ONE live warm `Renderer`,
/// handing finished PNGs straight to `BackgroundUploader` and chaining the next matching slip
/// with zero cold starts and zero inter-block idle-probe sleeps.
fn run_warm_session_chain(
    ctx: &Arc<NodeCtx>,
    warm_engine: &mut WarmEngine,
    uploader: &BackgroundUploader,
    first_slip_key: String,
    first_slip: JobSlip,
) {
    let scene_rel = first_slip.scene.clone().unwrap();
    let time_rel = first_slip.time.clone();
    let quality_name = first_slip.quality.clone().unwrap();
    let samples = first_slip.samples;
    let memory = first_slip.memory;
    let scene_sha = first_slip.files.get(&scene_rel).cloned().unwrap_or_default();
    let time_sha = time_rel
        .as_deref()
        .and_then(|t| first_slip.files.get(t))
        .cloned()
        .unwrap_or_default();
    let session_key = SessionKey {
        scene_sha: scene_sha.clone(),
        time_sha: time_sha.clone(),
        quality: quality_name.clone(),
        samples,
        memory,
    };

    // Stage scene once into a session work directory; each block writes into its own `_out_<job_id>`.
    let session_work = ctx.work_dir().join(format!("sess_{}", first_slip.job_id));
    if !is_contained_in(&session_work, &ctx.work_dir()) {
        ctx.finish_error(&first_slip_key, &first_slip.job_id, "failed", "work dir containment failed".into(), 0.0);
        return;
    }
    let _ = fs::remove_dir_all(&session_work);
    if let Err(e) = fs::create_dir_all(&session_work) {
        ctx.finish_error(&first_slip_key, &first_slip.job_id, "failed", format!("mkdir: {e}"), 0.0);
        return;
    }
    let new_files = match ctx.stage_files(&first_slip.files, &session_work) {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_dir_all(&session_work);
            ctx.finish_error(&first_slip_key, &first_slip.job_id, "failed", e.message, 0.0);
            return;
        }
    };

    // Continuous background watchdog for the entire warm chain (checks every 1.5 s; never sleeps between blocks!)
    let stop_flag = Arc::new(AtomicBool::new(false));
    let watchdog_done = Arc::new(AtomicBool::new(false));
    let abort_reason = Arc::new(Mutex::new((String::new(), String::new()))); // (status, reason)
    let active_job_id = Arc::new(Mutex::new(first_slip.job_id.clone()));
    let active_timeout_s = Arc::new(AtomicU64::new(first_slip.timeout_s));
    let active_block_start_ms = Arc::new(AtomicU64::new(now_ms()));
    let frames_done_counter = Arc::new(AtomicU64::new(0));

    let base_apps = query_compute_apps();
    let self_pid = std::process::id();
    let mut rt_guard = RuntimeGuard::new(self_pid, base_apps);

    let wd_ctx = ctx.clone();
    let wd_stop = stop_flag.clone();
    let wd_done = watchdog_done.clone();
    let wd_abort = abort_reason.clone();
    let wd_jid = active_job_id.clone();
    let wd_timeout = active_timeout_s.clone();
    let wd_bstart = active_block_start_ms.clone();
    let wd_fcnt = frames_done_counter.clone();

    let watchdog = std::thread::Builder::new()
        .name("farm-watchdog".into())
        .spawn(move || {
            let mut tick = 0u64;
            while !wd_done.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1500));
                if wd_done.load(Ordering::Acquire) {
                    break;
                }
                tick += 1;
                let jid = wd_jid.lock().unwrap().clone();
                let elapsed_s = now_ms().saturating_sub(wd_bstart.load(Ordering::Acquire)) as f64 / 1000.0;
                if let Some((ab_st, ab_why)) = rt_guard.check(
                    &wd_ctx,
                    &jid,
                    elapsed_s,
                    wd_timeout.load(Ordering::Acquire),
                    tick,
                ) {
                    *wd_abort.lock().unwrap() = (ab_st, ab_why);
                    wd_stop.store(true, Ordering::Release);
                    break;
                }
                // Update live frame progress for heartbeats & UI
                let fdone = wd_fcnt.load(Ordering::Relaxed);
                let mut s = wd_ctx.state.lock().unwrap();
                if let Some(jd) = &mut s.job_detail {
                    jd.done = fdone;
                    jd.frames_done = fdone;
                    jd.updated_at_ms = now_ms();
                    if fdone > 0 && elapsed_s > 0.3 {
                        let fps = fdone as f64 / elapsed_s;
                        jd.rate_fps = Some((fps * 1000.0).round() / 1000.0);
                        if jd.frames_total > fdone {
                            jd.seconds_left = Some((((jd.frames_total - fdone) as f64 / fps) * 10.0).round() / 10.0);
                        } else {
                            jd.seconds_left = Some(0.0);
                        }
                    }
                }
            }
        })
        .expect("spawn farm-watchdog");

    let cur_meta = Arc::new(Mutex::new((first_slip_key.clone(), first_slip.clone(), false, new_files)));
    ctx.in_flight_slips.lock().unwrap().insert(first_slip_key.clone());

    let set_live_job = |s: &JobSlip, reused: bool| {
        frames_done_counter.store(0, Ordering::Relaxed);
        *active_job_id.lock().unwrap() = s.job_id.clone();
        active_timeout_s.store(s.timeout_s, Ordering::Release);
        active_block_start_ms.store(now_ms(), Ordering::Release);
        let mut st = ctx.state.lock().unwrap();
        st.state = "busy".into();
        st.reason = if reused { "running_warm".into() } else { "running".into() };
        st.job = s.job_id.clone();
        st.job_detail = Some(JobRecord {
            id: s.parent_id.clone().unwrap_or_else(|| s.job_id.clone()),
            kind: s.args.first().cloned().unwrap_or_else(|| "render".into()),
            by: s.by.clone(),
            what: if s.what.is_empty() { s.scene_label.clone() } else { s.what.clone() },
            object: None,
            scene: s.scene_label.clone(),
            quality: s.quality.clone().unwrap_or_default(),
            command: s.command_label.clone(),
            state: "running".into(),
            machines: vec![ctx.name.clone()],
            done: 0,
            total: s.frames.len() as u64,
            frames_done: 0,
            frames_total: s.frames.len() as u64,
            rate_fps: None,
            seconds_left: None,
            priority: s.priority,
            last_good_kept: true,
            started_at_ms: now_ms(),
            updated_at_ms: now_ms(),
            stage_s: None,
            render_s: None,
            fetch_s: None,
            error: None,
        });
    };

    set_live_job(&first_slip, false);
    ctx.publish_state(None);
    log(
        "farm",
        format!(
            "warm start {} ({}, {}f, new_files={})",
            first_slip.job_id,
            first_slip.command_label,
            first_slip.frames.len(),
            new_files
        ),
    );

    let first_out = ctx.work_dir().join(format!("out_{}", first_slip.job_id));
    let scene_abs = session_work.join(&scene_rel);
    let time_abs = time_rel.as_deref().map(|t| session_work.join(t));

    // Resolved containment checks for warm scene, time, and output directories.
    if !is_contained_in(&first_out, &ctx.work_dir())
        || !is_contained_in(&scene_abs, &session_work)
        || !scene_abs.is_file()
        || time_abs
            .as_ref()
            .is_some_and(|t| !is_contained_in(t, &session_work) || !t.is_file())
    {
        watchdog_done.store(true, Ordering::Release);
        let _ = watchdog.join();
        let _ = fs::remove_dir_all(&session_work);
        ctx.in_flight_slips.lock().unwrap().remove(&first_slip_key);
        ctx.finish_error(
            &first_slip_key,
            &first_slip.job_id,
            "failed",
            "warm session path failed resolved containment".into(),
            0.0,
        );
        return;
    }

    let chain_res = run_warm_chain(
        warm_engine,
        &scene_abs,
        time_abs.as_deref(),
        &quality_name,
        samples,
        memory,
        first_slip.frames.clone(),
        first_out,
        &stop_flag,
        &frames_done_counter,
        |summary| {
            let (skey, slip_now, reused, nf) = cur_meta.lock().unwrap().clone();
            let (ab_status, ab_reason) = abort_reason.lock().unwrap().clone();
            let (status, reason) = if !ab_status.is_empty() {
                (ab_status, ab_reason)
            } else if summary.stopped_early {
                ("paused".into(), "stopped_early".into())
            } else {
                ("done".into(), String::new())
            };
            let out_dir = ctx.work_dir().join(format!("out_{}", slip_now.job_id));
            let ctx_done = ctx.clone();
            let skey_done = skey.clone();
            let jid_log = slip_now.job_id.clone();
            let draw_s = summary.draw_wall_s;
            let gpu_ms = summary.gpu_ms;
            let status_log = status.clone();
            uploader.submit(UploadBlockTask {
                job_id: slip_now.job_id.clone(),
                slip_key: skey,
                machine: ctx.name.clone(),
                out_dir,
                retained_root: ctx.retained_dir(),
                work_dir_to_remove: None,
                files: summary.written_files,
                draw_wall_s: draw_s,
                gpu_ms,
                warm_reused: reused,
                new_files: nf,
                status,
                reason,
                on_complete: Box::new(move |n_sent| {
                    ctx_done.in_flight_slips.lock().unwrap().remove(&skey_done);
                    ctx_done.state.lock().unwrap().done += n_sent;
                    log(
                        "farm",
                        format!(
                            "block {jid_log} uploaded ({n_sent}f, draw={draw_s:.2}s, gpu={gpu_ms:.0}ms, warm={reused}, {status_log})"
                        ),
                    );
                }),
            });
            Ok(())
        },
        || {
            // Immediately check for the next matching slip (up to 4 s linger so pipelined slips hit warm!)
            let linger = Instant::now() + Duration::from_secs(4);
            while Instant::now() < linger && !stop_flag.load(Ordering::Acquire) {
                for (next_key, next_slip) in ctx.list_ready_slips() {
                    if validate_job_slip(&next_slip).is_err() || !is_warm_render_slip(&next_slip, &ctx.self_exe_sha) {
                        continue;
                    }
                    let ns_rel = next_slip.scene.as_deref().unwrap_or("");
                    let nt_rel = next_slip.time.as_deref();
                    let next_skey = SessionKey {
                        scene_sha: next_slip.files.get(ns_rel).cloned().unwrap_or_default(),
                        time_sha: nt_rel
                            .and_then(|t| next_slip.files.get(t))
                            .cloned()
                            .unwrap_or_default(),
                        quality: next_slip.quality.clone().unwrap_or_default(),
                        samples: next_slip.samples,
                        memory: next_slip.memory,
                    };
                    if next_skey == session_key && next_slip.files == first_slip.files {
                        if ctx.is_cancelled(&next_slip.job_id) {
                            ctx.finish_error(&next_key, &next_slip.job_id, "cancelled", "cancelled_before_start".into(), 0.0);
                            continue;
                        }
                        let next_out = ctx.work_dir().join(format!("out_{}", next_slip.job_id));
                        if !is_contained_in(&next_out, &ctx.work_dir()) {
                            ctx.finish_error(
                                &next_key,
                                &next_slip.job_id,
                                "failed",
                                "chained output dir failed containment".into(),
                                0.0,
                            );
                            continue;
                        }
                        ctx.in_flight_slips.lock().unwrap().insert(next_key.clone());
                        let next_frames = next_slip.frames.clone();
                        set_live_job(&next_slip, true);
                        *cur_meta.lock().unwrap() = (next_key, next_slip, true, 0);
                        return Some((next_frames, next_out));
                    }
                    // A different job is waiting; exit warm session so outer loop picks it up cleanly.
                    return None;
                }
                std::thread::sleep(Duration::from_millis(120));
            }
            None
        },
    );

    watchdog_done.store(true, Ordering::Release);
    let _ = watchdog.join();
    let _ = fs::remove_dir_all(&session_work);

    if let Err(e) = chain_res {
        let (skey, slip_now, _, _) = cur_meta.lock().unwrap().clone();
        ctx.in_flight_slips.lock().unwrap().remove(&skey);
        ctx.finish_error_err(&skey, &slip_now.job_id, &slip_now.command_label, "failed", &e, 0.0);
    } else {
        let last_jid = {
            let mut s = ctx.state.lock().unwrap();
            let prev = s.job_detail.as_ref().map(|j| j.id.clone());
            s.state = "free".into();
            s.reason.clear();
            s.job.clear();
            s.job_detail = None;
            prev
        };
        if let Some(jid) = last_jid {
            let _ = ctx.store.delete(&format!("progress/{jid}.json"));
        }
    }
    // Release GPU device and shader/mesh caches immediately when a warm session ends so idle
    // peer machines hold zero farm VRAM.
    warm_engine.clear_gpu();
    ctx.publish_state(None);
}

/// Shared continuous runtime guard used by both warm in-process sessions and pinned subprocesses.
struct RuntimeGuard {
    own_pid: u32,
    base_apps: BTreeMap<u32, String>,
    prev_cpu: BTreeMap<u32, f64>,
    foreign_cpu_streak: BTreeMap<u32, u32>,
    vram_hi: u32,
}

impl RuntimeGuard {
    fn new(own_pid: u32, base_apps: BTreeMap<u32, String>) -> Self {
        let mut prev_cpu = BTreeMap::new();
        for (&pid, pname) in &base_apps {
            if pid == own_pid || pname.to_ascii_lowercase().contains("dwm") {
                continue;
            }
            if let Some(ct) = get_proc_cpu_seconds(pid) {
                prev_cpu.insert(pid, ct);
            }
        }
        Self {
            own_pid,
            base_apps,
            prev_cpu,
            foreign_cpu_streak: BTreeMap::new(),
            vram_hi: 0,
        }
    }

    fn check(
        &mut self,
        ctx: &NodeCtx,
        job_id: &str,
        elapsed_s: f64,
        timeout_s: u64,
        tick: u64,
    ) -> Option<(String, String)> {
        if elapsed_s > timeout_s as f64 {
            return Some(("timeout".into(), format!("exceeded_{timeout_s}s")));
        }
        if ctx.root.join("STOP").exists() {
            return Some(("cancelled".into(), "local_stop_file".into()));
        }
        if tick % 2 == 0 {
            if ctx.check_shutdown() {
                return Some(("cancelled".into(), "farm_shutdown".into()));
            }
            if ctx.is_cancelled(job_id) {
                return Some(("cancelled".into(), "remote_cancel".into()));
            }
        }
        if !ctx.ignore_user_idle {
            match get_user_idle_s() {
                None => return Some(("paused".into(), "user_idle_unknown".into())),
                Some(u) if u < 5.0 => return Some(("paused".into(), format!("user_active({u:.1}s)"))),
                _ => {}
            }
        }
        let g = query_gpu();
        if g.vram_total_mb > 0 && (g.vram_used_mb as f64 / g.vram_total_mb as f64) > 0.80 {
            self.vram_hi += 1;
            if self.vram_hi >= 2 {
                return Some((
                    "paused".into(),
                    format!("vram_over_80pct({}/{}MB)", g.vram_used_mb, g.vram_total_mb),
                ));
            }
        } else {
            self.vram_hi = 0;
        }
        let cur_apps = query_compute_apps();
        for (pid, pname) in &cur_apps {
            if *pid == self.own_pid || pname.to_ascii_lowercase().contains("dwm") {
                continue;
            }
            if !self.base_apps.contains_key(pid) {
                return Some(("paused".into(), format!("foreign_gpu_pid:{pid}")));
            }
        }
        for (&pid, prev) in self.prev_cpu.iter_mut() {
            if let Some(cur) = get_proc_cpu_seconds(pid) {
                let delta = cur - *prev;
                *prev = cur;
                if delta > 0.45 {
                    let c = self.foreign_cpu_streak.entry(pid).or_insert(0);
                    *c += 1;
                    if *c >= 2 {
                        return Some(("paused".into(), format!("foreign_gpu_active:{pid}")));
                    }
                } else {
                    self.foreign_cpu_streak.insert(pid, 0);
                }
            }
        }
        None
    }
}

/// Guarded fallback executor for non-render subcommands (`doctor`, `check`) or jobs targeting
/// another locally pinned binary digest. Applies the exact same continuous runtime guard as warm
/// sessions (STOP, cancel, shutdown, user return, VRAM >80%, foreign GPU compute, timeout).
fn run_pinned_subprocess(
    ctx: &Arc<NodeCtx>,
    uploader: &BackgroundUploader,
    slip_key: String,
    slip: JobSlip,
) {
    let t0 = Instant::now();
    let exe = match ctx.ensure_pinned_exe(&slip.exe_sha256) {
        Ok(p) => p,
        Err(e) => {
            ctx.finish_error_err(
                &slip_key,
                &slip.job_id,
                &slip.command_label,
                "failed",
                &e,
                t0.elapsed().as_secs_f64(),
            );
            return;
        }
    };
    let job_work = ctx.work_dir().join(&slip.job_id);
    if !is_contained_in(&job_work, &ctx.work_dir()) {
        ctx.finish_error(&slip_key, &slip.job_id, "failed", "work dir containment failed".into(), 0.0);
        return;
    }
    let out_dir = job_work.join("_out");
    let tmp_dir = job_work.join("_tmp");
    let _ = fs::remove_dir_all(&job_work);
    if let Err(e) = fs::create_dir_all(&out_dir).and_then(|_| fs::create_dir_all(&tmp_dir)) {
        ctx.finish_error(&slip_key, &slip.job_id, "failed", format!("mkdir: {e}"), 0.0);
        return;
    }
    let new_files = match ctx.stage_files(&slip.files, &job_work) {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_dir_all(&job_work);
            ctx.finish_error(&slip_key, &slip.job_id, "failed", e.message, t0.elapsed().as_secs_f64());
            return;
        }
    };
    let args = match resolve_contained_args(&slip.args, &job_work, &out_dir) {
        Ok(a) => a,
        Err(e) => {
            let _ = fs::remove_dir_all(&job_work);
            ctx.finish_error(&slip_key, &slip.job_id, "failed", e.message, t0.elapsed().as_secs_f64());
            return;
        }
    };

    let stdout_log = job_work.join("_stdout.log");
    let stderr_log = job_work.join("_stderr.log");
    let Ok(fout) = fs::File::create(&stdout_log) else {
        let _ = fs::remove_dir_all(&job_work);
        ctx.finish_error(&slip_key, &slip.job_id, "failed", "cannot create stdout log".into(), 0.0);
        return;
    };
    let Ok(ferr) = fs::File::create(&stderr_log) else {
        let _ = fs::remove_dir_all(&job_work);
        ctx.finish_error(&slip_key, &slip.job_id, "failed", "cannot create stderr log".into(), 0.0);
        return;
    };

    let base_apps = query_compute_apps();
    let mut cmd = Command::new(&exe);
    cmd.args(&args)
        .current_dir(&job_work)
        .stdin(Stdio::null())
        .stdout(Stdio::from(fout))
        .stderr(Stdio::from(ferr));
    for (k, v) in &slip.env {
        cmd.env(k, v);
    }
    cmd.env("RENDOM_CACHE", ctx.shader_cache_dir());
    if let Some(tdir) = &ctx.tools_dir {
        cmd.env("RENDOM_TOOLS", tdir);
    }
    cmd.env("RENDOM_FARM_FROZEN", "1");
    cmd.env("TEMP", &tmp_dir);
    cmd.env("TMP", &tmp_dir);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_dir_all(&job_work);
            ctx.finish_error(&slip_key, &slip.job_id, "failed", format!("spawn failed: {e}"), t0.elapsed().as_secs_f64());
            return;
        }
    };
    let mut rt_guard = RuntimeGuard::new(child.id(), base_apps);
    {
        let mut s = ctx.state.lock().unwrap();
        s.state = "busy".into();
        s.reason = "running_subprocess".into();
        s.job = slip.job_id.clone();
    }
    ctx.publish_state(None);

    let mut aborted: Option<(String, String)> = None;
    let mut exit_code = -1i32;
    let mut tick = 0u64;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                exit_code = st.code().unwrap_or(-1);
                break;
            }
            Ok(None) => {}
            Err(_) => break,
        }
        std::thread::sleep(Duration::from_millis(1500));
        tick += 1;
        if let Some((ab_st, ab_why)) =
            rt_guard.check(ctx, &slip.job_id, t0.elapsed().as_secs_f64(), slip.timeout_s, tick)
        {
            let _ = child.kill();
            let _ = child.wait();
            aborted = Some((ab_st, ab_why));
            break;
        }
    }

    let wall_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let stdout_str = fs::read_to_string(&stdout_log).unwrap_or_default();
    let stderr_str = fs::read_to_string(&stderr_log).unwrap_or_default();

    if let Some((ab_status, ab_reason)) = aborted {
        let _ = fs::remove_dir_all(&job_work);
        ctx.finish_error(&slip_key, &slip.job_id, &ab_status, ab_reason, wall_s);
        return;
    }

    let mut produced = Vec::new();
    collect_produced_files(&out_dir, &mut produced);
    if exit_code == 0 && !produced.is_empty() {
        ctx.in_flight_slips.lock().unwrap().insert(slip_key.clone());
        let ctx2 = ctx.clone();
        let sk2 = slip_key.clone();
        uploader.submit(UploadBlockTask {
            job_id: slip.job_id.clone(),
            slip_key,
            machine: ctx.name.clone(),
            out_dir,
            retained_root: ctx.retained_dir(),
            work_dir_to_remove: Some(job_work),
            files: produced,
            draw_wall_s: wall_s,
            gpu_ms: 0.0,
            warm_reused: false,
            new_files,
            status: "done".into(),
            reason: String::new(),
            on_complete: Box::new(move |n| {
                ctx2.in_flight_slips.lock().unwrap().remove(&sk2);
                ctx2.state.lock().unwrap().done += n;
            }),
        });
    } else {
        let done = DoneManifest {
            job_id: slip.job_id.clone(),
            machine: ctx.name.clone(),
            status: if exit_code == 0 { "done".into() } else { "failed".into() },
            reason: if exit_code == 0 { String::new() } else { format!("exit_{exit_code}") },
            exit_code,
            wall_s,
            gpu_ms: 0.0,
            upload_s: 0.0,
            warm_reused: false,
            new_files,
            files: Vec::<OutputFileEntry>::new(),
            stdout_tail: tail_chars(&stdout_str, 8000),
            stderr_tail: tail_chars(&stderr_str, 4000),
        };
        let manifest_ok = serde_json::to_vec(&done)
            .ok()
            .and_then(|body| ctx.store.put_bytes(&format!("done/{}.json", slip.job_id), &body).ok())
            .is_some();
        if manifest_ok {
            let _ = ctx.store.delete(&slip_key);
            let _ = fs::remove_dir_all(&job_work);
        }
    }
    {
        let mut s = ctx.state.lock().unwrap();
        s.state = "free".into();
        s.reason.clear();
        s.job.clear();
        s.job_detail = None;
    }
    ctx.publish_state(None);
}

/// Cleans ephemeral `work/` scratch folders on node startup without touching `retained/`
/// unpublished recovery outputs.
pub(super) fn cleanup_work_on_startup(root: &Path) {
    if let Ok(rd) = fs::read_dir(root.join("work")) {
        for e in rd.flatten() {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

fn collect_produced_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_produced_files(&p, out);
        } else if p.is_file() && !name.ends_with(".part") && !name.ends_with(".tmp") {
            out.push(p);
        }
    }
}

fn tail_chars(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_owned()
    } else {
        let mut idx = s.len() - max;
        while !s.is_char_boundary(idx) {
            idx += 1;
        }
        s[idx..].to_owned()
    }
}

fn schedule_self_remove(root: &Path) {
    let Some(name) = root.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    if !name.to_ascii_lowercase().contains("farm") {
        return;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x00000008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
        let cmd = format!("timeout /t 2 /nobreak >nul & rmdir /s /q \"{}\"", root.display());
        let _ = Command::new("cmd")
            .args(["/c", &cmd])
            .current_dir(root.parent().unwrap_or(Path::new(".")))
            .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = fs::remove_dir_all(root);
    }
}
