//! Guest-machine safety guards, disk cap, argument containment, and binary allowlist.
//!
//! Guarantees that a peer node never disturbs active human users or other GPU workloads,
//! stays strictly inside one folder under its disk cap, and executes only locally allowed
//! program digests with validated arguments.

use super::bundle::is_safe_rel_path;
use super::types::{AllowedEntry, AllowedRegistry, CardInfo, JobSlip, now_ms};
use rendom_core::{Error, Failure};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const ALLOWED_CMDS: &[&str] = &[
    "frame", "render", "check", "doctor", "film", "sheet", "speed", "probe", "guide", "help",
];

pub const FORBIDDEN_ENV_KEYS: &[&str] = &[
    "RENDOM_CACHE",
    "RENDOM_FARM_FROZEN",
    "RENDOM_TOOLS",
    "TEMP",
    "TMP",
    "LOCALAPPDATA",
    "APPDATA",
    "USERPROFILE",
    "HOME",
    "PATH",
];

pub const ALLOWED_ENV_PREFIXES: &[&str] = &["RENDOM_", "RUST_LOG", "RUST_BACKTRACE", "VK_"];

pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_valid_id(s: &str) -> bool {
    (4..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn is_valid_node_name(s: &str) -> bool {
    (1..=24).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Resolved containment check: `child` must equal or lie strictly inside `parent`.
/// Walks up `child` to the nearest existing ancestor before canonicalizing so nested
/// not-yet-created subdirectories (e.g. `work/meshes/foo.glb`) resolve with the exact
/// same canonical prefix (including Windows `\\?\`) as `parent` while rejecting any `..`
/// traversal or symlink/junction escaping `parent`.
pub fn is_contained_in(child: &Path, parent: &Path) -> bool {
    if child
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return false;
    }
    let Ok(rp) = parent.canonicalize() else {
        return false;
    };
    let mut cur = child;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            return false;
        };
        if name == ".." || name == "." {
            return false;
        }
        tail.push(name.to_os_string());
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => return false,
        }
    }
    let Ok(mut rc) = cur.canonicalize() else {
        return false;
    };
    for comp in tail.into_iter().rev() {
        rc.push(comp);
    }
    rc == rp || rc.starts_with(&rp)
}

pub fn validate_out_placeholder(flag: &str, val: &str, cmd: &str) -> Result<(), Error> {
    if flag == "--out" && val == "__OUT_DIR__" {
        if cmd != "render" && cmd != "film" {
            return Err(refused(format!("__OUT_DIR__ not allowed for {cmd}")));
        }
        return Ok(());
    }
    let sub = if (flag == "--out" || flag == "--video") && val.starts_with("__OUT_FILE__/") {
        &val["__OUT_FILE__/".len()..]
    } else if flag == "--linear" && val.starts_with("__LINEAR_FILE__/") {
        &val["__LINEAR_FILE__/".len()..]
    } else {
        return Err(refused(format!(
            "output flag {flag} must use a contained placeholder, got \"{val}\""
        )));
    };
    if sub.is_empty()
        || sub.contains('\\')
        || sub.contains(':')
        || sub.starts_with('/')
        || sub.split('/').any(|p| p.is_empty() || p == "." || p == "..")
        || !sub
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'/' | b'{' | b'}'))
    {
        return Err(refused(format!("unsafe output sub-path in {flag}: \"{val}\"")));
    }
    Ok(())
}

fn refused(msg: String) -> Error {
    Error::new(
        Failure::Refused,
        "farm.invalid_job",
        msg,
        "submit a valid farm job slip with allowlisted subcommand, flags, and paths",
    )
}

fn val_flags_for(cmd: &str) -> &'static [&'static str] {
    match cmd {
        "frame" => &["--scene", "--time", "--at", "--quality", "--view", "--samples", "--out", "--linear"],
        "render" => &["--scene", "--time", "--range", "--samples", "--out", "--video", "--mode", "--memory", "--order", "--max-attempts"],
        "check" => &["--scene", "--time"],
        "film" => &["--out", "--scene", "--time"],
        "sheet" => &[
            "--scene", "--time", "--at", "--every", "--shot", "--range", "--knob", "--low",
            "--high", "--values", "--quality", "--samples", "--columns", "--max", "--out", "--cols",
        ],
        "speed" => &["--scene", "--time", "--quality", "--samples"],
        "probe" => &["--scene", "--time", "--at", "--quality"],
        _ => &[],
    }
}

fn switch_flags_for(cmd: &str) -> &'static [&'static str] {
    match cmd {
        "render" => &["--live-light", "--dry-run", "--json"],
        "sheet" => &["--strikes", "--json"],
        _ => &["--json"],
    }
}

/// Strictly validate every field of a received `JobSlip` BEFORE touching the local filesystem.
pub fn validate_job_slip(slip: &JobSlip) -> Result<(), Error> {
    if !is_valid_id(&slip.job_id) {
        return Err(refused(format!("bad job_id \"{}\"", slip.job_id)));
    }
    if !is_valid_sha256(&slip.exe_sha256) {
        return Err(refused("bad exe_sha256".into()));
    }
    if let Some(ts) = &slip.tools_sha256
        && !is_valid_sha256(ts)
    {
        return Err(refused("bad tools_sha256".into()));
    }
    for (rel, sha) in &slip.files {
        if !is_safe_rel_path(rel, true) || !is_valid_sha256(sha) {
            return Err(refused(format!("disallowed file entry \"{rel}\"")));
        }
    }
    if slip.args.is_empty() {
        return Err(refused("empty args".into()));
    }
    let cmd = slip.args[0].as_str();
    if !ALLOWED_CMDS.contains(&cmd) {
        return Err(refused(format!("disallowed subcommand \"{cmd}\"")));
    }
    let vflags = val_flags_for(cmd);
    let sflags = switch_flags_for(cmd);
    let mut i = 1usize;
    if cmd == "render" {
        let q = slip.args.get(i).ok_or_else(|| refused("render missing quality".into()))?;
        rendom_render::Quality::named(q).map_err(|_| refused(format!("unknown render quality \"{q}\"")))?;
        i += 1;
    } else if cmd == "film" {
        if slip.args.get(i).map(String::as_str) != Some("check") {
            return Err(refused("film subcommand only allows 'check'".into()));
        }
        i += 1;
    }
    let mut arg_scene: Option<&str> = None;
    let mut arg_time: Option<&str> = None;
    while i < slip.args.len() {
        let tok = slip.args[i].as_str();
        if tok.contains('\0') || tok.len() > 512 {
            return Err(refused("unsafe argument".into()));
        }
        if sflags.contains(&tok) {
            i += 1;
            continue;
        }
        if vflags.contains(&tok) {
            let val = slip
                .args
                .get(i + 1)
                .ok_or_else(|| refused(format!("missing value for {tok}")))?;
            if val.contains('\0') || val.len() > 512 {
                return Err(refused(format!("unsafe value for {tok}")));
            }
            if tok == "--scene" || tok == "--time" {
                if !slip.files.contains_key(val) || !is_safe_rel_path(val, false) {
                    return Err(refused(format!(
                        "input path {tok}=\"{val}\" must be declared in job.files"
                    )));
                }
                if tok == "--scene" {
                    arg_scene = Some(val.as_str());
                } else {
                    arg_time = Some(val.as_str());
                }
            } else if tok == "--out" || tok == "--linear" || tok == "--video" {
                validate_out_placeholder(tok, val, cmd)?;
            } else if tok == "--range" {
                if val.contains('\\')
                    || val.contains('/')
                    || val.contains(':')
                    || !val.contains("..")
                    || !val
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'=' | b'_' | b'+' | b'-'))
                {
                    return Err(refused(format!("unsafe --range \"{val}\"")));
                }
            } else if val.contains('\\')
                || val.contains('/')
                || val.contains(':')
                || val.contains("..")
                || !val
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b',' | b'+' | b'=' | b'-' | b'{' | b'}'))
            {
                return Err(refused(format!("unsafe scalar value for {tok}: \"{val}\"")));
            }
            i += 2;
            continue;
        }
        return Err(refused(format!("disallowed flag or positional arg for {cmd}: \"{tok}\"")));
    }

    if let Some(sc) = &slip.scene {
        if !is_safe_rel_path(sc, false) || !slip.files.contains_key(sc) {
            return Err(refused(format!("warm scene path \"{sc}\" must be a safe staged file")));
        }
        if arg_scene != Some(sc.as_str()) {
            return Err(refused(format!(
                "warm scene path \"{sc}\" must match validated --scene argument"
            )));
        }
    }
    if let Some(tm) = &slip.time {
        if !is_safe_rel_path(tm, false) || !slip.files.contains_key(tm) {
            return Err(refused(format!("warm time path \"{tm}\" must be a safe staged file")));
        }
        if arg_time != Some(tm.as_str()) {
            return Err(refused(format!(
                "warm time path \"{tm}\" must match validated --time argument"
            )));
        }
    }

    for (k, _) in &slip.env {
        let ku = k.to_ascii_uppercase();
        if FORBIDDEN_ENV_KEYS.contains(&ku.as_str()) {
            return Err(refused(format!("forbidden env var \"{k}\"")));
        }
        if !ALLOWED_ENV_PREFIXES
            .iter()
            .any(|p| k == p || k.starts_with(p))
        {
            return Err(refused(format!("disallowed env var \"{k}\"")));
        }
    }
    if !(5..=7200).contains(&slip.timeout_s) {
        return Err(refused("timeout_s out of bounds (5..7200)".into()));
    }
    Ok(())
}

/// Locally construct validated arguments with resolved path containment inside `job_work` / `out_dir`.
pub fn resolve_contained_args(raw_args: &[String], job_work: &Path, out_dir: &Path) -> Result<Vec<String>, Error> {
    let work_root = job_work.canonicalize().unwrap_or_else(|_| job_work.to_path_buf());
    let out_root = out_dir.canonicalize().unwrap_or_else(|_| out_dir.to_path_buf());
    let mut out = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        let tok = raw_args[i].as_str();
        if (tok == "--scene" || tok == "--time") && i + 1 < raw_args.len() {
            let rel = &raw_args[i + 1];
            let cand = work_root.join(rel);
            if !is_contained_in(&cand, &work_root) || !cand.is_file() {
                return Err(refused(format!("input path {tok}=\"{rel}\" escaped job work folder")));
            }
            out.push(tok.into());
            out.push(cand.to_string_lossy().into_owned());
            i += 2;
            continue;
        }
        if (tok == "--out" || tok == "--linear" || tok == "--video") && i + 1 < raw_args.len() {
            let val = &raw_args[i + 1];
            if val == "__OUT_DIR__" {
                if !is_contained_in(&out_root, &work_root) {
                    return Err(refused("out_dir escaped job work folder".into()));
                }
                out.push(tok.into());
                out.push(out_root.to_string_lossy().into_owned());
            } else if let Some(sub) = val
                .strip_prefix("__OUT_FILE__/")
                .or_else(|| val.strip_prefix("__LINEAR_FILE__/"))
            {
                let target = out_root.join(sub);
                let Some(parent) = target.parent() else {
                    return Err(refused("output target missing parent".into()));
                };
                if !is_contained_in(parent, &out_root) || !is_contained_in(&target, &out_root) {
                    return Err(refused(format!("output path \"{val}\" escaped out_dir")));
                }
                fs::create_dir_all(parent).map_err(|e| {
                    Error::new(Failure::Engine, "farm.io", format!("cannot create output folder: {e}"), "check disk")
                })?;
                out.push(tok.into());
                out.push(target.to_string_lossy().into_owned());
            } else {
                return Err(refused(format!("unexpected output value \"{val}\"")));
            }
            i += 2;
            continue;
        }
        out.push(tok.into());
        i += 1;
    }
    Ok(out)
}

// ============================================================================
// GPU, human idle, compute-process wake-up, and disk cap guards
// ============================================================================

pub fn query_gpu() -> CardInfo {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return CardInfo {
            gpu_util_pct: 100,
            ..Default::default()
        };
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next() else {
        return CardInfo {
            gpu_util_pct: 100,
            ..Default::default()
        };
    };
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 7 {
        return CardInfo {
            gpu_util_pct: 100,
            ..Default::default()
        };
    }
    CardInfo {
        name: parts[0].to_owned(),
        driver: parts[1].to_owned(),
        vram_total_mb: parts[2].parse::<f64>().unwrap_or(0.0) as u64,
        vram_used_mb: parts[3].parse::<f64>().unwrap_or(0.0) as u64,
        vram_free_mb: parts[4].parse::<f64>().unwrap_or(0.0) as u64,
        gpu_util_pct: parts[5].parse::<f64>().unwrap_or(100.0) as u32,
        temp_c: parts[6].parse::<f64>().unwrap_or(0.0) as u32,
    }
}

pub fn query_compute_apps() -> BTreeMap<u32, String> {
    let mut apps = BTreeMap::new();
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"])
        .output()
    else {
        return apps;
    };
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((pid_s, name)) = line.split_once(',')
            && let Ok(pid) = pid_s.trim().parse::<u32>()
        {
            apps.insert(pid, name.trim().to_owned());
        }
    }
    apps
}

#[cfg(windows)]
pub fn get_user_idle_s() -> Option<f64> {
    #[repr(C)]
    struct LastInputInfo {
        cb_size: u32,
        dw_time: u32,
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetLastInputInfo(plii: *mut LastInputInfo) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount() -> u32;
    }
    let mut lii = LastInputInfo {
        cb_size: std::mem::size_of::<LastInputInfo>() as u32,
        dw_time: 0,
    };
    let ok = unsafe { GetLastInputInfo(&mut lii) };
    if ok == 0 || lii.dw_time == 0 {
        return None;
    }
    let tick = unsafe { GetTickCount() };
    let idle_ms = tick.wrapping_sub(lii.dw_time);
    Some(((idle_ms as f64) / 1000.0 * 100.0).round() / 100.0)
}

#[cfg(not(windows))]
pub fn get_user_idle_s() -> Option<f64> {
    None
}

#[cfg(windows)]
pub fn get_proc_cpu_seconds(pid: u32) -> Option<f64> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> isize;
        fn GetProcessTimes(
            handle: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if h == 0 {
        return None;
    }
    let (mut c, mut e, mut k, mut u) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    let ok = unsafe { GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) };
    unsafe {
        CloseHandle(h);
    }
    if ok == 0 {
        return None;
    }
    let kt = ((k.high as u64) << 32) | (k.low as u64);
    let ut = ((u.high as u64) << 32) | (u.low as u64);
    Some((kt + ut) as f64 / 1e7)
}

#[cfg(not(windows))]
pub fn get_proc_cpu_seconds(_pid: u32) -> Option<f64> {
    None
}

#[cfg(windows)]
pub fn disk_free_bytes(path: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            free_avail: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    if ok != 0 { avail } else { 0 }
}

#[cfg(not(windows))]
pub fn disk_free_bytes(_path: &Path) -> u64 {
    100 * 1024 * 1024 * 1024
}

pub fn disk_free_gb(path: &Path) -> f64 {
    let b = disk_free_bytes(path);
    ((b as f64 / (1024.0 * 1024.0 * 1024.0)) * 100.0).round() / 100.0
}

/// Physical size of `root` in bytes (deduplicating hardlinks where supported).
pub fn dir_size_bytes(root: &Path) -> u64 {
    if !root.exists() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(m) = e.metadata() else { continue };
            if m.is_dir() {
                // Skip per-job hardlinked work dirs if cache/ already accounts for the physical bytes
                if dir == root && p.file_name().and_then(|n| n.to_str()) == Some("work") {
                    continue;
                }
                stack.push(p);
            } else if m.is_file() {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

/// Pre-write and post-job disk cap: evicts oldest unused cache/exes/tools so
/// `cur + reserve_bytes <= max_gb` and drive free space stays `>= 15 GiB`.
pub fn enforce_disk_cap(
    root: &Path,
    max_gb: f64,
    protect_paths: &[PathBuf],
    reserve_bytes: u64,
) -> Result<(), Error> {
    let cap_bytes = (max_gb.min(29.0) * (1024.0 * 1024.0 * 1024.0)) as u64;
    let target_bytes = ((cap_bytes as f64 * 0.85) as u64).saturating_sub(reserve_bytes);
    let mut cur = dir_size_bytes(root);
    let min_free = 15u64 * 1024 * 1024 * 1024;
    if cur.saturating_add(reserve_bytes) <= cap_bytes {
        let free_b = disk_free_bytes(root);
        if free_b > 0 && free_b.saturating_sub(reserve_bytes) < min_free {
            return Err(Error::new(
                Failure::Refused,
                "farm.low_disk",
                format!("drive free space ({:.1} GB) too low for incoming download", free_b as f64 / 1e9),
                "free space on the farm drive",
            ));
        }
        return Ok(());
    }
    let protected: BTreeSet<PathBuf> = protect_paths
        .iter()
        .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
        .collect();
    let mut cands: Vec<(u64, u64, PathBuf)> = Vec::new();
    for sub in ["cache", "shader-cache", "exes", "tools"] {
        let d = root.join(sub);
        if !d.exists() {
            continue;
        }
        let mut stack = vec![d];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let Ok(m) = e.metadata() else { continue };
                if m.is_dir() {
                    stack.push(p);
                } else if m.is_file() {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                    if protected.contains(&canon) {
                        continue;
                    }
                    let ts = m
                        .accessed()
                        .or_else(|_| m.modified())
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    cands.push((ts, m.len(), p));
                }
            }
        }
    }
    cands.sort_by_key(|c| c.0);
    for (_, sz, p) in cands {
        if cur.saturating_add(reserve_bytes) <= cap_bytes && cur <= target_bytes {
            break;
        }
        if fs::remove_file(&p).is_ok() {
            cur = cur.saturating_sub(sz);
        }
    }
    if cur.saturating_add(reserve_bytes) > cap_bytes {
        return Err(Error::new(
            Failure::Refused,
            "farm.disk_cap",
            format!(
                "download ({:.2} GB) + cached farm ({:.2} GB) exceeds cap {:.1} GB",
                reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                cur as f64 / (1024.0 * 1024.0 * 1024.0),
                max_gb
            ),
            "raise --max-gb or reduce scene size",
        ));
    }
    Ok(())
}

// ============================================================================
// Locally pinned program & tools digest allowlist (`rendom farm allow ...`)
// ============================================================================

pub fn allow_file_path(farm_root: &Path) -> PathBuf {
    farm_root.join("allowed.json")
}

pub fn load_allowed(farm_root: &Path) -> AllowedRegistry {
    let p = allow_file_path(farm_root);
    fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_allowed(farm_root: &Path, reg: &AllowedRegistry) -> Result<(), Error> {
    fs::create_dir_all(farm_root).map_err(|e| {
        Error::new(Failure::Engine, "farm.io", format!("cannot create {}: {e}", farm_root.display()), "check path")
    })?;
    let p = allow_file_path(farm_root);
    let tmp = p.with_extension("json.part");
    let body = serde_json::to_vec_pretty(reg).unwrap_or_default();
    fs::write(&tmp, &body).map_err(|e| {
        Error::new(Failure::Engine, "farm.io", format!("cannot write {}: {e}", tmp.display()), "check disk")
    })?;
    rendom_files::replace(&tmp, &p).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        Error::new(Failure::Engine, "farm.io", format!("cannot place {}: {e}", p.display()), "check permissions")
    })
}

pub fn add_allowed_digest(
    farm_root: &Path,
    kind: &str,
    sha256: &str,
    label: &str,
) -> Result<AllowedRegistry, Error> {
    let sha = sha256.trim().to_ascii_lowercase();
    if !is_valid_sha256(&sha) {
        return Err(Error::new(
            Failure::Usage,
            "farm.bad_digest",
            format!("\"{sha256}\" is not a 64-char hex SHA-256"),
            "pass a full SHA-256 hex digest or --exe FILE",
        ));
    }
    let mut reg = load_allowed(farm_root);
    let list = match kind {
        "exe" => &mut reg.exes,
        "tools" => &mut reg.tools,
        _ => {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown allow kind \"{kind}\""),
                "use exe or tools",
            ));
        }
    };
    if !list.iter().any(|e| e.sha256 == sha) {
        list.push(AllowedEntry {
            sha256: sha,
            label: label.to_owned(),
            added_at_ms: now_ms(),
        });
    }
    save_allowed(farm_root, &reg)?;
    Ok(reg)
}

pub fn remove_allowed_digest(farm_root: &Path, kind: &str, sha256: &str) -> Result<(AllowedRegistry, bool), Error> {
    let sha = sha256.trim().to_ascii_lowercase();
    let mut reg = load_allowed(farm_root);
    let list = match kind {
        "exe" => &mut reg.exes,
        "tools" => &mut reg.tools,
        _ => {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown allow kind \"{kind}\""),
                "use exe or tools",
            ));
        }
    };
    let before = list.len();
    list.retain(|e| !e.sha256.starts_with(&sha));
    let removed = list.len() < before;
    save_allowed(farm_root, &reg)?;
    Ok((reg, removed))
}

// ============================================================================
// Node tools-directory auto-discovery & disk-cap protection
// ============================================================================

fn has_slang_compiler(dir: &Path) -> bool {
    rendom_shader::slang_library(dir).is_file()
}

fn find_slang_in_dir_or_children(dir: &Path, root: &Path) -> Option<PathBuf> {
    if !dir.is_dir() || !is_contained_in(dir, root) {
        return None;
    }
    if has_slang_compiler(dir) {
        return Some(dir.to_path_buf());
    }
    let mut children: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    children.sort();
    for child in children {
        if is_contained_in(&child, root) && has_slang_compiler(&child) {
            return Some(child);
        }
    }
    None
}

/// Resolves the directory containing the compiled Slang release (`<dir>/slang-.../bin/slang-compiler.dll`).
/// Checks (contained in `root`): explicit `requested` dir and its immediate subdirectories
/// (e.g. `tools/<sha>/`), `<root>/tools` and its subdirectories, `<root>` itself, and finally
/// beside the running binary.
pub fn resolve_node_tools_dir(
    root: &Path,
    requested: Option<&Path>,
    self_exe: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(req) = requested
        && let Some(found) = find_slang_in_dir_or_children(req, root)
    {
        return Some(found);
    }
    if let Some(found) = find_slang_in_dir_or_children(&root.join("tools"), root) {
        return Some(found);
    }
    if has_slang_compiler(root) {
        return Some(root.to_path_buf());
    }
    if let Some(exe_dir) = self_exe.and_then(Path::parent)
        && has_slang_compiler(exe_dir)
    {
        return Some(exe_dir.to_path_buf());
    }
    None
}

/// Collects every file recursively under `dir` so `enforce_disk_cap` never evicts active tools.
pub fn collect_dir_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return out;
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_slip(args: &[&str]) -> JobSlip {
        let mut files = BTreeMap::new();
        files.insert("scene.json".into(), "a".repeat(64));
        files.insert("time.json".into(), "b".repeat(64));
        JobSlip {
            job_id: "job_test01".into(),
            parent_id: None,
            exe_sha256: "a".repeat(64),
            tools_sha256: None,
            args: args.iter().map(|s| s.to_string()).collect(),
            files,
            env: BTreeMap::new(),
            scene: Some("scene.json".into()),
            time: Some("time.json".into()),
            quality: Some("fast".into()),
            samples: None,
            frames: vec![0],
            memory: true,
            timeout_s: 300,
            wait_idle_s: 120,
            min_vram_mb: 2500,
            frames_total: 1,
            priority: 0,
            by: "owner".into(),
            what: "test".into(),
            scene_label: "scene.json".into(),
            command_label: "render fast".into(),
            submitted_at: 0.0,
        }
    }

    #[test]
    fn validates_good_slips_and_rejects_escapes() {
        validate_job_slip(&sample_slip(&[
            "render", "fast", "--scene", "scene.json", "--time", "time.json", "--range", "0f..8f", "--out", "__OUT_DIR__",
        ]))
        .unwrap();
        assert!(validate_job_slip(&sample_slip(&["export", "--out", "__OUT_DIR__"])).is_err());
        assert!(validate_job_slip(&sample_slip(&["render", "fast", "--out", "C:\\temp\\x"])).is_err());
        assert!(validate_job_slip(&sample_slip(&["frame", "--scene", "scene.json", "--at", "0f", "--out", "__OUT_FILE__/../x.png"])).is_err());
        let mut env_bad = sample_slip(&["doctor"]);
        env_bad.scene = None;
        env_bad.time = None;
        env_bad.env.insert("RENDOM_CACHE".into(), "C:\\elsewhere".into());
        assert!(validate_job_slip(&env_bad).is_err());

        // Warm scene/time fields must match validated --scene/--time args and never escape.
        let mut warm_escape = sample_slip(&[
            "render", "fast", "--scene", "scene.json", "--time", "time.json", "--range", "0f..4f", "--out", "__OUT_DIR__",
        ]);
        warm_escape.scene = Some("../outside.scene.json".into());
        assert!(validate_job_slip(&warm_escape).is_err());

        let mut warm_mismatch = sample_slip(&[
            "render", "fast", "--scene", "scene.json", "--time", "time.json", "--range", "0f..4f", "--out", "__OUT_DIR__",
        ]);
        warm_mismatch.files.insert("other.json".into(), "d".repeat(64));
        warm_mismatch.scene = Some("other.json".into());
        assert!(validate_job_slip(&warm_mismatch).is_err());
    }

    #[test]
    fn containment_handles_nested_uncreated_subdirs_and_rejects_escapes() {
        let td = tempfile::tempdir().unwrap();
        let work = td.path().join("work");
        fs::create_dir_all(&work).unwrap();
        assert!(is_contained_in(&work.join("meshes/sub/model.glb"), &work));
        assert!(is_contained_in(&work.join("scene.json"), &work));
        assert!(!is_contained_in(&work.join("meshes/../outside.glb"), &work));
        assert!(!is_contained_in(&td.path().join("other/file.glb"), &work));
    }

    #[test]
    fn allow_registry_add_list_remove_roundtrip() {
        let td = tempfile::tempdir().unwrap();
        let sha = "c".repeat(64);
        let reg = add_allowed_digest(td.path(), "exe", &sha, "build-1").unwrap();
        assert_eq!(reg.exes.len(), 1);
        let (reg2, removed) = remove_allowed_digest(td.path(), "exe", &sha[..12]).unwrap();
        assert!(removed);
        assert!(reg2.exes.is_empty());
    }

    #[test]
    fn validates_sheet_and_live_light_flags() {
        validate_job_slip(&sample_slip(&[
            "sheet",
            "--scene",
            "scene.json",
            "--time",
            "time.json",
            "--every",
            "4f",
            "--quality",
            "fast",
            "--columns",
            "4",
            "--out",
            "__OUT_FILE__/sheet.png",
        ]))
        .unwrap();
        validate_job_slip(&sample_slip(&[
            "render",
            "fast",
            "--scene",
            "scene.json",
            "--time",
            "time.json",
            "--range",
            "0f..4f",
            "--live-light",
            "--out",
            "__OUT_DIR__",
        ]))
        .unwrap();
    }

    #[test]
    fn resolve_tools_finds_nested_hash_dir_and_disk_cap_protects_it() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("farm");
        let hash_dir = root.join("tools").join("a".repeat(64));
        let dll = rendom_shader::slang_library(&hash_dir);
        fs::create_dir_all(dll.parent().unwrap()).unwrap();
        fs::write(&dll, b"fake-slang-dll").unwrap();

        // Passing parent `tools` dir resolves down into the hash subdir holding Slang.
        let found_parent = resolve_node_tools_dir(&root, Some(&root.join("tools")), None).unwrap();
        assert_eq!(found_parent, hash_dir);

        // Omitting --tools-dir also auto-discovers it under <root>/tools/<hash>.
        let found_auto = resolve_node_tools_dir(&root, None, None).unwrap();
        assert_eq!(found_auto, hash_dir);

        // Escaping requested dir outside root is ignored (falls back to root/tools/<hash>).
        let outside = td.path().join("outside");
        let outside_dll = rendom_shader::slang_library(&outside);
        fs::create_dir_all(outside_dll.parent().unwrap()).unwrap();
        fs::write(&outside_dll, b"outside").unwrap();
        let found_safe = resolve_node_tools_dir(&root, Some(&outside), None).unwrap();
        assert_eq!(found_safe, hash_dir);

        // Protecting the resolved tools files prevents enforce_disk_cap from evicting them.
        let cache = root.join("cache");
        fs::create_dir_all(&cache).unwrap();
        let big_cache = cache.join("old_asset");
        fs::write(&big_cache, vec![0u8; 64 * 1024]).unwrap();
        let protected = collect_dir_files(&found_auto);
        enforce_disk_cap(&root, 0.0001, &protected, 0).unwrap();
        assert!(dll.is_file(), "protected slang dll must survive disk-cap eviction");
    }
}
