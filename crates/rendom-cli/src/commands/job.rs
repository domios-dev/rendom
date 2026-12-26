//! `rendom job status`: read-only inspection of a render job queue directory.
//!
//! Reads `job.json`, `queue.state`, and `failures/*.fail` strictly read-only without taking
//! write locks or creating files, so it is always safe to call while render workers are active.

use crate::commands::draw::resolve_quality;
use crate::commands::drawn::Drawn;
use crate::commands::render::samples_words;
use crate::commands::{
    default_job_dir_for_scene, discover_job_dirs, load_time, read_job_manifest, shown, total_frames, usage_error,
};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const STATE_MAGIC: &[u8; 4] = b"RJQ1";
const STATE_VERSION: u16 = 1;
const HEADER_SIZE: usize = 160;
const SLOT_SIZE: usize = 80;
const FAIL_MAGIC: &[u8; 4] = b"RJF1";
const FAIL_VERSION: u16 = 1;

const JOB_STATUS_ARGS: &[Arg] = &[
    Arg {
        name: "--job",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "<out>/.jobs/<scene>_<hash>",
        about: "Job queue directory created by rendom render (required if --out is omitted).",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "none",
        about: "Render output directory whose job queue(s) will be inspected.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "all jobs in --out",
        about: "Select one scene's job queue when several beat scenes share --out.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const JOB_STATUS_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Neither --job nor --out was given, or an unknown/duplicate flag was passed.",
    },
    ErrorDoc {
        code: "job.not_found",
        failure: Failure::NotFound,
        when: "The job directory or its queue.state file does not exist.",
    },
    ErrorDoc {
        code: "job.state_damaged",
        failure: Failure::Engine,
        when: "queue.state exists but its header checksum or magic is invalid.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["job", "status"],
    topic: "rendering",
    summary: "Progress of a render job, and which of its frames are up to date, old or missing.",
    usage: "rendom job status [--job DIR] [--out DIR] [--scene FILE] [--json]",
    args: JOB_STATUS_ARGS,
    example: Example {
        command: "rendom job status --out out/draft",
        needs_gpu: false,
        expect: "JSON envelope with ok=true, data.state, data.frames (up_to_date, out_of_date, missing, each with count and ranges), data.progress and data.failed_frames.",
    },
    errors: JOB_STATUS_ERRORS,
    next: "Resume unfinished frames with rendom render, or run rendom film check once done.",
    needs_gpu: false,
    run: Action::Json(run_status),
}];

fn run_status(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[0];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, cmd.usage).and_then(|asked| execute(&asked)),
    }
}

enum Target {
    JobDir(PathBuf),
    OutDir(PathBuf),
}

struct Asked {
    target: Target,
}

impl Asked {
    fn read(words: &[String], usage: &str) -> Result<Self, Error> {
        let mut job: Option<String> = None;
        let mut out: Option<String> = None;
        let mut scene: Option<String> = None;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            if word == "--json" {
                continue;
            }
            let slot = match word.as_str() {
                "--job" => &mut job,
                "--out" => &mut out,
                "--scene" => &mut scene,
                _ => return Err(usage_error(format!("unknown flag \"{word}\""), usage)),
            };
            let value = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_error(format!("{word} requires a value"), usage))?;
            if slot.replace(value.clone()).is_some() {
                return Err(usage_error(format!("{word} was given twice"), usage));
            }
        }

        let target = match (job, out, scene) {
            (Some(j), _, _) => Target::JobDir(PathBuf::from(j)),
            (None, Some(o), Some(s)) => {
                Target::JobDir(default_job_dir_for_scene(Path::new(&o), Path::new(&s)))
            }
            (None, Some(o), None) => Target::OutDir(PathBuf::from(o)),
            (None, None, _) => {
                return Err(usage_error(
                    "pass --job DIR or --out DIR to locate the job queue",
                    usage,
                ));
            }
        };

        Ok(Self { target })
    }
}

struct HeaderView {
    mode: &'static str,
    stop_requested: bool,
    num_frames: u32,
    max_attempts: u32,
    session_start_unix_ns: u64,
    session_last_done_unix_ns: u64,
    session_done_count: u64,
    late_results_ignored: u64,
    reclaimed_from_dead: u64,
    hang_events_count: u64,
}

struct FailureView {
    frame: u32,
    attempts: u32,
    code: String,
    message: String,
    next_step: String,
}

fn execute(asked: &Asked) -> Result<(Value, Vec<String>), Error> {
    match &asked.target {
        Target::JobDir(job_dir) => inspect_one_job(job_dir),
        Target::OutDir(out_dir) => {
            let dirs = discover_job_dirs(out_dir);
            if dirs.is_empty() {
                return Err(Error::new(
                    Failure::NotFound,
                    "job.not_found",
                    format!("no render job found under {}", shown(out_dir)),
                    "start a render job first with rendom render, or pass --job DIR directly",
                ));
            }
            if dirs.len() == 1 {
                return inspect_one_job(&dirs[0]);
            }
            let mut jobs_data = Vec::with_capacity(dirs.len());
            let mut total = 0u64;
            let mut done = 0u64;
            let mut open = 0u64;
            let mut in_flight = 0u64;
            let mut failed = 0u64;
            let mut all_next = Vec::new();
            for dir in &dirs {
                let (data, next) = inspect_one_job(dir)?;
                total += data["progress"]["total"].as_u64().unwrap_or(0);
                done += data["progress"]["done"].as_u64().unwrap_or(0);
                open += data["progress"]["open"].as_u64().unwrap_or(0);
                in_flight += data["progress"]["in_flight"].as_u64().unwrap_or(0);
                failed += data["progress"]["failed"].as_u64().unwrap_or(0);
                if all_next.is_empty() || data["state"] == "out_of_date" {
                    all_next = next;
                }
                jobs_data.push(data);
            }
            let is_old = jobs_data.iter().any(|job| job["state"] == "out_of_date");
            let state = if total == 0 {
                "empty"
            } else if open == 0 && failed == 0 && is_old {
                "out_of_date"
            } else if open == 0 && failed == 0 {
                "done"
            } else if open == 0 && failed > 0 {
                "failed"
            } else if in_flight > 0 {
                "running"
            } else {
                "incomplete"
            };
            let data = json!({
                "out_dir": shown(out_dir),
                "state": state,
                "job_count": jobs_data.len(),
                "progress": {
                    "total": total,
                    "done": done,
                    "open": open,
                    "in_flight": in_flight,
                    "failed": failed,
                },
                "jobs": jobs_data,
            });
            Ok((data, all_next))
        }
    }
}

fn inspect_one_job(job_dir: &Path) -> Result<(Value, Vec<String>), Error> {
    if !job_dir.is_dir() {
        return Err(Error::new(
            Failure::NotFound,
            "job.not_found",
            format!("job directory {} does not exist", shown(job_dir)),
            "start a render job first with rendom render, or pass the right --job/--out path",
        ));
    }

    let state_path = job_dir.join("queue.state");
    let state_bytes = fs::read(&state_path).map_err(|e| {
        let kind = match e.kind() {
            std::io::ErrorKind::NotFound => Failure::NotFound,
            _ => Failure::Engine,
        };
        let code = if kind == Failure::NotFound {
            "job.not_found"
        } else {
            "job.io_error"
        };
        Error::new(
            kind,
            code,
            format!("cannot read {}: {e}", shown(&state_path)),
            "start a render job first or check directory permissions",
        )
    })?;

    let header = decode_header(&state_bytes).ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "job.state_damaged",
            format!(
                "{} has an invalid header or checksum",
                shown(&state_path)
            ),
            "re-run rendom render in this job directory to rebuild queue.state from records.log",
        )
    })?;

    let mut done_count = 0u64;
    let mut failed_count = 0u64;
    let mut in_flight_count = 0u64;
    let mut open_unclaimed = 0u64;
    let mut in_flight_frames: Vec<u32> = Vec::new();
    let mut failed_slot_frames: HashSet<u32> = HashSet::new();
    let mut active_pids: BTreeSet<u32> = BTreeSet::new();

    for i in 0..(header.num_frames as usize) {
        let start = HEADER_SIZE + i * SLOT_SIZE;
        let Some(slice) = state_bytes.get(start..start + SLOT_SIZE) else {
            break;
        };
        let Some((frame, slot_state, pid)) = decode_slot_summary(slice) else {
            open_unclaimed += 1;
            continue;
        };
        match slot_state {
            0 => open_unclaimed += 1,
            1 => {
                in_flight_count += 1;
                in_flight_frames.push(frame);
                if pid != 0 {
                    active_pids.insert(pid);
                }
            }
            2 => done_count += 1,
            3 => {
                failed_count += 1;
                failed_slot_frames.insert(frame);
            }
            _ => open_unclaimed += 1,
        }
    }

    let total = u64::from(header.num_frames);
    let open = total.saturating_sub(done_count.saturating_add(failed_count));
    let (frames_per_hour, time_left_secs) = compute_rate_and_eta(
        open,
        header.session_start_unix_ns,
        header.session_last_done_unix_ns,
        header.session_done_count,
    );

    let failed_frames = read_failures(&job_dir.join("failures"), &failed_slot_frames);
    let manifest = read_job_manifest(job_dir);

    // The queue knows what it has drawn, not whether the film has changed since.
    let frames = manifest.as_ref().map(|manifest| frames_now(manifest, job_dir));
    let is_old = matches!(&frames, Some(Ok(drawn)) if !drawn.out_of_date.is_empty());

    let state_label = if total == 0 {
        "empty"
    } else if open == 0 && failed_count == 0 && is_old {
        "out_of_date"
    } else if open == 0 && failed_count == 0 {
        "done"
    } else if open == 0 && failed_count > 0 {
        "failed"
    } else if in_flight_count > 0 {
        "running"
    } else if header.stop_requested {
        "stopped"
    } else {
        "incomplete"
    };

    let mut next = Vec::new();
    match state_label {
        "done" => {
            if let Some(m) = &manifest
                && let (Some(scene), Some(out_dir)) = (
                    m.get("scene").and_then(|v| v.as_str()),
                    m.get("out_dir").and_then(|v| v.as_str()),
                )
            {
                next.push(format!("rendom film check --scene {scene} --dir {out_dir}"));
                next.push(format!("rendom export clip --scene {scene} --dir {out_dir}"));
            } else {
                next.push("rendom film check --scene <scene.json> --dir <out>".to_owned());
            }
        }
        "running" => {
            next.push(format!(
                "rendom job status --job {}",
                shown(job_dir)
            ));
        }
        "failed" | "incomplete" | "stopped" | "out_of_date" => {
            if let Some(first) = failed_frames.first() {
                next.push(first.next_step.clone());
            }
            if let Some(m) = &manifest
                && let (Some(scene), Some(out_dir), Some(q)) = (
                    m.get("scene").and_then(|v| v.as_str()),
                    m.get("out_dir").and_then(|v| v.as_str()),
                    m.get("quality").and_then(|v| v.as_str()),
                )
            {
                let range_part = m
                    .get("range")
                    .and_then(|r| r.as_array())
                    .filter(|a| a.len() == 2)
                    .and_then(|a| Some(format!(" --range {}f..{}f", a[0].as_u64()?, a[1].as_u64()?)))
                    .unwrap_or_default();
                let samples = m.get("samples").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok());
                let samples = samples.map_or(String::new(), |n| samples_words(q, n));
                next.push(format!(
                    "rendom render {q} --scene {scene}{range_part}{samples} --out {out_dir}"
                ));
            } else {
                next.push("re-run rendom render with the same arguments to resume".to_owned());
            }
        }
        _ => {}
    }

    let failed_json: Vec<Value> = failed_frames
        .iter()
        .map(|f| {
            json!({
                "frame": f.frame,
                "attempts": f.attempts,
                "code": f.code,
                "message": f.message,
                "next": f.next_step,
            })
        })
        .collect();

    let mut data = json!({
        "job_dir": shown(job_dir),
        "state": state_label,
        "mode": header.mode,
        "stop_requested": header.stop_requested,
        "max_attempts": header.max_attempts,
        "manifest": manifest,
        "progress": {
            "total": total,
            "done": done_count,
            "open": open,
            "unclaimed": open_unclaimed,
            "in_flight": in_flight_count,
            "failed": failed_count,
            "frames_per_hour": frames_per_hour,
            "time_left_secs": time_left_secs,
        },
        "active_pids": active_pids.into_iter().collect::<Vec<_>>(),
        "in_flight_frames": in_flight_frames,
        "failed_frames": failed_json,
        "reclaimed_from_dead": header.reclaimed_from_dead,
        "late_results_ignored": header.late_results_ignored,
        "hang_events_count": header.hang_events_count,
    });
    match frames {
        Some(Ok(drawn)) => {
            data["frames"] = drawn.json();
            data["status_message"] = json!(drawn.words());
        }
        Some(Err(error)) => {
            data["frames"] = Value::Null;
            data["frames_unknown"] = json!(error);
            next.push(error.next);
        }
        None => {}
    }
    Ok((data, next))
}

/// What a render with the words of this job would find now.
fn frames_now(manifest: &Value, job_dir: &Path) -> Result<Drawn, Error> {
    let text = |key: &str| manifest[key].as_str().unwrap_or_default();
    // The paths are those of the one who began the render, seen from the folder where that was.
    let here = |key: &str| Path::new(text("folder")).join(text(key));
    let scene_file = here("scene");
    let explicit = (manifest["time_from_default"] == false).then(|| here("time"));
    let read_time = || load_time(Some(&scene_file), explicit.as_deref(), COMMANDS[0].usage);
    let loaded = load::scene(&scene_file, || Ok(read_time()?.time.strikes))?;
    let time = read_time()?.time;
    if let Some(error) = Error::all(loaded.scene.check_time(&time)) {
        return Err(error);
    }
    let samples = manifest["samples"].as_u64().and_then(|n| u32::try_from(n).ok());
    let quality = resolve_quality(Some(text("quality")), samples)?;
    let frame = |i: usize| manifest["range"][i].as_u64().unwrap_or_default() as u32;
    let end = total_frames(&time)?;
    let frames = frame(0).min(end)..frame(1).min(end);
    Drawn::look(&loaded.scene, &scene_file, &time, &quality, frames, &here("out_dir"), job_dir)
}

fn decode_header(bytes: &[u8]) -> Option<HeaderView> {
    if bytes.len() < HEADER_SIZE || &bytes[0..4] != STATE_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != STATE_VERSION {
        return None;
    }
    let stored_crc = u32::from_le_bytes(bytes[HEADER_SIZE - 4..HEADER_SIZE].try_into().ok()?);
    if stored_crc != crc32(&bytes[..HEADER_SIZE - 4]) {
        return None;
    }
    let mode = match bytes[6] {
        0 => "full",
        1 => "gentle",
        _ => return None,
    };
    Some(HeaderView {
        mode,
        stop_requested: bytes[7] != 0,
        num_frames: u32::from_le_bytes(bytes[8..12].try_into().ok()?),
        max_attempts: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
        session_start_unix_ns: u64::from_le_bytes(bytes[88..96].try_into().ok()?),
        session_last_done_unix_ns: u64::from_le_bytes(bytes[96..104].try_into().ok()?),
        session_done_count: u64::from_le_bytes(bytes[104..112].try_into().ok()?),
        late_results_ignored: u64::from_le_bytes(bytes[112..120].try_into().ok()?),
        reclaimed_from_dead: u64::from_le_bytes(bytes[120..128].try_into().ok()?),
        hang_events_count: u64::from_le_bytes(bytes[128..136].try_into().ok()?),
    })
}

fn decode_slot_summary(buf: &[u8]) -> Option<(u32, u8, u32)> {
    if buf.len() < SLOT_SIZE {
        return None;
    }
    let stored_crc = u32::from_le_bytes(buf[SLOT_SIZE - 4..SLOT_SIZE].try_into().ok()?);
    if stored_crc != crc32(&buf[..SLOT_SIZE - 4]) {
        return None;
    }
    let frame = u32::from_le_bytes(buf[0..4].try_into().ok()?);
    let state = buf[4];
    let pid = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    Some((frame, state, pid))
}

fn read_failures(dir: &Path, failed_slots: &HashSet<u32>) -> Vec<FailureView> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("fail")
            && let Ok(bytes) = fs::read(&path)
            && let Some(fail) = decode_failure(&bytes)
            && failed_slots.contains(&fail.frame)
        {
            out.push(fail);
        }
    }
    out.sort_unstable_by_key(|f| f.frame);
    out
}

fn decode_failure(bytes: &[u8]) -> Option<FailureView> {
    if bytes.len() < 32 || &bytes[0..4] != FAIL_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != FAIL_VERSION {
        return None;
    }
    let frame = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let attempts = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let code_len = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
    let msg_len = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
    let next_len = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as usize;
    let payload_end = 28usize
        .checked_add(code_len)?
        .checked_add(msg_len)?
        .checked_add(next_len)?;
    if bytes.len() != payload_end.checked_add(4)? {
        return None;
    }
    let stored_crc = u32::from_le_bytes(bytes[payload_end..payload_end + 4].try_into().ok()?);
    if stored_crc != crc32(&bytes[..payload_end]) {
        return None;
    }
    let mut off = 28;
    let code = std::str::from_utf8(&bytes[off..off + code_len])
        .ok()?
        .to_owned();
    off += code_len;
    let message = std::str::from_utf8(&bytes[off..off + msg_len])
        .ok()?
        .to_owned();
    off += msg_len;
    let next_step = std::str::from_utf8(&bytes[off..off + next_len])
        .ok()?
        .to_owned();
    Some(FailureView {
        frame,
        attempts,
        code,
        message,
        next_step,
    })
}

fn compute_rate_and_eta(
    open: u64,
    session_start_ns: u64,
    session_last_done_ns: u64,
    session_done_count: u64,
) -> (f64, Option<f64>) {
    if session_done_count == 0 || session_start_ns == 0 {
        return (0.0, if open == 0 { Some(0.0) } else { None });
    }
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(session_last_done_ns);
    let end_ns = if open == 0 {
        session_last_done_ns.max(session_start_ns)
    } else {
        now_ns.max(session_last_done_ns)
    };
    let elapsed_secs = end_ns.saturating_sub(session_start_ns) as f64 / 1e9;
    if elapsed_secs <= 0.0 {
        return (0.0, if open == 0 { Some(0.0) } else { None });
    }
    let fps = session_done_count as f64 / elapsed_secs;
    let fph = fps * 3600.0;
    let eta = if open == 0 {
        Some(0.0)
    } else if fps > 0.0 {
        Some(open as f64 / fps)
    } else {
        None
    };
    (fph, eta)
}

/// Standard IEEE CRC32 (reflected polynomial 0xEDB88320), matching `rendom-jobs`.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}
