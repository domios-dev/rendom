//! `rendom doctor`: names the version of the engine, checks graphics card, driver, ffmpeg/ffprobe, free disk space,
//! shader cache and Slang tools, and other users of the graphics card.

use crate::commands::{shown, usage_error};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_gpu::{Device, DeviceOptions};
use rendom_shader::{
    Engine, SWITCH, default_cache_dir, engine_files, slang_library, tools_dir,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};

const DEFAULT_MIN_FREE_GB: f64 = 35.0;

const DOCTOR_ARGS: &[Arg] = &[
    Arg {
        name: "--path",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "current working directory",
        about: "Directory whose volume free space is checked.",
    },
    Arg {
        name: "--min-free-gb",
        value: "GB",
        required: false,
        unit: "gigabytes (>= 0)",
        default: "35",
        about: "Minimum free disk space required before doctor reports low disk space.",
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

const DOCTOR_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Unknown or duplicate flag, or invalid --min-free-gb value.",
    },
    ErrorDoc {
        code: "doctor.failed",
        failure: Failure::Refused,
        when: "One or more required checks failed (card/driver, ffmpeg/ffprobe, free space, Slang tools, or RENDOM_SHADERS names no working tree).",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["doctor"],
    topic: "errors",
    summary: "Check graphics card, driver, ffmpeg/ffprobe, free disk space, shader cache, and other GPU users.",
    usage: "rendom doctor [--path DIR] [--min-free-gb GB] [--json]",
    args: DOCTOR_ARGS,
    example: Example {
        command: "rendom doctor",
        needs_gpu: true,
        expect: "JSON envelope with ok=true and the version of the engine (which program drew a frame), and structured check results for card, driver, ffmpeg, free_space, engine_shaders (out of the program, or out of the working tree that RENDOM_SHADERS names), shader_cache (with the shader compiler in use), and other_gpu_users.",
    },
    errors: DOCTOR_ERRORS,
    next: "Render a frame with rendom frame or a sequence with rendom render.",
    needs_gpu: true,
    run: Action::Json(run_doctor),
}];

fn run_doctor(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[0];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, cmd.usage).and_then(|asked| execute(&asked)),
    }
}

struct Asked {
    path: PathBuf,
    min_free_gb: f64,
}

impl Asked {
    fn read(words: &[String], usage: &str) -> Result<Self, Error> {
        let mut path: Option<String> = None;
        let mut min_free: Option<String> = None;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            if word == "--json" {
                continue;
            }
            let slot = match word.as_str() {
                "--path" => &mut path,
                "--min-free-gb" => &mut min_free,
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

        let path = match path {
            Some(p) => PathBuf::from(p),
            None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        };
        let min_free_gb = match min_free {
            None => DEFAULT_MIN_FREE_GB,
            Some(s) => s
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| {
                    usage_error(
                        format!("--min-free-gb \"{s}\" must be a non-negative number"),
                        usage,
                    )
                })?,
        };

        Ok(Self { path, min_free_gb })
    }
}

fn execute(asked: &Asked) -> Result<(Value, Vec<String>), Error> {
    let mut problems: Vec<Error> = Vec::new();

    // 1. Graphics card and Vulkan driver.
    let gpu_section = match Device::new(DeviceOptions {
        cache: None,
        ..Default::default()
    }) {
        Ok(gpu) => {
            let info = gpu.info().clone();
            let (used_bytes, budget_bytes) = gpu.memory_use();
            json!({
                "ok": true,
                "name": info.name,
                "driver": info.driver,
                "vulkan": info.vulkan,
                "memory_bytes": info.memory_bytes,
                "process_used_bytes": used_bytes,
                "process_budget_bytes": budget_bytes,
            })
        }
        Err(err) => {
            problems.push(Error::new(
                Failure::Refused,
                "doctor.failed",
                format!("card check failed ({}): {}", err.code, err.message),
                err.next_step.clone(),
            ));
            json!({
                "ok": false,
                "code": err.code,
                "message": err.message,
                "next": err.next_step,
            })
        }
    };

    // 2. ffmpeg and ffprobe.
    let ffmpeg_check = check_tool("ffmpeg", &["-version"]);
    let ffprobe_check = check_tool("ffprobe", &["-version"]);
    if !ffmpeg_check.ok {
        problems.push(Error::new(
            Failure::Refused,
            "doctor.failed",
            format!("ffmpeg check failed: {}", ffmpeg_check.detail),
            "Install ffmpeg and ensure ffmpeg.exe is on PATH.",
        ));
    }
    if !ffprobe_check.ok {
        problems.push(Error::new(
            Failure::Refused,
            "doctor.failed",
            format!("ffprobe check failed: {}", ffprobe_check.detail),
            "Install ffmpeg (which includes ffprobe) and ensure ffprobe.exe is on PATH.",
        ));
    }
    let ffmpeg_section = json!({
        "ok": ffmpeg_check.ok && ffprobe_check.ok,
        "ffmpeg": { "ok": ffmpeg_check.ok, "version": ffmpeg_check.detail },
        "ffprobe": { "ok": ffprobe_check.ok, "version": ffprobe_check.detail },
    });

    // 3. Free disk space.
    let space_section = match disk_free_space(&asked.path) {
        Some((free_bytes, total_bytes)) => {
            let free_gb = free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gb = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let ok = free_gb >= asked.min_free_gb;
            if !ok {
                problems.push(Error::new(
                    Failure::Refused,
                    "doctor.failed",
                    format!(
                        "free disk space on {} is {:.2} GB, below {:.1} GB minimum",
                        shown(&asked.path),
                        free_gb,
                        asked.min_free_gb
                    ),
                    "Free disk space or choose an output directory on another drive.",
                ));
            }
            json!({
                "ok": ok,
                "path": shown(&asked.path),
                "free_bytes": free_bytes,
                "total_bytes": total_bytes,
                "free_gb": (free_gb * 100.0).round() / 100.0,
                "total_gb": (total_gb * 100.0).round() / 100.0,
                "min_free_gb": asked.min_free_gb,
            })
        }
        None => {
            problems.push(Error::new(
                Failure::Refused,
                "doctor.failed",
                format!("could not query free disk space for {}", shown(&asked.path)),
                "Pass an existing directory to --path.",
            ));
            json!({
                "ok": false,
                "path": shown(&asked.path),
                "error": "unable to query free disk space",
            })
        }
    };

    // 4. Shader cache and Slang tools (read-only inspection).
    let cache_dir = default_cache_dir();
    let tools = tools_dir();
    let (spv_files, json_files, cache_bytes) = scan_dir_stats(&cache_dir);
    let pipelines_dir = cache_dir.join("pipelines");
    let (pipeline_files, _, pipeline_bytes) = scan_dir_stats(&pipelines_dir);
    let compiler = slang_library(&tools);
    let tools_present = compiler.is_file();
    if !tools_present {
        problems.push(Error::new(
            Failure::Refused,
            "doctor.failed",
            format!("the shader compiler {} is not there", shown(&compiler)),
            "Put the folder of the Slang release beside rendom.exe, or set RENDOM_TOOLS to the folder that holds it.",
        ));
    }
    let cache_section = json!({
        "ok": tools_present,
        "cache_dir": shown(&cache_dir),
        "cache_exists": cache_dir.is_dir(),
        "shader_spv_files": spv_files,
        "shader_index_files": json_files,
        "cache_bytes": cache_bytes,
        "pipeline_cache_files": pipeline_files,
        "pipeline_cache_bytes": pipeline_bytes,
        "tools_dir": shown(&tools),
        "tools_present": tools_present,
        "compiler": shown(&compiler),
    });

    // Where the engine's own shaders come from.
    let shaders_section = match Engine::now() {
        Ok(Engine::Program) => json!({
            "ok": true,
            "source": "program",
            "files": engine_files(),
            "switch": SWITCH,
        }),
        Ok(Engine::Tree(tree)) => json!({
            "ok": true,
            "source": "working tree",
            "tree": shown(&tree),
            "switch": SWITCH,
        }),
        Err(err) => {
            problems.push(Error::new(
                Failure::Refused,
                "doctor.failed",
                err.message.clone(),
                err.next_step,
            ));
            json!({"ok": false, "message": err.message, "switch": SWITCH})
        }
    };

    // 5. Other users of the graphics card via nvidia-smi (informational; never fails doctor).
    let other_users_section = query_nvidia_smi();

    if let Some(err) = Error::all(problems) {
        return Err(err);
    }

    let mut next = Vec::new();
    let busy_gpu = other_users_section
        .get("gpu_utilization_pct")
        .and_then(|v| v.as_u64())
        .is_some_and(|u| u >= 50);
    if busy_gpu {
        next.push("Card is currently busy; consider --mode gentle for render jobs.".to_owned());
    } else {
        next.push(
            match std::path::Path::new("scene.json").is_file() {
                true => "rendom scene check --scene scene.json",
                false => "rendom scene new --name demo --by anna",
            }
            .to_owned(),
        );
    }

    let data = json!({
        "ok": true,
        "engine": rendom_render::ENGINE,
        "card": gpu_section,
        "ffmpeg": ffmpeg_section,
        "free_space": space_section,
        "engine_shaders": shaders_section,
        "shader_cache": cache_section,
        "other_gpu_users": other_users_section,
    });
    Ok((data, next))
}

struct ToolCheck {
    ok: bool,
    detail: String,
}

fn check_tool(bin: &str, args: &[&str]) -> ToolCheck {
    let output = ProcessCommand::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let first_line = stdout.lines().next().unwrap_or("").trim().to_owned();
            ToolCheck {
                ok: true,
                detail: first_line,
            }
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            ToolCheck {
                ok: false,
                detail: format!("exited with {}: {stderr}", out.status),
            }
        }
        Err(err) => ToolCheck {
            ok: false,
            detail: format!("failed to run {bin}: {err}"),
        },
    }
}

fn scan_dir_stats(dir: &Path) -> (u64, u64, u64) {
    let mut spv = 0u64;
    let mut json_count = 0u64;
    let mut bytes = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0, 0);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_file() {
            bytes = bytes.saturating_add(meta.len());
            match path.extension().and_then(|e| e.to_str()) {
                Some("spv") => spv += 1,
                Some("json") => json_count += 1,
                _ => {}
            }
        }
    }
    (spv, json_count, bytes)
}

fn query_nvidia_smi() -> Value {
    let summary_out = ProcessCommand::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let (driver_version, mem_total_mib, mem_used_mib, mem_free_mib, gpu_util_pct) =
        match summary_out {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                let first = text.lines().next().unwrap_or("");
                let cols: Vec<&str> = first.split(',').map(str::trim).collect();
                if cols.len() >= 6 {
                    (
                        Some(cols[1].to_owned()),
                        cols[2].parse::<u64>().ok(),
                        cols[3].parse::<u64>().ok(),
                        cols[4].parse::<u64>().ok(),
                        cols[5].parse::<u64>().ok(),
                    )
                } else {
                    (None, None, None, None, None)
                }
            }
            _ => {
                return json!({
                    "available": false,
                    "other_user_count": 0,
                    "processes": [],
                });
            }
        };

    let full_out = ProcessCommand::new("nvidia-smi")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();
    let self_pid = std::process::id();
    let mut processes: Vec<Value> = Vec::new();
    if let Ok(out) = full_out
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let mut in_processes = false;
        for line in text.lines() {
            if line.contains("Processes:") {
                in_processes = true;
                continue;
            }
            if !in_processes || !line.starts_with('|') {
                continue;
            }
            let inner = line.trim_matches(|c| c == '|' || c == ' ');
            let tokens: Vec<&str> = inner.split_whitespace().collect();
            // Typical WDDM row: `<gpu> N/A N/A <pid> <C|G|C+G> <name...> <mem>`
            if tokens.len() >= 7
                && tokens[0].bytes().all(|b| b.is_ascii_digit())
                && let Ok(pid) = tokens[3].parse::<u32>()
                && pid != self_pid
            {
                let proc_type = tokens[4];
                let mem = tokens[tokens.len() - 1];
                let name = tokens[5..tokens.len() - 1].join(" ");
                processes.push(json!({
                    "pid": pid,
                    "type": proc_type,
                    "name": name,
                    "memory": mem,
                }));
            }
        }
    }

    json!({
        "available": true,
        "driver_version": driver_version,
        "memory_total_mib": mem_total_mib,
        "memory_used_mib": mem_used_mib,
        "memory_free_mib": mem_free_mib,
        "gpu_utilization_pct": gpu_util_pct,
        "other_user_count": processes.len(),
        "processes": processes,
    })
}

#[cfg(windows)]
fn disk_free_space(path: &Path) -> Option<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory_name: *const u16,
            free_bytes_available: *mut u64,
            total_number_of_bytes: *mut u64,
            total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    // Walk up to an existing ancestor directory so non-existent leaf paths still query their drive.
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            probe = std::env::current_dir().ok()?;
            break;
        }
    }
    let wide: Vec<u16> = probe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail: u64 = 0;
    let mut total: u64 = 0;
    let mut free: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    (ok != 0).then_some((avail, total))
}

#[cfg(not(windows))]
fn disk_free_space(_path: &Path) -> Option<(u64, u64)> {
    None
}
