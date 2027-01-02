//! `rendom serve`: persistent warm headless engine for single stills and fast scene edits.
//!
//! Opens the GPU device, compiles shaders, and loads/compacts static meshes and BLASes once at
//! startup, then serves one checked still per JSON line (or simple flag line) on stdin/stdout.
//! Unchanged GPU meshes, BLASes, pictures, and shaders stay resident across scene edits.

use crate::commands::model_rounds;
use crate::commands::usage_error;
use crate::still::{self, Asked, Kept};
use crate::table::{Action, Arg, Command, Example, FRAME_ERRORS};
use rendom_core::{Envelope, Error, Failure};
use rendom_render::{Quality, View};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

pub const COMMANDS: &[Command] = &[Command {
    path: &["serve"],
    topic: "looking",
    summary: "Warm GPU still server (JSON lines).",
    usage: "rendom serve [--scene FILE] [--time FILE] [--quality NAME] [--view NAME] [--samples N] [--model FILE] [--function NAME=FILE.slang] [--origin X,Y,Z] [--error MM] [--cpu] [--verbose] [--json]",
    args: &[
        Arg {
            name: "--scene",
            value: "FILE",
            required: false,
            unit: "path",
            default: "scene.json in this folder (when --model is not given)",
            about: "Default scene JSON warmed at startup and reused across requests.",
        },
        Arg {
            name: "--model",
            value: "FILE",
            required: false,
            unit: "path",
            default: "none",
            about: "Heavy reference GLB kept warm in memory for fast model try/mix/edit/tune/turn requests.",
        },
        Arg {
            name: "--function",
            value: "NAME=FILE.slang",
            required: false,
            unit: "formula",
            default: "none",
            about: "Optional distance formula kept compiled in memory for --model rounds.",
        },
        Arg {
            name: "--origin",
            value: "X,Y,Z",
            required: false,
            unit: "metres",
            default: "0,0,0",
            about: "Origin offset for --function.",
        },
        Arg {
            name: "--error",
            value: "MM",
            required: false,
            unit: "millimetres",
            default: "3",
            about: "Plane fitting error for --model regions.",
        },
        Arg {
            name: "--cpu",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Use CPU shading for --model rounds instead of opening the GPU.",
        },
        Arg {
            name: "--time",
            value: "FILE",
            required: false,
            unit: "path",
            default: "clock.json beside --scene, else time.json there",
            about: "Default film time file.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: Quality::DEFAULT,
            about: "Default quality preset (clay, raw, draft, look, or final).",
        },
        Arg {
            name: "--view",
            value: "NAME",
            required: false,
            unit: "view name",
            default: "film",
            about: "Film, clay, wire, depth, normals, light, hidden or mirrors.",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "from --quality",
            about: "Default samples per pixel override.",
        },
        Arg {
            name: "--verbose",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Print per-frame progress lines on stderr (by default only one startup line and errors are written).",
        },
        Arg {
            name: "--json",
            value: "",
            required: false,
            unit: "switch",
            default: "always on",
            about: "Always emits one JSON envelope line per event on stdout.",
        },
    ],
    example: Example {
        command: "rendom serve --scene scene.json --quality clay",
        needs_gpu: true,
        expect: "Emits a ready JSON envelope on stdout, then renders one checked still per JSON line on stdin until EOF or quit.",
    },
    errors: FRAME_ERRORS,
    next: "Send {\"at\":\"0f\",\"out\":\"out/f.png\"} lines to stdin; send {\"quit\":true} or close stdin to exit.",
    needs_gpu: true,
    run: Action::Stream(run),
}];

static SERVE_STOP: AtomicBool = AtomicBool::new(false);

struct ServeStopGuard;

impl ServeStopGuard {
    fn install() -> Self {
        SERVE_STOP.store(false, Ordering::Release);
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetConsoleCtrlHandler(
                    handler: Option<unsafe extern "system" fn(u32) -> i32>,
                    add: i32,
                ) -> i32;
            }
            unsafe {
                SetConsoleCtrlHandler(Some(serve_ctrl_handler), 1);
            }
        }
        Self
    }
}

impl Drop for ServeStopGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn SetConsoleCtrlHandler(
                    handler: Option<unsafe extern "system" fn(u32) -> i32>,
                    add: i32,
                ) -> i32;
            }
            unsafe {
                SetConsoleCtrlHandler(Some(serve_ctrl_handler), 0);
            }
        }
        SERVE_STOP.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
unsafe extern "system" fn serve_ctrl_handler(_ctrl_type: u32) -> i32 {
    if SERVE_STOP.swap(true, Ordering::AcqRel) {
        0
    } else {
        1
    }
}

fn stop_requested() -> bool {
    SERVE_STOP.load(Ordering::Acquire)
}

#[derive(Debug, Clone)]
struct Defaults {
    scene: PathBuf,
    has_scene: bool,
    time: Option<PathBuf>,
    quality: String,
    view: View,
    samples: Option<u32>,
    model: Option<PathBuf>,
    function: Option<String>,
    origin: Option<String>,
    error_mm: f32,
    cpu: bool,
    verbose: bool,
}

impl Defaults {
    fn read(words: &[String]) -> Result<Self, Error> {
        let usage = COMMANDS[0].usage;
        let mut scene: Option<String> = None;
        let mut time: Option<String> = None;
        let mut quality: Option<String> = None;
        let mut view = None;
        let mut samples_str: Option<String> = None;
        let mut model: Option<String> = None;
        let mut function: Option<String> = None;
        let mut origin: Option<String> = None;
        let mut error_str: Option<String> = None;
        let mut cpu = false;
        let mut verbose = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            if word == "--json" {
                continue;
            }
            if word == "--cpu" {
                cpu = true;
                continue;
            }
            if word == "--verbose" {
                verbose = true;
                continue;
            }
            let slot = match word.as_str() {
                "--scene" => &mut scene,
                "--time" => &mut time,
                "--quality" => &mut quality,
                "--view" => &mut view,
                "--samples" => &mut samples_str,
                "--model" => &mut model,
                "--function" => &mut function,
                "--origin" => &mut origin,
                "--error" => &mut error_str,
                _ => return Err(usage_error(format!("unknown flag \"{word}\""), usage)),
            };
            let value = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_error(format!("{word} requires a value"), usage))?;
            if slot.replace(value.clone()).is_some() {
                return Err(usage_error(format!("{word} stands there twice"), usage));
            }
        }

        let samples = match samples_str {
            None => None,
            Some(raw) => Some(
                raw.parse::<u32>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| {
                        usage_error(format!("--samples \"{raw}\" must be an integer >= 1"), usage)
                    })?,
            ),
        };
        let error_mm = match error_str {
            None => 3.0,
            Some(raw) => raw
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    usage_error(format!("--error \"{raw}\" must be a positive number in mm"), usage)
                })?,
        };
        let quality = quality.unwrap_or_else(|| Quality::DEFAULT.to_owned());
        Quality::named(&quality)?;
        let has_scene = scene.is_some() || model.is_none();

        Ok(Self {
            scene: PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned())),
            has_scene,
            time: time.map(PathBuf::from),
            quality,
            view: view.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
            samples,
            model: model.map(PathBuf::from),
            function,
            origin,
            error_mm,
            cpu,
            verbose,
        })
    }
}

enum LineAction {
    Quit,
    Draw { asked: Asked, reload: bool },
    Model(Vec<String>),
}

fn envelope(result: Result<(Value, Vec<String>), Error>) -> Envelope {
    Envelope {
        command: "serve".into(),
        result,
    }
}

fn write_envelope(env: &Envelope) -> bool {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", env.to_json())
        .and_then(|()| out.flush())
        .is_ok()
}

fn req_usage(msg: impl Into<String>) -> Error {
    Error::new(
        Failure::Usage,
        "cli.usage",
        msg,
        "send {\"at\":\"20f\",\"out\":\"out/f.png\"} or {\"quit\":true}",
    )
}

fn parse_at_value(val: &Value) -> Result<Vec<String>, Error> {
    let mut out = Vec::new();
    match val {
        Value::String(s) => {
            for part in s.split(',') {
                let t = part.trim();
                if t.is_empty() {
                    return Err(req_usage("\"at\" has an empty entry"));
                }
                out.push(t.to_owned());
            }
        }
        Value::Number(n) => {
            if let Some(frame) = n.as_u64() {
                out.push(format!("{frame}f"));
            } else if let Some(secs) = n.as_f64() && secs.is_finite() {
                out.push(secs.to_string());
            } else {
                return Err(req_usage("\"at\" number must be a non-negative integer or finite seconds"));
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(req_usage("\"at\" array must not be empty"));
            }
            for item in items {
                out.extend(parse_at_value(item)?);
            }
        }
        _ => return Err(req_usage("\"at\" must be a string, number, or array")),
    }
    if out.is_empty() {
        return Err(req_usage("\"at\" is missing"));
    }
    Ok(out)
}

fn parse_scenes_value(val: &Value) -> Result<Vec<PathBuf>, Error> {
    match val {
        Value::String(s) if !s.trim().is_empty() => Ok(vec![PathBuf::from(s)]),
        Value::Array(items) if !items.is_empty() => items
            .iter()
            .map(|v| {
                v.as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .ok_or_else(|| req_usage("\"scene\" array elements must be non-empty strings"))
            })
            .collect(),
        _ => Err(req_usage("\"scene\" must be a non-empty string or array of strings")),
    }
}

fn parse_json_request(line: &str, defaults: &Defaults) -> Result<LineAction, Error> {
    let value: Value = serde_json::from_str(line)
        .map_err(|e| req_usage(format!("invalid request JSON: {e}")))?;
    let Some(map) = value.as_object() else {
        return Err(req_usage("request must be a JSON object"));
    };
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "at" | "out" | "scene" | "time" | "quality" | "view" | "samples" | "linear" | "reload" | "quit" | "model"
        ) {
            return Err(req_usage(format!("unknown request field \"{key}\"")));
        }
    }
    if let Some(q) = map.get("quit") {
        match q.as_bool() {
            Some(true) => return Ok(LineAction::Quit),
            Some(false) => {}
            None => return Err(req_usage("\"quit\" must be a boolean")),
        }
    }
    if let Some(model_val) = map.get("model") {
        let words = match model_val {
            Value::Array(items) if !items.is_empty() => items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| req_usage("\"model\" array items must be strings"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            Value::String(s) if !s.trim().is_empty() => split_simple_words(s)?,
            _ => return Err(req_usage("\"model\" must be a non-empty string or array of strings")),
        };
        return Ok(LineAction::Model(words));
    }
    let at_val = map
        .get("at")
        .ok_or_else(|| req_usage("request is missing \"at\""))?;
    let at = parse_at_value(at_val)?;
    let scenes = match map.get("scene") {
        Some(v) => parse_scenes_value(v)?,
        None => vec![defaults.scene.clone()],
    };
    let time = match map.get("time") {
        Some(Value::Null) => None,
        Some(Value::String(s)) => Some(PathBuf::from(s)),
        Some(_) => return Err(req_usage("\"time\" must be a string or null")),
        None => defaults.time.clone(),
    };
    let quality_override = match map.get("quality") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(req_usage("\"quality\" must be a string")),
        None => None,
    };
    let view = match map.get("view") {
        Some(Value::String(name)) => name.parse()?,
        Some(_) => return Err(req_usage(r#""view" must be a string"#)),
        None => defaults.view,
    };
    let samples = match map.get("samples") {
        Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .filter(|&u| u >= 1)
                .ok_or_else(|| req_usage("\"samples\" must be an integer >= 1"))?;
            Some(v)
        }
        Some(_) => return Err(req_usage("\"samples\" must be an integer >= 1")),
        None => {
            if quality_override.is_some() {
                None
            } else {
                defaults.samples
            }
        }
    };
    let quality = quality_override.unwrap_or_else(|| defaults.quality.clone());
    let out = match map.get("out") {
        Some(Value::Null) | None => None,
        Some(Value::String(s)) => Some(PathBuf::from(s)),
        Some(_) => return Err(req_usage("\"out\" must be a string")),
    };
    let linear = match map.get("linear") {
        Some(Value::Null) | None => None,
        Some(Value::String(s)) => Some(PathBuf::from(s)),
        Some(_) => return Err(req_usage("\"linear\" must be a string")),
    };
    let reload = match map.get("reload") {
        Some(v) => v
            .as_bool()
            .ok_or_else(|| req_usage("\"reload\" must be a boolean"))?,
        None => true,
    };
    Ok(LineAction::Draw {
        asked: Asked {
            scenes,
            time,
            at,
            quality,
            view,
            samples,
            out,
            linear,
        },
        reload,
    })
}

fn split_simple_words(line: &str) -> Result<Vec<String>, Error> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else if c == '\\' && q == '"' && let Some(next) = chars.next() {
                cur.push(next);
            } else {
                cur.push(c);
            }
        } else if c == '"' || c == '\'' {
            quote = Some(c);
        } else if c.is_whitespace() {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if quote.is_some() {
        return Err(req_usage("unclosed quote in command line"));
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    Ok(words)
}

fn parse_line(line: &str, defaults: &Defaults) -> Result<LineAction, Error> {
    let trimmed = line.trim();
    if trimmed.starts_with('{') {
        return parse_json_request(trimmed, defaults);
    }
    if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
        return Ok(LineAction::Quit);
    }
    let words = split_simple_words(trimmed)?;
    if words.first().is_some_and(|w| w == "model") {
        return Ok(LineAction::Model(words[1..].to_vec()));
    }
    let mut reload = true;
    let mut filtered = Vec::with_capacity(words.len() + 6);
    let mut has_scene = false;
    let mut has_time = false;
    let mut has_quality = false;
    let mut has_view = false;
    let mut has_samples = false;
    for word in words {
        match word.as_str() {
            "--no-reload" => reload = false,
            "--reload" => reload = true,
            _ => {
                if word == "--scene" {
                    has_scene = true;
                } else if word == "--time" {
                    has_time = true;
                } else if word == "--quality" {
                    has_quality = true;
                } else if word == "--view" {
                    has_view = true;
                } else if word == "--samples" {
                    has_samples = true;
                }
                filtered.push(word);
            }
        }
    }
    if !has_scene {
        filtered.push("--scene".into());
        filtered.push(defaults.scene.to_string_lossy().into_owned());
    }
    if !has_time
        && let Some(t) = &defaults.time
    {
        filtered.push("--time".into());
        filtered.push(t.to_string_lossy().into_owned());
    }
    if !has_quality {
        filtered.push("--quality".into());
        filtered.push(defaults.quality.clone());
    }
    if !has_view {
        filtered.push("--view".into());
        filtered.push(defaults.view.name().into());
    }
    if !has_samples
        && !has_quality
        && let Some(s) = defaults.samples
    {
        filtered.push("--samples".into());
        filtered.push(s.to_string());
    }
    let asked = Asked::read(&filtered)?;
    Ok(LineAction::Draw { asked, reload })
}

fn run(words: &[String]) -> i32 {
    let defaults = match Defaults::read(words) {
        Ok(d) => d,
        Err(err) => {
            let env = envelope(Err(err));
            let code = env.exit_code();
            let _ = write_envelope(&env);
            return code;
        }
    };

    rendom_scene::keep_tables();
    let started = std::time::Instant::now();
    let mut kept = Kept::default();
    kept.quiet = !defaults.verbose;
    let mut model_session = if let Some(ref model_path) = defaults.model {
        let formula = if let Some(ref spec) = defaults.function {
            let (name, file) = match spec
                .split_once('=')
                .ok_or_else(|| usage_error("give --function NAME=FILE.slang", COMMANDS[0].usage))
            {
                Ok(pair) => pair,
                Err(err) => {
                    let env = envelope(Err(err));
                    let code = env.exit_code();
                    let _ = write_envelope(&env);
                    return code;
                }
            };
            let origin = if let Some(ref text) = defaults.origin {
                let coords: Vec<f32> = text
                    .split(',')
                    .filter_map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
                    .collect();
                if coords.len() != 3 || text.split(',').count() != 3 {
                    let env = envelope(Err(usage_error(
                        "--origin must be X,Y,Z in metres",
                        COMMANDS[0].usage,
                    )));
                    let code = env.exit_code();
                    let _ = write_envelope(&env);
                    return code;
                }
                [coords[0], coords[1], coords[2]]
            } else {
                [0.0, 0.0, 0.0]
            };
            let canonical = match std::fs::canonicalize(file) {
                Ok(p) => p,
                Err(why) => {
                    let env = envelope(Err(Error::new(
                        Failure::NotFound,
                        "model.function",
                        format!("cannot open formula file: {why}"),
                        "check --function NAME=FILE.slang",
                    )));
                    let code = env.exit_code();
                    let _ = write_envelope(&env);
                    return code;
                }
            };
            Some((name.to_owned(), canonical, origin))
        } else {
            None
        };
        let cpu = defaults.cpu || std::env::var_os("RENDOM_MODEL_CPU").is_some();
        match model_rounds::Session::open(model_path, defaults.error_mm, formula, cpu) {
            Ok(session) => Some(session),
            Err(err) => {
                let env = envelope(Err(err));
                let code = env.exit_code();
                let _ = write_envelope(&env);
                return code;
            }
        }
    } else {
        None
    };

    let ready_data = if defaults.has_scene {
        let warm = match still::warm_scene(
            &defaults.scene,
            defaults.time.as_deref(),
            &defaults.quality,
            defaults.samples,
            &mut kept,
        ) {
            Ok(w) => w,
            Err(err) => {
                let env = envelope(Err(err));
                let code = env.exit_code();
                let _ = write_envelope(&env);
                return code;
            }
        };
        let mut data = json!({
            "ready": true,
            "scene": warm.scene,
            "time": warm.time,
            "quality": warm.quality,
            "samples": warm.samples,
            "card": warm.card,
            "shaders": warm.shaders,
            "wall_ms": warm.wall_ms,
            "reloaded": {
                "scene": true,
                "time": true,
                "shaders_compiled": warm.stats.shaders_compiled,
                "shaders_cached": warm.stats.shaders_cached,
                "meshes_loaded": warm.stats.meshes_loaded,
                "meshes_cached": warm.stats.meshes_cached,
                "blas_built": warm.stats.blas_built,
                "blas_cached": warm.stats.blas_cached,
                "meshes_bundle_hit": warm.stats.meshes_bundle_hit,
                "skins_cached": warm.stats.skins_cached,
                "pictures_loaded": warm.stats.pictures_loaded,
                "pictures_cached": warm.stats.pictures_cached,
            }
        });
        if let Some(ref session) = model_session {
            data["model"] = session.summary();
        }
        if !defaults.verbose {
            let card = warm.card["name"].as_str().unwrap_or("gpu");
            eprintln!("serve   ready: {} on {card} ({})", warm.scene, warm.quality);
        }
        data
    } else {
        let session = model_session.as_ref().expect("model session opened");
        if !defaults.verbose {
            eprintln!("serve   ready: model");
        }
        json!({
            "ready": true,
            "model": session.summary(),
            "wall_ms": started.elapsed().as_secs_f64() * 1e3,
        })
    };

    let ready_env = envelope(Ok((ready_data, Vec::new())));
    if !write_envelope(&ready_env) {
        return 0;
    }

    let _guard = ServeStopGuard::install();
    let stdin = std::io::stdin();
    let mut reader = std::io::BufReader::new(stdin.lock());
    let mut line = String::new();
    let mut request_num: u64 = 0;

    loop {
        if stop_requested() {
            return 0;
        }
        line.clear();
        let bytes = match reader.read_line(&mut line) {
            Ok(0) => return 0, // clean EOF
            Ok(n) => n,
            Err(_) => return 0,
        };
        if bytes == 0 || stop_requested() {
            return 0;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match parse_line(trimmed, &defaults) {
            Ok(LineAction::Quit) => {
                let quit_env = envelope(Ok((
                    json!({"quit": true, "requests": request_num}),
                    Vec::new(),
                )));
                let _ = write_envelope(&quit_env);
                return 0;
            }
            Ok(LineAction::Model(words)) => {
                request_num += 1;
                let t0 = std::time::Instant::now();
                let mut env = match model_session.as_mut() {
                    Some(session) => session.serve(&words),
                    None => envelope(Err(req_usage(
                        "start rendom serve with --model HEAVY.glb to handle model requests",
                    ))),
                };
                if let Ok((ref mut data, _)) = env.result {
                    data["warm"] = json!(true);
                    data["request"] = json!(request_num);
                    data["wall_ms"] = json!(t0.elapsed().as_secs_f64() * 1e3);
                }
                if let Err(ref err) = env.result {
                    eprintln!("error   {}: {}", err.code, err.message);
                }
                if !write_envelope(&env) {
                    return 0;
                }
            }
            Ok(LineAction::Draw { asked, reload }) => {
                request_num += 1;
                let res = still::draw_served(&asked, &mut kept, reload);
                let lost = res.as_ref().is_err_and(|e| e.code == "gpu.device_lost");
                let env = match res {
                    Ok(mut served) => {
                        served.data["warm"] = json!(true);
                        served.data["request"] = json!(request_num);
                        served.data["timings"] = served.timings;
                        served.data["reloaded"] = served.reloaded;
                        envelope(Ok((served.data, Vec::new())))
                    }
                    Err(mut err) => {
                        if err.code == "clock.outside" && !err.next.contains("clock set end") {
                            err.next = format!(
                                "{}; to lengthen film and shot: rendom clock set end SECONDS --shots --by NAME",
                                err.next
                            );
                        }
                        eprintln!("error   {}: {}", err.code, err.message);
                        envelope(Err(err))
                    }
                };
                if !write_envelope(&env) {
                    return 0;
                }
                if lost {
                    kept.clear_gpu();
                    return env.exit_code();
                }
            }
            Err(err) => {
                eprintln!("error   {}: {}", err.code, err.message);
                let env = envelope(Err(err));
                if !write_envelope(&env) {
                    return 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> Defaults {
        Defaults {
            scene: PathBuf::from("scene.json"),
            has_scene: true,
            time: None,
            quality: Quality::FILM.into(),
            view: View::Film,
            samples: Some(16),
            model: None,
            function: None,
            origin: None,
            error_mm: 3.0,
            cpu: false,
            verbose: false,
        }
    }

    #[test]
    fn json_request_parses_overrides_and_quit() {
        let d = defaults();
        match parse_line(r#"{"quit": true}"#, &d).unwrap() {
            LineAction::Quit => {}
            _ => panic!("expected Quit"),
        }
        match parse_line(r#"{"at": "20f", "out": "out/f.png", "reload": false}"#, &d).unwrap() {
            LineAction::Draw { asked, reload } => {
                assert_eq!(asked.at, vec!["20f"]);
                assert_eq!(asked.out, Some(PathBuf::from("out/f.png")));
                assert_eq!(asked.quality, Quality::FILM);
                assert_eq!(asked.samples, Some(16));
                assert!(!reload);
            }
            _ => panic!("expected Draw"),
        }
        // Changing quality without explicit samples resets samples to that quality's default.
        let req = format!(r#"{{"at": 5, "quality": "{}"}}"#, Quality::CLAY);
        match parse_line(&req, &d).unwrap() {
            LineAction::Draw { asked, reload } => {
                assert_eq!(asked.at, vec!["5f"]);
                assert_eq!(asked.quality, Quality::CLAY);
                assert_eq!(asked.samples, None);
                assert!(reload);
            }
            _ => panic!("expected Draw"),
        }
        assert!(parse_line(r#"{"at": "0f", "bogus": 1}"#, &d).is_err());
        assert!(parse_line(r#"{"at": "0f""#, &d).is_err());
    }

    #[test]
    fn simple_command_line_parses_and_inherits_defaults() {
        let d = defaults();
        match parse_line("--at 12f --out \"out/my frame.png\" --no-reload", &d).unwrap() {
            LineAction::Draw { asked, reload } => {
                assert_eq!(asked.at, vec!["12f"]);
                assert_eq!(asked.out, Some(PathBuf::from("out/my frame.png")));
                assert_eq!(asked.quality, Quality::FILM);
                assert_eq!(asked.samples, Some(16));
                assert!(!reload);
            }
            _ => panic!("expected Draw"),
        }
        assert!(matches!(parse_line("quit", &d).unwrap(), LineAction::Quit));
    }
}
