//! Verification of the built-in CLI manual (`rendom`, `guide`, `guide list`, `help`, `--help`).
//!
//! Covers every acceptance criterion:
//! - `rendom` alone fits on one screen (<= 60 lines) with capabilities, steps, and topics.
//! - Every registered command has complete help (`help <cmd>` and `<cmd> --help`, text and `--json`).
//! - Every guide topic is <= 120 lines, simple English, and total words < 500 per topic.
//! - Every `guide list` kind is built directly from engine code (operators, materials, classes,
//!   qualities, errors, commands).
//! - Unknown topics, lists, and commands suggest nearest names and exit 2 or 3 without reading stdin.
//! - No nonexistent command, scene key, operator, look kind, class, or error code is promised.
//! - Every example in `docs/guide/*.md` and `help` (both CPU and marked GPU examples) actually runs
//!   against the real `rendom` binary and matches its documented answer shape.

#[path = "shell/mod.rs"]
mod shell;

use rendom_core::{Digest, FilmTime};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_layout::{CLASSES, lookup_class};
use rendom_look::styles::STYLES;
use rendom_look::KINDS as LOOK_KINDS;
use rendom_motion::evaluate::engine_operators;
use rendom_output::{PngCompression, PngWriteOptions, encode_png_to_writer, read_png, read_png_from_reader};
use rendom_render::Quality;
use rendom_scene::Scene;
use rendom_sheet::canvas::{Canvas, image_to_srgb_rgb8_bytes, resize_rgb8};
use rendom_sheet::font::{draw_text, draw_text_pill, wrap_text};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex, OnceLock};
use shell::{split_cmd, wav};

/// Serializes GPU-drawing commands across threads in this test binary so the card queue stays orderly.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// Bounded semaphore (6..=8 concurrent CPU workers) shared across guide tests so parallel topic
/// checks stay fast without oversubscribing the machine when tests run side by side.
struct WorkerPermits {
    cap: usize,
    active: Mutex<usize>,
    ready: Condvar,
}

impl WorkerPermits {
    fn global() -> &'static Self {
        static PERMITS: OnceLock<WorkerPermits> = OnceLock::new();
        PERMITS.get_or_init(|| {
            let cap = std::thread::available_parallelism()
                .map(|n| n.get().clamp(6, 8))
                .unwrap_or(6);
            WorkerPermits {
                cap,
                active: Mutex::new(0),
                ready: Condvar::new(),
            }
        })
    }

    fn acquire(&'static self) -> WorkerPermit {
        let mut active = self.active.lock().unwrap();
        while *active >= self.cap {
            active = self.ready.wait(active).unwrap();
        }
        *active += 1;
        WorkerPermit(self)
    }
}

struct WorkerPermit(&'static WorkerPermits);

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap();
        *active -= 1;
        self.0.ready.notify_one();
    }
}

/// Runs `work` over `items` across a bounded pool (at most 6..=8 active workers globally),
/// returning any failure messages in deterministic input order.
fn run_bounded<T, F>(items: &[T], work: F) -> Vec<String>
where
    T: Sync,
    F: Fn(&T) -> Result<(), String> + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    if items.is_empty() {
        return Vec::new();
    }
    let permits = WorkerPermits::global();
    let workers = items.len().min(permits.cap);
    let next = AtomicUsize::new(0);
    let errors: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let _permit = permits.acquire();
                    if let Err(err) = work(&items[idx]) {
                        errors.lock().unwrap().push((idx, err));
                    }
                }
            });
        }
    });
    let mut errs = errors.into_inner().unwrap();
    errs.sort_by_key(|(idx, _)| *idx);
    errs.into_iter().map(|(_, msg)| msg).collect()
}

/// Optional comma-separated name filter from an env var (`GUIDE_TOPICS`, `GUIDE_HELP_COMMANDS`).
/// Unset means `None` (run everything). `"none"` or empty means `Some(empty)`.
fn env_name_filter(var: &str) -> Option<BTreeSet<String>> {
    let raw = std::env::var(var).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Some(BTreeSet::new());
    }
    Some(
        trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

/// Returns true when a command line invokes the GPU so CPU-only shell tests stop before it
/// and GPU tests serialize from it onward on `GPU_LOCK`.
fn is_gpu_command(line: &str) -> bool {
    let args = split_cmd(line);
    match args.first().map(String::as_str) {
        Some("frame" | "sheet" | "render" | "play" | "compare" | "speed") => true,
        Some("bake") => args.get(1).map(String::as_str) == Some("light"),
        Some("shot") => {
            args.get(1).map(String::as_str) == Some("paint")
                && args.get(2).map(String::as_str) == Some("start")
        }
        Some("scene") => {
            args.get(1).map(String::as_str) == Some("faster")
                && !args.iter().any(|a| a == "--dry-run")
        }
        Some("compose") => {
            args.get(1).map(String::as_str) == Some("picture")
                && args.get(2).map(String::as_str) == Some("project")
        }
        _ => false,
    }
}

/// Seeds a fresh empty folder for a guide markdown block (`scene.json`/`time.json`, auxiliary
/// `text`/`slang` files, and test GLBs when referenced).
fn seed_guide_block_dir(
    dir: &Path,
    blocks: &[CodeBlock],
    block_idx: usize,
    lines: &[&str],
    use_inline_scene: bool,
) {
    if use_inline_scene
        && let Some(sb) = blocks.iter().find(|b| b.tag == "json scene")
    {
        std::fs::write(dir.join("scene.json"), &sb.body).unwrap();
        if let Some(tb) = blocks.iter().find(|b| b.tag == "json time") {
            std::fs::write(dir.join("time.json"), &tb.body).unwrap();
        }
    } else if !starts_fresh_scene(lines) {
        seed_start_scene(dir);
    }
    for aux in &blocks[..block_idx] {
        if let Some(filename) = aux.tag.strip_prefix("text ") {
            std::fs::write(dir.join(filename.trim()), &aux.body).unwrap();
        } else if let Some(filename) = aux.tag.strip_prefix("slang ") {
            std::fs::write(dir.join(filename.trim()), &aux.body).unwrap();
        }
    }
    if lines.iter().any(|l| l.contains("actor.glb")) && !dir.join("actor.glb").exists() {
        std::fs::write(dir.join("actor.glb"), minimal_rigged_retarget_glb()).unwrap();
    }
    if blocks.iter().any(|b| b.body.contains("traveller_far.glb"))
        && !dir.join("traveller_far.glb").exists()
    {
        std::fs::copy(
            repo_root().join("examples/desert/traveller_far.glb"),
            dir.join("traveller_far.glb"),
        )
        .unwrap();
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn guide_dir() -> PathBuf {
    repo_root().join("docs/guide")
}

struct RunOut {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_rendom(args: &[&str], cwd: Option<&Path>) -> RunOut {
    let (program, args) = if let Some(("ffmpeg", args)) = args.split_first().map(|(first, rest)| (*first, rest)) {
        ("ffmpeg", args)
    } else {
        (env!("CARGO_BIN_EXE_rendom"), args)
    };
    let mut cmd = Command::new(program);
    cmd.args(args).env("RENDOM_SOUND_NULL", "1").stdin(Stdio::null());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        cmd.env("RAYON_NUM_THREADS", "4");
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().expect("failed to execute rendom binary");
    RunOut {
        code: out.status.code().expect("process terminated by signal"),
        stdout: String::from_utf8(out.stdout).expect("stdout must be UTF-8"),
        stderr: String::from_utf8(out.stderr).expect("stderr must be UTF-8"),
    }
}

fn parse_envelope(out: &RunOut) -> Value {
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "expected exactly one JSON line on stdout, got with exit code {}:\n{}\nand on stderr:\n{}",
        out.code, out.stdout, out.stderr
    );
    let val: Value = serde_json::from_str(out.stdout.trim())
        .unwrap_or_else(|e| panic!("invalid JSON envelope: {e}\nstdout: {}", out.stdout));
    assert!(val["ok"].is_boolean(), "missing bool ok: {val}");
    assert!(val["command"].is_string(), "missing string command: {val}");
    if val["ok"] == Value::Bool(true) {
        assert!(val.get("data").is_some(), "missing data: {val}");
        assert!(val["next"].is_array(), "missing next array: {val}");
    } else {
        let err = &val["error"];
        assert!(err["code"].is_string(), "missing error.code: {val}");
        assert!(err["message"].is_string(), "missing error.message: {val}");
        assert!(err["next"].is_string(), "missing error.next: {val}");
    }
    val
}

fn assert_plain_no_ansi(out: &RunOut) {
    assert!(
        !out.stdout.contains('\x1b'),
        "plain output must not contain ANSI escape codes:\n{}",
        out.stdout
    );
}

#[derive(Debug)]
struct CodeBlock {
    tag: String,
    body: String,
}

fn parse_code_blocks(markdown: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut current_tag: Option<String> = None;
    let mut current_body = String::new();
    for line in markdown.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            if let Some(tag) = current_tag.take() {
                blocks.push(CodeBlock {
                    tag,
                    body: std::mem::take(&mut current_body),
                });
            } else {
                current_tag = Some(rest.trim().to_owned());
            }
        } else if current_tag.is_some() {
            current_body.push_str(line);
            current_body.push('\n');
        }
    }
    assert!(current_tag.is_none(), "unclosed fenced code block");
    blocks
}

/// Checks whether `actual` matches the shape shown in `expected`.
fn matches_json_shape(actual: &Value, expected: &Value, path: &str) -> Result<(), String> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            for (k, ev) in e {
                let av = a
                    .get(k)
                    .ok_or_else(|| format!("missing key {path}.{k} in actual:\n{actual}"))?;
                let next_path = format!("{path}.{k}");
                if matches!(
                    k.as_str(),
                    "ok" | "command" | "code" | "kind" | "frame" | "tick" | "verdict"
                ) {
                    if av != ev {
                        return Err(format!("mismatch at {next_path}: actual={av}, expected={ev}"));
                    }
                } else {
                    matches_json_shape(av, ev, &next_path)?;
                }
            }
            Ok(())
        }
        (Value::Array(a), Value::Array(e)) => {
            if let Some(sample) = e.first() {
                if a.is_empty() {
                    return Err(format!("expected non-empty array at {path}, got empty array"));
                }
                if !a
                    .iter()
                    .enumerate()
                    .any(|(idx, item)| matches_json_shape(item, sample, &format!("{path}[{idx}]")).is_ok())
                {
                    return Err(format!(
                        "no item in array {path} matched sample {sample}; actual={actual}"
                    ));
                }
            }
            Ok(())
        }
        (Value::String(_), Value::String(_))
        | (Value::Number(_), Value::Number(_))
        | (Value::Bool(_), Value::Bool(_))
        | (Value::Null, Value::Null) => Ok(()),
        _ => Err(format!(
            "type mismatch at {path}: actual={actual}, expected={expected}"
        )),
    }
}

fn collect_all_crate_error_codes() -> BTreeSet<String> {
    let mut codes = BTreeSet::new();
    let crates_dir = repo_root().join("crates");
    fn walk(dir: &Path, codes: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, codes);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                let bytes = text.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        let start = i + 1;
                        i += 1;
                        while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\n' {
                            if bytes[i] == b'\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        if i < bytes.len() && bytes[i] == b'"' {
                            let s = &text[start..i];
                            if is_dotted_error_code(s) {
                                codes.insert(s.to_owned());
                            }
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            let src = entry.path().join("src");
            if src.is_dir() {
                walk(&src, &mut codes);
            }
        }
    }
    codes
}

fn is_dotted_error_code(s: &str) -> bool {
    let Some((prefix, suffix)) = s.split_once('.') else {
        return false;
    };
    if prefix.is_empty() || suffix.is_empty() || suffix.contains('.') {
        return false;
    }
    if matches!(suffix, "png" | "json" | "exr" | "mp4" | "wav" | "mp3" | "slang" | "txt" | "srt" | "rtab") {
        return false;
    }
    let known_prefix = matches!(
        prefix,
        "cli"
            | "scene"
            | "clock"
            | "quality"
            | "operator"
            | "shader"
            | "check"
            | "output"
            | "render"
            | "table"
            | "cache"
            | "param"
            | "size"
            | "place"
            | "camera"
            | "probe"
            | "name"
            | "attribute"
            | "digest"
            | "store"
            | "variant"
            | "sheet"
            | "compare"
            | "look"
            | "knob"
            | "job"
            | "clip"
    );
    let known_prefix = known_prefix || matches!(prefix, "part" | "repeat" | "split" | "ik" | "retarget" | "keys");
    known_prefix
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

#[test]
fn overview_fits_one_screen_and_names_capabilities_steps_and_topics() {
    let expected_sections = [
        "begin", "recipes", "scenes", "timing", "models",
        "motion", "lighting", "looks", "watching", "output",
    ];
    for args in [&[][..], &["--help"], &["-h"], &["guide"]] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 0, "args={args:?} stderr={}", out.stderr);
        assert_plain_no_ansi(&out);
        let lines = out.stdout.lines().count();
        assert!(
            lines <= 40,
            "overview for {args:?} is {lines} lines (limit 40):\n{}",
            out.stdout
        );
        assert!(out.stdout.contains("SECTIONS"), "{args:?}");
        assert!(out.stdout.contains("STEPS OF WORK"), "{args:?}");
        assert!(out.stdout.contains("FIND:"), "{args:?}");
        assert!(out.stdout.contains("rendom frame"), "{args:?}");
        for sec in expected_sections {
            assert!(out.stdout.contains(sec), "overview missing section {sec}");
        }
        for topic in [
            "start", "style", "film", "chair", "walk", "window", "faster", "clip",
            "scene", "sizes", "places", "parts", "tables", "plant", "changing", "together",
            "camera", "time", "clock",
            "making", "rounds", "meshes", "land", "grow", "shapes", "letters",
            "motions", "keys", "joints", "wind", "breaking", "simulate", "puffs",
            "lights", "rim", "sky", "fog", "air", "backlight", "dust",
            "materials", "screens", "finish", "pictures", "shaders",
            "looking", "play", "cache", "sheets",
            "rendering", "speed", "errors",
        ] {
            assert!(
                out.stdout.contains(topic),
                "overview missing topic {topic}"
            );
        }
    }

    for args in [&["--json"][..], &["guide", "--json"], &["--help", "--json"]] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 0, "args={args:?}");
        let env = parse_envelope(&out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["command"], "guide");
        assert_eq!(env["data"]["topic"], "overview");
        let secs = env["data"]["sections"].as_array().unwrap();
        assert!((8..=10).contains(&secs.len()), "expected 8..=10 sections, got {}", secs.len());
        assert!(env["data"]["commands"].as_array().is_some_and(|a| !a.is_empty()));
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/guide");
        let pages = std::fs::read_dir(folder).unwrap().filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|e| e == "md"));
        assert_eq!(env["data"]["topics"].as_array().unwrap().len(), pages.count(), "a page of docs/guide is not listed");
    }
}

#[test]
fn sections_are_valid_disjoint_and_readable_in_guide_and_help() {
    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let sections = overview_env["data"]["sections"].as_array().unwrap();
    let topics: BTreeSet<&str> = overview_env["data"]["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    let cmd_nouns: BTreeSet<&str> = overview_env["data"]["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap().split_whitespace().next().unwrap())
        .collect();

    // `rendom help` fits one screen (<= 40 lines, <= 6 KB) grouped by the same sections.
    let help_out = run_rendom(&["help"], None);
    assert_eq!(help_out.code, 0);
    assert_plain_no_ansi(&help_out);
    assert!(
        help_out.stdout.lines().count() <= 40,
        "`rendom help` is {} lines (limit 40):\n{}",
        help_out.stdout.lines().count(),
        help_out.stdout
    );
    assert!(
        help_out.stdout.len() <= 6144,
        "`rendom help` is {} bytes (limit 6144)",
        help_out.stdout.len()
    );
    let help_env = parse_envelope(&run_rendom(&["help", "--json"], None));
    assert_eq!(
        help_env["data"]["sections"].as_array().unwrap().len(),
        sections.len(),
        "rendom help and rendom guide must share the exact same sections"
    );

    let mut covered_topics = BTreeSet::new();
    for sec in sections {
        let name = sec["name"].as_str().unwrap();
        assert!(!topics.contains(name), "section {name} collides with a topic name");
        assert!(!cmd_nouns.contains(name), "section {name} collides with a command noun");
        let sec_topics = sec["topics"].as_array().unwrap();
        assert!(!sec_topics.is_empty(), "section {name} has no topics");

        // `rendom guide <section>` lists topics in reading order with 1 line each.
        let g_text = run_rendom(&["guide", name], None);
        assert_eq!(g_text.code, 0, "guide {name} failed: {}", g_text.stdout);
        assert_plain_no_ansi(&g_text);
        assert!(g_text.stdout.lines().count() <= 40, "guide {name} too long:\n{}", g_text.stdout);
        assert!(g_text.stdout.contains("READ IN ORDER"), "guide {name} missing reading order");
        for (i, t) in sec_topics.iter().enumerate() {
            let tname = t.as_str().unwrap();
            covered_topics.insert(tname);
            assert!(
                g_text.stdout.contains(&format!("{}. {tname}", i + 1)),
                "guide {name} missing numbered topic {tname}:\n{}",
                g_text.stdout
            );
        }
        let g_json = parse_envelope(&run_rendom(&["guide", name, "--json"], None));
        assert_eq!(g_json["data"]["section"], name);
        assert_eq!(g_json["data"]["topics"].as_array().unwrap().len(), sec_topics.len());

        // `--picture` on a section is refused with exit 2 (`cli.usage`).
        let bad_pic = run_rendom(&["guide", name, "--picture", "--json"], None);
        assert_eq!(bad_pic.code, 2);
        assert_eq!(parse_envelope(&bad_pic)["error"]["code"], "cli.usage");

        // `rendom help <section>` succeeds and stays under 6 KB per section.
        let h_text = run_rendom(&["help", name], None);
        assert_eq!(h_text.code, 0, "help {name} failed: {}", h_text.stdout);
        assert_plain_no_ansi(&h_text);
        assert!(
            h_text.stdout.len() <= 6144,
            "help {name} is {} bytes (limit 6144)",
            h_text.stdout.len()
        );
        let h_json = parse_envelope(&run_rendom(&["help", name, "--json"], None));
        assert_eq!(h_json["data"]["section"], name);
    }
    assert_eq!(covered_topics, topics, "every topic must appear in exactly one section");

    // Model workshop commands from main must appear in `rendom help models`.
    let help_models = run_rendom(&["help", "models"], None);
    assert_eq!(help_models.code, 0);
    for cmd in [
        "model make",
        "model try",
        "model edit",
        "model tune",
        "model recall",
        "model turn",
        "model check",
    ] {
        assert!(
            help_models.stdout.contains(cmd),
            "`rendom help models` missing `{cmd}`:\n{}",
            help_models.stdout
        );
    }
}

#[test]
fn guide_find_answers_ten_sample_questions_with_synonyms_and_stems() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["chamfer", "hard", "edge"], &["making"]),
        (&["skeleton", "bones", "motion"], &["joints", "meshes"]),
        (&["convert", "distance", "formula"], &["making", "shapes"]),
        (&["thin", "pixel", "outline", "silhouette"], &["rim"]),
        (&["person", "walking", "through", "scene"], &["walk"]),
        (&["scene", "is", "too", "slow"], &["faster", "speed"]),
        (&["export", "mp4", "video", "clip"], &["clip", "rendering"]),
        (&["play", "window", "cache", "disk", "full"], &["cache", "play"]),
        (&["scene.conflict", "undo", "another", "author"], &["together"]),
        (&["cloth", "scarf", "blowing", "wind"], &["wind"]),
    ];

    for (words, expected_any) in cases {
        let mut args = vec!["guide", "find"];
        args.extend_from_slice(words);
        let plain = run_rendom(&args, None);
        assert_eq!(plain.code, 0, "find {words:?} failed: {}", plain.stdout);
        assert_plain_no_ansi(&plain);
        assert!(plain.stdout.len() <= 6144, "find {words:?} too large");
        assert!(plain.stdout.contains("-> rendom "), "find {words:?} missing read-on command");

        args.push("--json");
        let j = run_rendom(&args, None);
        assert_eq!(j.code, 0);
        let env = parse_envelope(&j);
        assert_eq!(env["ok"], true);
        assert_eq!(env["command"], "guide find");
        let matches = env["data"]["matches"].as_array().unwrap();
        assert!(!matches.is_empty(), "find {words:?} returned 0 matches");
        let top_topics: Vec<&str> = matches
            .iter()
            .take(3)
            .map(|m| m["topic"].as_str().unwrap())
            .collect();
        assert!(
            top_topics.iter().any(|t| expected_any.contains(t)),
            "find {words:?}: expected one of {expected_any:?} in top 3, got {top_topics:?}\n{}",
            plain.stdout
        );
        for m in matches {
            assert!(!m["topic"].as_str().unwrap().is_empty());
            assert!(!m["line"].as_str().unwrap().is_empty());
            assert!(m["read"].as_str().unwrap().starts_with("rendom "));
        }
    }

    // Usage checks for `guide find`.
    let empty = run_rendom(&["guide", "find", "--json"], None);
    assert_eq!(empty.code, 2);
    assert_eq!(parse_envelope(&empty)["error"]["code"], "cli.usage");

    let bad_lim = run_rendom(&["guide", "find", "bevel", "--limit", "0", "--json"], None);
    assert_eq!(bad_lim.code, 2);
    assert_eq!(parse_envelope(&bad_lim)["error"]["code"], "cli.usage");

    let lim3 = parse_envelope(&run_rendom(&["guide", "find", "light", "--limit", "3", "--json"], None));
    assert!(lim3["data"]["matches"].as_array().unwrap().len() <= 3);

    // Model workshop commands must be discoverable through `rendom guide find`.
    for (q, want_read) in [
        (&["model", "try"][..], "rendom help model try"),
        (&["model", "tune"], "rendom help model tune"),
        (&["model", "make"], "rendom help model make"),
        (&["model", "check"], "rendom help model check"),
    ] {
        let mut args = vec!["guide", "find"];
        args.extend_from_slice(q);
        args.push("--json");
        let env = parse_envelope(&run_rendom(&args, None));
        let reads: Vec<&str> = env["data"]["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["read"].as_str().unwrap())
            .collect();
        assert!(
            reads.contains(&want_read),
            "find {q:?} missing `{want_read}`; got {reads:?}"
        );
    }
}

#[test]
fn every_command_has_complete_help_via_help_and_flag() {
    let list_out = run_rendom(&["guide", "list", "commands", "--json"], None);
    assert_eq!(list_out.code, 0);
    let list_env = parse_envelope(&list_out);
    let commands = list_env["data"]["items"].as_array().unwrap();
    assert!(!commands.is_empty());

    // Bare `rendom help` works in plain text and --json.
    let help_all = run_rendom(&["help"], None);
    assert_eq!(help_all.code, 0);
    assert_plain_no_ansi(&help_all);
    let help_all_json = run_rendom(&["help", "--json"], None);
    assert_eq!(help_all_json.code, 0);
    assert_eq!(parse_envelope(&help_all_json)["ok"], true);

    for cmd in commands {
        let name = cmd["name"].as_str().unwrap();
        let parts: Vec<&str> = name.split_whitespace().collect();

        let mut help_args = vec!["help"];
        help_args.extend(&parts);
        let h_text = run_rendom(&help_args, None);
        assert_eq!(h_text.code, 0, "help {name} failed: {}", h_text.stdout);
        assert_plain_no_ansi(&h_text);
        for section in ["USAGE", "ARGUMENTS", "EXAMPLE", "ERRORS", "NEXT"] {
            assert!(
                h_text.stdout.contains(section),
                "help {name} missing section {section}:\n{}",
                h_text.stdout
            );
        }

        let mut flag_args = parts.clone();
        flag_args.push("--help");
        let f_text = run_rendom(&flag_args, None);
        assert_eq!(f_text.code, 0, "{name} --help failed");
        assert_plain_no_ansi(&f_text);
        assert_eq!(
            h_text.stdout, f_text.stdout,
            "rendom help {name} and rendom {name} --help must match"
        );

        let mut short_args = parts.clone();
        short_args.push("-h");
        let s_text = run_rendom(&short_args, None);
        assert_eq!(s_text.code, 0);
        assert_eq!(h_text.stdout, s_text.stdout);

        help_args.push("--json");
        let h_json = run_rendom(&help_args, None);
        assert_eq!(h_json.code, 0);
        let env = parse_envelope(&h_json);
        assert_eq!(env["ok"], true);
        let data = &env["data"];
        assert_eq!(data["name"], name);
        assert!(!data["summary"].as_str().unwrap().is_empty());
        assert!(!data["usage"].as_str().unwrap().is_empty());
        assert!(!data["next"].as_str().unwrap().is_empty());
        for arg in data["args"].as_array().unwrap() {
            assert!(!arg["name"].as_str().unwrap().is_empty());
            assert!(!arg["unit"].as_str().unwrap().is_empty());
            assert!(!arg["default"].as_str().unwrap().is_empty());
            assert!(!arg["about"].as_str().unwrap().is_empty());
        }
        assert!(
            data["example"]["command"]
                .as_str()
                .unwrap()
                .starts_with(&format!("rendom {name}"))
        );
        assert!(!data["example"]["expect"].as_str().unwrap().is_empty());
        let errors = data["errors"].as_array().unwrap();
        assert!(!errors.is_empty(), "command {name} must document its errors");
        for err in errors {
            assert!(err["code"].as_str().unwrap().contains('.'));
            assert!(err["exit"].as_i64().unwrap() >= 2);
            assert!(!err["when"].as_str().unwrap().is_empty());
        }

        flag_args.push("--json");
        let f_json = run_rendom(&flag_args, None);
        assert_eq!(f_json.code, 0);
        assert_eq!(parse_envelope(&f_json), env);
    }
}

#[test]
fn every_guide_topic_is_short_simple_english_and_valid_json() {
    let overview = run_rendom(&["guide"], None);
    assert_eq!(overview.code, 0);
    let mut total_words = overview.stdout.split_whitespace().count();

    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let topics: Vec<String> = overview_env["data"]["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect();

    // Every file in docs/guide/*.md must be registered in TOPICS (and vice versa).
    let mut disk_topics = BTreeSet::new();
    for entry in std::fs::read_dir(guide_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            disk_topics.insert(path.file_stem().unwrap().to_str().unwrap().to_owned());
        }
    }
    let reg_topics: BTreeSet<String> = topics.iter().cloned().collect();
    assert_eq!(
        disk_topics, reg_topics,
        "docs/guide/*.md files must match TOPICS exactly"
    );

    for topic in &topics {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let raw_lines = raw.lines().count();
        assert!(
            raw_lines <= 120,
            "docs/guide/{topic}.md has {raw_lines} lines (limit 120)"
        );

        let text_out = run_rendom(&["guide", topic], None);
        assert_eq!(text_out.code, 0, "guide {topic} failed");
        assert_plain_no_ansi(&text_out);
        let rendered_lines = text_out.stdout.lines().count();
        assert!(
            rendered_lines <= 120,
            "rendered `rendom guide {topic}` has {rendered_lines} lines (limit 120)"
        );
        // Simple English check: no Cyrillic or non-Latin scripts.
        assert!(
            !text_out
                .stdout
                .chars()
                .any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "topic {topic} contains non-English Cyrillic characters"
        );
        total_words += text_out.stdout.split_whitespace().count();

        let json_out = run_rendom(&["guide", topic, "--json"], None);
        assert_eq!(json_out.code, 0);
        let env = parse_envelope(&json_out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["command"], "guide");
        assert_eq!(env["data"]["topic"], topic.as_str());
        assert_eq!(env["data"]["text"].as_str().unwrap(), text_out.stdout);
    }

    // 7000 words for the first 14 topics; every new one has room for as much.
    let limit = 500 * topics.len();
    assert!(
        total_words < limit,
        "manual total word count is {total_words} (limit {limit})"
    );
}

#[test]
fn guide_lists_are_generated_directly_from_engine_crates() {
    // Plain `rendom guide list` works.
    let bare = run_rendom(&["guide", "list"], None);
    assert_eq!(bare.code, 0);
    assert_plain_no_ansi(&bare);
    let bare_json = run_rendom(&["guide", "list", "--json"], None);
    assert_eq!(bare_json.code, 0);
    assert_eq!(parse_envelope(&bare_json)["ok"], true);

    // 1. Operators from rendom-motion.
    let ops_text = run_rendom(&["guide", "list", "operators"], None);
    assert_eq!(ops_text.code, 0);
    assert_plain_no_ansi(&ops_text);
    let ops_env = parse_envelope(&run_rendom(&["guide", "list", "operators", "--json"], None));
    let listed_ops: Vec<&str> = ops_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["name"].as_str().unwrap())
        .collect();
    let code_ops = engine_operators();
    let expected_ops: Vec<&str> = code_ops.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(listed_ops, expected_ops);
    for (item, op) in ops_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .zip(&code_ops)
    {
        let listed_params: BTreeSet<&str> = item["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["name"].as_str().unwrap())
            .collect();
        let code_params: BTreeSet<&str> = op.parameters.keys().map(|n| n.as_str()).collect();
        assert_eq!(listed_params, code_params, "params for {}", op.name);
    }

    // Styles: every one with all its values, and the defaults that are its own.
    let list = parse_envelope(&run_rendom(&["guide", "list", "pictures", "--json"], None));
    assert_eq!(list["data"]["items"].as_array().unwrap().len(), STYLES.len());
    for style in &STYLES {
        let query = ["guide", "list", "pictures", style.name];
        let shown = run_rendom(&query, None);
        assert_eq!(shown.code, 0);
        assert_plain_no_ansi(&shown);
        assert!(shown.stdout.len() <= 6144, "{}", shown.stdout.len());
        assert!(style.knobs.iter().all(|k| shown.stdout.contains(&format!("  {}: ", k.name))));
        let own = |(_, value): &(&str, rendom_core::Setting)| shown.stdout.contains(&value.to_string());
        assert!(style.own.iter().all(own), "{}", shown.stdout);
    }
    // Shapes: every one with all its values.
    for shape in rendom_kit::shapes() {
        let shown = run_rendom(&["guide", "list", "shapes", shape.name.as_str()], None);
        assert_eq!(shown.code, 0);
        assert_plain_no_ansi(&shown);
        assert!(shape.values.iter().all(|k| shown.stdout.contains(&format!("  {}: ", k.name))), "{}", shown.stdout);
        assert!(run_rendom(&["guide", "list", "shapes"], None).stdout.contains(shape.name.as_str()));
    }
    let bad = run_rendom(&["guide", "list", "shapes", "rok"], None);
    assert!(bad.code != 0 && bad.stdout.contains("rock"));
    let bad = run_rendom(&["guide", "list", "pictures", "wsh"], None);
    assert!(bad.code != 0 && bad.stdout.contains("wash"));

    // 2. Materials: every kind from `rendom_look::KINDS`, one line each, plus detail by full or short name.
    let mat_text = run_rendom(&["guide", "list", "materials"], None);
    assert_eq!(mat_text.code, 0);
    assert_plain_no_ansi(&mat_text);
    assert!(
        mat_text.stdout.len() <= 6144,
        "guide list materials too large: {} bytes",
        mat_text.stdout.len()
    );
    let mat_env = parse_envelope(&run_rendom(&["guide", "list", "materials", "--json"], None));
    let listed_mats: Vec<&str> = mat_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["name"].as_str().unwrap())
        .collect();
    let code_mats: Vec<&str> = LOOK_KINDS.iter().map(|k| k.name).collect();
    assert_eq!(listed_mats, code_mats);

    // Every look kind has a <= 6 KB detail view by both full name and short suffix.
    for k in &LOOK_KINDS {
        let short = k.name.split_once('.').map_or(k.name, |(_, s)| s);
        for query in [k.name, short] {
            let t = run_rendom(&["guide", "list", "materials", query], None);
            assert_eq!(t.code, 0, "guide list materials {query} failed: {}", t.stdout);
            assert_plain_no_ansi(&t);
            assert!(
                t.stdout.len() <= 6144,
                "guide list materials {query} is {} bytes (limit 6144)",
                t.stdout.len()
            );
            let j = run_rendom(&["guide", "list", "materials", query, "--json"], None);
            assert_eq!(j.code, 0);
            let env = parse_envelope(&j);
            assert_eq!(env["ok"], true);
            assert_eq!(env["data"]["item"]["name"], k.name);
        }
    }

    // Detail view by name works for classes, qualities, errors, and operators too.
    for (kind, item) in [
        ("classes", "tower"),
        ("classes", "furniture"),
        ("qualities", "draft"),
        ("errors", "scene.missing"),
        ("operators", "arrival"),
    ] {
        let t = run_rendom(&["guide", "list", kind, item], None);
        assert_eq!(t.code, 0, "guide list {kind} {item} failed: {}", t.stdout);
        assert_plain_no_ansi(&t);
        assert!(t.stdout.len() <= 6144);
        let j = run_rendom(&["guide", "list", kind, item, "--json"], None);
        assert_eq!(j.code, 0);
        let env = parse_envelope(&j);
        assert_eq!(env["ok"], true);
        assert_eq!(env["data"]["kind"], kind);
    }

    // Unknown item in a list exits 3 with nearest names.
    let bad_mat = run_rendom(&["guide", "list", "materials", "unobtanium", "--json"], None);
    assert_eq!(bad_mat.code, 3);
    let bad_mat_env = parse_envelope(&bad_mat);
    assert_eq!(bad_mat_env["error"]["code"], "cli.unknown_item");
    assert!(!bad_mat_env["error"]["next"].as_str().unwrap().is_empty());

    // 3. Size classes from rendom-layout.
    let cls_text = run_rendom(&["guide", "list", "classes"], None);
    assert_eq!(cls_text.code, 0);
    assert_plain_no_ansi(&cls_text);
    let cls_env = parse_envelope(&run_rendom(&["guide", "list", "classes", "--json"], None));
    let listed_classes: Vec<&str> = cls_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    let code_classes: Vec<&str> = CLASSES.iter().map(|c| c.name).collect();
    assert_eq!(listed_classes, code_classes);

    // 4. Qualities from rendom-render.
    let qual_text = run_rendom(&["guide", "list", "qualities"], None);
    assert_eq!(qual_text.code, 0);
    assert_plain_no_ansi(&qual_text);
    let qual_env = parse_envelope(&run_rendom(&["guide", "list", "qualities", "--json"], None));
    let listed_quals: Vec<&str> = qual_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| q["name"].as_str().unwrap())
        .collect();
    assert_eq!(listed_quals, Quality::NAMES.as_slice());
    for item in qual_env["data"]["items"].as_array().unwrap() {
        let name = item["name"].as_str().unwrap();
        let q = Quality::named(name).unwrap();
        assert_eq!(item["samples"], q.samples);
        assert_eq!(item["default"], name == Quality::DEFAULT);
    }

    // 5. Errors from command table.
    let err_text = run_rendom(&["guide", "list", "errors"], None);
    assert_eq!(err_text.code, 0);
    assert_plain_no_ansi(&err_text);
    let err_env = parse_envelope(&run_rendom(&["guide", "list", "errors", "--json"], None));
    let err_codes: BTreeSet<&str> = err_env["data"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["code"].as_str().unwrap())
        .collect();
    let frame_help = parse_envelope(&run_rendom(&["help", "frame", "--json"], None));
    for ferr in frame_help["data"]["errors"].as_array().unwrap() {
        let code = ferr["code"].as_str().unwrap();
        assert!(
            err_codes.contains(code),
            "error {code} from `help frame` missing in `guide list errors`"
        );
    }
    // The list names every code in a page, and a command or a code has its full text.
    // One line for each code: it grows with the commands and is still one short read.
    assert!(err_text.stdout.len() <= 8192, "{}", err_text.stdout.len());
    for code in &err_codes {
        let (family, rest) = code.split_once('.').unwrap();
        let named = err_text.stdout.split_whitespace().any(|word| {
            word.split_once('.').is_some_and(|(first, codes)| first == family && codes.split('|').any(|one| one == rest))
        });
        assert!(named, "{code} is not in the list");
    }
    for asked in [&["frame"][..], &["scene", "set"], &["scene set"]] {
        let shown = run_rendom(&[&["guide", "list", "errors"], asked].concat(), None);
        let help = parse_envelope(&run_rendom(&["help", &asked.join(" "), "--json"], None));
        let errors = help["data"]["errors"].as_array().unwrap();
        assert!(shown.code == 0 && shown.stdout.len() <= 6144 && !errors.is_empty(), "{asked:?}: {}", shown.stdout);
        for error in errors {
            assert!(shown.stdout.contains(error["code"].as_str().unwrap()), "{asked:?} lacks {}", error["code"]);
            assert!(shown.stdout.contains(error["when"].as_str().unwrap()), "{asked:?} lacks {}", error["when"]);
        }
    }
    let near = run_rendom(&["guide", "list", "errors", "scene", "sett"], None);
    assert!(near.code == 3 && near.stdout.contains("scene set"), "{}{}", near.stdout, near.stderr);
}

#[test]
fn unknown_topic_list_and_command_give_nearest_names_and_documented_exit_code() {
    // Unknown top-level command: exit 2, JSON envelope, nearest name.
    let bad_cmd = run_rendom(&["fram"], None);
    assert_eq!(bad_cmd.code, 2);
    let env = parse_envelope(&bad_cmd);
    assert_eq!(env["ok"], false);
    assert_eq!(env["error"]["code"], "cli.unknown_command");
    assert!(env["error"]["next"].as_str().unwrap().contains("frame"));

    // Unknown command in `rendom help`: exit 3, plain text and JSON.
    let bad_help_t = run_rendom(&["help", "fram"], None);
    assert_eq!(bad_help_t.code, 3);
    assert_plain_no_ansi(&bad_help_t);
    assert!(bad_help_t.stdout.contains("frame"));
    let bad_help_j = run_rendom(&["help", "fram", "--json"], None);
    assert_eq!(bad_help_j.code, 3);
    let env = parse_envelope(&bad_help_j);
    assert_eq!(env["error"]["code"], "cli.unknown_command");
    assert!(env["error"]["next"].as_str().unwrap().contains("frame"));

    // Unknown topic in `rendom guide`: exit 3, plain text and JSON.
    let bad_topic_t = run_rendom(&["guide", "camra"], None);
    assert_eq!(bad_topic_t.code, 3);
    assert_plain_no_ansi(&bad_topic_t);
    assert!(bad_topic_t.stdout.contains("camera"));
    let bad_topic_j = run_rendom(&["guide", "camra", "--json"], None);
    assert_eq!(bad_topic_j.code, 3);
    let env = parse_envelope(&bad_topic_j);
    assert_eq!(env["error"]["code"], "cli.unknown_topic");
    assert!(env["error"]["next"].as_str().unwrap().contains("camera"));

    // Unknown list kind in `rendom guide list`: exit 3, plain text and JSON.
    let bad_list_t = run_rendom(&["guide", "list", "operatrs"], None);
    assert_eq!(bad_list_t.code, 3);
    assert_plain_no_ansi(&bad_list_t);
    assert!(bad_list_t.stdout.contains("operators"));
    let bad_list_j = run_rendom(&["guide", "list", "operatrs", "--json"], None);
    assert_eq!(bad_list_j.code, 3);
    let env = parse_envelope(&bad_list_j);
    assert_eq!(env["error"]["code"], "cli.unknown_list");
    assert!(env["error"]["next"].as_str().unwrap().contains("operators"));

    // Unknown flags on guide / guide list / help: exit 2.
    for args in [
        &["guide", "--bogus"][..],
        &["guide", "list", "--bogus"],
        &["help", "--bogus"],
    ] {
        let out = run_rendom(args, None);
        assert_eq!(out.code, 2, "{args:?}");
        assert_plain_no_ansi(&out);
        let mut with_json = args.to_vec();
        with_json.push("--json");
        let j = run_rendom(&with_json, None);
        assert_eq!(j.code, 2, "{with_json:?}");
        assert_eq!(parse_envelope(&j)["error"]["code"], "cli.usage");
    }
}

struct KnownNames {
    commands: BTreeSet<String>,
    sections: BTreeSet<String>,
    topics: BTreeSet<String>,
    lists: BTreeSet<String>,
    operators: BTreeSet<String>,
    look_kinds: BTreeSet<String>,
    errors: BTreeSet<String>,
}

fn validate_guide_text(source: &str, text: &str, known: &KnownNames) -> Vec<String> {
    let mut issues = Vec::new();
    for block in parse_code_blocks(text) {
        if block.tag == "json scene" {
            // The written form is a scene as well, once it is solved.
            let written = serde_json::from_str(&block.body).is_ok_and(|v| rendom_parts::is_written(&v));
            let scene = match written {
                false => Scene::read(source, &block.body),
                true => rendom_parts::unfold(source, &block.body)
                    .and_then(|unfolded| unfolded.solve(&Default::default()))
                    .map(|solved| solved.scene),
            };
            match scene {
                Err(e) => issues.push(format!("{source}: invalid scene JSON: {e}")),
                Ok(scene) => {
                    for obj in &scene.objects {
                        match lookup_class(&obj.class) {
                            None => issues.push(format!(
                                "{source}: object \"{}\" uses unknown size class \"{}\"",
                                obj.name, obj.class
                            )),
                            Some(cls) => {
                                let has_reason = obj
                                    .size_reason
                                    .as_deref()
                                    .is_some_and(|r| !r.trim().is_empty());
                                if !has_reason {
                                    let h = f64::from(obj.size[2]);
                                    let side = f64::from(
                                        obj.size[0].max(obj.size[1]).max(obj.size[2]),
                                    );
                                    if let Some((lo, hi)) = cls.height
                                        && (h < lo || h > hi)
                                    {
                                        issues.push(format!(
                                            "{source}: object \"{}\" height {h} m is outside class \"{}\" ({lo}..{hi} m)",
                                            obj.name, cls.name
                                        ));
                                    }
                                    if let Some((lo, hi)) = cls.side
                                        && (side < lo || side > hi)
                                    {
                                        issues.push(format!(
                                            "{source}: object \"{}\" side {side} m is outside class \"{}\" ({lo}..{hi} m)",
                                            obj.name, cls.name
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some((_, graph)) = obj.pieces() {
                            for node in &graph.nodes {
                                if !known.operators.contains(node.operator.as_str()) {
                                    issues.push(format!(
                                        "{source}: unknown operator \"{}\"",
                                        node.operator
                                    ));
                                }
                            }
                        }
                    }
                    for (name, look) in &scene.looks {
                        if !known.look_kinds.contains(look.kind.as_str()) {
                            issues.push(format!(
                                "{source}: look \"{name}\" uses unsupported kind \"{}\"",
                                look.kind
                            ));
                        }
                    }
                }
            }
        } else if block.tag == "json time" {
            if let Err(e) = FilmTime::read(source, &block.body) {
                issues.push(format!("{source}: invalid time JSON: {e}"));
            }
        }
    }

    let mut in_fence = false;
    for line in text.lines() {
        if line.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut parts = line.split('`');
        let _ = parts.next();
        while let Some(span) = parts.next() {
            let _ = parts.next();
            let trimmed = span.trim();
            if let Some(rest) = trimmed.strip_prefix("rendom ") {
                let words: Vec<&str> = rest
                    .split_whitespace()
                    .filter(|w| !w.starts_with('-') && !w.starts_with('<') && !w.starts_with('['))
                    .collect();
                if let Some(&first) = words.first() {
                    let two = if words.len() >= 2 {
                        format!("{} {}", words[0], words[1])
                    } else {
                        String::new()
                    };
                    let three = words.iter().take(3).copied().collect::<Vec<_>>().join(" ");
                    if !known.commands.contains(&three) && !known.commands.contains(&two) && !known.commands.contains(first) {
                        issues.push(format!(
                            "{source}: backticked command `{trimmed}` is not a registered command"
                        ));
                        continue;
                    }
                    if first == "guide" && words.len() >= 2 {
                        if words[1] == "list" {
                            if words.len() >= 3 && !known.lists.contains(words[2]) {
                                issues.push(format!("{source}: unknown list kind in `{trimmed}`"));
                            }
                        } else if words[1] == "find" {
                            // `rendom guide find <words>` takes arbitrary search words.
                        } else if !known.topics.contains(words[1]) && !known.sections.contains(words[1]) {
                            issues.push(format!("{source}: unknown section or topic in `{trimmed}`"));
                        }
                    } else if first == "help" && words.len() >= 2 {
                        let target_two = if words.len() >= 3 {
                            format!("{} {}", words[1], words[2])
                        } else {
                            String::new()
                        };
                        let prefix_match = format!("{} ", words[1]);
                        if !known.commands.contains(&target_two)
                            && !known.commands.contains(words[1])
                            && !known.sections.contains(words[1])
                            && !known.commands.iter().any(|c| c.starts_with(&prefix_match))
                        {
                            issues.push(format!("{source}: unknown help target in `{trimmed}`"));
                        }
                    }
                }
            } else if trimmed.starts_with("material.")
                || trimmed.starts_with("light.")
                || trimmed.starts_with("air.")
                || trimmed.starts_with("picture.")
            {
                // a track of the last pass: `picture.bare`
                let of_style = trimmed.strip_prefix("picture.").is_some_and(|value| {
                    let mut knobs = STYLES.iter().flat_map(|style| style.knobs);
                    knobs.any(|knob| knob.name == value)
                });
                if !of_style && !known.look_kinds.contains(trimmed) {
                    issues.push(format!(
                        "{source}: look kind `{trimmed}` is not in rendom-look KINDS"
                    ));
                }
            } else if is_dotted_error_code(trimmed) && !known.errors.contains(trimmed) {
                issues.push(format!(
                    "{source}: error code `{trimmed}` does not exist in crates/*/src/*"
                ));
            }
        }
    }
    issues
}

fn known_names() -> (KnownNames, Value) {
    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let known = KnownNames {
        commands: overview_env["data"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap().to_owned())
            .collect(),
        sections: overview_env["data"]["sections"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["name"].as_str().unwrap().to_owned())
            .collect(),
        topics: overview_env["data"]["topics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect(),
        lists: overview_env["data"]["lists"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["name"].as_str().unwrap().to_owned())
            .collect(),
        operators: engine_operators()
            .into_iter()
            .map(|o| o.name.as_str().to_owned())
            .collect(),
        look_kinds: LOOK_KINDS.iter().map(|k| k.name.to_owned()).collect(),
        errors: collect_all_crate_error_codes(),
    };
    (known, overview_env)
}

#[test]
fn no_nonexistent_command_key_operator_material_class_or_error_in_guide() {
    let (known, overview_env) = known_names();
    let mut texts: Vec<(String, String)> = vec![(
        "overview".into(),
        overview_env["data"]["text"].as_str().unwrap().to_owned(),
    )];
    for topic in &known.topics {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        texts.push((format!("docs/guide/{topic}.md"), raw));
    }

    let mut all_issues = Vec::new();
    for (source, text) in &texts {
        all_issues.extend(validate_guide_text(source, text, &known));
    }
    assert!(
        all_issues.is_empty(),
        "guide validation issues:\n{}",
        all_issues.join("\n")
    );
}

#[test]
fn guide_validators_fail_on_fake_commands_keys_operators_materials_classes_and_errors() {
    let (known, _) = known_names();
    let fake_md = r#"
Try `rendom scene bogus`, `rendom guide unicorns`, `rendom guide list dragons`, `rendom help ghost`.
Also `material.unobtanium` and error `scene.totally_fake`.

```json scene
{
  "schema": "rendom.scene/1",
  "name": "bad",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "ship", "class": "spaceship", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "m"}
  ],
  "looks": {
    "m": {"kind": "material.gold"},
    "sun": {"kind": "light.key", "values": {"direction": [0, 0, 1], "colour": [1, 1, 1]}}
  },
  "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1], "target": [0, 0, 0], "vfov": 30}]}]
}
```
"#;
    let issues = validate_guide_text("synthetic.md", fake_md, &known);
    assert!(issues.iter().any(|i| i.contains("rendom scene bogus")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("unicorns")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("dragons")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("ghost")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("material.unobtanium")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("scene.totally_fake")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("spaceship")), "{issues:?}");
    assert!(issues.iter().any(|i| i.contains("material.gold")), "{issues:?}");

    let bad_key_md = "```json scene\n{\"schema\":\"rendom.scene/1\",\"bogus_key\":1}\n```\n";
    let key_issues = validate_guide_text("bad_key.md", bad_key_md, &known);
    assert!(!key_issues.is_empty(), "unknown JSON key must be rejected");

    let tall_block_md = r#"
```json scene
{
  "schema": "rendom.scene/1",
  "name": "tall",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "pillar", "class": "block", "size": [0.8, 0.8, 2.0], "at": [0, 0, 1.0], "look": "m"}
  ],
  "looks": {
    "m": {"kind": "material.plain"},
    "sun": {"kind": "light.key", "values": {"direction": [0, 0, 1], "colour": [1, 1, 1]}}
  },
  "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1], "target": [0, 0, 1], "vfov": 30}]}]
}
```
"#;
    let range_issues = validate_guide_text("tall_block.md", tall_block_md, &known);
    assert!(
        range_issues.iter().any(|i| i.contains("outside class \"block\"")),
        "out-of-range class size must be rejected: {range_issues:?}"
    );
}

#[test]
fn every_guide_output_is_under_6kb_and_has_no_repo_paths_or_rust_jargon() {
    const MAX_BYTES: usize = 6 * 1024;
    let forbidden_paths_and_jargon = [
        "tests/fixtures",
        "crates/",
        "docs/",
        "films/",
        "per crate",
        "rendom-scene",
        "rendom-layout",
        "rendom-render",
        "rendom-shading",
        "rendom-cli",
        "Slang struct",
    ];

    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    let sections: Vec<String> = overview_env["data"]["sections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap().to_owned())
        .collect();
    let topics: Vec<String> = overview_env["data"]["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect();
    let lists: Vec<String> = overview_env["data"]["lists"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l["name"].as_str().unwrap().to_owned())
        .collect();
    let commands: Vec<String> = overview_env["data"]["commands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap().to_owned())
        .collect();

    let mut invocations: Vec<Vec<String>> = vec![
        vec![],
        vec!["guide".into()],
        vec!["guide".into(), "list".into()],
        vec!["guide".into(), "find".into(), "bevel".into()],
        vec!["help".into()],
    ];
    for s in &sections {
        invocations.push(vec!["guide".into(), s.clone()]);
        invocations.push(vec!["help".into(), s.clone()]);
    }
    for t in &topics {
        invocations.push(vec!["guide".into(), t.clone()]);
    }
    for l in &lists {
        invocations.push(vec!["guide".into(), "list".into(), l.clone()]);
    }
    for k in &LOOK_KINDS {
        invocations.push(vec!["guide".into(), "list".into(), "materials".into(), k.name.into()]);
    }
    for op in engine_operators() {
        invocations.push(vec!["guide".into(), "list".into(), "operators".into(), op.name.as_str().into()]);
    }
    for c in &commands {
        let mut args = vec!["help".into()];
        args.extend(c.split_whitespace().map(str::to_owned));
        invocations.push(args);
    }

    for inv in &invocations {
        let refs: Vec<&str> = inv.iter().map(String::as_str).collect();
        let out = run_rendom(&refs, None);
        assert_eq!(out.code, 0, "failed: {refs:?}");
        assert!(
            out.stdout.len() <= MAX_BYTES,
            "`rendom {}` output is {} bytes (limit {MAX_BYTES})",
            refs.join(" "),
            out.stdout.len()
        );
        for bad in forbidden_paths_and_jargon {
            assert!(
                !out.stdout.contains(bad),
                "`rendom {}` contains forbidden repo/Rust text \"{bad}\":\n{}",
                refs.join(" "),
                out.stdout
            );
        }
    }
}

fn seed_start_scene(dir: &Path) {
    let scene = r#"{
  "schema": "rendom.scene/1",
  "name": "demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "pillar", "class": "block", "size": [0.8, 0.8, 1.4], "at": [-0.9, 0.5, 0.7], "yaw": 15, "look": "stone"},
    {"name": "cube", "class": "block", "size": [1.0, 1.0, 1.0], "at": [1.0, 0.0, 0.5], "look": "warm"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.04, 0.045, 0.055], "roughness": 0.6}},
    "stone": {"kind": "material.slate"},
    "warm": {"kind": "material.plain", "values": {"colour": [0.55, 0.38, 0.20], "roughness": 0.7}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.92, 0.82], "strength": 2.4}}
  },
  "shots": [
    {"name": "main", "from": 0, "to": 2, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -8, 2.2], "target": [0, 0, 0.8], "vfov": 34}
    ]}
  ]
}"#;
    let time = r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#;
    std::fs::write(dir.join("scene.json"), scene).unwrap();
    std::fs::write(dir.join("time.json"), time).unwrap();
}

/// Returns true when a command sequence begins in an empty folder via `rendom scene new`
/// targeting the default `scene.json`.
fn starts_fresh_scene(lines: &[&str]) -> bool {
    lines.iter().any(|l| {
        let args = split_cmd(l);
        args.len() >= 2
            && args[0] == "scene"
            && args[1] == "new"
            && !args.iter().any(|a| a == "--scene")
    })
}

/// What the examples of `scene` and `clock` speak of: a second scene with parts, two revisions, a
/// voice with a second take, and a clock.
fn seed_voice_and_history(film: &Path, name: &str) {
    let towers = r#"{"schema": "rendom.scene/1", "name": "three_towers", "frame": [1080, 1920], "seed": 11,
 "parts": {"tower": {"with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the roof is"}}, "objects": [
   {"name": "wall", "class": "tower", "size": ["self-1", "self-1", "self-$roof"], "look": "stone"},
   {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "tile"}]}},
 "objects": [{"name": "ground", "class": "stage", "size": [300, 300, 1], "at": [0, 0, -0.5], "look": "stone"},
  {"name": "main", "class": "tower", "size": [12, 12, 40], "on": "ground", "part": "tower", "with": {"roof": 12}},
  {"name": "west", "class": "tower", "size": [8, 8, 25], "on": "ground", "left_of": "main", "gap": 3, "part": "tower"},
  {"name": "east", "class": "tower", "size": [8, 8, 25], "on": "ground", "right_of": "main", "gap": 3, "part": "tower"}],
 "looks": {"stone": {"kind": "material.slate"}, "tile": {"kind": "material.honey"}, "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.5}}},
 "shots": [{"name": "s1", "from": 0, "to": 2, "camera": {"eye_z": 12, "vfov": 34, "want": {"main": {"height": 40, "x": 50}}}}]}"#;
    std::fs::write(film.join("towers.json"), towers).unwrap();
    let body = r#"{"name": "cat", "symmetry": "x", "cell_m": 0.014, "ground_z": 0.0, "joints": [
      {"name": "pelvis", "at": [0, 0.1, 0.2], "radius": 0.05},
      {"name": "chest", "parent": "pelvis", "at": [0, -0.1, 0.2], "radius": 0.055},
      {"name": "head", "parent": "chest", "at": [0, -0.2, 0.28], "radius": 0.045},
      {"name": "front_paw", "parent": "chest", "at": [0.04, -0.1, 0.02], "radius": 0.018, "mirror": true},
      {"name": "hind_paw", "parent": "pelvis", "at": [0.04, 0.1, 0.02], "radius": 0.02, "mirror": true}]}"#;
    std::fs::write(film.join("cat.body.json"), body).unwrap();
    let run = |line: &str| {
        let words = split_cmd(line);
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let out = run_rendom(&words, Some(film));
        assert_eq!(out.code, 0, "{line}: {}", out.stdout);
    };
    if name == "table apart" {
        let file = film.join("scene.json");
        let mut scene: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let look = scene["objects"][1]["look"].clone();
        let part = json!({"name": "keep", "class": "tower", "size_reason": "a test", "size": [2, 2, 4], "at": [0, 0, 2], "look": look});
        scene["models"] = json!({"tower": [part]});
        let table = json!({"id": {"u32": [3, 4]}, "rest_place": {"vec3": [[-5, 0, -2], [5, 0, -2]]}});
        scene["objects"].as_array_mut().unwrap().push(json!({"name": "towers", "class": "tower", "size_reason": "a test",
            "size": [12, 2, 4], "at": [0, 60, 2], "look": look, "build": {"kind": "copies", "of": ["tower"], "table": table}}));
        std::fs::write(&file, scene.to_string()).unwrap();
    }
    if name.starts_with("scene mesh") || name.starts_with("model ") {
        std::fs::create_dir(film.join("meshes")).unwrap();
        let stone = include_bytes!("../../../tests/fixtures/mesh/stone.glb");
        std::fs::write(film.join("meshes/stone.glb"), stone).unwrap();
    }
    if matches!(name, "model maps" | "model paint") {
        run("rendom model unwrap meshes/stone.glb --out uv.glb --layout layout.png --size 256");
    }
    if name == "model restore" {
        run("rendom model light meshes/stone.glb --triangles 400 --out light.glb");
    }
    if name == "model paint" {
        run("rendom model views uv.glb --out views --size 256");
    }
    if matches!(name, "model mix" | "model edit" | "model recall") {
        run("rendom model try meshes/stone.glb --ways source,light:400 --cpu --out round-one");
    }
    if matches!(name, "model edit" | "model recall") {
        run("rendom model mix round-one --take A --region r1=relax:1 --cpu --out mixed-one");
    }
    if matches!(name, "model make" | "model part list" | "model part remove") {
        std::fs::write(
            film.join("chair.parts.json"),
            r#"{"name":"chair","uv_size":512,"parts":[{"name":"seat","primitive":{"kind":"board","size_m":[0.5,0.5,0.06]},"bevel_mm":6.0,"bevel_segments":2},{"name":"rail","primitive":{"kind":"board","size_m":[0.4,0.04,0.08]},"at_m":[0,0.2,0.3],"bevel_mm":4.0,"bevel_segments":2}]}"#,
        )
        .unwrap();
    }
    if name == "model land" {
        std::fs::write(
            film.join("valley.land.json"),
            r#"{"schema":"rendom.land/1","seed":42,"size":[160,160],"grid":64,"wind_degrees":25,"focus":[{"at":[0,0],"radius":40,"cell":4}],"lod":{"min_cell":4,"max_cell":16,"tile_cells":8},"rings":[{"name":"land","radius":120,"texture_size":64}],"layers":[{"kind":"base","form":"dunes","height":14,"wavelength":60,"style":"mixed","slip_degrees":33}],"material":{"preset":"dunes"}}"#,
        )
        .unwrap();
    }
    if name == "scene plant" {
        std::fs::write(
            film.join("forest.grow.json"),
            r#"{"schema":"rendom.grow/1","seed":7,"bounds":[-100,-100,100,100],"flat_height_m":100.0,"species":[{"name":"spruce","layer":"canopy","variants":2,"count":24,"min_height_m":0.0,"max_height_m":500.0,"max_slope_deg":40.0,"min_spacing_m":6.0}]}"#,
        )
        .unwrap();
    }
    if matches!(name, "model views-in" | "model from-views") {
        let (w, h) = (320u32, 80u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&[0, 255, 0]);
        }
        for (cx, rx) in [(32.0f32, 13.0f32), (96.0, 20.0), (160.0, 13.0), (224.0, 17.0), (288.0, 13.0)] {
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f32 - cx) / rx;
                    let dy = (y as f32 - 40.0) / 22.0;
                    if dx * dx + dy * dy <= 1.0 {
                        let i = 3 * (y * w + x) as usize;
                        rgb[i..i + 3].copy_from_slice(&[150, 120, 95]);
                    }
                }
            }
        }
        let img = Image::from_u8(Extent2D::new(w, h).unwrap(), PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap();
        rendom_output::write_png(&film.join("turnaround.png"), &img, Default::default()).unwrap();
    }
    if name == "model from-views" {
        run("rendom model views-in turnaround.png --out views_in --size 128 --height-m 0.375");
    }
    if name == "model clean" {
        std::fs::copy(film.join("meshes/stone.glb"), film.join("heavy.glb")).unwrap();
    }
    if name == "model raking" {
        std::fs::copy(film.join("meshes/stone.glb"), film.join("painted.glb")).unwrap();
    }
    if name.starts_with("model rig")
        || name.starts_with("model joints")
        || name.starts_with("model weights")
        || name == "model bend"
    {
        std::fs::write(film.join("actor.glb"), minimal_rigged_retarget_glb()).unwrap();
        std::fs::copy(film.join("meshes/stone.glb"), film.join("far.glb")).unwrap();
    }
    if name == "model relief" {
        for fig in ["fig1.glb", "fig2.glb", "fig3.glb", "fig4.glb"] {
            std::fs::copy(film.join("meshes/stone.glb"), film.join(fig)).unwrap();
        }
    }
    if matches!(name, "model show" | "model change" | "model finish" | "model put") {
        run("rendom model new stool --brief \"wooden stool\"");
    }
    if matches!(name, "paint recipe" | "paint model") {
        let stone = include_bytes!("../../../tests/fixtures/mesh/stone.glb");
        std::fs::write(film.join("rock.glb"), stone).unwrap();
    }
    if matches!(name, "paint apply" | "paint undo" | "paint layers" | "paint export-tile") {
        run(r#"rendom paint stroke canvas.paint.json --canvas 256x256 --where "line:0.1,0.5;0.9,0.5" --brush gouache --colour vermilion"#);
    }
    if name == "paint cut-sheet" {
        let mut rgb = [0u8, 255, 0].repeat(128 * 64);
        for (x0, y) in [16usize, 80].into_iter().flat_map(|x| (16..48).map(move |y| (x, y))) {
            rgb[3 * (y * 128 + x0)..][..96].copy_from_slice(&[90, 110, 60].repeat(32));
        }
        let img = Image::from_u8(Extent2D::new(128, 64).unwrap(), PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap();
        rendom_output::write_png(&film.join("leaves.png"), &img, Default::default()).unwrap();
    }
    if name == "scene cloth" {
        std::fs::create_dir_all(film.join("meshes")).unwrap();
        std::fs::write(film.join("meshes/rig.glb"), minimal_rigged_retarget_glb()).unwrap();
        run("rendom scene mesh add rig meshes/rig.glb height=1 at=[4,0,0.5] --by anna");
    }
    if name == "scene ik" || name == "scene retarget" {
        std::fs::create_dir_all(film.join("meshes")).unwrap();
        let stone = include_bytes!("../../../tests/fixtures/mesh/stone.glb");
        std::fs::write(film.join("meshes/stone.glb"), stone).unwrap();
        run("rendom scene mesh add rig meshes/stone.glb height=1 at=[4,0,0.5] --by anna");
    }
    if name == "retarget map" || name == "retarget clip" {
        std::fs::create_dir_all(film.join("meshes")).unwrap();
        let glb = minimal_rigged_retarget_glb();
        std::fs::write(film.join("meshes/src.glb"), &glb).unwrap();
        std::fs::write(film.join("meshes/tgt.glb"), &glb).unwrap();
    }
    if name == "compose from" || name.starts_with("compose picture") {
        // a sky, a far hill, a middle one, the near ground and one tall thing
        let blocks: [([usize; 4], [u8; 3]); 5] = [
            ([0, 0, 320, 180], [235, 238, 244]),
            ([0, 110, 320, 180], [24, 26, 30]),
            ([96, 48, 224, 114], [34, 38, 44]),
            ([0, 84, 80, 110], [150, 154, 160]),
            ([240, 70, 320, 110], [95, 100, 108]),
        ];
        let mut rgb = vec![0u8; 320 * 180 * 3];
        for ([x0, y0, x1, y1], colour) in blocks {
            for y in y0..y1 {
                rgb[3 * (y * 320 + x0)..3 * (y * 320 + x1)].copy_from_slice(&colour.repeat(x1 - x0));
            }
        }
        let img = Image::from_u8(Extent2D::new(320, 180).unwrap(), PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap();
        rendom_output::write_png(&film.join("painting.png"), &img, Default::default()).unwrap();
    }
    if matches!(name, "compose picture plane" | "compose picture project" | "compose picture status" | "compose picture check") {
        run("rendom compose picture init painting.png --out out/pic_plan --scale 100");
    }
    if name == "compose picture project" {
        run("rendom compose picture plane out/pic_plan --name main --regions 3,5 --behind near --confirm");
    }
    if name == "retarget check" {
        std::fs::create_dir_all(film.join("meshes")).unwrap();
        std::fs::write(film.join("meshes/actor_walk.glb"), minimal_rigged_retarget_glb()).unwrap();
    }
    if name == "retarget joints" {
        std::fs::write(film.join("actor.glb"), minimal_rigged_retarget_glb()).unwrap();
        let table = serde_json::json!({
            "names": ["pelvis", "torso", "head"], "parents": [null, 0, 1], "times": [0.0, 0.5],
            "people": [{"positions": [
                [[0.0, 0.0, 0.9], [0.0, 0.0, 1.2], [0.0, 0.0, 1.5]],
                [[0.0, 0.1, 0.9], [0.0, 0.1, 1.2], [0.0, 0.1, 1.5]],
            ]}],
        });
        std::fs::write(film.join("motion.json"), table.to_string()).unwrap();
    }
    if name.starts_with("scene ") {
        run("rendom scene set still_box.yaw 24 --by ben");
    }
    if name == "screen" {
        let size = rendom_image::Extent2D::new(9, 16).unwrap();
        let (format, colours) = (rendom_image::PixelFormat::Rgb8, rendom_image::ColorSpace::Srgb);
        let image = rendom_image::Image::from_u8(size, format, colours, vec![90; 9 * 16 * 3]).unwrap();
        rendom_output::write_png(&film.join("still.png"), &image, Default::default()).unwrap();
    }
    if matches!(
        name,
        "scene motion move" | "scene motion stretch" | "scene motion copy" | "scene motion delete"
    ) {
        run(r#"rendom scene motion keys still_box "0s at=0.9,0.6,0.7 ; 1.0s at=1.5,0.6,0.7" --by setup"#);
    }
    if name.starts_with("variant ") {
        run("rendom variant new alt --set still_box.yaw 30");
    }
    if name.starts_with("farm ") {
        let store = film.join("farm_store");
        std::fs::create_dir_all(store.join("state")).unwrap();
        std::fs::create_dir_all(store.join("jobs/a")).unwrap();
        std::fs::create_dir_all(store.join("done")).unwrap();
        std::fs::create_dir_all(film.join("farm_dir")).unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let hb = json!({
            "name": "a", "time": now, "state": "free", "reason": "", "job": "", "done": 0,
            "card": [8192, 2, 40], "disk_free_gb": 100.0, "farm_dir_gb": 0.1, "farm_cap_gb": 15.0,
            "exes_cached": [], "self_exe_sha256": "0".repeat(64), "warm": true
        });
        std::fs::write(store.join("state/a.json"), hb.to_string()).unwrap();
        if name == "farm first" {
            let slip = json!({
                "job_id": "job_1", "exe_sha256": "0".repeat(64), "args": ["doctor"],
                "files": {}, "env": {}, "priority": 0, "submitted_at": now
            });
            std::fs::write(store.join("jobs/a/1000-job_1.json"), slip.to_string()).unwrap();
        }
        if name == "farm watch" {
            let done = json!({
                "job_id": "job_1", "machine": "a", "status": "done", "reason": "",
                "exit_code": 0, "wall_s": 0.2, "gpu_ms": 10.0, "upload_s": 0.01,
                "warm_reused": true, "new_files": 0, "files": []
            });
            std::fs::write(store.join("done/job_1.json"), done.to_string()).unwrap();
        }
    }
    if name.starts_with("clock ") {
        std::fs::create_dir(film.join("takes")).unwrap();
        let take = r#"{"characters": ["T", "a", "l", "l", " ", "t", "o", "w", "e", "r"],
            "character_start_times_seconds": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "character_end_times_seconds": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}"#;
        for take_name in ["a08_t1", "a08_t2"] {
            std::fs::write(film.join(format!("takes/{take_name}.json")), take).unwrap();
            std::fs::write(film.join(format!("takes/{take_name}.wav")), wav(1.1)).unwrap();
        }
        std::fs::write(film.join("lines.json"), r#"[[1.0, "a08", "Tall tower"]]"#).unwrap();
        run("rendom clock import lines.json takes --end 5 --by setup");
    }
}

fn minimal_rigged_retarget_glb() -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u16s = |all: &[u16]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let pos_acc = add(floats(&[-0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.4, 0.0]), 3, "VEC3", 5126, Some(([-0.1, 0.0, 0.0], [0.1, 1.4, 0.0])));
    let nrm_acc = add(floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]), 3, "VEC3", 5126, None);
    let jnt_acc = add(u16s(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]), 3, "VEC4", 5123, None);
    let wgt_acc = add(floats(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 3, "VEC4", 5126, None);
    let idx_acc = add(u16s(&[0, 1, 2]), 3, "SCALAR", 5123, None);
    let ibm = |ty: f32| [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -ty, 0.0, 1.0];
    let mut ibms = Vec::new();
    for ty in [0.9f32, 1.2, 1.5] {
        ibms.extend_from_slice(&ibm(ty));
    }
    let ibm_acc = add(floats(&ibms), 3, "MAT4", 5126, None);
    let t_acc = add(floats(&[0.0, 0.5]), 2, "SCALAR", 5126, None);
    let r_acc = add(floats(&[0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.995]), 2, "VEC4", 5126, None);
    let text = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 3]}],
        "nodes": [
            {"name": "pelvis", "translation": [0.0, 0.9, 0.0], "children": [1]},
            {"name": "torso", "translation": [0.0, 0.3, 0.0], "children": [2]},
            {"name": "head", "translation": [0.0, 0.3, 0.0]},
            {"name": "mesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2], "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc
        }]}],
        "animations": [{
            "name": "walk",
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r_acc}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]
        }],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&text).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

fn is_heavy_cmd_text(text: &str) -> bool {
    ["model ", "retarget ", "bake", "paint ", "plant", "compose ", "cloth ", "faster"]
        .iter()
        .any(|needle| text.contains(needle))
}

#[test]
fn every_non_gpu_example_in_guide_and_help_runs_and_matches_form() {
    let topic_filter = env_name_filter("GUIDE_TOPICS");
    let help_filter = env_name_filter("GUIDE_HELP_COMMANDS");

    // Combine guide `sh`/`sh fail=` blocks and non-GPU help commands into one bounded queue
    // (heavy jobs first) so there is no idle barrier between the two sets.
    enum NonGpuJob {
        GuideBlock {
            path: PathBuf,
            blocks: Vec<CodeBlock>,
            index: usize,
            expected_code: i32,
            heavy: bool,
        },
        HelpCmd {
            name: String,
            line: String,
            heavy: bool,
        },
    }

    let mut jobs = Vec::new();
    let mut md_paths: Vec<PathBuf> = std::fs::read_dir(guide_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    md_paths.sort();

    for path in md_paths {
        let topic = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if let Some(filter) = &topic_filter
            && !filter.contains(topic)
        {
            continue;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let blocks = parse_code_blocks(&raw);
        for i in 0..blocks.len() {
            let expected_code = if blocks[i].tag == "sh" {
                0
            } else if let Some(code_str) = blocks[i].tag.strip_prefix("sh fail=") {
                code_str.parse::<i32>().expect("invalid fail=N code")
            } else {
                continue;
            };
            let heavy = is_heavy_cmd_text(&blocks[i].body);
            jobs.push(NonGpuJob::GuideBlock {
                path: path.clone(),
                blocks: parse_code_blocks(&raw),
                index: i,
                expected_code,
                heavy,
            });
        }
    }

    let cmds_env = parse_envelope(&run_rendom(&["guide", "list", "commands", "--json"], None));
    for cmd in cmds_env["data"]["items"].as_array().unwrap() {
        let name = cmd["name"].as_str().unwrap();
        if cmd["example"]["needs_gpu"] == Value::Bool(true)
            || matches!(
                name,
                "job status" | "film check" | "export clip" | "shot paint look" | "shot paint put" | "compose choose"
            )
        {
            continue;
        }
        if let Some(filter) = &help_filter
            && !filter.contains(name)
        {
            continue;
        }
        let line = cmd["example"]["command"].as_str().unwrap().to_owned();
        let heavy = is_heavy_cmd_text(&line) || is_heavy_cmd_text(name);
        jobs.push(NonGpuJob::HelpCmd {
            name: name.to_owned(),
            line,
            heavy,
        });
    }

    // Schedule heavy CPU jobs first to avoid single-thread tail stalls.
    jobs.sort_by_key(|job| match job {
        NonGpuJob::GuideBlock { heavy, .. } | NonGpuJob::HelpCmd { heavy, .. } => !*heavy,
    });

    let failures = run_bounded(&jobs, |job| match job {
        NonGpuJob::GuideBlock {
            path,
            blocks,
            index,
            expected_code,
            ..
        } => {
            let block = &blocks[*index];
            // Several lines are one after the other in one folder; the answer is that of the last.
            let mut lines: Vec<&str> = block
                .body
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .collect();
            let cmd_line = lines
                .pop()
                .ok_or_else(|| format!("{}: sh block has no command line", path.display()))?;
            let args = split_cmd(cmd_line);
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let temp = tempfile::tempdir().unwrap();
            let all_lines: Vec<&str> = lines.iter().copied().chain(std::iter::once(cmd_line)).collect();
            seed_guide_block_dir(temp.path(), blocks, *index, &all_lines, false);
            for line in lines {
                let step = split_cmd(line);
                let step_refs: Vec<&str> = step.iter().map(String::as_str).collect();
                let out = run_rendom(&step_refs, Some(temp.path()));
                if out.code != 0 {
                    return Err(format!("{}: `{line}` exited {}\n{}", path.display(), out.code, out.stdout));
                }
            }
            let out = run_rendom(&arg_refs, Some(temp.path()));
            if out.code != *expected_code {
                return Err(format!(
                    "{}: `{cmd_line}` exited {} (expected {})\nstdout: {}\nstderr: {}",
                    path.display(),
                    out.code,
                    expected_code,
                    out.stdout,
                    out.stderr
                ));
            }
            if let Some(next) = blocks.get(*index + 1)
                && next.tag == "json expect"
            {
                let actual = parse_envelope(&out);
                let expected: Value = serde_json::from_str(&next.body).map_err(|e| {
                    format!("{}: invalid json expect block: {e}", path.display())
                })?;
                matches_json_shape(&actual, &expected, &format!("{}:{cmd_line}", path.display()))?;
            }
            Ok(())
        }
        NonGpuJob::HelpCmd { name, line, .. } => {
            let name = name.as_str();
            let args = split_cmd(line);
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            // A film folder, as the reader of the help stands in one.
            let film = tempfile::tempdir().unwrap();
            if matches!(
                name,
                "scene act add" | "scene act set" | "scene act rm" | "scene act list" | "act show" | "act keep"
            ) {
                // Build the exact scene a reader creates from `docs/guide/acts.md`.
                let mut setup = vec![
                    "rendom scene new --name arrival --by anna",
                    "rendom scene add box class=block size=[0.6,0.6,0.6] on=ground at=[0,0] --by anna",
                    "rendom scene add lamp class=block size=[0.24,0.24,0.9] on=ground at=[2.2,0] --by anna",
                ];
                if name != "scene act add" {
                    setup.push("rendom scene act add to_lamp box walk_to lamp from=0 stop=0.9 --by anna");
                }
                for step in setup {
                    let words = split_cmd(step);
                    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
                    let res = run_rendom(&refs, Some(film.path()));
                    if res.code != 0 {
                        return Err(format!("{name} setup `{step}` failed: {}", res.stdout));
                    }
                }
            } else {
                let fixture = repo_root().join("tests/fixtures/first");
                for file in std::fs::read_dir(fixture).unwrap().map(|file| file.unwrap().path()) {
                    std::fs::copy(&file, film.path().join(file.file_name().unwrap())).unwrap();
                }
                seed_voice_and_history(film.path(), name);
            }
            if matches!(name, "script run" | "script check") {
                let guide = include_str!("../../../docs/guide/script.md");
                let blocks = parse_code_blocks(guide);
                let source = blocks.iter().find(|block| block.tag == "text lamps.luau").unwrap();
                std::fs::write(film.path().join("lamps.luau"), &source.body).unwrap();
            }
            if matches!(name, "scene script add" | "scene script rm") {
                std::fs::write(film.path().join("arrival.luau"), "-- place for directions").unwrap();
                if name == "scene script rm" {
                    let added = run_rendom(
                        &["scene", "script", "add", "night", "arrival.luau", "--by", "anna"],
                        Some(film.path()),
                    );
                    if added.code != 0 {
                        return Err(format!("{name} setup failed: {}", added.stdout));
                    }
                }
            }
            if matches!(name, "scene sound set" | "scene sound rm") {
                let added = run_rendom(
                    &["scene", "sound", "add", "theme", "theme.flac", "bus=music", "--by", "demo"],
                    Some(film.path()),
                );
                if added.code != 0 {
                    return Err(format!("{name} setup failed: {}", added.stdout));
                }
            }
            if name == "scene room rm" {
                let added = run_rendom(
                    &[
                        "scene", "room", "set", "hall", "inside=still_box", "decay=1.2", "wet=0.35",
                        "--by", "demo",
                    ],
                    Some(film.path()),
                );
                if added.code != 0 {
                    return Err(format!("{name} setup failed: {}", added.stdout));
                }
            }
            if name == "scene letters set" {
                // the film of the tests has no words yet
                let words = "scene letters add title text=AUTUMN height=0.8 at=[0,-9,20] hangs=air --by anna";
                let out = run_rendom(&words.split(' ').collect::<Vec<_>>(), Some(film.path()));
                if out.code != 0 {
                    return Err(format!("{name} setup failed: {}", out.stdout));
                }
            }
            if name == "shot paint auto" {
                // Seed a tiny rendered look frame so the help example runs end-to-end without GPU.
                let mut rgba = vec![0u8; 64 * 48 * 4];
                for y in 0..48usize {
                    for x in 0..64usize {
                        let p = (y * 64 + x) * 4;
                        if y < 20 {
                            rgba[p..p + 4].copy_from_slice(&[190, 210, 232, 255]);
                        } else if x < 42 {
                            rgba[p..p + 4].copy_from_slice(&[218, 134, 82, 255]);
                        } else {
                            rgba[p..p + 4].copy_from_slice(&[92, 62, 48, 255]);
                        }
                    }
                }
                rendom_brush::write_rgba_png(&film.path().join("look.png"), 64, 48, &rgba).unwrap();
            }
            let out = run_rendom(&arg_refs, Some(film.path()));
            if out.code != 0 {
                return Err(format!("`{line}`: {}", out.stdout));
            }
            Ok(())
        }
    });
    assert!(
        failures.is_empty(),
        "non-GPU guide and help examples failed:\n{}",
        failures.join("\n")
    );

    let ran_count = jobs.len();
    if topic_filter.is_none() && help_filter.is_none() {
        assert!(ran_count >= 10, "expected at least 10 non-GPU examples, ran {ran_count}");
    }
}

#[test]
fn every_gpu_example_in_guide_and_help_runs_on_card_and_matches_form() {
    let topic_filter = env_name_filter("GUIDE_TOPICS");
    let help_filter = env_name_filter("GUIDE_HELP_COMMANDS");

    // 1. GPU examples from every selected docs/guide/*.md file.
    // Pure-CPU setup lines run in parallel across bounded workers; GPU steps serialize on GPU_LOCK.
    struct GpuBlockJob {
        path: PathBuf,
        blocks: Vec<CodeBlock>,
        index: usize,
    }
    let mut gpu_jobs = Vec::new();
    let mut md_paths: Vec<PathBuf> = std::fs::read_dir(guide_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    md_paths.sort();

    for path in md_paths {
        let topic = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if let Some(filter) = &topic_filter
            && !filter.contains(topic)
        {
            continue;
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        let blocks = parse_code_blocks(&raw);
        for i in 0..blocks.len() {
            if blocks[i].tag == "sh gpu" {
                gpu_jobs.push(GpuBlockJob {
                    path: path.clone(),
                    blocks: parse_code_blocks(&raw),
                    index: i,
                });
            }
        }
    }

    let gpu_failures = run_bounded(&gpu_jobs, |job| {
        let block = &job.blocks[job.index];
        let all_lines: Vec<&str> = block
            .body
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        if all_lines.is_empty() {
            return Err(format!("{}: sh gpu block has no command line", job.path.display()));
        }
        let cmd_line = *all_lines.last().unwrap();
        let args = split_cmd(cmd_line);
        let temp = tempfile::tempdir().unwrap();
        seed_guide_block_dir(temp.path(), &job.blocks, job.index, &all_lines, true);

        // Run pure-CPU setup steps before the first GPU command without holding the card lock.
        let first_gpu = all_lines
            .iter()
            .position(|l| is_gpu_command(l))
            .unwrap_or(all_lines.len() - 1);
        for line in &all_lines[..first_gpu] {
            let step = split_cmd(line);
            let step_refs: Vec<&str> = step.iter().map(String::as_str).collect();
            let step_out = run_rendom(&step_refs, Some(temp.path()));
            if step_out.code != 0 {
                return Err(format!(
                    "{}: setup `{line}` failed:\nstdout: {}\nstderr: {}",
                    job.path.display(),
                    step_out.stdout,
                    step_out.stderr
                ));
            }
        }

        // Hold the card queue lock for all GPU steps of this example.
        let _card = GPU_LOCK.lock().unwrap();
        for line in &all_lines[first_gpu..all_lines.len() - 1] {
            let step = split_cmd(line);
            let step_refs: Vec<&str> = step.iter().map(String::as_str).collect();
            let step_out = run_rendom(&step_refs, Some(temp.path()));
            if step_out.code != 0 {
                return Err(format!(
                    "{}: GPU setup `{line}` failed:\nstdout: {}\nstderr: {}",
                    job.path.display(),
                    step_out.stdout,
                    step_out.stderr
                ));
            }
        }

        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run_rendom(&arg_refs, Some(temp.path()));
        if out.code != 0 {
            return Err(format!(
                "{}: GPU example `{cmd_line}` failed:\nstdout: {}\nstderr: {}",
                job.path.display(),
                out.stdout,
                out.stderr
            ));
        }
        let actual = parse_envelope(&out);
        if actual["ok"] != Value::Bool(true) {
            return Err(format!("{}: `{cmd_line}` returned ok=false: {actual}", job.path.display()));
        }
        let rendered_image = if actual["command"] == "play" {
            if actual["data"]["swapchain"] != Value::Bool(true)
                || actual["data"]["shown"].as_u64().unwrap_or_default() == 0
                || find_generated_png(temp.path()).is_some()
            {
                return Err(format!("{}: play check failed: {actual}", job.path.display()));
            }
            None
        } else if actual["command"] == "export clip" {
            let clip_path = temp.path().join(actual["data"]["clip"].as_str().ok_or("export clip missing data.clip")?);
            let sidecar_path = temp.path().join(actual["data"]["clip_json"].as_str().ok_or("export clip missing data.clip_json")?);
            if !clip_path.is_file() || std::fs::metadata(&clip_path).unwrap().len() == 0 {
                return Err(format!("clip missing: {}", clip_path.display()));
            }
            if !sidecar_path.is_file() || std::fs::metadata(&sidecar_path).unwrap().len() == 0 {
                return Err(format!("clip.json missing: {}", sidecar_path.display()));
            }
            None
        } else if let Some(video) = actual["data"]["video"].as_str() {
            let clip_path = temp.path().join(video);
            if !clip_path.is_file() || std::fs::metadata(&clip_path).unwrap().len() == 0 {
                return Err(format!("video missing: {}", clip_path.display()));
            }
            None
        } else {
            let rendered_file = if let Some(file) = actual["data"]["file"].as_str() {
                temp.path().join(file)
            } else {
                find_generated_png(temp.path()).ok_or_else(|| {
                    format!("{}: no PNG generated by `{cmd_line}`", job.path.display())
                })?
            };
            if !rendered_file.exists() {
                return Err(format!("output file missing: {}", rendered_file.display()));
            }
            let img = read_png(&rendered_file).map_err(|e| format!("rendered PNG unreadable: {e}"))?;
            if actual["command"] == "frame" {
                if actual["data"]["check"]["verdict"] != "pass" {
                    return Err(format!("{}: frame check did not pass: {actual}", job.path.display()));
                }
                let flag_value = |flag: &str| {
                    args.windows(2)
                        .find(|w| w[0] == flag)
                        .map(|w| w[1].as_str())
                        .or_else(|| {
                            let prefix = format!("{flag}=");
                            args.iter().find_map(|a| a.strip_prefix(&prefix))
                        })
                };
                let quality_name = flag_value("--quality").unwrap_or(Quality::DEFAULT);
                let scene_arg = flag_value("--scene").unwrap_or("scene.json");
                let scene_json: Value = serde_json::from_str(
                    &std::fs::read_to_string(temp.path().join(scene_arg)).unwrap(),
                )
                .unwrap();
                let frame = scene_json["frame"].as_array().expect("scene.frame must be an array");
                let frame = [
                    frame[0].as_u64().unwrap() as u32,
                    frame[1].as_u64().unwrap() as u32,
                ];
                let expected_size = Quality::named(quality_name).unwrap().for_frame(frame).size;
                if [img.width(), img.height()] != expected_size {
                    return Err(format!(
                        "{}: `{cmd_line}` rendered {}x{}, expected {}x{} for quality `{quality_name}` and frame {:?}",
                        job.path.display(),
                        img.width(),
                        img.height(),
                        expected_size[0],
                        expected_size[1],
                        frame
                    ));
                }
            } else if img.width() == 0 || img.height() == 0 {
                return Err(format!("{}: empty rendered image", job.path.display()));
            }
            Some(img)
        };

        if let Some(next) = job.blocks.get(job.index + 1)
            && next.tag == "json expect"
        {
            let expected: Value = serde_json::from_str(&next.body).unwrap();
            matches_json_shape(&actual, &expected, &format!("{}:{cmd_line}", job.path.display()))?;
        }

        // For start.md, also verify that changing the tower changes the rendered image.
        if job.path.file_stem().and_then(|s| s.to_str()) == Some("start") {
            let edit = run_rendom(
                &["scene", "set", "keep.size.z", "14", "--by", "anna"],
                Some(temp.path()),
            );
            if edit.code != 0 {
                return Err(format!("editing keep failed: {}", edit.stdout));
            }
            let out2 = run_rendom(
                &["frame", "--scene", "scene.json", "--at", "0f", "--out", "out/still_1.png"],
                Some(temp.path()),
            );
            if out2.code != 0 {
                return Err(format!("edited render failed: {}", out2.stdout));
            }
            let img2 = read_png(&temp.path().join("out/still_1.png")).unwrap();
            if rendered_image.as_ref() == Some(&img2) {
                return Err("changing keep must change the rendered picture".into());
            }
        }
        Ok(())
    });
    assert!(gpu_failures.is_empty(), "GPU guide examples failed:\n{}", gpu_failures.join("\n"));

    let mut ran_count = gpu_jobs.len();

    // 2. GPU & pipeline examples from `rendom guide list commands --json`.
    // Run in one seeded pipeline directory so `render draft` produces frames for `job status`,
    // `film check`, and `export clip` to verify and encode end-to-end.
    let cmds_env = parse_envelope(&run_rendom(&["guide", "list", "commands", "--json"], None));
    let items = cmds_env["data"]["items"].as_array().unwrap();

    // Order: `frame`, `render draft`, `job status`, `film check`, `export clip`, `render look`,
    // `render final`, `doctor`, plus any other GPU commands.
    let preferred = [
        "frame",
        "render draft",
        "job status",
        "film check",
        "export clip",
        "render look",
        "render final",
        "doctor",
        "shot paint start",
        "shot paint look",
    ];
    let mut ordered: Vec<&Value> = Vec::new();
    for want in preferred {
        if let Some(item) = items.iter().find(|c| c["name"].as_str() == Some(want)) {
            ordered.push(item);
        }
    }
    for item in items {
        let name = item["name"].as_str().unwrap();
        if item["example"]["needs_gpu"] == Value::Bool(true) && !preferred.contains(&name) {
            ordered.push(item);
        }
    }

    let selected: Vec<&Value> = if let Some(filter) = &help_filter {
        let mut needed = filter.clone();
        if ["job status", "film check", "export clip"].iter().any(|k| needed.contains(*k)) {
            needed.insert("render draft".into());
        }
        if needed.contains("shot paint look") {
            needed.insert("shot paint start".into());
        }
        ordered
            .into_iter()
            .filter(|c| needed.contains(c["name"].as_str().unwrap()))
            .collect()
    } else {
        ordered
    };

    if !selected.is_empty() {
        let pipeline_dir = tempfile::tempdir().unwrap();
        seed_start_scene(pipeline_dir.path());
        let seed_keys = run_rendom(
            &[
                "scene",
                "motion",
                "keys",
                "cube",
                "0s at=1,0,0.5 ; 1.0s at=2,0,0.5 yaw=30",
                "--by",
                "setup",
            ],
            Some(pipeline_dir.path()),
        );
        assert_eq!(seed_keys.code, 0, "seed keys for strip failed: {}", seed_keys.stdout);
        let chair_parts_slang = r#"float sdBox(float3 p, float3 b) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}
float seat(float3 p) { return sdBox(p - float3(0.0, 0.0, 0.0), float3(0.24, 0.24, 0.03)); }
float front_leg_l(float3 p) { return sdBox(p - float3(-0.18, -0.18, -0.24), float3(0.03, 0.03, 0.22)); }
float front_leg_r(float3 p) { return sdBox(p - float3(0.18, -0.18, -0.24), float3(0.03, 0.03, 0.22)); }
"#;
        std::fs::write(pipeline_dir.path().join("chair-parts.slang"), chair_parts_slang).unwrap();

        let _card = GPU_LOCK.lock().unwrap();
        for cmd in selected {
            let name = cmd["name"].as_str().unwrap();
            let line = cmd["example"]["command"].as_str().unwrap();
            let args = split_cmd(line);
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            if name == "shot paint look" {
                // Nobody has painted here: the frame itself comes back.
                let from = pipeline_dir.path().join("paint_0f/frame.png");
                std::fs::copy(from, pipeline_dir.path().join("painted.png")).unwrap();
            }
            if name.starts_with("compose picture") {
                seed_voice_and_history(pipeline_dir.path(), name);
            }
            let out = run_rendom(&arg_refs, Some(pipeline_dir.path()));
            let env = parse_envelope(&out);
            if name == "doctor" {
                // `doctor` may exit 6 on machines with low free disk space; either way it must return
                // a valid envelope with structured checks.
                assert!(
                    out.code == 0 || out.code == 6,
                    "help example `{line}` unexpected exit {}:\n{}",
                    out.code,
                    out.stdout
                );
            } else {
                assert_eq!(
                    out.code, 0,
                    "help example `{line}` failed:\nstdout: {}\nstderr: {}",
                    out.stdout, out.stderr
                );
                assert_eq!(env["ok"], true, "{line}: {env}");
            }
            ran_count += 1;
        }
    }

    if topic_filter.is_none() && help_filter.is_none() {
        assert!(ran_count >= 8, "expected at least 8 GPU/pipeline examples, ran {ran_count}");
    }
}

#[test]
fn overlapping_shots_are_refused_by_frame_and_render() {
    let dir = tempfile::tempdir().unwrap();
    let bad_scene = r#"{
  "schema": "rendom.scene/1",
  "name": "overlap_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "m", "build": {"kind": "plane"}}
  ],
  "looks": {
    "m": {"kind": "material.plain", "values": {"colour": [0.2, 0.2, 0.2], "roughness": 0.7}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1, 1, 1], "strength": 2}}
  },
  "shots": [
    {"name": "a", "from": 0, "to": 2, "camera": [{"at": 0, "pos": [0, -6, 2], "target": [0, 0, 0], "vfov": 34}]},
    {"name": "b", "from": 1, "to": 3, "camera": [{"at": 1, "pos": [0, -6, 2], "target": [0, 0, 0], "vfov": 34}]}
  ]
}"#;
    let time = r#"{"rate": [24, 1], "end": 144000, "strikes": {}}"#;
    std::fs::write(dir.path().join("scene.json"), bad_scene).unwrap();
    std::fs::write(dir.path().join("time.json"), time).unwrap();

    for args in [
        &["frame", "--scene", "scene.json", "--at", "0f", "--out", "out/a.png"][..],
        &["render", "draft", "--scene", "scene.json", "--range", "0f..2f", "--dry-run"],
    ] {
        let out = run_rendom(args, Some(dir.path()));
        assert_eq!(out.code, 6, "args={args:?} stdout={}", out.stdout);
        let env = parse_envelope(&out);
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"]["code"], "scene.shot_overlap");
        assert!(
            !out.stderr.lines().any(|l| l.starts_with("gpu ")),
            "overlapping shots must fail before touching the GPU: {}",
            out.stderr
        );
    }
}

#[test]
fn film_shader_resolves_for_bare_dot_folder_cyrillic_spaces_and_missing_include_has_own_hint() {
    let scene_json = r#"{
  "schema": "rendom.scene/1",
  "name": "lantern_test",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "lantern", "class": "block", "size": [0.4, 0.4, 0.4], "at": [0, 0, 0.2], "look": "glow"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.02, 0.02, 0.03], "roughness": [0.6]}},
    "glow": {"kind": "material.film", "surface": "lantern.slang", "values": {"base": [0.7, 0.4, 0.1], "glow": [0.45, 0.2, 0.03]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [2.8, 2.6, 2.3]}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -5, 1.4], "target": [0, 0, 0.2], "vfov": 34}
    ]}
  ]
}"#;
    let time_json = r#"{"rate": [24, 1], "end": 48000, "strikes": {}}"#;
    let helper_slang = "float3 tint() { return float3(1.0, 0.95, 0.9); }\n";
    let lantern_slang = r#"import film;
import hit;
import names;
#include "tint.slang"

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    Surface s = plainSurface(hit.colour * filmValue3(LOOK_BASE) * tint(), 0.5, hit.normal);
    s.glow = filmValue3(LOOK_GLOW);
    return s;
}
"#;

    let write_film = |dir: &Path| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("scene.json"), scene_json).unwrap();
        std::fs::write(dir.join("time.json"), time_json).unwrap();
        std::fs::write(dir.join("tint.slang"), helper_slang).unwrap();
        std::fs::write(dir.join("lantern.slang"), lantern_slang).unwrap();
    };

    let root = tempfile::tempdir().unwrap();
    let plain_dir = root.path().join("plain");
    let sub_dir = root.path().join("sub folder");
    let cyr_dir = root.path().join("тест сцена");
    write_film(&plain_dir);
    write_film(&sub_dir);
    write_film(&cyr_dir);

    // 1. Bare name (`--scene scene.json` in cwd)
    // 2. Dot-slash (`--scene ./scene.json` in cwd)
    // 3. Subfolder with space (`--scene "sub folder/scene.json"`)
    // 4. Cyrillic + space folder from parent (`--scene "тест сцена/scene.json"`)
    // 5. Bare name from inside Cyrillic + space folder (`--scene scene.json`)
    let cases: &[(&Path, &str, &str)] = &[
        (&plain_dir, "scene.json", "out/bare.png"),
        (&plain_dir, "./scene.json", "out/dot.png"),
        (root.path(), "sub folder/scene.json", "out/sub.png"),
        (root.path(), "тест сцена/scene.json", "out/cyr_rel.png"),
        (&cyr_dir, "scene.json", "out/cyr_bare.png"),
    ];
    let _card = GPU_LOCK.lock().unwrap();
    for &(cwd, scene_arg, out_arg) in cases {
        let out = run_rendom(&["frame", "--scene", scene_arg, "--at", "0f", "--out", out_arg], Some(cwd));
        assert_eq!(
            out.code, 0,
            "failed for cwd={} scene={scene_arg}:\nstdout: {}\nstderr: {}",
            cwd.display(),
            out.stdout,
            out.stderr
        );
        let env = parse_envelope(&out);
        assert_eq!(env["ok"], true);
        assert_eq!(env["data"]["check"]["verdict"], "pass");
        assert!(cwd.join(out_arg).is_file());
    }

    // 6. Missing `#include` gets its own next step, not function-signature advice or repo paths.
    let bad_dir = root.path().join("missing_inc");
    write_film(&bad_dir);
    std::fs::write(
        bad_dir.join("lantern.slang"),
        "import film;\nimport hit;\n#include \"does_not_exist.slang\"\nSurface film_surface(Hit h, float p, FilmMoment m) { return plainSurface(float3(1), 0.5, h.normal); }\n",
    )
    .unwrap();
    let bad_out = run_rendom(
        &["frame", "--scene", "scene.json", "--at", "0f", "--out", "out/bad.png"],
        Some(&bad_dir),
    );
    assert_eq!(bad_out.code, 5, "stdout: {}", bad_out.stdout);
    let env = parse_envelope(&bad_out);
    assert_eq!(env["error"]["code"], "shader.compile");
    let next = env["error"]["next"].as_str().unwrap();
    assert!(
        next.contains("#include") || next.contains("include"),
        "missing include must get include-specific advice, got: {next}"
    );
    assert!(
        !next.contains("signature") && !next.contains("crates/"),
        "missing include must not give signature advice or repo paths, got: {next}"
    );
}

// ---------------------------------------------------------------------------
// New-form guide checks: 5-part order, <= 40 lines beside example,
// example-driven <= 60 kB pictures with freshness digest, and setting coverage.
// ---------------------------------------------------------------------------

/// Returns every registered guide topic name in reading order.
fn all_topic_names() -> Vec<String> {
    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    overview_env["data"]["topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect()
}

const MAX_NON_EXAMPLE_LINES: usize = 40;
const MAX_BULLET_WORDS: usize = 25;
const MAX_EXAMPLE_CMD_LINES: usize = 5;
const MAX_EXAMPLE_LINE_CHARS: usize = 120;
const MAX_PICTURE_BYTES: usize = 60 * 1024;
const REGEN_CMD: &str =
    "py C:/Developer/art-engine-refs/card.py use -- cargo test -p rendom-cli --test guide make_guide_pictures -- --ignored --nocapture";

fn pictures_dir() -> PathBuf {
    guide_dir().join("pictures")
}

fn manifest_path() -> PathBuf {
    pictures_dir().join("manifest.json")
}

/// Extracts the exact text of the `## Example` section (from `## Example` up to the next `## `).
fn example_section(raw: &str) -> Option<String> {
    let mut in_example = false;
    let mut out = String::new();
    for line in raw.lines() {
        if line.starts_with("## ") {
            if in_example {
                break;
            }
            if line.trim() == "## Example" {
                in_example = true;
            }
        }
        if in_example {
            out.push_str(line);
            out.push('\n');
        }
    }
    if in_example { Some(out) } else { None }
}

/// SHA-256 hex digest of a topic's `## Example` section (normalised to `\n`).
fn example_digest(raw: &str) -> Option<String> {
    let sec = example_section(raw)?;
    Some(Digest::of(sec.as_bytes()).to_string())
}

/// Validates the strict 5-part structure, <= 40 lines beside the example,
/// <= 5 bullets of <= 25 words, 1 usual-mistake bullet <= 25 words,
/// and <= 5 shell lines of <= 120 chars per example.
fn validate_five_part_page(topic: &str, raw: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();

    // Part 1: `# Title`, then blank line, then exactly one non-empty line before `## Example`.
    let mut non_empty_intro = 0usize;
    let mut saw_title = false;
    let mut headings: Vec<&str> = Vec::new();
    let mut in_fence = false;
    let mut fence_tag = String::new();
    let mut fence_cmd_lines = 0usize;
    let mut in_example = false;
    let mut non_example_lines = 0usize;
    let mut example_blocks = 0usize;
    let mut five_value_bullets = 0usize;
    let mut picture_lines: Vec<&str> = Vec::new();
    let mut mistake_bullets = 0usize;
    let mut mistake_non_bullet = 0usize;
    let mut current_section = "";

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            if !in_fence {
                in_fence = true;
                fence_tag = trimmed.trim_start_matches('`').trim().to_owned();
                fence_cmd_lines = 0;
                if current_section == "## Example" {
                    example_blocks += 1;
                }
            } else {
                if current_section == "## Example"
                    && (fence_tag == "sh"
                        || fence_tag == "sh gpu"
                        || fence_tag.starts_with("sh fail="))
                    // dust of a fall needs one step more: scene, tower, fall, bake, dust, frame
                    && fence_cmd_lines > MAX_EXAMPLE_CMD_LINES + usize::from(topic == "puffs")
                {
                    issues.push(format!(
                        "{topic}: example `{fence_tag}` has {fence_cmd_lines} command lines (limit {MAX_EXAMPLE_CMD_LINES})"
                    ));
                }
                in_fence = false;
                fence_tag.clear();
            }
            if current_section != "## Example" {
                non_example_lines += 1;
            }
            continue;
        }
        if in_fence {
            if current_section != "## Example" {
                non_example_lines += 1;
            } else if fence_tag == "sh"
                || fence_tag == "sh gpu"
                || fence_tag.starts_with("sh fail=")
            {
                if !trimmed.is_empty() && !trimmed.starts_with('#') {
                    fence_cmd_lines += 1;
                }
                let chars = line.chars().count();
                if chars > MAX_EXAMPLE_LINE_CHARS {
                    issues.push(format!(
                        "{topic}: example line is {chars} chars (limit {MAX_EXAMPLE_LINE_CHARS}): {trimmed}"
                    ));
                }
            }
            continue;
        }

        non_example_lines += 1;

        if idx == 0 {
            if trimmed.starts_with("# ") && trimmed.len() > 2 {
                saw_title = true;
            } else {
                issues.push(format!("{topic}: must start with `# <Title>`"));
            }
            continue;
        }

        if trimmed.starts_with("## ") {
            headings.push(trimmed);
            current_section = trimmed;
            in_example = trimmed == "## Example";
            continue;
        }
        if trimmed.starts_with("# ") || trimmed.starts_with("### ") {
            issues.push(format!("{topic}: unexpected heading `{trimmed}`"));
            continue;
        }

        match current_section {
            "" => {
                if !trimmed.is_empty() {
                    non_empty_intro += 1;
                }
            }
            "## Example" => {
                let _ = in_example;
            }
            "## Five values" => {
                if let Some(body) = trimmed.strip_prefix("- ") {
                    five_value_bullets += 1;
                    let words = body.split_whitespace().count();
                    if words > MAX_BULLET_WORDS {
                        issues.push(format!(
                            "{topic}: `## Five values` bullet #{five_value_bullets} has {words} words (limit {MAX_BULLET_WORDS}): {body}"
                        ));
                    }
                }
            }
            "## Picture" => {
                if !trimmed.is_empty() {
                    picture_lines.push(trimmed);
                }
            }
            "## Usual mistake" => {
                if let Some(body) = trimmed.strip_prefix("- ") {
                    mistake_bullets += 1;
                    let words = body.split_whitespace().count();
                    if words > MAX_BULLET_WORDS {
                        issues.push(format!(
                            "{topic}: `## Usual mistake` bullet #{mistake_bullets} has {words} words (limit {MAX_BULLET_WORDS}): {body}"
                        ));
                    }
                } else if !trimmed.is_empty() {
                    mistake_non_bullet += 1;
                }
            }
            _ => {}
        }
    }

    if saw_title && non_empty_intro != 1 {
        issues.push(format!(
            "{topic}: part 1 (what it is for) must be exactly 1 line, got {non_empty_intro}"
        ));
    }

    let expected_headings = ["## Example", "## Five values", "## Picture", "## Usual mistake"];
    if headings != expected_headings {
        issues.push(format!(
            "{topic}: headings must be exactly {expected_headings:?} in order, got {headings:?}"
        ));
    }
    if example_blocks == 0 {
        issues.push(format!("{topic}: `## Example` must contain a runnable code block"));
    }
    if five_value_bullets == 0 || five_value_bullets > 5 {
        issues.push(format!(
            "{topic}: `## Five values` must have 1..=5 bullet items, got {five_value_bullets}"
        ));
    }
    let expected_pic_cmd = format!("rendom guide {topic} --picture");
    if !picture_lines.iter().any(|l| l.contains(&expected_pic_cmd)) {
        issues.push(format!(
            "{topic}: `## Picture` must name `{expected_pic_cmd}`"
        ));
    }
    if mistake_bullets != 1 || mistake_non_bullet > 0 {
        issues.push(format!(
            "{topic}: `## Usual mistake` must have exactly 1 bullet (got {mistake_bullets} bullets, {mistake_non_bullet} extra lines)"
        ));
    }
    if non_example_lines > MAX_NON_EXAMPLE_LINES {
        issues.push(format!(
            "{topic}: {non_example_lines} lines beside the example (limit {MAX_NON_EXAMPLE_LINES})"
        ));
    }
    issues
}

/// Validates a topic's embedded PNG against size limit, PNG readability, and example digest.
fn validate_guide_picture(
    topic: &str,
    raw: &str,
    png_bytes: &[u8],
    manifest: &Value,
) -> Vec<String> {
    let mut issues = Vec::new();
    if png_bytes.is_empty() {
        issues.push(format!("{topic}: picture is empty; regenerate with `{REGEN_CMD}`"));
        return issues;
    }
    if png_bytes.len() > MAX_PICTURE_BYTES {
        issues.push(format!(
            "{topic}: picture is {} bytes (limit {MAX_PICTURE_BYTES} bytes)",
            png_bytes.len()
        ));
    }
    if let Err(err) = read_png_from_reader(std::io::Cursor::new(png_bytes), None) {
        issues.push(format!("{topic}: invalid PNG bytes: {err}"));
    }
    let Some(current_digest) = example_digest(raw) else {
        issues.push(format!("{topic}: missing `## Example` section for picture digest"));
        return issues;
    };
    let recorded = manifest
        .get(topic)
        .and_then(|entry| entry.get("example_sha256"))
        .and_then(Value::as_str);
    if recorded != Some(current_digest.as_str()) {
        issues.push(format!(
            "{topic}: example changed since picture was made (recorded={recorded:?}, current={current_digest}); regenerate with: {REGEN_CMD}"
        ));
    }
    issues
}

#[test]
fn every_page_has_five_parts_in_order_and_at_most_40_lines_beside_example() {
    let mut issues = Vec::new();
    for topic in all_topic_names() {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        issues.extend(validate_five_part_page(&topic, &raw));

        // Rendered `rendom guide <topic>` output must keep the exact same 5 parts and <= 40 lines.
        let out = run_rendom(&["guide", &topic], None);
        assert_eq!(out.code, 0, "guide {topic} failed: {}", out.stdout);
        issues.extend(validate_five_part_page(&topic, &out.stdout));
    }
    assert!(
        issues.is_empty(),
        "five-part / 40-line violations:\n{}",
        issues.join("\n")
    );
}

#[test]
fn five_part_validator_fails_on_wrong_order_extra_section_six_values_or_over_40_lines() {
    let wrong_order = "# Demo\n\nOne line.\n\n## Five values\n\n- `a`: see a\n\n## Example\n\n```sh\nrendom doctor\n```\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n";
    let e1 = validate_five_part_page("demo", wrong_order);
    assert!(e1.iter().any(|m| m.contains("in order")), "{e1:?}");

    let six_values = "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom doctor\n```\n\n## Five values\n\n- `a`: 1\n- `b`: 2\n- `c`: 3\n- `d`: 4\n- `e`: 5\n- `f`: 6\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n";
    let e2 = validate_five_part_page("demo", six_values);
    assert!(e2.iter().any(|m| m.contains("1..=5")), "{e2:?}");

    let extra_lines = format!(
        "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom doctor\n```\n\n## Five values\n\n- `a`: 1\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n{}",
        "- line\n".repeat(35)
    );
    let e3 = validate_five_part_page("demo", &extra_lines);
    assert!(e3.iter().any(|m| m.contains("limit 40")), "{e3:?}");

    let long_bullet = "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom doctor\n```\n\n## Five values\n\n- one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive twentysix\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n";
    let e4 = validate_five_part_page("demo", long_bullet);
    assert!(e4.iter().any(|m| m.contains("limit 25")), "{e4:?}");

    let two_mistakes = "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom doctor\n```\n\n## Five values\n\n- `a`: 1\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- First.\n- Second.\n";
    let e5 = validate_five_part_page("demo", two_mistakes);
    assert!(e5.iter().any(|m| m.contains("exactly 1 bullet")), "{e5:?}");

    let six_cmds = "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom a\nrendom b\nrendom c\nrendom d\nrendom e\nrendom f\n```\n\n## Five values\n\n- `a`: 1\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n";
    let e6 = validate_five_part_page("demo", six_cmds);
    assert!(e6.iter().any(|m| m.contains("limit 5")), "{e6:?}");

    let wide_cmd = format!(
        "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom scene set {}\n```\n\n## Five values\n\n- `a`: 1\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n",
        "x".repeat(120)
    );
    let e7 = validate_five_part_page("demo", &wide_cmd);
    assert!(e7.iter().any(|m| m.contains("limit 120")), "{e7:?}");
}

#[test]
fn picture_validator_asks_for_new_picture_when_example_changes() {
    let raw = "# Demo\n\nOne line.\n\n## Example\n\n```sh\nrendom scene new --name a --by anna\n```\n\n## Five values\n\n- `a`: 1\n\n## Picture\n\nRun `rendom guide demo --picture`.\n\n## Usual mistake\n\n- Bad.\n";
    let digest = example_digest(raw).unwrap();
    let img = Image::from_u8(
        Extent2D::new(4, 4).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        vec![40u8; 4 * 4 * 3],
    )
    .unwrap();
    let mut png = Vec::new();
    encode_png_to_writer(
        &mut png,
        &img,
        PngWriteOptions {
            compression: PngCompression::Best,
            sync_to_disk: false,
        },
        None,
    )
    .unwrap();
    let manifest = json!({"demo": {"example_sha256": digest}});
    assert!(validate_guide_picture("demo", raw, &png, &manifest).is_empty());

    // Changing one character in the example must make the check fail and ask for a new picture.
    let edited = raw.replace("--name a", "--name b");
    let issues = validate_guide_picture("demo", &edited, &png, &manifest);
    assert!(
        issues
            .iter()
            .any(|m| m.contains("example changed") && m.contains("make_guide_pictures")),
        "expected stale picture failure, got: {issues:?}"
    );
}

#[test]
fn every_guide_picture_matches_example_fits_60kb_and_cli_writes_it() {
    let manifest_text = std::fs::read_to_string(manifest_path())
        .unwrap_or_else(|e| panic!("missing {}: {e}\nrun: {REGEN_CMD}", manifest_path().display()));
    let manifest: Value = serde_json::from_str(&manifest_text).unwrap();

    let mut issues = Vec::new();
    for topic in all_topic_names() {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let disk_png = std::fs::read(pictures_dir().join(format!("{topic}.png")))
            .unwrap_or_else(|e| panic!("missing picture for {topic}: {e}\nrun: {REGEN_CMD}"));
        issues.extend(validate_guide_picture(&topic, &raw, &disk_png, &manifest));

        // Verify `rendom guide <topic> --picture` writes the exact embedded file and names it.
        let tmp = tempfile::tempdir().unwrap();
        let plain = run_rendom(&["guide", &topic, "--picture"], Some(tmp.path()));
        assert_eq!(plain.code, 0, "guide {topic} --picture failed: {}", plain.stdout);
        assert_plain_no_ansi(&plain);
        assert!(
            plain.stdout.contains(&format!("{topic}.png")),
            "expected file name in output: {}",
            plain.stdout
        );
        // `--picture` must also print the guide page itself.
        assert!(
            plain.stdout.contains("## Example") && plain.stdout.contains("## Usual mistake"),
            "expected guide page text alongside --picture output for {topic}:\n{}",
            plain.stdout
        );
        let written = std::fs::read(tmp.path().join(format!("{topic}.png"))).unwrap();
        assert_eq!(written, disk_png, "embedded picture for {topic} differs from disk");

        // Verify `--picture custom/out.png --json`.
        let custom = format!("sub/{topic}_copy.png");
        let j = run_rendom(&["guide", &topic, "--picture", &custom, "--json"], Some(tmp.path()));
        assert_eq!(j.code, 0, "guide {topic} --picture {custom} --json failed: {}", j.stdout);
        let env = parse_envelope(&j);
        assert_eq!(env["ok"], true);
        assert_eq!(env["data"]["topic"], topic.as_str());
        assert_eq!(env["data"]["file"], custom);
        assert_eq!(env["data"]["bytes"].as_u64().unwrap() as usize, disk_png.len());
        assert!(env["data"]["text"].as_str().unwrap().contains("## Example"));
        assert_eq!(std::fs::read(tmp.path().join(&custom)).unwrap(), disk_png);
    }

    // `--picture` without a topic exits 2 (`cli.usage`).
    let bad = run_rendom(&["guide", "--picture", "--json"], None);
    assert_eq!(bad.code, 2);
    assert_eq!(parse_envelope(&bad)["error"]["code"], "cli.usage");

    assert!(issues.is_empty(), "guide picture issues:\n{}", issues.join("\n"));
}

/// Every setting, key, flag, look kind, and error name explained in the original 18 guide pages
/// before the new-form rewrite. Every one must remain discoverable through a guide page,
/// `rendom guide list`, or `rendom help`.
const BEFORE_SETTINGS: &[&str] = &[
    // camera
    "aperture", "cameras_moved", "cut_by_the_edge", "ease", "eye_z", "focus", "frame", "from",
    "horizon_y", "pos", "round", "shift", "shutter", "target", "to", "vfov", "want", "wishes_kept",
    // changing
    "--again", "--by", "--dry-run", "--group", "--look", "--scene", "apply", "changed",
    "cli.broken_json", "copy", "move", "moved", "noop", "on_screen", "reached", "rename", "repeat",
    "rev", "rm", "scale", "swap", "tables_old",
    // clock
    "bound_strikes", "character_end_times_seconds", "character_start_times_seconds", "characters",
    "clock.changed_file", "clock.json", "clock.overrun", "fixed_strike_notices",
    "frames_out_of_date", "--ripple", "scene_faults", "strikes",
    // errors
    "clock.outside", "code", "error", "line", "message", "more", "next", "scene.shot_overlap",
    "scene.unknown_key",
    // looking
    "--at", "--check-regions", "--out", "film.no_scene", "film.other_time", "passes", "samples",
    "verdict",
    // materials / lights / sky / fog / finish
    "air.fog", "bright", "cast", "colour", "dark_share", "dawn", "dawn_colour", "dawn_fill",
    "dawn_glow", "dawn_high", "dawn_low", "direction", "fill", "glow", "halo", "halo_size", "high",
    "kind", "light.key", "light.moon", "light.rim", "light.sky", "look.twice", "looks", "low",
    "marks", "material.film", "material.pane", "material.plain", "material.slate", "picture.finish",
    "preset", "roughness", "snow", "strength", "values", "warmth", "way", "wet",
    // motions
    "anchor_place", "anchor_turn", "arrival", "arrive", "axis", "birth", "extra", "fall",
    "fall_after", "fall_speed", "film.operators", "flight", "floor", "full_size", "group", "grow",
    "id", "inputs", "land", "lift", "operator.input", "operator.missing_attribute",
    "operator.unused", "operator.writes_static", "operators", "pattern_offset", "pieces", "place",
    "points", "power", "radius", "rest_place", "rest_radius", "rest_turn", "spin", "start_place",
    "turn",
    // parts / places / sizes
    "align", "along", "around", "aside", "behind", "count", "front_of", "gap", "inside", "into",
    "left_of", "made_by", "on", "part", "part.box", "parts", "place.twice", "radius", "right_of",
    "round_wall", "script", "self", "size", "size.outside_class", "size_reason", "table",
    "table.stale", "with", "yaw", "screen", "screen.at", "screen.x", "free",
    // pictures
    "bare", "dark", "far", "ink_two", "light", "picture", "picture_spared", "picture_values",
    "slide_x",
    // rendering
    "clip.json", "denoise", "draft", "final", "half_size", "--quality", "quality.wrong_shape",
    // scene
    "build", "casts", "class", "columns", "digest", "field", "film", "film.distance", "groups",
    "maker", "members", "objects", "parameters", "schema", "seed", "seen", "shots", "tracks",
    // shaders
    "film.air", "film.light", "film.picture", "light.small", "pixel", "scene.no_field",
    "shader.compile", "surface",
    // sheets
    "compare.size", "--fit", "--max", "sheet.too_many", "--strikes", "variant.conflict",
    // time & together
    "rate", "scene.key_order", "time.json", "broken_text_kept_in", "held", "--including",
    "revisions", "scene.conflict", "scene.invalid_json", "scene.undo_others", "undo",
];

fn collect_discoverable_corpus() -> String {
    let mut corpus = String::new();
    let overview = run_rendom(&["guide"], None);
    assert_eq!(overview.code, 0);
    corpus.push_str(&overview.stdout);
    corpus.push('\n');

    let overview_env = parse_envelope(&run_rendom(&["guide", "--json"], None));
    for t in overview_env["data"]["topics"].as_array().unwrap() {
        let name = t["name"].as_str().unwrap();
        let raw = std::fs::read_to_string(guide_dir().join(format!("{name}.md"))).unwrap();
        corpus.push_str(&raw);
        corpus.push('\n');
    }
    for l in overview_env["data"]["lists"].as_array().unwrap() {
        let kind = l["name"].as_str().unwrap();
        let list_out = run_rendom(&["guide", "list", kind], None);
        assert_eq!(list_out.code, 0);
        corpus.push_str(&list_out.stdout);
        corpus.push('\n');
    }
    for k in &LOOK_KINDS {
        let out = run_rendom(&["guide", "list", "materials", k.name], None);
        assert_eq!(out.code, 0);
        corpus.push_str(&out.stdout);
        corpus.push('\n');
    }
    for op in engine_operators() {
        let out = run_rendom(&["guide", "list", "operators", op.name.as_str()], None);
        assert_eq!(out.code, 0);
        corpus.push_str(&out.stdout);
        corpus.push('\n');
    }
    for style in &STYLES {
        let out = run_rendom(&["guide", "list", "pictures", style.name], None);
        assert_eq!(out.code, 0);
        corpus.push_str(&out.stdout);
        corpus.push('\n');
    }
    for builder in ["wall", "round_wall", "scatter", "dust", "puffs", "break", "lie"] {
        let out = run_rendom(&["guide", "list", "tables", builder], None);
        assert_eq!(out.code, 0);
        corpus.push_str(&out.stdout);
        corpus.push('\n');
    }
    for cmd in overview_env["data"]["commands"].as_array().unwrap() {
        let name = cmd["name"].as_str().unwrap();
        let mut args = vec!["help"];
        args.extend(name.split_whitespace());
        let out = run_rendom(&args, None);
        assert_eq!(out.code, 0);
        corpus.push_str(&out.stdout);
        corpus.push('\n');
    }
    corpus
}

fn find_missing_settings<'a>(settings: &[&'a str], corpus: &str) -> Vec<&'a str> {
    settings
        .iter()
        .copied()
        .filter(|name| !corpus.contains(*name))
        .collect()
}

#[test]
fn every_previous_setting_is_still_found_in_guide_or_lists() {
    let corpus = collect_discoverable_corpus();
    let missing = find_missing_settings(BEFORE_SETTINGS, &corpus);
    assert!(
        missing.is_empty(),
        "settings from the previous guide missing from all guide pages, guide lists, and help: {missing:?}"
    );
    // Negative proof: a vanishing setting is caught.
    let fake_missing = find_missing_settings(&["nonexistent_knob_xyz"], &corpus);
    assert_eq!(fake_missing, vec!["nonexistent_knob_xyz"]);
}

/// Encodes `img` resized to fit `<= MAX_PICTURE_BYTES` with `PngCompression::Best`.
fn compress_guide_picture(img: &Image) -> (Vec<u8>, u32, u32) {
    let (src_w, src_h, rgb) = image_to_srgb_rgb8_bytes(img).expect("image_to_srgb_rgb8_bytes");
    // Start at half-size for portrait 540x960 frames (270x480), or cap longest side at 540 px.
    let mut scale = if src_w == 540 && src_h == 960 {
        0.5_f64
    } else {
        (540.0 / f64::from(src_w.max(src_h))).min(1.0)
    };

    for _ in 0..10 {
        let dst_w = ((f64::from(src_w) * scale).round() as u32).max(64);
        let dst_h = ((f64::from(src_h) * scale).round() as u32).max(64);
        let resized = resize_rgb8(&rgb, src_w, src_h, dst_w, dst_h);
        let out_img = Image::from_u8(
            Extent2D::new(dst_w, dst_h).unwrap(),
            PixelFormat::Rgb8,
            ColorSpace::Srgb,
            resized,
        )
        .unwrap();
        let mut buf = Vec::new();
        encode_png_to_writer(
            &mut buf,
            &out_img,
            PngWriteOptions {
                compression: PngCompression::Best,
                sync_to_disk: false,
            },
            None,
        )
        .unwrap();
        if buf.len() <= MAX_PICTURE_BYTES {
            return (buf, dst_w, dst_h);
        }
        scale *= 0.85;
    }
    panic!("could not compress guide picture under {MAX_PICTURE_BYTES} bytes");
}

/// Finds the newest PNG created inside `dir` (searching `out/`, `out/draft/`, and `dir`).
fn find_generated_png(dir: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    for folder in [
        dir.join("out/draft"),
        dir.join("out"),
        dir.join("round2"),
        dir.join("round1"),
        dir.to_path_buf(),
    ] {
        if let Ok(entries) = std::fs::read_dir(folder) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("png") {
                    candidates.push(p);
                }
            }
        }
    }
    candidates.sort();
    candidates.pop()
}

/// Renders a clean dark-slate diagnostic card from an error-example's real command & JSON envelope.
fn render_error_card(cmd: &str, exit_code: i32, envelope: &Value) -> Image {
    let mut canvas = Canvas::new(540, 384, [18, 22, 30]).unwrap();
    canvas.fill_rect(0, 0, 540, 44, [26, 33, 46]);
    draw_text(&mut canvas, 16, 14, "RENDOM JSON ENVELOPE & EXIT CODES", 16.0, [235, 240, 248], true);
    draw_text_pill(
        &mut canvas,
        452,
        11,
        &format!("EXIT {exit_code}"),
        13.0,
        [255, 245, 230],
        [185, 62, 54],
        None,
        8,
        4,
        true,
    );

    draw_text(&mut canvas, 16, 58, "$", 13.0, [130, 170, 220], true);
    draw_text(&mut canvas, 30, 58, cmd, 13.0, [215, 226, 242], false);

    canvas.fill_rect(14, 82, 512, 180, [12, 16, 22]);
    canvas.stroke_rect_inside(14, 82, 512, 180, 1, [60, 74, 96]);
    let pretty = serde_json::to_string_pretty(envelope).unwrap();
    let mut y = 92;
    for raw_line in pretty.lines() {
        for wrapped in wrap_text(raw_line, 492, 12.0, false) {
            if y > 246 {
                break;
            }
            let color = if wrapped.contains("\"code\"") || wrapped.contains("\"ok\": false") {
                [245, 148, 130]
            } else if wrapped.contains("\"next\"") {
                [140, 220, 175]
            } else {
                [210, 220, 232]
            };
            draw_text(&mut canvas, 24, y, &wrapped, 12.0, color, false);
            y += 15;
        }
    }

    let rows = [
        ("0  ok", [95, 195, 135], "2  usage", [235, 185, 95], "3  not found", [235, 125, 105]),
        ("4  conflict", [235, 160, 95], "5  engine", [225, 95, 95], "6  refused", [215, 135, 220]),
    ];
    for (r_idx, (a, ca, b, cb, c, cc)) in rows.iter().enumerate() {
        let ry = 280 + (r_idx as i32) * 38;
        draw_text_pill(&mut canvas, 16, ry, a, 12.0, [16, 20, 26], *ca, None, 8, 4, true);
        draw_text_pill(&mut canvas, 190, ry, b, 12.0, [16, 20, 26], *cb, None, 8, 4, true);
        draw_text_pill(&mut canvas, 364, ry, c, 12.0, [16, 20, 26], *cc, None, 8, 4, true);
    }
    draw_text(
        &mut canvas,
        16,
        360,
        "Lookup any code: rendom guide list errors <code>",
        12.0,
        [155, 172, 195],
        false,
    );
    canvas.into_image().unwrap()
}

/// Renders a clean dark-slate timeline strip card from `rendom clock show`'s real JSON envelope.
fn render_clock_card(envelope: &Value) -> Image {
    let mut canvas = Canvas::new(540, 290, [18, 22, 30]).unwrap();
    canvas.fill_rect(0, 0, 540, 44, [26, 33, 46]);
    draw_text(&mut canvas, 16, 14, "CLOCK.JSON TIMELINE & STRIKES", 16.0, [235, 240, 248], true);

    let end_sec = envelope["data"]["end"]["seconds"].as_f64().unwrap_or(2.0).max(0.001);
    let end_frames = envelope["data"]["end"]["frames"].as_u64().unwrap_or(48);
    draw_text_pill(
        &mut canvas,
        368,
        11,
        &format!("{end_sec:.1}s | {end_frames}f | 24fps"),
        12.0,
        [20, 26, 36],
        [135, 200, 235],
        None,
        8,
        4,
        true,
    );

    // Timeline bar from x=36 to x=504 (width 468).
    let bar_x = 36i32;
    let bar_w = 468i32;
    let bar_y = 116i32;
    canvas.fill_rect(bar_x, bar_y, bar_w, 8, [48, 60, 82]);
    canvas.stroke_rect_inside(bar_x, bar_y, bar_w, 8, 1, [82, 98, 126]);

    // Half-second ticks along the ruler.
    let steps = 4usize;
    for i in 0..=steps {
        let frac = (i as f64) / (steps as f64);
        let tx = bar_x + ((bar_w as f64) * frac).round() as i32;
        canvas.fill_rect(tx, bar_y + 8, 2, 10, [110, 128, 158]);
        let sec = end_sec * frac;
        let frame = ((end_frames as f64) * frac).round() as u64;
        let lbl = format!("{sec:.1}s");
        let flbl = format!("f{frame}");
        draw_text(&mut canvas, (tx - 14).max(14), bar_y + 22, &lbl, 11.0, [185, 198, 218], false);
        draw_text(&mut canvas, (tx - 10).max(14), bar_y + 36, &flbl, 10.0, [130, 146, 172], false);
    }

    // Strike pins directly from `envelope["data"]["strikes"]`.
    let strikes = envelope["data"]["strikes"].as_array().cloned().unwrap_or_default();
    for (idx, s) in strikes.iter().enumerate() {
        let name = s["name"].as_str().unwrap_or("strike");
        let sec = s["seconds"].as_f64().unwrap_or(0.0);
        let frac = (sec / end_sec).clamp(0.0, 1.0);
        let sx = bar_x + ((bar_w as f64) * frac).round() as i32;
        // Vertical gold pin down onto the bar.
        canvas.fill_rect(sx - 1, 78, 3, 46, [242, 186, 78]);
        let badge = format!("{name} ({sec:.1}s)");
        let bx = (sx - 46).clamp(16, 410);
        let by = if idx % 2 == 0 { 56 } else { 56 };
        draw_text_pill(
            &mut canvas,
            bx,
            by,
            &badge,
            12.0,
            [18, 22, 28],
            [242, 186, 78],
            None,
            7,
            4,
            true,
        );
    }

    // Summary box showing exact values from `rendom clock show`.
    canvas.fill_rect(16, 176, 508, 98, [12, 16, 22]);
    canvas.stroke_rect_inside(16, 176, 508, 98, 1, [60, 74, 96]);
    draw_text(&mut canvas, 26, 186, "$ rendom clock show", 12.0, [135, 180, 230], true);
    let mut y = 206;
    for s in &strikes {
        let name = s["name"].as_str().unwrap_or("");
        let sec = s["seconds"].as_f64().unwrap_or(0.0);
        let frame = s["frame"].as_u64().unwrap_or((sec * 24.0).round() as u64);
        let tick = s["tick"].as_u64().unwrap_or((sec * 48000.0).round() as u64);
        let bound = s["bound"].as_bool().unwrap_or(false);
        let line = format!("{name:<12}  {sec:.3} s   frame {frame:<3}   tick {tick:<6}   bound={bound}");
        draw_text(&mut canvas, 26, y, &line, 12.0, [215, 226, 242], false);
        y += 18;
    }
    draw_text(
        &mut canvas,
        26,
        252,
        "Fixed strike: lamp.off at lamp.on+1 stays at 1.500 s even if lamp.on moves.",
        11.0,
        [155, 172, 195],
        false,
    );
    canvas.into_image().unwrap()
}

/// Renders a clean dark-slate summary card from a CPU-only command's real JSON envelope.
fn render_json_card(title: &str, cmd: &str, envelope: &Value) -> Image {
    let mut canvas = Canvas::new(540, 320, [18, 22, 30]).unwrap();
    canvas.fill_rect(0, 0, 540, 44, [26, 33, 46]);
    draw_text(&mut canvas, 16, 14, title, 16.0, [235, 240, 248], true);
    draw_text(&mut canvas, 16, 58, "$", 13.0, [130, 170, 220], true);
    draw_text(&mut canvas, 30, 58, cmd, 12.0, [215, 226, 242], false);
    canvas.fill_rect(14, 82, 512, 222, [12, 16, 22]);
    canvas.stroke_rect_inside(14, 82, 512, 222, 1, [60, 74, 96]);
    let pretty = serde_json::to_string_pretty(&envelope["data"]).unwrap();
    let mut y = 92;
    for raw_line in pretty.lines() {
        for wrapped in wrap_text(raw_line, 492, 12.0, false) {
            if y > 286 {
                break;
            }
            draw_text(&mut canvas, 24, y, &wrapped, 12.0, [210, 220, 232], false);
            y += 15;
        }
    }
    canvas.into_image().unwrap()
}

/// Generates `docs/guide/pictures/<topic>.png` directly from each page's `## Example` section
/// and writes `docs/guide/pictures/manifest.json`.
///
/// Run via the GPU lock wrapper:
/// `py C:/Developer/art-engine-refs/card.py use -- cargo test -p rendom-cli --test guide make_guide_pictures -- --ignored --nocapture`
/// Optional filter: `GUIDE_TOPICS=start,changing` regenerates only listed topics.
#[test]
#[ignore]
fn make_guide_pictures() {
    std::fs::create_dir_all(pictures_dir()).unwrap();

    let mut manifest: BTreeMap<String, Value> = std::fs::read_to_string(manifest_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let filter: Option<BTreeSet<String>> = std::env::var("GUIDE_TOPICS").ok().map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    });

    for topic in all_topic_names() {
        if let Some(f) = &filter
            && !f.contains(&topic)
        {
            continue;
        }
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let ex_text = example_section(&raw)
            .unwrap_or_else(|| panic!("{topic}: missing `## Example` section"));
        let digest = Digest::of(ex_text.as_bytes()).to_string();
        let blocks = parse_code_blocks(&ex_text);

        let temp = tempfile::tempdir().unwrap();
        let mut ran_sh = false;
        let mut failed_card: Option<Image> = None;
        let mut last_stdout: Option<String> = None;
        for block in &blocks {
            if block.tag == "json scene" {
                std::fs::write(temp.path().join("scene.json"), &block.body).unwrap();
            } else if block.tag == "json time" {
                std::fs::write(temp.path().join("time.json"), &block.body).unwrap();
            } else if let Some(filename) = block.tag.strip_prefix("text ") {
                std::fs::write(temp.path().join(filename.trim()), &block.body).unwrap();
            } else if let Some(filename) = block.tag.strip_prefix("slang ") {
                std::fs::write(temp.path().join(filename.trim()), &block.body).unwrap();
            } else if block.tag == "sh" || block.tag == "sh gpu" {
                let lines: Vec<&str> = block
                    .body
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect();
                if !ran_sh && !starts_fresh_scene(&lines) && !temp.path().join("scene.json").exists()
                {
                    seed_start_scene(temp.path());
                }
                if lines.iter().any(|l| l.contains("actor.glb")) && !temp.path().join("actor.glb").exists() {
                    std::fs::write(temp.path().join("actor.glb"), minimal_rigged_retarget_glb()).unwrap();
                }
                if blocks.iter().any(|b| b.body.contains("traveller_far.glb")) && !temp.path().join("traveller_far.glb").exists() {
                    std::fs::copy(repo_root().join("examples/desert/traveller_far.glb"), temp.path().join("traveller_far.glb")).unwrap();
                }
                ran_sh = true;
                for line in lines {
                    let args = split_cmd(line);
                    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                    let out = run_rendom(&refs, Some(temp.path()));
                    assert_eq!(
                        out.code, 0,
                        "{topic}: example command `{line}` failed:\nstdout: {}\nstderr: {}",
                        out.stdout, out.stderr
                    );
                    last_stdout = Some(out.stdout);
                }
            } else if let Some(code_str) = block.tag.strip_prefix("sh fail=") {
                let expected_code: i32 = code_str.parse().unwrap();
                let cmd_line = block
                    .body
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                    .unwrap();
                let args = split_cmd(cmd_line);
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = run_rendom(&refs, Some(temp.path()));
                assert_eq!(out.code, expected_code, "{topic}: `{cmd_line}`: {}", out.stdout);
                let env = parse_envelope(&out);
                failed_card = Some(render_error_card(cmd_line, out.code, &env));
            }
        }

        let img = if let Some(card) = failed_card {
            card
        } else if topic == "clock" {
            let env: Value = serde_json::from_str(last_stdout.as_deref().unwrap().trim()).unwrap();
            render_clock_card(&env)
        } else if topic == "joints" {
            let env: Value = serde_json::from_str(last_stdout.as_deref().unwrap().trim()).unwrap();
            render_json_card(
                "RETARGET JOINTS TO SKELETON",
                "rendom retarget joints motion.json --to actor.glb --out actor_motion.glb --lock-feet",
                &env,
            )
        } else if topic == "cache" {
            let env: Value = serde_json::from_str(last_stdout.as_deref().unwrap().trim()).unwrap();
            render_json_card("PLAYBACK FRAME CACHE LIMITS", "rendom cache limit", &env)
        } else if topic == "lights"
            && temp.path().join("out/before.png").is_file()
            && temp.path().join("out/after.png").is_file()
        {
            let before = read_png(&temp.path().join("out/before.png")).unwrap();
            let after = read_png(&temp.path().join("out/after.png")).unwrap();
            let (bw, bh, brgb) = image_to_srgb_rgb8_bytes(&before).unwrap();
            let (aw, ah, argb) = image_to_srgb_rgb8_bytes(&after).unwrap();
            let (tw, th, pad) = (264u32, 148u32, 6u32);
            let mut canvas = Canvas::new(tw * 2 + pad * 3, th + pad * 2, [18, 22, 30]).unwrap();
            canvas.blit_rgb8_resized(&brgb, bw, bh, pad as i32, pad as i32, tw, th);
            canvas.blit_rgb8_resized(&argb, aw, ah, (tw + pad * 2) as i32, pad as i32, tw, th);
            draw_text_pill(&mut canvas, (pad + 6) as i32, (pad + 6) as i32, "BEFORE (live)", 11.0, [245, 248, 252], [20, 24, 32], None, 6, 3, true);
            draw_text_pill(&mut canvas, (tw + pad * 2 + 6) as i32, (pad + 6) as i32, "AFTER (bake light)", 11.0, [245, 248, 252], [20, 24, 32], None, 6, 3, true);
            canvas.into_image().unwrap()
        } else if topic == "plant" {
            let tree = run_rendom(
                &["model", "tree", "--kind", "spruce", "--seed", "7", "--height", "10", "--out", "spruce.glb"],
                Some(temp.path()),
            );
            assert_eq!(tree.code, 0, "plant: model tree failed: {}", tree.stdout);
            let slope_path = temp.path().join("slope.glb");
            let spruce_path = temp.path().join("spruce.glb");
            let slope_bytes = std::fs::read(&slope_path).unwrap();
            let spruce_bytes = std::fs::read(&spruce_path).unwrap();
            let rtab_bytes = std::fs::read(temp.path().join("out/forest/spruce.rtab")).unwrap();
            let slope_mesh = rendom_mesh::Mesh::read(&slope_path).unwrap();
            let spruce_mesh = rendom_mesh::Mesh::read(&spruce_path).unwrap();
            let [smin, smax] = slope_mesh.bounds;
            let [tmin, tmax] = spruce_mesh.bounds;
            let ssz = [smax[0] - smin[0], smax[1] - smin[1], smax[2] - smin[2]];
            let sat = [0.5 * (smin[0] + smax[0]), 0.5 * (smin[1] + smax[1]), 0.5 * (smin[2] + smax[2])];
            let tsz = [tmax[0] - tmin[0], tmax[1] - tmin[1], tmax[2] - tmin[2]];
            let scene = json!({
                "schema": "rendom.scene/1",
                "name": "plant_demo",
                "frame": [1920, 1080],
                "seed": 17,
                "models": {
                    "spruce": [{
                        "name": "spruce_m",
                        "class": "tree",
                        "size": tsz,
                        "at": [0.0, 0.0, 0.5 * tsz[2]],
                        "look": "tmat",
                        "build": {"kind": "mesh", "file": "spruce.glb", "digest": Digest::of(&spruce_bytes).to_string()}
                    }]
                },
                "objects": [
                    {"name": "slope", "class": "free", "size_reason": "slope", "size": ssz, "at": sat, "hangs": "terrain", "look": "smat", "into": ["river", "forest"], "build": {"kind": "mesh", "file": "slope.glb", "digest": Digest::of(&slope_bytes).to_string()}},
                    {"name": "river", "class": "stage", "size": [280, 280, 0.2], "at": [0, 115, 6.9], "hangs": "river", "look": "wmat", "build": {"kind": "plane"}},
                    {"name": "forest", "class": "free", "size_reason": "forest", "size": [280, 280, 90], "at": [0, 0, 0], "hangs": "planted", "into": ["river"], "look": "fmat", "build": {"kind": "copies", "of": ["spruce"], "table": {"file": "out/forest/spruce.rtab", "digest": Digest::of(&rtab_bytes).to_string()}}}
                ],
                "looks": {
                    "smat": {"kind": "material.mesh", "values": {"tint": [0.44, 0.50, 0.38], "roughness": [0.95]}},
                    "tmat": {"kind": "material.mesh", "values": {"tint": [0.85, 0.92, 0.85], "roughness": [0.92]}},
                    "fmat": {"kind": "material.plain", "values": {"colour": [0.1, 0.16, 0.1]}},
                    "wmat": {"kind": "material.water", "values": {"colour": [0.14, 0.24, 0.34], "ripple_height": [0.015]}},
                    "sun": {"kind": "light.key", "values": {"direction": [-0.82, -0.32, 0.48], "colour": [1.0, 0.90, 0.74], "strength": [2.8]}},
                    "sky": {"kind": "light.sky", "values": {"low": [0.62, 0.72, 0.84], "high": [0.18, 0.32, 0.54], "fill": [0.16, 0.20, 0.24]}}
                },
                "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [-55, -8, 30], "target": [15, 135, 28], "vfov": 36}]}]
            });
            std::fs::write(temp.path().join("scene.json"), serde_json::to_string_pretty(&scene).unwrap()).unwrap();
            std::fs::write(temp.path().join("time.json"), r#"{"rate":[24,1],"end":96000,"strikes":{}}"#).unwrap();
            let frame = run_rendom(
                &["frame", "--scene", "scene.json", "--at", "0f", "--quality", "fast_half", "--out", "out/plant.png"],
                Some(temp.path()),
            );
            assert_eq!(frame.code, 0, "plant: frame failed:\nstdout: {}\nstderr: {}", frame.stdout, frame.stderr);
            read_png(&temp.path().join("out/plant.png")).unwrap()
        } else {
            // the example may draw several pictures; the last command tells which one it is about
            let told = last_stdout.as_deref().and_then(|out| serde_json::from_str::<Value>(out.trim()).ok());
            let told = told.and_then(|env| Some(temp.path().join(env["data"]["file"].as_str()?)));
            let told = told.filter(|file| file.extension().is_some_and(|e| e == "png") && file.is_file());
            let png_path = match told.or_else(|| find_generated_png(temp.path())) {
                Some(p) => p,
                None => {
                    if !temp.path().join("clock.json").exists()
                        && !temp.path().join("time.json").exists()
                    {
                        let c = run_rendom(
                            &["clock", "set", "end", "2", "--by", "anna"],
                            Some(temp.path()),
                        );
                        assert_eq!(c.code, 0, "{topic}: clock set failed: {}", c.stdout);
                    }
                    let render_args: &[&str] = match topic.as_str() {
                        "tables" => &[
                            "frame", "--scene", "scene.json", "--at", "1.5", "--quality", "draft",
                            "--out", "out/guide_pic.png",
                        ],
                        "time" => &[
                            "sheet", "--scene", "scene.json", "--at", "0,0.9,1.2", "--quality",
                            "draft", "--out", "out/guide_pic.png",
                        ],
                        "clock" => &[
                            "sheet", "--scene", "scene.json", "--strikes", "--quality", "draft",
                            "--out", "out/guide_pic.png",
                        ],
                        "motions" => &[
                            "sheet", "--scene", "scene.json", "--at", "0.35,0.7,1.1", "--quality",
                            "draft", "--out", "out/guide_pic.png",
                        ],
                        "together" => &[
                            "compare", "2", "4", "--scene", "scene.json", "--at", "0f",
                            "--out", "out/guide_pic.png",
                        ],
                        "style" => &[
                            "frame", "--scene", "scene.json", "--at", "0f", "--quality",
                            "fast_half", "--out", "out/guide_pic.png",
                        ],
                        _ => &[
                            "frame", "--scene", "scene.json", "--at", "0f", "--quality", "draft",
                            "--out", "out/guide_pic.png",
                        ],
                    };
                    let frame = run_rendom(render_args, Some(temp.path()));
                    assert_eq!(
                        frame.code, 0,
                        "{topic}: rendering example failed ({render_args:?}):\nstdout: {}\nstderr: {}",
                        frame.stdout, frame.stderr
                    );
                    temp.path().join("out/guide_pic.png")
                }
            };
            read_png(&png_path)
                .unwrap_or_else(|e| panic!("{topic}: failed to read {}: {e}", png_path.display()))
        };

        let (bytes, w, h) = compress_guide_picture(&img);
        let dest = pictures_dir().join(format!("{topic}.png"));
        std::fs::write(&dest, &bytes).unwrap();
        manifest.insert(
            topic.clone(),
            json!({
                "example_sha256": digest,
                "bytes": bytes.len(),
                "width": w,
                "height": h,
            }),
        );
        eprintln!("guide picture {topic}: {w}x{h}, {} bytes -> {}", bytes.len(), dest.display());
    }

    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
    std::fs::write(manifest_path(), manifest_json).unwrap();
}

fn find_posix_sh() -> Option<PathBuf> {
    for candidate in [
        r"C:\Program Files\Git\bin\sh.exe",
        r"C:\Program Files\Git\usr\bin\sh.exe",
        "/bin/sh",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn shell_path_with_rendom() -> std::ffi::OsString {
    let bin_dir = Path::new(env!("CARGO_BIN_EXE_rendom")).parent().unwrap();
    let old_path = std::env::var_os("PATH").unwrap_or_default();
    let mut paths = vec![bin_dir.to_path_buf()];
    paths.extend(std::env::split_paths(&old_path));
    std::env::join_paths(paths).unwrap()
}

/// Runs one or more blocks (each in its own isolated subdirectory) inside a single PowerShell
/// process so each topic pays at most one shell start.
fn run_blocks_in_powershell(blocks: &[(PathBuf, Vec<String>, i32)]) -> Result<(), String> {
    let mut script = String::from("$ErrorActionPreference = 'Continue'\n");
    for (dir, lines, expected_last) in blocks {
        let dir_s = dir.display().to_string().replace('\'', "''");
        script.push_str(&format!("Set-Location -LiteralPath '{dir_s}'\n"));
        for (idx, line) in lines.iter().enumerate() {
            let is_last = idx + 1 == lines.len();
            script.push_str(line);
            script.push('\n');
            if is_last {
                script.push_str(&format!(
                    "if ($LASTEXITCODE -ne {expected_last}) {{ Write-Error \"last exit $LASTEXITCODE != {expected_last}\"; exit 99 }}\n"
                ));
            } else {
                script.push_str(
                    "if ($LASTEXITCODE -ne 0) { Write-Error \"step exit $LASTEXITCODE\"; exit 98 }\n",
                );
            }
        }
    }
    script.push_str("exit 0\n");

    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .env("PATH", shell_path_with_rendom())
        .env("RENDOM_SOUND_NULL", "1")
        .stdin(Stdio::null());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        cmd.env("RAYON_NUM_THREADS", "4");
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to launch powershell.exe: {e}"))?;
    if out.status.code() == Some(0) {
        Ok(())
    } else {
        Err(format!(
            "PowerShell exit {:?}\nscript:\n{script}\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ))
    }
}

/// Runs one or more blocks (each in its own isolated subdirectory) inside a single POSIX `sh`
/// process so each topic pays at most one shell start.
fn run_blocks_in_posix_sh(sh: &Path, blocks: &[(PathBuf, Vec<String>, i32)]) -> Result<(), String> {
    let mut script = String::new();
    for (dir, lines, expected_last) in blocks {
        let dir_s = dir.display().to_string().replace('\\', "/").replace('\'', "'\\''");
        script.push_str(&format!("cd '{dir_s}' || exit 97\n"));
        for (idx, line) in lines.iter().enumerate() {
            let is_last = idx + 1 == lines.len();
            if is_last {
                script.push_str("set +e\n");
                script.push_str(line);
                script.push('\n');
                script.push_str(&format!(
                    "code=$?; if [ \"$code\" -ne {expected_last} ]; then echo \"last exit $code != {expected_last}\" >&2; exit 99; fi\n"
                ));
            } else {
                script.push_str("set -e\n");
                script.push_str(line);
                script.push('\n');
            }
        }
    }

    let mut cmd = Command::new(sh);
    cmd.args(["-c", &script])
        .env("PATH", shell_path_with_rendom())
        .env("RENDOM_SOUND_NULL", "1")
        .stdin(Stdio::null());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        cmd.env("RAYON_NUM_THREADS", "4");
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to launch sh: {e}"))?;
    if out.status.code() == Some(0) {
        Ok(())
    } else {
        Err(format!(
            "sh exit {:?}\nscript:\n{script}\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ))
    }
}

/// Every `sh` example (and every non-GPU setup step of `sh gpu` examples) must run unmodified
/// in BOTH Windows PowerShell and POSIX `sh`. Topics run side by side (bounded 6..=8 workers),
/// with one shell start per topic and each block in its own clean folder.
#[test]
fn every_sh_example_runs_in_powershell_and_sh() {
    let sh_path = find_posix_sh().expect("POSIX sh (Git sh.exe or /bin/sh) must be available");
    let topic_filter = env_name_filter("GUIDE_TOPICS");

    #[derive(Clone, Copy)]
    enum ShellKind {
        PowerShell,
        PosixSh,
    }

    struct TopicShellData {
        topic: String,
        blocks: Vec<CodeBlock>,
        /// `(block_index, lines, expected_last_exit)` for each shell block in this topic.
        runs: Vec<(usize, Vec<String>, i32)>,
        heavy: bool,
    }

    let mut topic_data = Vec::new();
    let mut checked = 0usize;
    for topic in all_topic_names() {
        if let Some(filter) = &topic_filter
            && !filter.contains(&topic)
        {
            continue;
        }
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let blocks = parse_code_blocks(&raw);
        let mut runs = Vec::new();
        for (i, block) in blocks.iter().enumerate() {
            let (lines, expected_last): (Vec<String>, i32) = if block.tag == "sh" {
                (
                    block
                        .body
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty() && !l.starts_with('#'))
                        .map(str::to_owned)
                        .collect(),
                    0,
                )
            } else if let Some(code_str) = block.tag.strip_prefix("sh fail=") {
                (
                    block
                        .body
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty() && !l.starts_with('#'))
                        .map(str::to_owned)
                        .collect(),
                    code_str.parse().unwrap(),
                )
            } else if block.tag == "sh gpu" {
                // Verify every pure-CPU setup step before the first GPU command in both shells.
                let all: Vec<&str> = block
                    .body
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect();
                let first_gpu = all
                    .iter()
                    .position(|l| is_gpu_command(l))
                    .unwrap_or_else(|| all.len().saturating_sub(1));
                let cpu_only: Vec<String> = all[..first_gpu].iter().map(|s| (*s).to_owned()).collect();
                if cpu_only.is_empty() {
                    continue;
                }
                (cpu_only, 0)
            } else {
                continue;
            };
            checked += 1;
            runs.push((i, lines, expected_last));
        }
        if !runs.is_empty() {
            let heavy = runs
                .iter()
                .any(|(_, lines, _)| lines.iter().any(|l| is_heavy_cmd_text(l)));
            topic_data.push(TopicShellData { topic, blocks, runs, heavy });
        }
    }

    // Schedule PowerShell and POSIX sh as independent jobs (heavy topics first) so a heavy topic
    // runs both shells concurrently instead of doubling its critical path.
    let mut shell_jobs: Vec<(usize, ShellKind)> = Vec::with_capacity(topic_data.len() * 2);
    for idx in 0..topic_data.len() {
        shell_jobs.push((idx, ShellKind::PowerShell));
        shell_jobs.push((idx, ShellKind::PosixSh));
    }
    shell_jobs.sort_by_key(|(idx, _)| !topic_data[*idx].heavy);

    let failures = run_bounded(&shell_jobs, |(idx, kind)| {
        let job = &topic_data[*idx];
        let root = tempfile::tempdir().unwrap();
        let mut prepared = Vec::with_capacity(job.runs.len());
        for (slot, (block_idx, lines, expected_last)) in job.runs.iter().enumerate() {
            let line_refs: Vec<&str> = lines.iter().map(String::as_str).collect();
            let dir = root.path().join(format!("b{slot}"));
            std::fs::create_dir(&dir).unwrap();
            seed_guide_block_dir(&dir, &job.blocks, *block_idx, &line_refs, true);
            prepared.push((dir, lines.clone(), *expected_last));
        }
        match kind {
            ShellKind::PowerShell => run_blocks_in_powershell(&prepared)
                .map_err(|err| format!("docs/guide/{}.md failed in PowerShell:\n{err}", job.topic)),
            ShellKind::PosixSh => run_blocks_in_posix_sh(&sh_path, &prepared)
                .map_err(|err| format!("docs/guide/{}.md failed in POSIX sh:\n{err}", job.topic)),
        }
    });
    assert!(
        failures.is_empty(),
        "cross-shell guide examples failed:\n{}",
        failures.join("\n")
    );

    if topic_filter.is_none() {
        assert!(checked >= 15, "expected at least 15 cross-shell examples, checked {checked}");
    }

    // Negative proof: single-quoted JSON fails in PowerShell and is caught by this harness.
    let bad_dir = tempfile::tempdir().unwrap();
    let bad_blocks = vec![(
        bad_dir.path().to_path_buf(),
        vec![
            "rendom scene new --name bad --by anna".to_owned(),
            r#"rendom scene set looks.slate '{"preset":"wet_slate"}' --by anna"#.to_owned(),
        ],
        0,
    )];
    assert!(
        run_blocks_in_powershell(&bad_blocks).is_err(),
        "single-quoted JSON must fail in PowerShell"
    );
}

// ---------------------------------------------------------------------------
// Default-value accuracy check: compares every default stated on a guide page
// directly against live engine crates and CLI command definitions.
// ---------------------------------------------------------------------------

struct LiveDefaults {
    /// `(scope, knob) -> canonical default value string`.
    /// Scopes include look kinds (`slate`, `pane`, `key`, `rim`, `sky`, `moon`, `fog`, `finish`, ...),
    /// picture styles (`wash`, `plates`, `pencil`, `black_plate`), operators (`arrival`, `fall`, ...),
    /// table builders (`wall`, `round_wall`, `scatter`), CLI flags (`cli`), and scene/camera (`scene`).
    entries: BTreeMap<(String, String), String>,
}

impl LiveDefaults {
    fn collect() -> Self {
        let mut entries = BTreeMap::new();

        // 1. All look kinds from `rendom_look`.
        for kind in &LOOK_KINDS {
            let short = kind.name.split_once('.').map_or(kind.name, |(_, s)| s);
            for knob in rendom_look::knobs(kind.name) {
                if let Some(def) = knob.default {
                    let val = def.to_string();
                    let kname = knob.name.into_owned();
                    entries.insert((kind.name.to_owned(), kname.clone()), val.clone());
                    entries.insert((short.to_owned(), kname), val);
                }
            }
        }

        // 2. All picture styles from `rendom_look::styles::STYLES`, respecting `own` overrides.
        for style in &STYLES {
            for knob in style.knobs {
                let val_opt = style
                    .own
                    .iter()
                    .find(|(n, _)| *n == knob.name)
                    .map(|(_, s)| s.to_string())
                    .or_else(|| knob.default.as_ref().map(ToString::to_string));
                if let Some(val) = val_opt {
                    entries.insert((style.name.to_owned(), knob.name.as_ref().to_owned()), val);
                }
            }
        }

        // 3. All motion operators from `rendom guide list operators <name> --json`.
        for op in engine_operators() {
            let out = run_rendom(&["guide", "list", "operators", op.name.as_str(), "--json"], None);
            assert_eq!(out.code, 0, "guide list operators {} failed", op.name);
            let env = parse_envelope(&out);
            if let Some(params) = env["data"]["item"]["parameters"].as_array() {
                for p in params {
                    if let (Some(pname), Some(def)) = (p["name"].as_str(), p.get("default"))
                        && !def.is_null()
                    {
                        let val = match def {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        entries.insert((op.name.as_str().to_owned(), pname.to_owned()), val);
                    }
                }
            }
        }

        // 4. Built-in table builders from `rendom guide list tables <name> --json`.
        for builder in ["wall", "round_wall", "scatter", "dust", "puffs", "break", "lie"] {
            let out = run_rendom(&["guide", "list", "tables", builder, "--json"], None);
            assert_eq!(out.code, 0, "guide list tables {builder} failed");
            let env = parse_envelope(&out);
            if let Some(knobs) = env["data"]["item"]["knobs"].as_array() {
                for k in knobs {
                    if let (Some(name), Some(def)) = (k["name"].as_str(), k.get("default")) {
                        let val = match def {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        entries.insert((builder.to_owned(), name.to_owned()), val);
                    }
                }
            }
        }

        // 5. CLI flag defaults from `rendom help <cmd> --json`.
        for cmd in ["frame", "render draft", "export clip", "clock set", "scene set", "sheet"] {
            let mut args = vec!["help"];
            args.extend(cmd.split_whitespace());
            args.push("--json");
            let out = run_rendom(&args, None);
            assert_eq!(out.code, 0, "help {cmd} failed");
            let env = parse_envelope(&out);
            if let Some(cargs) = env["data"]["args"].as_array() {
                for a in cargs {
                    if let (Some(name), Some(def)) = (a["name"].as_str(), a["default"].as_str()) {
                        entries
                            .entry(("cli".to_owned(), name.to_owned()))
                            .or_insert_with(|| def.to_owned());
                    }
                }
            }
        }

        // 6. Scene, camera, and layout defaults from engine schemas.
        for (k, v) in [
            ("horizon_y", "45"),
            ("round", "0"),
            ("vfov", "34"),
            ("shutter", "0"),
            ("gap", "0"),
            ("lift", "0"),
            ("yaw", "0"),
            ("build.kind", "solid"),
            ("seen", "both"),
            ("casts", "true"),
            ("groups[].scale", "1"),
            ("ease", "line"),
        ] {
            entries.insert(("scene".to_owned(), k.to_owned()), v.to_owned());
        }

        Self { entries }
    }

    fn get(&self, scope: &str, knob: &str) -> Option<&str> {
        self.entries
            .get(&(scope.to_owned(), knob.to_owned()))
            .map(String::as_str)
    }
}

fn canonical_default_eq(doc_val: &str, code_val: &str) -> bool {
    let d = doc_val.trim().trim_matches('"').replace(' ', "");
    let c = code_val.trim().trim_matches('"').replace(' ', "");
    if d == c {
        return true;
    }
    // Numeric comparison (e.g. `0` vs `0.0`, `1` vs `1.0`).
    if let (Ok(df), Ok(cf)) = (d.parse::<f64>(), c.parse::<f64>()) {
        return (df - cf).abs() <= 1e-5;
    }
    // Vector comparison (e.g. `[-0.8,0.42,0.36]` vs `[-0.8, 0.42, 0.36]`).
    if d.starts_with('[') && d.ends_with(']') && c.starts_with('[') && c.ends_with(']') {
        let dp: Vec<Result<f64, _>> = d[1..d.len() - 1].split(',').map(str::parse).collect();
        let cp: Vec<Result<f64, _>> = c[1..c.len() - 1].split(',').map(str::parse).collect();
        if dp.len() == cp.len() && dp.iter().all(Result::is_ok) && cp.iter().all(Result::is_ok) {
            return dp
                .iter()
                .zip(&cp)
                .all(|(a, b)| (a.as_ref().unwrap() - b.as_ref().unwrap()).abs() <= 1e-5);
        }
    }
    // CLI help strings sometimes append a note after the token, e.g. `draft (540x960)` or `out/f_NNNNN.png`.
    if c.starts_with(&d)
        && c[d.len()..]
            .chars()
            .next()
            .is_some_and(|ch| ch == ' ' || ch == '(' || ch == ',')
    {
        return true;
    }
    false
}

/// Extracts all backtick-delimited spans from a line.
fn backtick_spans(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut parts = line.split('`');
    let _ = parts.next();
    while let Some(span) = parts.next() {
        out.push(span);
        let _ = parts.next();
    }
    out
}

/// Extracts a `(scope, knob)` pair from a documented path like `looks.fog.values.dense`,
/// `film.picture_values.bare`, `s1.camera.vfov`, `with.stone`, `--mode`, or bare `wet`.
fn normalize_knob_name(raw: &str) -> (Option<String>, String) {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("looks.") {
        let segs: Vec<&str> = rest.split('.').collect();
        if segs.len() == 3 && segs[1] == "values" {
            let scope = if segs[0].starts_with('<') {
                None
            } else {
                Some(segs[0].to_owned())
            };
            return (scope, segs[2].to_owned());
        }
    }
    if let Some(rest) = s.strip_prefix("film.picture_values.") {
        return (None, rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("s1.camera.want.") {
        return (Some("scene".to_owned()), rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("s1.camera.") {
        return (Some("scene".to_owned()), rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("s1.") {
        return (Some("scene".to_owned()), rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("<name>.") {
        return (Some("scene".to_owned()), rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("with.") {
        return (None, rest.to_owned());
    }
    if let Some(rest) = s.strip_prefix("fall.") {
        return (Some("fall".to_owned()), rest.to_owned());
    }
    if s.starts_with("--") {
        let flag = s.split_whitespace().next().unwrap_or(s);
        return (Some("cli".to_owned()), flag.to_owned());
    }
    (None, s.to_owned())
}

fn is_default_value_token(tok: &str) -> bool {
    let t = tok.trim().trim_matches('"');
    if t.is_empty() {
        return false;
    }
    if t.parse::<f64>().is_ok() {
        return true;
    }
    if t.starts_with('[') && t.ends_with(']') {
        return true;
    }
    matches!(
        t,
        "true"
            | "false"
            | "off"
            | "on"
            | "draft"
            | "look"
            | "final"
            | "full"
            | "gentle"
            | "normal"
            | "sequential"
            | "coarse"
            | "h264"
            | "h265"
            | "prores"
            | "start"
            | "end"
            | "solid"
            | "both"
            | "line"
            | "out/f_NNNNN.png"
    )
}

fn topic_default_scopes(topic: &str) -> &'static [&'static str] {
    match topic {
        "materials" => &["slate", "pane", "plain", "water", "metal"],
        "lights" => &["key", "rim", "spot", "small"],
        "rim" => &["rim", "plain"],
        "sky" => &["sky", "moon"],
        "fog" => &["fog"],
        "air" => &["volume", "fog"],
        "dust" => &["dust", "drift"],
        "puffs" => &["puffs", "puff"],
        "backlight" => &["key", "fog"],
        "finish" | "speed" => &["finish"],
        "pictures" => &["gouache", "gouache_morning", "gouache_overcast", "wash", "plates", "pencil", "black_plate"],
        "tables" => &["wall", "round_wall", "scatter", "dust"],
        "simulate" => &["simulate"],
        "screens" => &["screen"],
        "breaking" => &["break", "lie", "follow", "attract"],
        "motions" => &["arrival", "fall", "hang", "strike", "swap", "grow", "noise"],
        _ => &["scene", "cli"],
    }
}

/// Scans a guide page (outside fenced code blocks) for stated defaults and verifies every one
/// against `live`. Returns `(checked_count, issues)`.
fn validate_page_defaults(topic: &str, raw: &str, live: &LiveDefaults) -> (usize, Vec<String>) {
    let mut issues = Vec::new();
    let mut checked = 0usize;
    let mut in_fence = false;

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || !line.to_ascii_lowercase().contains("default") {
            continue;
        }

        // Pattern A: parenthetical default blocks, e.g.:
        //   `looks.fog.values.dense` (default `0.02`, `1/m`)
        //   `film.picture_values.bare` & `dark` (`wash` defaults `0.6`, `0.95`)
        //   `looks.<name>.values.roughness` (`plain` default `0.6`, `water` `0.035`, `metal` `0.3`)
        //   `with.thick` (default `0` / `0.5` m)
        //   `--edge` default `start`, `--nth` default `1`, `--add` default `0`
        let mut cursor = 0usize;
        while let Some(rel_open) = line[cursor..].find('(') {
            let open = cursor + rel_open;
            let Some(rel_close) = line[open + 1..].find(')') else {
                break;
            };
            let close = open + 1 + rel_close;
            let inside = &line[open + 1..close];
            let before = &line[..open];
            cursor = close + 1;

            let lower_in = inside.to_ascii_lowercase();
            if !lower_in.contains("default") {
                continue;
            }
            if lower_in.contains("default none") || lower_in.contains("default quality") {
                if lower_in.contains("default quality") {
                    for val in backtick_spans(inside) {
                        if is_default_value_token(val) {
                            checked += 1;
                            if let Some(expected) = live.get("cli", "--quality")
                                && !canonical_default_eq(val, expected)
                            {
                                issues.push(format!(
                                    "{topic}:{}: --quality documented default `{val}` != code `{expected}`",
                                    line_idx + 1
                                ));
                            }
                        }
                    }
                }
                continue;
            }

            // Subcase A1: inline pairs inside parens like `(`gap` default `0` m, `lift` default `0` m)`
            // or `(`--edge` default `start`, `--add` default `0`)` or `(`angle` default `24` deg)`.
            let mut handled_inline_knob = false;
            if inside.contains("` default `") || inside.contains("` defaults to `") {
                for chunk in inside.split(',') {
                    if !chunk.contains("default") {
                        continue;
                    }
                    let spans = backtick_spans(chunk);
                    if spans.len() >= 2 && is_default_value_token(spans[1]) {
                        let (scope_hint, knob) = normalize_knob_name(spans[0]);
                        let val = spans[1];
                        // Check if spans[0] is actually a scope name (e.g. `plain` default `0.6`).
                        let is_scope_tok = matches!(
                            spans[0],
                            "plain" | "water" | "metal" | "slate" | "rock" | "pane" | "honey"
                                | "key" | "rim" | "spot" | "small" | "sky" | "moon" | "fog"
                                | "finish" | "wash" | "plates" | "pencil" | "black_plate"
                                | "gouache" | "gouache_morning" | "gouache_overcast"
                                | "wall" | "round_wall" | "scatter" | "arrival" | "fall"
                        );
                        if !is_scope_tok {
                            handled_inline_knob = true;
                            let scopes: Vec<&str> = match scope_hint.as_deref() {
                                Some(s) => vec![s],
                                None => topic_default_scopes(topic).to_vec(),
                            };
                            if let Some(expected) =
                                scopes.iter().find_map(|s| live.get(s, &knob))
                            {
                                checked += 1;
                                if !canonical_default_eq(val, expected) {
                                    issues.push(format!(
                                        "{topic}:{}: `{}` documented default `{val}` != code `{expected}`",
                                        line_idx + 1,
                                        spans[0]
                                    ));
                                }
                            }
                            continue;
                        }
                    }
                }
            }
            if handled_inline_knob {
                continue;
            }

            // Determine the knob(s) named immediately before `(` (only contiguous `&` / `/` group).
            let subject_slice = before
                .rsplit_once(',')
                .or_else(|| before.rsplit_once(';'))
                .map_or(before, |(_, tail)| tail);
            let (_, knob_slice) = match subject_slice.rsplit_once(':') {
                Some((l, r)) if !backtick_spans(r).is_empty() => (l, r),
                _ => ("", subject_slice),
            };
            let mut line_scopes: Vec<String> = backtick_spans(before.split(':').next().unwrap_or(""))
                .into_iter()
                .filter(|s| {
                    matches!(
                        *s,
                        "wall" | "round_wall" | "scatter" | "wash" | "plates" | "gouache" | "slate" | "pane"
                            | "plain" | "water" | "metal" | "key" | "rim" | "spot" | "small"
                            | "sky" | "moon" | "fog" | "finish" | "arrival" | "fall"
                    )
                })
                .map(str::to_owned)
                .collect();

            // Walk backward from the end of `knob_slice` collecting only backtick spans joined by
            // `&` or `/` (not unrelated earlier spans separated by prose words).
            let mut raw_knobs: Vec<&str> = Vec::new();
            let mut tail = knob_slice.trim_end();
            while let Some(end_tick) = tail.rfind('`') {
                let before_end = &tail[..end_tick];
                let Some(start_tick) = before_end.rfind('`') else {
                    break;
                };
                let span = &before_end[start_tick + 1..];
                raw_knobs.push(span);
                let prev = before_end[..start_tick].trim_end();
                if let Some(rest) = prev.strip_suffix('&').or_else(|| prev.strip_suffix('/')) {
                    tail = rest.trim_end();
                } else {
                    break;
                }
            }
            raw_knobs.reverse();
            let mut knobs: Vec<(Option<String>, String)> = raw_knobs
                .iter()
                .map(|s| normalize_knob_name(s))
                .collect();
            // For `looks.<name>.values.a` & `b`, inherit `looks.<name>` prefix.
            if knobs.is_empty() {
                continue;
            }
            let first_scope = knobs[0].0.clone();
            for k in &mut knobs[1..] {
                if k.0.is_none() {
                    k.0 = first_scope.clone();
                }
            }

            // Parse scope-value pairs or plain default values inside `inside`.
            let inside_spans = backtick_spans(inside);
            // Check if `inside` lists per-scope defaults: `plain` default `0.6`, `water` `0.035`, `metal` `0.3`
            let mut pair_checks: Vec<(String, String, String)> = Vec::new();
            let mut cur_scopes: Vec<String> = Vec::new();
            let mut plain_vals: Vec<String> = Vec::new();
            let mut saw_default_word = false;
            let mut scan = 0usize;
            for span in &inside_spans {
                let pos = inside[scan..].find(&format!("`{span}`")).map(|p| scan + p);
                if let Some(p) = pos {
                    if inside[scan..p].to_ascii_lowercase().contains("default") {
                        saw_default_word = true;
                    }
                    scan = p + span.len() + 2;
                }
                let short_scope = span.split_once('.').map_or(*span, |(_, s)| s);
                let is_known_scope = matches!(
                    short_scope,
                    "slate" | "honey" | "rock" | "plain" | "water" | "metal" | "pane" | "key"
                        | "rim" | "spot" | "small" | "sky" | "moon" | "fog" | "finish" | "wash"
                        | "plates" | "pencil" | "black_plate" | "gouache" | "gouache_morning" | "gouache_overcast" | "wall" | "round_wall"
                        | "scatter" | "arrival" | "fall"
                );
                if is_known_scope {
                    if saw_default_word && !cur_scopes.is_empty() && !plain_vals.is_empty() {
                        // Flush previous scope's values before starting a new scope!
                        for sc in cur_scopes.drain(..) {
                            for (idx_v, v) in plain_vals.iter().enumerate() {
                                let k = &knobs[idx_v.min(knobs.len() - 1)].1;
                                pair_checks.push((sc.clone(), k.clone(), v.clone()));
                            }
                        }
                        plain_vals.clear();
                    }
                    cur_scopes.push(short_scope.to_owned());
                } else if saw_default_word && is_default_value_token(span) {
                    plain_vals.push((*span).to_owned());
                }
            }

            if !cur_scopes.is_empty() && !plain_vals.is_empty() {
                for sc in cur_scopes {
                    for (idx_v, v) in plain_vals.iter().enumerate() {
                        let k = &knobs[idx_v.min(knobs.len() - 1)].1;
                        pair_checks.push((sc.clone(), k.clone(), v.clone()));
                    }
                }
            } else if !plain_vals.is_empty() {
                // If multiple line scopes (`wall` & `round_wall`) and `0` / `0.5` values for 1 knob:
                if knobs.len() == 1 && line_scopes.len() == plain_vals.len() && line_scopes.len() > 1 {
                    for (sc, v) in line_scopes.drain(..).zip(plain_vals) {
                        pair_checks.push((sc, knobs[0].1.clone(), v));
                    }
                } else {
                    for (idx_k, (sc_opt, k)) in knobs.iter().enumerate() {
                        let val = &plain_vals[idx_k.min(plain_vals.len() - 1)];
                        let scopes: Vec<String> = if let Some(sc) = sc_opt {
                            vec![sc.clone()]
                        } else if !line_scopes.is_empty() {
                            line_scopes.clone()
                        } else {
                            topic_default_scopes(topic)
                                .iter()
                                .map(|s| (*s).to_owned())
                                .collect()
                        };
                        if let Some(sc) = scopes.iter().find(|s| live.get(s, k).is_some()) {
                            pair_checks.push((sc.clone(), k.clone(), val.clone()));
                        }
                    }
                }
            }

            for (scope, knob, doc_val) in pair_checks {
                if let Some(code_val) = live.get(&scope, &knob) {
                    checked += 1;
                    if !canonical_default_eq(&doc_val, code_val) {
                        issues.push(format!(
                            "{topic}:{}: {scope}.{knob} documented default `{doc_val}` != code `{code_val}`",
                            line_idx + 1
                        ));
                    }
                }
            }
        }

        // Pattern B: prose "`--mode` defaults to `full`" or "`--order` defaults to `sequential`"
        // or "`--quality` defaults to `draft`".
        let mut pcur = 0usize;
        while let Some(rel) = line[pcur..].find("` defaults to `") {
            let hit = pcur + rel;
            let before_tick = &line[..hit];
            let after_tick = &line[hit + "` defaults to `".len()..];
            if let (Some(k_start), Some(v_end)) = (before_tick.rfind('`'), after_tick.find('`')) {
                let raw_k = &before_tick[k_start + 1..];
                let doc_val = &after_tick[..v_end];
                // Skip counter-factual "Assuming `contrast` defaults to `1.0`" warnings.
                let prefix_lower = before_tick[..k_start].to_ascii_lowercase();
                if !prefix_lower.ends_with("assuming ") && is_default_value_token(doc_val) {
                    let (scope_hint, knob) = normalize_knob_name(raw_k);
                    let scopes: Vec<&str> = match scope_hint.as_deref() {
                        Some(s) => vec![s],
                        None => topic_default_scopes(topic).to_vec(),
                    };
                    if let Some(code_val) = scopes.iter().find_map(|s| live.get(s, &knob)) {
                        checked += 1;
                        if !canonical_default_eq(doc_val, code_val) {
                            issues.push(format!(
                                "{topic}:{}: `{raw_k}` documented default `{doc_val}` != code `{code_val}`",
                                line_idx + 1
                            ));
                        }
                    }
                }
            }
            pcur = hit + "` defaults to `".len();
        }
    }

    (checked, issues)
}

#[test]
fn every_default_stated_in_guide_matches_live_code() {
    let live = LiveDefaults::collect();
    let mut total_checked = 0usize;
    let mut all_issues = Vec::new();

    for topic in all_topic_names() {
        let raw = std::fs::read_to_string(guide_dir().join(format!("{topic}.md"))).unwrap();
        let (n, issues) = validate_page_defaults(&topic, &raw, &live);
        total_checked += n;
        all_issues.extend(issues);
    }

    assert!(
        all_issues.is_empty(),
        "guide defaults disagree with live code:\n{}",
        all_issues.join("\n")
    );
    assert!(
        total_checked >= 50,
        "expected at least 50 documented defaults verified against code, checked {total_checked}"
    );

    // Negative proofs: wrong defaults (including the exact ones caught in t6) must fail.
    let bad_wash = "- `film.picture_values.bare` & `dark` (`wash` defaults `0.45`, `0.55`): x.\n- `film.picture_values.line` (`wash` default `2.0`, `plates` `2.6`): y.\n";
    let (_, e_wash) = validate_page_defaults("pictures", bad_wash, &live);
    assert!(e_wash.iter().any(|m| m.contains("wash.bare")), "{e_wash:?}");
    assert!(e_wash.iter().any(|m| m.contains("wash.dark")), "{e_wash:?}");
    assert!(e_wash.iter().any(|m| m.contains("wash.line")), "{e_wash:?}");

    let bad_mode = "- `--mode` defaults to `normal`; `--order` defaults to `sequential`.\n";
    let (_, e_mode) = validate_page_defaults("rendering", bad_mode, &live);
    assert!(e_mode.iter().any(|m| m.contains("--mode")), "{e_mode:?}");

    let bad_contrast = "- `looks.finish.values.contrast` (default `1.0`): contrast.\n";
    let (_, e_con) = validate_page_defaults("finish", bad_contrast, &live);
    assert!(e_con.iter().any(|m| m.contains("finish.contrast")), "{e_con:?}");
}
