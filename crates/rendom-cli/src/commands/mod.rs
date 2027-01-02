//! Operational commands of RENDOM, one file per noun (`docs/ARCHITECTURE.md`, section 10).
//!
//! Each noun module exports `pub const COMMANDS: &[crate::table::Command]` and is added to
//! [`GROUPS`] below. Dispatch (`main.rs`), `rendom help`, `rendom guide`, and completeness
//! tests all read the single table in `crate::table`.

mod act;
mod bake;
mod bake_light;
mod cache;
mod clock;
mod compare;
mod compare_ab;
mod compose;
mod doctor;
mod draw;
mod drawn;
mod export;
mod farm;
mod film;
pub(crate) mod form;
mod grow;
mod job;
mod model;
mod model_body;
mod model_foliage;
mod model_front;
mod model_grow;
mod model_rounds;
mod model_formula;
mod model_land;
mod model_parts;
mod model_plant;
mod model_rig;
mod model_relief;
mod model_views;
mod paint;
pub(crate) mod knobs;
mod play;
mod probe;
mod render;
mod retarget;
mod scene;
pub(crate) mod script;
mod screen;
mod serve;
mod sheet;
mod shot_paint;
mod size;
mod skill;
pub(crate) mod speed;
mod table;
mod variant;
mod watch;
mod words;

use crate::table::Command;
use rendom_clock::Clock;
use rendom_core::{Error, Failure, FilmTime, Tick, When};
use rendom_jobs::{ErrorCode as JobErrorCode, JobError};
use rendom_output::{OutputError, OutputErrorCode};
use rendom_render::FileFormat;
use std::path::{Path, PathBuf};

/// Command groups registered from `commands/`. One entry per noun file.
pub const GROUPS: &[&[Command]] = &[
    render::COMMANDS,
    retarget::COMMANDS,
    bake::COMMANDS,
    bake_light::COMMANDS,
    form::COMMANDS,
    model::COMMANDS,
    model_front::COMMANDS,
    model_grow::COMMANDS,
    model_plant::COMMANDS,
    model_body::COMMANDS,
    model_foliage::COMMANDS,
    model_rounds::COMMANDS,
    model_land::COMMANDS,
    model_parts::COMMANDS,
    model_rig::COMMANDS,
    model_relief::COMMANDS,
    model_views::COMMANDS,
    paint::COMMANDS,
    film::COMMANDS,
    export::COMMANDS,
    farm::COMMANDS,
    job::COMMANDS,
    doctor::COMMANDS,
    grow::COMMANDS,
    table::COMMANDS,
    scene::COMMANDS,
    script::COMMANDS,
    scene::ACT_COMMANDS,
    scene::sound::COMMANDS,
    scene::SCRIPT_COMMANDS,
    act::COMMANDS,
    screen::COMMANDS,
    probe::COMMANDS,
    clock::COMMANDS,
    size::COMMANDS,
    skill::COMMANDS,
    speed::COMMANDS,
    sheet::COMMANDS,
    shot_paint::COMMANDS,
    compare::COMMANDS,
    compose::COMMANDS,
    variant::COMMANDS,
    watch::COMMANDS,
    serve::COMMANDS,
    play::COMMANDS,
    cache::COMMANDS,
];

/// Film time from `--time FILE`, or from `clock.json` beside the scene, or from `time.json` there
/// if it has no clock.
pub(crate) struct LoadedTime {
    pub path: PathBuf,
    pub time: FilmTime,
    pub defaulted: bool,
    /// A `time.json` that lies beside the `clock.json` that was taken.
    pub passed_over: Option<PathBuf>,
    pub clock_revision: u64,
}

impl LoadedTime {
    /// Which file the times came from, in words.
    pub fn source_note(&self) -> String {
        if let Some(other) = &self.passed_over {
            format!(
                "both files lie beside the scene: {} was taken, {} was not read",
                shown(&self.path),
                shown(other)
            )
        } else if self.defaulted {
            format!("taken from beside the scene: {}", shown(&self.path))
        } else {
            format!("using explicit time file: {}", shown(&self.path))
        }
    }
}

/// A path formatted with forward slashes for JSON envelopes and logs.
pub(crate) fn shown(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Logs one structured diagnostic line to stderr (never stdout).
pub(super) fn log(who: &str, what: impl std::fmt::Display) {
    // A reader that has closed its end is no reason to stop.
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "{who:7} {what}");
}

/// Builds a `cli.usage` error whose next step points directly to the command's single usage text.
pub(crate) fn usage_error(message: impl Into<String>, usage: &str) -> Error {
    Error::new(Failure::Usage, "cli.usage", message, usage)
}

/// Reads a UTF-8 text file, stripping any leading UTF-8 BOM.
pub(super) fn read_text(path: &Path, usage: &str) -> Result<String, Error> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        let kind = match error.kind() {
            std::io::ErrorKind::NotFound => Failure::NotFound,
            _ => Failure::Engine,
        };
        Error::new(
            kind,
            "cli.no_file",
            format!("{} cannot be read: {error}", shown(path)),
            format!("correct the path; {usage}"),
        )
    })?;
    Ok(text.trim_start_matches('\u{feff}').to_owned())
}

/// Discovers a time file beside `scene_path`: `clock.json`, `time.json`, `<stem>.time.json`,
/// a `*.time.json` matching a suffix of the scene stem (e.g. `walk.time.json` for
/// `s01_walk.scene.json`), or the sole `*.time.json` in the folder.
pub(crate) fn discover_time_beside(scene_path: &Path) -> Option<PathBuf> {
    let dir = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    for fixed in ["clock.json", "time.json"] {
        let cand = dir.join(fixed);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let file_name = scene_path.file_name()?.to_str()?;
    let stem = file_name
        .strip_suffix(".scene.json")
        .or_else(|| file_name.strip_suffix(".json"))
        .unwrap_or(file_name);
    let exact = dir.join(format!("{stem}.time.json"));
    if exact.is_file() {
        return Some(exact);
    }

    let mut time_files: Vec<(String, PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str()
                && let Some(base) = name.strip_suffix(".time.json")
                && !base.is_empty()
            {
                time_files.push((base.to_owned(), p));
            }
        }
    }
    time_files.sort_by(|a, b| a.0.cmp(&b.0));

    // Prefer the longest suffix match (e.g. `s01_walk` matches `walk.time.json`).
    let stem_lower = stem.to_ascii_lowercase();
    let best_match = time_files
        .iter()
        .filter(|(base, _)| {
            let b = base.to_ascii_lowercase();
            stem_lower == b
                || stem_lower.ends_with(&format!("_{b}"))
                || stem_lower.ends_with(&format!("-{b}"))
                || stem_lower.ends_with(&format!(".{b}"))
        })
        .max_by_key(|(base, _)| base.len());
    if let Some((_, path)) = best_match {
        return Some(path.clone());
    }

    // If there is exactly one `*.time.json` in the scene's folder, use it.
    if time_files.len() == 1 {
        return Some(time_files[0].1.clone());
    }
    None
}

/// Loads the times of the film: from `--time FILE`, else from `clock.json` beside the scene, else
/// from `time.json` there. Both forms are read: plain times and `rendom.clock/1`.
pub(crate) fn load_time(
    scene_path: Option<&Path>,
    explicit: Option<&Path>,
    usage: &str,
) -> Result<LoadedTime, Error> {
    let mut passed_over = None;
    let (path, defaulted) = match (explicit, scene_path) {
        (Some(p), _) => (p.to_path_buf(), false),
        (None, Some(scene)) => {
            let [clock, plain] = ["clock.json", "time.json"].map(|name| scene.with_file_name(name));
            if clock.exists() {
                passed_over = plain.exists().then_some(plain);
                (clock, true)
            } else {
                (plain, true)
            }
        }
        (None, None) => {
            return Err(usage_error(
                "pass --time FILE or --scene FILE (for the clock.json or time.json beside the scene)",
                usage,
            ));
        }
    };
    let text = read_text(&path, usage).map_err(|mut err| {
        if err.code == "cli.no_file" && err.failure == Failure::NotFound {
            let end_secs = scene_path
                .and_then(|sp| std::fs::read_to_string(sp).ok())
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}')).ok())
                .map(|v| {
                    let max_to = v["shots"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| s["to"].as_f64())
                        .fold(0.0_f64, f64::max);
                    if max_to > 0.0 { max_to } else { 2.0 }
                })
                .unwrap_or(2.0);
            let end_str = if (end_secs - end_secs.round()).abs() < 1e-6 {
                format!("{}", end_secs.round() as i64)
            } else {
                format!("{end_secs}")
            };
            err.next = if defaulted {
                format!("make times beside the scene: rendom clock set end {end_str} --by NAME; or pass --time FILE")
            } else {
                format!("correct --time, or make times: rendom clock set end {end_str} --by NAME; {usage}")
            };
        }
        err
    })?;
    let is_clock = serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| v.get("schema").and_then(|s| s.as_str()).map(str::to_owned))
        .is_some_and(|schema| schema == rendom_clock::CLOCK_SCHEMA);
    let time = if is_clock {
        Clock::load(&path)?.film_time()?
    } else {
        FilmTime::read(&shown(&path), &text)?
    };
    let clock_revision = if is_clock { read_scene_revision(&path) } else { 0 };
    Ok(LoadedTime {
        path,
        time,
        defaulted,
        passed_over,
        clock_revision,
    })
}

/// Stands for one time file in the manifest of a job, so that frames can say what they were
/// drawn with.
pub(super) fn time_digest(time: &FilmTime) -> String {
    let text = serde_json::to_vec(time).expect("times serialize");
    rendom_core::Digest::of(&text).to_string()
}

/// Total number of frames in `time` (`0..total_frames`).
pub(super) fn total_frames(time: &FilmTime) -> Result<u32, Error> {
    let count = time.rate.tick_to_frame(time.end);
    if count <= 0 {
        return Err(Error::new(
            Failure::Refused,
            "clock.empty",
            format!("film end tick {} gives {} frames", time.end.0, count),
            "set end in the time file to a positive tick count",
        ));
    }
    u32::try_from(count).map_err(|_| {
        Error::new(
            Failure::Refused,
            "clock.too_long",
            format!("film frame count {count} exceeds u32::MAX"),
            "shorten the film end tick",
        )
    })
}

/// Resolves a single moment (`20f`, `1.5`, or `box.hit+0.2`) to a raw signed frame number.
fn resolve_frame_raw(expr: &str, time: &FilmTime) -> Result<i64, Error> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.bad_time",
            "empty time expression",
            "write a frame (20f), seconds (1.5), or strike expression (box.hit+0.2)",
        ));
    }
    if let Some(digits) = trimmed.strip_suffix('f')
        && let Ok(frame) = digits.parse::<i64>()
    {
        return Ok(frame);
    }
    if let Some(seconds) = moment_seconds(trimmed) {
        return Ok(time.rate.tick_to_frame(Tick::from_seconds(seconds)));
    }
    let when = When::parse(trimmed)?;
    Ok(time.rate.tick_to_frame(when.resolve(&time.strikes)?))
}

fn moment_seconds(text: &str) -> Option<f64> {
    if !matches!(text.as_bytes().first(), Some(b'0'..=b'9' | b'+' | b'-' | b'.')) {
        return None;
    }
    text.strip_suffix('s')
        .unwrap_or(text)
        .parse::<f64>()
        .ok()
        .filter(|seconds| seconds.is_finite())
}

/// A moment as every command takes it: a frame (`20f`), seconds (`1.5` or `1.5s`) or a strike
/// (`box.hit+0.2`). Without a time file there are only seconds and frames of 24 per second.
pub(super) fn moment(text: &str, time: Option<&FilmTime>) -> Result<When, Error> {
    let text = text.trim();
    if let Some(Ok(frame)) = text.strip_suffix('f').map(str::parse::<i64>) {
        let rate = match time {
            Some(time) => time.rate,
            None => rendom_core::FrameRate::new(24, 1)?,
        };
        return Ok(When::tick(rate.frame_to_tick(frame)));
    }
    match moment_seconds(text) {
        Some(seconds) => Ok(When::tick(Tick::from_seconds(seconds))),
        None => When::parse(text),
    }
}

/// Parses `--range A..B` (half-open `[A, B)`) or `A..=B` (inclusive `[A, B]`) into `(start, end)`
/// half-open frame indices within `0..total_frames(time)`.
pub(super) fn parse_range(range: &str, time: &FilmTime, usage: &str) -> Result<(u32, u32), Error> {
    let total = total_frames(time)?;
    let (start_expr, end_expr, inclusive) = if let Some((a, b)) = range.split_once("..=") {
        (a, b, true)
    } else if let Some((a, b)) = range.split_once("..") {
        (a, b, false)
    } else {
        return Err(usage_error(
            format!("--range \"{range}\" must have the form A..B or A..=B"),
            usage,
        ));
    };

    let start_raw = resolve_frame_raw(start_expr, time)?;
    let end_raw = resolve_frame_raw(end_expr, time)?;
    let end_excl = if inclusive {
        end_raw.checked_add(1).ok_or_else(|| {
            usage_error(format!("--range \"{range}\" end overflows"), usage)
        })?
    } else {
        end_raw
    };

    if start_raw < 0 || end_excl < 0 || start_raw >= i64::from(total) || end_excl > i64::from(total)
    {
        let next = if end_excl > i64::from(total) {
            let need = time.rate.frame_to_tick(end_excl).seconds().ceil().max(1.0) as u64;
            format!(
                "use a range inside 0f..{total}f (frames 0f..={}f), or lengthen film and shot: rendom clock set end {need} --shots --by NAME",
                total - 1
            )
        } else {
            format!("use a range inside 0f..{total}f (frames 0f..={}f)", total - 1)
        };
        return Err(Error::new(
            Failure::NotFound,
            "clock.outside",
            format!(
                "--range \"{range}\" resolves to {start_raw}..{end_excl}, outside the film (0..{total})"
            ),
            next,
        ));
    }
    if start_raw >= end_excl {
        return Err(usage_error(
            format!(
                "--range \"{range}\" is empty or reversed ({start_raw}..{end_excl})"
            ),
            usage,
        ));
    }

    Ok((start_raw as u32, end_excl as u32))
}

/// File extension for a `FileFormat`.
pub(super) fn format_extension(format: FileFormat) -> &'static str {
    match format {
        FileFormat::Png8Fast | FileFormat::Png16Small => "png",
        FileFormat::Exr => "exr",
    }
}

/// Canonical frame filename inside an output directory (`f_00000.png` or `f_00000.exr`).
pub(super) fn frame_file_path(out_dir: &Path, frame: u32, format: FileFormat) -> PathBuf {
    out_dir.join(format!("f_{frame:05}.{}", format_extension(format)))
}

/// Default output directory for a quality preset (`out/<quality>`).
pub(super) fn default_out_dir(quality_name: &str) -> PathBuf {
    PathBuf::from("out").join(quality_name)
}

/// Default job queue directory for one scene inside an output directory (`<out>/.jobs/<stem>_<hash8>`).
///
/// Scoped per scene path so multiple beat scenes can render disjoint ranges into the same
/// `--out` folder concurrently or sequentially without disturbing each other, while repeated
/// or parallel runs of the same scene share one queue.
pub(super) fn default_job_dir_for_scene(out_dir: &Path, scene_path: &Path) -> PathBuf {
    let canonical = std::fs::canonicalize(scene_path).unwrap_or_else(|_| scene_path.to_path_buf());
    let key_text = canonical.to_string_lossy().replace('\\', "/");
    #[cfg(windows)]
    let key_text = key_text.to_ascii_lowercase();
    let digest = rendom_core::Digest::of(key_text.as_bytes()).to_string();
    let short_hash = &digest[..8];
    let raw_stem = scene_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene");
    let stem: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let stem = if stem.is_empty() { "scene" } else { stem.as_str() };
    out_dir.join(".jobs").join(format!("{stem}_{short_hash}"))
}

/// Discovers all job queue directories under `out_dir` (checks `<out>/.jobs/*` and legacy `<out>/.job`).
pub(super) fn discover_job_dirs(out_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let jobs_root = out_dir.join(".jobs");
    if let Ok(entries) = std::fs::read_dir(&jobs_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && path.join("queue.state").is_file() {
                dirs.push(path);
            }
        }
    }
    let legacy = out_dir.join(".job");
    if legacy.is_dir() && legacy.join("queue.state").is_file() {
        dirs.push(legacy);
    }
    dirs.sort();
    dirs
}

/// Returns the single job manifest under `out_dir` if exactly one scene job exists there.
/// When multiple beat scenes wrote into `out_dir`, returns `None` so callers span all frames.
pub(super) fn single_job_manifest(out_dir: &Path) -> Option<serde_json::Value> {
    let dirs = discover_job_dirs(out_dir);
    if dirs.len() == 1 {
        read_job_manifest(&dirs[0])
    } else {
        None
    }
}

/// Reads the current revision of a scene or a clock from `rendom-store` if its history exists beside it,
/// otherwise returns `0`. Read-only; never creates history directories.
pub(super) fn read_scene_revision(scene_path: &Path) -> u64 {
    let store = rendom_store::SceneStore::open(scene_path);
    if !store.history_dir().is_dir() {
        return 0;
    }
    store.rev().unwrap_or(0)
}

/// Reads optional `job.json` written by `rendom render` inside `<dir>/.job/job.json` or `<job_dir>/job.json`.
pub(super) fn read_job_manifest(job_dir: &Path) -> Option<serde_json::Value> {
    let path = job_dir.join("job.json");
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Translates a `rendom-jobs` error into a `rendom-core::Error` with documented exit code.
pub(super) fn of_job(error: JobError) -> Error {
    let failure = match error.code {
        JobErrorCode::InvalidSpec
        | JobErrorCode::DuplicateFrame
        | JobErrorCode::InvalidOrder
        | JobErrorCode::UnknownFrameInOrder
        | JobErrorCode::DuplicateFrameInOrder => Failure::Usage,
        JobErrorCode::ConcurrentSpecMismatch => Failure::Conflict,
        JobErrorCode::IoError
        | JobErrorCode::StateDamaged
        | JobErrorCode::RecordDamaged
        | JobErrorCode::FrameFailed
        | JobErrorCode::FrameStuck => Failure::Engine,
    };
    Error::new(failure, error.code.as_str(), error.message, error.next_step)
}

/// Translates a `rendom-output` error into a `rendom-core::Error` with documented exit code.
pub(super) fn of_output(error: OutputError) -> Error {
    let failure = match error.code {
        OutputErrorCode::OutputInvalidPath | OutputErrorCode::OutputUnsupportedFormat => {
            Failure::Usage
        }
        OutputErrorCode::OutputInvalidImage => Failure::Refused,
        OutputErrorCode::OutputDiskFull
        | OutputErrorCode::OutputPermissionDenied
        | OutputErrorCode::OutputEncodeFailed
        | OutputErrorCode::OutputDecodeFailed
        | OutputErrorCode::OutputAtomicCommitFailed
        | OutputErrorCode::OutputFfmpegNotFound
        | OutputErrorCode::OutputFfmpegFailed
        | OutputErrorCode::OutputWriterClosed
        | OutputErrorCode::OutputIoError => Failure::Engine,
    };
    Error::new(failure, error.code.as_str(), error.message, error.next_step)
}

/// Parses a frame number from `f_00042.png` or `f_00042.exr`, returning `(frame, is_exr)`.
pub(super) fn parse_frame_filename(name: &str) -> Option<(u32, bool)> {
    let rest = name.strip_prefix("f_")?;
    let (digits, is_exr) = if let Some(d) = rest.strip_suffix(".png") {
        (d, false)
    } else if let Some(d) = rest.strip_suffix(".exr") {
        (d, true)
    } else {
        return None;
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse::<u32>().ok()?, is_exr))
}
