//! `rendom frame`: one checked picture, or several from one start.
//!
//! It goes the whole way each time: scene and time file, state, card, check, file, check. The
//! picture is on disk under its name only if every step was good. Several moments share the card and
//! the shaders of their scene, several scenes share the card; each picture is the one it would be alone.

use crate::commands::{LoadedTime, load_time, shown};
use crate::load::Loaded;
use rendom_check::{
    CheckResult, FrameIntegrityMetrics, IntegrityConfig, check_frame, check_frame_file,
};
use rendom_core::{Envelope, Error, Failure, FilmTime, Tick, When};
use rendom_gpu::{Device, DeviceInfo, DeviceOptions};
use rendom_output::{
    DiskWriteBackend, ExrWriteOptions, FrameWriteJob, OutputError, OutputTarget, PngCompression,
    PngWriteOptions, WriteBackend,
};
use rendom_render::{Drawn, Experience, FileFormat, Film, Quality, Renderer, for_file};
use rendom_render::shaders::Cost;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

/// Pictures the card may work on at once.
const GPU_IN_FLIGHT_LIMIT: usize = 2;
/// Completed pictures waiting for a worker thread to check and pack them, so memory stays bounded.
const FINISHERS_MAX_WAITING: usize = 2;

/// Threads that check, pack, write and re-read finished pictures beside the card.
fn finisher_workers(format: FileFormat, has_linear: bool, shots: usize) -> usize {
    let want = match (format, has_linear) {
        (FileFormat::Png16Small, _) | (_, true) => 4,
        (FileFormat::Png8Fast | FileFormat::Exr, false) => 2,
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    want.min(shots).min(cores).max(1)
}

const USAGE: &str = "rendom frame [--scene FILE]... --at 20f|1.5|box.hit+0.2[,...] [--time FILE] \
                     [--quality clay|raw|draft|look|final] [--samples N] [--out FILE] [--linear FILE]";

/// Stands in `--out` and `--linear` for the number of the frame, with five digits.
const FRAME: &str = "{frame}";
/// Stands there for the name of the scene file.
const SCENE: &str = "{scene}";

/// Takes `frame ...`.
pub fn run(words: &[String]) -> crate::Answer {
    let (first, rest) = words.split_first()?;
    (first == "frame").then(|| Envelope {
        command: "frame".into(),
        result: Asked::read(rest)
            .and_then(|asked| draw(&asked))
            .map_err(|mut err| {
                if err.code == "clock.outside" && !err.next.contains("clock set end") {
                    err.next = format!(
                        "{}; to lengthen film and shot: rendom clock set end SECONDS --shots --by NAME",
                        err.next
                    );
                }
                err
            }),
    })
}

/// The words of the command, and of `rendom watch`.
pub(crate) struct Asked {
    /// At least one, each drawn at every moment.
    pub scenes: Vec<PathBuf>,
    pub time: Option<PathBuf>,
    /// At least one, as written.
    at: Vec<String>,
    quality: String,
    samples: Option<u32>,
    out: Option<PathBuf>,
    linear: Option<PathBuf>,
}

/// What stays between the pictures of one program.
#[derive(Default)]
pub(crate) struct Kept {
    /// Opened for the first picture, when nothing can be wrong with the words any more.
    gpu: Option<Device>,
    experience: Option<Experience>,
    /// The files of the film's own shaders in the last picture.
    pub shaders: Vec<PathBuf>,
}

impl Kept {
    /// The card; the first time it is opened and tells its name.
    fn gpu(&mut self) -> Result<Device, Error> {
        if let Some(gpu) = &self.gpu {
            return Ok(gpu.clone());
        }
        let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
        let info = gpu.info();
        log("gpu", format!("{}, driver {}", info.name, info.driver));
        self.gpu = Some(gpu.clone());
        Ok(gpu)
    }
}

fn usage(message: String) -> Error {
    Error::new(Failure::Usage, "cli.usage", message, USAGE)
}

impl Asked {
    pub fn read(words: &[String]) -> Result<Self, Error> {
        let (mut scenes, mut at) = (Vec::new(), Vec::new());
        let (mut time, mut quality, mut samples, mut out, mut linear) =
            (None, None, None, None, None);
        let mut words = words.iter();
        while let Some(word) = words.next() {
            let place = match word.as_str() {
                "--scene" | "--at" => None,
                "--time" => Some(&mut time),
                "--quality" => Some(&mut quality),
                "--samples" => Some(&mut samples),
                "--out" => Some(&mut out),
                "--linear" => Some(&mut linear),
                "--json" => continue, // the answer is always JSON
                _ => return Err(usage(format!("unknown word \"{word}\""))),
            };
            let value = words.next().filter(|value| !value.starts_with("--"));
            let value = value.ok_or_else(|| usage(format!("{word} needs a value")))?;
            match place {
                Some(place) => {
                    if place.replace(value.clone()).is_some() {
                        return Err(usage(format!("{word} stands there twice")));
                    }
                }
                None if word == "--scene" => scenes.push(PathBuf::from(value)),
                None => at.extend(value.split(',').map(|at| at.trim().to_owned())),
            }
        }
        let samples = match samples {
            None => None,
            Some(raw) => Some(
                raw.parse::<u32>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| usage(format!("--samples \"{raw}\" must be an integer >= 1")))?,
            ),
        };
        if at.is_empty() {
            return Err(usage("--at is missing".into()));
        }
        if at.iter().any(String::is_empty) {
            return Err(usage("--at has an empty place between its commas".into()));
        }
        if scenes.is_empty() {
            scenes.push("scene.json".into());
        }
        Ok(Self {
            time: time.map(PathBuf::from),
            scenes,
            at,
            quality: quality.unwrap_or_else(|| Quality::DEFAULT.into()),
            samples,
            out: out.map(PathBuf::from),
            linear: linear.map(PathBuf::from),
        })
    }
}

/// What the shaders have cost at the start, and which of them had to be compiled: `25 shaders in 0.2 s, all kept`.
pub(crate) fn cost_of((costs, waited): (&[Cost], Duration)) -> String {
    let seconds = |cost: &Cost| (cost.compile + cost.pipeline).as_secs_f64();
    let all = waited.as_secs_f64();
    let mut anew: Vec<&Cost> = costs.iter().filter(|cost| !cost.compiled || !cost.kept).collect();
    let start = format!("{} shaders in {all:.1} s", costs.len());
    if anew.is_empty() {
        return format!("{start}, all kept from before");
    }
    anew.sort_by(|a, b| seconds(b).total_cmp(&seconds(a)));
    if std::env::var_os("RENDOM_COSTS").is_some() {
        for cost in &anew {
            let (slang, driver) = (cost.compile.as_secs_f64(), cost.pipeline.as_secs_f64());
            eprintln!("        {slang:6.1} s slang {driver:6.1} s driver  {}", cost.name);
        }
    }
    let slowest = anew.iter().take(3).map(|cost| {
        let name = cost.name.rsplit('/').next().unwrap_or(&cost.name);
        format!("{name} {:.1}", seconds(cost))
    });
    format!("{start}, {} compiled anew ({})", anew.len(), slowest.collect::<Vec<_>>().join(", "))
}

/// One line on standard error for each crate, written when its work is done.
fn log(who: &str, what: String) {
    eprintln!("{who:7} {what}");
}

/// A scene with its times, and what is to be drawn of it.
struct Read<'a> {
    path: &'a Path,
    loaded: Loaded,
    time: LoadedTime,
    shots: Vec<Shot>,
    camera_warnings: Vec<Error>,
}

/// One picture: its moment and its files.
struct Shot {
    /// The words of `--at`.
    at: String,
    frame: u32,
    out: PathBuf,
    linear: Option<PathBuf>,
}

fn draw(asked: &Asked) -> Result<(Value, Vec<String>), Error> {
    let data = draw_on(asked, &mut Kept::default())?;
    Ok((data, Vec::new()))
}

/// Draws all that is asked and gives the answer.
pub(crate) fn draw_on(asked: &Asked, kept: &mut Kept) -> Result<Value, Error> {
    let start = Instant::now();
    let scenes = asked.scenes.iter();
    let mut reads = scenes
        .map(|scene| read(asked, scene))
        .collect::<Result<Vec<_>, _>>()?;
    let mut quality = Quality::named(&asked.quality)?;
    if let Some(samples) = asked.samples {
        quality.samples = samples;
    }
    for read in &mut reads {
        name_files(asked, read, quality.file)?;
    }
    each_has_its_own_file(&reads)?;
    let many = reads.len() > 1 || reads[0].shots.len() > 1;
    let gpu = kept.gpu()?;
    let card_info = gpu.info().clone();

    let mut shaders = Vec::new();
    let mut data = if !many {
        let read = &reads[0];
        let shot = &read.shots[0];
        let scene_quality = quality.clone().for_frame(read.loaded.scene.frame);
        let (mut renderer, own) = open_scene(&gpu, kept, read, &scene_quality)?;
        shaders.extend(own);
        let started = renderer.start(shot.frame)?;
        let drawn = renderer.finish(started)?;
        log_graph(&drawn);
        let data = finish_shot(&card_info, read, shot, asked, &scene_quality, drawn, start, || false)?
            .expect("single picture is never stopped");
        kept.experience = Some(renderer.experience());
        kept.shaders = shaders;
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        log("cli", format!("{wall_ms:.0} ms in all"));
        data
    } else {
        let scene_counts: Vec<usize> = reads.iter().map(|read| read.shots.len()).collect();
        let total_shots: usize = scene_counts.iter().sum();
        let workers = finisher_workers(quality.file, asked.linear.is_some(), total_shots);
        let labels: Vec<(String, String)> = reads
            .iter()
            .flat_map(|read| {
                let scene = shown(read.path);
                read.shots
                    .iter()
                    .map(move |shot| (scene.clone(), shot.at.clone()))
            })
            .collect();
        let qualities: Vec<Quality> = reads
            .iter()
            .map(|r| quality.clone().for_frame(r.loaded.scene.frame))
            .collect();
        let mut state = (kept, &mut shaders);
        let frames = run_pipeline(
            &scene_counts,
            workers,
            &mut state,
            |index| (labels[index].0.as_str(), labels[index].1.as_str()),
            |(kept, shaders), scene_idx| {
                let (renderer, own) = open_scene(&gpu, kept, &reads[scene_idx], &qualities[scene_idx])?;
                shaders.extend(own);
                Ok(renderer)
            },
            |renderer, scene_idx, shot_idx| renderer.start(reads[scene_idx].shots[shot_idx].frame),
            |renderer, started| {
                let drawn = renderer.finish(started)?;
                log_graph(&drawn);
                Ok(drawn)
            },
            |(kept, _), mut renderer| {
                kept.experience = Some(renderer.experience());
            },
            |scene_idx, shot_idx, drawn, shot_start, stopped| {
                finish_shot(
                    &card_info,
                    &reads[scene_idx],
                    &reads[scene_idx].shots[shot_idx],
                    asked,
                    &qualities[scene_idx],
                    drawn,
                    shot_start,
                    stopped,
                )
            },
        )?;
        let (kept, _) = state;
        kept.shaders = shaders;
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        log("cli", format!("{wall_ms:.0} ms in all"));
        json!({"frames": frames, "wall_ms": wall_ms})
    };
    let field_acc = {
        let items: &[Value] = if many {
            data["frames"].as_array().map_or(&[], Vec::as_slice)
        } else {
            std::slice::from_ref(&data)
        };
        let mut acc: Option<(&Read, f64, f64, u64)> = None;
        let mut offset = 0usize;
        for read in &reads {
            let len = read.shots.len();
            let slice = items.get(offset..offset + len).unwrap_or(&[]);
            offset += len;
            if crate::commands::speed::has_distance_field(&read.loaded.scene) {
                let mut ts_ms = 0.0;
                let mut gpu_ms = 0.0;
                let mut count = 0u64;
                for item in slice {
                    gpu_ms += item["gpu_ms"].as_f64().unwrap_or(0.0);
                    if let Some(passes) = item["passes"].as_array() {
                        for p in passes {
                            if matches!(p["name"].as_str(), Some("trace" | "shadow")) {
                                ts_ms += p["ms"].as_f64().unwrap_or(0.0);
                            }
                        }
                    }
                    count += 1;
                }
                match &mut acc {
                    Some((_, acc_ts, acc_gpu, acc_n)) => {
                        *acc_ts += ts_ms;
                        *acc_gpu += gpu_ms;
                        *acc_n += count;
                    }
                    None => acc = Some((read, ts_ms, gpu_ms, count)),
                }
            }
        }
        acc
    };
    if let Some((first_read, ts_ms, gpu_ms, count)) = field_acc
        && let Some(note) = crate::commands::speed::field_note(
            &asked.quality,
            &first_read.loaded.scene,
            first_read.path,
            ts_ms,
            gpu_ms,
            count,
        )
    {
        log("speed", note.clone());
        data["note"] = json!(note);
    }
    Ok(data)
}

/// Reads a scene and its times and finds the frames, all without the card.
fn read<'a>(asked: &Asked, path: &'a Path) -> Result<Read<'a>, Error> {
    let read_time = || load_time(Some(path), asked.time.as_deref(), USAGE);
    let loaded = crate::load::scene(path, || Ok(read_time()?.time.strikes))?;
    log("scene", format!("read {}: {}", shown(path), loaded.words()));
    let time = read_time()?;
    if let Some(err) = Error::all(loaded.scene.check_time(&time.time)) {
        return Err(err);
    }
    let mut shots: Vec<Shot> = Vec::new();
    for at in &asked.at {
        let frame = frame_at(at, &time.time)?;
        let tick = time.time.rate.frame_to_tick(i64::from(frame));
        log("core", format!("\"{at}\" is frame {frame}, tick {}", tick.0));
        if let Some(other) = shots.iter().find(|shot| shot.frame == frame) {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("--at {} and --at {at} are the same frame {frame}", other.at),
                "name each moment once",
            ));
        }
        let (at, out) = (at.clone(), PathBuf::new());
        shots.push(Shot { at, frame, out, linear: None });
    }
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let camera_warnings = crate::commands::form::camera_bake_warnings(&loaded.scene, &time.time.strikes, folder, path);
    Ok(Read { path, loaded, time, shots, camera_warnings })
}

/// Gives each picture of a scene the names of its files.
fn name_files(asked: &Asked, read: &mut Read, format: FileFormat) -> Result<(), Error> {
    let scene = scene_name(read.path);
    let several = asked.scenes.len() > 1;
    for shot in &mut read.shots {
        let fill = |path: &PathBuf| {
            let path = path.to_string_lossy();
            let number = format!("{:05}", shot.frame);
            PathBuf::from(path.replace(FRAME, &number).replace(SCENE, &scene))
        };
        let own = several.then(|| PathBuf::from(format!("out/{SCENE}_{FRAME}.{}", ending(format))));
        let out = asked.out.as_ref().or(own.as_ref()).map(fill);
        shot.out = target("--out", out.as_deref(), shot.frame, format)?;
        let linear = asked.linear.as_ref().map(fill);
        let linear = linear.map(|path| target("--linear", Some(&path), shot.frame, FileFormat::Exr));
        shot.linear = linear.transpose()?;
    }
    Ok(())
}

/// `hall.scene.json` is `hall`; a `scene.json` has the name of its folder.
fn scene_name(path: &Path) -> String {
    let name = |path: &Path| path.file_name().map(|name| name.to_string_lossy().into_owned());
    let file = name(path).unwrap_or_default();
    let short = file.strip_suffix(".json").unwrap_or(&file);
    let short = short.strip_suffix(".scene").unwrap_or(short);
    if short != "scene" {
        return short.into();
    }
    let whole = std::path::absolute(path).ok();
    let folder = whole.as_deref().and_then(Path::parent).and_then(name);
    folder.unwrap_or_else(|| short.into())
}

/// Refuses before the card is asked: a picture that another one of the same call writes over is lost work.
fn each_has_its_own_file(reads: &[Read]) -> Result<(), Error> {
    let mut taken = BTreeMap::new();
    for read in reads {
        for shot in &read.shots {
            let files = [("--out", Some(&shot.out)), ("--linear", shot.linear.as_ref())];
            for (flag, file) in files {
                let Some(file) = file else { continue };
                let whole = std::path::absolute(file).unwrap_or_else(|_| file.clone());
                // Windows takes both spellings for one file
                let key = whole.to_string_lossy().to_lowercase();
                let who = format!("{} at {}", shown(read.path), shot.at);
                let Some((other, scene)) = taken.insert(key, (who.clone(), read.path)) else {
                    continue;
                };
                let (place, what) = match scene == read.path {
                    true => (FRAME, "the number of the frame"),
                    false => (SCENE, "the name of the scene file"),
                };
                let ending = file.extension().unwrap_or_default().to_string_lossy();
                return Err(Error::new(
                    Failure::Usage,
                    "cli.usage",
                    format!("{other} and {who} would both write {}", shown(file)),
                    format!(
                        "put {place} where {what} belongs: {flag} \"out/{SCENE}_{FRAME}.{ending}\"; \
                         each scene and each moment stands there once"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Opens a renderer for one scene, logs its shaders and operators, and returns the film's own shader files.
fn open_scene<'a>(
    gpu: &Device,
    kept: &mut Kept,
    read: &'a Read<'a>,
    quality: &'a Quality,
) -> Result<(Renderer<'a>, Vec<PathBuf>), Error> {
    let film = Film {
        scene: &read.loaded.scene,
        time: &read.time.time,
        folder: read.path.parent().unwrap_or(Path::new(".")),
    };
    let intervals = crate::load::frame_tick_intervals(
        &read.loaded.scene,
        &read.time.time,
        read.shots.iter().map(|shot| shot.frame),
    );
    let mut renderer = rendom_render::with_moment_ticks(&intervals, || Renderer::new(gpu, film, quality))?;
    if let Some(experience) = kept.experience.take() {
        renderer.know(experience);
    }
    for note in renderer.notes() {
        log("bake", note.clone());
    }
    for warning in renderer.warnings() {
        let place = warning
            .place
            .as_ref()
            .map(|p| format!("{}:{}: ", p.file, p.line))
            .unwrap_or_default();
        log("shader", format!("warning: {place}{}", warning.message));
    }
    for warning in &read.camera_warnings {
        log("mesh", format!("warning: {} ({})", warning.message, warning.next));
    }
    if read.shots.len() == 1 {
        // there is no next frame that could use it
        renderer.remember(0);
    }
    let shaders = renderer.shaders();
    log("shader", format!("{}, from {} files", cost_of(renderer.costs()), shaders.len()));
    let of_motion = shaders
        .iter()
        .filter(|(path, _)| path.starts_with("motion/"));
    let of_motion: Vec<&str> = of_motion.map(|(path, _)| path.as_str()).collect();
    log(
        "motion",
        format!("operators in use: {}", of_motion.join(", ")),
    );
    let own = shaders.iter().filter_map(|(path, _)| path.strip_prefix("film/"));
    let own: Vec<PathBuf> = own.map(|path| film.folder.join(path)).collect();
    Ok((renderer, own))
}

fn log_graph(drawn: &Drawn) {
    let report = &drawn.report;
    log(
        "graph",
        format!(
            "{} passes, {:.2} ms on the card",
            report.passes.len(),
            report.gpu_ms
        ),
    );
}

struct Work<D> {
    index: usize,
    scene: usize,
    shot: usize,
    drawn: D,
    start: Instant,
}

enum ShotOutcome {
    Written(Value),
    Failed(Error),
}

/// Runs a list of shots across one or more scenes: at most `GPU_IN_FLIGHT_LIMIT` pictures on the card at once,
/// while `workers` threads check, pack, write and re-read finished pictures beside the card.
///
/// Answers stay in requested order. On a fault, the earliest failing shot (or scene setup before it) is returned,
/// with the shot's scene and moment named and any already-written pictures counted.
#[allow(clippy::too_many_arguments)]
fn run_pipeline<'a, C, R, S, D>(
    scene_counts: &[usize],
    workers: usize,
    state: &mut C,
    shot_label: impl Fn(usize) -> (&'a str, &'a str),
    mut open_scene: impl FnMut(&mut C, usize) -> Result<R, Error>,
    mut start_shot: impl FnMut(&mut R, usize, usize) -> Result<S, Error>,
    mut finish_card: impl FnMut(&mut R, S) -> Result<D, Error>,
    mut close_scene: impl FnMut(&mut C, R),
    pack_shot: impl Fn(usize, usize, D, Instant, &dyn Fn() -> bool) -> Result<Option<Value>, Error> + Sync,
) -> Result<Vec<Value>, Error>
where
    D: Send,
{
    let total: usize = scene_counts.iter().sum();
    let (to, from) = mpsc::sync_channel::<Work<D>>(FINISHERS_MAX_WAITING);
    let from = Mutex::new(from);
    let failed_at = AtomicUsize::new(usize::MAX);
    let results: Mutex<Vec<Option<ShotOutcome>>> =
        Mutex::new((0..total).map(|_| None).collect());

    let scene_error = std::thread::scope(|scope| -> Result<Option<(usize, Error)>, Error> {
        let to = to;
        for number in 0..workers {
            let from = &from;
            let failed_at = &failed_at;
            let results = &results;
            let pack = &pack_shot;
            std::thread::Builder::new()
                .name(format!("rendom-frame-{number}"))
                .spawn_scoped(scope, move || {
                    loop {
                        let next = from.lock().unwrap_or_else(|b| b.into_inner()).recv();
                        let Ok(work) = next else { break };
                        if failed_at.load(Ordering::Acquire) < work.index {
                            drop(work.drawn);
                            continue;
                        }
                        let stopped = || failed_at.load(Ordering::Acquire) < work.index;
                        let outcome =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                pack(work.scene, work.shot, work.drawn, work.start, &stopped)
                            }))
                            .unwrap_or_else(|_| {
                                Err(Error::new(
                                    Failure::Engine,
                                    "render.finish_failed",
                                    "a picture could not be checked or written",
                                    "run the command again; if it comes back, report it",
                                ))
                            });
                        match outcome {
                            Ok(Some(value)) => {
                                results.lock().unwrap_or_else(|b| b.into_inner())[work.index] =
                                    Some(ShotOutcome::Written(value));
                            }
                            Ok(None) => {}
                            Err(error) => {
                                failed_at.fetch_min(work.index, Ordering::AcqRel);
                                results.lock().unwrap_or_else(|b| b.into_inner())[work.index] =
                                    Some(ShotOutcome::Failed(error));
                            }
                        }
                    }
                })
                .map_err(|error| {
                    Error::new(
                        Failure::Engine,
                        "render.finish_failed",
                        format!("no thread could be started: {error}"),
                        "end other programs, then try again",
                    )
                })?;
        }

        let mut scene_error: Option<(usize, Error)> = None;
        let mut base = 0usize;
        for (scene_idx, &shot_count) in scene_counts.iter().enumerate() {
            if failed_at.load(Ordering::Acquire) <= base {
                break;
            }
            let mut renderer = match open_scene(state, scene_idx) {
                Ok(renderer) => renderer,
                Err(error) => {
                    failed_at.fetch_min(base, Ordering::AcqRel);
                    scene_error = Some((base, error));
                    break;
                }
            };
            let mut next_shot = 0usize;
            let mut gpu_queue: VecDeque<(usize, usize, Instant, S)> =
                VecDeque::with_capacity(GPU_IN_FLIGHT_LIMIT);
            loop {
                while gpu_queue.len() < GPU_IN_FLIGHT_LIMIT && next_shot < shot_count {
                    let index = base + next_shot;
                    if failed_at.load(Ordering::Acquire) <= index {
                        break;
                    }
                    let shot_start = Instant::now();
                    match start_shot(&mut renderer, scene_idx, next_shot) {
                        Ok(started) => {
                            gpu_queue.push_back((index, next_shot, shot_start, started));
                            next_shot += 1;
                        }
                        Err(error) => {
                            failed_at.fetch_min(index, Ordering::AcqRel);
                            results.lock().unwrap_or_else(|b| b.into_inner())[index] =
                                Some(ShotOutcome::Failed(error));
                            break;
                        }
                    }
                }
                let Some((index, shot_idx, shot_start, started)) = gpu_queue.pop_front() else {
                    break;
                };
                let drawn = finish_card(&mut renderer, started);
                if failed_at.load(Ordering::Acquire) < index {
                    drop(drawn);
                    continue;
                }
                match drawn {
                    Ok(drawn) => {
                        if failed_at.load(Ordering::Acquire) < index {
                            drop(drawn);
                            continue;
                        }
                        to.send(Work {
                            index,
                            scene: scene_idx,
                            shot: shot_idx,
                            drawn,
                            start: shot_start,
                        })
                        .expect("finisher threads live until `to` is dropped");
                    }
                    Err(error) => {
                        failed_at.fetch_min(index, Ordering::AcqRel);
                        results.lock().unwrap_or_else(|b| b.into_inner())[index] =
                            Some(ShotOutcome::Failed(error));
                    }
                }
            }
            if failed_at.load(Ordering::Acquire) == usize::MAX {
                close_scene(state, renderer);
            }
            base += shot_count;
        }
        drop(to);
        Ok(scene_error)
    })?;

    let mut frames = Vec::with_capacity(total);
    let mut first_error: Option<(usize, Error)> = None;
    for (index, slot) in results
        .into_inner()
        .unwrap_or_else(|b| b.into_inner())
        .into_iter()
        .enumerate()
    {
        match slot {
            Some(ShotOutcome::Written(data)) => frames.push(data),
            Some(ShotOutcome::Failed(error)) if first_error.is_none() => {
                first_error = Some((index, error));
            }
            Some(ShotOutcome::Failed(_)) | None => {}
        }
    }
    if let Some((shot_index, mut error)) = first_error {
        if let Some((scene_at, err)) = scene_error
            && scene_at < shot_index
        {
            return Err(err);
        }
        let (scene_label, shot_at) = shot_label(shot_index);
        error.message = format!("{scene_label} at {shot_at}: {}", error.message);
        if let Some(last) = frames.last() {
            let count = frames.len();
            error.next += &format!(
                "; {count} of the pictures are written, the last is {}",
                last["file"]
            );
        }
        return Err(error);
    }
    if let Some((_, err)) = scene_error {
        return Err(err);
    }
    Ok(frames)
}

/// Checks, packs, writes and re-reads one drawn picture, and tells about it.
#[allow(clippy::too_many_arguments)]
fn finish_shot(
    info: &DeviceInfo,
    read: &Read,
    shot: &Shot,
    asked: &Asked,
    quality: &Quality,
    drawn: Drawn,
    start: Instant,
    stopped: impl Fn() -> bool,
) -> Result<Option<Value>, Error> {
    let (time, frame) = (&read.time.time, shot.frame);
    let open = time.rate.frame_to_tick(i64::from(frame));
    let size = drawn.frame.size();
    let expected = IntegrityConfig {
        expected_size: Some(size),
        ..Default::default()
    };
    // Before the file: only here a value that is no number can still be seen.
    good(check_frame(&drawn.frame, expected))?;
    if stopped() {
        return Ok(None);
    }
    let ready = for_file(&drawn, quality.file)?;
    let linear_ready = shot
        .linear
        .as_ref()
        .map(|_| for_file(&drawn, FileFormat::Exr))
        .transpose()?;
    let folder = read.path.parent().unwrap_or(Path::new("."));
    let words = crate::letters::judge(&read.loaded.scene, time, folder, open, &drawn)?;
    let metadata = drawn.frame.metadata().clone();
    let Drawn {
        frame: raw_frame,
        picture,
        report,
        rays,
        focus_off,
        ..
    } = drawn;
    // Free the float32 layers before packing and re-reading the file.
    drop((raw_frame, picture));
    if stopped() {
        return Ok(None);
    }
    log(
        "render",
        format!("frame {frame} with {} samples", quality.samples),
    );
    let names: Vec<&str> = ready.layers().iter().map(|layer| layer.name()).collect();
    log("image", format!("{size}, layers {}", names.join(", ")));
    write(ready, &shot.out, quality.file)?;
    log("output", format!("wrote {}", shown(&shot.out)));
    let check = good(check_frame_file(&shot.out, Some(frame), metadata.tick, expected))?;
    if let (Some(linear_path), Some(linear_ready)) = (&shot.linear, linear_ready) {
        write(linear_ready, linear_path, FileFormat::Exr)?;
        log("output", format!("wrote {}", shown(linear_path)));
        good(check_frame_file(
            linear_path,
            Some(frame),
            metadata.tick,
            expected,
        ))?;
    }
    log("check", format!("{}: good", check.check));

    let passes = report.passes.iter();
    let passes: Vec<Value> = passes
        .map(|pass| json!({"name": pass.name, "ms": pass.ms, "runs": pass.runs}))
        .collect();
    let mut data = json!({
        "file": shown(&shot.out),
        "frame": frame,
        "tick": open.0,
        "seconds": open.seconds(),
        "shot": metadata.shot,
        "scene": shown(read.path),
        "time": shown(&read.time.path),
        "time_note": read.time.source_note(),
        "quality": asked.quality,
        "size": [size.width, size.height],
        "samples": quality.samples,
        "gpu_ms": report.gpu_ms,
        "rays": rays,
        "ran_out_share": rays.ran_out_share(),
        "passes": passes,
        "wall_ms": start.elapsed().as_secs_f64() * 1e3,
        "card": {"name": info.name, "driver": info.driver},
        "check": check,
    });
    read.loaded.tell(&mut data);
    if !read.camera_warnings.is_empty() {
        data["warnings"] = json!(read.camera_warnings);
    }
    if !words.is_empty() {
        data["letters"] = json!(words);
    }
    if let Some(linear_path) = &shot.linear {
        data["linear"] = json!(shown(linear_path));
    }
    if let Some(reason) = focus_off {
        log("speed", reason.to_owned());
        data["focus_off"] = json!(reason);
    }
    Ok(Some(data))
}

/// `20f` is a frame; everything else is a time, which belongs to the first frame at or after it.
fn frame_at(at: &str, time: &FilmTime) -> Result<u32, Error> {
    let frame = match at.strip_suffix('f').map(str::parse::<i64>) {
        Some(Ok(frame)) => frame,
        _ => {
            let when = match at.parse::<f64>() {
                Ok(seconds) if seconds.is_finite() => When::tick(Tick::from_seconds(seconds)),
                _ => When::parse(at)?,
            };
            time.rate.tick_to_frame(when.resolve(&time.strikes)?)
        }
    };
    let inside = |frame: &u32| time.rate.frame_to_tick(i64::from(*frame)) < time.end;
    u32::try_from(frame).ok().filter(inside).ok_or_else(|| {
        let last_f = time.rate.tick_to_frame(time.end) - 1;
        let next = if frame >= 0 {
            let need = time.rate.frame_to_tick(frame + 1).seconds().ceil().max(1.0) as u64;
            format!(
                "the film runs from 0f to {last_f}f ({:.2} s); to lengthen film and shot: rendom clock set end {need} --shots --by NAME",
                time.end.seconds()
            )
        } else {
            format!("the film runs from 0f to {last_f}f")
        };
        Error::new(
            Failure::NotFound,
            "clock.outside",
            format!("\"{at}\" is frame {frame}, outside the film"),
            next,
        )
    })
}

fn ending(format: FileFormat) -> &'static str {
    match format {
        FileFormat::Png8Fast | FileFormat::Png16Small => "png",
        FileFormat::Exr => "exr",
    }
}

/// The file to write: asked for, or `out/f_00020.png`. Its ending must tell what is in it.
fn target(flag: &str, asked: Option<&Path>, frame: u32, format: FileFormat) -> Result<PathBuf, Error> {
    let ending = ending(format);
    let Some(path) = asked else {
        return Ok(PathBuf::from(format!("out/f_{frame:05}.{ending}")));
    };
    let fits = path
        .extension()
        .is_some_and(|own| own.eq_ignore_ascii_case(ending));
    if !fits || path.is_dir() {
        return Err(usage(format!(
            "{flag} {} is not a .{ending} file",
            shown(path)
        )));
    }
    Ok(path.into())
}

/// Writes the picture atomically to its final name.
fn write(frame: rendom_image::Frame, path: &Path, format: FileFormat) -> Result<(), Error> {
    let path = path.to_path_buf();
    let png = |compression| OutputTarget::Png {
        path: path.clone(),
        layer_name: None,
        options: PngWriteOptions {
            compression,
            ..Default::default()
        },
    };
    let target = match format {
        // as `rendom render` packs them, and for the same reason
        FileFormat::Png8Fast | FileFormat::Png16Small => png(PngCompression::Fast),
        FileFormat::Exr => OutputTarget::Exr {
            path: path.clone(),
            options: ExrWriteOptions::default(),
        },
    };
    let job = FrameWriteJob {
        frame,
        targets: vec![target],
    };
    DiskWriteBackend.write_job(&job).map_err(of_output)
}

/// An error of the writer in the words of the envelope.
pub(crate) fn of_output(error: OutputError) -> Error {
    let code = error.code.as_str();
    Error::new(Failure::Engine, code, error.message, error.next_step)
}

/// A check that found something is an error with all findings.
pub(crate) fn good(
    result: CheckResult<FrameIntegrityMetrics>,
) -> Result<CheckResult<FrameIntegrityMetrics>, Error> {
    let findings = result.findings.iter();
    let errors = findings
        .map(|f| Error::new(Failure::Refused, &f.code, &f.message, &f.next_step))
        .collect();
    Error::all(errors).map_or(Ok(result), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    fn fake_error(code: &str, message: &str) -> Error {
        Error::new(Failure::Refused, code, message, "fix it")
    }

    #[test]
    fn pipeline_keeps_answer_order_limits_card_to_two_and_overlaps_packing() {
        let in_flight = AtomicUsize::new(0);
        let peak_in_flight = AtomicUsize::new(0);
        let packing_active = AtomicUsize::new(0);
        let drew_while_packing = AtomicBool::new(false);
        let labels = [
            ("a.json", "26f"),
            ("a.json", "22f"),
            ("a.json", "30f"),
            ("b.json", "26f"),
            ("b.json", "22f"),
            ("b.json", "30f"),
        ];

        let frames = run_pipeline(
            &[3, 3],
            4,
            &mut (),
            |i| labels[i],
            |_, _scene| Ok(()),
            |_, scene, shot| {
                let now = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                peak_in_flight.fetch_max(now, Ordering::AcqRel);
                if packing_active.load(Ordering::Acquire) > 0 {
                    drew_while_packing.store(true, Ordering::Release);
                }
                std::thread::sleep(Duration::from_millis(10));
                Ok((scene, shot))
            },
            |_, started| {
                std::thread::sleep(Duration::from_millis(10));
                if packing_active.load(Ordering::Acquire) > 0 {
                    drew_while_packing.store(true, Ordering::Release);
                }
                in_flight.fetch_sub(1, Ordering::AcqRel);
                Ok(started)
            },
            |_, _| {},
            |scene, shot, drawn, _, _| {
                assert_eq!(drawn, (scene, shot));
                packing_active.fetch_add(1, Ordering::AcqRel);
                // Earlier shots sleep longer so workers finish out of order.
                let idx = scene * 3 + shot;
                std::thread::sleep(Duration::from_millis(60 - (idx as u64) * 8));
                packing_active.fetch_sub(1, Ordering::AcqRel);
                Ok(Some(json!({"scene": scene, "shot": shot, "file": format!("f_{idx}.png")})))
            },
        )
        .unwrap();

        assert_eq!(in_flight.load(Ordering::Acquire), 0);
        assert_eq!(peak_in_flight.load(Ordering::Acquire), GPU_IN_FLIGHT_LIMIT);
        assert!(drew_while_packing.load(Ordering::Acquire), "drawing must overlap with packing");
        let order: Vec<_> = frames
            .iter()
            .map(|v| (v["scene"].as_u64().unwrap(), v["shot"].as_u64().unwrap()))
            .collect();
        assert_eq!(order, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
    }

    #[test]
    fn pipeline_fault_in_start_finishes_earlier_in_flight_shot_and_names_fault() {
        let started_shots = Mutex::new(Vec::new());
        let labels = [("a.json", "0f"), ("a.json", "1f"), ("a.json", "2f")];

        let err = run_pipeline(
            &[3],
            2,
            &mut (),
            |i| labels[i],
            |_, _| Ok(()),
            |_, _, shot| {
                started_shots.lock().unwrap().push(shot);
                if shot == 1 {
                    return Err(fake_error("clock.outside", "outside the film"));
                }
                Ok(shot)
            },
            |_, shot| Ok(shot),
            |_, _| {},
            |_, shot, _, _, _| Ok(Some(json!({"file": format!("out/f_{shot:05}.png")}))),
        )
        .unwrap_err();

        assert_eq!(*started_shots.lock().unwrap(), vec![0, 1]);
        assert_eq!(err.code, "clock.outside");
        assert_eq!(err.message, "a.json at 1f: outside the film");
        assert!(
            err.next.contains("1 of the pictures are written, the last is \"out/f_00000.png\""),
            "{}",
            err.next
        );
    }

    #[test]
    fn pipeline_fault_in_worker_names_earliest_failing_shot_and_stops_later_work() {
        let labels = [
            ("a.json", "0f"),
            ("a.json", "1f"),
            ("a.json", "2f"),
            ("a.json", "3f"),
        ];
        let err = run_pipeline(
            &[4],
            2,
            &mut (),
            |i| labels[i],
            |_, _| Ok(()),
            |_, _, shot| Ok(shot),
            |_, shot| {
                std::thread::sleep(Duration::from_millis(5));
                Ok(shot)
            },
            |_, _| {},
            |_, shot, _, _, stopped| {
                if shot == 0 {
                    return Ok(Some(json!({"file": "out/f_00000.png"})));
                }
                if shot == 1 {
                    std::thread::sleep(Duration::from_millis(20));
                    return Err(fake_error("check.frame_nan_or_inf", "has NaN"));
                }
                if shot == 2 {
                    return Err(fake_error("output.io_error", "later fault"));
                }
                if stopped() {
                    return Ok(None);
                }
                Ok(Some(json!({"file": format!("out/f_{shot:05}.png")})))
            },
        )
        .unwrap_err();

        assert_eq!(err.code, "check.frame_nan_or_inf");
        assert_eq!(err.message, "a.json at 1f: has NaN");
        assert!(
            err.next.contains("1 of the pictures are written, the last is \"out/f_00000.png\""),
            "{}",
            err.next
        );
    }

    #[test]
    fn pipeline_scene_setup_error_respects_earlier_shot_fault() {
        let labels = [("a.json", "0f"), ("b.json", "0f")];
        // When scene 0's shot fails while scene 1 fails to open, scene 0's fault wins.
        let err = run_pipeline(
            &[1, 1],
            2,
            &mut (),
            |i| labels[i],
            |_, scene| {
                if scene == 1 {
                    return Err(fake_error("shader.compile", "bad shader in b"));
                }
                Ok(())
            },
            |_, _, shot| Ok(shot),
            |_, shot| Ok(shot),
            |_, _| {},
            |scene, _, _, _, _| {
                if scene == 0 {
                    std::thread::sleep(Duration::from_millis(25));
                    return Err(fake_error("check.frame_nan_or_inf", "bad pixel in a"));
                }
                Ok(Some(json!({"file": "b.png"})))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "check.frame_nan_or_inf");
        assert_eq!(err.message, "a.json at 0f: bad pixel in a");

        // When scene 0 succeeds and scene 1 fails to open, scene 1's setup error is returned as-is.
        let err = run_pipeline(
            &[1, 1],
            2,
            &mut (),
            |i| labels[i],
            |_, scene| {
                if scene == 1 {
                    return Err(fake_error("shader.compile", "bad shader in b"));
                }
                Ok(())
            },
            |_, _, shot| Ok(shot),
            |_, shot| Ok(shot),
            |_, _| {},
            |_, _, _, _, _| Ok(Some(json!({"file": "a.png"}))),
        )
        .unwrap_err();
        assert_eq!(err.code, "shader.compile");
        assert_eq!(err.message, "bad shader in b");
    }
}
