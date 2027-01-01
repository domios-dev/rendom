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
use rendom_core::{Digest, Envelope, Error, Failure, FilmTime, Tick, When};
use rendom_gpu::{Device, DeviceInfo, DeviceOptions};
use rendom_output::{
    DiskWriteBackend, ExrWriteOptions, FrameWriteJob, OutputError, OutputTarget, PngCompression,
    PngWriteOptions, WriteBackend, encode_png_to_writer, write_atomically,
};
use rendom_render::{Cache, CacheStats, Drawn, FileFormat, Quality, Renderer, View, for_file};
use rendom_render::shaders::Cost;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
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
                     [--quality NAME] [--view NAME] [--samples N] [--out FILE] [--linear FILE]";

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

/// The words of the command, of `rendom watch`, and of `rendom serve`.
pub(crate) struct Asked {
    /// At least one, each drawn at every moment.
    pub scenes: Vec<PathBuf>,
    pub time: Option<PathBuf>,
    /// At least one, as written.
    pub at: Vec<String>,
    pub quality: String,
    pub view: View,
    pub samples: Option<u32>,
    pub out: Option<PathBuf>,
    pub linear: Option<PathBuf>,
}

struct CachedScene {
    scene_digest: Digest,
    time_path: PathBuf,
    time_digest: Digest,
    explicit_time: Option<PathBuf>,
    loaded: Arc<Loaded>,
    time: Arc<LoadedTime>,
    snapshot: rendom_scene::Snapshot,
    camera_warnings: Vec<Error>,
}

/// What stays between the pictures of one program (`frame`, `watch`, `serve`).
#[derive(Default)]
pub(crate) struct Kept {
    /// Opened for the first picture, when nothing can be wrong with the words any more.
    gpu: Option<Device>,
    /// Resident GPU mesh/BLAS, shader kernel, mesh skin, picture, and runner buffer cache.
    cache: Cache,
    /// Cached parsed scenes keyed by normalized path, verified by raw content digest on reload.
    scenes: HashMap<PathBuf, CachedScene>,
    /// The files of the film's own shaders in the last picture.
    pub shaders: Vec<PathBuf>,
    /// True for one-shot `rendom frame` runs so multi-frame `.glb`s decode only requested moments.
    lazy_moments: bool,
    /// Suppresses per-frame progress lines on stderr (used by `rendom serve` unless `--verbose`).
    pub quiet: bool,
}

/// Detailed timings and cache reuse report for one `rendom serve` request.
pub(crate) struct ServedResult {
    pub data: Value,
    pub timings: Value,
    pub reloaded: Value,
}

/// Warmup report emitted by `rendom serve` once the GPU, shaders, meshes, and BLASes are resident.
pub(crate) struct WarmReport {
    pub scene: String,
    pub time: String,
    pub quality: String,
    pub samples: u32,
    pub card: Value,
    pub shaders: usize,
    pub wall_ms: f64,
    pub stats: CacheStats,
}

impl Kept {
    /// The card; the first time it is opened and tells its name.
    pub(crate) fn gpu(&mut self) -> Result<Device, Error> {
        if let Some(gpu) = &self.gpu {
            return Ok(gpu.clone());
        }
        let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
        let info = gpu.info();
        self.log("gpu", format!("{}, driver {}", info.name, info.driver));
        self.gpu = Some(gpu.clone());
        Ok(gpu)
    }

    fn log(&self, who: &str, what: String) {
        log_if(!self.quiet, who, what);
    }

    /// Drops cached GPU resources after `gpu.device_lost`.
    pub(crate) fn clear_gpu(&mut self) {
        self.gpu = None;
        self.cache.clear();
    }
}

fn scene_cache_key(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        PathBuf::from(abs.to_string_lossy().replace('\\', "/").to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        abs
    }
}

fn resolve_time_path(scene: &Path, explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let clock = scene.with_file_name("clock.json");
    if clock.exists() {
        clock
    } else {
        scene.with_file_name("time.json")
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
        let mut view = None;
        let mut words = words.iter();
        while let Some(word) = words.next() {
            let place = match word.as_str() {
                "--scene" | "--at" => None,
                "--time" => Some(&mut time),
                "--quality" => Some(&mut quality),
                "--view" => Some(&mut view),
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
            view: view.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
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
fn log_if(verbose: bool, who: &str, what: String) {
    if verbose {
        eprintln!("{who:7} {what}");
    }
}

/// A scene with its times, and what is to be drawn of it.
struct Read<'a> {
    path: &'a Path,
    loaded: Arc<Loaded>,
    time: Arc<LoadedTime>,
    snapshot: rendom_scene::Snapshot,
    shots: Vec<Shot>,
    camera_warnings: Vec<Error>,
}

#[derive(Default)]
struct FinishTimings {
    check_in_ms: f64,
    pack_ms: f64,
    write_ms: f64,
    check_file_ms: f64,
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
    let mut kept = Kept { lazy_moments: true, ..Kept::default() };
    let data = draw_on(asked, &mut kept)?;
    Ok((data, Vec::new()))
}

/// Warms the GPU, shaders, meshes, BLASes, and scene cache once at `rendom serve` startup.
pub(crate) fn warm_scene(
    scene_path: &Path,
    explicit_time: Option<&Path>,
    quality_name: &str,
    samples: Option<u32>,
    kept: &mut Kept,
) -> Result<WarmReport, Error> {
    let start = Instant::now();
    let mut quality = Quality::named(quality_name)?;
    if let Some(n) = samples {
        quality.samples = n;
    }
    let (loaded, time, snapshot, camera_warnings, _, _) = load_scene_cached(scene_path, explicit_time, kept, true)?;
    let scene_quality = quality.clone().for_frame(loaded.scene.frame);
    let read = Read {
        path: scene_path,
        loaded,
        time,
        snapshot,
        shots: Vec::new(),
        camera_warnings,
    };
    let gpu = kept.gpu()?;
    let card_info = gpu.info().clone();
    let (mut renderer, own) = open_scene(&gpu, kept, &read, &scene_quality)?;
    let shader_count = renderer.shaders().len();
    let stats = renderer.cache_stats();
    renderer.recycle(&gpu, &mut kept.cache);
    kept.shaders = own;
    Ok(WarmReport {
        scene: shown(scene_path),
        time: shown(&read.time.path),
        quality: quality_name.to_owned(),
        samples: scene_quality.samples,
        card: json!({"name": card_info.name, "driver": card_info.driver}),
        shaders: shader_count,
        wall_ms: start.elapsed().as_secs_f64() * 1e3,
        stats,
    })
}

/// Draws all that is asked and gives the answer (used by `rendom frame` and `rendom watch`).
pub(crate) fn draw_on(asked: &Asked, kept: &mut Kept) -> Result<Value, Error> {
    draw_with_options(asked, kept, true, false).map(|r| r.data)
}

/// Draws all that is asked for `rendom serve`, returning timing and cache-reuse telemetry.
pub(crate) fn draw_served(asked: &Asked, kept: &mut Kept, reload: bool) -> Result<ServedResult, Error> {
    draw_with_options(asked, kept, reload, true)
}

fn draw_with_options(
    asked: &Asked,
    kept: &mut Kept,
    reload: bool,
    use_scene_cache: bool,
) -> Result<ServedResult, Error> {
    let start = Instant::now();
    let mut reloaded_scene = false;
    let mut reloaded_time = false;
    let verbose = !kept.quiet;
    let mut reads = Vec::with_capacity(asked.scenes.len());
    for scene in &asked.scenes {
        let (r, rs, rt) = if use_scene_cache {
            read_cached(asked, scene, kept, reload)?
        } else {
            (read(asked, scene, verbose)?, true, true)
        };
        reloaded_scene |= rs;
        reloaded_time |= rt;
        reads.push(r);
    }
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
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
    let mut open_ms = 0.0;
    let mut draw_wall_ms = 0.0;
    let mut gpu_ms_total = 0.0;
    let mut finish_timings = FinishTimings::default();
    let mut stats_total = CacheStats::default();
    let mut data = if !many {
        let read = &reads[0];
        let shot = &read.shots[0];
        let scene_quality = quality.clone().for_frame(read.loaded.scene.frame);
        let t_open = Instant::now();
        let (mut renderer, own) = open_scene(&gpu, kept, read, &scene_quality)?;
        renderer.set_view(asked.view)?;
        open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        shaders.extend(own);
        let t_draw = Instant::now();
        let started = renderer.start(shot.frame)?;
        let drawn = renderer.finish(started)?;
        draw_wall_ms = t_draw.elapsed().as_secs_f64() * 1e3;
        gpu_ms_total = drawn.report.gpu_ms;
        log_graph(&drawn, verbose);
        stats_total = renderer.cache_stats();
        renderer.recycle(&gpu, &mut kept.cache);
        let (data, ft) = finish_shot(
            &card_info,
            read,
            shot,
            asked,
            &scene_quality,
            drawn,
            start,
            !use_scene_cache,
            verbose,
            || false,
        )?
        .expect("single picture is never stopped");
        finish_timings = ft;
        kept.shaders = shaders;
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        kept.log("cli", format!("{wall_ms:.0} ms in all"));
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
        let mut state = (kept, &mut shaders, &mut stats_total, &mut open_ms, &mut draw_wall_ms, &mut gpu_ms_total);
        let frames = run_pipeline(
            &scene_counts,
            workers,
            &mut state,
            |index| (labels[index].0.as_str(), labels[index].1.as_str()),
            |(kept, shaders, _, open_ms, ..), scene_idx| {
                let t_open = Instant::now();
                let (mut renderer, own) = open_scene(&gpu, kept, &reads[scene_idx], &qualities[scene_idx])?;
                renderer.set_view(asked.view)?;
                **open_ms += t_open.elapsed().as_secs_f64() * 1e3;
                shaders.extend(own);
                Ok(renderer)
            },
            |renderer, scene_idx, shot_idx| renderer.start(reads[scene_idx].shots[shot_idx].frame),
            |renderer, started| {
                let t_draw = Instant::now();
                let drawn = renderer.finish(started)?;
                log_graph(&drawn, verbose);
                Ok((drawn, t_draw.elapsed().as_secs_f64() * 1e3))
            },
            |(kept, _, stats_total, ..), mut renderer| {
                let s = renderer.cache_stats();
                stats_total.shaders_cached += s.shaders_cached;
                stats_total.shaders_compiled += s.shaders_compiled;
                stats_total.meshes_cached += s.meshes_cached;
                stats_total.meshes_loaded += s.meshes_loaded;
                stats_total.blas_cached += s.blas_cached;
                stats_total.blas_built += s.blas_built;
                stats_total.meshes_bundle_hit |= s.meshes_bundle_hit;
                stats_total.skins_cached |= s.skins_cached;
                stats_total.pictures_cached += s.pictures_cached;
                stats_total.pictures_loaded += s.pictures_loaded;
                renderer.recycle(&gpu, &mut kept.cache);
            },
            |scene_idx, shot_idx, (drawn, _), shot_start, stopped| {
                Ok(finish_shot(
                    &card_info,
                    &reads[scene_idx],
                    &reads[scene_idx].shots[shot_idx],
                    asked,
                    &qualities[scene_idx],
                    drawn,
                    shot_start,
                    !use_scene_cache,
                    verbose,
                    stopped,
                )?
                .map(|(v, _)| v))
            },
        )?;
        let (kept, ..) = state;
        kept.shaders = shaders;
        for f in &frames {
            gpu_ms_total += f["gpu_ms"].as_f64().unwrap_or(0.0);
        }
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        kept.log("cli", format!("{wall_ms:.0} ms in all"));
        json!({"frames": frames, "wall_ms": wall_ms})
    };
    let items = data["frames"].as_array().map_or_else(|| std::slice::from_ref(&data), Vec::as_slice);
    let mut notes = Vec::new();
    let mut offset = 0;
    for read in &reads {
        let count = read.shots.len();
        let frames = items.get(offset..offset + count).unwrap_or_default();
        offset += count;
        let total = frames.iter().filter_map(|row| row["gpu_ms"].as_f64()).sum();
        let trace_shadow = frames.iter().flat_map(|row| row["passes"].as_array().into_iter().flatten())
            .filter(|pass| matches!(pass["name"].as_str(), Some("trace" | "shadow")))
            .filter_map(|pass| pass["ms"].as_f64()).sum();
        if let Some(note) = crate::commands::speed::field_note(
            &read.loaded.scene, read.path, trace_shadow, total, frames.len() as u64,
        ) {
            notes.push(note);
        }
    }
    if !notes.is_empty() {
        let note = notes.join(" | ");
        log_if(verbose, "speed", note.clone());
        data["note"] = json!(note);
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let timings = json!({
        "load_ms": load_ms,
        "open_ms": open_ms,
        "gpu_ms": gpu_ms_total,
        "draw_wall_ms": draw_wall_ms,
        "check_in_ms": finish_timings.check_in_ms,
        "pack_ms": finish_timings.pack_ms,
        "write_ms": finish_timings.write_ms,
        "check_file_ms": finish_timings.check_file_ms,
        "wall_ms": wall_ms,
    });
    let reloaded = json!({
        "scene": reloaded_scene,
        "time": reloaded_time,
        "shaders_compiled": stats_total.shaders_compiled,
        "shaders_cached": stats_total.shaders_cached,
        "meshes_loaded": stats_total.meshes_loaded,
        "meshes_cached": stats_total.meshes_cached,
        "blas_built": stats_total.blas_built,
        "blas_cached": stats_total.blas_cached,
        "meshes_bundle_hit": stats_total.meshes_bundle_hit,
        "skins_cached": stats_total.skins_cached,
        "pictures_loaded": stats_total.pictures_loaded,
        "pictures_cached": stats_total.pictures_cached,
    });
    Ok(ServedResult {
        data,
        timings,
        reloaded,
    })
}

fn load_scene_cached(
    path: &Path,
    explicit_time: Option<&Path>,
    kept: &mut Kept,
    reload: bool,
) -> Result<(Arc<Loaded>, Arc<LoadedTime>, rendom_scene::Snapshot, Vec<Error>, bool, bool), Error> {
    let key = scene_cache_key(path);
    let explicit_owned = explicit_time.map(Path::to_path_buf);
    if !reload
        && let Some(cached) = kept.scenes.get(&key)
        && cached.explicit_time == explicit_owned
    {
        return Ok((
            cached.loaded.clone(),
            cached.time.clone(),
            cached.snapshot.clone(),
            cached.camera_warnings.clone(),
            false,
            false,
        ));
    }
    let scene_bytes = std::fs::read(path).ok();
    let time_path = resolve_time_path(path, explicit_time);
    let time_bytes = std::fs::read(&time_path).ok();
    if let (Some(sb), Some(tb), Some(cached)) = (&scene_bytes, &time_bytes, kept.scenes.get(&key)) {
        let sd = Digest::of(sb);
        let td = Digest::of(tb);
        if cached.scene_digest == sd
            && cached.time_digest == td
            && cached.time_path == time_path
            && cached.explicit_time == explicit_owned
        {
            return Ok((
                cached.loaded.clone(),
                cached.time.clone(),
            cached.snapshot.clone(),
                cached.camera_warnings.clone(),
                false,
                false,
            ));
        }
    }
    let read_time = || load_time(Some(path), explicit_time, USAGE);
    let loaded = Arc::new(crate::load::scene(path, || Ok(read_time()?.time.strikes))?);
    kept.log("scene", format!("read {}: {}", shown(path), loaded.words()));
    let time = Arc::new(read_time()?);
    if let Some(err) = Error::all(loaded.scene.check_time(&time.time)) {
        return Err(err);
    }
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(&loaded.scene, &time.time, folder, Some(path))?;
    let camera_warnings = crate::commands::form::camera_bake_warnings(&loaded.scene, &time.time.strikes, folder, path);
    let sd = scene_bytes
        .as_deref()
        .map(Digest::of)
        .unwrap_or_else(|| Digest::of(b""));
    let td = std::fs::read(&time.path)
        .map(|b| Digest::of(&b))
        .unwrap_or_else(|_| Digest::of(b""));
    let prev = kept.scenes.insert(
        key,
        CachedScene {
            scene_digest: sd,
            time_path: time.path.clone(),
            time_digest: td,
            explicit_time: explicit_owned,
            loaded: loaded.clone(),
            time: time.clone(),
            snapshot: snapshot.clone(),
            camera_warnings: camera_warnings.clone(),
        },
    );
    let reloaded_scene = prev.as_ref().is_none_or(|p| p.scene_digest != sd);
    let reloaded_time = prev.as_ref().is_none_or(|p| p.time_digest != td || p.time_path != time.path);
    Ok((loaded, time, snapshot, camera_warnings, reloaded_scene, reloaded_time))
}

fn read_cached<'a>(
    asked: &Asked,
    path: &'a Path,
    kept: &mut Kept,
    reload: bool,
) -> Result<(Read<'a>, bool, bool), Error> {
    let (loaded, time, snapshot, camera_warnings, reloaded_scene, reloaded_time) =
        load_scene_cached(path, asked.time.as_deref(), kept, reload)?;
    let shots = resolve_shots(asked, &time.time, !kept.quiet)?;
    Ok((
        Read {
            path,
            loaded,
            time,
            snapshot,
            shots,
            camera_warnings,
        },
        reloaded_scene,
        reloaded_time,
    ))
}

fn resolve_shots(asked: &Asked, time: &FilmTime, verbose: bool) -> Result<Vec<Shot>, Error> {
    let mut shots: Vec<Shot> = Vec::new();
    for at in &asked.at {
        let frame = frame_at(at, time)?;
        let tick = time.rate.frame_to_tick(i64::from(frame));
        log_if(verbose, "core", format!("\"{at}\" is frame {frame}, tick {}", tick.0));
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
    Ok(shots)
}

/// Reads a scene and its times and finds the frames, all without the card.
fn read<'a>(asked: &Asked, path: &'a Path, verbose: bool) -> Result<Read<'a>, Error> {
    let read_time = || load_time(Some(path), asked.time.as_deref(), USAGE);
    let loaded = Arc::new(crate::load::scene(path, || Ok(read_time()?.time.strikes))?);
    log_if(verbose, "scene", format!("read {}: {}", shown(path), loaded.words()));
    let time = Arc::new(read_time()?);
    if let Some(err) = Error::all(loaded.scene.check_time(&time.time)) {
        return Err(err);
    }
    let shots = resolve_shots(asked, &time.time, verbose)?;
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(&loaded.scene, &time.time, folder, Some(path))?;
    let camera_warnings = crate::commands::form::camera_bake_warnings(&loaded.scene, &time.time.strikes, folder, path);
    Ok(Read { path, loaded, time, snapshot, shots, camera_warnings })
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
    let film = read.snapshot.film();
    let mut renderer = if kept.lazy_moments && !read.shots.is_empty() {
        let intervals = crate::load::frame_tick_intervals(
            &read.loaded.scene,
            &read.time.time,
            read.shots.iter().map(|shot| shot.frame),
        );
        rendom_render::with_moment_ticks(&intervals, || {
            Renderer::new_with_cache(gpu, film, quality, &mut kept.cache)
        })?
    } else {
        Renderer::new_with_cache(gpu, film, quality, &mut kept.cache)?
    };
    for note in renderer.notes() {
        kept.log("bake", note.clone());
    }
    for warning in renderer.warnings() {
        let place = warning
            .place
            .as_ref()
            .map(|p| format!("{}:{}: ", p.file, p.line))
            .unwrap_or_default();
        kept.log("shader", format!("warning: {place}{}", warning.message));
    }
    if let Some(warning) = crate::commands::form::left_out_warning(&read.loaded.scene, quality.way) {
        kept.log("picture", format!("warning: {} ({})", warning.message, warning.next));
    }
    for warning in &read.camera_warnings {
        kept.log("mesh", format!("warning: {} ({})", warning.message, warning.next));
    }
    if read.shots.len() == 1 {
        // there is no next frame that could use it
        renderer.remember(0);
    }
    let shaders = renderer.shaders();
    if !kept.quiet {
        kept.log("shader", format!("{}, from {} files", cost_of(renderer.costs()), shaders.len()));
        let of_motion = shaders
            .iter()
            .filter(|(path, _)| path.starts_with("motion/"));
        let of_motion: Vec<&str> = of_motion.map(|(path, _)| path.as_str()).collect();
        kept.log(
            "motion",
            format!("operators in use: {}", of_motion.join(", ")),
        );
    }
    let own = shaders.iter().filter_map(|(path, _)| path.strip_prefix("film/"));
    let own: Vec<PathBuf> = own.map(|path| film.folder.join(path)).collect();
    Ok((renderer, own))
}

fn log_graph(drawn: &Drawn, verbose: bool) {
    let report = &drawn.report;
    log_if(
        verbose,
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
    sync_to_disk: bool,
    verbose: bool,
    stopped: impl Fn() -> bool,
) -> Result<Option<(Value, FinishTimings)>, Error> {
    let (time, frame) = (&read.time.time, shot.frame);
    let open = time.rate.frame_to_tick(i64::from(frame));
    let size = drawn.frame.size();
    let expected = IntegrityConfig {
        expected_size: Some(size),
        ..Default::default()
    };
    let is_png = matches!(quality.file, FileFormat::Png8Fast | FileFormat::Png16Small);
    // Before the file: only here a value that is no number can still be seen.
    // Run in-memory integrity check concurrently with packing + PNG encoding so CPU work overlaps;
    // nothing is written to disk unless the in-memory check passes.
    let t0 = Instant::now();
    let (check_res, pack_res) = std::thread::scope(|scope| {
        let pack_handle = scope.spawn(|| {
            let tp = Instant::now();
            let ready = for_file(&drawn, quality.file)?;
            let linear_ready = shot
                .linear
                .as_ref()
                .map(|_| for_file(&drawn, FileFormat::Exr))
                .transpose()?;
            let pack_ms = tp.elapsed().as_secs_f64() * 1e3;
            let encoded_png = if is_png {
                let color = ready.color().ok_or_else(|| {
                    Error::new(
                        Failure::Engine,
                        "output.missing_layer",
                        "packed PNG frame has no color layer",
                        "report this engine error",
                    )
                })?;
                let mut bytes = Vec::with_capacity(
                    (size.width as usize * size.height as usize * 6).min(16 * 1024 * 1024),
                );
                let opts = PngWriteOptions {
                    compression: PngCompression::Fast,
                    sync_to_disk,
                };
                encode_png_to_writer(&mut bytes, color.image(), opts, Some(&shot.out))
                    .map_err(of_output)?;
                Some(bytes)
            } else {
                None
            };
            Ok::<_, Error>((ready, linear_ready, encoded_png, pack_ms))
        });
        let checked = good(check_frame(&drawn.frame, expected));
        let check_in_ms = t0.elapsed().as_secs_f64() * 1e3;
        let packed = pack_handle.join().expect("pack thread panicked");
        ((checked, check_in_ms), packed)
    });
    let (checked, check_in_ms) = check_res;
    checked?;
    if stopped() {
        return Ok(None);
    }
    let (ready, linear_ready, encoded_png, pack_ms) = pack_res?;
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
    // Free the float32 layers before writing and re-reading the file.
    drop((raw_frame, picture));
    if stopped() {
        return Ok(None);
    }
    log_if(
        verbose,
        "render",
        format!("frame {frame} with {} samples", quality.samples),
    );
    if verbose {
        let names: Vec<&str> = ready.layers().iter().map(|layer| layer.name()).collect();
        log_if(true, "image", format!("{size}, layers {}", names.join(", ")));
    }
    let t2 = Instant::now();
    if let Some(png_bytes) = encoded_png {
        use std::io::Write;
        write_atomically(&shot.out, sync_to_disk, |file| {
            file.write_all(&png_bytes)
                .map_err(|e| OutputError::from_io(e, &shot.out, "write encoded PNG bytes"))
        })
        .map_err(of_output)?;
    } else {
        write(ready, &shot.out, quality.file)?;
    }
    log_if(verbose, "output", format!("wrote {}", shown(&shot.out)));
    let write_ms = t2.elapsed().as_secs_f64() * 1e3;
    let t3 = Instant::now();
    let check = good(check_frame_file(&shot.out, Some(frame), metadata.tick, expected))?;
    if let (Some(linear_path), Some(linear_ready)) = (&shot.linear, linear_ready) {
        write(linear_ready, linear_path, FileFormat::Exr)?;
        log_if(verbose, "output", format!("wrote {}", shown(linear_path)));
        good(check_frame_file(
            linear_path,
            Some(frame),
            metadata.tick,
            expected,
        ))?;
    }
    let check_file_ms = t3.elapsed().as_secs_f64() * 1e3;
    log_if(verbose, "check", format!("{}: good", check.check));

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
        "view": asked.view.name(),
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
    let left_out = crate::commands::form::left_out_warning(&read.loaded.scene, quality.way);
    let warnings: Vec<&Error> = read.camera_warnings.iter().chain(&left_out).collect();
    if !warnings.is_empty() {
        data["warnings"] = json!(warnings);
    }
    if !words.is_empty() {
        data["letters"] = json!(words);
    }
    if let Some(linear_path) = &shot.linear {
        data["linear"] = json!(shown(linear_path));
    }
    if let Some(reason) = focus_off {
        log_if(verbose, "speed", reason.to_owned());
        data["focus_off"] = json!(reason);
    }
    Ok(Some((
        data,
        FinishTimings {
            check_in_ms,
            pack_ms,
            write_ms,
            check_file_ms,
        },
    )))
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
