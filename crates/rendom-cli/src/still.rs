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
use rendom_gpu::{Device, DeviceOptions};
use rendom_output::{
    ExrWriteOptions, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError, OutputTarget,
    PngCompression, PngWriteOptions,
};
use rendom_render::{FileFormat, Film, Experience, Quality, Renderer, for_file};
use rendom_render::shaders::Cost;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

    let mut shaders = Vec::new();
    let mut frames = Vec::new();
    let mut field_acc: Option<(&Read, f64, f64, u64)> = None;
    for read in &reads {
        let before = frames.len();
        shaders.extend(draw_scene(kept, read, asked, &quality, start, many, &mut frames)?);
        if crate::commands::speed::has_distance_field(&read.loaded.scene) {
            let mut ts_ms = 0.0;
            let mut gpu_ms = 0.0;
            let mut count = 0u64;
            for item in &frames[before..] {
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
            match &mut field_acc {
                Some((_, acc_ts, acc_gpu, acc_n)) => {
                    *acc_ts += ts_ms;
                    *acc_gpu += gpu_ms;
                    *acc_n += count;
                }
                None => field_acc = Some((read, ts_ms, gpu_ms, count)),
            }
        }
    }
    kept.shaders = shaders;
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    log("cli", format!("{wall_ms:.0} ms in all"));
    let mut data = match many {
        false => frames.remove(0),
        true => json!({"frames": frames, "wall_ms": wall_ms}),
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
    Ok(Read { path, loaded, time, shots })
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

/// Draws what is asked of one scene. `start` is the start of the program, `many` says that this picture is not
/// the only one. Gives the files of the film's own shaders.
fn draw_scene(
    kept: &mut Kept,
    read: &Read,
    asked: &Asked,
    quality: &Quality,
    start: Instant,
    many: bool,
    done: &mut Vec<Value>,
) -> Result<Vec<PathBuf>, Error> {
    let film = Film {
        scene: &read.loaded.scene,
        time: &read.time.time,
        folder: read.path.parent().unwrap_or(Path::new(".")),
    };
    let gpu = &kept.gpu()?;
    let mut renderer = Renderer::new(gpu, film, quality)?;
    if let Some(experience) = kept.experience.take() {
        renderer.know(experience);
    }
    for note in renderer.notes() {
        log("bake", note.clone());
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
    for shot in &read.shots {
        // of several, each tells its own time, and the answer the whole
        let start = if many { Instant::now() } else { start };
        let data = draw_shot(gpu, &mut renderer, read, shot, asked, quality, start);
        let data = data.map_err(|mut error| {
            if many {
                error.message = format!("{} at {}: {}", shown(read.path), shot.at, error.message);
            }
            if let Some(last) = done.last() {
                let count = done.len();
                error.next += &format!("; {count} of the pictures are written, the last is {}", last["file"]);
            }
            error
        })?;
        done.push(data);
    }
    kept.experience = Some(renderer.experience());
    Ok(own)
}

/// Draws, checks and writes one picture and tells about it.
fn draw_shot(
    gpu: &Device,
    renderer: &mut Renderer,
    read: &Read,
    shot: &Shot,
    asked: &Asked,
    quality: &Quality,
    start: Instant,
) -> Result<Value, Error> {
    let (time, frame) = (&read.time.time, shot.frame);
    let open = time.rate.frame_to_tick(i64::from(frame));
    let started = renderer.start(frame)?;
    let drawn = renderer.finish(started)?;
    let report = &drawn.report;
    log(
        "graph",
        format!(
            "{} passes, {:.2} ms on the card",
            report.passes.len(),
            report.gpu_ms
        ),
    );
    let size = drawn.frame.size();
    let expected = IntegrityConfig {
        expected_size: Some(size),
        ..Default::default()
    };
    // Before the file: only here a value that is no number can still be seen.
    good(check_frame(&drawn.frame, expected))?;
    let ready = for_file(&drawn, quality.file)?;
    let linear_ready = shot
        .linear
        .as_ref()
        .map(|_| for_file(&drawn, FileFormat::Exr))
        .transpose()?;
    log(
        "render",
        format!("frame {frame} with {} samples", quality.samples),
    );
    let names: Vec<&str> = ready.layers().iter().map(|layer| layer.name()).collect();
    log("image", format!("{size}, layers {}", names.join(", ")));
    write(ready, &shot.out, quality.file)?;
    log("output", format!("wrote {}", shown(&shot.out)));
    let metadata = drawn.frame.metadata();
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
    let info = gpu.info();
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
        "rays": drawn.rays,
        "ran_out_share": drawn.rays.ran_out_share(),
        "passes": passes,
        "wall_ms": start.elapsed().as_secs_f64() * 1e3,
        "card": {"name": info.name, "driver": info.driver},
        "check": check,
    });
    read.loaded.tell(&mut data);
    let folder = read.path.parent().unwrap_or(Path::new("."));
    let words = crate::letters::judge(&read.loaded.scene, time, folder, open, &drawn)?;
    if !words.is_empty() {
        data["letters"] = json!(words);
    }
    if let Some(linear_path) = &shot.linear {
        data["linear"] = json!(shown(linear_path));
    }
    Ok(data)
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

/// Hands the frame to the writer and waits until the file has its final name.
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
    let writer = FrameWriter::new(FrameWriterConfig {
        workers: 1,
        max_waiting_frames: 1,
    });
    let job = FrameWriteJob {
        frame,
        targets: vec![target],
    };
    writer
        .and_then(|writer| writer.submit(job)?.wait().and_then(|()| writer.finish()))
        .map(|_| ())
        .map_err(of_output)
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
