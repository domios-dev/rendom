//! `rendom frame`: one checked picture.
//!
//! It goes the whole way each time: scene and time file, state, card, check, file, check. The
//! picture is on disk under its name only if every step was good.

use rendom_check::{
    CheckResult, FrameIntegrityMetrics, IntegrityConfig, check_frame, check_frame_file,
};
use rendom_core::{Envelope, Error, Failure, FilmTime, Tick, When};
use rendom_gpu::{Device, DeviceOptions};
use rendom_output::{
    ExrWriteOptions, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError, OutputTarget,
    PngCompression, PngWriteOptions,
};
use rendom_render::{FileFormat, Film, Quality, Renderer, for_file};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "rendom frame --scene FILE --at 20f|1.5|box.hit+0.2 [--time FILE] \
                     [--quality draft|look|final] [--samples N] [--out FILE] [--linear FILE]";

/// Takes `frame ...`.
pub fn run(words: &[String]) -> crate::Answer {
    let (first, rest) = words.split_first()?;
    (first == "frame").then(|| Envelope {
        command: "frame".into(),
        result: Asked::read(rest).and_then(|asked| draw(&asked)),
    })
}

/// The words of the command.
struct Asked {
    scene: PathBuf,
    time: PathBuf,
    at: String,
    quality: String,
    samples: Option<u32>,
    out: Option<PathBuf>,
    linear: Option<PathBuf>,
}

fn usage(message: String) -> Error {
    Error::new(Failure::Usage, "cli.usage", message, USAGE)
}

impl Asked {
    fn read(words: &[String]) -> Result<Self, Error> {
        let (mut scene, mut time, mut at, mut quality, mut samples, mut out, mut linear) =
            (None, None, None, None, None, None, None);
        let mut words = words.iter();
        while let Some(word) = words.next() {
            let place = match word.as_str() {
                "--scene" => &mut scene,
                "--time" => &mut time,
                "--at" => &mut at,
                "--quality" => &mut quality,
                "--samples" => &mut samples,
                "--out" => &mut out,
                "--linear" => &mut linear,
                "--json" => continue, // the answer is always JSON
                _ => return Err(usage(format!("unknown word \"{word}\""))),
            };
            let value = words.next().filter(|value| !value.starts_with("--"));
            let value = value.ok_or_else(|| usage(format!("{word} needs a value")))?;
            if place.replace(value.clone()).is_some() {
                return Err(usage(format!("{word} stands there twice")));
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
        let scene = PathBuf::from(scene.ok_or_else(|| usage("--scene is missing".into()))?);
        Ok(Self {
            time: time.map_or_else(|| scene.with_file_name("time.json"), PathBuf::from),
            scene,
            at: at.ok_or_else(|| usage("--at is missing".into()))?,
            quality: quality.unwrap_or_else(|| Quality::DEFAULT.into()),
            samples,
            out: out.map(PathBuf::from),
            linear: linear.map(PathBuf::from),
        })
    }
}

/// One line on standard error for each crate, written when its work is done.
fn log(who: &str, what: String) {
    eprintln!("{who:7} {what}");
}

fn draw(asked: &Asked) -> Result<(Value, Vec<String>), Error> {
    let start = Instant::now();
    let read_time = || FilmTime::read(&shown(&asked.time), &text(&asked.time)?);
    let loaded = crate::load::scene(&asked.scene, || Ok(read_time()?.strikes))?;
    let scene = &loaded.scene;
    log(
        "scene",
        format!("read {}: {}", shown(&asked.scene), loaded.words()),
    );
    let time = read_time()?;
    if let Some(err) = Error::all(scene.check_time(&time)) {
        return Err(err);
    }
    let frame = frame_at(&asked.at, &time)?;
    let open = time.rate.frame_to_tick(i64::from(frame));
    log(
        "core",
        format!("\"{}\" is frame {frame}, tick {}", asked.at, open.0),
    );
    let mut quality = Quality::named(&asked.quality)?;
    if let Some(samples) = asked.samples {
        quality.samples = samples;
    }
    let out = target("--out", asked.out.as_deref(), frame, quality.file)?;
    let linear = asked
        .linear
        .as_deref()
        .map(|path| target("--linear", Some(path), frame, FileFormat::Exr))
        .transpose()?;

    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let info = gpu.info();
    log("gpu", format!("{}, driver {}", info.name, info.driver));
    let folder = asked.scene.parent().unwrap_or(Path::new("."));
    let film = Film {
        scene,
        time: &time,
        folder,
    };
    let mut renderer = Renderer::new(&gpu, film, &quality)?;
    // there is no next frame that could use it
    renderer.remember(0);
    let shaders = renderer.shaders();
    log("shader", format!("compiled from {} files", shaders.len()));
    let of_motion = shaders
        .iter()
        .filter(|(path, _)| path.starts_with("motion/"));
    let of_motion: Vec<&str> = of_motion.map(|(path, _)| path.as_str()).collect();
    log(
        "motion",
        format!("operators in use: {}", of_motion.join(", ")),
    );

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
    let linear_ready = linear
        .as_ref()
        .map(|_| for_file(&drawn, FileFormat::Exr))
        .transpose()?;
    log(
        "render",
        format!("frame {frame} with {} samples", quality.samples),
    );
    let names: Vec<&str> = ready.layers().iter().map(|layer| layer.name()).collect();
    log("image", format!("{size}, layers {}", names.join(", ")));
    write(ready, &out, quality.file)?;
    log("output", format!("wrote {}", shown(&out)));
    let metadata = drawn.frame.metadata();
    let check = good(check_frame_file(&out, Some(frame), metadata.tick, expected))?;
    if let (Some(linear_path), Some(linear_ready)) = (&linear, linear_ready) {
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
    log(
        "cli",
        format!("{:.0} ms in all", start.elapsed().as_secs_f64() * 1e3),
    );

    let passes = report.passes.iter();
    let passes: Vec<Value> = passes
        .map(|pass| json!({"name": pass.name, "ms": pass.ms, "runs": pass.runs}))
        .collect();
    let mut data = json!({
        "file": shown(&out),
        "frame": frame,
        "tick": open.0,
        "seconds": open.seconds(),
        "shot": metadata.shot,
        "scene": shown(&asked.scene),
        "time": shown(&asked.time),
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
    loaded.tell(&mut data);
    if let Some(linear_path) = &linear {
        data["linear"] = json!(shown(linear_path));
    }
    Ok((data, Vec::new()))
}

/// A path as people and shells read it.
fn shown(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn text(path: &Path) -> Result<String, Error> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        let kind = match error.kind() {
            std::io::ErrorKind::NotFound => Failure::NotFound,
            _ => Failure::Engine,
        };
        let message = format!("{} cannot be read: {error}", shown(path));
        Error::new(
            kind,
            "cli.no_file",
            message,
            format!("correct the path; {USAGE}"),
        )
    })?;
    // Some Windows editors put this mark in front.
    Ok(text.trim_start_matches('\u{feff}').to_owned())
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
        Error::new(
            Failure::NotFound,
            "clock.outside",
            format!("\"{at}\" is frame {frame}, outside the film"),
            format!(
                "the film runs from 0f to {}f",
                time.rate.tick_to_frame(time.end) - 1
            ),
        )
    })
}

/// The file to write: asked for, or `out/f_00020.png`. Its ending must tell what is in it.
fn target(flag: &str, asked: Option<&Path>, frame: u32, format: FileFormat) -> Result<PathBuf, Error> {
    let ending = match format {
        FileFormat::Png8Fast | FileFormat::Png16Small => "png",
        FileFormat::Exr => "exr",
    };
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
        FileFormat::Png8Fast => png(PngCompression::Fast),
        FileFormat::Png16Small => png(PngCompression::Best),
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
