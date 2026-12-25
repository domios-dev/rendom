//! `rendom film check`: automated integrity, exposure, still-stretch, brightness-jump,
//! and damaged-region checks over rendered frame sequences (`rendom-check`).
//!
//! Cuts, strikes and held steps of all scenes of the film are no jumps. Frames that were drawn at
//! other times than the scenes have now are named as such before anything is compared.

use crate::commands::{
    default_job_dir_for_scene, default_out_dir, discover_job_dirs, format_extension,
    frame_file_path, load_time, log, parse_frame_filename, parse_range, read_job_manifest, shown,
    single_job_manifest, time_digest, total_frames, usage_error,
};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_check::{
    BlockGridFrame, BrightnessJumpConfig, BrightnessSample, CheckFinding, FrameStatsConfig,
    FrameStatsLimits, IntegrityConfig, RegionGlitchConfig, check_brightness_jumps,
    check_frame_stats, check_region_glitches_from_grids, check_sequence_integrity,
    extract_block_grid,
};
use rendom_core::{Envelope, Error, Failure, FilmTime};
use rendom_image::Extent2D;
use rendom_output::{read_exr, read_png};
use rendom_render::{FileFormat, Quality};
use rendom_scene::event_ticks;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};

const FILM_CHECK_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder (optional when --time is given)",
        about: "Scene JSON file; give it once for each scene of the film. Cuts, strikes and held steps of all of them are no jumps.",
    },
    Arg {
        name: "--dir",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "out/<quality>",
        about: "Directory containing numbered frame files (f_NNNNN.png or f_NNNNN.exr).",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "path",
        default: "clock.json beside --scene, else time.json there",
        about: "Times of the film (clock.json or a plain time file) supplying frame rate and strike ticks.",
    },
    Arg {
        name: "--range",
        value: "A..B",
        required: false,
        unit: "half-open A..B or inclusive A..=B",
        default: "single job range or full discovered frame span in --dir",
        about: "Expected frame range to check for completeness and continuity.",
    },
    Arg {
        name: "--quality",
        value: "NAME",
        required: false,
        unit: "quality preset name",
        default: "from single job manifest or first frame size",
        about: "Quality preset to enforce expected pixel dimensions and file format.",
    },
    Arg {
        name: "--max-black",
        value: "SHARE",
        required: false,
        unit: "fraction 0.0..=1.0",
        default: "none (informational only)",
        about: "Optional upper limit on black pixel share per frame.",
    },
    Arg {
        name: "--max-burnt",
        value: "SHARE",
        required: false,
        unit: "fraction 0.0..=1.0",
        default: "none (informational only)",
        about: "Optional upper limit on burnt-out pixel share per frame.",
    },
    Arg {
        name: "--min-brightness",
        value: "LUMA",
        required: false,
        unit: "display-sRGB luma 0.0..=1.0",
        default: "none (informational only)",
        about: "Optional lower limit on mean frame brightness.",
    },
    Arg {
        name: "--max-brightness",
        value: "LUMA",
        required: false,
        unit: "display-sRGB luma 0.0..=1.0",
        default: "none (informational only)",
        about: "Optional upper limit on mean frame brightness.",
    },
    Arg {
        name: "--max-jump",
        value: "DELTA",
        required: false,
        unit: "display-sRGB luma delta 0.0..=1.0",
        default: "0.08",
        about: "Maximum allowed frame-to-frame mean brightness jump outside a strike.",
    },
    Arg {
        name: "--check-regions",
        value: "",
        required: false,
        unit: "switch",
        default: "off (warnings only)",
        about: "Treat localized single-frame region glitch findings as exit-6 failures instead of warnings.",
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

const FILM_CHECK_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --scene, unknown or duplicate flag, or invalid numeric threshold/range.",
    },
    ErrorDoc {
        code: "film.other_time",
        failure: Failure::Refused,
        when: "Frames were drawn with another time file, or when their scene ran at other times; the answer names frames and scene.",
    },
    ErrorDoc {
        code: "film.no_scene",
        failure: Failure::Refused,
        when: "Frames belong to no shot of the scenes given with --scene; the answer names frames and, if known, their scene.",
    },
    ErrorDoc {
        code: "clock.unknown_strike",
        failure: Failure::NotFound,
        when: "A scene speaks of a strike that the time file does not have: they do not belong together.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The --dir directory or --time file does not exist.",
    },
    ErrorDoc {
        code: "check.empty_sequence",
        failure: Failure::Refused,
        when: "No frames were found in --dir.",
    },
    ErrorDoc {
        code: "check.frame_missing",
        failure: Failure::Refused,
        when: "A frame of the range is missing.",
    },
    ErrorDoc {
        code: "check.frame_unreadable",
        failure: Failure::Refused,
        when: "A frame file is empty, truncated, or corrupted.",
    },
    ErrorDoc {
        code: "check.frame_wrong_size",
        failure: Failure::Refused,
        when: "A frame's pixel dimensions do not match the expected size.",
    },
    ErrorDoc {
        code: "check.brightness_jump",
        failure: Failure::Refused,
        when: "Brightness jumps without a strike.",
    },
    ErrorDoc {
        code: "check.region_glitch",
        failure: Failure::Refused,
        when: "A single frame has a localized damaged region compared with both neighbours.",
    },
    ErrorDoc {
        code: "check.leftover_temp_files",
        failure: Failure::Refused,
        when: "A temporary file was left behind.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["film", "check"],
    topic: "looking",
    summary: "Check rendered frames for missing/broken files, exposure, still stretches, brightness jumps, and damaged regions.",
    usage: "rendom film check [--scene FILE]... [--dir DIR] [--time FILE] [--range A..B] [--quality NAME] [--max-black SHARE] [--max-burnt SHARE] [--min-brightness LUMA] [--max-brightness LUMA] [--max-jump DELTA] [--check-regions] [--json]",
    args: FILM_CHECK_ARGS,
    example: Example {
        command: "rendom film check --scene scene.json --dir out/draft --range 0f..2f",
        needs_gpu: false,
        expect: "JSON envelope with ok=true, exposure summary, still_stretches, brightness_jumps, and region_glitches (exit 6 on any finding).",
    },
    errors: FILM_CHECK_ERRORS,
    next: "Export the checked sequence with rendom export clip.",
    needs_gpu: false,
    run: Action::Json(run_check),
}];

fn run_check(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[0];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, cmd.usage).and_then(|asked| execute(&asked, cmd.usage)),
    }
}

struct Asked {
    scenes: Vec<PathBuf>,
    dir: Option<PathBuf>,
    time: Option<PathBuf>,
    range: Option<String>,
    quality: Option<String>,
    limits: FrameStatsLimits,
    max_jump: f64,
    check_regions: bool,
}

impl Asked {
    fn read(words: &[String], usage: &str) -> Result<Self, Error> {
        let mut scenes: Vec<PathBuf> = Vec::new();
        let mut dir: Option<String> = None;
        let mut time: Option<String> = None;
        let mut range: Option<String> = None;
        let mut quality: Option<String> = None;
        let mut max_black: Option<String> = None;
        let mut max_burnt: Option<String> = None;
        let mut min_bright: Option<String> = None;
        let mut max_bright: Option<String> = None;
        let mut max_jump: Option<String> = None;
        let mut check_regions = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--check-regions" => {
                    check_regions = true;
                    continue;
                }
                "--scene" => {
                    let file = iter.next().filter(|v| !v.starts_with("--"));
                    let file =
                        file.ok_or_else(|| usage_error("--scene requires a value", usage))?;
                    let file = PathBuf::from(file);
                    if !scenes.contains(&file) {
                        scenes.push(file);
                    }
                    continue;
                }
                _ => {}
            }
            let slot = match word.as_str() {
                "--dir" => &mut dir,
                "--time" => &mut time,
                "--range" => &mut range,
                "--quality" => &mut quality,
                "--max-black" => &mut max_black,
                "--max-burnt" => &mut max_burnt,
                "--min-brightness" => &mut min_bright,
                "--max-brightness" => &mut max_bright,
                "--max-jump" => &mut max_jump,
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

        if scenes.is_empty() && time.is_none() {
            scenes.push(PathBuf::from("scene.json"));
        }
        let parse_unit = |raw: Option<String>, name: &str| -> Result<Option<f64>, Error> {
            match raw {
                None => Ok(None),
                Some(s) => s
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    .map(Some)
                    .ok_or_else(|| {
                        usage_error(
                            format!("{name} \"{s}\" must be a number in 0.0..=1.0"),
                            usage,
                        )
                    }),
            }
        };

        Ok(Self {
            scenes,
            dir: dir.map(PathBuf::from),
            time: time.map(PathBuf::from),
            range,
            quality,
            limits: FrameStatsLimits {
                min_mean_brightness: parse_unit(min_bright, "--min-brightness")?,
                max_mean_brightness: parse_unit(max_bright, "--max-brightness")?,
                max_black_share: parse_unit(max_black, "--max-black")?,
                max_burnt_out_share: parse_unit(max_burnt, "--max-burnt")?,
            },
            max_jump: parse_unit(max_jump, "--max-jump")?.unwrap_or(0.08),
            check_regions,
        })
    }
}

struct StillStretch {
    start_frame: u32,
    end_frame: u32,
    count: u32,
}

/// One scene of the film: when its shots run, and what may change at once.
struct FilmScene {
    path: PathBuf,
    shots: Vec<Range<u32>>,
    events: Vec<i64>,
}

impl FilmScene {
    fn read(path: &Path, time: &FilmTime) -> Result<Self, Error> {
        let scene = load::shots(path)?;
        let in_scene = |mut error: Error| {
            error.message = format!("{}: {}", shown(path), error.message);
            error
        };
        let frame = |when: &rendom_core::When| {
            let frame = time.rate.tick_to_frame(when.resolve(&time.strikes)?);
            Ok(u32::try_from(frame.max(0)).unwrap_or(u32::MAX))
        };
        let shots = scene
            .shots
            .iter()
            .map(|shot| Ok(frame(&shot.from)?..frame(&shot.to)?))
            .collect::<Result<_, Error>>()
            .map_err(in_scene)?;
        Ok(Self {
            path: path.to_owned(),
            shots,
            events: event_ticks(&scene, time).map_err(in_scene)?,
        })
    }

    fn has(&self, frame: u32) -> bool {
        self.shots.iter().any(|shot| shot.contains(&frame))
    }
}

/// The frames as stretches: `0f..49f, 77f..124f`.
fn stretches(frames: impl IntoIterator<Item = u32>) -> String {
    let mut found: Vec<Range<u32>> = Vec::new();
    for frame in frames {
        match found.last_mut() {
            Some(last) if last.end == frame => last.end += 1,
            _ => found.push(frame..frame + 1),
        }
    }
    let words = found.iter().map(|r| format!("{}f..{}f", r.start, r.end));
    words.collect::<Vec<_>>().join(", ")
}

/// Do the frames on disk belong to these scenes at these times? Jumps would say nothing if not.
fn misfits(
    scenes: &[FilmScene],
    time: &FilmTime,
    time_file: &str,
    dir: &Path,
    frames: Range<u32>,
) -> Vec<Error> {
    // Who has drawn each frame: the last one who began to.
    let mut jobs: Vec<_> = discover_job_dirs(dir)
        .into_iter()
        .filter_map(|job| {
            let manifest = read_job_manifest(&job)?;
            let (start, end) = manifest_range(Some(&manifest))?;
            let written = std::fs::metadata(job.join("job.json"))
                .ok()?
                .modified()
                .ok()?;
            Some((written, job, manifest, start..end))
        })
        .collect();
    jobs.sort_by_key(|job| job.0);
    let count = frames.len();
    let mut drawn_by: Vec<Option<usize>> = vec![None; count];
    for (i, (.., drawn)) in jobs.iter().enumerate() {
        for frame in drawn.start.max(frames.start)..drawn.end.min(frames.end) {
            drawn_by[(frame - frames.start) as usize] = Some(i);
        }
    }

    let digest = time_digest(time);
    let mut errors = Vec::new();
    let mut said: BTreeSet<u32> = BTreeSet::new();
    for (i, (_, job, manifest, drawn)) in jobs.iter().enumerate() {
        let own: Vec<u32> = frames
            .clone()
            .zip(&drawn_by)
            .filter_map(|(frame, by)| (*by == Some(i)).then_some(frame))
            .collect();
        if own.is_empty() {
            continue;
        }
        let word = |key: &str| manifest.get(key).and_then(Value::as_str);
        let file = word("scene").unwrap_or("an unknown scene");
        let base = |path: &str| path.rsplit('/').next().unwrap_or_default().to_owned();
        let folder = |scene: &FilmScene| default_job_dir_for_scene(dir, &scene.path);
        let scene = scenes
            .iter()
            .find(|scene| folder(scene).file_name() == job.file_name())
            .or_else(|| scenes.iter().find(|s| base(&shown(&s.path)) == base(file)));
        let quality = word("quality").unwrap_or(Quality::DEFAULT);
        let redraw = |scene: &str, range: &str| {
            format!(
                "draw them again: rendom render {quality} --scene {scene} --time {time_file} --range {range} --out {}; or give the time file they were drawn with",
                shown(dir)
            )
        };
        let old = format!("{}f..{}f", drawn.start, drawn.end);
        let other_file = word("time_digest").is_some_and(|other| other != digest);
        let other_rate = manifest
            .get("rate")
            .is_some_and(|rate| *rate != json!([time.rate.parts().0, time.rate.parts().1]));
        let error = match scene {
            None if scenes.is_empty() && !other_file && !other_rate => continue,
            None if !scenes.is_empty() => Error::new(
                Failure::Refused,
                "film.no_scene",
                format!(
                    "frames {} were drawn from {file}, which is not among the scenes",
                    stretches(own.iter().copied())
                ),
                format!(
                    "add --scene {file}, or if the film has it no more, draw these frames from the scene that is there now"
                ),
            ),
            Some(scene) if !drawn.clone().all(|frame| scene.has(frame)) => {
                let now = stretches(scene.shots.iter().cloned().flatten());
                let path = shown(&scene.path);
                Error::new(
                    Failure::Refused,
                    "film.other_time",
                    format!(
                        "frames {old} were drawn with another time file: {path} runs {now} with {time_file}"
                    ),
                    redraw(&path, now.split(", ").next().unwrap_or(&now)),
                )
            }
            _ if other_file || other_rate => Error::new(
                Failure::Refused,
                "film.other_time",
                format!(
                    "frames {old} of {file} were drawn with another time file than {time_file}, or it was changed since"
                ),
                redraw(
                    &scene.map_or(file.to_owned(), |scene| shown(&scene.path)),
                    &old,
                ),
            ),
            _ => continue,
        };
        said.extend(own);
        errors.push(error);
    }
    if !scenes.is_empty() {
        let nobody = frames.filter(|f| !said.contains(f) && !scenes.iter().any(|s| s.has(*f)));
        let nobody = stretches(nobody);
        if !nobody.is_empty() {
            errors.push(Error::new(
                Failure::Refused,
                "film.no_scene",
                format!("no shot of the scenes runs at frames {nobody} with {time_file}"),
                "give every scene of the film with its own --scene, or narrow --range to these scenes",
            ));
        }
    }
    errors
}

fn execute(asked: &Asked, usage: &str) -> Result<(Value, Vec<String>), Error> {
    if asked.time.is_none() {
        let mut folders = asked.scenes.iter().map(|scene| scene.parent());
        let first = folders.next();
        if folders.any(|folder| Some(folder) != first) {
            return Err(usage_error(
                "the scenes lie in different folders, so --time must name the one time file",
                usage,
            ));
        }
    }
    let first_scene = asked.scenes.first().map(PathBuf::as_path);
    let loaded_time = load_time(first_scene, asked.time.as_deref(), usage)?;
    let time = &loaded_time.time;
    let scenes = asked
        .scenes
        .iter()
        .map(|path| FilmScene::read(path, time))
        .collect::<Result<Vec<_>, _>>()?;
    let film_total = total_frames(time)?;

    let out_dir = asked.dir.clone().unwrap_or_else(|| {
        let q = asked.quality.as_deref().unwrap_or(Quality::DEFAULT);
        default_out_dir(q)
    });
    if !out_dir.is_dir() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("frame directory {} does not exist", shown(&out_dir)),
            format!("render frames first or pass --dir with an existing folder; {usage}"),
        ));
    }

    let manifest = single_job_manifest(&out_dir);

    // Resolve quality/size/format from explicit --quality, job.json, or discovered files.
    let explicit_quality = match asked.quality.as_deref() {
        Some(name) => Some((name.to_owned(), Quality::named(name)?)),
        None => manifest
            .as_ref()
            .and_then(|m| m.get("quality").and_then(|q| q.as_str()))
            .and_then(|name| Quality::named(name).ok().map(|q| (name.to_owned(), q))),
    };

    let (discovered_min, discovered_max, discovered_exr) = discover_frames(&out_dir);

    let (start_frame, end_frame) = if let Some(spec) = asked.range.as_deref() {
        parse_range(spec, time, usage)?
    } else if let Some((s, e)) = manifest_range(manifest.as_ref()) {
        (s, e)
    } else if let (Some(lo), Some(hi)) = (discovered_min, discovered_max) {
        (lo, hi + 1)
    } else {
        return Err(Error::new(
            Failure::Refused,
            "check.empty_sequence",
            format!("no frames found in {}", shown(&out_dir)),
            format!(
                "render frames into {} before running rendom film check",
                shown(&out_dir)
            ),
        ));
    };

    let time_file = shown(&loaded_time.path);
    if let Some(error) = Error::all(misfits(
        &scenes,
        time,
        &time_file,
        &out_dir,
        start_frame..end_frame,
    )) {
        return Err(error);
    }

    let file_format = if let Some((_, ref q)) = explicit_quality {
        q.file
    } else if discovered_exr {
        FileFormat::Exr
    } else {
        FileFormat::Png8Fast
    };

    let expected_size = explicit_quality
        .as_ref()
        .and_then(|(_, q)| Extent2D::new(q.size[0], q.size[1]).ok())
        .or_else(|| first_frame_size(&out_dir, start_frame, end_frame, file_format));

    let frames: Vec<(u32, i64, PathBuf)> = (start_frame..end_frame)
        .map(|f| {
            let tick = time.rate.frame_to_tick(i64::from(f)).0;
            let path = frame_file_path(&out_dir, f, file_format);
            (f, tick, path)
        })
        .collect();

    log(
        "check",
        format!(
            "checking {} frames ({}f..{}f) in {}",
            frames.len(),
            start_frame,
            end_frame,
            shown(&out_dir)
        ),
    );

    let integrity_cfg = IntegrityConfig {
        expected_size,
        ..Default::default()
    };
    let integrity = check_sequence_integrity(&out_dir, &frames, integrity_cfg);

    let mut all_findings: Vec<CheckFinding> = integrity.findings.clone();
    if integrity.metrics.leftover_temp_files > 0 {
        all_findings.push(CheckFinding {
            check: "sequence_integrity".to_owned(),
            code: "check.leftover_temp_files".to_owned(),
            frame_index: None,
            tick: None,
            message: format!(
                "{} leftover temporary file(s) found in {}",
                integrity.metrics.leftover_temp_files,
                shown(&out_dir)
            ),
            next_step: "Resume or re-run rendom render to clean dead-process temp files, then re-run rendom film check.".to_owned(),
            measured: Some(integrity.metrics.leftover_temp_files as f64),
            limit: Some(0.0),
        });
    }

    // Collect exposure stats, brightness samples, compact block grids, and still stretches
    // over all readable frames in order.
    let mut brightness_samples: Vec<BrightnessSample> = Vec::with_capacity(frames.len());
    let mut block_grids: Vec<BlockGridFrame> = Vec::with_capacity(frames.len());
    let mut bright_min = f64::INFINITY;
    let mut bright_max = f64::NEG_INFINITY;
    let mut bright_sum = 0.0f64;
    let mut black_min = f64::INFINITY;
    let mut black_max = f64::NEG_INFINITY;
    let mut black_sum = 0.0f64;
    let mut burnt_min = f64::INFINITY;
    let mut burnt_max = f64::NEG_INFINITY;
    let mut burnt_sum = 0.0f64;
    let mut decoded_count = 0usize;

    let glitch_cfg = RegionGlitchConfig::default();
    let stats_cfg = FrameStatsConfig::default();

    for (frame_idx, tick, path) in &frames {
        let image = match load_color_image(path, file_format) {
            Some(img) => img,
            None => continue,
        };
        let stats_res = check_frame_stats(&image, stats_cfg, asked.limits);
        for mut finding in stats_res.findings {
            finding.frame_index = Some(*frame_idx);
            finding.tick = Some(*tick);
            all_findings.push(finding);
        }
        let s = &stats_res.metrics;
        decoded_count += 1;
        bright_min = bright_min.min(s.mean_brightness);
        bright_max = bright_max.max(s.mean_brightness);
        bright_sum += s.mean_brightness;
        black_min = black_min.min(s.black_share);
        black_max = black_max.max(s.black_share);
        black_sum += s.black_share;
        burnt_min = burnt_min.min(s.burnt_out_share);
        burnt_max = burnt_max.max(s.burnt_out_share);
        burnt_sum += s.burnt_out_share;

        brightness_samples.push(BrightnessSample {
            frame_index: *frame_idx,
            tick: *tick,
            mean_brightness: s.mean_brightness,
        });
        if let Ok(grid) =
            extract_block_grid(*frame_idx, *tick, &image, glitch_cfg.blocks_across_width)
        {
            block_grids.push(grid);
        }
    }

    let still_stretches = detect_still_stretches(&block_grids);
    // Every scene knows the strikes; cuts and held steps come from its own shots.
    let mut events: BTreeSet<i64> = time.strikes.0.values().map(|t| t.0).collect();
    events.extend(scenes.iter().flat_map(|scene| &scene.events));
    let event_ticks: Vec<i64> = events.into_iter().collect();

    let brightness_res = if brightness_samples.is_empty() {
        None
    } else {
        let res = check_brightness_jumps(
            &brightness_samples,
            &event_ticks,
            BrightnessJumpConfig::fixed(asked.max_jump),
        );
        all_findings.extend(res.findings.clone());
        Some(res)
    };

    let mut warnings: Vec<CheckFinding> = Vec::new();
    let region_res = if block_grids.len() >= 3 {
        let res = check_region_glitches_from_grids(&block_grids, &event_ticks, glitch_cfg);
        if asked.check_regions {
            all_findings.extend(res.findings.clone());
        } else {
            warnings.extend(res.findings.clone());
        }
        Some(res)
    } else {
        None
    };

    if !all_findings.is_empty() {
        let errors: Vec<Error> = all_findings
            .into_iter()
            .map(|f| {
                let prefix = match f.frame_index {
                    Some(idx) => format!("frame {idx}: "),
                    None => String::new(),
                };
                let next = match f.frame_index {
                    Some(idx) if f.code == "check.brightness_jump" => {
                        let scene = scenes.iter().find(|scene| scene.has(idx));
                        match scene.map(|scene| shown(&scene.path)) {
                            None => "if this is a cut, name its scenes: --scene FILE, once for each".to_owned(),
                            Some(scene) => format!(
                                "look: rendom frame --scene {scene} --time {time_file} --at {}f --out out/before.png, and --at {idx}f; if it is wanted, put a strike at frame {idx} into {time_file}",
                                idx.saturating_sub(1)
                            ),
                        }
                    }
                    _ => f.next_step,
                };
                Error::new(
                    Failure::Refused,
                    &f.code,
                    format!("{prefix}{}", f.message),
                    next,
                )
            })
            .collect();
        return Err(Error::all(errors).expect("non-empty findings"));
    }

    let denom = decoded_count.max(1) as f64;
    let exposure = if decoded_count > 0 {
        json!({
            "mean_brightness": { "min": bright_min, "mean": bright_sum / denom, "max": bright_max },
            "black_share": { "min": black_min, "mean": black_sum / denom, "max": black_max },
            "burnt_out_share": { "min": burnt_min, "mean": burnt_sum / denom, "max": burnt_max },
        })
    } else {
        json!(null)
    };

    let stretches_json: Vec<Value> = still_stretches
        .iter()
        .map(|s| {
            json!({
                "start_frame": s.start_frame,
                "end_frame": s.end_frame,
                "count": s.count,
            })
        })
        .collect();

    let quality_flag = explicit_quality
        .as_ref()
        .map(|(name, _)| format!(" --quality {name}"))
        .unwrap_or_default();
    // A clip has one scene revision; of several scenes the time file alone is common to all.
    let (scene_flag, own_time) = match &asked.scenes[..] {
        [scene] => (format!(" --scene {}", shown(scene)), None),
        _ => (String::new(), Some(loaded_time.path.clone())),
    };
    let time_flag = asked
        .time
        .as_ref()
        .or(own_time.as_ref())
        .map(|p| format!(" --time {}", shown(p)))
        .unwrap_or_default();
    let next = vec![format!(
        "rendom export clip{}{} --dir {}{} --range {}f..{}f",
        scene_flag,
        time_flag,
        shown(&out_dir),
        quality_flag,
        start_frame,
        end_frame
    )];

    let data = json!({
        "verdict": "pass",
        "scenes": asked.scenes.iter().map(|scene| shown(scene)).collect::<Vec<_>>(),
        "allowed_events": event_ticks.len(),
        "dir": shown(&out_dir),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_note": loaded_time.source_note(),
        "range": [start_frame, end_frame],
        "film_total_frames": film_total,
        "format": format_extension(file_format),
        "frames_expected": integrity.metrics.frames_expected,
        "frames_passed": integrity.metrics.frames_passed,
        "frames_failed": integrity.metrics.frames_failed,
        "leftover_temp_files": integrity.metrics.leftover_temp_files,
        "exposure": exposure,
        "still_stretches": stretches_json,
        "brightness_jumps": brightness_res,
        "region_glitches": region_res,
        "warnings": warnings,
    });
    Ok((data, next))
}

fn discover_frames(dir: &Path) -> (Option<u32>, Option<u32>, bool) {
    let mut min_f: Option<u32> = None;
    let mut max_f: Option<u32> = None;
    let mut saw_exr = false;
    let mut saw_png = false;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && let Some((idx, is_exr)) = parse_frame_filename(name)
            {
                min_f = Some(min_f.map_or(idx, |m| m.min(idx)));
                max_f = Some(max_f.map_or(idx, |m| m.max(idx)));
                if is_exr {
                    saw_exr = true;
                } else {
                    saw_png = true;
                }
            }
        }
    }
    (min_f, max_f, saw_exr && !saw_png)
}

fn manifest_range(manifest: Option<&Value>) -> Option<(u32, u32)> {
    let arr = manifest?.get("range")?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let a = u32::try_from(arr[0].as_u64()?).ok()?;
    let b = u32::try_from(arr[1].as_u64()?).ok()?;
    (a < b).then_some((a, b))
}

fn first_frame_size(dir: &Path, start: u32, end: u32, format: FileFormat) -> Option<Extent2D> {
    for f in start..end {
        let path = frame_file_path(dir, f, format);
        if let Some(img) = load_color_image(&path, format) {
            return Some(img.size());
        }
    }
    None
}

fn load_color_image(path: &Path, format: FileFormat) -> Option<rendom_image::Image> {
    match format {
        FileFormat::Exr => read_exr(path)
            .ok()
            .and_then(|frame| frame.color().map(|layer| layer.image().clone())),
        FileFormat::Png8Fast | FileFormat::Png16Small => read_png(path).ok(),
    }
}

/// Finds consecutive runs of frames whose block grids are practically identical (max channel delta <= 1e-4).
fn detect_still_stretches(grids: &[BlockGridFrame]) -> Vec<StillStretch> {
    const STILL_EPS: f64 = 1e-4;
    let mut stretches = Vec::new();
    let mut run_start: Option<u32> = None;
    let mut run_end: u32 = 0;
    let mut run_len: u32 = 0;

    for pair in grids.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let contiguous = b.frame_index == a.frame_index + 1;
        let same_shape = a.blocks.len() == b.blocks.len();
        let identical = contiguous
            && same_shape
            && a.blocks.iter().zip(&b.blocks).all(|(p, q)| {
                (p[0] - q[0]).abs() <= STILL_EPS
                    && (p[1] - q[1]).abs() <= STILL_EPS
                    && (p[2] - q[2]).abs() <= STILL_EPS
            });

        if identical {
            if run_start.is_none() {
                run_start = Some(a.frame_index);
                run_len = 2;
            } else {
                run_len += 1;
            }
            run_end = b.frame_index;
        } else if let Some(start) = run_start.take() {
            if run_len >= 3 {
                stretches.push(StillStretch {
                    start_frame: start,
                    end_frame: run_end,
                    count: run_len,
                });
            }
            run_len = 0;
        }
    }
    if let Some(start) = run_start
        && run_len >= 3
    {
        stretches.push(StillStretch {
            start_frame: start,
            end_frame: run_end,
            count: run_len,
        });
    }
    stretches
}
