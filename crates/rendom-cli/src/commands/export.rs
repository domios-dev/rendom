//! `rendom export clip`: encodes a checked frame sequence into a constant-frame-rate video
//! clip with BT.709 colour tags, verifies it via `ffprobe`, and writes `clip.json` beside it.

use crate::commands::{
    default_out_dir, format_extension, frame_file_path, load_time, log, of_output,
    parse_frame_filename, parse_range, read_scene_revision, shown, single_job_manifest,
    usage_error,
};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_output::{
    VideoCodec, VideoConfig, VideoEncoder, frame_file_size, read_exr,
};
use rendom_render::{FileFormat, Quality};
use rendom_sheet::{ClipMetadata, ClipQuality};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const EXPORT_CLIP_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder (optional when --time is given)",
        about: "Scene JSON file providing the scene revision, default time and automatic AAC mix.",
    },
    Arg {
        name: "--dir",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "out/<quality>",
        about: "Directory containing numbered rendered frames (f_NNNNN.png or f_NNNNN.exr).",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "path",
        default: "clock.json beside --scene, else time.json there",
        about: "Film time JSON or clock.json file providing the exact rational frame rate.",
    },
    Arg {
        name: "--out",
        value: "FILE",
        required: false,
        unit: "path (.mp4 or .mov)",
        default: "<dir>/clip.mp4",
        about: "Output video file; clip.json is written atomically beside it.",
    },
    Arg {
        name: "--quality",
        value: "NAME",
        required: false,
        unit: "quality preset name",
        default: "from single job manifest or default quality",
        about: "Quality preset recorded into clip.json.",
    },
    Arg {
        name: "--range",
        value: "A..B",
        required: false,
        unit: "half-open A..B or inclusive A..=B",
        default: "single job range or contiguous frame span in --dir",
        about: "Frame range to encode into the clip.",
    },
    Arg {
        name: "--codec",
        value: "CODEC",
        required: false,
        unit: "h264, h265, or prores",
        default: "h264",
        about: "Video codec used by ffmpeg.",
    },
    Arg {
        name: "--crf",
        value: "N",
        required: false,
        unit: "integer 0..=51",
        default: "18",
        about: "Constant rate factor for h264/h265 encoding.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Validate frames and report planned clip/clip.json without writing.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const EXPORT_CLIP_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing --scene, unknown or duplicate flag, bad --codec/--crf/--out extension.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The frame directory or time file does not exist.",
    },
    ErrorDoc {
        code: "quality.unknown",
        failure: Failure::Usage,
        when: "The --quality name is not a known preset.",
    },
    ErrorDoc {
        code: "output.invalid_image",
        failure: Failure::Refused,
        when: "Frames missing or of two sizes.",
    },
    ErrorDoc {
        code: "output.ffmpeg_not_found",
        failure: Failure::Engine,
        when: "ffmpeg or ffprobe is not on PATH.",
    },
    ErrorDoc {
        code: "output.ffmpeg_failed",
        failure: Failure::Engine,
        when: "ffmpeg or ffprobe failed.",
    },
    ErrorDoc {
        code: "output.permission_denied",
        failure: Failure::Engine,
        when: "A player holds --out.",
    },
    ErrorDoc {
        code: "clip.mismatch",
        failure: Failure::Refused,
        when: "ffprobe and clip.json disagree.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["export", "clip"],
    topic: "rendering",
    summary: "Encode rendered frames into a video clip and write a checked clip.json beside it.",
    usage: "rendom export clip [--scene FILE] [--dir DIR] [--time FILE] [--out FILE] [--quality NAME] [--range A..B] [--codec h264|h265|prores] [--crf N] [--dry-run] [--json]",
    args: EXPORT_CLIP_ARGS,
    example: Example {
        command: "rendom export clip --scene scene.json --dir out/draft --out out/draft/clip.mp4",
        needs_gpu: false,
        expect: "JSON envelope with ok=true, data.clip, data.clip_json, data.metadata, and data.probe verified by ffprobe.",
    },
    errors: EXPORT_CLIP_ERRORS,
    next: "Watch the clip with its sound if you can, else inspect frames with rendom sheet; clip.json holds duration and rate.",
    needs_gpu: false,
    run: Action::Json(run_export),
}];

fn run_export(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[0];
    Envelope {
        command: cmd.name(),
        result: Asked::read(rest, cmd.usage).and_then(|asked| execute(&asked, cmd.usage)),
    }
}

struct Asked {
    scene: Option<PathBuf>,
    dir: Option<PathBuf>,
    time: Option<PathBuf>,
    out: Option<PathBuf>,
    quality: Option<String>,
    range: Option<String>,
    codec: VideoCodec,
    crf: u8,
    dry_run: bool,
}

impl Asked {
    fn read(words: &[String], usage: &str) -> Result<Self, Error> {
        let mut scene: Option<String> = None;
        let mut dir: Option<String> = None;
        let mut time: Option<String> = None;
        let mut out: Option<String> = None;
        let mut quality: Option<String> = None;
        let mut range: Option<String> = None;
        let mut codec_str: Option<String> = None;
        let mut crf_str: Option<String> = None;
        let mut dry_run = false;

        let mut iter = words.iter();
        while let Some(word) = iter.next() {
            match word.as_str() {
                "--json" => continue,
                "--sound" => {
                    return Err(usage_error(
                        "--sound belongs to rendom play; use rendom export clip --scene scene.json --dir DIR to include the scene cues automatically",
                        usage,
                    ));
                }
                "--dry-run" => {
                    dry_run = true;
                    continue;
                }
                _ => {}
            }
            let slot = match word.as_str() {
                "--scene" => &mut scene,
                "--dir" => &mut dir,
                "--time" => &mut time,
                "--out" => &mut out,
                "--quality" => &mut quality,
                "--range" => &mut range,
                "--codec" => &mut codec_str,
                "--crf" => &mut crf_str,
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

        if scene.is_none() && time.is_none() {
            scene = Some("scene.json".to_owned());
        }
        let codec = match codec_str.as_deref() {
            None | Some("h264") => VideoCodec::H264,
            Some("h265") => VideoCodec::H265,
            Some("prores") => VideoCodec::ProRes422Hq,
            Some(other) => {
                return Err(usage_error(
                    format!("unknown --codec \"{other}\" (expected h264, h265, or prores)"),
                    usage,
                ));
            }
        };
        let crf = match crf_str.as_deref() {
            None => 18,
            Some(s) => s
                .parse::<u8>()
                .ok()
                .filter(|&v| v <= 51)
                .ok_or_else(|| {
                    usage_error(format!("--crf \"{s}\" must be an integer 0..=51"), usage)
                })?,
        };

        let out = out.map(PathBuf::from);
        if let Some(ref out_path) = out {
            validate_video_path(out_path, usage)?;
        }

        Ok(Self {
            scene: scene.map(PathBuf::from),
            dir: dir.map(PathBuf::from),
            time: time.map(PathBuf::from),
            out,
            quality,
            range,
            codec,
            crf,
            dry_run,
        })
    }
}

fn execute(asked: &Asked, usage: &str) -> Result<(Value, Vec<String>), Error> {
    let scene = asked.scene.as_deref();
    // Cue-free exports only need the frame sequence and clock. In particular,
    // a clip can still be encoded after the original scene has been moved.
    let sound_scene = scene.filter(|path| {
        super::read_text(path, usage)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|mut scene| scene.as_object_mut()?.remove("sounds"))
            .is_some_and(|cues| !cues.as_array().is_some_and(Vec::is_empty))
    });
    let (snapshot, loaded_time) = match sound_scene {
        Some(path) if !asked.dry_run => {
            let (snapshot, _, time) = crate::load::preview_file(path, asked.time.as_deref(), usage)?;
            (Some((snapshot, path)), time)
        }
        _ => (None, load_time(scene, asked.time.as_deref(), usage)?),
    };
    let time = &loaded_time.time;

    let prelim_dir = asked.dir.clone().unwrap_or_else(|| {
        let q = asked.quality.as_deref().unwrap_or(Quality::DEFAULT);
        default_out_dir(q)
    });
    if !prelim_dir.is_dir() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("frame directory {} does not exist", shown(&prelim_dir)),
            format!("render frames first or pass --dir with an existing folder; {usage}"),
        ));
    }

    let manifest = single_job_manifest(&prelim_dir);
    let quality_name = asked
        .quality
        .clone()
        .or_else(|| {
            manifest
                .as_ref()
                .and_then(|m| m.get("quality").and_then(|v| v.as_str()).map(str::to_owned))
        })
        .unwrap_or_else(|| Quality::DEFAULT.to_owned());
    let quality = Quality::named(&quality_name)?;
    let clip_quality = clip_quality_from_name(&quality_name)?;

    let (present_frames, is_exr) = scan_frame_dir(&prelim_dir);
    let (start_frame, end_frame) = if let Some(spec) = asked.range.as_deref() {
        parse_range(spec, time, usage)?
    } else if let Some((s, e)) = manifest_range(manifest.as_ref()) {
        (s, e)
    } else if let (Some(&lo), Some(&hi)) =
        (present_frames.iter().next(), present_frames.iter().next_back())
    {
        (lo, hi + 1)
    } else {
        return Err(Error::new(
            Failure::Refused,
            "output.invalid_image",
            format!("no rendered frames found in {}", shown(&prelim_dir)),
            format!("render frames into {} before exporting a clip", shown(&prelim_dir)),
        ));
    };

    let frame_count = end_frame - start_frame;
    let file_format = if is_exr {
        FileFormat::Exr
    } else {
        quality.file
    };

    // Before touching ffmpeg: every frame is there, not empty, and as large as the first one.
    let mut first_size: Option<[u32; 2]> = None;
    for frame in start_frame..end_frame {
        let path = frame_file_path(&prelim_dir, frame, file_format);
        let ok = std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > 0);
        if !ok {
            let scene_hint = asked
                .scene
                .as_deref()
                .map(|p| format!(" --scene {}", shown(p)))
                .unwrap_or_default();
            return Err(Error::new(
                Failure::Refused,
                "output.invalid_image",
                format!(
                    "missing frame {} ({}) in range {}f..{}f",
                    frame,
                    shown(&path),
                    start_frame,
                    end_frame
                ),
                format!(
                    "resume rendom render {quality_name}{scene_hint} --range {}f..{}f --out {}",
                    start_frame,
                    end_frame,
                    shown(&prelim_dir)
                ),
            ));
        }
        let (width, height) = frame_file_size(&path).map_err(of_output)?;
        let [w, h] = *first_size.get_or_insert([width, height]);
        if (width, height) != (w, h) {
            return Err(Error::new(
                Failure::Refused,
                "output.invalid_image",
                format!("frame {frame} ({}) is {width}x{height}, but frame {start_frame} is {w}x{h}", shown(&path)),
                "render the frame that has the wrong size again, then repeat the export; nothing was encoded",
            ));
        }
    }

    let size = first_size.unwrap_or(quality.size);
    let out_path = asked
        .out
        .clone()
        .unwrap_or_else(|| prelim_dir.join("clip.mp4"));
    validate_video_path(&out_path, usage)?;
    let clip_json_path = ClipMetadata::sidecar_path(&out_path);
    let clip_filename = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("clip.mp4")
        .to_owned();

    let scene_revision = manifest
        .as_ref()
        .and_then(|m| m.get("scene_revision").and_then(|v| v.as_u64()))
        .unwrap_or_else(|| {
            asked
                .scene
                .as_deref()
                .map(read_scene_revision)
                .unwrap_or(0)
        });
    let clock_revision = manifest
        .as_ref()
        .and_then(|m| m.get("clock_revision").and_then(|v| v.as_u64()))
        .unwrap_or(loaded_time.clock_revision);

    let metadata = ClipMetadata::new(
        clip_filename,
        scene_revision,
        clock_revision,
        clip_quality,
        start_frame,
        frame_count,
        time.rate,
        size,
    )?;

    if asked.dry_run {
        let data = json!({
            "dry_run": true,
            "scene": asked.scene.as_deref().map(shown),
            "dir": shown(&prelim_dir),
            "time": shown(&loaded_time.path),
            "time_from_default": loaded_time.defaulted,
            "time_note": loaded_time.source_note(),
            "clip": shown(&out_path),
            "clip_json": shown(&clip_json_path),
            "codec": codec_label(asked.codec),
            "crf": asked.crf,
            "sound": sound_scene.is_some(),
            "source_format": format_extension(file_format),
            "metadata": metadata,
            "duration_seconds": metadata.duration_seconds(),
        });
        let scene_flag = asked
            .scene
            .as_deref()
            .map(|p| format!(" --scene {}", shown(p)))
            .unwrap_or_default();
        let time_flag = asked
            .time
            .as_deref()
            .map(|p| format!(" --time {}", shown(p)))
            .unwrap_or_default();
        let run_cmd = format!(
            "rendom export clip{}{} --dir {} --out {} --quality {} --range {}f..{}f",
            scene_flag,
            time_flag,
            shown(&prelim_dir),
            shown(&out_path),
            quality_name,
            start_frame,
            end_frame
        );
        return Ok((data, vec![run_cmd]));
    }

    let mut config = VideoConfig::h264_bt709(size[0], size[1], time.rate.parts())
        .with_expected_frames(frame_count as usize);
    config.codec = asked.codec;
    config.crf = asked.crf;

    log(
        "output",
        format!(
            "encoding {} frames ({}x{}, {}/{} fps) -> {}",
            frame_count,
            size[0],
            size[1],
            time.rate.parts().0,
            time.rate.parts().1,
            shown(&out_path)
        ),
    );

    let audio = if let Some((snapshot, path)) = &snapshot {
        super::scene::sound::video_track(snapshot, path, start_frame, end_frame)?
    } else {
        None
    };
    let wav = audio.as_ref().map(|track| track.path.as_path());
    if matches!(file_format, FileFormat::Exr) {
        let mut encoder = VideoEncoder::start_with_audio(&out_path, config, wav).map_err(of_output)?;
        for frame in start_frame..end_frame {
            let path = frame_file_path(&prelim_dir, frame, file_format);
            let exr = read_exr(&path).map_err(of_output)?;
            let color = exr.color().ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "output.invalid_image",
                    format!("EXR frame {} has no colour layer", shown(&path)),
                    "re-render the frame with a colour layer",
                )
            })?;
            encoder.write_frame(color.image()).map_err(of_output)?;
        }
        encoder.finish().map_err(of_output)?;
    } else {
        let pattern = prelim_dir.join("f_%05d.png");
        config.encode_png_sequence_with_audio(&pattern, start_frame, &out_path, wav)
            .map_err(of_output)?;
    }

    // Verify exact agreement between encoded video (via ffprobe) and clip.json before writing clip.json.
    let probed = metadata.verify_against_clip(&out_path)?;
    let written_sidecar = metadata.write_beside(&out_path)?;
    log(
        "sheet",
        format!(
            "verified {} ({} frames) and wrote {}",
            shown(&out_path),
            probed.frame_count,
            shown(&written_sidecar)
        ),
    );

    let data = json!({
        "dry_run": false,
        "scene": asked.scene.as_deref().map(shown),
        "dir": shown(&prelim_dir),
        "time": shown(&loaded_time.path),
        "time_from_default": loaded_time.defaulted,
        "time_note": loaded_time.source_note(),
        "clip": shown(&out_path),
        "clip_json": shown(&written_sidecar),
        "codec": codec_label(asked.codec),
        "crf": asked.crf,
        "sound": wav.is_some(),
        "metadata": metadata,
        "probe": probed,
        "duration_seconds": metadata.duration_seconds(),
    });
    let next = vec![format!(
        "vs media import {} --kind video",
        shown(&out_path)
    )];
    Ok((data, next))
}

fn clip_quality_from_name(name: &str) -> Result<ClipQuality, Error> {
    // a clip of clay is packed as quickly as it was drawn
    if Quality::NAMES[..3].contains(&name) {
        Ok(ClipQuality::Draft)
    } else if name == Quality::NAMES[3] {
        Ok(ClipQuality::Look)
    } else if name == Quality::NAMES[4] {
        Ok(ClipQuality::Final)
    } else {
        Err(Error::new(
            Failure::Usage,
            "quality.unknown",
            format!("no quality \"{name}\""),
            format!("use {}", Quality::NAMES.join(", ")),
        ))
    }
}

fn codec_label(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::H265 => "h265",
        VideoCodec::ProRes422Hq => "prores",
    }
}

fn validate_video_path(path: &Path, usage: &str) -> Result<(), Error> {
    let valid_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("mov"));
    if !valid_ext || path.is_dir() {
        return Err(usage_error(
            format!("--out {} must be a .mp4 or .mov file", shown(path)),
            usage,
        ));
    }
    Ok(())
}

fn scan_frame_dir(dir: &Path) -> (BTreeSet<u32>, bool) {
    let mut frames = BTreeSet::new();
    let mut saw_exr = false;
    let mut saw_png = false;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && let Some((idx, is_exr)) = parse_frame_filename(name)
                && entry.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
            {
                frames.insert(idx);
                if is_exr {
                    saw_exr = true;
                } else {
                    saw_png = true;
                }
            }
        }
    }
    (frames, saw_exr && !saw_png)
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
