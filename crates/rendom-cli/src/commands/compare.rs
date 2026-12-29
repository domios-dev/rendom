//! `rendom compare A B --at T`: side-by-side comparison of two revisions, variants, qualities,
//! or PNG files with amplified difference heatmap, peak screen location, and object name
//! (`docs/AGENT_WORKFLOW.md`, section 7).

use crate::commands::draw::{film_time, open_gpu, render_value_at, resolve_frame, resolve_quality};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, file, of_store, tidy};
use crate::commands::{of_output, read_text};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_gpu::Device;
use rendom_image::Frame;
use rendom_output::read_png;
use rendom_render::Quality;
use rendom_sheet::{CompareOptions, compare_frames, compare_images, write_sheet_png};
use rendom_store::SceneStore;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["compare"],
    topic: "sheets",
    summary: "Compare two revisions, variants, qualities, PNGs, or side-by-side sequences (scene, video, or PNG folder).",
    usage: "rendom compare A B [--at T] [--range A..B] [--follow NAME] [--every N] [--fit] [--quality NAME] [--samples N] [--gain F] [--out PATH] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "<a>",
            value: "",
            required: true,
            unit: "rev (11, rev:11), variant, quality, 'scene', .png, .scene.json, video, or PNG folder",
            default: "none (required)",
            about: "First target (OLD in --range mode).",
        },
        Arg {
            name: "<b>",
            value: "",
            required: true,
            unit: "rev (12, rev:12), variant, quality, 'scene', .png, .scene.json, video, or PNG folder",
            default: "none (required)",
            about: "Second target (NEW in --range mode).",
        },
        Arg {
            name: "--at",
            value: "T",
            required: false,
            unit: "frame (20f), seconds (1.5), or strike",
            default: "required for single-frame render compare",
            about: "Single moment to draw A and B (omit for two PNGs or --range).",
        },
        Arg {
            name: "--range",
            value: "A..B",
            required: false,
            unit: "half-open A..B or inclusive A..=B (e.g. 0f..122f)",
            default: "none (single-frame mode; full range for video/folder pairs)",
            about: "Sequence OLD | NEW mode: writes one browser MP4 and numbered readable sheets.",
        },
        Arg {
            name: "--follow",
            value: "NAME",
            required: false,
            unit: "object or group name in OLD or NEW scene",
            default: "none (whole frame only)",
            about: "Add a smoothed fixed-size crop following NAME below the whole frame.",
        },
        Arg {
            name: "--every",
            value: "N",
            required: false,
            unit: "positive integer stride",
            default: "1",
            about: "Put every Nth frame onto the numbered sheets in --range mode (MP4 keeps every frame).",
        },
        Arg {
            name: "--fit",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Scale both to the smaller size when dimensions differ (single-frame mode).",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: "fast in --range mode, draft in --at mode",
            about: "Quality when drawing a scene, revision, or variant.",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "from --quality",
            about: "Override samples per pixel.",
        },
        Arg {
            name: "--gain",
            value: "F",
            required: false,
            unit: "factor (> 0)",
            default: "8",
            about: "Difference heatmap multiplier (single-frame mode).",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: false,
            unit: "path (.png for single frame; folder or .mp4 for --range)",
            default: "out/compare_<A>_<B>.png (or folder in --range mode)",
            about: "Output file or folder.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom compare draft look --at 0f --fit --scene scene.json --out out/compare_draft_look.png",
        needs_gpu: true,
        expect: "JSON envelope with data.file, data.mean_difference, and data.largest_difference.",
    },
    errors: &[
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Missing A, B, or --at (when rendering), or invalid flag value.",
        },
        ErrorDoc {
            code: "compare.size",
            failure: Failure::Refused,
            when: "A and B have different pixel sizes; pass --fit to bring both to the smaller size.",
        },
        ErrorDoc {
            code: "compare.empty",
            failure: Failure::Refused,
            when: "A PNG folder given to --range has no PNG frames.",
        },
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "The scene file does not exist.",
        },
        ErrorDoc {
            code: "scene.unknown_name",
            failure: Failure::NotFound,
            when: "The --follow object or group name does not exist in OLD or NEW scene.",
        },
        ErrorDoc {
            code: "scene.no_revision",
            failure: Failure::NotFound,
            when: "A requested revision number does not exist in history.",
        },
        ErrorDoc {
            code: "variant.not_found",
            failure: Failure::NotFound,
            when: "A named variant does not exist.",
        },
        ErrorDoc {
            code: "variant.conflict",
            failure: Failure::Conflict,
            when: "A variant touches a field changed by a later revision; the answer shows both values.",
        },
    ],
    next: "Inspect data.file (or data.video and data.sheets); most_different / largest_difference names where the biggest change landed.",
    needs_gpu: true,
    run: Action::Json(run_compare),
}];

fn run_compare(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), compare(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

enum Source {
    Png(PathBuf, String),
    Rendered {
        label: String,
        value: Value,
        quality: Quality,
    },
}

fn compare(words: &Words) -> Answer {
    let [raw_a, raw_b] = words.exactly("two targets A and B")?;
    let wants_ab = words.has("--range")
        || words.has("--follow")
        || words.has("--every")
        || (!words.has("--at")
            && (crate::commands::compare_ab::is_video_or_dir(raw_a)
                || crate::commands::compare_ab::is_video_or_dir(raw_b)
                || (crate::commands::compare_ab::is_sequence_source(raw_a)
                    && crate::commands::compare_ab::is_sequence_source(raw_b))));
    if wants_ab {
        if words.has("--at") {
            return Err(words.wrong("use either --at T (single frame) or --range A..B (sequence), not both"));
        }
        return crate::commands::compare_ab::run_ab_compare(words);
    }

    let fit = words.has("--fit");
    let gain: f32 = words.number("--gain")?.unwrap_or(8.0);
    if !gain.is_finite() || gain <= 0.0 {
        return Err(words.wrong("--gain must be a positive number"));
    }
    let samples: Option<u32> = words.number("--samples")?;
    if samples == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let default_quality = resolve_quality(words.get("--quality"), samples)?;
    let path = words.scene();
    let store = SceneStore::open(&path);

    let out_path = match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if !p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            {
                return Err(words.wrong(format!("--out \"{raw}\" must end with .png")));
            }
            p
        }
        None => PathBuf::from(format!(
            "out/compare_{}_{}.png",
            slug(raw_a),
            slug(raw_b)
        )),
    };

    let src_a = resolve_source(raw_a, &path, &store, &default_quality, samples, words.usage)?;
    let src_b = resolve_source(raw_b, &path, &store, &default_quality, samples, words.usage)?;

    // Fast path: two PNG files on disk need no GPU.
    if let (Source::Png(pa, la), Source::Png(pb, lb)) = (&src_a, &src_b) {
        let img_a = read_png(pa).map_err(of_output)?;
        let img_b = read_png(pb).map_err(of_output)?;
        let opts = CompareOptions {
            label_a: la.clone(),
            label_b: lb.clone(),
            at: words.get("--at").map(str::to_owned),
            fit_to_smaller: fit,
            amplification: gain,
            ..Default::default()
        };
        let res = compare_images(&img_a, &img_b, None, &opts)?;
        write_sheet_png(&res.image, &out_path)?;
        return Ok((format_compare_json(&res.data, &out_path, None), Vec::new()));
    }

    // Fail fast on dimension mismatch between two rendered qualities before touching GPU.
    if let (
        Source::Rendered {
            quality: qa,
            label: la,
            ..
        },
        Source::Rendered {
            quality: qb,
            label: lb,
            ..
        },
    ) = (&src_a, &src_b)
        && qa.size != qb.size
        && !fit
    {
        return Err(Error::new(
            Failure::Refused,
            "compare.size",
            format!(
                "{la} is {}x{} but {lb} is {}x{}",
                qa.size[0], qa.size[1], qb.size[0], qb.size[1]
            ),
            format!(
                "{} --fit brings both to the smaller size",
                words.again("compare", "")
            ),
        ));
    }

    let at_raw = words
        .get("--at")
        .ok_or_else(|| words.wrong("--at T is required when comparing revisions, variants, or qualities"))?;
    let explicit_time = words.get("--time").map(PathBuf::from);
    let base_loaded = load::scene(&path, || {
        Ok(crate::commands::load_time(Some(&path), explicit_time.as_deref(), words.usage)?
            .time
            .strikes)
    })?;
    let time = film_time(&path, explicit_time.as_deref(), words.usage, &base_loaded.scene)?;
    let frame_idx = resolve_frame(at_raw, &time)?;

    let gpu = open_gpu()?;
    let (label_a, frame_a, ids_a) = materialize(&gpu, src_a, &path, &time, frame_idx)?;
    let (label_b, frame_b, ids_b) = materialize(&gpu, src_b, &path, &time, frame_idx)?;

    let mut id_names = ids_a;
    id_names.extend(ids_b);

    let opts = CompareOptions {
        label_a,
        label_b,
        at: Some(at_raw.to_owned()),
        fit_to_smaller: fit,
        amplification: gain,
        ..Default::default()
    };
    let res = compare_frames(
        &frame_a,
        &frame_b,
        (!id_names.is_empty()).then_some(&id_names),
        &opts,
    )?;
    write_sheet_png(&res.image, &out_path)?;
    Ok((
        format_compare_json(&res.data, &out_path, Some(frame_idx)),
        Vec::new(),
    ))
}

fn resolve_source(
    raw: &str,
    scene_path: &Path,
    store: &SceneStore,
    default_quality: &Quality,
    samples: Option<u32>,
    usage: &str,
) -> Result<Source, Error> {
    let trimmed = raw.trim();
    // 1. Existing PNG file on disk
    let candidate_path = PathBuf::from(trimmed);
    if candidate_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        && candidate_path.is_file()
    {
        let label = candidate_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(trimmed)
            .to_owned();
        return Ok(Source::Png(candidate_path, label));
    }

    // 2. Quality preset name (`draft`, `look`, `final`)
    if Quality::NAMES.contains(&trimmed) {
        let q = resolve_quality(Some(trimmed), samples)?;
        let value = read_scene_value(scene_path, usage)?;
        return Ok(Source::Rendered {
            label: trimmed.to_owned(),
            value,
            quality: q,
        });
    }

    // 3. Present scene (`scene`, `now`, `current`)
    if matches!(trimmed, "scene" | "now" | "current") {
        let value = read_scene_value(scene_path, usage)?;
        let label = if store.history_dir().is_dir() {
            match store.rev() {
                Ok(rev) if rev > 0 => format!("rev {rev}"),
                _ => "scene".to_owned(),
            }
        } else {
            "scene".to_owned()
        };
        return Ok(Source::Rendered {
            label,
            value,
            quality: default_quality.clone(),
        });
    }

    // 4. Revision number (`11`, `rev:11`, `r11`)
    if let Some(rev) = parse_rev(trimmed) {
        let value = store.at(rev).map_err(of_store)?;
        return Ok(Source::Rendered {
            label: format!("rev {rev}"),
            value,
            quality: default_quality.clone(),
        });
    }

    // 5. Stored variant name (fails with `variant.conflict` with both values if scene changed under it!)
    let value = store.variant_preview(trimmed).map_err(of_store)?;
    Ok(Source::Rendered {
        label: trimmed.to_owned(),
        value,
        quality: default_quality.clone(),
    })
}

fn parse_rev(raw: &str) -> Option<u64> {
    if let Ok(n) = raw.parse::<u64>() {
        return Some(n);
    }
    if let Some(rest) = raw.strip_prefix("rev:") {
        return rest.parse::<u64>().ok();
    }
    if let Some(rest) = raw.strip_prefix('r')
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return rest.parse::<u64>().ok();
    }
    None
}

fn read_scene_value(path: &Path, usage: &str) -> Result<Value, Error> {
    let text = read_text(path, usage)?;
    serde_json::from_str(&text).map_err(|e| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            format!("cannot read scene JSON: {e}"),
            "repair the scene file",
        )
    })
}

fn materialize(
    gpu: &Device,
    src: Source,
    scene_path: &Path,
    time: &rendom_core::FilmTime,
    frame_idx: u32,
) -> Result<(String, Frame, BTreeMap<u32, String>), Error> {
    match src {
        Source::Png(p, label) => {
            let img = read_png(&p).map_err(of_output)?;
            let mut frame = Frame::new(img.size(), Default::default());
            frame
                .add_layer(rendom_image::Layer::color(img).map_err(rendom_render::error::of_image)?)
                .map_err(rendom_render::error::of_image)?;
            Ok((label, frame, BTreeMap::new()))
        }
        Source::Rendered {
            label,
            value,
            quality,
        } => {
            let (frame, ids) =
                render_value_at(gpu, &value, scene_path, time, &quality, frame_idx)?;
            Ok((label, frame, ids))
        }
    }
}

fn format_compare_json(
    data: &rendom_sheet::CompareData,
    out_path: &Path,
    frame: Option<u32>,
) -> Value {
    let mut obj = serde_json::to_value(data).unwrap_or_else(|_| json!({}));
    if let Some(map) = obj.as_object_mut() {
        map.insert("file".into(), file(out_path));
        if let Some(f) = frame {
            map.insert("frame".into(), json!(f));
        }
    }
    tidy(obj)
}

fn slug(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "cmp".into() } else { s }
}
