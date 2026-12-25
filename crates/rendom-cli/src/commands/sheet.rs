//! `rendom sheet`: contact sheets (`--every`, `--strikes`, `--shot`, `--at`) and knob preview
//! sheets (`--knob <thing>.<knob> --at T`, low / default / high side by side without changing
//! the scene).

use crate::commands::draw::{film_time, open_gpu, render_frames, render_value_at, resolve_frame, resolve_quality};
use crate::commands::knobs::{apply_in_memory, choose_samples, format_setting, resolve_knob, setting_to_json};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, file, tidy};
use crate::commands::{frame_file_path, of_output, parse_range, read_text, total_frames};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, FilmTime};
use rendom_output::read_png;
use rendom_render::FileFormat;
use rendom_sheet::{
    ContactFrame, ContactSheetOptions, KnobSheetOptions, KnobTile, StrikeMarker,
    build_contact_sheet, build_knob_sheet, build_strike_sheet, recommended_step, write_sheet_png,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const DEFAULT_MAX_TILES: usize = 48;
const DEFAULT_SHOT_TILES: usize = 12;

pub const COMMANDS: &[Command] = &[Command {
    path: &["sheet"],
    topic: "sheets",
    summary: "Draw a contact sheet (--every, --strikes, --shot, --at) or a knob sheet (--knob THING.KNOB --at T).",
    usage: "rendom sheet (--knob THING.KNOB --at T | --every S | --strikes | --shot N | --at T1,T2) [--range A..B] [--low V] [--high V] [--values V1,V2,V3] [--quality NAME] [--samples N] [--dir DIR] [--columns N] [--max N] [--out FILE] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "--knob",
            value: "THING.KNOB",
            required: false,
            unit: "look.knob, object.knob, object.node.knob, or part.knob",
            default: "none",
            about: "Draw low, default, and high values of one knob side by side without changing the scene; needs --at.",
        },
        Arg {
            name: "--every",
            value: "S",
            required: false,
            unit: "seconds (0.5) or frames (12f)",
            default: "none",
            about: "Take one frame every S across the film, --range, or --shot.",
        },
        Arg {
            name: "--strikes",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Draw the frame before, at, and after every named strike.",
        },
        Arg {
            name: "--shot",
            value: "N",
            required: false,
            unit: "shot name or 1-based shot number",
            default: "none",
            about: "Draw frames across one shot.",
        },
        Arg {
            name: "--at",
            value: "T",
            required: false,
            unit: "moment (0f, 1.5, strike) or comma-separated list T1,T2,...",
            default: "none",
            about: "One moment (with --knob) or specific moments for a contact sheet.",
        },
        Arg {
            name: "--range",
            value: "A..B",
            required: false,
            unit: "frame or time range",
            default: "whole film",
            about: "Limit --every to this frame range.",
        },
        Arg {
            name: "--low",
            value: "V",
            required: false,
            unit: "knob value",
            default: "auto from knob range",
            about: "Override the low value on a --knob sheet.",
        },
        Arg {
            name: "--high",
            value: "V",
            required: false,
            unit: "knob value",
            default: "auto from knob range",
            about: "Override the high value on a --knob sheet.",
        },
        Arg {
            name: "--values",
            value: "V1,V2,V3",
            required: false,
            unit: "comma-separated knob values",
            default: "auto (low, default, high)",
            about: "Explicit values to show on a --knob sheet.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: "draft",
            about: "Render quality when frames are drawn on the card.",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "from --quality",
            about: "Override samples per pixel for faster sheets.",
        },
        Arg {
            name: "--dir",
            value: "DIR",
            required: false,
            unit: "directory path",
            default: "render directly on the card",
            about: "Reuse already-rendered f_NNNNN.png frames from this directory when present.",
        },
        Arg {
            name: "--columns",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "6",
            about: "Number of tiles per row on a contact sheet.",
        },
        Arg {
            name: "--max",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "48",
            about: "Maximum tiles allowed on one sheet before refusing with sheet.too_many.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.png)",
            default: "out/sheet_*.png or out/knob_*.png",
            about: "Output PNG path for the sheet.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom sheet --at 0f,12f --scene scene.json --out out/sheet_at.png",
        needs_gpu: true,
        expect: "JSON envelope with data.file, data.tile_count, data.tiles, and data.image_size.",
    },
    errors: &[
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Missing mode flag, conflicting modes, or invalid number/extension.",
        },
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "The scene file does not exist.",
        },
        ErrorDoc {
            code: "scene.unknown_name",
            failure: Failure::NotFound,
            when: "The shot, look, object, or part does not exist; answer suggests nearest names.",
        },
        ErrorDoc {
            code: "knob.unknown",
            failure: Failure::NotFound,
            when: "The requested knob does not exist on that target; answer suggests nearest knobs.",
        },
        ErrorDoc {
            code: "knob.outside",
            failure: Failure::Refused,
            when: "An override value for --low, --high, or --values lies outside the knob's range.",
        },
        ErrorDoc {
            code: "sheet.too_many",
            failure: Failure::Refused,
            when: "More tiles than --max; the answer names the step that fits.",
        },
        ErrorDoc {
            code: "sheet.empty",
            failure: Failure::Refused,
            when: "No frames or strikes were found to place on the sheet.",
        },
        ErrorDoc {
            code: "clock.outside",
            failure: Failure::NotFound,
            when: "A requested moment or range lies outside the film.",
        },
    ],
    next: "Inspect data.file with your eyes, then change the scene or compare revisions.",
    needs_gpu: true,
    run: Action::Json(run_sheet),
}];

fn run_sheet(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), sheet(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn sheet(words: &Words) -> Answer {
    words.exactly::<0>("flags only (no positional words)")?;
    let has_knob = words.has("--knob");
    let has_every = words.has("--every");
    let has_strikes = words.has("--strikes");
    let has_shot = words.has("--shot");
    let has_at = words.has("--at");

    if has_knob {
        if has_every || has_strikes || has_shot {
            return Err(words.wrong("--knob cannot be combined with --every, --strikes, or --shot"));
        }
        return run_knob_sheet(words);
    }

    let mode_count = usize::from(has_every)
        + usize::from(has_strikes)
        + usize::from(has_shot && !has_every)
        + usize::from(has_at);
    if mode_count == 0 {
        return Err(words.wrong(
            "choose one mode: --knob THING.KNOB --at T, --every S, --strikes, --shot N, or --at T1,T2",
        ));
    }
    if mode_count > 1 {
        return Err(words.wrong(
            "choose only one of --every, --strikes, --shot (optionally with --every), or --at",
        ));
    }

    let max_images: usize = words
        .number("--max")?
        .unwrap_or(DEFAULT_MAX_TILES);
    let columns: u32 = words.number("--columns")?.unwrap_or(6);
    if max_images == 0 || columns == 0 {
        return Err(words.wrong("--max and --columns must be >= 1"));
    }
    let samples: Option<u32> = words.number("--samples")?;
    if samples == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let quality = resolve_quality(words.get("--quality"), samples)?;
    let path = words.scene();
    let explicit_time = words.get("--time").map(PathBuf::from);
    let loaded = load::scene(&path, || {
        Ok(crate::commands::load_time(Some(&path), explicit_time.as_deref(), words.usage)?
            .time
            .strikes)
    })?;
    let scene = &loaded.scene;
    let time = film_time(&path, explicit_time.as_deref(), words.usage, scene)?;
    let total = total_frames(&time)?;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let frame_dir = words.get("--dir").map(PathBuf::from);

    let strike_by_frame = strikes_by_frame(&time, total);

    if has_strikes {
        let mut markers: Vec<StrikeMarker> = time
            .strikes
            .0
            .iter()
            .filter_map(|(name, tick)| {
                let f = time.rate.tick_to_frame(*tick);
                (0..i64::from(total))
                    .contains(&f)
                    .then(|| StrikeMarker::new(name.to_string(), f as u32))
            })
            .collect();
        markers.sort_by(|a, b| a.frame_index.cmp(&b.frame_index).then(a.name.cmp(&b.name)));
        if markers.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "sheet.empty",
                "the time file has no strikes inside the film",
                "add strikes with `rendom clock set`, or use `rendom sheet --every 0.5`",
            ));
        }
        let tile_count = markers.len() * 3;
        if tile_count > max_images {
            let max_strikes = (max_images / 3).max(1);
            let step = recommended_step(markers.len(), max_strikes);
            return Err(Error::new(
                Failure::Refused,
                "sheet.too_many",
                format!(
                    "{} strikes ({tile_count} tiles: before/at/after) exceed limit of {max_images} tiles",
                    markers.len()
                ),
                format!(
                    "raise --max {tile_count}, or select every {step} strikes to fit within {max_images} tiles"
                ),
            ));
        }
        let mut needed: Vec<u32> = Vec::new();
        for m in &markers {
            if let Some(prev) = m.frame_index.checked_sub(1)
                && frame_in_any_shot(scene, &time, prev)
            {
                needed.push(prev);
            }
            if frame_in_any_shot(scene, &time, m.frame_index) {
                needed.push(m.frame_index);
            }
            if m.frame_index + 1 < total && frame_in_any_shot(scene, &time, m.frame_index + 1) {
                needed.push(m.frame_index + 1);
            }
        }
        needed.sort_unstable();
        needed.dedup();
        let contact_frames = obtain_contact_frames(
            &needed,
            scene,
            &time,
            folder,
            &quality,
            frame_dir.as_deref(),
            &strike_by_frame,
        )?;
        let out_path = output_png(words, "out/sheet_strikes.png")?;
        let opts = ContactSheetOptions {
            title: "STRIKE SHEET (BEFORE / AT / AFTER)".into(),
            columns: 3,
            max_images,
            ..Default::default()
        };
        let built = build_strike_sheet(&contact_frames, &markers, &opts)?;
        write_sheet_png(&built.image, &out_path)?;
        let mut data = serde_json::to_value(&built.data).unwrap_or_else(|_| json!({}));
        if let Some(m) = data.as_object_mut() {
            m.insert("mode".into(), json!("strikes"));
            m.insert("file".into(), file(&out_path));
        }
        return Ok((tidy(data), Vec::new()));
    }

    let (mode, title, default_out, indices) = if has_at {
        let raw_list = words.get("--at").unwrap_or_default();
        let mut indices = Vec::new();
        for part in raw_list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            indices.push(resolve_frame(part, &time)?);
        }
        if indices.is_empty() {
            return Err(words.wrong("--at needs one or more moments separated by commas"));
        }
        (
            "at",
            format!("CONTACT SHEET  —  @ {raw_list}"),
            "out/sheet_at.png".to_owned(),
            indices,
        )
    } else if has_shot && !has_every {
        let shot_arg = words.get("--shot").unwrap_or_default();
        let (shot_name, start_f, end_f) = resolve_shot_range(scene, &time, shot_arg, total)?;
        let span = (end_f - start_f) as usize;
        let limit = DEFAULT_SHOT_TILES.min(max_images).max(1);
        let indices = if span <= limit {
            (start_f..end_f).collect()
        } else {
            sample_evenly(start_f, end_f, limit)
        };
        (
            "shot",
            format!("SHOT {shot_name}  (f{start_f:04}..f{end_f:04})"),
            format!("out/sheet_shot_{shot_name}.png"),
            indices,
        )
    } else {
        // `--every S` (optionally scoped by `--shot N` or `--range A..B`)
        let every_raw = words.get("--every").unwrap_or_default();
        let step = parse_step_frames(every_raw, &time, words.usage)?;
        let (start_f, end_f, scope_lbl) = if let Some(shot_arg) = words.get("--shot") {
            let (sname, s, e) = resolve_shot_range(scene, &time, shot_arg, total)?;
            (s, e, format!("shot {sname}"))
        } else if let Some(range_raw) = words.get("--range") {
            let (s, e) = parse_range(range_raw, &time, words.usage)?;
            (s, e, format!("range {range_raw}"))
        } else {
            let (s, e) = shot_span(scene, &time, total);
            (s, e, format!("{s}f..{e}f"))
        };
        let mut indices = Vec::new();
        let mut f = start_f;
        while f < end_f {
            if frame_in_any_shot(scene, &time, f) {
                indices.push(f);
            }
            match f.checked_add(step) {
                Some(next) => f = next,
                None => break,
            }
        }
        if indices.len() > max_images {
            let total_span = (end_f - start_f) as usize;
            let fit_frames = recommended_step(total_span, max_images);
            let (fps_n, fps_d) = time.rate.parts();
            let fps = f64::from(fps_n) / f64::from(fps_d);
            let fit_sec = (fit_frames as f64 / fps * 100.0).ceil() / 100.0;
            return Err(Error::new(
                Failure::Refused,
                "sheet.too_many",
                format!(
                    "{} frames (every {every_raw} across {scope_lbl}) exceed the limit of {max_images} tiles",
                    indices.len()
                ),
                format!(
                    "use --every {fit_frames}f (about --every {fit_sec:.2}) or --max {} to fit",
                    indices.len()
                ),
            ));
        }
        (
            "every",
            format!("CONTACT SHEET  —  every {every_raw} ({scope_lbl})"),
            "out/sheet_every.png".to_owned(),
            indices,
        )
    };

    if indices.len() > max_images {
        let step = recommended_step(indices.len(), max_images);
        return Err(Error::new(
            Failure::Refused,
            "sheet.too_many",
            format!("{} frames exceed the limit of {max_images} tiles", indices.len()),
            format!("take every {step} frame or raise --max {}", indices.len()),
        ));
    }

    let contact_frames = obtain_contact_frames(
        &indices,
        scene,
        &time,
        folder,
        &quality,
        frame_dir.as_deref(),
        &strike_by_frame,
    )?;
    let out_path = output_png(words, &default_out)?;
    let opts = ContactSheetOptions {
        title,
        columns,
        max_images,
        ..Default::default()
    };
    let built = build_contact_sheet(&contact_frames, &opts)?;
    write_sheet_png(&built.image, &out_path)?;
    let mut data = serde_json::to_value(&built.data).unwrap_or_else(|_| json!({}));
    if let Some(m) = data.as_object_mut() {
        m.insert("mode".into(), json!(mode));
        m.insert("file".into(), file(&out_path));
    }
    Ok((tidy(data), Vec::new()))
}

fn run_knob_sheet(words: &Words) -> Answer {
    let spec = words.get("--knob").expect("checked has_knob");
    let at_raw = words
        .get("--at")
        .ok_or_else(|| words.wrong("--knob needs --at T (e.g. --at 0f or --at light.on)"))?;
    let samples_override: Option<u32> = words.number("--samples")?;
    if samples_override == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let quality = resolve_quality(words.get("--quality"), samples_override)?;

    let path = words.scene();
    let text = read_text(&path, words.usage)?;
    let written: Value = serde_json::from_str(&text).map_err(|e| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            format!("cannot read scene JSON: {e}"),
            "repair the scene JSON before building a knob sheet",
        )
    })?;

    let resolved = resolve_knob(&written, spec)?;
    let chosen = choose_samples(
        &resolved,
        words.get("--low"),
        words.get("--high"),
        words.get("--values"),
    )?;

    let explicit_time = words.get("--time").map(PathBuf::from);
    let base_loaded = load::scene_from_value(&written, &path, || {
        Ok(crate::commands::load_time(Some(&path), explicit_time.as_deref(), words.usage)?
            .time
            .strikes)
    })?;
    let time = film_time(&path, explicit_time.as_deref(), words.usage, &base_loaded.scene)?;
    let frame_idx = resolve_frame(at_raw, &time)?;

    let gpu = open_gpu()?;
    let mut tiles = Vec::with_capacity(chosen.len());
    let mut value_records = Vec::with_capacity(chosen.len());

    for (role, setting) in &chosen {
        let candidate = apply_in_memory(&written, &resolved, setting);
        let (frame, _) = render_value_at(&gpu, &candidate, &path, &time, &quality, frame_idx)?;
        let color = frame
            .color()
            .ok_or_else(|| {
                Error::new(
                    Failure::Engine,
                    "sheet.invalid_image",
                    "rendered frame has no colour layer",
                    "this is an engine fault",
                )
            })?
            .image()
            .clone();
        let value_label = format_setting(setting, &resolved.knob.unit);
        tiles.push(KnobTile::new(role.clone(), value_label.clone(), color));
        value_records.push(json!({
            "role": role.to_ascii_lowercase(),
            "value": setting_to_json(setting),
            "label": value_label,
        }));
    }

    let default_label = resolved
        .knob
        .default
        .as_ref()
        .map(|s| format_setting(s, &resolved.knob.unit))
        .unwrap_or_else(|| "none".to_owned());
    let current_label = resolved
        .current
        .as_ref()
        .filter(|cur| Some(*cur) != resolved.knob.default.as_ref())
        .map(|cur| format_setting(cur, &resolved.knob.unit));

    let raw_range = resolved.knob.allowed();
    let clean_range = if resolved.knob.unit == "1" {
        raw_range.strip_suffix(" 1").unwrap_or(&raw_range).to_owned()
    } else {
        raw_range
    };

    let opts = KnobSheetOptions {
        target: resolved.target_label.clone(),
        knob: resolved.knob.name.to_string(),
        unit: resolved.knob.unit.to_string(),
        range: clean_range,
        default_label: default_label.clone(),
        see: resolved.knob.see.to_string(),
        at: Some(at_raw.to_owned()),
        current: current_label,
        ..Default::default()
    };
    let built = build_knob_sheet(&tiles, &opts)?;
    let default_out = format!(
        "out/knob_{}_{}.png",
        slug(&resolved.target_label),
        slug(&resolved.knob.name)
    );
    let out_path = output_png(words, &default_out)?;
    write_sheet_png(&built.image, &out_path)?;

    let high_val = chosen
        .last()
        .map(|(_, s)| setting_to_json(s).to_string())
        .unwrap_or_default();
    let data = json!({
        "mode": "knob",
        "file": file(&out_path),
        "at": at_raw,
        "frame": frame_idx,
        "scene_unchanged": true,
        "knob": {
            "target": resolved.target_label,
            "name": resolved.knob.name,
            "unit": resolved.knob.unit,
            "range": resolved.knob.allowed(),
            "default": resolved.knob.default.as_ref().map(setting_to_json),
            "see": resolved.knob.see,
            "fine": resolved.knob.fine,
            "set_path": resolved.set_path,
        },
        "values": value_records,
        "mean_low_high_diff": built.data.mean_low_high_diff,
        "max_low_high_diff": built.data.max_low_high_diff,
        "image_size": built.data.image_size,
        "tiles": built.data.tiles,
    });
    let next = vec![format!(
        "rendom scene set {} {} --dry-run",
        resolved.set_path, high_val
    )];
    Ok((tidy(data), next))
}

fn obtain_contact_frames(
    indices: &[u32],
    scene: &rendom_scene::Scene,
    time: &FilmTime,
    folder: &Path,
    quality: &rendom_render::Quality,
    frame_dir: Option<&Path>,
    strike_by_frame: &BTreeMap<u32, String>,
) -> Result<Vec<ContactFrame>, Error> {
    let mut loaded_map: BTreeMap<u32, rendom_image::Image> = BTreeMap::new();
    let mut missing: Vec<u32> = Vec::new();
    for &idx in indices {
        if loaded_map.contains_key(&idx) {
            continue;
        }
        if let Some(dir) = frame_dir {
            let p = frame_file_path(dir, idx, FileFormat::Png8Fast);
            if p.is_file() {
                let img = read_png(&p).map_err(of_output)?;
                loaded_map.insert(idx, img);
                continue;
            }
        }
        if !missing.contains(&idx) {
            missing.push(idx);
        }
    }
    if !missing.is_empty() {
        let gpu = open_gpu()?;
        let rendered = render_frames(&gpu, scene, time, folder, quality, &missing)?;
        for (idx, frame) in missing.into_iter().zip(rendered) {
            let img = frame
                .color()
                .ok_or_else(|| {
                    Error::new(
                        Failure::Engine,
                        "sheet.invalid_image",
                        format!("rendered frame {idx} has no colour layer"),
                        "this is an engine fault",
                    )
                })?
                .image()
                .clone();
            loaded_map.insert(idx, img);
        }
    }

    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        let img = loaded_map.get(&idx).expect("frame loaded or rendered").clone();
        let secs = time.rate.frame_to_tick(i64::from(idx)).seconds();
        let strike = strike_by_frame.get(&idx).cloned();
        out.push(ContactFrame::new(img, idx, secs, strike));
    }
    Ok(out)
}

fn frame_in_any_shot(scene: &rendom_scene::Scene, time: &FilmTime, frame: u32) -> bool {
    let tick = time.rate.frame_to_tick(i64::from(frame));
    scene.shots.iter().any(|shot| {
        let Ok(from) = shot.from.resolve(&time.strikes) else {
            return false;
        };
        let Ok(to) = shot.to.resolve(&time.strikes) else {
            return false;
        };
        tick >= from && tick < to
    })
}

fn shot_span(scene: &rendom_scene::Scene, time: &FilmTime, total: u32) -> (u32, u32) {
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    for shot in &scene.shots {
        if let (Ok(from), Ok(to)) = (
            shot.from.resolve(&time.strikes),
            shot.to.resolve(&time.strikes),
        ) {
            let s = time.rate.tick_to_frame(from).clamp(0, i64::from(total)) as u32;
            let e = time.rate.tick_to_frame(to).clamp(0, i64::from(total)) as u32;
            if s < e {
                lo = lo.min(s);
                hi = hi.max(e);
            }
        }
    }
    if lo < hi { (lo, hi) } else { (0, total) }
}

fn strikes_by_frame(time: &FilmTime, total: u32) -> BTreeMap<u32, String> {
    let mut map: BTreeMap<u32, String> = BTreeMap::new();
    for (name, tick) in &time.strikes.0 {
        let f = time.rate.tick_to_frame(*tick);
        if (0..i64::from(total)).contains(&f) {
            map.entry(f as u32)
                .and_modify(|existing| {
                    existing.push_str(", ");
                    existing.push_str(name.as_str());
                })
                .or_insert_with(|| name.to_string());
        }
    }
    map
}

fn resolve_shot_range(
    scene: &rendom_scene::Scene,
    time: &FilmTime,
    asked: &str,
    total: u32,
) -> Result<(String, u32, u32), Error> {
    let shot = scene
        .shots
        .iter()
        .find(|s| s.name.as_str() == asked)
        .or_else(|| {
            let n: usize = asked.parse().ok()?;
            if n >= 1 {
                scene.shots.get(n - 1)
            } else {
                scene.shots.first()
            }
        });
    let Some(shot) = shot else {
        let known: Vec<&str> = scene.shots.iter().map(|s| s.name.as_str()).collect();
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no shot \"{asked}\" in the scene"),
            format!("known shots: {}", known.join(", ")),
        ));
    };
    let start_tick = shot.from.resolve(&time.strikes)?;
    let end_tick = shot.to.resolve(&time.strikes)?;
    let start_f = time.rate.tick_to_frame(start_tick).clamp(0, i64::from(total)) as u32;
    let end_f = time.rate.tick_to_frame(end_tick).clamp(0, i64::from(total)) as u32;
    if start_f >= end_f {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            format!("shot \"{}\" has no frames in the film (f{start_f}..f{end_f})", shot.name),
            "check the shot times and film end",
        ));
    }
    Ok((shot.name.to_string(), start_f, end_f))
}

fn sample_evenly(start: u32, end: u32, count: usize) -> Vec<u32> {
    let span = end - start;
    if count <= 1 || span <= 1 {
        return vec![start];
    }
    let last = end - 1;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let f = start + ((u64::from(last - start) * i as u64) / (count - 1) as u64) as u32;
        if out.last() != Some(&f) {
            out.push(f);
        }
    }
    out
}

fn parse_step_frames(raw: &str, time: &FilmTime, usage: &str) -> Result<u32, Error> {
    let trimmed = raw.trim();
    if let Some(digits) = trimmed.strip_suffix('f') {
        let n: u32 = digits.parse().ok().filter(|&n| n >= 1).ok_or_else(|| {
            crate::commands::usage_error(format!("--every \"{raw}\" must be >= 1f"), usage)
        })?;
        return Ok(n);
    }
    let secs: f64 = trimmed
        .parse()
        .ok()
        .filter(|s: &f64| s.is_finite() && *s > 0.0)
        .ok_or_else(|| {
            crate::commands::usage_error(
                format!("--every \"{raw}\" must be positive seconds (e.g. 0.5) or frames (e.g. 12f)"),
                usage,
            )
        })?;
    let (fps_n, fps_d) = time.rate.parts();
            let fps = f64::from(fps_n) / f64::from(fps_d);
    Ok((secs * fps).round().max(1.0) as u32)
}

fn output_png(words: &Words, default: &str) -> Result<PathBuf, Error> {
    match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if !p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            {
                return Err(words.wrong(format!("--out \"{raw}\" must end with .png")));
            }
            Ok(p)
        }
        None => Ok(PathBuf::from(default)),
    }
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
    if s.is_empty() { "knob".into() } else { s }
}
