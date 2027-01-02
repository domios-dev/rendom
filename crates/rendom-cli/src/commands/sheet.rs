//! `rendom sheet`: contact sheets (`--every`, `--strikes`, `--shot`, `--at`) and knob preview
//! sheets (`--knob <thing>.<knob> --at T`, low / default / high side by side without changing
//! the scene).

use crate::commands::draw::{film_time, open_gpu, render_ready_frames, render_value_at, resolve_frame, resolve_quality};
use crate::commands::knobs::{
    KnobTarget, ResolvedKnob, TableTint, apply_all_in_memory, choose_samples, detect_table_tints,
    format_setting, knob_multiplied_by_table_colour, resolve_knobs, setting_to_json,
};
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
    summary: "Draw a contact sheet of moments, or a knob sheet (--knob THING.KNOB --at T).",
    usage: "rendom sheet (--knob THING.KNOB --at T | --every S | --strikes | --shot N | --at T1,T2) [--range A..B] [--low V] [--high V] [--values V1,V2,V3] [--quality NAME] [--samples N] [--dir DIR] [--columns N] [--max N] [--out FILE] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "--knob",
            value: "THING.KNOB",
            required: false,
            unit: "look.knob, object.knob, object.node.knob, or part.knob",
            default: "none",
            about: "Low/default/high preview of one knob without editing the scene; needs --at.",
        },
        Arg {
            name: "--every",
            value: "S",
            required: false,
            unit: "seconds (0.5) or frames (12f)",
            default: "none",
            about: "Sample one frame every S across the film, --range, or --shot.",
        },
        Arg {
            name: "--strikes",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Frame before, at, and after each named strike.",
        },
        Arg {
            name: "--shot",
            value: "N",
            required: false,
            unit: "shot name or 1-based shot number",
            default: "none",
            about: "Frames across one shot.",
        },
        Arg {
            name: "--at",
            value: "T",
            required: false,
            unit: "moment (0f, 1.5, strike) or T1,T2,...",
            default: "none",
            about: "Moment for --knob, or specific moments for a contact sheet.",
        },
        Arg {
            name: "--range",
            value: "A..B",
            required: false,
            unit: "frame or time range",
            default: "whole film",
            about: "Limit --every to this range.",
        },
        Arg {
            name: "--low",
            value: "V",
            required: false,
            unit: "knob value",
            default: "auto from knob range",
            about: "Override low value on a --knob sheet.",
        },
        Arg {
            name: "--high",
            value: "V",
            required: false,
            unit: "knob value",
            default: "auto from knob range",
            about: "Override high value on a --knob sheet.",
        },
        Arg {
            name: "--values",
            value: "V1,V2,V3",
            required: false,
            unit: "comma-separated knob values",
            default: "auto (low, default, high)",
            about: "Explicit values for a --knob sheet.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: rendom_render::Quality::DEFAULT,
            about: "Render quality when drawing frames.",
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
            name: "--dir",
            value: "DIR",
            required: false,
            unit: "directory path",
            default: "render on GPU",
            about: "Reuse existing f_NNNNN.png frames from DIR.",
        },
        Arg {
            name: "--columns",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "6",
            about: "Tiles per row.",
        },
        Arg {
            name: "--max",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "48",
            about: "Tile cap before refusing with sheet.too_many.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.png)",
            default: "out/sheet_*.png or out/knob_*.png",
            about: "Output PNG path.",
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
            when: "Missing or conflicting mode flag, or invalid number/extension.",
        },
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "Scene file does not exist.",
        },
        ErrorDoc {
            code: "scene.unknown_name",
            failure: Failure::NotFound,
            when: "Unknown shot, look, object, or part (suggests nearest).",
        },
        ErrorDoc {
            code: "knob.unknown",
            failure: Failure::NotFound,
            when: "Unknown knob on target (suggests nearest).",
        },
        ErrorDoc {
            code: "knob.outside",
            failure: Failure::Refused,
            when: "--low, --high, or --values outside knob range.",
        },
        ErrorDoc {
            code: "sheet.too_many",
            failure: Failure::Refused,
            when: "Tile count exceeds --max; answer names a fitting step.",
        },
        ErrorDoc {
            code: "sheet.empty",
            failure: Failure::Refused,
            when: "No frames or strikes matched.",
        },
        ErrorDoc {
            code: "clock.outside",
            failure: Failure::NotFound,
            when: "Moment or range outside the film.",
        },
    ],
    next: "Inspect data.file, then edit the scene or compare revisions.",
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
    let snapshot = load::snapshot(scene, &time, folder, Some(&path))?;
    let film = snapshot.film();
    let (scene, time) = (film.scene, film.time);
    let quality = quality.for_frame(scene.frame);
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
            film,
            &path,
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
        film,
        &path,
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

    let resolved_list = resolve_knobs(&written, spec)?;
    let primary = &resolved_list[0];
    let target_label = if resolved_list.len() == 1 {
        primary.target_label.clone()
    } else {
        resolved_list
            .iter()
            .map(|r| r.target_label.as_str())
            .collect::<Vec<_>>()
            .join(",")
    };
    let chosen = choose_samples(
        primary,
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
    let authored_time = film_time(&path, explicit_time.as_deref(), words.usage, &base_loaded.scene)?;
    let folder = path.parent().unwrap_or_else(|| Path::new("."));
    let snapshot = load::snapshot(&base_loaded.scene, &authored_time, folder, Some(&path))?;
    let film = snapshot.film();
    let quality = quality.for_frame(film.scene.frame);
    let time = film.time;
    let frame_idx = resolve_frame(at_raw, time)?;

    let gpu = open_gpu()?;
    let mut tiles = Vec::with_capacity(chosen.samples.len());
    let mut value_records = Vec::with_capacity(chosen.samples.len());

    for choice in &chosen.samples {
        let candidate = apply_all_in_memory(&written, &resolved_list, &choice.setting);
        let (frame, _) = render_value_at(&gpu, &candidate, &path, &authored_time, &quality, frame_idx)?;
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
        let value_label = format_setting(&choice.setting, &primary.knob.unit);
        let mut tile = KnobTile::new(choice.role.clone(), value_label.clone(), color);
        if let Some(ids_layer) = frame.layers_of_kind(rendom_image::LayerKind::Ids).next() {
            tile = tile.with_ids(ids_layer.image().clone());
        }
        if let Some(note) = &choice.note {
            tile = tile.with_note(note.clone());
        }
        tiles.push(tile);
        let mut rec = json!({
            "role": choice.role.to_ascii_lowercase(),
            "value": setting_to_json(&choice.setting),
            "label": value_label,
        });
        if let Some(note) = &choice.note
            && let Some(obj) = rec.as_object_mut()
        {
            obj.insert("note".into(), Value::String(note.clone()));
        }
        value_records.push(rec);
    }

    let default_label = primary
        .knob
        .default
        .as_ref()
        .map(|s| format_setting(s, &primary.knob.unit))
        .unwrap_or_else(|| "none".to_owned());
    let current_label = if resolved_list.len() == 1 {
        primary
            .current
            .as_ref()
            .filter(|cur| Some(*cur) != primary.knob.default.as_ref())
            .map(|cur| format_setting(cur, &primary.knob.unit))
    } else {
        None
    };

    let raw_range = primary.knob.allowed();
    let clean_range = if primary.knob.unit == "1" {
        raw_range.strip_suffix(" 1").unwrap_or(&raw_range).to_owned()
    } else {
        raw_range
    };

    let better = suggest_better_view(film, &written, &resolved_list, frame_idx)?;
    let table_tints = collect_knob_table_tints(&base_loaded.scene, &path, &resolved_list);
    let tint_note = if table_tints.is_empty() {
        None
    } else {
        Some(
            table_tints
                .iter()
                .map(TableTint::summary_text)
                .collect::<Vec<_>>()
                .join(" | "),
        )
    };

    let target_object_ids = collect_target_object_ids(&base_loaded.scene, &written, &resolved_list);
    let opts = KnobSheetOptions {
        target: target_label.clone(),
        knob: primary.knob.name.to_string(),
        unit: primary.knob.unit.to_string(),
        range: clean_range,
        default_label: default_label.clone(),
        see: primary.knob.see.to_string(),
        at: Some(at_raw.to_owned()),
        current: current_label,
        range_note: chosen.range_note.clone(),
        tint_note,
        better_view: Some(better.message.clone()),
        target_object_ids,
        ..Default::default()
    };
    let built = build_knob_sheet(&tiles, &opts)?;
    let default_out = format!(
        "out/knob_{}_{}.png",
        slug(&target_label),
        slug(&primary.knob.name)
    );
    let out_path = output_png(words, &default_out)?;
    write_sheet_png(&built.image, &out_path)?;

    let high_val = chosen
        .samples
        .last()
        .map(|c| setting_to_json(&c.setting).to_string())
        .unwrap_or_default();
    let set_paths: Vec<&str> = resolved_list.iter().map(|r| r.set_path.as_str()).collect();
    let mut data = json!({
        "mode": "knob",
        "file": file(&out_path),
        "at": at_raw,
        "frame": frame_idx,
        "scene_unchanged": true,
        "knob": {
            "target": target_label,
            "name": primary.knob.name,
            "unit": primary.knob.unit,
            "range": primary.knob.allowed(),
            "default": primary.knob.default.as_ref().map(setting_to_json),
            "see": primary.knob.see,
            "fine": primary.knob.fine,
            "set_path": primary.set_path,
            "set_paths": set_paths,
        },
        "values": value_records,
        "mean_low_high_diff": built.data.mean_low_high_diff,
        "max_low_high_diff": built.data.max_low_high_diff,
        "barely_visible": built.data.barely_visible,
        "image_size": built.data.image_size,
        "tiles": built.data.tiles,
    });
    if let Some(tm) = built.data.thing_mean_diff
        && let Some(obj) = data.as_object_mut()
    {
        obj.insert("thing_mean_diff".into(), json!(tm));
    }
    if let Some(tp) = built.data.thing_p95_diff
        && let Some(obj) = data.as_object_mut()
    {
        obj.insert("thing_p95_diff".into(), json!(tp));
    }
    if let Some(note) = &built.data.range_note
        && let Some(obj) = data.as_object_mut()
    {
        obj.insert("range_note".into(), Value::String(note.clone()));
    }
    if let Some(hint) = &built.data.better_view
        && let Some(obj) = data.as_object_mut()
    {
        obj.insert("better_view".into(), Value::String(hint.clone()));
    }
    if !table_tints.is_empty()
        && let Some(obj) = data.as_object_mut()
    {
        obj.insert(
            "table_tint".into(),
            Value::Array(table_tints.iter().map(TableTint::to_json).collect()),
        );
    }
    let mut next = Vec::new();
    if built.data.barely_visible
        && let Some(retry_at) = better.retry_at
    {
        next.push(format!("rendom sheet --knob {spec} --at {retry_at}"));
    }
    for tint in &table_tints {
        next.push(tint.clear_command.clone());
    }
    let next_set_target = if resolved_list.len() == 1 {
        primary.set_path.clone()
    } else {
        spec.to_owned()
    };
    next.push(format!(
        "rendom scene set {} {} --dry-run",
        next_set_target, high_val
    ));
    Ok((tidy(data), next))
}

/// Collects the `ObjectId`s of the specific objects affected by `resolved_list` so `barely_visible`
/// can judge perceptual change on the thing itself. Returns empty for global looks (lights, sky,
/// moon, fog, finish, picture style, or `material.pane`'s `cast` which lights nearby surfaces) and for grains.
fn collect_target_object_ids(
    scene: &rendom_scene::Scene,
    written: &Value,
    resolved_list: &[ResolvedKnob],
) -> Vec<u32> {
    let mut ids = Vec::new();
    for r in resolved_list {
        match &r.target {
            KnobTarget::Look { look_name } => {
                let Some((_, look)) = scene
                    .looks
                    .iter()
                    .find(|(k, _)| k.as_str() == look_name.as_str())
                else {
                    return Vec::new();
                };
                let kind = look.kind.as_str();
                if !kind.starts_with("material.") || (kind == "material.pane" && r.knob.name == "cast") {
                    return Vec::new();
                }
                for obj in &scene.objects {
                    if obj.look.as_str() == look_name.as_str() && !ids.contains(&obj.id().0) {
                        ids.push(obj.id().0);
                    }
                }
            }
            KnobTarget::PictureStyle => return Vec::new(),
            KnobTarget::OperatorNode { object_name, .. } | KnobTarget::PartObject { object_name } => {
                let slash_prefix = format!("{object_name}/");
                for obj in &scene.objects {
                    let n = obj.name.as_str();
                    if (n == object_name || n.starts_with(&slash_prefix)) && !ids.contains(&obj.id().0) {
                        ids.push(obj.id().0);
                    }
                }
            }
            KnobTarget::PartDef { .. } => {
                for name in target_object_names(scene, written, r) {
                    if let Some(obj) = scene.object(&name)
                        && !ids.contains(&obj.id().0)
                    {
                        ids.push(obj.id().0);
                    }
                }
            }
        }
    }
    // the grains of a dust are in no layer of ids, so the whole picture has to tell
    let grains = |o: &rendom_scene::Object| matches!(o.build, rendom_scene::Build::Points { .. });
    if scene.objects.iter().any(|o| grains(o) && ids.contains(&o.id().0)) {
        return Vec::new();
    }
    ids
}

fn collect_knob_table_tints(
    scene: &rendom_scene::Scene,
    scene_path: &Path,
    resolved_list: &[ResolvedKnob],
) -> Vec<TableTint> {
    let mut found = Vec::new();
    for resolved in resolved_list {
        let KnobTarget::Look { look_name } = &resolved.target else {
            continue;
        };
        let Some((_, look)) = scene
            .looks
            .iter()
            .find(|(k, _)| k.as_str() == look_name.as_str())
        else {
            continue;
        };
        if !knob_multiplied_by_table_colour(look.kind.as_str(), resolved.knob.name.as_ref()) {
            continue;
        }
        for tint in detect_table_tints(scene, scene_path, None, Some(look_name)) {
            if !found.iter().any(|t: &TableTint| t.object == tint.object) {
                found.push(tint);
            }
        }
    }
    found
}

struct BetterView {
    message: String,
    retry_at: Option<String>,
}

/// Finds a better shot or time when a knob's LOW and HIGH look nearly identical at `frame_idx`:
/// checks operator motion windows, zero-valued tracks on the same look, and the shot/time where
/// the affected object fills the most of the frame.
fn suggest_better_view(
    film: rendom_scene::Film<'_>,
    written: &Value,
    resolved_list: &[ResolvedKnob],
    frame_idx: u32,
) -> Result<BetterView, Error> {
    let (scene, time) = (film.scene, film.time);
    let resolved = &resolved_list[0];
    let current_tick = time.rate.frame_to_tick(i64::from(frame_idx));
    let current_sec = current_tick.0 as f64 / rendom_core::TICKS_PER_SECOND as f64;

    // 1. Operator knob: if the operator is idle/landed at `current_tick`, name a mid-motion time.
    if let KnobTarget::OperatorNode {
        object_name,
        node_name,
    } = &resolved.target
        && let Some(mid_sec) = operator_active_moment(written, time, object_name, node_name, current_sec)
    {
        let at_str = format_sec_short(mid_sec);
        return Ok(BetterView {
            message: format!(
                "Better time: --at {at_str} (when \"{object_name}.{node_name}\" is in motion; at {current_sec:.2}s it is already at rest or not started)."
            ),
            retry_at: Some(at_str),
        });
    }

    // 2. Look knob with another track on the same look (e.g. `tower_pane.glow` == 0 before `tower.hit`):
    if let KnobTarget::Look { look_name } = &resolved.target
        && let Some(active_sec) = look_track_active_moment(film, look_name, resolved.knob.name.as_ref(), current_tick)?
    {
        let at_str = format_sec_short(active_sec);
        return Ok(BetterView {
            message: format!(
                "Better time: --at {at_str} (at {current_sec:.2}s a track on \"{look_name}\" keeps it dark/off)."
            ),
            retry_at: Some(at_str),
        });
    }

    // 3. Scan every shot and sample several moments to find where the affected object is largest on screen.
    let mut target_objs = Vec::new();
    for r in resolved_list {
        for n in target_object_names(scene, written, r) {
            if !target_objs.contains(&n) {
                target_objs.push(n);
            }
        }
    }
    let current_share = frame_height_share(film, current_tick, &target_objs)?;
    let mut best: Option<(String, f64, f32)> = None;
    for shot in &scene.shots {
        let Ok(from_tick) = shot.from.resolve(&time.strikes) else {
            continue;
        };
        let Ok(to_tick) = shot.to.resolve(&time.strikes) else {
            continue;
        };
        if to_tick.0 <= from_tick.0 {
            continue;
        }
        let steps = 8i64;
        for s in 0..=steps {
            let t = from_tick.0 + (to_tick.0 - from_tick.0 - 1).max(0) * s / steps;
            let tick = rendom_core::Tick(t);
            let share = frame_height_share(film, tick, &target_objs)?;
            if share > best.as_ref().map_or(0.0, |b| b.2) {
                let sec = t as f64 / rendom_core::TICKS_PER_SECOND as f64;
                best = Some((shot.name.to_string(), sec, share));
            }
        }
    }

    let upward_note = if matches!(resolved.knob.name.as_ref(), "wet" | "snow") {
        " (this knob only affects upward-facing surfaces; try a higher/closer shot or test roughness)"
    } else {
        ""
    };

    if let Some((best_shot, best_sec, best_share)) = best {
        let best_pct = (best_share * 100.0).round() as u32;
        let cur_pct = (current_share * 100.0).round() as u32;
        if best_share > current_share * 1.15 && (best_sec - current_sec).abs() > 0.1 {
            let at_str = format_sec_short(best_sec);
            return Ok(BetterView {
                message: format!(
                    "Better view: shot \"{best_shot}\" at --at {at_str} (target fills ~{best_pct}% of frame height vs ~{cur_pct}% here){upward_note}."
                ),
                retry_at: Some(at_str),
            });
        }
        return Ok(BetterView {
            message: format!(
                "Largest view in this film is shot \"{best_shot}\" at --at {} (~{best_pct}% of frame height){upward_note}.",
                format_sec_short(best_sec)
            ),
            retry_at: None,
        });
    }

    Ok(BetterView {
        message: format!(
            "Target is small or off-screen at {current_sec:.2}s{upward_note}; pick a closer shot or time."
        ),
        retry_at: None,
    })
}

fn format_sec_short(sec: f64) -> String {
    let rounded = (sec * 100.0).round() / 100.0;
    let s = format!("{rounded:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("{trimmed}s")
}

fn operator_active_moment(
    written: &Value,
    time: &FilmTime,
    object_name: &str,
    node_name: &str,
    current_sec: f64,
) -> Option<f64> {
    let objects = written.get("objects")?.as_array()?;
    let obj = objects
        .iter()
        .find(|o| o.get("name").and_then(Value::as_str) == Some(object_name))?;
    let nodes = obj.pointer("/build/operators")?.as_array()?;
    let node = nodes
        .iter()
        .find(|n| n.get("name").and_then(Value::as_str) == Some(node_name))?;
    let op = node.get("operator").and_then(Value::as_str)?;
    let set = node.get("set")?;

    let resolve_when = |v: &Value| -> Option<f64> {
        let when: rendom_core::When = serde_json::from_value(v.clone()).ok()?;
        let tick = when.resolve(&time.strikes).ok()?;
        Some(tick.0 as f64 / rendom_core::TICKS_PER_SECOND as f64)
    };

    match op {
        "arrival" => {
            let land = resolve_when(set.get("land")?)?;
            let flight = set.get("flight").and_then(Value::as_f64).unwrap_or(0.6);
            let start = (land - flight).max(0.0);
            if current_sec < start || current_sec >= land {
                Some(start + (land - start) * 0.5)
            } else {
                None
            }
        }
        "fall" | "grow" => {
            let at = resolve_when(set.get("at")?)?;
            let lasts = set
                .get("lasts")
                .or_else(|| set.get("span"))
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let end_sec = time.end.0 as f64 / rendom_core::TICKS_PER_SECOND as f64;
            let mid = (at + lasts * 0.5).min((end_sec - 0.05).max(0.0));
            if (current_sec - mid).abs() > 0.1 {
                Some(mid)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn look_track_active_moment(
    film: rendom_scene::Film<'_>,
    look_name: &str,
    knob_name: &str,
    current_tick: rendom_core::Tick,
) -> Result<Option<f64>, Error> {
    let prefix = format!("{look_name}.");
    let state_now = film.state_at(current_tick)?;
    for (track_name, track) in &film.scene.tracks {
        let Some(field) = track_name.as_str().strip_prefix(&prefix) else {
            continue;
        };
        if field == knob_name {
            continue;
        }
        let now_val = state_now.values.get(track_name).copied().unwrap_or(1.0);
        if now_val.abs() > 1e-4 {
            continue;
        }
        for key in &track.keys {
            if key.value.abs() > 1e-4
                && let Ok(tick) = key.at.resolve(&film.time.strikes)
            {
                return Ok(Some(tick.seconds()));
            }
        }
    }
    Ok(None)
}

fn target_object_names(
    scene: &rendom_scene::Scene,
    written: &Value,
    resolved: &ResolvedKnob,
) -> Vec<String> {
    match &resolved.target {
        KnobTarget::Look { look_name } => {
            let matching: Vec<String> = scene
                .objects
                .iter()
                .filter(|o| o.look.as_str() == look_name)
                .map(|o| o.name.to_string())
                .collect();
            if matching.is_empty() {
                scene.objects.iter().map(|o| o.name.to_string()).collect()
            } else {
                matching
            }
        }
        KnobTarget::OperatorNode { object_name, .. } => vec![object_name.clone()],
        KnobTarget::PartObject { object_name } => {
            let prefix = format!("{object_name}.");
            let members: Vec<String> = scene
                .objects
                .iter()
                .filter(|o| o.name.as_str() == object_name || o.name.as_str().starts_with(&prefix))
                .map(|o| o.name.to_string())
                .collect();
            if members.is_empty() {
                vec![object_name.clone()]
            } else {
                members
            }
        }
        KnobTarget::PartDef { part_name } => {
            let mut out = Vec::new();
            if let Some(objs) = written.get("objects").and_then(Value::as_array) {
                for obj in objs {
                    if obj.get("part").and_then(Value::as_str) == Some(part_name)
                        && let Some(n) = obj.get("name").and_then(Value::as_str)
                    {
                        let prefix = format!("{n}.");
                        out.extend(
                            scene
                                .objects
                                .iter()
                                .filter(|o| o.name.as_str() == n || o.name.as_str().starts_with(&prefix))
                                .map(|o| o.name.to_string()),
                        );
                    }
                }
            }
            out
        }
        KnobTarget::PictureStyle => scene.objects.iter().map(|o| o.name.to_string()).collect(),
    }
}

fn frame_height_share(
    film: rendom_scene::Film<'_>,
    tick: rendom_core::Tick,
    names: &[String],
) -> Result<f32, Error> {
    let state = film.state_at(tick)?;
    let cam = state.camera;
    let fwd = [
        cam.target[0] - cam.pos[0],
        cam.target[1] - cam.pos[1],
        cam.target[2] - cam.pos[2],
    ];
    let fwd_len = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
    if fwd_len < 1e-5 {
        return Ok(0.0);
    }
    let fwd = [fwd[0] / fwd_len, fwd[1] / fwd_len, fwd[2] / fwd_len];
    let half_tan = (cam.vfov.to_radians() * 0.5).tan().max(1e-4);

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for obj in &state.objects {
        if !names.iter().any(|n| n == obj.name.as_str()) {
            continue;
        }
        let Ok(wbox) = obj.space() else {
            continue;
        };
        for corner in wbox.corners() {
            for a in 0..3 {
                min_p[a] = min_p[a].min(corner[a]);
                max_p[a] = max_p[a].max(corner[a]);
            }
            any = true;
        }
    }
    if !any {
        return Ok(0.0);
    }
    let center = [
        (min_p[0] + max_p[0]) * 0.5,
        (min_p[1] + max_p[1]) * 0.5,
        (min_p[2] + max_p[2]) * 0.5,
    ];
    let rel = [
        center[0] - cam.pos[0],
        center[1] - cam.pos[1],
        center[2] - cam.pos[2],
    ];
    let depth = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
    if depth <= 0.1 {
        return Ok(0.0);
    }
    let height = (max_p[2] - min_p[2]).max(max_p[0] - min_p[0]).max(max_p[1] - min_p[1]);
    Ok((height / (2.0 * depth * half_tan)).clamp(0.0, 1.0))
}

fn obtain_contact_frames(
    indices: &[u32],
    film: rendom_scene::Film<'_>,
    scene_path: &Path,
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
        let rendered = render_ready_frames(&gpu, film, scene_path, quality, &missing)?;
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
        let secs = film.time.rate.frame_to_tick(i64::from(idx)).seconds();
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

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{Table, Tick};
    use rendom_scene::{Performance, Performed, SceneId, Snapshot};
    use std::{collections::BTreeMap, sync::Arc};

    #[test]
    fn knob_sheet_propagates_pending_at_the_requested_tick() {
        let scene = rendom_scene::Scene::read(
            "scene.json", include_str!("../../../../tests/fixtures/first/scene.json"),
        ).unwrap();
        let time = FilmTime::read(
            "time.json", include_str!("../../../../tests/fixtures/first/time.json"),
        ).unwrap();
        let id = SceneId::of(1, &scene, &time);
        let shot = scene.shots[0].name.clone();
        let snapshot = Snapshot::unperformed(scene, time, Path::new("."), 1).unwrap();
        let window = Arc::new(Performed::new(
            Tick(0), Tick(0), None, BTreeMap::new(), BTreeMap::new(), Table::default(), Tick(0),
        ));
        let snapshot = snapshot.with_rows(Arc::new(Performance {
            of: id, shots: BTreeMap::from([(shot, window)]),
        })).unwrap();
        let film = snapshot.film();
        let tick = Tick(10);
        let result = frame_height_share(film, tick, &["still_box".into()]);
        assert_eq!(result.unwrap_err().code, "perform.pending");
        let result = look_track_active_moment(film, "grey_stone", "roughness", tick);
        assert_eq!(result.unwrap_err().code, "perform.pending");
    }
}
