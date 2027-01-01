//! `rendom scene check --edges`: draws small quick frames along a reshaped shot and checks the
//! newly exposed border strips for empty flat-colour void or cut geometry edges.

use crate::commands::draw::{id_names_for_scene, open_gpu};
use crate::commands::words::{Words, file};
use crate::commands::{discover_time_beside, load_time, log, parse_range, shown, total_frames};
use crate::load::{self, Laid};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_image::LayerKind;
use rendom_layout::horizon_y_camera;
use rendom_render::{FileFormat, Film, Quality, Renderer, Way, for_file};
use rendom_scene::{Scene, state_at};
use rendom_sheet::{
    AspectShape, EdgeFaultKind, EdgeFrameInput, EdgeStripFinding, WorstEdgeTile,
    analyze_edge_frame, build_edge_sheet, compute_edge_zones, merge_edge_findings,
    write_sheet_png_fast,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Runs the new-edge border check on `scene`, returning a JSON summary under `data.edges`,
/// human-readable warning entries, and an optional next command.
pub fn run_edge_check(
    words: &Words,
    scene_path: &Path,
    scene: &Scene,
    laid: Option<&Laid>,
    initial_time: Option<&FilmTime>,
) -> Result<(Value, Vec<Value>, Vec<String>), Error> {
    let old_shape = match words.get("--old-shape") {
        Some(raw) => AspectShape::parse(raw)?,
        None => AspectShape::default_old_for(scene.frame),
    };
    let every_opt: Option<u32> = words.number("--every")?;
    if every_opt == Some(0) {
        return Err(words.wrong("--every must be >= 1"));
    }

    // Resolve film time (explicit --time, clock.json / time.json / *.time.json beside scene, or shots).
    let time = if let Some(t) = initial_time {
        t.clone()
    } else if let Some(tf) = discover_time_beside(scene_path) {
        load_time(Some(scene_path), Some(&tf), words.usage)?.time
    } else {
        synthesize_time(scene)?
    };

    let (start_frame, end_frame) = match words.get("--range") {
        Some(spec) => parse_range(spec, &time, words.usage)?,
        None => {
            let film_total = total_frames(&time)?;
            let shot_end = scene
                .shots
                .iter()
                .filter_map(|s| s.to.resolve(&time.strikes).ok())
                .map(|t| time.rate.tick_to_frame(t).max(0) as u32)
                .max()
                .unwrap_or(film_total)
                .min(film_total)
                .max(1);
            (0, shot_end)
        }
    };

    let span = end_frame - start_frame;
    let every = every_opt.unwrap_or_else(|| if span <= 48 { 1 } else { span.div_ceil(36).max(1) });
    let mut sampled_frames: Vec<u32> = (start_frame..end_frame)
        .step_by(every as usize)
        .collect();
    if let Some(last) = end_frame.checked_sub(1)
        && sampled_frames.last() != Some(&last)
    {
        sampled_frames.push(last);
    }

    let quick_size = quick_edge_size(scene.frame);
    let has_film_fields = scene.objects.iter().any(|o| o.is_film_field());
    let quality = Quality {
        size: quick_size,
        samples: 1,
        half_size: BTreeSet::new(),
        denoise: false,
        file: FileFormat::Png8Fast,
        way: if has_film_fields { Way::Full } else { Way::Fast },
    };

    let zones = compute_edge_zones(old_shape, quick_size[0], quick_size[1]);
    let has_visible_sky = scene_has_visible_sky(scene);
    let id_names = id_names_for_scene(scene, laid);

    log(
        "edges",
        format!(
            "checking {} quick frames ({}f..{}f, step {every}, {}x{}, old shape {} -> {}x{})",
            sampled_frames.len(),
            start_frame,
            end_frame,
            quick_size[0],
            quick_size[1],
            old_shape.label(),
            scene.frame[0],
            scene.frame[1],
        ),
    );

    let gpu = open_gpu()?;
    let folder = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let film = Film {
        scene,
        time: &time,
        folder,
        rows: None,
    };
    let intervals = load::frame_tick_intervals(scene, &time, sampled_frames.iter().copied());
    let mut renderer =
        rendom_render::with_moment_ticks(&intervals, || Renderer::new(&gpu, film, &quality))?;
    if sampled_frames.len() <= 1 {
        renderer.remember(0);
    }

    let mut all_findings: Vec<EdgeStripFinding> = Vec::new();
    let mut per_frame_images: BTreeMap<u32, (f64, rendom_image::Image, Vec<EdgeStripFinding>)> =
        BTreeMap::new();

    for &frame_idx in &sampled_frames {
        let tick = time.rate.frame_to_tick(i64::from(frame_idx));
        let second = tick.seconds();
        let horizon_y_frac = state_at(scene, &time.strikes, tick)
            .ok()
            .map(|st| horizon_y_camera(&st.camera) / 100.0)
            .filter(|v| v.is_finite());

        let started = renderer.start(frame_idx)?;
        let drawn = renderer.finish(started)?;
        let ready = for_file(&drawn, FileFormat::Png8Fast)?;
        let color = ready.color().ok_or_else(|| {
            Error::new(
                Failure::Engine,
                "render.no_color",
                format!("quick edge frame {frame_idx} has no colour layer"),
                "re-run scene check --edges",
            )
        })?;
        let ids_img = ready
            .layers_of_kind(LayerKind::Ids)
            .next()
            .map(|l| l.image());

        let findings = analyze_edge_frame(
            &EdgeFrameInput {
                frame: frame_idx,
                second,
                color: color.image(),
                ids: ids_img,
                id_names: &id_names,
                horizon_y_frac,
                has_visible_sky,
            },
            &zones,
        )?;
        all_findings.extend(findings.iter().cloned());
        per_frame_images.insert(frame_idx, (second, color.image().clone(), findings));
    }

    let ranges = merge_edge_findings(&sampled_frames, &all_findings);
    let clean = ranges.is_empty();

    // Pick up to 8 worst frames (or up to 4 sample frames when clean and --out was explicitly given).
    let mut scored: Vec<(u32, f64)> = per_frame_images
        .iter()
        .map(|(&f, (_, _, fs))| {
            let score = fs
                .iter()
                .map(|x| x.empty_share)
                .fold(0.0_f64, f64::max);
            (f, score)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let worst_frames: Vec<u32> = if !clean {
        let mut pick: Vec<u32> = scored
            .iter()
            .filter(|(_, s)| *s > 0.0)
            .take(8)
            .map(|(f, _)| *f)
            .collect();
        pick.sort_unstable();
        pick
    } else {
        Vec::new()
    };

    let explicit_out = words.get("--out").map(PathBuf::from);
    let sheet_path: Option<PathBuf> = if !worst_frames.is_empty() || explicit_out.is_some() {
        let out_path = explicit_out.unwrap_or_else(|| PathBuf::from("out/scene_edges.png"));
        let sheet_frame_list: Vec<u32> = if !worst_frames.is_empty() {
            worst_frames.clone()
        } else {
            sampled_frames.iter().copied().take(4).collect()
        };
        let tiles: Vec<WorstEdgeTile<'_>> = sheet_frame_list
            .iter()
            .filter_map(|f| {
                let (sec, img, fs) = per_frame_images.get(f)?;
                Some(WorstEdgeTile {
                    frame: *f,
                    second: *sec,
                    image: img,
                    findings: fs.clone(),
                })
            })
            .collect();
        if !tiles.is_empty() {
            let sheet_img = build_edge_sheet(&tiles, old_shape, scene.frame, &zones)?;
            write_sheet_png_fast(&sheet_img, &out_path)?;
            Some(out_path)
        } else {
            None
        }
    } else {
        None
    };

    let mut warnings = Vec::new();
    for r in &ranges {
        let desc = match (&r.what, &r.object) {
            (EdgeFaultKind::Cut, Some(obj)) => format!(
                "frames {} ({} edge): set piece \"{obj}\" ends inside the new border (up to {:.0}% empty)",
                r.range,
                r.side.as_str(),
                r.max_empty_share * 100.0
            ),
            _ => format!(
                "frames {} ({} edge): empty flat border without geometry (up to {:.0}% empty)",
                r.range,
                r.side.as_str(),
                r.max_empty_share * 100.0
            ),
        };
        warnings.push(json!({
            "code": "scene.empty_edge",
            "message": desc,
            "range": r.range,
            "side": r.side,
            "what": r.what,
            "object": r.object,
            "worst_frame": r.worst_frame,
        }));
    }

    let mut edges_json = json!({
        "old_shape": old_shape.label(),
        "new_shape": scene.frame,
        "quick_size": quick_size,
        "range": [start_frame, end_frame],
        "every": every,
        "frames_checked": sampled_frames.len(),
        "clean": clean,
        "ranges": ranges,
        "worst_frames": worst_frames,
    });
    if let Some(ref sp) = sheet_path {
        edges_json["sheet"] = file(sp);
    }

    let mut next = Vec::new();
    if let Some(ref sp) = sheet_path {
        next.push(format!("inspect {} for empty or cut new edges", shown(sp)));
    }

    Ok((edges_json, warnings, next))
}

/// Computes a small exact-aspect quick frame resolution (long edge ~320 px) satisfying
/// `Quality::check(scene)` (`w * frame[1] == h * frame[0]`).
fn quick_edge_size(frame: [u32; 2]) -> [u32; 2] {
    let [fw, fh] = frame;
    if fw == 0 || fh == 0 {
        return [320, 180];
    }
    let (mut a, mut b) = (u64::from(fw), u64::from(fh));
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    let rw = (u64::from(fw) / a).max(1);
    let rh = (u64::from(fh) / a).max(1);
    let r_long = rw.max(rh);
    let k = (320_u64.div_ceil(r_long)).max(1);
    let w = (rw * k) as u32;
    let h = (rh * k) as u32;
    // Cap at scene native size so we never upscale a tiny fixture.
    if w > fw || h > fh { [fw, fh] } else { [w, h] }
}

/// True when the scene defines a `light.sky` look with visible sky brightness (not pitch-black void).
fn scene_has_visible_sky(scene: &Scene) -> bool {
    for look in scene.looks.values() {
        if look.kind.as_str() != "light.sky" {
            continue;
        }
        let low = look
            .values
            .iter()
            .find(|(k, _)| k.as_str() == "low")
            .map(|(_, v)| v.as_slice());
        let high = look
            .values
            .iter()
            .find(|(k, _)| k.as_str() == "high")
            .map(|(_, v)| v.as_slice());
        // If neither low nor high was overridden, default engine sky is visible.
        if low.is_none() && high.is_none() {
            return true;
        }
        let peak = low
            .into_iter()
            .chain(high)
            .flatten()
            .copied()
            .fold(0.0_f32, f32::max);
        if peak > 0.015 {
            return true;
        }
    }
    false
}

fn synthesize_time(scene: &Scene) -> Result<FilmTime, Error> {
    let strikes = Strikes::default();
    let mut end = Tick(0);
    for shot in &scene.shots {
        end = end.max(shot.to.resolve(&strikes)?);
    }
    if end.0 <= 0 {
        end = Tick::from_seconds(1.0);
    }
    Ok(FilmTime {
        rate: FrameRate::new(24, 1)?,
        end,
        strikes,
    })
}
