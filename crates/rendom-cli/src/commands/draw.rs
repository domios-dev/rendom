//! Shared in-memory GPU rendering and moment resolution for `sheet`, `compare`, `variant sheet`,
//! and `scene apply --sheet`.

use crate::commands::{load_time, log, moment, total_frames};
use crate::load::{self, Laid};
use rendom_check::{IntegrityConfig, check_frame};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_image::Frame;
use rendom_render::{FileFormat, Quality, Renderer, for_file};
use rendom_scene::Scene;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// Loads the film's time file, or synthesizes a 24 fps timeline covering every shot when no
/// `clock.json` or `time.json` exists beside the scene.
pub fn film_time(
    scene_path: &Path,
    explicit_time: Option<&Path>,
    usage: &str,
    scene: &Scene,
) -> Result<FilmTime, Error> {
    let has_default = scene_path.with_file_name("clock.json").exists()
        || scene_path.with_file_name("time.json").exists();
    if explicit_time.is_some() || has_default {
        return Ok(load_time(Some(scene_path), explicit_time, usage)?.time);
    }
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

/// Resolves `--at` (frame `20f`, seconds `1.5`, or strike expression `light.on+0.2`) to a valid
/// frame index in `0..total_frames(time)`.
pub fn resolve_frame(at: &str, time: &FilmTime) -> Result<u32, Error> {
    let tick = moment(at, Some(time))?.resolve(&time.strikes)?;
    let frame = time.rate.tick_to_frame(tick);
    let total = total_frames(time)?;
    if frame < 0 || frame >= i64::from(total) {
        let next = if frame >= i64::from(total) {
            let need = time.rate.frame_to_tick(frame + 1).seconds().ceil().max(1.0) as u64;
            format!(
                "choose a moment from 0f to {}f, or lengthen film and shot: rendom clock set end {need} --shots --by NAME",
                total - 1
            )
        } else {
            format!("choose a moment from 0f to {}f", total - 1)
        };
        return Err(Error::new(
            Failure::NotFound,
            "clock.outside",
            format!("\"{at}\" is frame {frame}, outside the film (0f..{}f)", total - 1),
            next,
        ));
    }
    Ok(frame as u32)
}

/// Resolves a quality preset name with optional `--samples` override.
pub fn resolve_quality(name: Option<&str>, samples: Option<u32>) -> Result<Quality, Error> {
    let mut q = Quality::named(name.unwrap_or(Quality::DEFAULT))?;
    if let Some(s) = samples {
        q.samples = s;
    }
    Ok(q)
}

/// Creates a shared Vulkan device for a sheet or comparison command.
pub fn open_gpu() -> Result<Device, Error> {
    Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)
}

/// Renders `frames` of `scene` on `gpu`, checks each for NaN/Inf, and converts the colour layer
/// to finished sRGB `Rgb8` while preserving the `ids` layer for object-name lookup.
pub fn render_frames(
    gpu: &Device,
    scene: &Scene,
    time: &FilmTime,
    scene_path: &Path,
    folder: &Path,
    quality: &Quality,
    frames: &[u32],
) -> Result<Vec<Frame>, Error> {
    let snapshot = crate::load::snapshot(scene, time, folder, None)?;
    render_ready_frames(gpu, snapshot.film(), scene_path, quality, frames)
}

/// Draws a set of frames from the snapshot that resolved their moments.
pub fn render_ready_frames(
    gpu: &Device,
    film: rendom_scene::Film<'_>,
    scene_path: &Path,
    quality: &Quality,
    frames: &[u32],
) -> Result<Vec<Frame>, Error> {
    let (scene, time, folder) = (film.scene, film.time, film.folder);
    let intervals = load::frame_tick_intervals(scene, time, frames.iter().copied());
    let mut renderer = rendom_render::with_moment_ticks(&intervals, || Renderer::new(gpu, film, quality))?;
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
    for warning in crate::commands::form::camera_bake_warnings(scene, &time.strikes, folder, scene_path) {
        log("mesh", format!("warning: {} ({})", warning.message, warning.next));
    }
    if frames.len() <= 1 {
        renderer.remember(0);
    }
    let mut out = Vec::with_capacity(frames.len());
    let mut trace_shadow_ms = 0.0;
    let mut total_gpu_ms = 0.0;
    for &frame_idx in frames {
        let started = renderer.start(frame_idx)?;
        let drawn = renderer.finish(started)?;
        total_gpu_ms += drawn.report.gpu_ms;
        trace_shadow_ms += drawn.report.passes.iter()
            .filter(|pass| matches!(pass.name.as_str(), "trace" | "shadow"))
            .map(|pass| pass.ms).sum::<f64>();
        log(
            "render",
            format!(
                "frame {frame_idx} ({}x{}, {} spp, {:.1} ms GPU)",
                quality.size[0], quality.size[1], quality.samples, drawn.report.gpu_ms
            ),
        );
        let expected = IntegrityConfig {
            expected_size: Some(drawn.frame.size()),
            ..Default::default()
        };
        crate::still::good(check_frame(&drawn.frame, expected))?;
        let ready = for_file(&drawn, FileFormat::Png8Fast)?;
        out.push(ready);
    }
    if let Some(note) = crate::commands::speed::field_note(
        scene, scene_path, trace_shadow_ms, total_gpu_ms, frames.len() as u64,
    ) {
        log("speed", note);
    }
    Ok(out)
}

/// Renders one frame from an in-memory scene JSON value (plain or written, with or without
/// presets), returning the finished sRGB+IDs `Frame` and its object-ID-to-name map.
pub fn render_value_at(
    gpu: &Device,
    value: &Value,
    scene_path: &Path,
    time: &FilmTime,
    quality: &Quality,
    frame_idx: u32,
) -> Result<(Frame, BTreeMap<u32, String>), Error> {
    let loaded = load::scene_from_value(value, scene_path, || Ok(time.strikes.clone()))?;
    let folder = scene_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut frames = render_frames(gpu, &loaded.scene, time, scene_path, folder, quality, &[frame_idx])?;
    let frame = frames.pop().expect("requested exactly one frame");
    let laid = Laid::of(value, scene_path, &time.strikes).ok();
    let id_names = id_names_for_scene(&loaded.scene, laid.as_ref());
    Ok((frame, id_names))
}

/// Maps every `ObjectId` in `scene` to its written owner name (or object name for plain scenes).
pub fn id_names_for_scene(scene: &Scene, laid: Option<&Laid>) -> BTreeMap<u32, String> {
    let mut map = BTreeMap::new();
    for obj in &scene.objects {
        let name = match laid {
            Some(l) => l.owner(obj.name.as_str()).to_owned(),
            None => obj.name.to_string(),
        };
        map.insert(obj.id().0, name);
    }
    map
}
