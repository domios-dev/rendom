//! Sequence A/B comparison (`rendom compare OLD NEW --range A..B [--follow NAME] [--every N] --out DIR`).
//!
//! Pairs any combination of scene file, video file, or folder of PNGs at matching film moments
//! (handling differing frame rates and sizes without stretching), writes one browser-playable
//! NVENC MP4 and numbered readable contact sheets (every side >= 320 px), and reports the five
//! moments that differ most.

use crate::commands::draw::{open_gpu, resolve_quality};
use crate::commands::words::{Words, file, tidy};
use crate::commands::{
    discover_time_beside, load_time, log, of_output, parse_frame_filename, parse_range,
    read_job_manifest, shown, single_job_manifest, total_frames,
};
use crate::load::{self, Loaded};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_gpu::Device;
use rendom_layout::{nearest_names, object_world_box, project_boxes_camera};
use rendom_output::{
    RawPixelFormat, VideoFrameReader, VideoPipe, VideoPipeConfig, VideoProbe, frame_file_size,
    probe_video, read_png,
};
use rendom_render::{FileFormat, PictureOut, Quality, Renderer, Started, Way};
use rendom_scene::{Scene, WorldBox};
use rendom_sheet::{
    AbFrameMetric, AbLayout, AbSheetTile, AbVideoComposer, CropRectF, FollowCropTrack,
    build_ab_sheets, measure_panel_diff, resample_crop_to_rgb24, top_most_different,
    write_sheet_png_fast,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::Instant;

const VIDEO_EXTS: &[&str] = &["mp4", "mov", "mkv", "webm", "avi", "m4v"];
const GPU_IN_FLIGHT: usize = 2;

/// True when `raw` points to a video file, a directory of PNGs, or a `.json` scene file on disk.
pub(crate) fn is_sequence_source(raw: &str) -> bool {
    let p = Path::new(raw.trim());
    if p.is_dir() {
        return true;
    }
    if !p.is_file() {
        return false;
    }
    let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ext.eq_ignore_ascii_case("json")
        || VIDEO_EXTS.iter().any(|ve| ext.eq_ignore_ascii_case(ve))
}

/// True when `raw` points to a video file or directory (forcing range mode even without `--range`).
pub(crate) fn is_video_or_dir(raw: &str) -> bool {
    let p = Path::new(raw.trim());
    if p.is_dir() {
        return true;
    }
    if !p.is_file() {
        return false;
    }
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| VIDEO_EXTS.iter().any(|ve| ext.eq_ignore_ascii_case(ve)))
}

enum AbSource {
    Scene {
        path: PathBuf,
        loaded: Loaded,
        time: FilmTime,
        quality: Quality,
        quality_note: Option<String>,
        label: String,
    },
    Video {
        path: PathBuf,
        probe: VideoProbe,
        rate: FrameRate,
        label: String,
    },
    PngDir {
        dir: PathBuf,
        frames: BTreeMap<u32, PathBuf>,
        rate: Option<FrameRate>,
        size: [u32; 2],
        label: String,
    },
}

impl AbSource {
    fn kind_str(&self) -> &'static str {
        match self {
            Self::Scene { .. } => "scene",
            Self::Video { .. } => "video",
            Self::PngDir { .. } => "png_dir",
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Scene { label, .. }
            | Self::Video { label, .. }
            | Self::PngDir { label, .. } => label,
        }
    }

    fn path(&self) -> &Path {
        match self {
            Self::Scene { path, .. } | Self::Video { path, .. } => path,
            Self::PngDir { dir, .. } => dir,
        }
    }

    fn pixel_size(&self) -> [u32; 2] {
        match self {
            Self::Scene { quality, .. } => quality.size,
            Self::Video { probe, .. } => [probe.width, probe.height],
            Self::PngDir { size, .. } => *size,
        }
    }

    fn is_scene(&self) -> bool {
        matches!(self, Self::Scene { .. })
    }

    fn film_time(&self) -> Option<FilmTime> {
        match self {
            Self::Scene { time, .. } => Some(time.clone()),
            Self::Video { probe, rate, .. } => {
                let end = rate.frame_to_tick(probe.frame_count.max(1) as i64);
                Some(FilmTime {
                    rate: *rate,
                    end,
                    strikes: Strikes::default(),
                })
            }
            Self::PngDir { frames, rate, .. } => {
                let r = (*rate).unwrap_or_else(|| FrameRate::new(24, 1).unwrap());
                let max_f = frames.keys().next_back().copied().unwrap_or(0);
                let end = r.frame_to_tick(i64::from(max_f) + 1);
                Some(FilmTime {
                    rate: r,
                    end,
                    strikes: Strikes::default(),
                })
            }
        }
    }

    fn quality_note(&self) -> Option<&str> {
        match self {
            Self::Scene { quality_note, .. } => quality_note.as_deref(),
            _ => None,
        }
    }
}

struct PreparedSideFrame {
    whole_video: Vec<u8>,
    crop_video: Option<Vec<u8>>,
    whole_tile: Option<Vec<u8>>,
    crop_tile: Option<Vec<u8>>,
}

pub(crate) fn run_ab_compare(words: &Words) -> Result<(Value, Vec<String>), Error> {
    let wall_start = Instant::now();
    let [raw_old, raw_new] = words.exactly("two targets OLD and NEW")?;

    let every: u32 = words.number("--every")?.unwrap_or(1);
    if every == 0 {
        return Err(words.wrong("--every must be >= 1"));
    }
    let samples: Option<u32> = words.number("--samples")?;
    if samples == Some(0) {
        return Err(words.wrong("--samples must be >= 1"));
    }
    let explicit_quality = words.get("--quality");
    let explicit_time = words.get("--time").map(PathBuf::from);
    let follow_name = words.get("--follow");

    let old_src = load_source(
        raw_old,
        "OLD",
        explicit_quality,
        samples,
        explicit_time.as_deref(),
        words.usage,
    )?;
    let new_src = load_source(
        raw_new,
        "NEW",
        explicit_quality,
        samples,
        explicit_time.as_deref(),
        words.usage,
    )?;

    // Choose reference timeline: prefer a Scene side (OLD if Scene, else NEW if Scene, else OLD).
    let ref_time = match (&old_src, &new_src) {
        (AbSource::Scene { time, .. }, _) => time.clone(),
        (_, AbSource::Scene { time, .. }) => time.clone(),
        _ => old_src
            .film_time()
            .or_else(|| new_src.film_time())
            .unwrap_or_else(|| FilmTime {
                rate: FrameRate::new(24, 1).unwrap(),
                end: Tick::from_seconds(1.0),
                strikes: Strikes::default(),
            }),
    };

    let (start_frame, end_frame) = match words.get("--range") {
        Some(spec) => parse_range(spec, &ref_time, words.usage)?,
        None => {
            let total = total_frames(&ref_time)?;
            (0, total)
        }
    };
    let frame_count = (end_frame - start_frame) as usize;
    let out_frames: Vec<u32> = (start_frame..end_frame).collect();
    let moments_sec: Vec<f64> = out_frames
        .iter()
        .map(|&f| ref_time.rate.frame_to_tick(i64::from(f)).seconds())
        .collect();
    let out_fps = f64::from(ref_time.rate.parts().0) / f64::from(ref_time.rate.parts().1);

    // Output paths: directory (`out/ab` -> `out/ab/compare.mp4` + `out/ab/sheet_001.png`)
    // or explicit video file (`out/foo.mp4` -> `out/foo.mp4` + `out/foo_sheet_001.png`).
    let (video_path, sheet_dir, sheet_prefix) = resolve_ab_outputs(words, raw_old, raw_new);
    if let Some(parent) = video_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "cli.no_file",
                format!("cannot create output folder {}: {e}", shown(parent)),
                "check directory permissions and path",
            )
        })?;
    }
    std::fs::create_dir_all(&sheet_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "cli.no_file",
            format!("cannot create sheet folder {}: {e}", shown(&sheet_dir)),
            "check directory permissions and path",
        )
    })?;

    // Compute follow crop trajectory if `--follow NAME` was requested.
    let follow_track = match follow_name {
        Some(name) => Some(build_follow_track(name, &old_src, &new_src, &moments_sec)?),
        None => None,
    };

    let layout = AbLayout::compute(
        old_src.pixel_size(),
        new_src.pixel_size(),
        follow_track.is_some(),
    )?;

    // Map each output moment `moments_sec[i]` to each side's native frame index.
    let old_indices = map_source_indices(&old_src, &moments_sec, &out_frames, ref_time.rate);
    let new_indices = map_source_indices(&new_src, &moments_sec, &out_frames, ref_time.rate);

    let want_tile_flags: Vec<bool> = (0..frame_count)
        .map(|i| (i as u32) % every == 0)
        .collect();

    log(
        "compare",
        format!(
            "{} ({}) vs {} ({}): {} frames ({}f..{}f @ {:.3} fps), video {}x{}",
            old_src.label(),
            old_src.kind_str(),
            new_src.label(),
            new_src.kind_str(),
            frame_count,
            start_frame,
            end_frame,
            out_fps,
            layout.video_width,
            layout.video_height,
        ),
    );
    for note in [old_src.quality_note(), new_src.quality_note()]
        .into_iter()
        .flatten()
    {
        log("compare", note);
    }

    let gpu = if old_src.is_scene() || new_src.is_scene() {
        Some(open_gpu()?)
    } else {
        None
    };

    let mut composer = AbVideoComposer::new(
        layout.clone(),
        old_src.label(),
        new_src.label(),
        follow_name,
    )?;

    let mut metrics: Vec<AbFrameMetric> = Vec::with_capacity(frame_count);
    let mut sheet_tiles: Vec<AbSheetTile> = Vec::new();
    let pipe_summary;

    if old_src.is_scene() && new_src.is_scene() {
        // Two scenes: render OLD into compact panel buffers first, drop OLD renderer to free
        // VRAM completely, then stream NEW straight into VideoPipe + sheet tiles.
        let gpu_ref = gpu.as_ref().expect("GPU opened for scenes");
        let mut old_prepared = render_scene_prepared(
            gpu_ref,
            &old_src,
            &old_indices,
            &layout,
            true,
            follow_track.as_ref(),
            &want_tile_flags,
        )?;

        let pipe_cfg = VideoPipeConfig::h264_bt709(
            layout.video_width,
            layout.video_height,
            ref_time.rate.parts(),
        )
        .with_input_format(RawPixelFormat::Rgb24)
        .with_expected_frames(frame_count);
        let mut pipe = VideoPipe::start(&video_path, pipe_cfg).map_err(of_output)?;
        log("video", format!("encoding {} via {}", shown(&video_path), pipe.encoder_name()));

        let mut old_iter = old_prepared.drain(..);
        stream_scene_frames(
            gpu_ref,
            &new_src,
            &new_indices,
            |i, rgba, w, h| {
                let old_f = old_iter.next().expect("prepared OLD frame");
                let crop_new = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, w, h, layout.video_new_aspect()));
                let new_f = prepare_side_frame(
                    rgba,
                    w,
                    h,
                    4,
                    &layout,
                    false,
                    crop_new,
                    want_tile_flags[i],
                );
                let (mean_d, max_d) = measure_panel_diff(
                    &old_f.whole_video,
                    layout.video_old_w,
                    &new_f.whole_video,
                    layout.video_new_w,
                    layout.video_panel_h,
                );
                metrics.push(AbFrameMetric {
                    frame: out_frames[i],
                    second: moments_sec[i],
                    mean_difference: mean_d,
                    max_difference: max_d,
                });

                let mut buf = pipe.take_buffer();
                composer.compose_frame(
                    out_frames[i],
                    moments_sec[i],
                    &old_f.whole_video,
                    &new_f.whole_video,
                    old_f.crop_video.as_deref(),
                    new_f.crop_video.as_deref(),
                    &mut buf,
                );
                pipe.push_raw_owned(buf).map_err(of_output)?;

                if want_tile_flags[i] {
                    sheet_tiles.push(AbSheetTile {
                        frame: out_frames[i],
                        second: moments_sec[i],
                        old_whole: old_f.whole_tile.expect("old whole tile"),
                        new_whole: new_f.whole_tile.expect("new whole tile"),
                        old_crop: old_f.crop_tile,
                        new_crop: new_f.crop_tile,
                        mean_difference: mean_d,
                    });
                }
                Ok(())
            },
        )?;
        pipe_summary = pipe.finish().map_err(of_output)?;
    } else {
        // At most one side is a Scene: stream BOTH sides frame-by-frame with minimal RAM.
        let pipe_cfg = VideoPipeConfig::h264_bt709(
            layout.video_width,
            layout.video_height,
            ref_time.rate.parts(),
        )
        .with_input_format(RawPixelFormat::Rgb24)
        .with_expected_frames(frame_count);
        let mut pipe = VideoPipe::start(&video_path, pipe_cfg).map_err(of_output)?;
        log("video", format!("encoding {} via {}", shown(&video_path), pipe.encoder_name()));

        let mut old_reader = NonSceneReader::open(&old_src, &old_indices)?;
        let mut new_reader = NonSceneReader::open(&new_src, &new_indices)?;

        if old_src.is_scene() {
            let gpu_ref = gpu.as_ref().expect("GPU opened");
            let new_r = new_reader.as_mut().expect("NEW is non-scene");
            stream_scene_frames(gpu_ref, &old_src, &old_indices, |i, rgba, w, h| {
                let crop_old = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, w, h, layout.video_old_aspect()));
                let old_f = prepare_side_frame(
                    rgba,
                    w,
                    h,
                    4,
                    &layout,
                    true,
                    crop_old,
                    want_tile_flags[i],
                );
                let (new_rgb, nw, nh) = new_r.read_frame(new_indices[i])?;
                let crop_new = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, nw, nh, layout.video_new_aspect()));
                let new_f = prepare_side_frame(
                    new_rgb,
                    nw,
                    nh,
                    3,
                    &layout,
                    false,
                    crop_new,
                    want_tile_flags[i],
                );
                emit_ab_step(
                    i,
                    out_frames[i],
                    moments_sec[i],
                    &layout,
                    old_f,
                    new_f,
                    want_tile_flags[i],
                    &mut composer,
                    &mut pipe,
                    &mut metrics,
                    &mut sheet_tiles,
                )
            })?;
        } else if new_src.is_scene() {
            let gpu_ref = gpu.as_ref().expect("GPU opened");
            let old_r = old_reader.as_mut().expect("OLD is non-scene");
            stream_scene_frames(gpu_ref, &new_src, &new_indices, |i, rgba, w, h| {
                let (old_rgb, ow, oh) = old_r.read_frame(old_indices[i])?;
                let crop_old = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, ow, oh, layout.video_old_aspect()));
                let old_f = prepare_side_frame(
                    old_rgb,
                    ow,
                    oh,
                    3,
                    &layout,
                    true,
                    crop_old,
                    want_tile_flags[i],
                );
                let crop_new = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, w, h, layout.video_new_aspect()));
                let new_f = prepare_side_frame(
                    rgba,
                    w,
                    h,
                    4,
                    &layout,
                    false,
                    crop_new,
                    want_tile_flags[i],
                );
                emit_ab_step(
                    i,
                    out_frames[i],
                    moments_sec[i],
                    &layout,
                    old_f,
                    new_f,
                    want_tile_flags[i],
                    &mut composer,
                    &mut pipe,
                    &mut metrics,
                    &mut sheet_tiles,
                )
            })?;
        } else {
            // Neither side is a Scene (video/PNG dir pairings — pure CPU, zero GPU).
            let old_r = old_reader.as_mut().expect("OLD non-scene");
            let new_r = new_reader.as_mut().expect("NEW non-scene");
            for i in 0..frame_count {
                let (old_rgb, ow, oh) = old_r.read_frame(old_indices[i])?;
                let crop_old = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, ow, oh, layout.video_old_aspect()));
                let old_f = prepare_side_frame(
                    old_rgb,
                    ow,
                    oh,
                    3,
                    &layout,
                    true,
                    crop_old,
                    want_tile_flags[i],
                );
                let (new_rgb, nw, nh) = new_r.read_frame(new_indices[i])?;
                let crop_new = follow_track
                    .as_ref()
                    .map(|t| t.rect_for(i, nw, nh, layout.video_new_aspect()));
                let new_f = prepare_side_frame(
                    new_rgb,
                    nw,
                    nh,
                    3,
                    &layout,
                    false,
                    crop_new,
                    want_tile_flags[i],
                );
                emit_ab_step(
                    i,
                    out_frames[i],
                    moments_sec[i],
                    &layout,
                    old_f,
                    new_f,
                    want_tile_flags[i],
                    &mut composer,
                    &mut pipe,
                    &mut metrics,
                    &mut sheet_tiles,
                )?;
            }
        }
        pipe_summary = pipe.finish().map_err(of_output)?;
    }

    // Identify the five moments that differ most.
    let top5 = top_most_different(&metrics, 5);
    let peak_set: BTreeSet<u32> = top5.iter().map(|m| m.frame).collect();

    // Build & write numbered contact sheets in parallel.
    let pages = build_ab_sheets(
        &layout,
        &sheet_tiles,
        old_src.label(),
        new_src.label(),
        follow_name,
        &peak_set,
    )?;

    let mut sheet_paths: Vec<PathBuf> = Vec::with_capacity(pages.len());
    let mut frame_to_sheet: BTreeMap<u32, PathBuf> = BTreeMap::new();
    for page in &pages {
        let name = format!("{sheet_prefix}{:03}.png", page.page_index);
        let p = sheet_dir.join(name);
        for &f in &page.frames {
            frame_to_sheet.insert(f, p.clone());
        }
        sheet_paths.push(p);
    }

    // Parallel lossless fast PNG encoding across sheet pages.
    let write_errors: Vec<Error> = std::thread::scope(|s| {
        let handles: Vec<_> = pages
            .iter()
            .zip(&sheet_paths)
            .map(|(page, path)| s.spawn(move || write_sheet_png_fast(&page.image, path)))
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok().and_then(Result::err))
            .collect()
    });
    if let Some(err) = Error::all(write_errors) {
        return Err(err);
    }

    let most_different_json: Vec<Value> = top5
        .iter()
        .map(|m| {
            let mut obj = json!({
                "frame": m.frame,
                "second": (m.second * 1000.0).round() / 1000.0,
                "mean_difference": (m.mean_difference * 100000.0).round() / 100000.0,
                "max_difference": (f64::from(m.max_difference) * 100000.0).round() / 100000.0,
            });
            if let Some(sp) = frame_to_sheet.get(&m.frame) {
                obj["sheet"] = file(sp);
            }
            obj
        })
        .collect();

    let quality_notes: Vec<&str> = [old_src.quality_note(), new_src.quality_note()]
        .into_iter()
        .flatten()
        .collect();
    let wall_seconds = (wall_start.elapsed().as_secs_f64() * 100.0).round() / 100.0;

    let mut data = json!({
        "schema": "rendom.compare_ab/1",
        "old": file(old_src.path()),
        "new": file(new_src.path()),
        "old_kind": old_src.kind_str(),
        "new_kind": new_src.kind_str(),
        "video": file(&video_path),
        "sheets": sheet_paths.iter().map(|p| file(p)).collect::<Vec<_>>(),
        "frames": frame_count,
        "range": [start_frame, end_frame],
        "every": every,
        "fps": (out_fps * 1000.0).round() / 1000.0,
        "video_size": [layout.video_width, layout.video_height],
        "tile_side_width": [layout.tile_old_w, layout.tile_new_w],
        "quality": explicit_quality.unwrap_or(Quality::FAST),
        "encoder": pipe_summary.encoder_name,
        "hardware_accelerated": pipe_summary.hardware_accelerated,
        "wall_seconds": wall_seconds,
        "most_different": most_different_json,
    });
    if let Some(f) = follow_name {
        data["follow"] = json!(f);
    }
    if !quality_notes.is_empty() {
        data["quality_notes"] = json!(quality_notes);
    }

    Ok((tidy(data), Vec::new()))
}

#[allow(clippy::too_many_arguments)]
fn emit_ab_step(
    _i: usize,
    frame: u32,
    second: f64,
    layout: &AbLayout,
    old_f: PreparedSideFrame,
    new_f: PreparedSideFrame,
    want_tile: bool,
    composer: &mut AbVideoComposer,
    pipe: &mut VideoPipe,
    metrics: &mut Vec<AbFrameMetric>,
    sheet_tiles: &mut Vec<AbSheetTile>,
) -> Result<(), Error> {
    let (mean_d, max_d) = measure_panel_diff(
        &old_f.whole_video,
        layout.video_old_w,
        &new_f.whole_video,
        layout.video_new_w,
        layout.video_panel_h,
    );
    metrics.push(AbFrameMetric {
        frame,
        second,
        mean_difference: mean_d,
        max_difference: max_d,
    });

    let mut buf = pipe.take_buffer();
    composer.compose_frame(
        frame,
        second,
        &old_f.whole_video,
        &new_f.whole_video,
        old_f.crop_video.as_deref(),
        new_f.crop_video.as_deref(),
        &mut buf,
    );
    pipe.push_raw_owned(buf).map_err(of_output)?;

    if want_tile {
        sheet_tiles.push(AbSheetTile {
            frame,
            second,
            old_whole: old_f.whole_tile.expect("old whole tile"),
            new_whole: new_f.whole_tile.expect("new whole tile"),
            old_crop: old_f.crop_tile,
            new_crop: new_f.crop_tile,
            mean_difference: mean_d,
        });
    }
    Ok(())
}

fn load_source(
    raw: &str,
    role: &str,
    explicit_quality: Option<&str>,
    samples: Option<u32>,
    explicit_time: Option<&Path>,
    usage: &str,
) -> Result<AbSource, Error> {
    let path = PathBuf::from(raw.trim());
    if path.is_dir() {
        return load_png_dir(&path, role);
    }
    if !path.is_file() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("{role} \"{raw}\" does not exist as a scene file, video file, or PNG folder"),
            format!("pass an existing .scene.json, .mp4/.mov, or PNG directory; {usage}"),
        ));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if VIDEO_EXTS.contains(&ext.as_str()) {
        let probe = probe_video(&path, None).map_err(of_output)?;
        let rate = FrameRate::new(probe.frame_rate.0, probe.frame_rate.1)
            .unwrap_or_else(|_| FrameRate::new(24, 1).unwrap());
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(raw)
            .to_owned();
        return Ok(AbSource::Video {
            path,
            probe,
            rate,
            label,
        });
    }
    if ext == "json" {
        let time_file = explicit_time
            .map(Path::to_path_buf)
            .or_else(|| discover_time_beside(&path));
        let loaded_time = match &time_file {
            Some(tf) => Some(load_time(Some(&path), Some(tf), usage)?),
            None => None,
        };
        let strikes = loaded_time
            .as_ref()
            .map(|t| t.time.strikes.clone())
            .unwrap_or_default();
        let loaded = load::scene(&path, || Ok(strikes.clone()))?;
        let time = match loaded_time {
            Some(lt) => lt.time,
            None => synthesize_time(&loaded.scene)?,
        };
        let (quality, quality_note) = select_ab_quality(
            &loaded.scene,
            role,
            explicit_quality,
            samples,
        )?;
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(raw)
            .to_owned();
        return Ok(AbSource::Scene {
            path,
            loaded,
            time,
            quality,
            quality_note,
            label,
        });
    }
    Err(Error::new(
        Failure::Usage,
        "cli.usage",
        format!("{role} \"{raw}\" must be a scene .json, a video (.mp4/.mov), or a folder of PNGs"),
        usage,
    ))
}

fn select_ab_quality(
    scene: &Scene,
    role: &str,
    explicit_quality: Option<&str>,
    samples: Option<u32>,
) -> Result<(Quality, Option<String>), Error> {
    if let Some(qname) = explicit_quality {
        let q = resolve_quality(Some(qname), samples)?.for_frame(scene.frame);
        return Ok((q, None));
    }
    let mut q = resolve_quality(Some(Quality::FAST), samples)?.for_frame(scene.frame);
    let has_film_fields = scene.objects.iter().any(|o| o.is_film_field());
    if has_film_fields {
        // Fast rasterization does not draw unbaked film distance fields; draw them with low-sample
        // Full path at fast resolution so every object appears while staying fast.
        q.way = Way::Full;
        q.samples = samples.unwrap_or(4);
        q.file = FileFormat::Png8Fast;
        let note = format!(
            "{role}: scene has unbaked distance fields (not drawn by fast raster); using {}x{} full trace at {} spp",
            q.size[0], q.size[1], q.samples
        );
        return Ok((q, Some(note)));
    }
    Ok((q, None))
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

fn load_png_dir(dir: &Path, role: &str) -> Result<AbSource, Error> {
    let mut numbered: BTreeMap<u32, PathBuf> = BTreeMap::new();
    let mut fallback: Vec<PathBuf> = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "cli.no_file",
            format!("cannot read {role} folder {}: {e}", shown(dir)),
            "check folder permissions",
        )
    })?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !name.to_ascii_lowercase().ends_with(".png") {
            continue;
        }
        if let Some((idx, false)) = parse_frame_filename(&name) {
            numbered.insert(idx, p);
        } else if let Some(idx) = parse_trailing_number(&name) {
            numbered.insert(idx, p);
        } else {
            fallback.push(p);
        }
    }
    if numbered.is_empty() {
        fallback.sort();
        for (i, p) in fallback.into_iter().enumerate() {
            numbered.insert(i as u32, p);
        }
    }
    let Some((_, first_png)) = numbered.iter().next() else {
        return Err(Error::new(
            Failure::Refused,
            "compare.empty",
            format!("{role} folder {} contains no PNG files", shown(dir)),
            "provide a folder with numbered PNG frames",
        ));
    };
    let (w, h) = frame_file_size(first_png).map_err(of_output)?;
    let rate = discover_png_dir_rate(dir);
    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| shown(dir));
    Ok(AbSource::PngDir {
        dir: dir.to_path_buf(),
        frames: numbered,
        rate,
        size: [w, h],
        label,
    })
}

fn parse_trailing_number(name: &str) -> Option<u32> {
    let stem = name.strip_suffix(".png").or_else(|| name.strip_suffix(".PNG"))?;
    let end = stem.rfind(|c: char| c.is_ascii_digit())?;
    let start = stem[..=end]
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    stem[start..=end].parse::<u32>().ok()
}

fn discover_png_dir_rate(dir: &Path) -> Option<FrameRate> {
    // 1. Single job manifest inside `<dir>/.jobs/*`
    if let Some(manifest) = single_job_manifest(dir)
        && let Some(arr) = manifest.get("rate").and_then(Value::as_array)
        && arr.len() == 2
        && let (Some(n), Some(d)) = (arr[0].as_u64(), arr[1].as_u64())
        && let Ok(rate) = FrameRate::new(n as u32, d as u32)
    {
        return Some(rate);
    }
    // 2. clip.json beside frames
    let clip_json = dir.join("clip.json");
    if clip_json.is_file()
        && let Ok(text) = std::fs::read_to_string(&clip_json)
        && let Ok(val) = serde_json::from_str::<Value>(&text)
        && let Some(arr) = val.get("frame_rate").and_then(Value::as_array)
        && arr.len() == 2
        && let (Some(n), Some(d)) = (arr[0].as_u64(), arr[1].as_u64())
        && let Ok(rate) = FrameRate::new(n as u32, d as u32)
    {
        return Some(rate);
    }
    // 3. Any job.json directly in dir
    if let Some(manifest) = read_job_manifest(dir)
        && let Some(arr) = manifest.get("rate").and_then(Value::as_array)
        && arr.len() == 2
        && let (Some(n), Some(d)) = (arr[0].as_u64(), arr[1].as_u64())
        && let Ok(rate) = FrameRate::new(n as u32, d as u32)
    {
        return Some(rate);
    }
    // 4. clock.json / time.json / *.time.json inside dir
    let probe_scene = dir.join("scene.json");
    if let Some(tf) = discover_time_beside(&probe_scene)
        && let Ok(loaded) = load_time(None, Some(&tf), "")
    {
        return Some(loaded.time.rate);
    }
    None
}

fn map_source_indices(
    src: &AbSource,
    moments_sec: &[f64],
    out_frames: &[u32],
    ref_rate: FrameRate,
) -> Vec<u32> {
    match src {
        AbSource::Scene { time, .. } => {
            let max_f = total_frames(time).unwrap_or(1).saturating_sub(1);
            if time.rate == ref_rate {
                out_frames.iter().map(|&f| f.min(max_f)).collect()
            } else {
                moments_sec
                    .iter()
                    .map(|&sec| {
                        let f = time.rate.tick_to_frame(Tick::from_seconds(sec)).max(0) as u32;
                        f.min(max_f)
                    })
                    .collect()
            }
        }
        AbSource::Video { probe, rate, .. } => {
            let max_f = probe.frame_count.saturating_sub(1).min(u64::from(u32::MAX)) as u32;
            if *rate == ref_rate {
                out_frames.iter().map(|&f| f.min(max_f)).collect()
            } else {
                let fps = probe.fps.max(1e-6);
                moments_sec
                    .iter()
                    .map(|&sec| ((sec * fps).round().max(0.0) as u32).min(max_f))
                    .collect()
            }
        }
        AbSource::PngDir { frames, rate, .. } => {
            let dir_rate = (*rate).unwrap_or(ref_rate);
            let min_key = *frames.keys().next().unwrap_or(&0);
            let max_key = *frames.keys().next_back().unwrap_or(&0);
            let dir_fps = f64::from(dir_rate.parts().0) / f64::from(dir_rate.parts().1);
            moments_sec
                .iter()
                .zip(out_frames)
                .map(|(&sec, &out_f)| {
                    let want = if dir_rate == ref_rate {
                        out_f
                    } else {
                        (sec * dir_fps).round().max(0.0) as u32
                    };
                    if frames.contains_key(&want) {
                        want
                    } else {
                        // Snap to nearest available frame in the folder.
                        frames
                            .range(..=want)
                            .next_back()
                            .map(|(&k, _)| k)
                            .unwrap_or(min_key)
                            .min(max_key)
                    }
                })
                .collect()
        }
    }
}

fn build_follow_track(
    name: &str,
    old_src: &AbSource,
    new_src: &AbSource,
    moments_sec: &[f64],
) -> Result<FollowCropTrack, Error> {
    // Prefer NEW scene if it has `name`, else OLD scene.
    let candidates: Vec<(&Scene, &FilmTime, &Path, [u32; 2])> = [new_src, old_src]
        .into_iter()
        .filter_map(|src| match src {
            AbSource::Scene {
                loaded,
                time,
                quality,
                path,
                ..
            } => Some((&loaded.scene, time, path.as_path(), quality.size)),
            _ => None,
        })
        .collect();

    if candidates.is_empty() {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("--follow \"{name}\" requires at least one scene file among OLD and NEW"),
            "pass a .scene.json on at least one side, or omit --follow",
        ));
    }

    let mut chosen: Option<(&Scene, &FilmTime, &Path, [u32; 2], Vec<String>)> = None;
    let mut all_names: Vec<String> = Vec::new();
    for (scene, time, path, size) in &candidates {
        let matched = resolve_follow_objects(scene, name);
        if !matched.is_empty() {
            chosen = Some((*scene, *time, *path, *size, matched));
            break;
        }
        all_names.extend(scene.objects.iter().map(|o| o.name.to_string()));
        all_names.extend(scene.groups.iter().map(|g| g.name.to_string()));
    }

    let Some((scene, time, path, ref_size, target_objects)) = chosen else {
        let refs: Vec<&str> = all_names.iter().map(String::as_str).collect();
        let near = nearest_names(name, refs, 5);
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!(
                "--follow \"{name}\" matches no object or group in the scene(s); nearest: {}",
                near.join(", ")
            ),
            "pass an object or group name present in OLD or NEW scene",
        ));
    };

    let folder = path.parent().unwrap_or_else(|| Path::new("."));
    let snapshot = load::snapshot(scene, time, folder, Some(path))?;
    let aspect = ref_size[0] as f32 / ref_size[1] as f32;
    let mut raw_boxes: Vec<Option<[f64; 4]>> = Vec::with_capacity(moments_sec.len());
    for &sec in moments_sec {
        let tick = Tick::from_seconds(sec);
        let state = match snapshot.film().state_at(tick) {
            Ok(state) => Some(state),
            Err(error) if error.code == "clock.outside" => None,
            Err(error) => return Err(error),
        };
        let box_opt = state.and_then(|st| {
            let mut world_boxes: Vec<WorldBox> = Vec::with_capacity(target_objects.len());
            for obj_name in &target_objects {
                if let Some(os) = st.objects.iter().find(|o| o.name.as_str() == obj_name) {
                    if let Ok(wb) = os.space() {
                        world_boxes.push(wb);
                    } else if let Some(obj) = scene.object(obj_name) {
                        world_boxes.push(object_world_box(obj));
                    }
                } else if let Some(obj) = scene.object(obj_name) {
                    world_boxes.push(object_world_box(obj));
                }
            }
            project_boxes_camera(&world_boxes, &st.camera, aspect).map(|sb| {
                [
                    sb.x0 / 100.0,
                    sb.y0 / 100.0,
                    sb.x1 / 100.0,
                    sb.y1 / 100.0,
                ]
            })
        });
        raw_boxes.push(box_opt);
    }

    Ok(FollowCropTrack::from_screen_boxes(
        name,
        &raw_boxes,
        ref_size,
        1.55,
        4.0,
    ))
}

fn resolve_follow_objects(scene: &Scene, name: &str) -> Vec<String> {
    if scene.object(name).is_some() {
        return vec![name.to_owned()];
    }
    let prefix = format!("{name}/");
    let parts: Vec<String> = scene
        .objects
        .iter()
        .filter(|o| o.name.as_str().starts_with(&prefix))
        .map(|o| o.name.to_string())
        .collect();
    if !parts.is_empty() {
        return parts;
    }
    if let Some(group) = scene.groups.iter().find(|g| g.name.as_str() == name) {
        return group.members.iter().map(|m| m.to_string()).collect();
    }
    Vec::new()
}

fn prepare_side_frame(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    layout: &AbLayout,
    is_old: bool,
    crop: Option<CropRectF>,
    want_tile: bool,
) -> PreparedSideFrame {
    let full = CropRectF {
        x0: 0.0,
        y0: 0.0,
        width: src_w as f64,
        height: src_h as f64,
    };
    let vid_w = if is_old {
        layout.video_old_w
    } else {
        layout.video_new_w
    };
    let vid_h = layout.video_panel_h;
    let whole_video = resample_crop_to_rgb24(src, src_w, src_h, channels, full, vid_w, vid_h);
    let crop_video = crop.map(|c| resample_crop_to_rgb24(src, src_w, src_h, channels, c, vid_w, vid_h));

    let (whole_tile, crop_tile) = if want_tile {
        let tw = if is_old {
            layout.tile_old_w
        } else {
            layout.tile_new_w
        };
        let th = layout.tile_panel_h;
        let wt = if vid_w >= tw && vid_h >= th {
            let vf = CropRectF {
                x0: 0.0,
                y0: 0.0,
                width: vid_w as f64,
                height: vid_h as f64,
            };
            resample_crop_to_rgb24(&whole_video, vid_w, vid_h, 3, vf, tw, th)
        } else {
            resample_crop_to_rgb24(src, src_w, src_h, channels, full, tw, th)
        };
        let ct = crop.map(|c| {
            if let Some(cv) = &crop_video
                && vid_w >= tw
                && vid_h >= th
            {
                let vf = CropRectF {
                    x0: 0.0,
                    y0: 0.0,
                    width: vid_w as f64,
                    height: vid_h as f64,
                };
                resample_crop_to_rgb24(cv, vid_w, vid_h, 3, vf, tw, th)
            } else {
                resample_crop_to_rgb24(src, src_w, src_h, channels, c, tw, th)
            }
        });
        (Some(wt), ct)
    } else {
        (None, None)
    };

    PreparedSideFrame {
        whole_video,
        crop_video,
        whole_tile,
        crop_tile,
    }
}

fn render_scene_prepared(
    gpu: &Device,
    src: &AbSource,
    indices: &[u32],
    layout: &AbLayout,
    is_old: bool,
    follow: Option<&FollowCropTrack>,
    want_tile: &[bool],
) -> Result<Vec<PreparedSideFrame>, Error> {
    let mut out = Vec::with_capacity(indices.len());
    let panel_aspect = if is_old {
        layout.video_old_aspect()
    } else {
        layout.video_new_aspect()
    };
    stream_scene_frames(gpu, src, indices, |i, rgba, w, h| {
        let crop = follow.map(|t| t.rect_for(i, w, h, panel_aspect));
        out.push(prepare_side_frame(
            rgba,
            w,
            h,
            4,
            layout,
            is_old,
            crop,
            want_tile[i],
        ));
        Ok(())
    })?;
    Ok(out)
}

fn stream_scene_frames(
    gpu: &Device,
    src: &AbSource,
    indices: &[u32],
    mut on_frame: impl FnMut(usize, &[u8], u32, u32) -> Result<(), Error>,
) -> Result<(), Error> {
    let AbSource::Scene {
        path,
        loaded,
        time,
        quality,
        label,
        ..
    } = src
    else {
        unreachable!("stream_scene_frames called on non-scene");
    };
    let scene = &loaded.scene;
    if let Some(err) = Error::all(scene.check_time(time)) {
        return Err(err);
    }
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let snapshot = crate::load::snapshot(scene, time, folder, Some(path))?;
    let film = snapshot.film();
    let unique_frames: Vec<u32> = {
        let mut s = indices.to_vec();
        s.sort_unstable();
        s.dedup();
        s
    };
    let intervals = load::frame_tick_intervals(scene, time, unique_frames.iter().copied());
    let mut renderer =
        rendom_render::with_moment_ticks(&intervals, || Renderer::new(gpu, film, quality))?;
    if unique_frames.len() <= 1 {
        renderer.remember(0);
    }
    renderer.set_picture_out(PictureOut::Rgba8)?;

    let [w, h] = quality.size;
    let mut queue: VecDeque<(usize, u32, Started)> = VecDeque::with_capacity(GPU_IN_FLIGHT);
    let mut rgba_buf = Vec::with_capacity(w as usize * h as usize * 4);
    let mut cached: Option<(u32, Vec<u8>)> = None;
    let mut next_i = 0usize;
    let mut total_gpu_ms = 0.0_f64;

    loop {
        while queue.len() < GPU_IN_FLIGHT && next_i < indices.len() {
            let f = indices[next_i];
            let started = renderer.start(f)?;
            queue.push_back((next_i, f, started));
            next_i += 1;
        }
        let Some((i, f, started)) = queue.pop_front() else {
            break;
        };
        if let Some((cf, ref buf)) = cached
            && cf == f
        {
            // Still finish the GPU slot to keep device clean, reuse buffer.
            let report = renderer.finish_rgba8(started, &mut rgba_buf)?;
            total_gpu_ms += report.gpu_ms;
            on_frame(i, buf, w, h)?;
            continue;
        }
        let report = renderer.finish_rgba8(started, &mut rgba_buf)?;
        total_gpu_ms += report.gpu_ms;
        on_frame(i, &rgba_buf, w, h)?;
        if indices.get(i + 1) == Some(&f) {
            cached = Some((f, rgba_buf.clone()));
        } else {
            cached = None;
        }
    }

    log(
        "render",
        format!(
            "{label}: {} frames ({w}x{h}, {:.1} ms GPU total, {:.2} ms/frame)",
            indices.len(),
            total_gpu_ms,
            total_gpu_ms / indices.len().max(1) as f64
        ),
    );
    Ok(())
}

enum NonSceneReader<'a> {
    Video(VideoFrameReader),
    PngDir {
        frames: &'a BTreeMap<u32, PathBuf>,
        size: [u32; 2],
        cached_idx: Option<u32>,
        cached_rgb: Vec<u8>,
    },
}

impl<'a> NonSceneReader<'a> {
    fn open(src: &'a AbSource, indices: &[u32]) -> Result<Option<Self>, Error> {
        match src {
            AbSource::Scene { .. } => Ok(None),
            AbSource::Video { path, .. } => {
                let start = indices.first().copied().unwrap_or(0) as u64;
                let end = indices.last().copied().unwrap_or(0) as u64;
                let count = end.saturating_sub(start) + 1;
                let reader = VideoFrameReader::open(path, start, Some(count), None)
                    .map_err(of_output)?;
                Ok(Some(Self::Video(reader)))
            }
            AbSource::PngDir { frames, size, .. } => Ok(Some(Self::PngDir {
                frames,
                size: *size,
                cached_idx: None,
                cached_rgb: Vec::new(),
            })),
        }
    }

    fn read_frame(&mut self, frame_idx: u32) -> Result<(&[u8], u32, u32), Error> {
        match self {
            Self::Video(r) => {
                let w = r.probe().width;
                let h = r.probe().height;
                let bytes = r.frame_at(u64::from(frame_idx)).map_err(of_output)?;
                Ok((bytes, w, h))
            }
            Self::PngDir {
                frames,
                size,
                cached_idx,
                cached_rgb,
            } => {
                if *cached_idx == Some(frame_idx) {
                    return Ok((cached_rgb, size[0], size[1]));
                }
                let path = frames.get(&frame_idx).ok_or_else(|| {
                    Error::new(
                        Failure::NotFound,
                        "cli.no_file",
                        format!("PNG frame {frame_idx} not found in directory"),
                        "check --range against the frames present in the folder",
                    )
                })?;
                let img = read_png(path).map_err(of_output)?;
                let (w, h, rgb) = rendom_sheet::canvas::image_to_srgb_rgb8_bytes(&img)?;
                *size = [w, h];
                *cached_rgb = rgb;
                *cached_idx = Some(frame_idx);
                Ok((cached_rgb, w, h))
            }
        }
    }
}

fn resolve_ab_outputs(words: &Words, raw_old: &str, raw_new: &str) -> (PathBuf, PathBuf, String) {
    match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            let is_video = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("mov"));
            if is_video {
                let dir = p
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
                    .to_path_buf();
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("compare");
                (p.clone(), dir, format!("{stem}_sheet_"))
            } else {
                (p.join("compare.mp4"), p, "sheet_".to_owned())
            }
        }
        None => {
            let dir = PathBuf::from(format!(
                "out/compare_{}_{}",
                short_slug(raw_old),
                short_slug(raw_new)
            ));
            (dir.join("compare.mp4"), dir, "sheet_".to_owned())
        }
    }
}

fn short_slug(raw: &str) -> String {
    let base = Path::new(raw)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(raw);
    let s: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "ab".into() } else { s }
}
