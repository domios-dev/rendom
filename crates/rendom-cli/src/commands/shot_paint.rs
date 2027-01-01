//! `rendom shot paint ...`: paint over a shot frame and let it stick to the scene.
//!
//! Commit 1 provides `start` (frame + companion maps: names, depth, normals, light, albedo,
//! outline, mask), `look` (edge alignment check + small-shift healing + refusal on large drift),
//! and `zero` (end-to-end GPU zero test in `fast` and `final`).

use super::draw::resolve_quality;
use super::{load_time, moment, read_scene_revision, shown, total_frames, usage_error};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_brush::hand::{
    Manner, OverpaintBuffers, OverpaintConfig, plan_overpaint_by_error, render_overpaint_material,
    render_overpaint_plan_map,
};
use rendom_brush::write_rgba_png;
use rendom_core::{Digest, Envelope, Error, Failure, FilmTime, Tick};
use rendom_gpu::Device;
use rendom_image::{Image, PixelBuffer};
use rendom_mesh::{Beyond, Mesh, Paint, Picture};
use rendom_paint::{
    BareFill, LookOptions, PaintSession, SESSION_SCHEMA, SessionFiles, SessionObject,
    SkinProjectOptions, build_mask, clean_scene_for_paint, colorize_ids,
    compare_srgb_with_outline, encode_rgba8_png, inspect_and_heal, load_paint_diff_input,
    load_paint_input, make_outline, pose_mesh_at, post_from_scene, project_skin_uv,
    read_f32_buffer, read_ids_buffer, read_rgba8_png, write_f32_buffer, write_gray8_png,
    write_gray16_png, write_ids_buffer, write_rgba8_png,
};
use rendom_paint::project::ProjectionView;
use rendom_paint::session::names_table_json;
use rendom_render::{FileFormat, Quality, Renderer, View};
use rendom_scene::{Build, Scene};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing or invalid argument or flag.",
    },
    ErrorDoc {
        code: "shot_paint.no_shot",
        failure: Failure::NotFound,
        when: "Named shot does not exist in the scene.",
    },
    ErrorDoc {
        code: "shot_paint.outside_shot",
        failure: Failure::Refused,
        when: "--at lies outside the named shot.",
    },
    ErrorDoc {
        code: "shot_paint.wrong_size",
        failure: Failure::Refused,
        when: "Painting or tile dimensions do not match the captured shot frame.",
    },
    ErrorDoc {
        code: "shot_paint.edge_shift",
        failure: Failure::Refused,
        when: "Painted edges shifted further than the allowed threshold; error names place and object.",
    },
    ErrorDoc {
        code: "shot_paint.same_scene",
        failure: Failure::Refused,
        when: "--out-scene points to the same file as the source scene.",
    },
    ErrorDoc {
        code: "shot_paint.unsupported_build",
        failure: Failure::Refused,
        when: "Requested object uses copies or a non-mesh build that cannot carry a unique paint layer.",
    },
    ErrorDoc {
        code: "shot_paint.nothing_painted",
        failure: Failure::Refused,
        when: "No pixels differed from the captured frame on any paintable mesh surface.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["shot", "paint", "start"],
        topic: "textures",
        summary: "Capture a shot frame with exact names, depth, normals, light, albedo, outline and editable mask.",
        usage: "rendom shot paint start SHOT --at FRAME [--scene FILE] [--time FILE] [--quality NAME] [--samples N] [--box x,y,w,h] [--thing NAME]... [--out DIR] [--json]",
        args: &[
            Arg {
                name: "<shot>",
                value: "",
                required: true,
                unit: "shot name",
                default: "none (required)",
                about: "Name of the shot in scene.json.",
            },
            Arg {
                name: "--at",
                value: "TIME",
                required: true,
                unit: "frame (72f), seconds, or strike",
                default: "none (required)",
                about: "Moment inside the shot to capture.",
            },
            Arg {
                name: "--scene",
                value: "FILE",
                required: false,
                unit: "path",
                default: "scene.json",
                about: "Scene JSON file.",
            },
            Arg {
                name: "--time",
                value: "FILE",
                required: false,
                unit: "path",
                default: "clock.json or time.json beside --scene",
                about: "Film time or clock file.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "quality preset",
                default: "fast",
                about: "Render quality (fast, draft, film, etc.).",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "samples",
                default: "preset default",
                about: "Override sample count for path-traced qualities.",
            },
            Arg {
                name: "--box",
                value: "x,y,w,h",
                required: false,
                unit: "pixels",
                default: "full frame",
                about: "Restrict the editable mask to a pixel rectangle.",
            },
            Arg {
                name: "--thing",
                value: "NAME",
                required: false,
                unit: "object or group name",
                default: "all objects",
                about: "Restrict the editable mask to one or more objects/groups (repeatable).",
            },
            Arg {
                name: "--out",
                value: "DIR",
                required: false,
                unit: "directory path",
                default: "paint/<shot>_<frame>f",
                about: "Folder receiving frame.png, clean.png, companion maps, and paint.json.",
            },
            Arg {
                name: "--json",
                value: "",
                required: false,
                unit: "switch",
                default: "always on",
                about: "Print JSON envelope.",
            },
        ],
        example: Example {
            command: "rendom shot paint start main --at 0f --scene scene.json --quality fast --out paint_0f",
            needs_gpu: true,
            expect: "folder with frame.png, clean.png, depth, normals, light, albedo, names, outline, mask and paint.json",
        },
        errors: ERRORS,
        next: "Paint over clean.png (or frame.png), then run rendom shot paint look PAINT.png --from DIR.",
        needs_gpu: true,
        run: Action::Json(run_start),
    },
    Command {
        path: &["shot", "paint", "look"],
        topic: "textures",
        summary: "Measure edge shift and outside-mask touches of a painting; heal small shifts or refuse large drift.",
        usage: "rendom shot paint look PAINT.png --from DIR [--out HEALED.png] [--heal-max PX] [--max-shift PX] [--json]",
        args: &[
            Arg {
                name: "<paint>",
                value: "",
                required: true,
                unit: "PNG path",
                default: "none (required)",
                about: "Painted frame PNG to check against the captured session.",
            },
            Arg {
                name: "--from",
                value: "DIR",
                required: false,
                unit: "session folder or paint.json",
                default: "folder containing PAINT.png",
                about: "Session folder written by rendom shot paint start.",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: false,
                unit: "PNG path",
                default: "<session>/healed.png",
                about: "Where to write the healed painting when a small shift is fixed.",
            },
            Arg {
                name: "--heal-max",
                value: "PX",
                required: false,
                unit: "pixels",
                default: "6.0",
                about: "Maximum shift (in pixels) that is smoothly warped back onto edges.",
            },
            Arg {
                name: "--max-shift",
                value: "PX",
                required: false,
                unit: "pixels",
                default: "12.0",
                about: "Refuse paintings whose edge shift exceeds this limit.",
            },
            Arg {
                name: "--json",
                value: "",
                required: false,
                unit: "switch",
                default: "always on",
                about: "Print JSON envelope.",
            },
        ],
        example: Example {
            command: "rendom shot paint look painted.png --from paint_0f",
            needs_gpu: false,
            expect: "edge shift in pixels and cm, outside-mask report, and healed.png when small shifts exist",
        },
        errors: ERRORS,
        next: "Run rendom shot paint zero --from DIR to verify round-trip accuracy.",
        needs_gpu: false,
        run: Action::Json(run_look),
    },
    Command {
        path: &["shot", "paint", "zero"],
        topic: "textures",
        summary: "Zero test: project the unpainted captured frame back onto surfaces and measure round-trip delta.",
        usage: "rendom shot paint zero --from DIR [--quality NAME] [--samples N] [--atlas N] [--film] [--out DIR] [--json]",
        args: &[
            Arg {
                name: "--from",
                value: "DIR",
                required: true,
                unit: "session folder",
                default: "none (required)",
                about: "Session folder produced by rendom shot paint start.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "quality preset",
                default: "session quality",
                about: "Render quality for the re-render comparison (fast, draft, film).",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "samples",
                default: "preset default",
                about: "Override sample count for path-traced qualities.",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square UV skin atlas size for projection.",
            },
            Arg {
                name: "--film",
                value: "",
                required: false,
                unit: "switch",
                default: "off (tests clean.png; set to also test film frame.png with grain/bloom)",
                about: "Also run the zero test using frame.png with film grain and bloom enabled.",
            },
            Arg {
                name: "--out",
                value: "DIR",
                required: false,
                unit: "directory path",
                default: "<session>/zero",
                about: "Directory for before, after, and 10x amplified difference PNGs.",
            },
            Arg {
                name: "--json",
                value: "",
                required: false,
                unit: "switch",
                default: "always on",
                about: "Print JSON envelope.",
            },
        ],
        example: Example {
            command: "rendom shot paint zero --from paint_0f --quality fast",
            needs_gpu: true,
            expect: "interior and edge /255 deltas proving the unpainted frame round-trips cleanly",
        },
        errors: ERRORS,
        next: "Check interior_mean_255 <= 1.0 and interior_max_255 <= 4.",
        needs_gpu: true,
        run: Action::Json(run_zero),
    },
    Command {
        path: &["shot", "paint", "auto"],
        topic: "textures",
        summary: "Overpaint a look frame by error.",
        usage: "rendom shot paint auto LOOK.png --out OUT.png [--from DIR] [--loose F] [--strokes N] [--focus X,Y] [--manner NAME] [--wind-sand N] [--tips DIR] [--plan FILE] [--plan-map PNG] [--seed N] [--json]",
        args: &[
            Arg {
                name: "<look>",
                value: "",
                required: true,
                unit: "PNG path",
                default: "none (required)",
                about: "Input rendered look frame PNG to overpaint.",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: true,
                unit: "PNG path",
                default: "none (required)",
                about: "Output overpainted PNG path.",
            },
            Arg {
                name: "--from",
                value: "DIR",
                required: false,
                unit: "session folder",
                default: "none (image-only mode)",
                about: "Optional shot paint start folder supplying ids.bin, depth.png, and normals.png.",
            },
            Arg {
                name: "--loose",
                value: "F",
                required: false,
                unit: "0..1",
                default: "0.36",
                about: "Looseness knob from exact (0) to bold and expressive (1).",
            },
            Arg {
                name: "--strokes",
                value: "N",
                required: false,
                unit: "count",
                default: "700",
                about: "Target stroke count (e.g. 300-900 for open dunes, 1000-2200 for complex shots).",
            },
            Arg {
                name: "--focus",
                value: "X,Y",
                required: false,
                unit: "normalized 0..1",
                default: "none",
                about: "Optional normalized focal anchor x,y concentrating fine brushwork and accents.",
            },
            Arg {
                name: "--manner",
                value: "NAME",
                required: false,
                unit: "gouache | ink",
                default: "gouache",
                about: "Brush manner for the overpaint.",
            },
            Arg {
                name: "--wind-sand",
                value: "N",
                required: false,
                unit: "count",
                default: "0",
                about: "Optional soft torn blown-sand veils in sand colour off sharp sunlit/shadow ridges (off by default).",
            },
            Arg {
                name: "--tips",
                value: "DIR",
                required: false,
                unit: "directory path",
                default: "none",
                about: "Optional folder of scanned real brush tip PNGs for dry-brush material stamping.",
            },
            Arg {
                name: "--plan",
                value: "FILE",
                required: false,
                unit: "JSON path",
                default: "none",
                about: "Optional path to write the editable rendom.stone.plan/1 stroke plan JSON.",
            },
            Arg {
                name: "--plan-map",
                value: "PNG",
                required: false,
                unit: "PNG path",
                default: "none",
                about: "Optional colour-coded stroke-size map PNG (amber=big, blue=middle, red=fine).",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "901",
                about: "Deterministic seed.",
            },
            Arg {
                name: "--json",
                value: "",
                required: false,
                unit: "switch",
                default: "always on",
                about: "Print JSON envelope.",
            },
        ],
        example: Example {
            command: "rendom shot paint auto look.png --out overpainted.png --loose 0.36 --strokes 620 --focus 0.72,0.70",
            needs_gpu: false,
            expect: "overpainted PNG with coarse-to-fine by-error brushwork and JSON summary",
        },
        errors: ERRORS,
        next: "Inspect the overpainted frame beside the look frame, or tweak --loose, --strokes, and --focus.",
        needs_gpu: false,
        run: Action::Json(run_auto),
    },
    Command {
        path: &["shot", "paint", "put"],
        topic: "shot-paint",
        summary: "Project a painted frame onto 3D meshes and write a new scene with the paint sticking across camera moves.",
        usage: "rendom shot paint put PAINT.png --from DIR --out-scene NEW.scene.json [--thing NAME]... [--atlas N] [--json]",
        args: &[
            Arg {
                name: "<paint>",
                value: "",
                required: true,
                unit: "PNG or tile path",
                default: "none (required)",
                about: "Painted frame PNG (painted over clean.png or frame.png), transparent RGBA overlay PNG, or rendom.paint.tile/1 folder.",
            },
            Arg {
                name: "--from",
                value: "DIR",
                required: true,
                unit: "session folder",
                default: "none (required)",
                about: "Session folder produced by rendom shot paint start.",
            },
            Arg {
                name: "--out-scene",
                value: "FILE",
                required: true,
                unit: "scene JSON path",
                default: "none (required)",
                about: "Output scene JSON file; painted meshes and maps are written beside it and the source scene is never modified.",
            },
            Arg {
                name: "--thing",
                value: "NAME",
                required: false,
                unit: "object or group name",
                default: "all painted meshes",
                about: "Restrict paint projection to one or more named objects or groups (repeatable).",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square UV paint map resolution (64 to 4096).",
            },
            Arg {
                name: "--json",
                value: "",
                required: false,
                unit: "switch",
                default: "always on",
                about: "Print JSON envelope.",
            },
        ],
        example: Example {
            command: "rendom shot paint put painted.png --from paint_0f --out-scene painted.scene.json --atlas 1024",
            needs_gpu: false,
            expect: "new scene JSON with painted meshes/maps beside it and source scene untouched",
        },
        errors: ERRORS,
        next: "Render a frame or moving-camera clip from --out-scene to verify the paint stays locked to the 3D surfaces.",
        needs_gpu: false,
        run: Action::Json(run_put),
    },
];

fn image_to_rgba8(img: &Image) -> Vec<u8> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let ch = img.format().channels() as usize;
    let mut out = vec![255u8; w * h * 4];
    match img.pixels() {
        PixelBuffer::U8(bytes) => {
            for i in 0..w * h {
                out[4 * i] = bytes[i * ch];
                out[4 * i + 1] = if ch >= 3 { bytes[i * ch + 1] } else { bytes[i * ch] };
                out[4 * i + 2] = if ch >= 3 { bytes[i * ch + 2] } else { bytes[i * ch] };
                out[4 * i + 3] = if ch == 4 { bytes[i * ch + 3] } else { 255 };
            }
        }
        PixelBuffer::U16(vals) => {
            for i in 0..w * h {
                let to8 = |v: u16| ((u32::from(v) + 128) / 257).min(255) as u8;
                out[4 * i] = to8(vals[i * ch]);
                out[4 * i + 1] = to8(if ch >= 3 { vals[i * ch + 1] } else { vals[i * ch] });
                out[4 * i + 2] = to8(if ch >= 3 { vals[i * ch + 2] } else { vals[i * ch] });
                out[4 * i + 3] = if ch == 4 { to8(vals[i * ch + 3]) } else { 255 };
            }
        }
        PixelBuffer::F32(vals) => {
            for i in 0..w * h {
                let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                out[4 * i] = to8(vals[i * ch]);
                out[4 * i + 1] = to8(if ch >= 3 { vals[i * ch + 1] } else { vals[i * ch] });
                out[4 * i + 2] = to8(if ch >= 3 { vals[i * ch + 2] } else { vals[i * ch] });
                out[4 * i + 3] = if ch == 4 { to8(vals[i * ch + 3]) } else { 255 };
            }
        }
        PixelBuffer::F16(vals) => {
            for i in 0..w * h {
                let to8 = |v: rendom_image::f16| (v.to_f32().clamp(0.0, 1.0) * 255.0).round() as u8;
                out[4 * i] = to8(vals[i * ch]);
                out[4 * i + 1] = to8(if ch >= 3 { vals[i * ch + 1] } else { vals[i * ch] });
                out[4 * i + 2] = to8(if ch >= 3 { vals[i * ch + 2] } else { vals[i * ch] });
                out[4 * i + 3] = if ch == 4 { to8(vals[i * ch + 3]) } else { 255 };
            }
        }
        PixelBuffer::U32(_) => {}
    }
    out
}

fn layer_f32_rgb(frame: &rendom_image::Frame, name: &str) -> Result<Vec<f32>, Error> {
    let layer = frame.layer(name).ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "shot_paint.missing_layer",
            format!("renderer did not return \"{name}\" layer"),
            "ensure the quality uses non-picture-only layered output",
        )
    })?;
    let img = layer.image();
    let ch = img.format().channels() as usize;
    let n = (img.width() as usize) * (img.height() as usize);
    let mut out = vec![0.0f32; n * 3];
    match img.pixels() {
        PixelBuffer::F32(vals) => {
            for i in 0..n {
                out[3 * i] = vals[i * ch];
                out[3 * i + 1] = if ch >= 3 { vals[i * ch + 1] } else { vals[i * ch] };
                out[3 * i + 2] = if ch >= 3 { vals[i * ch + 2] } else { vals[i * ch] };
            }
        }
        PixelBuffer::F16(vals) => {
            for i in 0..n {
                out[3 * i] = vals[i * ch].to_f32();
                out[3 * i + 1] = if ch >= 3 { vals[i * ch + 1].to_f32() } else { vals[i * ch].to_f32() };
                out[3 * i + 2] = if ch >= 3 { vals[i * ch + 2].to_f32() } else { vals[i * ch].to_f32() };
            }
        }
        _ => {
            return Err(Error::new(
                Failure::Engine,
                "shot_paint.bad_layer",
                format!("layer \"{name}\" is not float data"),
                "report this engine bug",
            ));
        }
    }
    Ok(out)
}

fn layer_depth_f32(frame: &rendom_image::Frame) -> Result<Vec<f32>, Error> {
    let layer = frame.layer("depth").ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "shot_paint.missing_layer",
            "renderer did not return \"depth\" layer",
            "ensure layered output is enabled",
        )
    })?;
    match layer.image().pixels() {
        PixelBuffer::F32(v) => Ok(v.clone()),
        _ => Err(Error::new(
            Failure::Engine,
            "shot_paint.bad_layer",
            "depth layer is not R32F",
            "report this engine bug",
        )),
    }
}

fn layer_ids(frame: &rendom_image::Frame) -> Result<Vec<[u32; 2]>, Error> {
    let layer = frame.layer("ids").ok_or_else(|| {
        Error::new(
            Failure::Engine,
            "shot_paint.missing_layer",
            "renderer did not return \"ids\" layer",
            "ensure layered output is enabled",
        )
    })?;
    match layer.image().pixels() {
        PixelBuffer::U32(v) => Ok(v.chunks_exact(2).map(|c| [c[0], c[1]]).collect()),
        _ => Err(Error::new(
            Failure::Engine,
            "shot_paint.bad_layer",
            "ids layer is not RG32U",
            "report this engine bug",
        )),
    }
}

fn parse_box(text: &str, usage: &str) -> Result<[u32; 4], Error> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 4 {
        return Err(usage_error(
            format!("--box \"{text}\" must have 4 comma-separated integers x,y,w,h"),
            usage,
        ));
    }
    let mut vals = [0u32; 4];
    for (i, p) in parts.iter().enumerate() {
        vals[i] = p.trim().parse::<u32>().map_err(|_| {
            usage_error(format!("--box \"{text}\" has invalid integer \"{p}\""), usage)
        })?;
    }
    if vals[2] == 0 || vals[3] == 0 {
        return Err(usage_error("--box width and height must be > 0", usage));
    }
    Ok(vals)
}

fn expand_things(scene: &Scene, names: &[String]) -> Result<Vec<u32>, Error> {
    let mut ids = BTreeSet::new();
    let mut stack: Vec<String> = names.to_vec();
    let mut visited = BTreeSet::new();
    while let Some(name) = stack.pop() {
        if !visited.insert(name.clone()) {
            continue;
        }
        if let Some(obj) = scene.object(&name) {
            ids.insert(obj.id().0);
        } else if let Some(group) = scene.group(&name) {
            for member in &group.members {
                stack.push(member.as_str().to_owned());
            }
        } else {
            return Err(Error::new(
                Failure::NotFound,
                "shot_paint.unknown_thing",
                format!("no object or group named \"{name}\" in scene"),
                "check object names with `rendom scene show`",
            ));
        }
    }
    Ok(ids.into_iter().collect())
}

fn build_kind_label(build: &Build) -> &'static str {
    match build {
        Build::Solid { .. } => "solid",
        Build::Pieces { .. } => "pieces",
        Build::Copies { .. } => "copies",
        Build::Points { .. } => "points",
        Build::Letters { .. } => "letters",
        Build::Mesh { .. } => "mesh",
        Build::Plane => "plane",
        Build::Field { .. } => "field",
        Build::Volume { .. } => "volume",
        Build::Water { .. } => "water",
    }
}

fn render_one_frame(
    gpu: &Device,
    scene: &Scene,
    folder: &Path,
    time: &FilmTime,
    quality: &Quality,
    frame: u32,
    view: View,
    albedo_view: bool,
) -> Result<rendom_render::Drawn, Error> {
    let mut q = quality.clone();
    // Ensure layered readback (colour f32, ids u32x2, depth f32) is always enabled even on Fast!
    if q.file == FileFormat::Png8Fast {
        q.file = FileFormat::Png16Small;
    }
    let snapshot = crate::load::snapshot(scene, time, folder, None)?;
    let film = snapshot.film();
    let intervals = load::frame_tick_intervals(scene, time, frame..frame + 1);
    let mut renderer = rendom_render::with_moment_ticks(&intervals, || Renderer::new(gpu, film, &q))?;
    if albedo_view {
        renderer.set_albedo_view(true)?;
    } else if view != View::Film {
        renderer.set_view(view)?;
    }
    let started = renderer.start(frame)?;
    renderer.finish(started)
}

fn run_start(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[0];
    Envelope {
        command: cmd.name(),
        result: exec_start(rest, cmd.usage),
    }
}

fn exec_start(rest: &[String], usage: &str) -> Result<(Value, Vec<String>), Error> {
    let mut shot_name: Option<String> = None;
    let mut at_expr: Option<String> = None;
    let mut scene_path = PathBuf::from("scene.json");
    let mut time_path: Option<PathBuf> = None;
    let mut quality_name = String::from(Quality::FAST);
    let mut samples: Option<u32> = None;
    let mut box_rect: Option<[u32; 4]> = None;
    let mut things: Vec<String> = Vec::new();
    let mut out_dir: Option<PathBuf> = None;

    let mut it = rest.iter();
    while let Some(word) = it.next() {
        match word.as_str() {
            "--json" => continue,
            "--at" => {
                let v = it.next().ok_or_else(|| usage_error("--at requires a value", usage))?;
                at_expr = Some(v.clone());
            }
            "--scene" => {
                let v = it.next().ok_or_else(|| usage_error("--scene requires a file", usage))?;
                scene_path = PathBuf::from(v);
            }
            "--time" => {
                let v = it.next().ok_or_else(|| usage_error("--time requires a file", usage))?;
                time_path = Some(PathBuf::from(v));
            }
            "--quality" => {
                let v = it.next().ok_or_else(|| usage_error("--quality requires a name", usage))?;
                quality_name = v.clone();
            }
            "--samples" => {
                let v = it.next().ok_or_else(|| usage_error("--samples requires an integer", usage))?;
                samples = Some(v.parse::<u32>().map_err(|_| {
                    usage_error(format!("--samples \"{v}\" must be a positive integer"), usage)
                })?);
            }
            "--box" => {
                let v = it.next().ok_or_else(|| usage_error("--box requires x,y,w,h", usage))?;
                box_rect = Some(parse_box(v, usage)?);
            }
            "--thing" => {
                let v = it.next().ok_or_else(|| usage_error("--thing requires a name", usage))?;
                things.push(v.clone());
            }
            "--out" => {
                let v = it.next().ok_or_else(|| usage_error("--out requires a directory", usage))?;
                out_dir = Some(PathBuf::from(v));
            }
            w if w.starts_with("--") => {
                return Err(usage_error(format!("unknown flag \"{w}\""), usage));
            }
            w => {
                if shot_name.is_some() {
                    return Err(usage_error(format!("unexpected positional argument \"{w}\""), usage));
                }
                shot_name = Some(w.to_owned());
            }
        }
    }

    let shot_name = shot_name.ok_or_else(|| usage_error("missing required SHOT name", usage))?;
    let at_expr = at_expr.ok_or_else(|| usage_error("missing required --at TIME", usage))?;

    let read_time = || load_time(Some(&scene_path), time_path.as_deref(), usage);
    let loaded = load::scene(&scene_path, || Ok(read_time()?.time.strikes))?;
    let scene = &loaded.scene;
    let loaded_time = read_time()?;
    let time = &loaded_time.time;
    if let Some(err) = Error::all(scene.check_time(time)) {
        return Err(err);
    }

    let shot = scene
        .shots
        .iter()
        .find(|s| s.name.as_str() == shot_name)
        .ok_or_else(|| {
            let names: Vec<&str> = scene.shots.iter().map(|s| s.name.as_str()).collect();
            Error::new(
                Failure::NotFound,
                "shot_paint.no_shot",
                format!("shot \"{shot_name}\" not found in scene (shots: {})", names.join(", ")),
                "pass one of the shot names listed in scene.json",
            )
        })?;

    let when = moment(&at_expr, Some(time))?;
    let tick = when.resolve(&time.strikes)?;
    let shot_from = shot.from.resolve(&time.strikes)?;
    let shot_to = shot.to.resolve(&time.strikes)?;
    if tick < shot_from || tick >= shot_to {
        let f0 = time.rate.tick_to_frame(shot_from);
        let f1 = time.rate.tick_to_frame(shot_to);
        return Err(Error::new(
            Failure::Refused,
            "shot_paint.outside_shot",
            format!("--at \"{at_expr}\" (tick {}) lies outside shot \"{shot_name}\" ({f0}f..{f1}f)", tick.0),
            format!("choose a moment inside {f0}f..{f1}f"),
        ));
    }
    let frame_raw = time.rate.tick_to_frame(tick);
    let total = total_frames(time)?;
    if frame_raw < 0 || frame_raw >= i64::from(total) {
        return Err(Error::new(
            Failure::Refused,
            "shot_paint.outside_shot",
            format!("frame {frame_raw} is outside 0..{total}"),
            format!("choose a frame in 0f..{total}f"),
        ));
    }
    let frame = frame_raw as u32;
    let open = time.rate.frame_to_tick(i64::from(frame));
    let folder = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let snapshot = load::snapshot(scene, time, folder, Some(&scene_path))?;
    let state = snapshot.film().state_at(open)?;

    let quality = resolve_quality(Some(&quality_name), samples)?.for_frame(scene.frame);
    if let Some(err) = Error::all(quality.check(scene)) {
        return Err(err);
    }

    let allowed_objs = if things.is_empty() {
        None
    } else {
        Some(expand_things(scene, &things)?)
    };

    let scene_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let out_dir = out_dir.unwrap_or_else(|| {
        scene_dir.join("paint").join(format!("{shot_name}_{frame}f"))
    });
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "shot_paint.write_failed",
            format!("cannot create {}: {e}", out_dir.display()),
            "check output directory permissions",
        )
    })?;

    let (clean_scene, stripped) = clean_scene_for_paint(scene);
    let film_post = post_from_scene(scene, &state);
    let clean_post = post_from_scene(&clean_scene, &state);

    let gpu = Device::new(rendom_gpu::DeviceOptions::default()).map_err(|e| {
        Error::new(
            Failure::Engine,
            "gpu.unavailable",
            format!("cannot open Vulkan device: {e}"),
            "run `rendom doctor` to inspect GPU availability",
        )
    })?;

    // 1. Finished film frame (exact grain, bloom, aperture, fog).
    let drawn_film = render_one_frame(&gpu, scene, scene_dir, time, &quality, frame, View::Film, false)?;
    // 2. Clean sharp still (grain=0, bloom=0, aperture=0, shutter=0) + linear HDR + exact ids + depth.
    let drawn_clean = render_one_frame(&gpu, &clean_scene, scene_dir, time, &quality, frame, View::Film, false)?;
    // 3. Light-only view (neutral 0.18 albedo under exact lighting & fog).
    let drawn_light = render_one_frame(&gpu, &clean_scene, scene_dir, time, &quality, frame, View::Light, false)?;
    // 4. Exact unlit surface albedo.
    let drawn_albedo = render_one_frame(&gpu, &clean_scene, scene_dir, time, &quality, frame, View::Film, true)?;
    // 5. Normals view.
    let drawn_normals = render_one_frame(&gpu, &clean_scene, scene_dir, time, &quality, frame, View::Normals, false)?;

    let [w, h] = quality.size;
    let files = SessionFiles::default();
    let film_rgba = image_to_rgba8(&drawn_film.picture);
    let clean_rgba = image_to_rgba8(&drawn_clean.picture);
    let light_rgba = image_to_rgba8(&drawn_light.picture);
    let albedo_rgba = image_to_rgba8(&drawn_albedo.picture);
    let normals_rgba = image_to_rgba8(&drawn_normals.picture);

    let linear_rgb = layer_f32_rgb(&drawn_clean.frame, "color")?;
    let light_rgb = layer_f32_rgb(&drawn_light.frame, "color")?;
    let albedo_rgb = layer_f32_rgb(&drawn_albedo.frame, "color")?;
    let depth_m = layer_depth_f32(&drawn_clean.frame)?;
    let ids = layer_ids(&drawn_clean.frame)?;

    // Compute depth range and 16-bit viewable depth PNG (near bright, far dark, 0 = background).
    let mut near = f32::INFINITY;
    let mut far = 0.0f32;
    for &d in &depth_m {
        if d > 0.0 && d.is_finite() {
            near = near.min(d);
            far = far.max(d);
        }
    }
    if !near.is_finite() {
        near = 0.0;
        far = 1.0;
    }
    let span = (far - near).max(1e-5);
    let depth16: Vec<u16> = depth_m
        .iter()
        .map(|&d| {
            if d <= 0.0 || !d.is_finite() {
                0
            } else {
                let norm = ((d - near) / span).clamp(0.0, 1.0);
                // Near = 65535 (bright), far = 1 (dark) — standard ControlNet depth convention.
                1 + ((1.0 - norm) * 65534.0).round() as u16
            }
        })
        .collect();

    let names_rgba = colorize_ids(&ids);
    let outline = make_outline(&ids, &depth_m, w, h, &state.camera);
    let mask = build_mask(&ids, w, h, box_rect, allowed_objs.as_deref());

    // Summarize visible objects + piece IDs + bboxes.
    let mut counts: BTreeMap<u32, (u64, [u32; 4], BTreeSet<u32>)> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let [obj_id, piece_id] = ids[(y * w + x) as usize];
            if obj_id == 0 {
                continue;
            }
            let entry = counts
                .entry(obj_id)
                .or_insert((0, [u32::MAX, u32::MAX, 0, 0], BTreeSet::new()));
            entry.0 += 1;
            entry.1[0] = entry.1[0].min(x);
            entry.1[1] = entry.1[1].min(y);
            entry.1[2] = entry.1[2].max(x);
            entry.1[3] = entry.1[3].max(y);
            if entry.2.len() < 4096 {
                entry.2.insert(piece_id);
            }
        }
    }

    let mut session_objects = Vec::new();
    for obj in &scene.objects {
        let id = obj.id().0;
        let wb = state
            .objects
            .iter()
            .find(|o| o.name == obj.name)
            .and_then(|o| o.space().ok())
            .unwrap_or(rendom_scene::WorldBox {
                middle: obj.at,
                turn: obj.turn(),
                size: obj.size,
            });
        let (mesh_file, mesh_digest) = match &obj.build {
            Build::Mesh { file, digest, .. } => (Some(file.clone()), Some(digest.to_string())),
            _ => (None, None),
        };
        let (pixel_count, bbox_px, piece_ids) = match counts.get(&id) {
            Some((cnt, bb, pieces)) => (
                *cnt,
                Some([bb[0], bb[1], bb[2] - bb[0] + 1, bb[3] - bb[1] + 1]),
                pieces.iter().copied().collect(),
            ),
            None => (0, None, Vec::new()),
        };
        session_objects.push(SessionObject {
            id,
            name: obj.name.as_str().to_owned(),
            build_kind: build_kind_label(&obj.build).into(),
            mesh_file,
            mesh_digest,
            world_pos: wb.middle,
            world_turn: wb.turn,
            world_size: wb.size,
            pixel_count,
            bbox_px,
            piece_ids,
        });
    }

    write_rgba8_png(&out_dir.join(&files.frame), w, h, &film_rgba)?;
    write_rgba8_png(&out_dir.join(&files.clean), w, h, &clean_rgba)?;
    write_f32_buffer(&out_dir.join(&files.linear), w, h, 3, &linear_rgb, false)?;
    write_rgba8_png(&out_dir.join(&files.light_png), w, h, &light_rgba)?;
    write_f32_buffer(&out_dir.join(&files.light_exr), w, h, 3, &light_rgb, false)?;
    write_rgba8_png(&out_dir.join(&files.albedo_png), w, h, &albedo_rgba)?;
    write_f32_buffer(&out_dir.join(&files.albedo_exr), w, h, 3, &albedo_rgb, false)?;
    write_gray16_png(&out_dir.join(&files.depth_png), w, h, &depth16)?;
    write_f32_buffer(&out_dir.join(&files.depth_exr), w, h, 1, &depth_m, true)?;
    write_rgba8_png(&out_dir.join(&files.normals), w, h, &normals_rgba)?;
    write_rgba8_png(&out_dir.join(&files.names_png), w, h, &names_rgba)?;
    write_ids_buffer(&out_dir.join(&files.ids_bin), &ids)?;
    write_gray8_png(&out_dir.join(&files.outline), w, h, &outline)?;
    write_gray8_png(&out_dir.join(&files.mask), w, h, &mask)?;
    rendom_paint::write_bytes_atomic(
        &out_dir.join(&files.names_json),
        serde_json::to_string_pretty(&names_table_json(&session_objects))
            .unwrap()
            .as_bytes(),
    )?;

    let abs_scene = std::fs::canonicalize(&scene_path).unwrap_or_else(|_| scene_path.clone());
    let abs_time =
        std::fs::canonicalize(&loaded_time.path).unwrap_or_else(|_| loaded_time.path.clone());
    let session = PaintSession {
        schema: SESSION_SCHEMA.into(),
        scene: shown(&abs_scene),
        time: shown(&abs_time),
        scene_rev: read_scene_revision(&scene_path),
        shot: shot_name.clone(),
        frame,
        tick: open.0,
        quality: quality_name.clone(),
        frame_size: [w, h],
        camera: state.camera,
        box_rect,
        things,
        film_post: film_post.into(),
        clean_post: clean_post.into(),
        stripped_for_clean: stripped.clone(),
        depth_range_m: [near, far],
        objects: session_objects.clone(),
        files,
    };
    let manifest_path = session.write(&out_dir)?;
    let mask_pixels = mask.iter().filter(|&&m| m > 0).count();
    let visible_objects: Vec<&str> = session_objects
        .iter()
        .filter(|o| o.pixel_count > 0)
        .map(|o| o.name.as_str())
        .collect();

    Ok((
        json!({
            "session": shown(&out_dir),
            "manifest": shown(&manifest_path),
            "shot": shot_name,
            "frame": frame,
            "quality": quality_name,
            "size": [w, h],
            "mask_pixels": mask_pixels,
            "mask_share": mask_pixels as f64 / f64::from(w * h).max(1.0),
            "visible_objects": visible_objects,
            "stripped_for_clean": stripped,
            "note": "clean.png removes grain, bloom, aperture blur and shutter blur while keeping exact lighting, shadows, fog and tone curve; frame.png is the full film picture.",
        }),
        vec![
            format!("rendom shot paint zero --from {}", shown(&out_dir)),
            format!("rendom shot paint look PAINT.png --from {}", shown(&out_dir)),
        ],
    ))
}

fn run_look(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[1];
    Envelope {
        command: cmd.name(),
        result: exec_look(rest, cmd.usage),
    }
}

fn exec_look(rest: &[String], usage: &str) -> Result<(Value, Vec<String>), Error> {
    let mut paint_path: Option<PathBuf> = None;
    let mut from_dir: Option<PathBuf> = None;
    let mut out_healed: Option<PathBuf> = None;
    let mut opts = LookOptions::default();

    let mut it = rest.iter();
    while let Some(word) = it.next() {
        match word.as_str() {
            "--json" => continue,
            "--from" => {
                let v = it.next().ok_or_else(|| usage_error("--from requires a folder", usage))?;
                from_dir = Some(PathBuf::from(v));
            }
            "--out" => {
                let v = it.next().ok_or_else(|| usage_error("--out requires a path", usage))?;
                out_healed = Some(PathBuf::from(v));
            }
            "--heal-max" => {
                let v = it.next().ok_or_else(|| usage_error("--heal-max requires pixels", usage))?;
                opts.heal_max_px = v.parse::<f32>().map_err(|_| {
                    usage_error(format!("--heal-max \"{v}\" must be a number"), usage)
                })?;
            }
            "--max-shift" => {
                let v = it.next().ok_or_else(|| usage_error("--max-shift requires pixels", usage))?;
                opts.max_shift_px = v.parse::<f32>().map_err(|_| {
                    usage_error(format!("--max-shift \"{v}\" must be a number"), usage)
                })?;
            }
            w if w.starts_with("--") => {
                return Err(usage_error(format!("unknown flag \"{w}\""), usage));
            }
            w => {
                if paint_path.is_some() {
                    return Err(usage_error(format!("unexpected argument \"{w}\""), usage));
                }
                paint_path = Some(PathBuf::from(w));
            }
        }
    }

    let paint_path = paint_path.ok_or_else(|| usage_error("missing PAINT.png argument", usage))?;
    let from_dir = from_dir.unwrap_or_else(|| {
        paint_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    let (session, session_dir) = PaintSession::load(&from_dir)?;
    let healed_path = out_healed.unwrap_or_else(|| session_dir.join("healed.png"));
    let report = inspect_and_heal(&session, &session_dir, &paint_path, Some(&healed_path), &opts)?;

    let mut next = Vec::new();
    if let Some(hp) = &report.healed_path {
        next.push(format!("Use healed image {hp} for projection."));
    } else {
        next.push(format!("Edges aligned (median {:.2} px); ready to project.", report.median_shift_px));
    }
    Ok((serde_json::to_value(&report).unwrap(), next))
}

fn run_zero(rest: &[String]) -> Envelope {
    let cmd = &COMMANDS[2];
    Envelope {
        command: cmd.name(),
        result: exec_zero(rest, cmd.usage),
    }
}

/// Installs a projected UV albedo overlay onto a cloned static mesh for the Commit-1 zero test,
/// keeping untouched texels at each triangle's exact original material albedo.
fn apply_projected_albedo_to_mesh(
    orig: &Mesh,
    projected: &rendom_paint::ProjectedSkin,
) -> Mesh {
    let mut mesh = orig.clone();
    let size = projected.atlas_size as usize;
    let sf = size as f32;
    // Map each UV texel to its triangle's material index so grazing-angle blends keep exact base colour.
    let mut tri_mat = vec![0usize; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(tri_mat.len());
        tri_mat[start..end].fill(part.material as usize);
    }
    let mut texel_mat = vec![usize::MAX; size * size];
    for (ti, &[i0, i1, i2]) in mesh.triangles.iter().enumerate() {
        let a = mesh.corners[i0 as usize].uv;
        let b = mesh.corners[i1 as usize].uv;
        let c = mesh.corners[i2 as usize].uv;
        let cx = ((a[0] + b[0] + c[0]) / 3.0).floor();
        let cy = ((a[1] + b[1] + c[1]) / 3.0).floor();
        let p0 = [(a[0] - cx) * sf, (a[1] - cy) * sf];
        let p1 = [(b[0] - cx) * sf, (b[1] - cy) * sf];
        let p2 = [(c[0] - cx) * sf, (c[1] - cy) * sf];
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if area.abs() < 1e-8 {
            continue;
        }
        let inv_area = 1.0 / area;
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min(sf - 1.0) as usize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min(sf - 1.0) as usize;
        let m = tri_mat[ti];
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p2[0] - px) * (p1[1] - py)) * inv_area;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p0[0] - px) * (p2[1] - py)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    texel_mat[y * size + x] = m;
                }
            }
        }
    }

    let mut base_rgba = vec![255u8; size * size * 4];
    let mut occupied = vec![false; size * size];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            if texel_mat[i] == usize::MAX {
                continue;
            }
            occupied[i] = true;
            let cov = f32::from(projected.albedo_rgba[4 * i + 3]) / 255.0;
            let mat = mesh.materials.get(texel_mat[i]).cloned().unwrap_or_default();
            let orig_pic = mat
                .colour_picture
                .and_then(|p| mesh.pictures.get(p.picture as usize));
            let (br, bg, bb) = if let Some(pic) = orig_pic {
                let u = ((x as f32 + 0.5) / sf).clamp(0.0, 1.0);
                let v = ((y as f32 + 0.5) / sf).clamp(0.0, 1.0);
                let px = ((u * pic.size[0] as f32) as usize).min(pic.size[0] as usize - 1);
                let py = ((v * pic.size[1] as f32) as usize).min(pic.size[1] as usize - 1);
                let pi = (py * pic.size[0] as usize + px) * 4;
                let r = rendom_paint::srgb_to_linear(f32::from(pic.pixels[pi]) / 255.0)
                    * mat.colour[0];
                let g = rendom_paint::srgb_to_linear(f32::from(pic.pixels[pi + 1]) / 255.0)
                    * mat.colour[1];
                let b = rendom_paint::srgb_to_linear(f32::from(pic.pixels[pi + 2]) / 255.0)
                    * mat.colour[2];
                (r, g, b)
            } else {
                (mat.colour[0], mat.colour[1], mat.colour[2])
            };
            let pr = rendom_paint::srgb_to_linear(f32::from(projected.albedo_rgba[4 * i]) / 255.0);
            let pg =
                rendom_paint::srgb_to_linear(f32::from(projected.albedo_rgba[4 * i + 1]) / 255.0);
            let pb =
                rendom_paint::srgb_to_linear(f32::from(projected.albedo_rgba[4 * i + 2]) / 255.0);
            let lr = br * (1.0 - cov) + pr * cov;
            let lg = bg * (1.0 - cov) + pg * cov;
            let lb = bb * (1.0 - cov) + pb * cov;
            base_rgba[4 * i] = (rendom_paint::linear_to_srgb(lr).clamp(0.0, 1.0) * 255.0).round() as u8;
            base_rgba[4 * i + 1] =
                (rendom_paint::linear_to_srgb(lg).clamp(0.0, 1.0) * 255.0).round() as u8;
            base_rgba[4 * i + 2] =
                (rendom_paint::linear_to_srgb(lb).clamp(0.0, 1.0) * 255.0).round() as u8;
            base_rgba[4 * i + 3] = 255;
        }
    }
    // Gutter-dilate occupied texels into empty UV padding so every island (e.g. black pentagons)
    // has its own matching border colour during GPU bilinear/anisotropic mipmap filtering.
    let mut frontier: Vec<usize> = (0..size * size).filter(|&i| occupied[i]).collect();
    for _ in 0..12 {
        let mut next = Vec::new();
        for cur in frontier {
            let x = cur % size;
            let y = cur / size;
            let px = [
                base_rgba[4 * cur],
                base_rgba[4 * cur + 1],
                base_rgba[4 * cur + 2],
                255,
            ];
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && nx < size as isize && ny < size as isize {
                    let j = (ny as usize) * size + (nx as usize);
                    if !occupied[j] {
                        occupied[j] = true;
                        base_rgba[4 * j..4 * j + 4].copy_from_slice(&px);
                        next.push(j);
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    let pic_index = mesh.pictures.len() as u32;
    mesh.pictures.push(Picture {
        name: "zero_projected_albedo.png".into(),
        size: [projected.atlas_size; 2],
        pixels: base_rgba,
    });
    for mat in &mut mesh.materials {
        mat.colour = [1.0, 1.0, 1.0, 1.0];
        mat.colour_picture = Some(Paint {
            picture: pic_index,
            beyond: [Beyond::Hold, Beyond::Hold],
        });
    }
    for c in &mut mesh.corners {
        c.colour = [1.0, 1.0, 1.0, 1.0];
    }
    mesh
}

fn make_amplified_diff(before: &[u8], after: &[u8], gain: u32) -> Vec<u8> {
    let n = before.len() / 4;
    let mut out = vec![255u8; n * 4];
    for i in 0..n {
        for c in 0..3 {
            let d = u32::from(before[4 * i + c].abs_diff(after[4 * i + c])) * gain;
            out[4 * i + c] = d.min(255) as u8;
        }
    }
    out
}

fn exec_zero(rest: &[String], usage: &str) -> Result<(Value, Vec<String>), Error> {
    let mut from_dir: Option<PathBuf> = None;
    let mut quality_override: Option<String> = None;
    let mut samples: Option<u32> = None;
    let mut atlas_size: u32 = 1024;
    let mut test_film = false;
    let mut out_dir: Option<PathBuf> = None;

    let mut it = rest.iter();
    while let Some(word) = it.next() {
        match word.as_str() {
            "--json" => continue,
            "--film" => test_film = true,
            "--from" => {
                let v = it.next().ok_or_else(|| usage_error("--from requires a folder", usage))?;
                from_dir = Some(PathBuf::from(v));
            }
            "--quality" => {
                let v = it.next().ok_or_else(|| usage_error("--quality requires a name", usage))?;
                quality_override = Some(v.clone());
            }
            "--samples" => {
                let v = it.next().ok_or_else(|| usage_error("--samples requires an integer", usage))?;
                samples = Some(v.parse::<u32>().map_err(|_| {
                    usage_error(format!("--samples \"{v}\" must be an integer"), usage)
                })?);
            }
            "--atlas" => {
                let v = it.next().ok_or_else(|| usage_error("--atlas requires pixels", usage))?;
                atlas_size = v.parse::<u32>().map_err(|_| {
                    usage_error(format!("--atlas \"{v}\" must be an integer"), usage)
                })?;
            }
            "--out" => {
                let v = it.next().ok_or_else(|| usage_error("--out requires a folder", usage))?;
                out_dir = Some(PathBuf::from(v));
            }
            w => return Err(usage_error(format!("unknown argument \"{w}\""), usage)),
        }
    }

    let from_dir = from_dir.ok_or_else(|| usage_error("missing required --from DIR", usage))?;
    let (session, session_dir) = PaintSession::load(&from_dir)?;
    let out_dir = out_dir.unwrap_or_else(|| session_dir.join("zero"));
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "shot_paint.write_failed",
            format!("cannot create {}: {e}", out_dir.display()),
            "check permissions",
        )
    })?;

    let scene_path = PathBuf::from(&session.scene);
    let time_path = PathBuf::from(&session.time);
    let loaded_time = load_time(Some(&scene_path), Some(&time_path), usage)?;
    let time = &loaded_time.time;
    let loaded = load::scene(&scene_path, || Ok(time.strikes.clone()))?;
    let scene = &loaded.scene;
    let scene_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let quality_name = quality_override.unwrap_or_else(|| session.quality.clone());
    let quality = resolve_quality(Some(&quality_name), samples)?.for_frame(scene.frame);

    let [w, h] = session.frame_size;
    let n = (w as usize) * (h as usize);
    let (_, _, _, orig_linear) = read_f32_buffer(&session_dir.join(&session.files.linear))?;
    let (_, _, _, light_linear) = read_f32_buffer(&session_dir.join(&session.files.light_exr))?;
    let (_, _, _, albedo_linear) = read_f32_buffer(&session_dir.join(&session.files.albedo_exr))?;
    let (_, _, _, depth_m) = read_f32_buffer(&session_dir.join(&session.files.depth_exr))?;
    let ids = read_ids_buffer(&session_dir.join(&session.files.ids_bin), n)?;
    let (_, _, outline_rgba, _) = read_rgba8_png(&session_dir.join(&session.files.outline))?;
    let outline: Vec<u8> = outline_rgba.chunks_exact(4).map(|p| p[0]).collect();
    let (_, _, mask_rgba, _) = read_rgba8_png(&session_dir.join(&session.files.mask))?;
    let mask: Vec<u8> = mask_rgba.chunks_exact(4).map(|p| p[0]).collect();

    let open = Tick(session.tick);
    let folder = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let snapshot = load::snapshot(scene, time, folder, Some(&scene_path))?;
    let state = snapshot.film().state_at(open)?;
    let gpu = Device::new(rendom_gpu::DeviceOptions::default()).map_err(|e| {
        Error::new(
            Failure::Engine,
            "gpu.unavailable",
            format!("cannot open Vulkan device: {e}"),
            "run `rendom doctor`",
        )
    })?;

    // Helper: run one round-trip with a given input still (`clean.png` or `frame.png`) and target scene (`clean` or `film`).
    let run_roundtrip = |label: &str,
                         still_path: &Path,
                         base_scene: &Scene,
                         post: rendom_shading::Post|
     -> Result<Value, Error> {
        let tile = load_paint_input(still_path, [w, h], Some(&mask))?;
        let mut modified = base_scene.clone();
        let temp_mesh_guard = tempfile::Builder::new()
            .prefix(&format!(".zero_{label}_"))
            .tempdir_in(scene_dir)
            .map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "shot_paint.write_failed",
                    format!("cannot create temp mesh dir in {}: {e}", scene_dir.display()),
                    "check disk space and permissions",
                )
            })?;
        let temp_mesh_dir = temp_mesh_guard.path();
        let temp_rel_prefix = temp_mesh_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(".zero_tmp")
            .to_owned();

        let mut projected_objects = Vec::new();
        for obj in &mut modified.objects {
            let obj_id = obj.id().0;
            let Some(sobj) = session.object_by_id(obj_id) else {
                continue;
            };
            if sobj.pixel_count == 0 {
                continue;
            }
            let mesh_file = match &obj.build {
                Build::Mesh { file, .. } => file.clone(),
                _ => continue,
            };
            let mesh_path = scene_dir.join(&mesh_file);
            let mesh = Mesh::read(&mesh_path)?;
            if !mesh.corners.iter().any(|c| c.uv != [0.0, 0.0]) || mesh.skeleton.is_some() {
                continue;
            }
            let posed = pose_mesh_at(&mesh, obj, &state, open)?;
            let view = ProjectionView {
                session: &session,
                posed: &posed,
                tile: &tile,
                orig_linear: &orig_linear,
                light_linear: &light_linear,
                albedo_linear: &albedo_linear,
                depth_m: &depth_m,
                ids: &ids,
                post,
                target_object_id: obj_id,
            };
            let proj = project_skin_uv(
                &[view],
                &SkinProjectOptions {
                    atlas_size,
                    bare_fill: BareFill::Keep,
                    ..Default::default()
                },
            )?;
            if proj.projected_texels == 0 {
                continue;
            }
            let painted_mesh = apply_projected_albedo_to_mesh(&mesh, &proj);
            let glb_name = format!("{}.glb", obj.name);
            let glb_path = temp_mesh_dir.join(&glb_name);
            rendom_model::write(&glb_path, &painted_mesh)?;
            let glb_bytes = std::fs::read(&glb_path).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "shot_paint.write_failed",
                    format!("cannot read back {}: {e}", glb_path.display()),
                    "check disk space",
                )
            })?;
            if let Build::Mesh { file, digest, .. } = &mut obj.build {
                *digest = Digest::of(&glb_bytes);
                *file = format!("{temp_rel_prefix}/{glb_name}");
            }
            projected_objects.push(json!({
                "object": obj.name.as_str(),
                "projected_texels": proj.projected_texels,
                "occupied_texels": proj.occupied_texels,
                "painted_share": proj.painted_share,
                "shadow_clamped_texels": proj.shadow_clamped_texels,
            }));
        }

        // Render before (from base_scene at requested quality) and after (with projected skin).
        let before_drawn =
            render_one_frame(&gpu, base_scene, scene_dir, time, &quality, session.frame, View::Film, false)?;
        let after_drawn =
            render_one_frame(&gpu, &modified, scene_dir, time, &quality, session.frame, View::Film, false)?;

        let before_rgba = image_to_rgba8(&before_drawn.picture);
        let after_rgba = image_to_rgba8(&after_drawn.picture);
        let diff_rgba = make_amplified_diff(&before_rgba, &after_rgba, 10);

        let before_p = out_dir.join(format!("{label}_before.png"));
        let after_p = out_dir.join(format!("{label}_after.png"));
        let diff_p = out_dir.join(format!("{label}_diff_x10.png"));
        write_rgba8_png(&before_p, quality.size[0], quality.size[1], &before_rgba)?;
        write_rgba8_png(&after_p, quality.size[0], quality.size[1], &after_rgba)?;
        write_rgba8_png(&diff_p, quality.size[0], quality.size[1], &diff_rgba)?;

        let metrics = compare_srgb_with_outline(
            &before_rgba,
            &after_rgba,
            quality.size[0],
            quality.size[1],
            &outline,
        );
        Ok(json!({
            "mode": label,
            "quality": quality_name,
            "projected_objects": projected_objects,
            "metrics": metrics,
            "pass_interior_mean_le_1": metrics.interior_mean_255 <= 1.0,
            "pass_interior_max_le_4": metrics.interior_max_255 <= 4,
            "before": shown(&before_p),
            "after": shown(&after_p),
            "diff_x10": shown(&diff_p),
        }))
    };

    let (clean_scene, _) = clean_scene_for_paint(scene);
    let clean_res = run_roundtrip(
        "clean",
        &session_dir.join(&session.files.clean),
        &clean_scene,
        session.clean_post.to_post(),
    )?;

    let mut data = json!({
        "session": shown(&session_dir),
        "quality": quality_name,
        "atlas_size": atlas_size,
        "clean": clean_res,
    });
    if test_film {
        let film_res = run_roundtrip(
            "film",
            &session_dir.join(&session.files.frame),
            scene,
            session.film_post.to_post(),
        )?;
        data["film"] = film_res;
    }

    Ok((
        data,
        vec![format!("Inspect results in {}", shown(&out_dir))],
    ))
}

fn run_auto(args: &[String]) -> Envelope {
    let cmd = COMMANDS
        .iter()
        .find(|c| c.path == ["shot", "paint", "auto"])
        .expect("shot paint auto registered");
    Envelope {
        command: cmd.name(),
        result: exec_auto(args, cmd.usage),
    }
}

fn exec_auto(args: &[String], usage: &str) -> Result<(Value, Vec<String>), Error> {
    let mut look_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut from_dir: Option<PathBuf> = None;
    let mut tips_dir: Option<PathBuf> = None;
    let mut loose = 0.36f32;
    let mut strokes = 700usize;
    let mut focus_norm: Option<[f32; 2]> = None;
    let mut manner = Manner::Gouache;
    let mut wind_sand = 0usize;
    let mut plan_path: Option<PathBuf> = None;
    let mut plan_map_path: Option<PathBuf> = None;
    let mut seed = 901u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| usage_error("--out needs a path", usage))?,
                ));
            }
            "--from" => {
                i += 1;
                from_dir = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| usage_error("--from needs a directory", usage))?,
                ));
            }
            "--tips" => {
                i += 1;
                tips_dir = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| usage_error("--tips needs a directory", usage))?,
                ));
            }
            "--loose" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--loose needs a number", usage))?;
                loose = s
                    .parse::<f32>()
                    .map_err(|_| usage_error(format!("bad --loose \"{s}\""), usage))?;
            }
            "--strokes" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--strokes needs an integer", usage))?;
                strokes = s
                    .parse::<usize>()
                    .map_err(|_| usage_error(format!("bad --strokes \"{s}\""), usage))?;
            }
            "--focus" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--focus needs X,Y", usage))?;
                let mut sp = s.split(',');
                let fx = sp
                    .next()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .ok_or_else(|| usage_error(format!("bad --focus \"{s}\""), usage))?;
                let fy = sp
                    .next()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .ok_or_else(|| usage_error(format!("bad --focus \"{s}\""), usage))?;
                focus_norm = Some([fx.clamp(0.0, 1.0), fy.clamp(0.0, 1.0)]);
            }
            "--manner" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--manner needs a name", usage))?;
                manner = Manner::parse(s)
                    .ok_or_else(|| usage_error(format!("unknown --manner \"{s}\""), usage))?;
            }
            "--wind-sand" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--wind-sand needs an integer", usage))?;
                wind_sand = s
                    .parse::<usize>()
                    .map_err(|_| usage_error(format!("bad --wind-sand \"{s}\""), usage))?;
            }
            "--plan" => {
                i += 1;
                plan_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| usage_error("--plan needs a path", usage))?,
                ));
            }
            "--plan-map" => {
                i += 1;
                plan_map_path = Some(PathBuf::from(
                    args.get(i).ok_or_else(|| usage_error("--plan-map needs a path", usage))?,
                ));
            }
            "--seed" => {
                i += 1;
                let s = args.get(i).ok_or_else(|| usage_error("--seed needs an integer", usage))?;
                seed = s
                    .parse::<u64>()
                    .map_err(|_| usage_error(format!("bad --seed \"{s}\""), usage))?;
            }
            "--json" => {}
            other if other.starts_with("--") => {
                return Err(usage_error(format!("unknown flag {other}"), usage));
            }
            other => {
                if look_path.is_some() {
                    return Err(usage_error(format!("unexpected extra argument \"{other}\""), usage));
                }
                look_path = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }

    let look_png = look_path.ok_or_else(|| usage_error("pass a LOOK.png frame to overpaint", usage))?;
    let out_png = out_path.ok_or_else(|| usage_error("pass --out OUT.png", usage))?;

    let buf = OverpaintBuffers::load(&look_png, from_dir.as_deref())?;
    let cfg = OverpaintConfig::from_knobs(manner, strokes, loose, focus_norm, wind_sand, seed);
    let plan = plan_overpaint_by_error(&buf, &cfg);

    if let Some(parent) = out_png.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "shot_paint.mkdir",
                    format!("cannot create {}: {e}", shown(parent)),
                    "check output path permissions",
                )
            })?;
        }
    }

    let over_rgba = render_overpaint_material(&buf, &plan, tips_dir.as_deref(), seed);
    write_rgba_png(&out_png, buf.width, buf.height, &over_rgba)?;

    if let Some(ref p) = plan_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let text = serde_json::to_string(&plan.shared).map_err(|e| {
            Error::new(
                Failure::Engine,
                "shot_paint.plan_json",
                format!("failed to serialize stroke plan: {e}"),
                "report this engine bug",
            )
        })?;
        std::fs::write(p, text).map_err(|e| {
            Error::new(
                Failure::Engine,
                "shot_paint.plan_write",
                format!("cannot write {}: {e}", shown(p)),
                "check disk space",
            )
        })?;
    }

    if let Some(ref mp) = plan_map_path {
        if let Some(parent) = mp.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let map_rgba = render_overpaint_plan_map(&buf, &plan);
        write_rgba_png(mp, buf.width, buf.height, &map_rgba)?;
    }

    let data = json!({
        "look": shown(&look_png),
        "out": shown(&out_png),
        "plan": plan_path.as_ref().map(|p| shown(p)),
        "plan_map": plan_map_path.as_ref().map(|p| shown(p)),
        "size": [buf.width, buf.height],
        "manner": manner.name(),
        "loose": loose,
        "seed": seed,
        "strokes": plan.stats.total,
        "by_round": plan.stats.by_round,
        "accents": plan.stats.accents,
        "error_before": plan.stats.mean_error_before,
        "error_after": plan.stats.mean_error_after,
    });

    Ok((
        data,
        vec![format!(
            "Overpainted {} strokes -> {}",
            plan.stats.total,
            shown(&out_png)
        )],
    ))
}

fn run_put(rest: &[String]) -> Envelope {
    let cmd = COMMANDS
        .iter()
        .find(|c| c.path == ["shot", "paint", "put"])
        .expect("shot paint put registered");
    Envelope {
        command: cmd.name(),
        result: exec_put(rest, cmd.usage),
    }
}

fn scene_file_stem(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("painted");
    let stripped = name
        .strip_suffix(".scene.json")
        .or_else(|| name.strip_suffix(".json"))
        .unwrap_or(name);
    if stripped.is_empty() {
        "painted".into()
    } else {
        stripped.to_owned()
    }
}

fn painted_focus_box(
    mesh: &Mesh,
    posed: &rendom_paint::project::PosedMesh,
    session: &PaintSession,
    tile: &rendom_paint::PaintTile,
    depth_m: &[f32],
    ids: &[[u32; 2]],
    obj_id: u32,
) -> Option<rendom_model::FocusBox> {
    let [fw, fh] = session.frame_size;
    let aspect = fw as f32 / fh.max(1) as f32;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut hits = 0usize;

    let mut check_point = |wp: [f32; 3], lp: [f32; 3]| {
        let Some(([sx, sy], z)) = session.camera.screen(wp, aspect) else {
            return;
        };
        let fx = sx * fw as f32 - 0.5;
        let fy = sy * fh as f32 - 0.5;
        if fx < 0.0 || fy < 0.0 || fx > (fw - 1) as f32 || fy > (fh - 1) as f32 {
            return;
        }
        let ix = fx.round().clamp(0.0, (fw - 1) as f32) as usize;
        let iy = fy.round().clamp(0.0, (fh - 1) as f32) as usize;
        let pidx = iy * (fw as usize) + ix;
        if ids[pidx][0] != obj_id || tile.cover[pidx] <= 0.01 {
            return;
        }
        let z_buf = depth_m[pidx];
        if z_buf <= 0.0 {
            return;
        }
        let px_m = session.camera.pixel_size(z, fh);
        let z_tol = (6.0 * px_m).max(0.05);
        if (z - z_buf).abs() <= z_tol {
            for k in 0..3 {
                lo[k] = lo[k].min(lp[k]);
                hi[k] = hi[k].max(lp[k]);
            }
            hits += 1;
        }
    };

    for &[i0, i1, i2] in &mesh.triangles {
        let idx = [i0 as usize, i1 as usize, i2 as usize];
        let wp_c = [
            (posed.positions[idx[0]][0] + posed.positions[idx[1]][0] + posed.positions[idx[2]][0]) / 3.0,
            (posed.positions[idx[0]][1] + posed.positions[idx[1]][1] + posed.positions[idx[2]][1]) / 3.0,
            (posed.positions[idx[0]][2] + posed.positions[idx[1]][2] + posed.positions[idx[2]][2]) / 3.0,
        ];
        let lp_c = [
            (mesh.corners[idx[0]].place[0] + mesh.corners[idx[1]].place[0] + mesh.corners[idx[2]].place[0]) / 3.0,
            (mesh.corners[idx[0]].place[1] + mesh.corners[idx[1]].place[1] + mesh.corners[idx[2]].place[1]) / 3.0,
            (mesh.corners[idx[0]].place[2] + mesh.corners[idx[1]].place[2] + mesh.corners[idx[2]].place[2]) / 3.0,
        ];
        check_point(wp_c, lp_c);
        for &v in &idx {
            check_point(posed.positions[v], mesh.corners[v].place);
        }
    }

    if hits == 0 {
        return None;
    }
    let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let pad = span.into_iter().fold(0.0f32, f32::max).max(0.05) * 0.08;
    Some(rendom_model::FocusBox {
        bounds_m: [lo.map(|v| v - pad), hi.map(|v| v + pad)],
        weight: 2.5,
    })
}

fn exec_put(rest: &[String], usage: &str) -> Result<(Value, Vec<String>), Error> {
    let started = std::time::Instant::now();
    let mut paint_path: Option<PathBuf> = None;
    let mut from_dir: Option<PathBuf> = None;
    let mut out_scene: Option<PathBuf> = None;
    let mut things: Vec<String> = Vec::new();
    let mut atlas_size: u32 = 1024;

    let mut it = rest.iter();
    while let Some(word) = it.next() {
        match word.as_str() {
            "--json" => continue,
            "--from" => {
                let v = it.next().ok_or_else(|| usage_error("--from requires a folder", usage))?;
                from_dir = Some(PathBuf::from(v));
            }
            "--out-scene" => {
                let v = it.next().ok_or_else(|| usage_error("--out-scene requires a file path", usage))?;
                out_scene = Some(PathBuf::from(v));
            }
            "--thing" => {
                let v = it.next().ok_or_else(|| usage_error("--thing requires an object or group name", usage))?;
                things.push(v.clone());
            }
            "--atlas" => {
                let v = it.next().ok_or_else(|| usage_error("--atlas requires pixels", usage))?;
                atlas_size = v.parse::<u32>().map_err(|_| {
                    usage_error(format!("--atlas \"{v}\" must be an integer"), usage)
                })?;
                if !(64..=4096).contains(&atlas_size) {
                    return Err(usage_error("--atlas must be between 64 and 4096", usage));
                }
            }
            w if w.starts_with("--") => {
                return Err(usage_error(format!("unknown flag \"{w}\""), usage));
            }
            w => {
                if paint_path.is_some() {
                    return Err(usage_error(format!("unexpected positional argument \"{w}\""), usage));
                }
                paint_path = Some(PathBuf::from(w));
            }
        }
    }

    let paint_path = paint_path.ok_or_else(|| usage_error("missing required PAINT.png argument", usage))?;
    let from_dir = from_dir.ok_or_else(|| usage_error("missing required --from DIR", usage))?;
    let out_scene = out_scene.ok_or_else(|| usage_error("missing required --out-scene NEW.scene.json", usage))?;

    let (session, session_dir) = PaintSession::load(&from_dir)?;
    let scene_path = PathBuf::from(&session.scene);
    let time_path = PathBuf::from(&session.time);

    let abs_source = std::fs::canonicalize(&scene_path).unwrap_or_else(|_| scene_path.clone());
    let out_parent = out_scene
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(out_parent).map_err(|e| {
        Error::new(
            Failure::Engine,
            "shot_paint.write_failed",
            format!("cannot create {}: {e}", out_parent.display()),
            "check output directory permissions",
        )
    })?;
    let abs_out_parent = std::fs::canonicalize(out_parent).unwrap_or_else(|_| out_parent.to_path_buf());
    let abs_out = abs_out_parent.join(out_scene.file_name().unwrap_or_default());
    if abs_out == abs_source {
        return Err(Error::new(
            Failure::Refused,
            "shot_paint.same_scene",
            "refusing to overwrite the source scene; --out-scene must be a new file",
            "pass a different --out-scene path beside the source scene",
        ));
    }

    let loaded_time = load_time(Some(&scene_path), Some(&time_path), usage)?;
    let time = &loaded_time.time;
    let loaded = load::scene(&scene_path, || Ok(time.strikes.clone()))?;
    let scene = &loaded.scene;
    let scene_dir = scene_path.parent().unwrap_or_else(|| Path::new("."));

    let [w, h] = session.frame_size;
    let n = (w as usize) * (h as usize);
    let (_, _, _, orig_linear) = read_f32_buffer(&session_dir.join(&session.files.linear))?;
    let (_, _, _, light_linear) = read_f32_buffer(&session_dir.join(&session.files.light_exr))?;
    let (_, _, _, albedo_linear) = read_f32_buffer(&session_dir.join(&session.files.albedo_exr))?;
    let (_, _, _, depth_m) = read_f32_buffer(&session_dir.join(&session.files.depth_exr))?;
    let ids = read_ids_buffer(&session_dir.join(&session.files.ids_bin), n)?;
    let (_, _, mask_rgba, _) = read_rgba8_png(&session_dir.join(&session.files.mask))?;
    let mask: Vec<u8> = mask_rgba.chunks_exact(4).map(|p| p[0]).collect();

    let is_styled_scene = scene.film.picture.is_some();
    let (tile, diff_stats) = load_paint_diff_input(
        &paint_path,
        [w, h],
        &session_dir.join(&session.files.clean),
        Some(&session_dir.join(&session.files.frame)),
        Some(&mask),
        is_styled_scene,
    )?;

    if diff_stats.painted_pixels == 0 {
        return Err(Error::new(
            Failure::Refused,
            "shot_paint.nothing_painted",
            format!(
                "no pixels in {} differed from captured {} inside the editable mask",
                shown(&paint_path),
                diff_stats.reference
            ),
            "paint visible strokes over clean.png or frame.png and retry",
        ));
    }

    // Count painted pixels per object ID.
    let mut painted_px_by_obj: BTreeMap<u32, usize> = BTreeMap::new();
    for i in 0..n {
        if tile.cover[i] > 1e-4 {
            let oid = ids[i][0];
            if oid != 0 {
                *painted_px_by_obj.entry(oid).or_default() += 1;
            }
        }
    }

    let explicit_things = !things.is_empty();
    let target_ids: Vec<u32> = if explicit_things {
        expand_things(scene, &things)?
    } else {
        painted_px_by_obj.keys().copied().collect()
    };

    let open = Tick(session.tick);
    let folder = scene_path.parent().unwrap_or_else(|| Path::new("."));
    let snapshot = load::snapshot(scene, time, folder, Some(&scene_path))?;
    let state = snapshot.film().state_at(open)?;
    let post = if diff_stats.reference == "frame.png" {
        session.film_post.to_post()
    } else {
        session.clean_post.to_post()
    };

    // Parse raw source scene JSON so every untouched field, track, and asset stays intact.
    let raw_text = std::fs::read_to_string(&scene_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "shot_paint.missing_scene",
            format!("cannot read {}: {e}", shown(&scene_path)),
            "check the scene path recorded in paint.json",
        )
    })?;
    let mut out_val: Value = serde_json::from_str(raw_text.trim_start_matches('\u{feff}')).map_err(|e| {
        Error::new(
            Failure::Refused,
            "shot_paint.bad_scene",
            format!("invalid source scene JSON: {e}"),
            "fix the source scene JSON",
        )
    })?;

    let stem = scene_file_stem(&out_scene);
    let paint_folder_name = format!("{stem}_paint");
    let paint_dir = out_parent.join(&paint_folder_name);

    let mut painted_objects = Vec::new();
    let mut skipped = Vec::new();
    let mut updated_builds: BTreeMap<String, (String, String, bool)> = BTreeMap::new();

    for obj_id in target_ids {
        let Some(obj) = scene.objects.iter().find(|o| o.id().0 == obj_id) else {
            continue;
        };
        let obj_name = obj.name.as_str();
        let hit_px = painted_px_by_obj.get(&obj_id).copied().unwrap_or(0);

        let mesh_file = match &obj.build {
            Build::Mesh { file, .. } => file.clone(),
            Build::Copies { .. } => {
                let msg = format!(
                    "\"{obj_name}\" uses copies, which share one model and cannot hold a unique paint map yet"
                );
                if explicit_things {
                    return Err(Error::new(
                        Failure::Refused,
                        "shot_paint.unsupported_build",
                        msg,
                        "choose a static mesh object with --thing, or bake the copies to a static mesh first",
                    ));
                }
                if hit_px > 0 {
                    skipped.push(json!({
                        "object": obj_name,
                        "build_kind": "copies",
                        "painted_pixels": hit_px,
                        "reason": msg,
                    }));
                }
                continue;
            }
            other => {
                let kind = build_kind_label(other);
                let msg = format!(
                    "\"{obj_name}\" is a {kind} build, not a mesh, and cannot carry a UV paint map"
                );
                if explicit_things {
                    return Err(Error::new(
                        Failure::Refused,
                        "shot_paint.unsupported_build",
                        msg,
                        "bake the form to a static mesh or choose a mesh object with --thing",
                    ));
                }
                if hit_px > 0 {
                    skipped.push(json!({
                        "object": obj_name,
                        "build_kind": kind,
                        "painted_pixels": hit_px,
                        "reason": msg,
                    }));
                }
                continue;
            }
        };

        if hit_px == 0 {
            if explicit_things {
                skipped.push(json!({
                    "object": obj_name,
                    "build_kind": "mesh",
                    "reason": "no painted pixels landed on this object in the captured frame",
                }));
            }
            continue;
        }

        let mesh_path = scene_dir.join(&mesh_file);
        let orig_mesh = Mesh::read(&mesh_path)?;
        if !orig_mesh.moments.is_empty() {
            let msg = format!(
                "\"{obj_name}\" is a multi-frame baked mesh sequence and is not supported by shot paint put yet"
            );
            if explicit_things {
                return Err(Error::new(
                    Failure::Refused,
                    "shot_paint.unsupported_build",
                    msg,
                    "paint a static mesh object instead",
                ));
            }
            skipped.push(json!({
                "object": obj_name,
                "build_kind": "mesh_sequence",
                "painted_pixels": hit_px,
                "reason": msg,
            }));
            continue;
        }

        let is_skinned = orig_mesh.skeleton.is_some();
        let has_uv = orig_mesh.corners.iter().any(|c| c.uv != [0.0, 0.0]);
        if is_skinned && !has_uv {
            let msg = format!(
                "skinned mesh \"{obj_name}\" has no UV coordinates and cannot be auto-unwrapped without changing skinning"
            );
            if explicit_things {
                return Err(Error::new(
                    Failure::Refused,
                    "shot_paint.unsupported_build",
                    msg,
                    "unwrap UVs on the rigged model first, or paint a static mesh",
                ));
            }
            skipped.push(json!({
                "object": obj_name,
                "build_kind": "skinned_mesh",
                "painted_pixels": hit_px,
                "reason": msg,
            }));
            continue;
        }

        let needs_unwrap = if !has_uv {
            true
        } else if !is_skinned && orig_mesh.pictures.is_empty() {
            let audit = rendom_model::check(&orig_mesh, atlas_size.min(512));
            audit.uv_faces < audit.triangles || audit.uv_overlap_pairs > 0
        } else {
            false
        };

        let (mut work_mesh, auto_unwrapped) = if needs_unwrap {
            let posed_for_focus = pose_mesh_at(&orig_mesh, obj, &state, open)?;
            let focus = painted_focus_box(
                &orig_mesh,
                &posed_for_focus,
                &session,
                &tile,
                &depth_m,
                &ids,
                obj_id,
            );
            let weights = rendom_model::UnwrapWeights {
                focus: focus.into_iter().collect(),
                downweight_underside: false,
            };
            let padding = (atlas_size / 256).clamp(2, 8);
            let (unwrapped, _) =
                rendom_model::unwrap_in_memory(&orig_mesh, atlas_size, padding, &weights)?;
            (unwrapped, true)
        } else {
            (orig_mesh, false)
        };

        // If the object has a `material.plain` scene look override, bake its plain colour/roughness
        // into the painted copy's materials so switching it to `material.mesh` preserves its exact base look.
        let mut clear_look_override = false;
        if !is_skinned
            && obj.look.as_str() != rendom_scene::OWN_COLOURS
            && let Some(look_def) = scene.looks.get(&obj.look)
            && look_def.kind.as_str() == "material.plain"
        {
            let col = look_def
                .values
                .get(&rendom_core::Name::new("colour").unwrap())
                .filter(|v| v.len() >= 3)
                .map(|v| [v[0], v[1], v[2], 1.0]);
            let rough = look_def
                .values
                .get(&rendom_core::Name::new("roughness").unwrap())
                .and_then(|v| v.first().copied());
            let metal = look_def
                .values
                .get(&rendom_core::Name::new("metal").unwrap())
                .and_then(|v| v.first().copied());
            let glow = look_def
                .values
                .get(&rendom_core::Name::new("glow").unwrap())
                .filter(|v| v.len() >= 3)
                .map(|v| [v[0], v[1], v[2]]);
            for mat in &mut work_mesh.materials {
                if let Some(c) = col {
                    mat.colour = c;
                }
                if let Some(r) = rough {
                    mat.rough = r;
                }
                if let Some(m) = metal {
                    mat.metal = m;
                }
                if let Some(g) = glow {
                    mat.glow = g;
                }
            }
            clear_look_override = true;
        }

        let posed = pose_mesh_at(&work_mesh, obj, &state, open)?;
        let view = ProjectionView {
            session: &session,
            posed: &posed,
            tile: &tile,
            orig_linear: &orig_linear,
            light_linear: &light_linear,
            albedo_linear: &albedo_linear,
            depth_m: &depth_m,
            ids: &ids,
            post,
            target_object_id: obj_id,
        };
        let proj = project_skin_uv(
            &[view],
            &SkinProjectOptions {
                atlas_size,
                gutter_px: 8,
                min_facing: 0.24,
                full_facing: 0.46,
                depth_tol_pixels: 3.0,
                bare_fill: BareFill::Keep,
                ..Default::default()
            },
        )?;
        if proj.projected_texels == 0 {
            skipped.push(json!({
                "object": obj_name,
                "build_kind": if is_skinned { "skinned_mesh" } else { "mesh" },
                "painted_pixels": hit_px,
                "reason": "painted pixels fell only on grazing or occluded faces",
            }));
            continue;
        }

        std::fs::create_dir_all(&paint_dir).map_err(|e| {
            Error::new(
                Failure::Engine,
                "shot_paint.write_failed",
                format!("cannot create {}: {e}", paint_dir.display()),
                "check disk space and permissions",
            )
        })?;

        let paint_png_name = format!("{obj_name}_paint.png");
        let paint_png_path = paint_dir.join(&paint_png_name);
        let paint_png_bytes = encode_rgba8_png(atlas_size, atlas_size, &proj.albedo_rgba)?;
        rendom_paint::write_bytes_atomic(&paint_png_path, &paint_png_bytes)?;

        let glb_name = format!("{obj_name}.glb");
        let glb_path = paint_dir.join(&glb_name);
        let src_is_glb = mesh_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("glb"));

        // Track which materials actually have UV triangles so non-UV sub-parts on skinned meshes stay clean.
        let mut mat_has_uv = vec![false; work_mesh.materials.len().max(1)];
        for part in &work_mesh.parts {
            let start = part.first as usize;
            let end = (start + part.count as usize).min(work_mesh.triangles.len());
            let has_part_uv = work_mesh.triangles[start..end].iter().any(|&[a, b, c]| {
                work_mesh.corners[a as usize].uv != [0.0, 0.0]
                    || work_mesh.corners[b as usize].uv != [0.0, 0.0]
                    || work_mesh.corners[c as usize].uv != [0.0, 0.0]
            });
            if has_part_uv && (part.material as usize) < mat_has_uv.len() {
                mat_has_uv[part.material as usize] = true;
            }
        }

        let glb_bytes = if !auto_unwrapped && !clear_look_override && src_is_glb {
            let src_bytes = std::fs::read(&mesh_path).map_err(|e| {
                Error::new(
                    Failure::NotFound,
                    "shot_paint.missing_mesh",
                    format!("cannot read {}: {e}", shown(&mesh_path)),
                    "check that the source mesh file exists",
                )
            })?;
            let patched = rendom_model::append_paint_to_glb(
                &src_bytes,
                &paint_png_bytes,
                &paint_png_name,
                Some(&mat_has_uv),
            )?;
            rendom_paint::write_bytes_atomic(&glb_path, &patched)?;
            patched
        } else {
            let pic_idx = work_mesh.pictures.len() as u32;
            work_mesh.pictures.push(Picture {
                name: paint_png_name.clone(),
                size: [atlas_size; 2],
                pixels: proj.albedo_rgba.clone(),
            });
            for (mi, mat) in work_mesh.materials.iter_mut().enumerate() {
                if auto_unwrapped || mat_has_uv.get(mi).copied().unwrap_or(true) {
                    mat.paint_picture = Some(Paint {
                        picture: pic_idx,
                        beyond: [Beyond::Hold, Beyond::Hold],
                    });
                }
            }
            rendom_model::write(&glb_path, &work_mesh)?;
            std::fs::read(&glb_path).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "shot_paint.write_failed",
                    format!("cannot read back {}: {e}", shown(&glb_path)),
                    "check disk space",
                )
            })?
        };

        let digest_str = Digest::of(&glb_bytes).to_string();
        let rel_glb = format!("{paint_folder_name}/{glb_name}");
        let rel_png = format!("{paint_folder_name}/{paint_png_name}");
        updated_builds.insert(
            obj_name.to_owned(),
            (rel_glb.clone(), digest_str.clone(), clear_look_override),
        );
        painted_objects.push(json!({
            "object": obj_name,
            "mesh": rel_glb,
            "paint_map": rel_png,
            "digest": digest_str,
            "atlas_size": atlas_size,
            "auto_unwrapped": auto_unwrapped,
            "skinned": is_skinned,
            "painted_pixels": hit_px,
            "projected_texels": proj.projected_texels,
            "occupied_texels": proj.occupied_texels,
            "painted_share": proj.painted_share,
            "bare_share": proj.bare_share,
        }));
    }

    if painted_objects.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "shot_paint.nothing_painted",
            "no paint landed on any supported mesh surface",
            "ensure painted pixels cover front-facing static meshes (or UV-mapped rigs) inside the session mask",
        ));
    }

    if let Some(arr) = out_val.get_mut("objects").and_then(Value::as_array_mut) {
        for item in arr.iter_mut() {
            let Some(name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            if let Some((rel_glb, digest_str, clear_look)) = updated_builds.get(name) {
                if let Some(build) = item.get_mut("build").and_then(Value::as_object_mut) {
                    build.insert("file".into(), json!(rel_glb));
                    build.insert("digest".into(), json!(digest_str));
                }
                if *clear_look && let Some(obj_map) = item.as_object_mut() {
                    obj_map.remove("look");
                    obj_map.remove("material");
                }
            }
        }
    }

    let out_bytes = serde_json::to_vec_pretty(&out_val).map_err(|e| {
        Error::new(
            Failure::Engine,
            "shot_paint.write_failed",
            format!("failed to serialize output scene JSON: {e}"),
            "report this engine bug",
        )
    })?;
    rendom_paint::write_bytes_atomic(&out_scene, &out_bytes)?;

    let elapsed_s = started.elapsed().as_secs_f64();
    let abs_scene_dir = std::fs::canonicalize(scene_dir).unwrap_or_else(|_| scene_dir.to_path_buf());
    let mut warnings = Vec::new();
    if abs_out_parent != abs_scene_dir {
        warnings.push(
            "out-scene is in a different folder than the source scene; unmodified relative paths in the scene resolve relative to out-scene's folder",
        );
    }

    Ok((
        json!({
            "out_scene": shown(&out_scene),
            "source_scene": shown(&scene_path),
            "source_untouched": true,
            "paint_dir": shown(&paint_dir),
            "atlas_size": atlas_size,
            "styled_scene": is_styled_scene,
            "reference_frame": diff_stats.reference,
            "changed_pixels": diff_stats.changed_pixels,
            "painted_pixels": diff_stats.painted_pixels,
            "painted_objects": painted_objects,
            "skipped": skipped,
            "warnings": warnings,
            "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        }),
        vec![format!(
            "rendom frame --scene {} --at {}f --quality fast",
            shown(&out_scene),
            session.frame
        )],
    ))
}
