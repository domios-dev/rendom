//! `rendom scene faster`: find, apply, prove, and undo scene speed-ups without changing the picture.
//!
//! 1. LOOK: inspects every object, mesh, texture, live field, lamp, and moving moment along the
//!    whole camera path, ranking costs in ms and MB worst-first (<= 5 lines).
//! 2. DO: applies each speed-up step on its own working copy, alternating old and new on the GPU.
//! 3. PROVE: compares frames along the camera path before and after; any step that changes the
//!    picture visibly is taken back and named with what it would have gained. Writes a proof sheet
//!    with amplified difference and 1:1 worst-spot crop.
//! 4. UNDO: writes a new scene file beside the source by default (source untouched), or commits one
//!    atomic revision with `--in-place --by NAME` that reverts cleanly via `rendom scene undo`.

use crate::commands::draw::{film_time, open_gpu, resolve_quality};
use crate::commands::form::scene_bake::{SceneBakeOptions, run_scene_bake, worker_cores};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, of_store, quoted, tidy};
use crate::commands::{log, of_output, shown, total_frames};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::attribute::{Column, Table};
use rendom_core::math::{Turn, Vec3, add, dot, scale, sub};
use rendom_core::{Digest, Envelope, Error, Failure, FilmTime, Name, Strikes, Tick};
use rendom_form::View;
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_mesh::{Bytes, Mesh};
use rendom_model::{auto_light, write as write_model_glb};
use rendom_output::{PngCompression, PngWriteOptions, encode_png_to_writer, read_png};
use rendom_render::{Drawn, Film, Quality, Renderer, Way};
use rendom_scene::{Build, Object, Scene, TableFile, TableMaker, state_at, turn_from_angles};
use rendom_sheet::canvas::{Canvas, Rgb, image_to_srgb_rgb8_bytes, resize_rgb8};
use rendom_sheet::font::{draw_text, draw_text_pill};
use rendom_sheet::write_sheet_png;
use rendom_store::{MutateOptions, NoopHook, SceneOp, SceneStore};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Answer = Result<(Value, Vec<String>), Error>;

/// Alternating old/new timing turns per frame (after warm-up).
const TIMING_TURNS: usize = 3;
/// Patch side at 1080p width for visible-change detection (ignores 1 px AA jitter, catches any real shift).
const PATCH_AT_1080: usize = 16;
/// Worst patch mean difference (out of 255) above which a deterministic Fast step is considered visible.
const VISIBLE_PATCH_FAST: f32 = 2.2;
/// Whole-image RMS difference (out of 255) above which a deterministic Fast step is considered visible.
const VISIBLE_RMS_FAST: f32 = 1.25;
/// Worst patch mean difference (out of 255) for stochastic Look/Final (above noise floor).
const VISIBLE_PATCH_FULL: f32 = 3.0;
/// Minimum equal objects before turning them into instanced copies (matches docs/measurements.md #12).
const MIN_COPY_GROUP: usize = 3;

pub const COMMAND: Command = Command {
    path: &["scene", "faster"],
    topic: "speed",
    summary: "Find, apply, prove and undo speed-ups for a scene without changing the picture.",
    usage: "rendom scene faster [--for 4k|1080p|WxH] [--budget TIME] [--quality NAME] [--dry-run] [--take STEPS] [--out FILE] [--in-place] [--by NAME] [--undo] [--proof DIR] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "--for",
            value: "SIZE",
            required: false,
            unit: "4k, 1080p, 720p, or WIDTHxHEIGHT",
            default: "the scene's frame",
            about: "Target picture size used to judge triangle density, texture size, and bake cells.",
        },
        Arg {
            name: "--budget",
            value: "TIME",
            required: false,
            unit: "16ms, 33ms, or 0.5s",
            default: "none",
            about: "Stop taking further steps once GPU frame time fits within TIME.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "fast, draft, look, or final",
            default: "fast",
            about: "Quality used to time and prove each step.",
        },
        Arg {
            name: "--dry-run",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "LOOK only: rank costs in ms and MB and print the plan without writing or drawing.",
        },
        Arg {
            name: "--take",
            value: "STEPS",
            required: false,
            unit: "1,3 or step kinds",
            default: "all planned steps",
            about: "Only attempt the listed 1-based step numbers or step kinds.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.scene.json)",
            default: "<stem>.faster.scene.json beside source",
            about: "Where to write the faster scene (leaves the source untouched).",
        },
        Arg {
            name: "--in-place",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Commit the proven result as one atomic revision in the scene file (requires --by; revert with rendom scene undo).",
        },
        Arg {
            name: "--by",
            value: "NAME",
            required: false,
            unit: "your own short name",
            default: "none (required with --in-place)",
            about: "Author name for --in-place revision or --undo.",
        },
        Arg {
            name: "--undo",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Undo the last in-place faster revision (with --by) or remove the beside-source faster file.",
        },
        Arg {
            name: "--proof",
            value: "DIR",
            required: false,
            unit: "folder",
            default: "faster_proof beside source",
            about: "Directory for the before/after difference sheet with 1:1 worst-spot crop.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom scene faster --dry-run",
        needs_gpu: false,
        expect: "data.look.lines (<=5 lines), data.plan (numbered steps), and without --dry-run: data.summary, data.before, data.after, data.done, data.reverted, data.needs_person, data.scene, data.proof, and data.undo.",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "Scene file not found.",
        },
        ErrorDoc {
            code: "scene.invalid_json",
            failure: Failure::Refused,
            when: "Scene JSON cannot be parsed.",
        },
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Invalid --for, --budget, or --take flag.",
        },
        ErrorDoc {
            code: "cli.no_name",
            failure: Failure::Usage,
            when: "--in-place or revision --undo given without --by NAME.",
        },
        ErrorDoc {
            code: "faster.nothing_to_undo",
            failure: Failure::NotFound,
            when: "Beside-source faster file does not exist when running --undo.",
        },
    ],
    next: "Inspect data.proof and run rendom frame --scene <data.scene> --at 0f.",
    needs_gpu: true,
    run: Action::Json(run_cmd),
};

fn run_cmd(rest: &[String]) -> Envelope {
    match Words::read(&COMMAND, rest) {
        Ok(words) => words.envelope(COMMAND.name(), answer(&words)),
        Err(error) => Envelope {
            command: COMMAND.name(),
            result: Err(error),
        },
    }
}

/// One speed-up step planned by LOOK and executed/verified by DO + PROVE.
#[derive(Debug, Clone)]
struct PlannedStep {
    index: usize,
    kind: StepKind,
    title: String,
    est_ms: f64,
    est_mb: f64,
    detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StepKind {
    BakeFields {
        names: Vec<String>,
    },
    EqualToCopies {
        groups: Vec<CopyGroup>,
    },
    CullUnseen {
        names: Vec<String>,
    },
    LightVersions {
        mesh_targets: Vec<MeshLightTarget>,
        copy_targets: Vec<CopyLodTarget>,
    },
    ResizeTextures {
        mesh_targets: Vec<MeshTexTarget>,
        look_targets: Vec<LookTexTarget>,
    },
    PruneLamps {
        names: Vec<String>,
    },
    DedupMoments {
        targets: Vec<MomentDedupTarget>,
    },
    SpeedAuto,
}

impl StepKind {
    fn slug(&self) -> &'static str {
        match self {
            Self::BakeFields { .. } => "bake_fields",
            Self::EqualToCopies { .. } => "equal_to_copies",
            Self::CullUnseen { .. } => "cull_unseen",
            Self::LightVersions { .. } => "light_versions",
            Self::ResizeTextures { .. } => "resize_textures",
            Self::PruneLamps { .. } => "prune_lamps",
            Self::DedupMoments { .. } => "dedup_moments",
            Self::SpeedAuto => "speed_auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CopyGroup {
    signature: String,
    model_name: String,
    copies_name: String,
    members: Vec<String>,
    base_size_mm: [i64; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MeshLightTarget {
    file: String,
    digest: String,
    objects: Vec<String>,
    triangles: usize,
    target_triangles: usize,
    max_error_um: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CopyLodTarget {
    copies_object: String,
    model_name: String,
    file: String,
    far_count: usize,
    near_count: usize,
    far_error_um: u32,
    split_dist_mm: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MeshTexTarget {
    file: String,
    digest: String,
    objects: Vec<String>,
    max_src_dim: u32,
    target_dim: u32,
    est_save_mb_x10: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LookTexTarget {
    look: String,
    source: String,
    src_dim: u32,
    target_dim: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MomentDedupTarget {
    file: String,
    digest: String,
    objects: Vec<String>,
    moments_before: usize,
    moments_after: usize,
    tol_um: u32,
}

/// Complete static + camera-path analysis produced by LOOK.
struct LookReport {
    lines: Vec<String>,
    findings: Vec<Value>,
    plan: Vec<PlannedStep>,
    needs_person: Vec<String>,
    asset_mb: f64,
    total_triangles: usize,
    field_count: usize,
    hidden_count: usize,
}

/// Measured difference between two rendered images.
#[derive(Debug, Clone)]
struct FrameDiff {
    frame: u32,
    rms_255: f32,
    mean_abs_255: f32,
    worst_patch_255: f32,
    max_pixel_255: f32,
    peak_xy: [u32; 2],
    peak_pct: [f32; 2],
    visible: bool,
}

/// Rendered frame snapshot kept for baseline / proof sheet generation.
struct FrameSnap {
    frame: u32,
    size: [u32; 2],
    srgb_u8: Vec<u8>,
}

impl FrameSnap {
    fn from_drawn(frame: u32, drawn: &Drawn) -> Result<Self, Error> {
        let (w, h, srgb_u8) = image_to_srgb_rgb8_bytes(&drawn.picture)
            .map_err(|e| Error::new(Failure::Engine, "faster.image", e.to_string(), "retry"))?;
        Ok(Self {
            frame,
            size: [w, h],
            srgb_u8,
        })
    }
}

fn parse_for_size(text: &str, usage: &str) -> Result<[u32; 2], Error> {
    match text.trim().to_ascii_lowercase().as_str() {
        "4k" | "uhd" => Ok([3840, 2160]),
        "1080p" | "hd" | "fhd" => Ok([1920, 1080]),
        "720p" => Ok([1280, 720]),
        "4k-portrait" => Ok([2160, 3840]),
        "1080p-portrait" => Ok([1080, 1920]),
        other => other
            .split_once('x')
            .and_then(|(w, h)| Some([w.trim().parse().ok()?, h.trim().parse().ok()?]))
            .filter(|[w, h]| *w > 0 && *h > 0)
            .ok_or_else(|| {
                crate::commands::usage_error(
                    format!("--for \"{text}\" is not 4k, 1080p, 720p, or WIDTHxHEIGHT"),
                    usage,
                )
            }),
    }
}

fn parse_budget_ms(text: &str, usage: &str) -> Result<f64, Error> {
    let trimmed = text.trim();
    let ms = if let Some(n) = trimmed.strip_suffix("ms") {
        n.trim().parse::<f64>().ok()
    } else if let Some(n) = trimmed.strip_suffix('s') {
        n.trim().parse::<f64>().ok().map(|s| s * 1000.0)
    } else {
        trimmed.parse::<f64>().ok()
    };
    ms.filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| {
        crate::commands::usage_error(format!("--budget \"{text}\" needs e.g. 16ms or 0.5s"), usage)
    })
}

fn default_faster_paths(source: &Path) -> (PathBuf, String) {
    let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("scene.json");
    let stem = name
        .strip_suffix(".scene.json")
        .or_else(|| name.strip_suffix(".json"))
        .unwrap_or(name);
    (
        source.with_file_name(format!("{stem}.faster.scene.json")),
        format!("{stem}.faster"),
    )
}

fn sample_camera_views(scene: &Scene, strikes: &Strikes, target_frame: [u32; 2]) -> Vec<View> {
    let mut sized = scene.clone();
    sized.frame = target_frame;
    let [w, h] = target_frame;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let aspect = w as f32 / h as f32;
    let light = Scene {
        objects: Vec::new(),
        groups: Vec::new(),
        models: BTreeMap::new(),
        ..sized
    };
    let mut views = Vec::new();
    for shot in &scene.shots {
        let Ok(from) = shot.from.resolve(strikes) else { continue };
        let Ok(to) = shot.to.resolve(strikes) else { continue };
        let span = (to.0 - from.0).max(0);
        let samples = if span == 0 { 1 } else { 16 };
        for i in 0..samples {
            let tick = if samples == 1 {
                from
            } else {
                Tick(from.0 + span * i / (samples - 1))
            };
            if let Ok(st) = state_at(&light, strikes, tick)
                && let Some(v) = View::new(
                    st.camera.pos,
                    st.camera.target,
                    st.camera.vfov,
                    aspect,
                    st.camera.shift,
                    h,
                )
            {
                views.push(v);
            }
        }
    }
    views
}

fn object_aabb(object: &Object) -> [Vec3; 2] {
    let corners = rendom_layout::object_world_box(object).corners();
    let pick = |f: fn(f32, f32) -> f32| {
        std::array::from_fn(|i| corners.iter().map(|c| c[i]).reduce(f).unwrap_or(0.0))
    };
    [pick(f32::min), pick(f32::max)]
}

/// Computes `(in_any_frustum, min_distance_m, max_projected_px, min_pixel_size_m)` for an AABB along `views`.
fn screen_metrics(views: &[View], [low, high]: [Vec3; 2]) -> (bool, f32, f32, f32) {
    if views.is_empty() {
        return (true, 1.0, 1000.0, 0.001);
    }
    let ext = sub(high, low);
    let diag = dot(ext, ext).sqrt().max(1e-4);
    let mut in_any = false;
    let mut min_dist = f32::MAX;
    let mut max_px = 0.0f32;
    let mut min_pixel_m = f32::MAX;
    for v in views {
        let d = v.nearest_distance(low, high).max(0.05);
        min_dist = min_dist.min(d);
        if v.in_frustum(low, high) {
            in_any = true;
            let px_m = d * v.pixel_at_one;
            min_pixel_m = min_pixel_m.min(px_m);
            max_px = max_px.max(diag / px_m.max(1e-6));
        }
    }
    if !in_any {
        min_pixel_m = min_dist * views[0].pixel_at_one;
    }
    (in_any, min_dist, max_px, min_pixel_m)
}

/// Returns true if an object's name is referenced by film shaders, tracks, cloth, rope, links, or groups.
fn collect_pinned_names(scene: &Scene, folder: &Path) -> BTreeSet<String> {
    let mut pinned = BTreeSet::new();
    for track_name in scene.tracks.keys() {
        if let Some((prefix, _)) = track_name.as_str().split_once('.') {
            pinned.insert(prefix.to_owned());
        }
    }
    for link in &scene.links {
        pinned.insert(link.a.as_str().to_owned());
        pinned.insert(link.b.as_str().to_owned());
    }
    for group in &scene.groups {
        for m in &group.members {
            pinned.insert(m.as_str().to_owned());
        }
    }
    for sp in &scene.film.picture_spared {
        pinned.insert(sp.as_str().to_owned());
    }
    if let Some(fg) = &scene.film.fog_ground {
        for n in fg.names() {
            pinned.insert(n.clone());
        }
    }
    // Check film shaders for explicit `OBJECT_<name>` mentions.
    let mut shader_files: Vec<PathBuf> = Vec::new();
    for opt in [&scene.film.distance, &scene.film.light, &scene.film.air, &scene.film.picture] {
        if let Some(f) = opt {
            let p = folder.join(f);
            if p.is_file() {
                shader_files.push(p);
            }
        }
    }
    for look in scene.looks.values() {
        if let Some(s) = &look.surface {
            let p = folder.join(s);
            if p.is_file() {
                shader_files.push(p);
            }
        }
    }
    let mut shader_text = String::new();
    for p in shader_files {
        if let Ok(t) = std::fs::read_to_string(p) {
            shader_text.push_str(&t);
            shader_text.push('\n');
        }
    }
    if !shader_text.is_empty() {
        for obj in &scene.objects {
            let ident = format!("OBJECT_{}", obj.name.as_str().replace('/', "_part_"));
            if shader_text.contains(&ident) {
                pinned.insert(obj.name.as_str().to_owned());
            }
        }
    }
    pinned
}

fn canonical_ratio(size: Vec3) -> [i64; 3] {
    let m = size[0].max(size[1]).max(size[2]).max(1e-6);
    [
        ((size[0] / m) * 1000.0).round() as i64,
        ((size[1] / m) * 1000.0).round() as i64,
        ((size[2] / m) * 1000.0).round() as i64,
    ]
}

fn is_static_object(obj: &Object) -> bool {
    match &obj.build {
        Build::Solid { operators, .. } => operators.nodes.is_empty(),
        Build::Pieces { operators, .. } => operators.nodes.is_empty(),
        Build::Mesh {
            operators,
            ik,
            retarget,
            cloth,
            cloth_setup,
            hang,
            ticks,
            ..
        } => {
            operators.nodes.is_empty()
                && ik.is_empty()
                && retarget.is_none()
                && cloth.is_empty()
                && cloth_setup.is_none()
                && hang.is_none()
                && ticks.len() <= 1
        }
        _ => false,
    }
}

fn asset_size_mb(scene: &Scene, folder: &Path) -> f64 {
    let mut files: BTreeSet<PathBuf> = BTreeSet::new();
    let needed_models: BTreeSet<&Name> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden)
        .filter_map(|o| match &o.build {
            Build::Copies { of, .. } => Some(of.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    let visible_objs = scene.objects.iter().filter(|o| !o.hidden).chain(
        scene
            .models
            .iter()
            .filter(|(n, _)| needed_models.contains(n))
            .flat_map(|(_, v)| v.iter()),
    );
    let mut used_looks = BTreeSet::new();
    for obj in visible_objs {
        for l in obj.looks() {
            used_looks.insert(l);
        }
        match &obj.build {
            Build::Mesh { file, .. } => {
                files.insert(folder.join(file));
            }
            Build::Letters { layer, .. } => {
                files.insert(folder.join(&layer.file));
            }
            Build::Field { layers, .. } => {
                for l in layers.values() {
                    files.insert(folder.join(&l.file));
                }
            }
            _ => {}
        }
    }
    for (name, look) in &scene.looks {
        if used_looks.contains(name) {
            for pic in &look.picture {
                let p = folder.join(&pic.source);
                if p.is_file() {
                    files.insert(p);
                }
            }
        }
    }
    let bytes: u64 = files
        .into_iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    bytes as f64 / 1_000_000.0
}

fn next_pow2_clamped(px: u32, max_dim: u32) -> u32 {
    let target = (px.max(64)).next_power_of_two();
    target.min(max_dim)
}

/// 1. LOOK: inspects the whole scene along the camera path, ranks costs worst-first, builds the plan.
fn analyze_scene(
    scene: &Scene,
    written: &Value,
    strikes: &Strikes,
    folder: &Path,
    target_frame: [u32; 2],
    quality: &Quality,
) -> Result<LookReport, Error> {
    let views = sample_camera_views(scene, strikes, target_frame);
    let pinned = collect_pinned_names(scene, folder);
    let asset_mb = asset_size_mb(scene, folder);
    let hidden_count = scene.objects.iter().filter(|o| o.hidden).count();

    // Load unique visible meshes once for exact triangle/texture/moment stats.
    let mut loaded_meshes: BTreeMap<String, (Mesh, u64)> = BTreeMap::new();
    let mut mesh_users: BTreeMap<String, Vec<&Object>> = BTreeMap::new();
    let needed_models: BTreeSet<&Name> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden)
        .filter_map(|o| match &o.build {
            Build::Copies { of, .. } => Some(of.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    for obj in scene.objects.iter().filter(|o| !o.hidden).chain(
        scene
            .models
            .iter()
            .filter(|(n, _)| needed_models.contains(n))
            .flat_map(|(_, v)| v.iter()),
    ) {
        if let Build::Mesh { file, .. } = &obj.build {
            mesh_users.entry(file.clone()).or_default().push(obj);
            if !loaded_meshes.contains_key(file) {
                let p = folder.join(file);
                if let Ok(bytes) = Bytes::read(&p) {
                    let disk_bytes = bytes.file.len() as u64;
                    if let Ok(m) = Mesh::of(&bytes) {
                        loaded_meshes.insert(file.clone(), (m, disk_bytes));
                    }
                }
            }
        }
    }

    let mut total_triangles = 0usize;
    for obj in scene.objects.iter().filter(|o| !o.hidden) {
        if let Build::Mesh { file, .. } = &obj.build
            && let Some((m, _)) = loaded_meshes.get(file)
        {
            total_triangles += m.triangles.len();
        }
    }

    let mut findings: Vec<(f64, f64, String, Value, Option<PlannedStep>)> = Vec::new();
    let mut needs_person: Vec<String> = Vec::new();

    // --- (A) Live distance forms ---
    let live_fields: Vec<&Object> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden && matches!(o.build, Build::Field { .. }))
        .collect();
    let field_count = live_fields.len();
    if !live_fields.is_empty() {
        let names: Vec<String> = live_fields.iter().map(|o| o.name.as_str().to_owned()).collect();
        let est_ms = (live_fields.len() as f64 * 18.0).min(800.0);
        let line = format!(
            "live distance forms: {} solid field(s) ({}) ~{:.0} ms -> bake to models",
            live_fields.len(),
            names.iter().take(4).cloned().collect::<Vec<_>>().join(", "),
            est_ms
        );
        findings.push((
            est_ms,
            0.0,
            line.clone(),
            json!({"kind": "bake_fields", "count": live_fields.len(), "names": names, "est_ms": est_ms, "est_mb": 0.0}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::BakeFields { names },
                title: format!("Bake {} live distance form(s) to models", live_fields.len()),
                est_ms,
                est_mb: 0.0,
                detail: line,
            }),
        ));
    }

    // --- (B) Equal things that are not copies (up to place, turn, and uniform scale) ---
    let mut buckets: BTreeMap<String, Vec<&Object>> = BTreeMap::new();
    // Map raw object name -> external table digest (from written JSON) so Build::Pieces sharing a table match fast.
    let written_table_digests: BTreeMap<&str, &str> = written["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| {
            let name = o["name"].as_str()?;
            let dig = o["build"]["table"]["digest"].as_str()?;
            Some((name, dig))
        })
        .collect();

    for obj in scene.objects.iter().filter(|o| !o.hidden && is_static_object(o)) {
        if pinned.contains(obj.name.as_str()) {
            continue;
        }
        // Panes cannot live inside copy models (model.pane check).
        if scene
            .looks
            .get(&obj.look)
            .is_some_and(|l| l.kind.as_str() == "material.pane")
        {
            continue;
        }
        let ratio = canonical_ratio(obj.size);
        let sig = match &obj.build {
            Build::Mesh { file, digest, parts, .. } => {
                // Skip skinned meshes (models cannot hold skeletons).
                if loaded_meshes
                    .get(file)
                    .is_some_and(|(m, _)| m.skeleton.is_some())
                {
                    continue;
                }
                let parts_key = serde_json::to_string(parts).unwrap_or_default();
                format!(
                    "mesh|{}|{}|{}|{:?}|{}|{:?}",
                    digest, obj.look, parts_key, obj.seen, obj.casts, ratio
                )
            }
            Build::Solid { .. } => {
                format!("solid|{}|{:?}|{}|{:?}", obj.look, obj.seen, obj.casts, ratio)
            }
            Build::Pieces { shapes, .. } => {
                let Some(tdig) = written_table_digests.get(obj.name.as_str()) else {
                    continue;
                };
                if !shapes.is_empty() {
                    continue;
                }
                format!(
                    "pieces|{}|{}|{:?}|{}|{:?}",
                    tdig, obj.look, obj.seen, obj.casts, ratio
                )
            }
            _ => continue,
        };
        buckets.entry(sig).or_default().push(obj);
    }

    let mut copy_groups: Vec<CopyGroup> = Vec::new();
    let mut total_dup_objs = 0usize;
    for (sig, objs) in buckets {
        if objs.len() < MIN_COPY_GROUP {
            continue;
        }
        total_dup_objs += objs.len();
        let first = objs[0];
        let slug_base: String = first
            .name
            .as_str()
            .chars()
            .take(18)
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let idx = copy_groups.len();
        let model_name = format!("m_{slug_base}_{idx}");
        let copies_name = format!("copies_{slug_base}_{idx}");
        copy_groups.push(CopyGroup {
            signature: sig,
            model_name,
            copies_name,
            members: objs.iter().map(|o| o.name.as_str().to_owned()).collect(),
            base_size_mm: first.size.map(|v| (f64::from(v) * 1000.0).round() as i64),
        });
    }
    if !copy_groups.is_empty() {
        let est_ms = (total_dup_objs as f64 * 0.005).max(0.5);
        let est_mb = (total_dup_objs as f64 * 0.0005).max(0.1);
        let line = format!(
            "equal objects not instanced: {total_dup_objs} objects in {} group(s) (~{est_ms:.1} ms, {est_mb:.1} MB) -> Build::Copies",
            copy_groups.len()
        );
        findings.push((
            est_ms,
            est_mb,
            line.clone(),
            json!({"kind": "equal_to_copies", "objects": total_dup_objs, "groups": copy_groups.len(), "est_ms": est_ms, "est_mb": est_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::EqualToCopies {
                    groups: copy_groups,
                },
                title: format!("Turn {total_dup_objs} equal objects into instanced copies"),
                est_ms,
                est_mb,
                detail: line,
            }),
        ));
    }

    // --- (C) Never-in-frustum static objects (split behind-camera vs side/overhead so shadow casters don't block culling behind-camera props) ---
    let mut behind_names: Vec<String> = Vec::new();
    let mut behind_tris = 0usize;
    let mut behind_mb = 0.0f64;
    let mut seen_behind_files: BTreeSet<&str> = BTreeSet::new();
    let mut side_names: Vec<String> = Vec::new();
    let mut side_tris = 0usize;
    let mut side_mb = 0.0f64;
    let mut seen_side_files: BTreeSet<&str> = BTreeSet::new();
    for obj in scene.objects.iter().filter(|o| !o.hidden && is_static_object(o)) {
        if pinned.contains(obj.name.as_str()) {
            continue;
        }
        // Only cull meshes/pieces/solids (never planes like horizon water/ground or fields).
        if matches!(obj.build, Build::Plane | Build::Field { .. } | Build::Points { .. }) {
            continue;
        }
        let aabb = object_aabb(obj);
        let (in_frustum, _, _, _) = screen_metrics(&views, aabb);
        if !in_frustum {
            let center = scale(add(aabb[0], aabb[1]), 0.5);
            let half = scale(sub(aabb[1], aabb[0]), 0.5);
            let rad = dot(half, half).sqrt();
            let strictly_behind = !views.is_empty()
                && views
                    .iter()
                    .all(|v| dot(sub(center, v.pos), v.forward) < -rad);
            let (tris, mb) = if let Build::Mesh { file, .. } = &obj.build
                && let Some((m, bytes)) = loaded_meshes.get(file)
            {
                (m.triangles.len(), Some((file.as_str(), *bytes as f64 / 1_000_000.0)))
            } else {
                (0, None)
            };
            if strictly_behind {
                behind_names.push(obj.name.as_str().to_owned());
                behind_tris += tris;
                if let Some((f, b)) = mb
                    && seen_behind_files.insert(f)
                {
                    behind_mb += b;
                }
            } else {
                side_names.push(obj.name.as_str().to_owned());
                side_tris += tris;
                if let Some((f, b)) = mb
                    && seen_side_files.insert(f)
                {
                    side_mb += b;
                }
            }
        }
    }
    let total_unseen = behind_names.len() + side_names.len();
    let total_unseen_tris = behind_tris + side_tris;
    let total_unseen_mb = behind_mb + side_mb;
    if !behind_names.is_empty() {
        let est_ms = (behind_tris as f64 / 2_000_000.0).max(0.2);
        let line = format!(
            "never in picture: {} behind-camera object(s) ({} tris, {:.1} MB) -> hide so not loaded",
            behind_names.len(),
            behind_tris,
            behind_mb
        );
        findings.push((
            est_ms,
            behind_mb,
            line.clone(),
            json!({"kind": "cull_unseen", "count": total_unseen, "triangles": total_unseen_tris, "est_ms": est_ms, "est_mb": total_unseen_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::CullUnseen {
                    names: behind_names,
                },
                title: format!("Hide never-seen behind-camera objects ({behind_tris} tris)"),
                est_ms,
                est_mb: behind_mb,
                detail: line,
            }),
        ));
    }
    if !side_names.is_empty() {
        let est_ms = (side_tris as f64 / 2_000_000.0).max(0.15);
        let line = format!(
            "off-screen beside frustum: {} object(s) ({} tris, {:.1} MB) -> hide if no shadow shows",
            side_names.len(),
            side_tris,
            side_mb
        );
        findings.push((
            est_ms,
            side_mb,
            line.clone(),
            json!({"kind": "cull_unseen", "count": side_names.len(), "triangles": side_tris, "est_ms": est_ms, "est_mb": side_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::CullUnseen {
                    names: side_names,
                },
                title: format!("Hide off-screen objects ({side_tris} off-screen tris)"),
                est_ms,
                est_mb: side_mb,
                detail: line,
            }),
        ));
    }

    // --- (D) Over-dense meshes vs screen size + near/far copy LODs ---
    let mut mesh_light_targets: Vec<MeshLightTarget> = Vec::new();
    let mut copy_lod_targets: Vec<CopyLodTarget> = Vec::new();
    let mut light_est_mb = 0.0f64;
    let mut light_tris_saved = 0usize;

    for (file, (mesh, disk_bytes)) in &loaded_meshes {
        if mesh.skeleton.is_some() || mesh.moments.len() > 1 || mesh.triangles.len() < 4000 {
            continue;
        }
        let Some(users) = mesh_users.get(file) else { continue };
        // Compute tightest pixel size (metres/px) across all visible top-level users of this mesh.
        let top_users: Vec<&&Object> = users
            .iter()
            .filter(|u| scene.objects.iter().any(|o| o.name == u.name && !o.hidden))
            .collect();
        if top_users.is_empty() {
            continue;
        }
        let mut min_px_m = f32::MAX;
        let mut max_diag = 0.0f32;
        for u in &top_users {
            let aabb = object_aabb(u);
            let (in_f, _, _, px_m) = screen_metrics(&views, aabb);
            if in_f {
                min_px_m = min_px_m.min(px_m);
                let ext = sub(aabb[1], aabb[0]);
                max_diag = max_diag.max(dot(ext, ext).sqrt());
            }
        }
        if !min_px_m.is_finite() || min_px_m == f32::MAX {
            continue;
        }
        // Estimate average triangle edge size in pixels at closest approach:
        let approx_area = max_diag * max_diag * 0.5;
        let tri_edge_m = (approx_area / mesh.triangles.len().max(1) as f32).sqrt();
        let tri_edge_px = tri_edge_m / min_px_m.max(1e-6);
        // Flag meshes whose triangles are way finer than 0.6 px at closest approach!
        if tri_edge_px < 0.65 {
            let target_tris = ((approx_area / (0.8 * min_px_m).powi(2)) as usize)
                .clamp(512, mesh.triangles.len() / 2);
            if target_tris < mesh.triangles.len() * 7 / 10 {
                let err_m = (0.25 * min_px_m).clamp(0.0002, 0.05);
                let digest = match &top_users[0].build {
                    Build::Mesh { digest, .. } => digest.to_string(),
                    _ => String::new(),
                };
                light_tris_saved += mesh.triangles.len().saturating_sub(target_tris);
                light_est_mb += (*disk_bytes as f64 / 1_000_000.0)
                    * (1.0 - target_tris as f64 / mesh.triangles.len() as f64);
                mesh_light_targets.push(MeshLightTarget {
                    file: file.clone(),
                    digest,
                    objects: top_users.iter().map(|o| o.name.as_str().to_owned()).collect(),
                    triangles: mesh.triangles.len(),
                    target_triangles: target_tris,
                    max_error_um: (err_m * 1e6).round() as u32,
                });
            }
        }
    }

    // Check existing Build::Copies of a single static mesh spanning near + far distances.
    for obj in scene.objects.iter().filter(|o| !o.hidden) {
        let Build::Copies { of, table, hang: None, .. } = &obj.build else {
            continue;
        };
        if of.len() != 1 || table.rows() < 16 {
            continue;
        }
        let model_name = &of[0];
        let Some(parts) = scene.models.get(model_name) else { continue };
        if parts.len() != 1 {
            continue;
        }
        let Build::Mesh { file, .. } = &parts[0].build else { continue };
        let Some((mesh, _)) = loaded_meshes.get(file) else { continue };
        if mesh.triangles.len() < 4000 || mesh.skeleton.is_some() || mesh.moments.len() > 1 {
            continue;
        }
        let Some(places) = table.vec3s("rest_place") else { continue };
        let mut dists: Vec<f32> = places
            .iter()
            .map(|&p| {
                let wp = add(obj.at, p);
                views
                    .iter()
                    .map(|v| {
                        let d = sub(wp, v.pos);
                        dot(d, d).sqrt()
                    })
                    .fold(f32::MAX, f32::min)
            })
            .collect();
        dists.sort_by(f32::total_cmp);
        let d_near = dists[0].max(0.5);
        let d_far = *dists.last().unwrap_or(&d_near);
        if d_far > 2.2 * d_near {
            let split = (d_near * d_far).sqrt();
            let far_count = dists.iter().filter(|&&d| d >= split).count();
            let near_count = dists.len() - far_count;
            if far_count >= 4 {
                let px_at_split = split * views.first().map_or(0.001, |v| v.pixel_at_one);
                let far_err_m = (0.25 * px_at_split).clamp(0.0005, 0.08);
                copy_lod_targets.push(CopyLodTarget {
                    copies_object: obj.name.as_str().to_owned(),
                    model_name: model_name.as_str().to_owned(),
                    file: file.clone(),
                    far_count,
                    near_count,
                    far_error_um: (far_err_m * 1e6).round() as u32,
                    split_dist_mm: (split * 1000.0).round() as u32,
                });
            }
        }
    }

    if !mesh_light_targets.is_empty() || !copy_lod_targets.is_empty() {
        let est_ms = (light_tris_saved as f64 / 400_000.0).max(0.3);
        let line = format!(
            "triangles denser than screen: {} mesh(es), {} near/far copy group(s) (~{} tris, {:.1} MB) -> light versions",
            mesh_light_targets.len(),
            copy_lod_targets.len(),
            light_tris_saved,
            light_est_mb
        );
        findings.push((
            est_ms,
            light_est_mb,
            line.clone(),
            json!({"kind": "light_versions", "meshes": mesh_light_targets.len(), "copy_lods": copy_lod_targets.len(), "triangles_reducible": light_tris_saved, "est_ms": est_ms, "est_mb": light_est_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::LightVersions {
                    mesh_targets: mesh_light_targets,
                    copy_targets: copy_lod_targets,
                },
                title: "Build screen-sized light mesh versions (near/far)".into(),
                est_ms,
                est_mb: light_est_mb,
                detail: line,
            }),
        ));
    }

    // --- (E) Textures larger than ever seen ---
    let mut mesh_tex_targets: Vec<MeshTexTarget> = Vec::new();
    let mut look_tex_targets: Vec<LookTexTarget> = Vec::new();
    let mut tex_save_mb = 0.0f64;

    for (file, (mesh, _)) in &loaded_meshes {
        if mesh.pictures.is_empty() || mesh.skeleton.is_some() || mesh.moments.len() > 1 {
            continue;
        }
        let max_src = mesh
            .pictures
            .iter()
            .map(|p| p.size[0].max(p.size[1]))
            .max()
            .unwrap_or(0);
        if max_src <= 256 {
            continue;
        }
        let Some(users) = mesh_users.get(file) else { continue };
        let mut max_seen_px = 0.0f32;
        for u in users {
            let aabb = object_aabb(u);
            let (in_f, _, seen_px, _) = screen_metrics(&views, aabb);
            if in_f {
                max_seen_px = max_seen_px.max(seen_px);
            }
        }
        if max_seen_px <= 0.0 {
            continue;
        }
        let target_dim = next_pow2_clamped((max_seen_px * 1.5).ceil() as u32, max_src);
        if target_dim * 2 <= max_src {
            let src_mb: f64 = mesh
                .pictures
                .iter()
                .map(|p| (p.size[0] as f64 * p.size[1] as f64 * 4.0) / 1_000_000.0)
                .sum();
            let ratio = (target_dim as f64 / max_src as f64).powi(2);
            let save = src_mb * (1.0 - ratio);
            tex_save_mb += save;
            let digest = match &users[0].build {
                Build::Mesh { digest, .. } => digest.to_string(),
                _ => String::new(),
            };
            mesh_tex_targets.push(MeshTexTarget {
                file: file.clone(),
                digest,
                objects: users.iter().map(|o| o.name.as_str().to_owned()).collect(),
                max_src_dim: max_src,
                target_dim,
                est_save_mb_x10: (save * 10.0).round() as u32,
            });
        }
    }

    for (look_name, look) in &scene.looks {
        if look.picture.len() != 1 {
            continue;
        }
        let pic = &look.picture[0];
        let p = folder.join(&pic.source);
        if !p.is_file() {
            continue;
        }
        let Ok(img) = read_png(&p) else { continue };
        let sz = img.size();
        let src_dim = sz.width.max(sz.height);
        if src_dim <= 256 {
            continue;
        }
        let mut max_seen_px = 0.0f32;
        for obj in scene.objects.iter().filter(|o| !o.hidden && o.looks().any(|l| l == look_name)) {
            let (in_f, _, seen_px, _) = screen_metrics(&views, object_aabb(obj));
            if in_f {
                max_seen_px = max_seen_px.max(seen_px);
            }
        }
        if max_seen_px <= 0.0 {
            continue;
        }
        let target_dim = next_pow2_clamped((max_seen_px * 1.5).ceil() as u32, src_dim);
        if target_dim * 2 <= src_dim {
            let src_mb = (sz.width as f64 * sz.height as f64 * 4.0) / 1_000_000.0;
            tex_save_mb += src_mb * (1.0 - (target_dim as f64 / src_dim as f64).powi(2));
            look_tex_targets.push(LookTexTarget {
                look: look_name.as_str().to_owned(),
                source: pic.source.clone(),
                src_dim,
                target_dim,
            });
        }
    }

    if !mesh_tex_targets.is_empty() || !look_tex_targets.is_empty() {
        let est_ms = (tex_save_mb * 0.04).max(0.2);
        let line = format!(
            "oversized textures: {} mesh + {} look texture(s) larger than ever seen (~{:.1} MB VRAM) -> resize to seen size",
            mesh_tex_targets.len(),
            look_tex_targets.len(),
            tex_save_mb
        );
        findings.push((
            est_ms,
            tex_save_mb,
            line.clone(),
            json!({"kind": "resize_textures", "meshes": mesh_tex_targets.len(), "looks": look_tex_targets.len(), "est_ms": est_ms, "est_mb": tex_save_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::ResizeTextures {
                    mesh_targets: mesh_tex_targets,
                    look_targets: look_tex_targets,
                },
                title: format!(
                    "Cut oversized textures to seen resolution (~{:.1} MB)",
                    tex_save_mb
                ),
                est_ms,
                est_mb: tex_save_mb,
                detail: line,
            }),
        ));
    }

    // --- (F) Lamps with shadows that reach nothing (zero-strength or unreachable) ---
    let mut dead_lamps: Vec<String> = Vec::new();
    let visible_boxes: Vec<[Vec3; 2]> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden)
        .map(object_aabb)
        .filter(|b| screen_metrics(&views, *b).0)
        .collect();
    for (name, look) in &scene.looks {
        let kind = look.kind.as_str();
        if !matches!(kind, "light.small" | "light.spot" | "light.rim") {
            continue;
        }
        let tracked = scene
            .tracks
            .keys()
            .any(|t| t.as_str().starts_with(&format!("{name}.")));
        if tracked {
            continue;
        }
        let strength = look
            .values
            .iter()
            .find(|(k, _)| k.as_str() == "strength")
            .and_then(|(_, v)| v.first().copied())
            .unwrap_or(1.0);
        if strength <= 0.0 {
            dead_lamps.push(name.as_str().to_owned());
            continue;
        }
        if kind == "light.small"
            && let Some(place) = look
                .values
                .iter()
                .find(|(k, _)| k.as_str() == "place")
                .and_then(|(_, v)| (v.len() >= 3).then_some([v[0], v[1], v[2]]))
        {
            let col = look
                .values
                .iter()
                .find(|(k, _)| k.as_str() == "colour")
                .map(|(_, v)| v.iter().copied().fold(0.0f32, f32::max))
                .unwrap_or(1.0);
            let min_d2 = visible_boxes
                .iter()
                .map(|&[lo, hi]| {
                    let clamped: Vec3 = std::array::from_fn(|i| place[i].clamp(lo[i], hi[i]));
                    let d = sub(clamped, place);
                    dot(d, d)
                })
                .fold(f32::MAX, f32::min);
            if min_d2.is_finite() && (strength * col) / min_d2.max(1.0) < 1e-4 {
                dead_lamps.push(name.as_str().to_owned());
            }
        }
    }
    if !dead_lamps.is_empty() {
        let est_ms = (dead_lamps.len() as f64 * 0.15).max(0.1);
        let line = format!(
            "lamps reaching nothing: {} dead/distant lamp(s) (~{:.1} ms) -> remove",
            dead_lamps.len(),
            est_ms
        );
        findings.push((
            est_ms,
            0.0,
            line.clone(),
            json!({"kind": "prune_lamps", "count": dead_lamps.len(), "names": dead_lamps, "est_ms": est_ms, "est_mb": 0.0}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::PruneLamps { names: dead_lamps },
                title: "Remove lamps that reach nothing in the picture".into(),
                est_ms,
                est_mb: 0.0,
                detail: line,
            }),
        ));
    }

    // --- (G) Moving form moments that hardly differ ---
    let mut moment_targets: Vec<MomentDedupTarget> = Vec::new();
    let mut moment_save_mb = 0.0f64;
    for (file, (mesh, disk_bytes)) in &loaded_meshes {
        if mesh.moments.len() <= 2 {
            continue;
        }
        let Some(users) = mesh_users.get(file) else { continue };
        let min_px_m = users
            .iter()
            .map(|u| screen_metrics(&views, object_aabb(u)).3)
            .fold(f32::MAX, f32::min);
        let tol = (0.25 * min_px_m).clamp(0.0005, 0.02);
        let kept = count_distinct_moments(mesh, tol);
        if kept + 1 < mesh.moments.len() {
            let ratio = 1.0 - kept as f64 / mesh.moments.len() as f64;
            let save = (*disk_bytes as f64 / 1_000_000.0) * ratio;
            moment_save_mb += save;
            let digest = match &users[0].build {
                Build::Mesh { digest, .. } => digest.to_string(),
                _ => String::new(),
            };
            moment_targets.push(MomentDedupTarget {
                file: file.clone(),
                digest,
                objects: users.iter().map(|o| o.name.as_str().to_owned()).collect(),
                moments_before: mesh.moments.len(),
                moments_after: kept,
                tol_um: (tol * 1e6).round() as u32,
            });
        }
    }
    if !moment_targets.is_empty() {
        let est_ms = (moment_save_mb * 0.02).max(0.1);
        let line = format!(
            "moving form moments that hardly differ: {} mesh(es) (~{:.1} MB) -> deduplicate moments",
            moment_targets.len(),
            moment_save_mb
        );
        findings.push((
            est_ms,
            moment_save_mb,
            line.clone(),
            json!({"kind": "dedup_moments", "meshes": moment_targets.len(), "est_ms": est_ms, "est_mb": moment_save_mb}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::DedupMoments {
                    targets: moment_targets,
                },
                title: "Deduplicate near-identical moments of moving forms".into(),
                est_ms,
                est_mb: moment_save_mb,
                detail: line,
            }),
        ));
    }

    // --- (H) speed auto when unset for Full quality ---
    if scene.speed != Some(rendom_scene::Speed::Auto) && quality.way == Way::Full {
        let line = "speed mode unset: setting speed auto enables adaptive focus, matte soften and calm water".to_owned();
        findings.push((
            5.0,
            0.0,
            line.clone(),
            json!({"kind": "speed_auto", "est_ms": 5.0, "est_mb": 0.0}),
            Some(PlannedStep {
                index: 0,
                kind: StepKind::SpeedAuto,
                title: "Enable speed auto".into(),
                est_ms: 5.0,
                est_mb: 0.0,
                detail: line,
            }),
        ));
    }

    // Human-decision hints (creative trade-offs we NEVER auto-apply because they change the look):
    for (name, look) in &scene.looks {
        if look.kind.as_str() == "air.fog"
            && look
                .values
                .iter()
                .find(|(k, _)| k.as_str() == "shafts")
                .and_then(|(_, v)| v.first().copied())
                .unwrap_or(0.0)
                > 0.0
        {
            needs_person.push(format!(
                "fog shafts ({name}.values.shafts) add shadow rays through fog — turning them off saves time but changes the look"
            ));
        }
    }
    if hidden_count > 0 {
        findings.push((
            0.01,
            0.0,
            format!(
                "already hidden: {hidden_count} object(s) skipped from mesh and texture loading automatically"
            ),
            json!({"kind": "already_hidden", "count": hidden_count}),
            None,
        ));
    }

    // Sort worst-first by estimated ms + 0.05 * MB impact.
    findings.sort_by(|a, b| (b.0 + 0.05 * b.1).total_cmp(&(a.0 + 0.05 * a.1)));

    let mut lines: Vec<String> = findings.iter().take(5).map(|f| f.2.clone()).collect();
    if lines.is_empty() {
        lines.push(format!(
            "scene looks clean ({total_triangles} tris, {asset_mb:.1} MB, 0 live fields); no safe automatic speed-ups left"
        ));
    }
    let findings_json: Vec<Value> = findings.iter().map(|f| f.3.clone()).collect();
    let mut plan: Vec<PlannedStep> = findings
        .into_iter()
        .filter_map(|(_, _, _, _, step)| step)
        .collect();
    for (i, step) in plan.iter_mut().enumerate() {
        step.index = i + 1;
    }

    Ok(LookReport {
        lines,
        findings: findings_json,
        plan,
        needs_person,
        asset_mb,
        total_triangles,
        field_count,
        hidden_count,
    })
}

fn count_distinct_moments(mesh: &Mesh, tol: f32) -> usize {
    if mesh.moments.len() <= 1 {
        return mesh.moments.len();
    }
    let mut kept = 1usize;
    let mut prev = 0usize;
    for cur in 1..mesh.moments.len() {
        if !moments_similar(mesh, prev, cur, tol) {
            kept += 1;
            prev = cur;
        }
    }
    kept
}

fn moments_similar(mesh: &Mesh, a: usize, b: usize, tol: f32) -> bool {
    let ma = mesh.moments[a];
    let mb = mesh.moments[b];
    if ma.count != mb.count {
        return false;
    }
    if ma.count == 0 {
        return true;
    }
    let tol2 = tol * tol;
    let ta = &mesh.triangles[ma.first as usize..(ma.first + ma.count) as usize];
    let tb = &mesh.triangles[mb.first as usize..(mb.first + mb.count) as usize];
    let step = (ta.len() / 256).max(1);
    for (fa, fb) in ta.iter().zip(tb).step_by(step) {
        for k in 0..3 {
            let pa = mesh.corners[fa[k] as usize].place;
            let pb = mesh.corners[fb[k] as usize].place;
            let d = sub(pa, pb);
            if dot(d, d) > tol2 {
                return false;
            }
        }
    }
    true
}

/// Selects up to `count` representative frames evenly across the scene's shots.
fn pick_check_frames(scene: &Scene, time: &FilmTime, count: usize) -> Result<Vec<u32>, Error> {
    let total = total_frames(time)?;
    let mut all = Vec::new();
    for shot in &scene.shots {
        let from = shot.from.resolve(&time.strikes)?;
        let to = shot.to.resolve(&time.strikes)?;
        let f0 = u32::try_from(time.rate.tick_to_frame(from)).unwrap_or(0);
        let f1 = u32::try_from(time.rate.tick_to_frame(to)).unwrap_or(total);
        for f in f0..=f1.min(total.saturating_sub(1)) {
            let tick = time.rate.frame_to_tick(i64::from(f));
            if tick >= from && tick < to {
                all.push(f);
            }
        }
    }
    all.sort_unstable();
    all.dedup();
    if all.is_empty() {
        return Ok(vec![0]);
    }
    if all.len() <= count {
        return Ok(all);
    }
    let mut picked = Vec::with_capacity(count);
    for i in 0..count {
        let idx = i * (all.len() - 1) / (count - 1).max(1);
        picked.push(all[idx]);
    }
    picked.sort_unstable();
    picked.dedup();
    Ok(picked)
}

/// Compares two sRGB u8 snapshots of equal size, returning exact whole-frame and worst-patch metrics.
fn compare_snaps(before: &FrameSnap, after: &FrameSnap, is_fast: bool) -> FrameDiff {
    let [w, h] = before.size;
    let w_us = w as usize;
    let h_us = h as usize;
    let n_px = (w_us * h_us).max(1);
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_px = 0.0f32;
    let mut peak_xy = [0u32; 2];

    let patch = (PATCH_AT_1080 * w_us / 1080).clamp(4, w_us.min(h_us).max(4));
    let across = (w_us / patch).max(1);
    let down = (h_us / patch).max(1);
    let mut patch_sum_a = vec![[0.0f64; 3]; across * down];
    let mut patch_sum_b = vec![[0.0f64; 3]; across * down];
    let mut patch_cnt = vec![0usize; across * down];

    for y in 0..h_us {
        for x in 0..w_us {
            let i = 3 * (y * w_us + x);
            let mut px_max = 0.0f32;
            let px_idx = (y / patch).min(down - 1) * across + (x / patch).min(across - 1);
            patch_cnt[px_idx] += 1;
            for c in 0..3 {
                let a = f32::from(before.srgb_u8[i + c]);
                let b = f32::from(after.srgb_u8[i + c]);
                let d = (a - b).abs();
                sum_sq += f64::from(d) * f64::from(d);
                sum_abs += f64::from(d);
                px_max = px_max.max(d);
                patch_sum_a[px_idx][c] += f64::from(a);
                patch_sum_b[px_idx][c] += f64::from(b);
            }
            if px_max > max_px {
                max_px = px_max;
                peak_xy = [x as u32, y as u32];
            }
        }
    }
    let rms_255 = (sum_sq / (3 * n_px) as f64).sqrt() as f32;
    let mean_abs_255 = (sum_abs / (3 * n_px) as f64) as f32;

    let mut worst_patch = 0.0f32;
    let mut worst_patch_xy = peak_xy;
    for idx in 0..(across * down) {
        let cnt = patch_cnt[idx].max(1) as f64;
        let diff = (0..3)
            .map(|c| ((patch_sum_a[idx][c] - patch_sum_b[idx][c]).abs() / cnt) as f32)
            .fold(0.0f32, f32::max);
        if diff > worst_patch {
            worst_patch = diff;
            let px = (idx % across) * patch + patch / 2;
            let py = (idx / across) * patch + patch / 2;
            worst_patch_xy = [px.min(w_us - 1) as u32, py.min(h_us - 1) as u32];
        }
    }
    // Use the worst patch centre when patch diff dominates, else the peak pixel.
    let report_xy = if worst_patch >= 1.5 { worst_patch_xy } else { peak_xy };
    let peak_pct = [
        100.0 * report_xy[0] as f32 / w.max(1) as f32,
        100.0 * report_xy[1] as f32 / h.max(1) as f32,
    ];
    let visible = if is_fast {
        worst_patch > VISIBLE_PATCH_FAST || rms_255 > VISIBLE_RMS_FAST
    } else {
        worst_patch > VISIBLE_PATCH_FULL || rms_255 > 2.5
    };
    FrameDiff {
        frame: before.frame,
        rms_255,
        mean_abs_255,
        worst_patch_255: worst_patch,
        max_pixel_255: max_px,
        peak_xy: report_xy,
        peak_pct,
        visible,
    }
}

/// Alternating old/new timing and frame capture on the GPU (old, new, old, new after warm-up).
fn measure_alternating(
    gpu: &rendom_gpu::Device,
    old_scene: &Scene,
    new_scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    quality: &Quality,
    frames: &[u32],
) -> Result<(f64, f64, f64, f64, Vec<FrameSnap>), Error> {
    let intervals = load::frame_tick_intervals(old_scene, time, frames.iter().copied());
    let mut old_r = rendom_render::with_moment_ticks(&intervals, || {
        let mut r = Renderer::new(
            gpu,
            Film {
                scene: old_scene,
                time,
                folder,
                rows: None,
            },
            quality,
        )?;
        r.remember(0);
        Ok(r)
    })?;
    let mut new_r = rendom_render::with_moment_ticks(&intervals, || {
        let mut r = Renderer::new(
            gpu,
            Film {
                scene: new_scene,
                time,
                folder,
                rows: None,
            },
            quality,
        )?;
        r.remember(0);
        Ok(r)
    })?;

    let mut old_gpu_sum = 0.0f64;
    let mut new_gpu_sum = 0.0f64;
    let mut old_wall_sum = 0.0f64;
    let mut new_wall_sum = 0.0f64;
    let mut new_snaps = Vec::with_capacity(frames.len());

    for &frame in frames {
        // Warm-up (1 each, discarded).
        let s = old_r.start(frame)?;
        let _ = old_r.finish(s)?;
        let s = new_r.start(frame)?;
        let warmed = new_r.finish(s)?;
        new_snaps.push(FrameSnap::from_drawn(frame, &warmed)?);

        let mut og = Vec::with_capacity(TIMING_TURNS);
        let mut ng = Vec::with_capacity(TIMING_TURNS);
        let mut ow = Vec::with_capacity(TIMING_TURNS);
        let mut nw = Vec::with_capacity(TIMING_TURNS);
        for _ in 0..TIMING_TURNS {
            let t0 = Instant::now();
            let s = old_r.start(frame)?;
            let d = old_r.finish(s)?;
            ow.push(t0.elapsed().as_secs_f64() * 1e3);
            og.push(d.report.gpu_ms);

            let t1 = Instant::now();
            let s = new_r.start(frame)?;
            let d = new_r.finish(s)?;
            nw.push(t1.elapsed().as_secs_f64() * 1e3);
            ng.push(d.report.gpu_ms);
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        old_gpu_sum += median(og);
        new_gpu_sum += median(ng);
        old_wall_sum += median(ow);
        new_wall_sum += median(nw);
    }
    let n = frames.len().max(1) as f64;
    Ok((
        old_gpu_sum / n,
        new_gpu_sum / n,
        old_wall_sum / n,
        new_wall_sum / n,
        new_snaps,
    ))
}

fn capture_baseline(
    gpu: &rendom_gpu::Device,
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    quality: &Quality,
    frames: &[u32],
) -> Result<(f64, f64, Vec<FrameSnap>), Error> {
    let intervals = load::frame_tick_intervals(scene, time, frames.iter().copied());
    let mut r = rendom_render::with_moment_ticks(&intervals, || {
        let mut r = Renderer::new(gpu, Film { scene, time, folder, rows: None }, quality)?;
        r.remember(0);
        Ok(r)
    })?;
    let mut gpu_sum = 0.0;
    let mut wall_sum = 0.0;
    let mut snaps = Vec::with_capacity(frames.len());
    // Prime GPU clocks before timed turns so baseline has no cold-start bias.
    if let Some(&f0) = frames.first() {
        for _ in 0..3 {
            let s = r.start(f0)?;
            let _ = r.finish(s)?;
        }
    }
    for &frame in frames {
        let s = r.start(frame)?;
        let warmed = r.finish(s)?;
        snaps.push(FrameSnap::from_drawn(frame, &warmed)?);
        let mut gs = Vec::with_capacity(TIMING_TURNS);
        let mut ws = Vec::with_capacity(TIMING_TURNS);
        for _ in 0..TIMING_TURNS {
            let t0 = Instant::now();
            let s = r.start(frame)?;
            let d = r.finish(s)?;
            ws.push(t0.elapsed().as_secs_f64() * 1e3);
            gs.push(d.report.gpu_ms);
        }
        gs.sort_by(f64::total_cmp);
        ws.sort_by(f64::total_cmp);
        gpu_sum += gs[gs.len() / 2];
        wall_sum += ws[ws.len() / 2];
    }
    let n = frames.len().max(1) as f64;
    Ok((gpu_sum / n, wall_sum / n, snaps))
}

/// Applies ONE step to a cloned JSON scene document (never touches the source file).
fn apply_step(
    step: &PlannedStep,
    current_val: &Value,
    current_scene: &Scene,
    source_path: &Path,
    time_path: Option<&Path>,
    folder: &Path,
    asset_stem: &str,
    target_frame: [u32; 2],
    strikes: &Strikes,
) -> Result<Value, Error> {
    let mut next = current_val.clone();
    match &step.kind {
        StepKind::BakeFields { .. } => {
            // Write current working scene to a temp file beside source so relative paths work,
            // run our faster programmatic scene baker, and read back the baked scene JSON.
            let work_dir = folder.join(format!(".{asset_stem}.work"));
            std::fs::create_dir_all(&work_dir).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "faster.io",
                    format!("cannot create {}: {e}", shown(&work_dir)),
                    "check disk space",
                )
            })?;
            let tmp_in = folder.join(format!(".{asset_stem}.bake_in.scene.json"));
            let tmp_out = folder.join(format!(".{asset_stem}.bake_out.scene.json"));
            std::fs::write(&tmp_in, serde_json::to_vec_pretty(&next).unwrap()).map_err(|e| {
                Error::new(Failure::Engine, "faster.io", e.to_string(), "check permissions")
            })?;
            let mut opts = SceneBakeOptions::for_scene(tmp_in.clone());
            opts.output = Some(tmp_out.clone());
            opts.asset_folder = Some(format!("{asset_stem}.baked"));
            opts.time_path = time_path.map(Path::to_path_buf);
            opts.for_size = Some(target_frame);
            opts.cores = Some(worker_cores());
            let bake_res = run_scene_bake(&opts);
            let _ = std::fs::remove_file(&tmp_in);
            let _ = std::fs::remove_dir(&work_dir);
            bake_res?;
            let baked_text = std::fs::read_to_string(&tmp_out).map_err(|e| {
                Error::new(Failure::Engine, "faster.io", e.to_string(), "retry")
            })?;
            let _ = std::fs::remove_file(&tmp_out);
            next = serde_json::from_str(&baked_text).map_err(|e| {
                Error::new(Failure::Engine, "faster.json", e.to_string(), "retry")
            })?;
        }
        StepKind::EqualToCopies { groups } => {
            apply_equal_to_copies(&mut next, current_scene, groups, folder, asset_stem)?;
        }
        StepKind::CullUnseen { names } => {
            let set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
            for obj in next["objects"].as_array_mut().into_iter().flatten() {
                if obj["name"].as_str().is_some_and(|n| set.contains(n)) {
                    obj["hidden"] = json!(true);
                }
            }
        }
        StepKind::LightVersions {
            mesh_targets,
            copy_targets,
        } => {
            apply_light_versions(
                &mut next,
                current_scene,
                mesh_targets,
                copy_targets,
                folder,
                asset_stem,
                target_frame,
                strikes,
            )?;
        }
        StepKind::ResizeTextures {
            mesh_targets,
            look_targets,
        } => {
            apply_resize_textures(&mut next, mesh_targets, look_targets, folder, asset_stem)?;
        }
        StepKind::PruneLamps { names } => {
            if let Some(looks) = next.get_mut("looks").and_then(Value::as_object_mut) {
                for name in names {
                    looks.remove(name);
                }
            }
        }
        StepKind::DedupMoments { targets } => {
            apply_dedup_moments(&mut next, targets, folder, asset_stem)?;
        }
        StepKind::SpeedAuto => {
            next["speed"] = json!("auto");
        }
    }
    let _ = source_path;
    Ok(next)
}

/// Converts groups of equal static objects (up to place, turn, and uniform scale) into `models` + `Build::Copies`.
fn apply_equal_to_copies(
    doc: &mut Value,
    scene: &Scene,
    groups: &[CopyGroup],
    folder: &Path,
    asset_stem: &str,
) -> Result<(), Error> {
    let tables_dir = folder.join("tables").join(asset_stem);
    std::fs::create_dir_all(&tables_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "faster.io",
            format!("cannot create {}: {e}", shown(&tables_dir)),
            "check disk space",
        )
    })?;
    let mut remove_names: BTreeSet<String> = BTreeSet::new();
    let mut new_models: BTreeMap<String, Value> = BTreeMap::new();
    let mut new_copy_objs: Vec<Value> = Vec::new();

    let raw_by_name: BTreeMap<String, Value> = doc["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| Some((o["name"].as_str()?.to_owned(), o.clone())))
        .collect();

    for group in groups {
        let members: Vec<&Object> = group
            .members
            .iter()
            .filter_map(|n| scene.object(n))
            .filter(|o| !o.hidden)
            .collect();
        if members.len() < MIN_COPY_GROUP {
            continue;
        }
        let first = members[0];
        let Some(mut proto) = raw_by_name.get(first.name.as_str()).cloned() else {
            continue;
        };
        // Prototype model sits at local origin [0, 0, 0] with zero turn and base size.
        let proto_name = format!("{}_body", group.model_name);
        proto["name"] = json!(proto_name);
        proto["at"] = json!([0.0, 0.0, 0.0]);
        proto["yaw"] = json!(0.0);
        if let Some(m) = proto.as_object_mut() {
            m.remove("pitch");
            m.remove("roll");
            m.remove("seen");
            m.remove("casts");
            m.remove("hidden");
        }
        new_models.insert(group.model_name.clone(), json!([proto]));

        // Compute group bounding box & centre so copies sit cleanly in object space.
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for m in &members {
            let [a, b] = object_aabb(m);
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
        }
        let mid = scale(add(lo, hi), 0.5);
        let full = sub(hi, lo).map(|x| x.max(0.01));
        let base_max = first.size[0].max(first.size[1]).max(first.size[2]).max(1e-6);

        let proto_id = Name::new(&proto_name)?.object_id();
        let proto_seed = rendom_core::random::of_element(proto_id.0, 1);
        let proto_pat_off = rendom_core::piece::pattern_offset(proto_seed);

        let mut ids: Vec<u32> = Vec::with_capacity(members.len());
        let mut rest_places: Vec<Vec3> = Vec::with_capacity(members.len());
        let mut rest_turns: Vec<Turn> = Vec::with_capacity(members.len());
        let mut pattern_offsets: Vec<Vec3> = Vec::with_capacity(members.len());
        let mut scales: Vec<f32> = Vec::with_capacity(members.len());
        let mut any_scaled = false;
        for (i, m) in members.iter().enumerate() {
            ids.push(i as u32);
            rest_places.push(sub(m.at, mid));
            rest_turns.push(turn_from_angles(m.yaw, m.pitch, m.roll));
            let m_seed = rendom_core::random::of_element(m.id().0, 1);
            let m_pat_off = rendom_core::piece::pattern_offset(m_seed);
            pattern_offsets.push(sub(m_pat_off, proto_pat_off));
            let s = m.size[0].max(m.size[1]).max(m.size[2]) / base_max;
            if (s - 1.0).abs() > 1e-4 {
                any_scaled = true;
            }
            scales.push(s);
            remove_names.insert(m.name.as_str().to_owned());
        }

        let mut table = Table::default()
            .with("id", Column::U32(ids))
            .with("rest_place", Column::Vec3(rest_places))
            .with("rest_turn", Column::Turn(rest_turns))
            .with("pattern_offset", Column::Vec3(pattern_offsets));
        if any_scaled {
            table = table.with("scale", Column::F32(scales));
        }
        let tf = TableFile {
            schema: rendom_scene::TABLE_SCHEMA.to_owned(),
            maker: TableMaker {
                script: "rendom scene faster".to_owned(),
                parameters: BTreeMap::from([("group".to_owned(), json!(group.copies_name))]),
                digest: Digest::of(group.signature.as_bytes()),
            },
            columns: table,
            shapes: Vec::new(),
        };
        let rtab_bytes = tf.to_rtab_bytes()?;
        let t_digest = Digest::of(&rtab_bytes);
        let short = &t_digest.to_string()[..8];
        let rtab_name = format!("{}.{short}.rtab", group.copies_name);
        let rtab_path = tables_dir.join(&rtab_name);
        tf.write_rtab(&rtab_path)?;
        let rel = rtab_path.strip_prefix(folder).unwrap_or(&rtab_path);

        let mut copy_obj = json!({
            "name": group.copies_name,
            "class": "free",
            "size_reason": format!("instanced copies of {}", group.model_name),
            "size": full,
            "at": mid,
            "look": first.look.as_str(),
            "casts": first.casts,
            "build": {
                "kind": "copies",
                "of": [group.model_name],
                "table": {
                    "file": shown(rel),
                    "digest": t_digest.to_string(),
                }
            }
        });
        if !first.seen.is_both() {
            copy_obj["seen"] = json!(first.seen);
        }
        new_copy_objs.push(copy_obj);
    }

    if let Some(objs) = doc.get_mut("objects").and_then(Value::as_array_mut) {
        objs.retain(|o| o["name"].as_str().is_none_or(|n| !remove_names.contains(n)));
        objs.extend(new_copy_objs);
    }
    let models = doc
        .as_object_mut()
        .expect("scene JSON root")
        .entry("models")
        .or_insert_with(|| Value::Object(Map::new()));
    if let Some(map) = models.as_object_mut() {
        for (k, v) in new_models {
            map.insert(k, v);
        }
    }
    Ok(())
}

/// Generates screen-sized light `.glb` versions for over-dense static meshes and near/far copy models.
#[allow(clippy::too_many_arguments)]
fn apply_light_versions(
    doc: &mut Value,
    scene: &Scene,
    mesh_targets: &[MeshLightTarget],
    copy_targets: &[CopyLodTarget],
    folder: &Path,
    asset_stem: &str,
    target_frame: [u32; 2],
    strikes: &Strikes,
) -> Result<(), Error> {
    let out_dir = folder.join("meshes").join(asset_stem);
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        Error::new(
            Failure::Engine,
            "faster.io",
            format!("cannot create {}: {e}", shown(&out_dir)),
            "check disk space",
        )
    })?;

    // 1. Over-dense static meshes: replace with screen-sized light GLB.
    for t in mesh_targets {
        let src_path = folder.join(&t.file);
        let bytes = Bytes::read(&src_path)?;
        let mesh = Mesh::of(&bytes)?;
        let mm = (t.max_error_um as f32 / 1000.0).max(0.1);
        let (light_mesh, report, _sampled) = auto_light(&mesh, t.target_triangles, mm)?;
        if report.output_triangles >= mesh.triangles.len() * 85 / 100 {
            continue;
        }
        let stem = Path::new(&t.file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mesh");
        let out_path = out_dir.join(format!("{stem}_light.glb"));
        write_model_glb(&out_path, &light_mesh)?;
        let new_bytes = Bytes::read(&out_path)?;
        let new_digest = rendom_mesh::digest(&new_bytes).to_string();
        let rel = shown(out_path.strip_prefix(folder).unwrap_or(&out_path));
        let targets_set: BTreeSet<&str> = t.objects.iter().map(String::as_str).collect();
        for obj in doc["objects"].as_array_mut().into_iter().flatten() {
            if obj["name"].as_str().is_some_and(|n| targets_set.contains(n)) {
                obj["build"]["file"] = json!(rel);
                obj["build"]["digest"] = json!(new_digest);
            }
        }
        if let Some(models) = doc.get_mut("models").and_then(Value::as_object_mut) {
            for arr in models.values_mut().filter_map(Value::as_array_mut) {
                for obj in arr {
                    if obj["build"]["file"].as_str() == Some(t.file.as_str()) {
                        obj["build"]["file"] = json!(rel);
                        obj["build"]["digest"] = json!(new_digest);
                    }
                }
            }
        }
    }

    // 2. Near/far variants for Build::Copies spanning near and far distances.
    if !copy_targets.is_empty() {
        let views = sample_camera_views(scene, strikes, target_frame);
        let tables_dir = folder.join("tables").join(asset_stem);
        std::fs::create_dir_all(&tables_dir).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
        })?;
        for ct in copy_targets {
            let Some(obj) = scene.object(&ct.copies_object) else { continue };
            let Build::Copies { table, .. } = &obj.build else { continue };
            let src_path = folder.join(&ct.file);
            let bytes = Bytes::read(&src_path)?;
            let mesh = Mesh::of(&bytes)?;
            let mm = (ct.far_error_um as f32 / 1000.0).max(0.2);
            let target_tris = (mesh.triangles.len() / 4).max(256);
            let (far_mesh, report, _) = auto_light(&mesh, target_tris, mm)?;
            if report.output_triangles >= mesh.triangles.len() * 75 / 100 {
                continue;
            }
            let far_model = format!("{}_far", ct.model_name);
            let stem = Path::new(&ct.file)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("mesh");
            let far_path = out_dir.join(format!("{stem}_far.glb"));
            write_model_glb(&far_path, &far_mesh)?;
            let new_bytes = Bytes::read(&far_path)?;
            let new_digest = rendom_mesh::digest(&new_bytes).to_string();
            let rel_glb = shown(far_path.strip_prefix(folder).unwrap_or(&far_path));

            // Clone model definition with far GLB.
            let Some(orig_model_arr) = doc["models"][&ct.model_name].as_array().cloned() else {
                continue;
            };
            let mut far_arr = orig_model_arr;
            if let Some(first) = far_arr.first_mut() {
                first["name"] = json!(format!("{far_model}_body"));
                first["build"]["file"] = json!(rel_glb);
                first["build"]["digest"] = json!(new_digest);
            }
            doc["models"][&far_model] = Value::Array(far_arr);

            // Assign variant 0 (near) or 1 (far) by minimum distance to the camera path.
            let split_m = ct.split_dist_mm as f32 / 1000.0;
            let places = table.vec3s("rest_place").unwrap_or_default();
            let variants: Vec<u32> = places
                .iter()
                .map(|&p| {
                    let wp = add(obj.at, p);
                    let d = views
                        .iter()
                        .map(|v| {
                            let dv = sub(wp, v.pos);
                            dot(dv, dv).sqrt()
                        })
                        .fold(f32::MAX, f32::min);
                    u32::from(d >= split_m)
                })
                .collect();
            let new_table = table.clone().with("variant", Column::U32(variants));
            let tf = TableFile {
                schema: rendom_scene::TABLE_SCHEMA.to_owned(),
                maker: TableMaker {
                    script: "rendom scene faster (near/far)".to_owned(),
                    parameters: BTreeMap::from([("object".to_owned(), json!(ct.copies_object))]),
                    digest: Digest::of(ct.copies_object.as_bytes()),
                },
                columns: new_table,
                shapes: Vec::new(),
            };
            let rtab_bytes = tf.to_rtab_bytes()?;
            let t_digest = Digest::of(&rtab_bytes);
            let short = &t_digest.to_string()[..8];
            let rtab_path = tables_dir.join(format!("{}_lod.{short}.rtab", ct.copies_object));
            tf.write_rtab(&rtab_path)?;
            let rel_tab = shown(rtab_path.strip_prefix(folder).unwrap_or(&rtab_path));

            for o in doc["objects"].as_array_mut().into_iter().flatten() {
                if o["name"].as_str() == Some(ct.copies_object.as_str()) {
                    o["build"]["of"] = json!([ct.model_name, far_model]);
                    o["build"]["table"] = json!({"file": rel_tab, "digest": t_digest.to_string()});
                }
            }
        }
    }
    Ok(())
}

/// Box-downsamples an RGBA8 image (converting sRGB channels through linear light if `srgb` is true,
/// or renormalizing tangent-space normals if `is_normal` is true).
fn resize_rgba8(src: &[u8], [sw, sh]: [u32; 2], [dw, dh]: [u32; 2], srgb: bool, is_normal: bool) -> Vec<u8> {
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 4];
    let to_lin = |u: u8| -> f32 {
        let x = f32::from(u) / 255.0;
        if srgb {
            if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        } else {
            x
        }
    };
    let from_lin = |v: f32| -> u8 {
        let c = v.clamp(0.0, 1.0);
        let y = if srgb {
            if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
        } else {
            c
        };
        (y * 255.0).round().clamp(0.0, 255.0) as u8
    };
    for y in 0..dh {
        let y0 = (u64::from(y) * u64::from(sh) / u64::from(dh)) as u32;
        let y1 = ((u64::from(y + 1) * u64::from(sh) / u64::from(dh)) as u32).max(y0 + 1).min(sh);
        for x in 0..dw {
            let x0 = (u64::from(x) * u64::from(sw) / u64::from(dw)) as u32;
            let x1 = ((u64::from(x + 1) * u64::from(sw) / u64::from(dw)) as u32).max(x0 + 1).min(sw);
            let mut acc = [0.0f32; 4];
            let mut cnt = 0.0f32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = 4 * (sy as usize * sw as usize + sx as usize);
                    if is_normal {
                        acc[0] += f32::from(src[i]) / 255.0 * 2.0 - 1.0;
                        acc[1] += f32::from(src[i + 1]) / 255.0 * 2.0 - 1.0;
                        acc[2] += f32::from(src[i + 2]) / 255.0 * 2.0 - 1.0;
                        acc[3] += f32::from(src[i + 3]) / 255.0;
                    } else {
                        acc[0] += to_lin(src[i]);
                        acc[1] += to_lin(src[i + 1]);
                        acc[2] += to_lin(src[i + 2]);
                        acc[3] += f32::from(src[i + 3]) / 255.0;
                    }
                    cnt += 1.0;
                }
            }
            let di = 4 * (y as usize * dw as usize + x as usize);
            if is_normal {
                let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt().max(1e-6);
                out[di] = ((acc[0] / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[di + 1] = ((acc[1] / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[di + 2] = ((acc[2] / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[di + 3] = ((acc[3] / cnt) * 255.0).round().clamp(0.0, 255.0) as u8;
            } else {
                out[di] = from_lin(acc[0] / cnt);
                out[di + 1] = from_lin(acc[1] / cnt);
                out[di + 2] = from_lin(acc[2] / cnt);
                out[di + 3] = ((acc[3] / cnt) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn apply_resize_textures(
    doc: &mut Value,
    mesh_targets: &[MeshTexTarget],
    look_targets: &[LookTexTarget],
    folder: &Path,
    asset_stem: &str,
) -> Result<(), Error> {
    if !mesh_targets.is_empty() {
        let out_dir = folder.join("meshes").join(asset_stem);
        std::fs::create_dir_all(&out_dir).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
        })?;
        for t in mesh_targets {
            let src_path = folder.join(&t.file);
            let bytes = Bytes::read(&src_path)?;
            let mut mesh = Mesh::of(&bytes)?;
            let normal_pics: BTreeSet<u32> = mesh
                .materials
                .iter()
                .filter_map(|m| m.normal_picture.map(|(p, _)| p.picture))
                .collect();
            let srgb_pics: BTreeSet<u32> = mesh
                .materials
                .iter()
                .flat_map(|m| [m.colour_picture.map(|p| p.picture), m.glow_picture.map(|p| p.picture)])
                .flatten()
                .collect();
            for (idx, pic) in mesh.pictures.iter_mut().enumerate() {
                let [w, h] = pic.size;
                let max_d = w.max(h);
                if max_d > t.target_dim {
                    let scale = t.target_dim as f64 / max_d as f64;
                    let nw = ((w as f64 * scale).round() as u32).max(1);
                    let nh = ((h as f64 * scale).round() as u32).max(1);
                    let is_nrm = normal_pics.contains(&(idx as u32));
                    let is_srgb = srgb_pics.contains(&(idx as u32)) && !is_nrm;
                    pic.pixels = resize_rgba8(&pic.pixels, [w, h], [nw, nh], is_srgb, is_nrm);
                    pic.size = [nw, nh];
                }
            }
            let stem = Path::new(&t.file)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("mesh");
            let out_path = out_dir.join(format!("{stem}_tex{}.glb", t.target_dim));
            write_model_glb(&out_path, &mesh)?;
            let new_bytes = Bytes::read(&out_path)?;
            let new_digest = rendom_mesh::digest(&new_bytes).to_string();
            let rel = shown(out_path.strip_prefix(folder).unwrap_or(&out_path));
            let set: BTreeSet<&str> = t.objects.iter().map(String::as_str).collect();
            for obj in doc["objects"].as_array_mut().into_iter().flatten() {
                if obj["name"].as_str().is_some_and(|n| set.contains(n)) {
                    obj["build"]["file"] = json!(rel);
                    obj["build"]["digest"] = json!(new_digest);
                }
            }
            if let Some(models) = doc.get_mut("models").and_then(Value::as_object_mut) {
                for arr in models.values_mut().filter_map(Value::as_array_mut) {
                    for obj in arr {
                        if obj["build"]["file"].as_str() == Some(t.file.as_str()) {
                            obj["build"]["file"] = json!(rel);
                            obj["build"]["digest"] = json!(new_digest);
                        }
                    }
                }
            }
        }
    }
    if !look_targets.is_empty() {
        let pic_dir = folder.join("pictures").join(asset_stem);
        std::fs::create_dir_all(&pic_dir).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
        })?;
        for lt in look_targets {
            let src_path = folder.join(&lt.source);
            let img = read_png(&src_path).map_err(of_output)?;
            let sz = img.size();
            let max_d = sz.width.max(sz.height);
            if max_d <= lt.target_dim {
                continue;
            }
            let sc = lt.target_dim as f64 / max_d as f64;
            let nw = ((sz.width as f64 * sc).round() as u32).max(1);
            let nh = ((sz.height as f64 * sc).round() as u32).max(1);
            let (sw, sh, rgb8) = image_to_srgb_rgb8_bytes(&img)
                .map_err(|e| Error::new(Failure::Engine, "faster.image", e.to_string(), "retry"))?;
            let resized = resize_rgb8(&rgb8, sw, sh, nw, nh);
            let out_img = Image::from_u8(
                Extent2D::new(nw, nh).unwrap(),
                PixelFormat::Rgb8,
                ColorSpace::Srgb,
                resized,
            )
            .map_err(|e| Error::new(Failure::Engine, "faster.image", e.to_string(), "retry"))?;
            let out_path = pic_dir.join(format!("{}_tex{}.png", lt.look, lt.target_dim));
            let file = File::create(&out_path).map_err(|e| {
                Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
            })?;
            encode_png_to_writer(
                BufWriter::new(file),
                &out_img,
                PngWriteOptions {
                    compression: PngCompression::Fast,
                    sync_to_disk: false,
                },
                Some(&out_path),
            )
            .map_err(of_output)?;
            let rel = shown(out_path.strip_prefix(folder).unwrap_or(&out_path));
            if let Some(look) = doc["looks"].get_mut(&lt.look) {
                if let Some(arr) = look.get_mut("picture").and_then(Value::as_array_mut) {
                    if let Some(first) = arr.first_mut() {
                        first["source"] = json!(rel);
                    }
                } else if let Some(obj) = look.get_mut("picture").and_then(Value::as_object_mut) {
                    obj.insert("source".into(), json!(rel));
                }
            }
        }
    }
    Ok(())
}

fn apply_dedup_moments(
    doc: &mut Value,
    targets: &[MomentDedupTarget],
    folder: &Path,
    asset_stem: &str,
) -> Result<(), Error> {
    let out_dir = folder.join("meshes").join(asset_stem);
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
    })?;
    for t in targets {
        let src_path = folder.join(&t.file);
        let bytes = Bytes::read(&src_path)?;
        let mesh = Mesh::of(&bytes)?;
        let tol = t.tol_um as f32 / 1e6;
        let mut kept_indices = vec![0usize];
        let mut prev = 0usize;
        for cur in 1..mesh.moments.len() {
            if !moments_similar(&mesh, prev, cur, tol) {
                kept_indices.push(cur);
                prev = cur;
            }
        }
        if kept_indices.len() >= mesh.moments.len() {
            continue;
        }
        let mut form_meshes: Vec<rendom_form::Mesh> = Vec::with_capacity(kept_indices.len());
        let mut ticks: Vec<i64> = Vec::with_capacity(kept_indices.len());
        for &mi in &kept_indices {
            let m = mesh.moments[mi];
            ticks.push(m.tick.0);
            let mut fm = rendom_form::Mesh::default();
            let mut map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            let has_pat = !mesh.patterns.is_empty();
            for tri in &mesh.triangles[m.first as usize..(m.first + m.count) as usize] {
                let mut out_tri = [0u32; 3];
                for k in 0..3 {
                    let old_idx = tri[k];
                    let new_idx = *map.entry(old_idx).or_insert_with(|| {
                        let id = fm.places.len() as u32;
                        let c = mesh.corners[old_idx as usize];
                        fm.places.push(c.place);
                        fm.normals.push(c.normal);
                        if has_pat {
                            fm.patterns.push(mesh.patterns[old_idx as usize]);
                        }
                        id
                    });
                    out_tri[k] = new_idx;
                }
                fm.corners.push(out_tri);
            }
            form_meshes.push(fm);
        }
        let mut extras = rendom_form::Extras::new();
        extras.insert("box".into(), json!(mesh.bounds));
        if ticks.len() > 1 {
            extras.insert("ticks".into(), json!(ticks));
        }
        let stem = Path::new(&t.file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mesh");
        let glb_bytes = rendom_form::write_glb(stem, &form_meshes, &extras);
        let new_digest = Digest::of(&glb_bytes).to_string();
        let out_path = out_dir.join(format!("{stem}_dedup.glb"));
        std::fs::write(&out_path, &glb_bytes).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
        })?;
        let rel = shown(out_path.strip_prefix(folder).unwrap_or(&out_path));
        let set: BTreeSet<&str> = t.objects.iter().map(String::as_str).collect();
        for obj in doc["objects"].as_array_mut().into_iter().flatten() {
            if obj["name"].as_str().is_some_and(|n| set.contains(n)) {
                obj["build"]["file"] = json!(rel);
                obj["build"]["digest"] = json!(new_digest);
                if ticks.len() > 1 {
                    obj["build"]["ticks"] = json!(ticks);
                } else if let Some(b) = obj["build"].as_object_mut() {
                    b.remove("ticks");
                }
            }
        }
    }
    Ok(())
}

/// Writes the visual proof sheet: Before | After | Diff (x8) | Worst Spot 1:1 (Before / After / Diff).
fn write_proof_sheet(
    path: &Path,
    before: &FrameSnap,
    after: &FrameSnap,
    diff: &FrameDiff,
    headline: &str,
) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check permissions")
        })?;
    }
    let [w, h] = before.size;
    let panel_w = 480u32.min(w);
    let panel_h = ((u64::from(h) * u64::from(panel_w)) / u64::from(w.max(1))) as u32;
    let panel_h = panel_h.max(120);
    let pad = 16u32;
    let header_h = 56u32;
    let crop_side = panel_w.min(panel_h).min(240).max(96);
    let total_w = pad * 5 + panel_w * 3 + crop_side;
    let total_h = header_h + pad * 2 + panel_h.max(crop_side * 2 + pad);

    let bg: Rgb = [18, 22, 28];
    let header_bg: Rgb = [12, 16, 22];
    let text_main: Rgb = [240, 244, 250];
    let accent: Rgb = [245, 184, 65];
    let border: Rgb = [68, 78, 94];

    let mut canvas = Canvas::new(total_w, total_h, bg)?;
    canvas.fill_rect(0, 0, total_w as i32, header_h as i32, header_bg);
    draw_text(&mut canvas, pad as i32, 10, headline, 16.0, text_main, true);
    draw_text(
        &mut canvas,
        pad as i32,
        34,
        &format!(
            "frame {} | RMS {:.2}/255 | worst patch {:.2}/255 | peak {:.0}/255 at ({:.0}%, {:.0}%)",
            diff.frame, diff.rms_255, diff.worst_patch_255, diff.max_pixel_255, diff.peak_pct[0], diff.peak_pct[1]
        ),
        12.0,
        accent,
        false,
    );

    // Build x8 amplified diff image at full resolution then scale to panel size.
    let mut diff_rgb = vec![0u8; before.srgb_u8.len()];
    for i in 0..diff_rgb.len() {
        let d = (i32::from(before.srgb_u8[i]) - i32::from(after.srgb_u8[i])).abs() * 8;
        diff_rgb[i] = d.min(255) as u8;
    }

    let before_p = resize_rgb8(&before.srgb_u8, w, h, panel_w, panel_h);
    let after_p = resize_rgb8(&after.srgb_u8, w, h, panel_w, panel_h);
    let diff_p = resize_rgb8(&diff_rgb, w, h, panel_w, panel_h);

    let y0 = header_h + pad;
    let xs = [pad, pad * 2 + panel_w, pad * 3 + panel_w * 2];
    for ((&x, pixels), label) in xs
        .iter()
        .zip([&before_p, &after_p, &diff_p])
        .zip(["BEFORE", "AFTER", "DIFF x8"])
    {
        canvas.blit_rgb8_resized(pixels, panel_w, panel_h, x as i32, y0 as i32, panel_w, panel_h);
        canvas.stroke_rect_inside(x as i32, y0 as i32, panel_w as i32, panel_h as i32, 1, border);
        draw_text_pill(
            &mut canvas,
            (x + 6) as i32,
            (y0 + 6) as i32,
            label,
            12.0,
            text_main,
            header_bg,
            Some(border),
            6,
            3,
            true,
        );
    }

    // 1:1 worst-spot crop (top: BEFORE 1:1, bottom: AFTER 1:1).
    let cx = diff.peak_xy[0];
    let cy = diff.peak_xy[1];
    let half = crop_side / 2;
    let x_start = cx.saturating_sub(half).min(w.saturating_sub(crop_side));
    let y_start = cy.saturating_sub(half).min(h.saturating_sub(crop_side));
    let cw = crop_side.min(w);
    let ch = crop_side.min(h);
    let crop_bytes = |src: &[u8]| -> Vec<u8> {
        let mut out = vec![0u8; (cw as usize) * (ch as usize) * 3];
        for row in 0..ch {
            let src_off = ((y_start + row) as usize * w as usize + x_start as usize) * 3;
            let dst_off = row as usize * cw as usize * 3;
            out[dst_off..dst_off + cw as usize * 3]
                .copy_from_slice(&src[src_off..src_off + cw as usize * 3]);
        }
        out
    };
    let crop_x = pad * 4 + panel_w * 3;
    let crop_before = crop_bytes(&before.srgb_u8);
    let crop_after = crop_bytes(&after.srgb_u8);
    canvas.blit_rgb8_resized(&crop_before, cw, ch, crop_x as i32, y0 as i32, cw, ch);
    canvas.stroke_rect_inside(crop_x as i32, y0 as i32, cw as i32, ch as i32, 1, accent);
    draw_text_pill(
        &mut canvas,
        (crop_x + 6) as i32,
        (y0 + 6) as i32,
        "WORST 1:1 BEFORE",
        11.0,
        text_main,
        header_bg,
        Some(accent),
        5,
        3,
        true,
    );

    let y1 = y0 + ch + pad;
    canvas.blit_rgb8_resized(&crop_after, cw, ch, crop_x as i32, y1 as i32, cw, ch);
    canvas.stroke_rect_inside(crop_x as i32, y1 as i32, cw as i32, ch as i32, 1, accent);
    draw_text_pill(
        &mut canvas,
        (crop_x + 6) as i32,
        (y1 + 6) as i32,
        "WORST 1:1 AFTER",
        11.0,
        text_main,
        header_bg,
        Some(accent),
        5,
        3,
        true,
    );

    let img = canvas.into_image()?;
    write_sheet_png(&img, path)
}

fn parse_take_filter(raw: Option<&str>) -> Option<Vec<String>> {
    raw.map(|s| {
        s.split(',')
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| !p.is_empty())
            .collect()
    })
}

fn step_selected(step: &PlannedStep, filter: Option<&[String]>) -> bool {
    let Some(list) = filter else { return true };
    let idx_str = step.index.to_string();
    let slug = step.kind.slug();
    list.iter().any(|item| item == &idx_str || item == slug)
}

fn answer(words: &Words) -> Answer {
    let [] = words.exactly("no positional words")?;
    let started = Instant::now();
    let source = words.scene();
    let folder = source
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (default_out, asset_stem) = default_faster_paths(&source);

    // Handle `--undo` cleanly for both in-place revisions and beside-source files.
    if words.has("--undo") {
        if words.has("--in-place") || words.get("--by").is_some() {
            let by = words.get("--by").ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "cli.no_name",
                    "--undo on an in-place revision needs --by NAME",
                    "pass --by NAME matching the revision author",
                )
            })?;
            let store = SceneStore::open(&source).by(by);
            let opts = MutateOptions::default();
            let res = store.undo(None, &opts, &NoopHook).map_err(of_store)?;
            return Ok((
                tidy(json!({
                    "undone": true,
                    "mode": "revision",
                    "rev": res.rev,
                    "scene": shown(&source),
                })),
                vec![format!("rendom scene show --scene {}", quoted(&shown(&source)))],
            ));
        }
        let target = words.get("--out").map(PathBuf::from).unwrap_or(default_out);
        if target.exists() {
            std::fs::remove_file(&target).map_err(|e| {
                Error::new(Failure::Engine, "faster.io", e.to_string(), "check file permissions")
            })?;
            return Ok((
                tidy(json!({
                    "undone": true,
                    "mode": "file",
                    "removed": shown(&target),
                    "source_untouched": shown(&source),
                })),
                vec![format!("rendom scene show --scene {}", quoted(&shown(&source)))],
            ));
        }
        return Err(Error::new(
            Failure::NotFound,
            "faster.nothing_to_undo",
            format!("{} does not exist", shown(&target)),
            "pass --by NAME to undo an in-place revision, or --out FILE",
        ));
    }

    let in_place = words.has("--in-place");
    let by = words.get("--by");
    if in_place && by.is_none() {
        return Err(Error::new(
            Failure::Usage,
            "cli.no_name",
            "--in-place requires --by NAME so the change is one undoable revision",
            "add --by NAME, or omit --in-place to write a new file beside the source",
        ));
    }

    let strikes = words.strikes()?;
    let loaded = load::scene(&source, || Ok(strikes.clone()))?;
    let source_scene = loaded.scene;
    let time_path = words.get("--time").map(PathBuf::from);
    let time = film_time(&source, time_path.as_deref(), words.usage, &source_scene)?;
    if let Some(error) = Error::all(source_scene.check_time(&time)) {
        return Err(error);
    }

    let target_frame = match words.get("--for") {
        Some(text) => parse_for_size(text, words.usage)?,
        None => source_scene.frame,
    };
    let budget_ms = words
        .get("--budget")
        .map(|t| parse_budget_ms(t, words.usage))
        .transpose()?;
    let quality_name = words.get("--quality").unwrap_or("fast");
    let mut quality = resolve_quality(Some(quality_name), None)?.for_frame(target_frame);
    if quality.way == Way::Full && quality_name == "look" {
        quality.samples = quality.samples.min(16);
    }
    let is_fast = quality.way == Way::Fast;
    let take_filter = parse_take_filter(words.get("--take"));

    let raw_text = std::fs::read_to_string(&source).map_err(|e| {
        Error::new(Failure::NotFound, "scene.missing", format!("{}: {e}", shown(&source)), "pass --scene FILE")
    })?;
    let raw_val: Value = serde_json::from_str(raw_text.trim_start_matches('\u{feff}')).map_err(|e| {
        Error::new(Failure::Refused, "scene.invalid_json", e.to_string(), "fix scene JSON")
    })?;
    let mut working_val = if rendom_parts::is_written(&raw_val) || load::has_presets(&raw_val) {
        json!(source_scene)
    } else {
        raw_val
    };
    working_val["frame"] = json!(target_frame);

    let mut working_scene = source_scene.clone();
    working_scene.frame = target_frame;

    // --- 1. LOOK ---
    let look = analyze_scene(&working_scene, &working_val, &time.strikes, folder, target_frame, &quality)?;
    let plan_json: Vec<Value> = look
        .plan
        .iter()
        .map(|s| {
            json!({
                "step": s.index,
                "kind": s.kind.slug(),
                "title": s.title,
                "detail": s.detail,
                "est_ms": (s.est_ms * 100.0).round() / 100.0,
                "est_mb": (s.est_mb * 100.0).round() / 100.0,
                "selected": step_selected(s, take_filter.as_deref()),
            })
        })
        .collect();

    if words.has("--dry-run") {
        let data = json!({
            "dry_run": true,
            "for": target_frame,
            "quality": quality_name,
            "budget_ms": budget_ms,
            "look": {
                "lines": look.lines,
                "findings": look.findings,
            },
            "plan": plan_json,
            "needs_person": look.needs_person,
            "before": {
                "asset_mb": (look.asset_mb * 100.0).round() / 100.0,
                "triangles": look.total_triangles,
                "objects": working_scene.objects.len(),
                "fields": look.field_count,
                "hidden": look.hidden_count,
            },
            "seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        });
        return Ok((tidy(data), vec![words.again("scene faster", "--dry-run")]));
    }

    // --- 2. DO + 3. PROVE ---
    let check_frames = pick_check_frames(&working_scene, &time, 3)?;
    let gpu = open_gpu()?;
    let (base_gpu_ms, base_wall_ms, base_snaps) =
        capture_baseline(&gpu, &working_scene, &time, folder, &quality, &check_frames)?;
    let base_mb = look.asset_mb;
    let base_tris = look.total_triangles;
    let base_objs = working_scene.objects.len();
    let base_fields = look.field_count;
    drop(gpu);

    let mut cur_gpu_ms = base_gpu_ms;
    let mut cur_wall_ms = base_wall_ms;
    let mut cur_mb = base_mb;
    let mut cur_snaps: Option<Vec<FrameSnap>> = None;
    let mut done_steps: Vec<Value> = Vec::new();
    let mut reverted_steps: Vec<Value> = Vec::new();
    let mut needs_person = look.needs_person;

    let selected_steps: Vec<&PlannedStep> = look
        .plan
        .iter()
        .filter(|s| step_selected(s, take_filter.as_deref()))
        .collect();

    let proof_dir = words
        .get("--proof")
        .map(PathBuf::from)
        .unwrap_or_else(|| folder.join("faster_proof"));

    for step in selected_steps {
        if let Some(budget) = budget_ms
            && cur_gpu_ms <= budget
        {
            log(
                "faster",
                format!(
                    "budget {:.1} ms already met ({:.2} ms); stopping before step {}: {}",
                    budget, cur_gpu_ms, step.index, step.title
                ),
            );
            break;
        }
        log("faster", format!("step {} ({}): {}", step.index, step.kind.slug(), step.title));
        let candidate_val = match apply_step(
            step,
            &working_val,
            &working_scene,
            &source,
            time_path.as_deref(),
            folder,
            &asset_stem,
            target_frame,
            &time.strikes,
        ) {
            Ok(v) => v,
            Err(err) => {
                reverted_steps.push(json!({
                    "step": step.index,
                    "kind": step.kind.slug(),
                    "title": step.title,
                    "reason": format!("step failed: {}", err.message),
                    "would_save_ms": step.est_ms,
                    "would_save_mb": step.est_mb,
                }));
                continue;
            }
        };
        if candidate_val == working_val {
            continue;
        }
        let candidate_loaded = match load::scene_from_value(&candidate_val, &source, || Ok(time.strikes.clone())) {
            Ok(l) => l,
            Err(err) => {
                reverted_steps.push(json!({
                    "step": step.index,
                    "kind": step.kind.slug(),
                    "title": step.title,
                    "reason": format!("scene validation refused change: {}", err.message),
                    "would_save_ms": step.est_ms,
                    "would_save_mb": step.est_mb,
                }));
                continue;
            }
        };
        let mut candidate_scene = candidate_loaded.scene;
        candidate_scene.frame = target_frame;
        let cand_mb = asset_size_mb(&candidate_scene, folder);

        // Alternate old and new on the GPU, then prove against baseline snaps.
        let gpu = open_gpu()?;
        let (old_ms, new_ms, _old_w, new_w, cand_snaps) = measure_alternating(
            &gpu,
            &working_scene,
            &candidate_scene,
            &time,
            folder,
            &quality,
            &check_frames,
        )?;
        drop(gpu);

        let diffs: Vec<FrameDiff> = base_snaps
            .iter()
            .zip(&cand_snaps)
            .map(|(b, a)| compare_snaps(b, a, is_fast))
            .collect();
        let worst = diffs
            .iter()
            .max_by(|a, b| a.worst_patch_255.total_cmp(&b.worst_patch_255))
            .cloned()
            .unwrap();
        let saved_ms = old_ms - new_ms;
        let saved_mb = cur_mb - cand_mb;

        if worst.visible {
            log(
                "faster",
                format!(
                    "REVERT step {} ({}): visible difference {:.2}/255 (RMS {:.2}/255) at ({:.0}%, {:.0}%); would have saved {:.2} ms, {:.1} MB",
                    step.index,
                    step.kind.slug(),
                    worst.worst_patch_255,
                    worst.rms_255,
                    worst.peak_pct[0],
                    worst.peak_pct[1],
                    saved_ms,
                    saved_mb
                ),
            );
            let rev_proof = proof_dir.join(format!(
                "step_{}_{}_reverted.png",
                step.index,
                step.kind.slug()
            ));
            if let (Some(b_snap), Some(a_snap)) = (
                base_snaps.iter().find(|s| s.frame == worst.frame),
                cand_snaps.iter().find(|s| s.frame == worst.frame),
            ) {
                let _ = write_proof_sheet(
                    &rev_proof,
                    b_snap,
                    a_snap,
                    &worst,
                    &format!("REVERTED step {}: {}", step.index, step.title),
                );
            }
            reverted_steps.push(json!({
                "step": step.index,
                "kind": step.kind.slug(),
                "title": step.title,
                "reason": "visible difference in picture",
                "worst_patch_255": (f64::from(worst.worst_patch_255) * 100.0).round() / 100.0,
                "rms_255": (f64::from(worst.rms_255) * 100.0).round() / 100.0,
                "at_pct": [worst.peak_pct[0].round(), worst.peak_pct[1].round()],
                "frame": worst.frame,
                "would_save_ms": (saved_ms * 100.0).round() / 100.0,
                "would_save_mb": (saved_mb * 100.0).round() / 100.0,
                "proof": shown(&rev_proof),
            }));
            if saved_ms > 0.5 || saved_mb > 5.0 {
                needs_person.push(format!(
                    "{} would save {:.1} ms / {:.1} MB but changed the picture by {:.1}/255 at ({:.0}%, {:.0}%)",
                    step.title, saved_ms, saved_mb, worst.worst_patch_255, worst.peak_pct[0], worst.peak_pct[1]
                ));
            }
            continue;
        }

        // Keep-only-if-improved gate: never keep a step that neither speeds up drawing nor saves memory
        // (except steps asked for by name with `--take`: the picture is equal, the measured times are told, and a busy
        // card must not decide in place of the person who asked).
        let improved = saved_ms > 0.05 || saved_mb > 0.5;
        let explicitly_requested = take_filter.is_some();
        if !improved && !explicitly_requested {
            log(
                "faster",
                format!(
                    "REVERT step {} ({}): did not improve time or memory ({:+.2} ms, {:+.1} MB)",
                    step.index,
                    step.kind.slug(),
                    -saved_ms,
                    -saved_mb
                ),
            );
            reverted_steps.push(json!({
                "step": step.index,
                "kind": step.kind.slug(),
                "title": step.title,
                "reason": "did not improve time or memory",
                "would_save_ms": (saved_ms * 100.0).round() / 100.0,
                "would_save_mb": (saved_mb * 100.0).round() / 100.0,
            }));
            continue;
        }

        // Accept step!
        log(
            "faster",
            format!(
                "KEEP step {} ({}): {:.2} -> {:.2} ms ({:+.2} ms), {:.1} -> {:.1} MB; max patch {:.2}/255",
                step.index,
                step.kind.slug(),
                old_ms,
                new_ms,
                -saved_ms,
                cur_mb,
                cand_mb,
                worst.worst_patch_255
            ),
        );
        working_val = candidate_val;
        working_scene = candidate_scene;
        cur_gpu_ms = new_ms;
        cur_wall_ms = new_w;
        cur_mb = cand_mb;
        cur_snaps = Some(cand_snaps);
        done_steps.push(json!({
            "step": step.index,
            "kind": step.kind.slug(),
            "title": step.title,
            "ms_before": (old_ms * 100.0).round() / 100.0,
            "ms_after": (new_ms * 100.0).round() / 100.0,
            "saved_ms": (saved_ms * 100.0).round() / 100.0,
            "mb_before": (cur_mb + saved_mb).max(0.0),
            "mb_after": (cur_mb * 100.0).round() / 100.0,
            "saved_mb": (saved_mb * 100.0).round() / 100.0,
            "rms_255": (f64::from(worst.rms_255) * 100.0).round() / 100.0,
            "worst_patch_255": (f64::from(worst.worst_patch_255) * 100.0).round() / 100.0,
        }));
    }

    // Final alternating measurement (old and new by turns on the same warm quiet card) when any step was kept.
    let (final_before_gpu_ms, final_after_gpu_ms, final_before_wall_ms, final_after_wall_ms, final_snaps) =
        if !done_steps.is_empty() {
            let gpu = open_gpu()?;
            let mut orig_sized = source_scene.clone();
            orig_sized.frame = target_frame;
            let (bg, ag, bw, aw, snaps) = measure_alternating(
                &gpu,
                &orig_sized,
                &working_scene,
                &time,
                folder,
                &quality,
                &check_frames,
            )?;
            drop(gpu);
            (bg, ag, bw, aw, snaps)
        } else {
            let snaps = cur_snaps.unwrap_or_else(|| {
                base_snaps
                    .iter()
                    .map(|s| FrameSnap {
                        frame: s.frame,
                        size: s.size,
                        srgb_u8: s.srgb_u8.clone(),
                    })
                    .collect()
            });
            (base_gpu_ms, cur_gpu_ms, base_wall_ms, cur_wall_ms, snaps)
        };
    let base_gpu_ms = final_before_gpu_ms;
    let cur_gpu_ms = final_after_gpu_ms;
    let base_wall_ms = final_before_wall_ms;
    let cur_wall_ms = final_after_wall_ms;
    let final_diffs: Vec<FrameDiff> = base_snaps
        .iter()
        .zip(&final_snaps)
        .map(|(b, a)| compare_snaps(b, a, is_fast))
        .collect();
    let (worst_idx, worst_final) = final_diffs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.worst_patch_255.total_cmp(&b.worst_patch_255))
        .unwrap();

    let proof_path = proof_dir.join(format!("{asset_stem}_proof.png"));
    let headline = format!(
        "{}: {:.1} ms -> {:.1} ms | {:.1} MB -> {:.1} MB",
        source_scene.name, base_gpu_ms, cur_gpu_ms, base_mb, cur_mb
    );
    write_proof_sheet(
        &proof_path,
        &base_snaps[worst_idx],
        &final_snaps[worst_idx],
        worst_final,
        &headline,
    )?;

    // Write output: either ONE atomic revision in-place OR a new file beside source (source untouched).
    let (out_scene_path, undo_cmd, rev_opt) = if in_place {
        let author = by.expect("checked above");
        let store = SceneStore::open(&source).by(author);
        let mut ops = Vec::new();
        if let Some(map) = working_val.as_object() {
            for key in ["frame", "speed", "film", "objects", "models", "looks"] {
                if let Some(v) = map.get(key) {
                    ops.push(SceneOp::Set {
                        path: key.to_owned(),
                        value: v.clone(),
                    });
                }
            }
        }
        let opts = MutateOptions::default();
        let res = store.apply(&ops, &opts, &NoopHook).map_err(of_store)?;
        (
            source.clone(),
            format!(
                "rendom scene undo --by {} --scene {}",
                quoted(author),
                quoted(&shown(&source))
            ),
            Some(res.rev),
        )
    } else {
        let out_path = words.get("--out").map(PathBuf::from).unwrap_or(default_out);
        let bytes = serde_json::to_vec_pretty(&working_val).expect("scene JSON");
        let tmp = out_path.with_extension(format!("part{}", std::process::id()));
        std::fs::write(&tmp, &bytes).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check disk space")
        })?;
        rendom_files::replace(&tmp, &out_path).map_err(|e| {
            Error::new(Failure::Engine, "faster.io", e.to_string(), "check permissions")
        })?;
        (
            out_path.clone(),
            format!(
                "rendom scene faster --undo --scene {} --out {}",
                quoted(&shown(&source)),
                quoted(&shown(&out_path))
            ),
            None,
        )
    };

    let after_fields = working_scene
        .objects
        .iter()
        .filter(|o| !o.hidden && matches!(o.build, Build::Field { .. }))
        .count();
    let summary = format!(
        "was {:.1} ms, now {:.1} ms ({:+.1}%); {:.1} MB -> {:.1} MB; {} step(s) kept, {} taken back; picture unchanged (worst patch {:.2}/255, RMS {:.2}/255)",
        base_gpu_ms,
        cur_gpu_ms,
        100.0 * (cur_gpu_ms - base_gpu_ms) / base_gpu_ms.max(1e-6),
        base_mb,
        cur_mb,
        done_steps.len(),
        reverted_steps.len(),
        worst_final.worst_patch_255,
        worst_final.rms_255,
    );

    let data = json!({
        "summary": summary,
        "scene": shown(&out_scene_path),
        "source_untouched": !in_place,
        "rev": rev_opt,
        "for": target_frame,
        "quality": quality_name,
        "budget_ms": budget_ms,
        "budget_met": budget_ms.map(|b| cur_gpu_ms <= b),
        "before": {
            "gpu_ms": (base_gpu_ms * 100.0).round() / 100.0,
            "wall_ms": (base_wall_ms * 100.0).round() / 100.0,
            "asset_mb": (base_mb * 100.0).round() / 100.0,
            "triangles": base_tris,
            "objects": base_objs,
            "fields": base_fields,
        },
        "after": {
            "gpu_ms": (cur_gpu_ms * 100.0).round() / 100.0,
            "wall_ms": (cur_wall_ms * 100.0).round() / 100.0,
            "asset_mb": (cur_mb * 100.0).round() / 100.0,
            "objects": working_scene.objects.len(),
            "models": working_scene.models.len(),
            "fields": after_fields,
        },
        "picture": {
            "frames_checked": check_frames,
            "same": !worst_final.visible,
            "rms_255": (f64::from(worst_final.rms_255) * 100.0).round() / 100.0,
            "mean_abs_255": (f64::from(worst_final.mean_abs_255) * 100.0).round() / 100.0,
            "worst_patch_255": (f64::from(worst_final.worst_patch_255) * 100.0).round() / 100.0,
            "max_pixel_255": worst_final.max_pixel_255.round(),
            "worst_frame": worst_final.frame,
            "worst_at_pct": [worst_final.peak_pct[0].round(), worst_final.peak_pct[1].round()],
        },
        "look": {
            "lines": look.lines,
            "findings": look.findings,
        },
        "done": done_steps,
        "reverted": reverted_steps,
        "needs_person": needs_person,
        "proof": shown(&proof_path),
        "undo": undo_cmd,
        "seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    });
    let next = vec![
        format!("rendom frame --scene {} --at 0f", quoted(&shown(&out_scene_path))),
        undo_cmd,
    ];
    Ok((tidy(data), next))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_snaps_catches_visible_change_and_passes_identical() {
        let w = 64u32;
        let h = 64u32;
        let a = FrameSnap {
            frame: 0,
            size: [w, h],
            srgb_u8: vec![100u8; (w * h * 3) as usize],
        };
        let same = compare_snaps(&a, &a, true);
        assert!(!same.visible && same.rms_255 == 0.0 && same.worst_patch_255 == 0.0);

        let mut b_px = a.srgb_u8.clone();
        // Paint a 16x16 bright square in the top-left corner
        for y in 0..16 {
            for x in 0..16 {
                let i = 3 * (y * w as usize + x);
                b_px[i] = 160;
                b_px[i + 1] = 160;
                b_px[i + 2] = 160;
            }
        }
        let b = FrameSnap {
            frame: 0,
            size: [w, h],
            srgb_u8: b_px,
        };
        let diff = compare_snaps(&a, &b, true);
        assert!(diff.visible, "expected visible diff, got {diff:?}");
        assert!(diff.worst_patch_255 > 50.0);
    }

    #[test]
    fn parse_for_and_budget_variants() {
        assert_eq!(parse_for_size("4k", "").unwrap(), [3840, 2160]);
        assert_eq!(parse_for_size("1080p", "").unwrap(), [1920, 1080]);
        assert_eq!(parse_for_size("1280x720", "").unwrap(), [1280, 720]);
        assert!((parse_budget_ms("16ms", "").unwrap() - 16.0).abs() < 1e-6);
        assert!((parse_budget_ms("0.5s", "").unwrap() - 500.0).abs() < 1e-6);
    }
}
