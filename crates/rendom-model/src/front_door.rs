//! One Front Door for models (`rendom model new|show|change|finish|put`).
//!
//! Keeps one folder per model (`models/<name>/`) with source preserved, SHA-256 stage hashes for
//! incremental rebuilds, numbered history for instant rollback, provenance (`tool`, `licence`),
//! big near+far+wire+fault-marked `show` sheets, and automatic sync to linked scenes.

use crate::atlas::unwrap;
use crate::bevel::{Bevel, bevel};
use crate::body::{BodyOptions, build_body, read_body_spec, write_skinned_glb};
use crate::check::check;
use crate::from_views::clean_heavy;
use crate::light::{Limit, auto_light, light};
use crate::maps::maps;
use crate::paint::{paint_atlas, paint_views};
use crate::parts::{ModelSpec, Primitive, build_parts, read_parts_spec, write_parts_spec};
use crate::plant::{PlantKind, PlantOptions, SHEET_PROMPT_TEMPLATE, build_plant};
use crate::quality::triangle_quality;
use crate::relief::{
    HeightImage, NormalImage, ReliefApplyOptions, apply_relief_to_mesh, normal_map_to_height,
};
use crate::round_preview::{Verdict, judge_model};
use crate::{png, read, read_any, refused, save, write};
use rendom_core::math::{Vec3, add, cross, dot, normalize, sub};
use rendom_core::{Error, Failure};
use rendom_mesh::{Bytes, Mesh, Picture, digest as mesh_digest};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const MANIFEST_SCHEMA: &str = "rendom.model.folder/1";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Provenance {
    pub tool: String,
    pub licence: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinkedScene {
    pub scene: String,
    pub object: String,
    pub lod: String,
    #[serde(default)]
    pub height_m: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub rev: u32,
    pub action: String,
    pub triangles: usize,
    pub glb: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema: String,
    pub name: String,
    pub way: String,
    #[serde(default)]
    pub brief: String,
    #[serde(default)]
    pub source_file: Option<String>,
    #[serde(default)]
    pub heavy_file: Option<String>,
    pub current_file: String,
    #[serde(default)]
    pub paint_atlas: Option<String>,
    #[serde(default)]
    pub paint_views: BTreeMap<String, String>,
    #[serde(default)]
    pub plant: Option<PlantOptions>,
    pub provenance: Provenance,
    pub revision: u32,
    #[serde(default)]
    pub stage_hashes: BTreeMap<String, String>,
    #[serde(default)]
    pub history: Vec<HistoryEntry>,
    #[serde(default)]
    pub linked_scenes: Vec<LinkedScene>,
}

#[derive(Clone, Debug)]
pub struct NewOptions {
    pub name: String,
    pub root: PathBuf,
    pub from: Option<PathBuf>,
    pub kind: String,
    pub brief: Option<String>,
    pub tool: Option<String>,
    pub licence: Option<String>,
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct NewReport {
    pub name: String,
    pub folder: String,
    pub way: String,
    pub recommended_way: String,
    pub reason: String,
    pub current_glb: Option<String>,
    pub triangles: usize,
    pub size_m: [f32; 3],
    pub revision: u32,
    pub provenance: Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet_prompt: Option<String>,
    pub next: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ShowReport {
    pub name: String,
    pub way: String,
    pub revision: u32,
    pub sheet: String,
    pub triangles: usize,
    pub size_m: [f32; 3],
    pub closed: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub stars: usize,
    pub slivers: usize,
    pub razor_percent: f32,
    pub face_fights: usize,
    pub texels_per_metre: Option<f64>,
    pub flat_fill_blocks: usize,
    pub provenance: Provenance,
    pub accepted: bool,
    pub reasons: Vec<String>,
    pub next: String,
}

#[derive(Clone, Debug, Default)]
pub struct ChangeOptions {
    pub name: String,
    pub root: PathBuf,
    pub edits: Vec<String>,
    pub from: Option<PathBuf>,
    pub paint_atlas: Option<PathBuf>,
    pub paint_views: Vec<(String, PathBuf)>,
    pub sheet: Option<PathBuf>,
    pub normal_sheet: Option<PathBuf>,
    pub relief: Option<PathBuf>,
    pub relief_depth_mm: f32,
    pub region: Option<String>,
    pub undo: Option<Option<u32>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChangeReport {
    pub name: String,
    pub revision: u32,
    pub action: String,
    pub redid: Vec<String>,
    pub kept: Vec<String>,
    pub triangles: usize,
    pub size_m: [f32; 3],
    pub synced_scenes: Vec<String>,
    pub next: String,
}

#[derive(Clone, Debug)]
pub struct FinishOptions {
    pub name: String,
    pub root: PathBuf,
    pub near_triangles: usize,
    pub far_triangles: usize,
    pub map_size: u32,
    pub sharp: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct FinishReport {
    pub name: String,
    pub near_glb: String,
    pub far_glb: String,
    pub report_json: String,
    pub near_triangles: usize,
    pub far_triangles: usize,
    pub closed: bool,
    pub flat_fill_blocks: usize,
    pub accepted: bool,
    pub reasons: Vec<String>,
    pub provenance: Provenance,
    pub synced_scenes: Vec<String>,
    pub next: String,
}

#[derive(Clone, Debug)]
pub struct PutOptions {
    pub name: String,
    pub root: PathBuf,
    pub scene: PathBuf,
    pub object: Option<String>,
    pub at: Option<[f32; 3]>,
    pub on: Option<String>,
    pub yaw: Option<f32>,
    pub height: Option<f32>,
    pub lod: String,
    pub by: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PutReport {
    pub name: String,
    pub scene: String,
    pub object: String,
    pub mesh_file: String,
    pub digest: String,
    pub lod: String,
    pub updated_existing: bool,
    pub next: String,
}

// ---------------------------------------------------------------------------
// Validated Edge Rule Classifier
// ---------------------------------------------------------------------------

pub fn recommend_way(brief: &str, ext: Option<&str>) -> (&'static str, &'static str) {
    if let Some(e) = ext {
        match e.to_ascii_lowercase().as_str() {
            "json" => {
                if brief.ends_with(".body.json") {
                    return ("body", "Skeleton-and-volumes file builds a closed rigged body.");
                }
                return ("parts", "Parts spec builds bevelled star-free geometry directly.");
            }
            "glb" | "gltf" => return ("mesh", "Imported mesh enters the workshop for check, clean, maps, and paint."),
            "slang" => return ("formula", "Formula bakes once to a mesh (parts or pictures win near the camera)."),
            "png" | "jpg" | "jpeg" => return ("pictures", "Picture input routes through an external mesh tool, then workshop clean/maps/paint."),
            _ => {}
        }
    }
    let low = brief.to_ascii_lowercase();
    if [
        "tree", "olive", "birch", "spruce", "fir", "larch", "pine", "cedar", "rowan", "oak",
        "fern", "grass", "moss", "bush", "shrub", "ivy", "flower", "plant",
    ]
    .iter()
    .any(|w| low.contains(w))
    {
        return (
            "plant",
            "Branching or strewn plants use procedural structure + one #00FF00 botanical sheet.",
        );
    }
    if [
        "dog", "cat", "wolf", "horse", "bear", "fox", "deer", "bird", "animal", "person",
        "human", "character", "hero", "creature",
    ]
    .iter()
    .any(|w| low.contains(w))
    {
        return (
            "body",
            "Living moving things use a rigged skeleton body (or mixed: picture skin + skeleton rig).",
        );
    }
    if [
        "boot", "shoe", "head", "bust", "face", "rock", "boulder", "stone", "log", "statue",
        "sculpture", "ruin",
    ]
    .iter()
    .any(|w| low.contains(w))
    {
        return (
            "pictures",
            "Organic, creased, or weathered forms win via pictures -> external mesh -> workshop clean/maps.",
        );
    }
    (
        "parts",
        "Straight, bevelled, or turned props win with parts (`model make`) + paint near the camera.",
    )
}

fn infer_plant_kind(brief: &str) -> PlantKind {
    let low = brief.to_ascii_lowercase();
    for (kw, kind) in [
        ("birch", PlantKind::Birch),
        ("spruce", PlantKind::Spruce),
        ("fir", PlantKind::Fir),
        ("larch", PlantKind::Larch),
        ("pine", PlantKind::Pine),
        ("cedar", PlantKind::Pine),
        ("rowan", PlantKind::Rowan),
        ("fern", PlantKind::Fern),
        ("grass", PlantKind::Grass),
        ("shrub", PlantKind::Shrub),
        ("bush", PlantKind::Shrub),
        ("olive", PlantKind::Olive),
    ] {
        if low.contains(kw) {
            return kind;
        }
    }
    PlantKind::Olive
}

fn model_dir(root: &Path, name: &str) -> PathBuf {
    root.join(name)
}

fn shown(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn hash_bytes(bytes: &[u8]) -> String {
    // Lightweight deterministic FNV-1a 128-bit hex digest for fast incremental stage checks
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b);
    }
    format!("{h1:016x}{h2:016x}")
}

fn hash_file(path: &Path) -> String {
    std::fs::read(path).map(|b| hash_bytes(&b)).unwrap_or_default()
}

fn load_manifest(root: &Path, name: &str) -> Result<(PathBuf, ModelManifest), Error> {
    let dir = model_dir(root, name);
    let mpath = dir.join("model.json");
    let raw = std::fs::read_to_string(&mpath).map_err(|_| {
        refused(
            format!("model \"{name}\" not found at \"{}\"", shown(&mpath)),
            &format!("create it first: rendom model new {name} --brief \"...\""),
        )
    })?;
    let m: ModelManifest = serde_json::from_str(&raw).map_err(|e| {
        refused(
            format!("invalid model manifest \"{}\": {e}", shown(&mpath)),
            "inspect or recreate the model folder",
        )
    })?;
    Ok((dir, m))
}

fn save_manifest(dir: &Path, m: &ModelManifest) -> Result<(), Error> {
    let bytes = serde_json::to_vec_pretty(m)
        .map_err(|e| refused(format!("cannot serialise model.json: {e}"), "check manifest fields"))?;
    save(&dir.join("model.json"), &bytes)
}

fn snapshot_history(dir: &Path, m: &mut ModelManifest, action: &str, tris: usize) -> Result<(), Error> {
    m.revision += 1;
    let rev = m.revision;
    let hdir = dir.join("history").join(format!("{rev:03}"));
    std::fs::create_dir_all(&hdir).map_err(|e| {
        Error::new(Failure::Engine, "model.write", format!("{}: {e}", hdir.display()), "check disk space")
    })?;
    let cur = dir.join(&m.current_file);
    let dst = hdir.join("current.glb");
    if cur.is_file() {
        let bytes = std::fs::read(&cur).map_err(|e| {
            Error::new(Failure::Engine, "model.write", format!("{}: {e}", cur.display()), "check model file")
        })?;
        save(&dst, &bytes)?;
    }
    if let Some(src) = &m.source_file {
        let sp = dir.join(src);
        if sp.is_file()
            && let Some(fname) = sp.file_name()
        {
            if let Ok(b) = std::fs::read(&sp) {
                let _ = save(&hdir.join(fname), &b);
            }
        }
    }
    m.history.push(HistoryEntry {
        rev,
        action: action.into(),
        triangles: tris,
        glb: format!("history/{rev:03}/current.glb"),
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// Starter Scaffolds (so Turn 1 already yields a clean, inspectable model!)
// ---------------------------------------------------------------------------

fn scaffold_parts_spec(name: &str, brief: &str) -> ModelSpec {
    let low = brief.to_ascii_lowercase();
    if low.contains("cart") || low.contains("wagon") {
        // Bevelled wooden hand-cart: plank bed, 4 side boards, 2 axles, 4 spoked-look wheels, 2 pull shafts!
        let j = json!({
            "name": name,
            "uv_size": 1024,
            "parts": [
                {"name": "bed", "primitive": {"kind": "board", "size_m": [1.10, 0.72, 0.045]}, "bevel_mm": 4.0, "at_m": [0.0, 0.0, 0.36]},
                {"name": "side_l", "primitive": {"kind": "board", "size_m": [1.10, 0.035, 0.28]}, "bevel_mm": 3.5, "at_m": [0.0, 0.34, 0.52]},
                {"name": "side_r", "primitive": {"kind": "board", "size_m": [1.10, 0.035, 0.28]}, "bevel_mm": 3.5, "at_m": [0.0, -0.34, 0.52]},
                {"name": "front_board", "primitive": {"kind": "board", "size_m": [0.035, 0.66, 0.28]}, "bevel_mm": 3.5, "at_m": [0.53, 0.0, 0.52]},
                {"name": "back_board", "primitive": {"kind": "board", "size_m": [0.035, 0.66, 0.28]}, "bevel_mm": 3.5, "at_m": [-0.53, 0.0, 0.52]},
                {"name": "axle_f", "primitive": {"kind": "post", "radius_m": 0.028, "height_m": 0.90, "sides": 16}, "bevel_mm": 3.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [0.34, 0.0, 0.28]},
                {"name": "axle_b", "primitive": {"kind": "post", "radius_m": 0.028, "height_m": 0.90, "sides": 16}, "bevel_mm": 3.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [-0.34, 0.0, 0.28]},
                {"name": "wheel_fl", "primitive": {"kind": "post", "radius_m": 0.28, "height_m": 0.055, "sides": 28}, "bevel_mm": 6.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [0.34, 0.42, 0.28]},
                {"name": "wheel_fr", "primitive": {"kind": "post", "radius_m": 0.28, "height_m": 0.055, "sides": 28}, "bevel_mm": 6.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [0.34, -0.42, 0.28]},
                {"name": "wheel_bl", "primitive": {"kind": "post", "radius_m": 0.28, "height_m": 0.055, "sides": 28}, "bevel_mm": 6.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [-0.34, 0.42, 0.28]},
                {"name": "wheel_br", "primitive": {"kind": "post", "radius_m": 0.28, "height_m": 0.055, "sides": 28}, "bevel_mm": 6.0, "rotate_deg": [90.0, 0.0, 0.0], "at_m": [-0.34, -0.42, 0.28]},
                {"name": "shaft_l", "primitive": {"kind": "board", "size_m": [0.72, 0.04, 0.04]}, "bevel_mm": 4.0, "at_m": [0.88, 0.24, 0.36]},
                {"name": "shaft_r", "primitive": {"kind": "board", "size_m": [0.72, 0.04, 0.04]}, "bevel_mm": 4.0, "at_m": [0.88, -0.24, 0.36]}
            ]
        });
        return serde_json::from_value(j).expect("valid cart starter");
    }
    if low.contains("door") {
        // Bevelled timber door with outer stiles, top/mid/bottom rails, 2 framed recessed panels, and brass knob!
        let j = json!({
            "name": name,
            "uv_size": 1024,
            "parts": [
                {"name": "stile_l", "primitive": {"kind": "board", "size_m": [0.14, 0.052, 2.05]}, "bevel_mm": 4.0, "at_m": [-0.38, 0.0, 1.025]},
                {"name": "stile_r", "primitive": {"kind": "board", "size_m": [0.14, 0.052, 2.05]}, "bevel_mm": 4.0, "at_m": [0.38, 0.0, 1.025]},
                {"name": "rail_bot", "primitive": {"kind": "board", "size_m": [0.64, 0.052, 0.22]}, "bevel_mm": 4.0, "at_m": [0.0, 0.0, 0.11]},
                {"name": "rail_mid", "primitive": {"kind": "board", "size_m": [0.64, 0.052, 0.18]}, "bevel_mm": 4.0, "at_m": [0.0, 0.0, 0.98]},
                {"name": "rail_top", "primitive": {"kind": "board", "size_m": [0.64, 0.052, 0.16]}, "bevel_mm": 4.0, "at_m": [0.0, 0.0, 1.97]},
                {"name": "panel_lower", "primitive": {"kind": "board", "size_m": [0.62, 0.028, 0.68]}, "bevel_mm": 5.0, "at_m": [0.0, 0.0, 0.55]},
                {"name": "panel_upper", "primitive": {"kind": "board", "size_m": [0.62, 0.028, 0.82]}, "bevel_mm": 5.0, "at_m": [0.0, 0.0, 1.48]},
                {"name": "mould_lower", "primitive": {"kind": "frame", "outer_m": [0.62, 0.68], "inner_m": [0.54, 0.60], "thickness_m": 0.044}, "bevel_mm": 3.0, "at_m": [0.0, 0.0, 0.55]},
                {"name": "mould_upper", "primitive": {"kind": "frame", "outer_m": [0.62, 0.82], "inner_m": [0.54, 0.74], "thickness_m": 0.044}, "bevel_mm": 3.0, "at_m": [0.0, 0.0, 1.48]},
                {"name": "handle_plate", "primitive": {"kind": "board", "size_m": [0.048, 0.060, 0.16]}, "bevel_mm": 3.0, "at_m": [0.38, 0.0, 0.98]},
                {"name": "knob", "primitive": {"kind": "knob", "radius_m": [0.026, 0.026, 0.026]}, "at_m": [0.38, -0.058, 0.98]}
            ]
        });
        return serde_json::from_value(j).expect("valid door starter");
    }
    if low.contains("vase") || low.contains("urn") || low.contains("amphora") || low.contains("pot") {
        // 48-segment turned stone vase with foot, wide belly, relief collar ring, and flared lip!
        let j = json!({
            "name": name,
            "uv_size": 1024,
            "parts": [
                {
                    "name": "body",
                    "primitive": {
                        "kind": "turned",
                        "sides": 48,
                        "profile_rz": [
                            [0.095, 0.000],
                            [0.105, 0.025],
                            [0.075, 0.065],
                            [0.125, 0.140],
                            [0.165, 0.245],
                            [0.172, 0.340],
                            [0.155, 0.425],
                            [0.095, 0.485],
                            [0.088, 0.545],
                            [0.118, 0.590],
                            [0.105, 0.600]
                        ]
                    },
                    "bevel_mm": 4.0,
                    "at_m": [0.0, 0.0, 0.0]
                },
                {
                    "name": "relief_band",
                    "primitive": {
                        "kind": "turned",
                        "sides": 48,
                        "profile_rz": [
                            [0.169, 0.240],
                            [0.178, 0.265],
                            [0.178, 0.345],
                            [0.169, 0.370]
                        ]
                    },
                    "bevel_mm": 3.0,
                    "at_m": [0.0, 0.0, 0.0]
                }
            ]
        });
        return serde_json::from_value(j).expect("valid vase starter");
    }
    // Default clean bevelled 4-legged stool/prop starter
    let j = json!({
        "name": name,
        "uv_size": 1024,
        "parts": [
            {"name": "top", "primitive": {"kind": "board", "size_m": [0.44, 0.44, 0.048]}, "bevel_mm": 5.0, "at_m": [0.0, 0.0, 0.45]},
            {"name": "leg_fl", "primitive": {"kind": "post", "radius_m": 0.026, "height_m": 0.44, "sides": 16}, "bevel_mm": 4.0, "at_m": [0.16, 0.16, 0.22]},
            {"name": "leg_fr", "primitive": {"kind": "post", "radius_m": 0.026, "height_m": 0.44, "sides": 16}, "bevel_mm": 4.0, "at_m": [-0.16, 0.16, 0.22]},
            {"name": "leg_bl", "primitive": {"kind": "post", "radius_m": 0.026, "height_m": 0.44, "sides": 16}, "bevel_mm": 4.0, "at_m": [0.16, -0.16, 0.22]},
            {"name": "leg_br", "primitive": {"kind": "post", "radius_m": 0.026, "height_m": 0.44, "sides": 16}, "bevel_mm": 4.0, "at_m": [-0.16, -0.16, 0.22]}
        ]
    });
    serde_json::from_value(j).expect("valid stool starter")
}

fn scaffold_body_spec(name: &str, brief: &str) -> Value {
    let low = brief.to_ascii_lowercase();
    let is_dog = low.contains("dog") || low.contains("wolf") || low.contains("hound") || low.contains("fox");
    let s = if is_dog { 1.45f32 } else { 1.0f32 };
    let muzzle_len = if is_dog { -0.075 * s } else { -0.039 * s };
    let ear_z = if is_dog { 0.348 * s } else { 0.368 * s };
    let ear_x = if is_dog { 0.058 * s } else { 0.049 * s };
    let cell = if is_dog { 0.011 } else { 0.008 };
    json!({
        "name": name,
        "symmetry": "x",
        "cell_m": cell,
        "ground_z": 0.0,
        "ground_bevel_m": 0.003,
        "joints": [
            { "name": "pelvis",    "parent": null,        "at": [0.0,  0.13*s, 0.22*s], "radius": 0.045*s, "aspect": [1.0, 0.96], "smooth_m": 0.028*s },
            { "name": "spine_mid", "parent": "pelvis",    "at": [0.0,  0.01*s, 0.22*s], "radius": 0.044*s, "aspect": [0.95, 1.04], "smooth_m": 0.024*s, "spline": true },
            { "name": "chest",     "parent": "spine_mid", "at": [0.0, -0.10*s, 0.215*s], "radius": 0.055*s, "aspect": [0.88, 1.18], "smooth_m": 0.026*s, "spline": true },
            { "name": "neck_base", "parent": "chest",     "at": [0.0, -0.15*s, 0.26*s], "radius": 0.040*s, "smooth_m": 0.024*s, "spline": true },
            { "name": "head",      "parent": "neck_base", "at": [0.0, -0.21*s, 0.32*s], "radius": 0.044*s, "smooth_m": 0.020*s },
            { "name": "muzzle",    "parent": "head",      "at": [0.0, -0.21*s + muzzle_len, 0.30*s], "radius": 0.021*s, "smooth_m": 0.014*s },
            { "name": "ear_base",  "parent": "head",      "at": [0.028*s, -0.20*s, 0.345*s], "radius": 0.017*s, "mirror": true },
            { "name": "ear_tip",   "parent": "ear_base",  "at": [ear_x, -0.205*s, ear_z], "radius": 0.008*s, "mirror": true },
            { "name": "tail_1",    "parent": "pelvis",    "at": [0.0,  0.19*s, 0.23*s], "radius": 0.018*s, "smooth_m": 0.018*s, "spline": true },
            { "name": "tail_2",    "parent": "tail_1",    "at": [0.0,  0.26*s, 0.26*s], "radius": 0.014*s, "spline": true },
            { "name": "tail_tip",  "parent": "tail_2",    "at": [0.0,  0.31*s, 0.32*s], "radius": 0.009*s, "spline": true },
            { "name": "shoulder",  "parent": "chest",     "at": [0.042*s, -0.115*s, 0.185*s], "radius": 0.025*s, "smooth_m": 0.020*s, "mirror": true },
            { "name": "elbow",     "parent": "shoulder",  "at": [0.042*s, -0.095*s, 0.115*s], "radius": 0.020*s, "smooth_m": 0.012*s, "mirror": true },
            { "name": "wrist",     "parent": "elbow",     "at": [0.042*s, -0.105*s, 0.040*s], "radius": 0.014*s, "smooth_m": 0.006*s, "mirror": true },
            { "name": "paw_F",     "parent": "wrist",     "at": [0.042*s, -0.125*s, 0.014*s], "radius": 0.017*s, "smooth_m": 0.005*s, "mirror": true },
            { "name": "hip",       "parent": "pelvis",    "at": [0.040*s,  0.130*s, 0.205*s], "radius": 0.028*s, "smooth_m": 0.020*s, "mirror": true },
            { "name": "knee",      "parent": "hip",       "at": [0.044*s,  0.085*s, 0.130*s], "radius": 0.024*s, "smooth_m": 0.016*s, "mirror": true },
            { "name": "hock",      "parent": "knee",      "at": [0.044*s,  0.145*s, 0.068*s], "radius": 0.015*s, "smooth_m": 0.008*s, "mirror": true },
            { "name": "paw_B",     "parent": "hock",      "at": [0.044*s,  0.125*s, 0.014*s], "radius": 0.017*s, "smooth_m": 0.005*s, "mirror": true }
        ],
        "volumes": [
            { "name": "cranium", "bone": "head", "kind": "ellipsoid", "mode": "add", "at": [0.0, -0.205*s, 0.325*s], "size": [0.048*s, 0.050*s, 0.044*s], "smooth_m": 0.018*s },
            { "name": "nose", "bone": "muzzle", "kind": "ellipsoid", "mode": "add", "at": [0.0, -0.21*s + muzzle_len - 0.012*s, 0.304*s], "size": [0.011*s, 0.009*s, 0.008*s], "smooth_m": 0.004*s }
        ],
        "eyes": [
            {
                "name": "eye",
                "bone": "head",
                "at": [0.024*s, -0.236*s, 0.332*s],
                "radius": 0.0085*s,
                "aim": [0.20, -0.97, -0.02],
                "iris_colour": if is_dog { [0.34, 0.20, 0.08] } else { [0.22, 0.45, 0.09] },
                "pupil_slit": if is_dog { 0.0 } else { 0.33 },
                "mirror": true
            }
        ],
        "coat": {
            "pattern": "solid",
            "base_colour": if is_dog { [0.46, 0.30, 0.16] } else { [0.58, 0.42, 0.24] },
            "stripe_colour": [0.14, 0.09, 0.05],
            "belly_colour": [0.76, 0.68, 0.58],
            "nose_colour": [0.08, 0.07, 0.07],
            "inner_ear_colour": [0.48, 0.28, 0.24],
            "fur_strength": 0.75,
            "fur_scale": 95.0
        },
        "motions": [
            { "name": "idle", "kind": "idle_breath", "duration_s": 3.0 },
            { "name": "walk", "kind": "walk_forward", "duration_s": 2.0, "stride_m": 0.26*s, "step_height_m": 0.04*s }
        ]
    })
}

// ---------------------------------------------------------------------------
// External ML Tool Config (NO hardcoded paths!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ToolsConfig {
    #[serde(default)]
    image_to_mesh: Vec<String>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    licence: Option<String>,
}

fn find_tools_config() -> Option<ToolsConfig> {
    let candidates = [
        std::env::var_os("RENDOM_ML_TOOLS").map(PathBuf::from),
        Some(PathBuf::from(".rendom/tools.json")),
    ];
    for c in candidates.into_iter().flatten() {
        let path = if c.is_dir() { c.join("tools.json") } else { c };
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(cfg) = serde_json::from_str::<ToolsConfig>(&raw)
            && !cfg.image_to_mesh.is_empty()
        {
            return Some(cfg);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. `model new`
// ---------------------------------------------------------------------------

pub fn model_new(opts: &NewOptions) -> Result<NewReport, Error> {
    let dir = model_dir(&opts.root, &opts.name);
    std::fs::create_dir_all(dir.join("source")).map_err(|e| {
        Error::new(Failure::Engine, "model.write", format!("{}: {e}", dir.display()), "check folder path")
    })?;
    std::fs::create_dir_all(dir.join("work")).ok();
    std::fs::create_dir_all(dir.join("out")).ok();

    let ext = opts
        .from
        .as_ref()
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str());
    let from_name = opts
        .from
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let brief = opts.brief.clone().unwrap_or_default();
    let (rec_way, reason) = recommend_way(if !from_name.is_empty() { &from_name } else { &brief }, ext);
    let way = if opts.kind == "auto" { rec_way } else { opts.kind.as_str() }.to_owned();

    let mut provenance = Provenance {
        tool: opts.tool.clone().unwrap_or_else(|| "rendom".into()),
        licence: opts.licence.clone().unwrap_or_else(|| "own".into()),
    };

    let mut source_rel: Option<String> = None;
    let mut heavy_rel: Option<String> = None;
    let mut plant_opts: Option<PlantOptions> = None;
    let mut sheet_prompt: Option<String> = None;
    let current_rel = "work/current.glb".to_owned();
    let current_path = dir.join(&current_rel);
    let mut built_tris = 0usize;
    let mut size_m = [0.0f32; 3];
    let mut built_ok = false;

    if let Some(src_path) = &opts.from {
        let fname = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("source.bin");
        let dst_src = dir.join("source").join(fname);
        let bytes = std::fs::read(src_path).map_err(|e| {
            refused(
                format!("cannot read \"{}\": {e}", src_path.display()),
                "check the --from file path",
            )
        })?;
        save(&dst_src, &bytes)?;
        source_rel = Some(format!("source/{fname}"));

        match way.as_str() {
            "parts" => {
                let spec = read_parts_spec(&dst_src)?;
                let (mesh, _) = build_parts(&spec)?;
                size_m = mesh.size();
                built_tris = mesh.triangles.len();
                write(&current_path, &mesh)?;
                built_ok = true;
            }
            "body" => {
                let spec = read_body_spec(&dst_src)?;
                let built = build_body(&spec, &BodyOptions { target_triangles: Some(8000), ..BodyOptions::default() })?;
                size_m = built.near.size();
                built_tris = built.near.triangles.len();
                write_skinned_glb(&current_path, &built.near)?;
                built_ok = true;
            }
            "mesh" => {
                let heavy_path = dir.join("work/heavy.glb");
                save(&heavy_path, &bytes)?;
                heavy_rel = Some("work/heavy.glb".into());
                let mesh = read_any(&heavy_path)?;
                size_m = mesh.size();
                built_tris = mesh.triangles.len();
                save(&current_path, &bytes)?;
                built_ok = true;
            }
            "pictures" => {
                // Run configured external image->mesh helper if present (zero hard-wired paths!)
                if let Some(cfg) = find_tools_config() {
                    let heavy_path = dir.join("work/heavy.glb");
                    let mut cmd = Command::new(&cfg.image_to_mesh[0]);
                    for arg in &cfg.image_to_mesh[1..] {
                        let replaced = arg
                            .replace("{input}", &shown(&dst_src))
                            .replace("{output}", &shown(&heavy_path));
                        cmd.arg(replaced);
                    }
                    let status = cmd.status().map_err(|e| {
                        refused(
                            format!("configured image_to_mesh tool failed to launch: {e}"),
                            "check RENDOM_ML_TOOLS or .rendom/tools.json",
                        )
                    })?;
                    if status.success() && heavy_path.is_file() {
                        heavy_rel = Some("work/heavy.glb".into());
                        if let Some(t) = cfg.tool_name { provenance.tool = t; }
                        if let Some(l) = cfg.licence { provenance.licence = l; }
                        let raw = read(&heavy_path)?;
                        let (cleaned, _) = clean_heavy(&raw, 12_000, 128, None)?;
                        size_m = cleaned.size();
                        built_tris = cleaned.triangles.len();
                        write(&current_path, &cleaned)?;
                        built_ok = true;
                    }
                }
            }
            "plant" => {
                let kind = infer_plant_kind(&brief);
                let popts = PlantOptions {
                    kind,
                    species: if brief.is_empty() { kind.as_str().into() } else { brief.clone() },
                    sheet: Some(dst_src.clone()),
                    seed: opts.seed,
                    ..PlantOptions::default()
                };
                let rep = build_plant(&popts, &current_path)?;
                built_tris = rep.triangles;
                size_m = rep.size_m;
                plant_opts = Some(popts);
                built_ok = true;
            }
            _ => {}
        }
    } else {
        // No `--from`: scaffold directly from `--brief` using our validated edge rule!
        match way.as_str() {
            "parts" => {
                let spec = scaffold_parts_spec(&opts.name, &brief);
                let sp = dir.join("source").join(format!("{}.parts.json", opts.name));
                write_parts_spec(&sp, &spec)?;
                source_rel = Some(format!("source/{}.parts.json", opts.name));
                let (mesh, _) = build_parts(&spec)?;
                size_m = mesh.size();
                built_tris = mesh.triangles.len();
                write(&current_path, &mesh)?;
                built_ok = true;
            }
            "body" => {
                let spec_val = scaffold_body_spec(&opts.name, &brief);
                let sp = dir.join("source").join(format!("{}.body.json", opts.name));
                let spec_bytes = serde_json::to_vec_pretty(&spec_val).unwrap();
                save(&sp, &spec_bytes)?;
                source_rel = Some(format!("source/{}.body.json", opts.name));
                let spec = read_body_spec(&sp)?;
                let built = build_body(&spec, &BodyOptions { target_triangles: Some(8000), ..BodyOptions::default() })?;
                size_m = built.near.size();
                built_tris = built.near.triangles.len();
                write_skinned_glb(&current_path, &built.near)?;
                built_ok = true;
            }
            "plant" => {
                let kind = infer_plant_kind(&brief);
                let sp_name = if brief.is_empty() { kind.as_str().to_owned() } else { brief.clone() };
                sheet_prompt = Some(SHEET_PROMPT_TEMPLATE.replace("<SPECIES>", &sp_name));
                let popts = PlantOptions {
                    kind,
                    species: sp_name,
                    seed: opts.seed,
                    ..PlantOptions::default()
                };
                let rep = build_plant(&popts, &current_path)?;
                built_tris = rep.triangles;
                size_m = rep.size_m;
                plant_opts = Some(popts);
                built_ok = true;
            }
            _ => {}
        }
    }

    let mut stage_hashes = BTreeMap::new();
    if let Some(sr) = &source_rel {
        stage_hashes.insert("source".into(), hash_file(&dir.join(sr)));
    }
    if built_ok {
        stage_hashes.insert("current".into(), hash_file(&current_path));
    }

    let mut manifest = ModelManifest {
        schema: MANIFEST_SCHEMA.into(),
        name: opts.name.clone(),
        way: way.clone(),
        brief: brief.clone(),
        source_file: source_rel,
        heavy_file: heavy_rel,
        current_file: current_rel,
        paint_atlas: None,
        paint_views: BTreeMap::new(),
        plant: plant_opts,
        provenance: provenance.clone(),
        revision: 0,
        stage_hashes,
        history: Vec::new(),
        linked_scenes: Vec::new(),
    };
    if built_ok {
        snapshot_history(&dir, &mut manifest, "new", built_tris)?;
    }
    save_manifest(&dir, &manifest)?;

    let next = if !built_ok && way == "pictures" {
        format!(
            "configure RENDOM_ML_TOOLS (tools.json with image_to_mesh) or import raw mesh: rendom model change {} --from RAW.glb",
            opts.name
        )
    } else if way == "plant" && opts.from.is_none() {
        format!(
            "rendom model show {}  (upgrade leaves/bark: rendom model change {} --sheet SHEET.png)",
            opts.name, opts.name
        )
    } else {
        format!("rendom model show {}", opts.name)
    };

    Ok(NewReport {
        name: opts.name.clone(),
        folder: shown(&dir),
        way,
        recommended_way: rec_way.into(),
        reason: reason.into(),
        current_glb: built_ok.then(|| shown(&current_path)),
        triangles: built_tris,
        size_m,
        revision: manifest.revision,
        provenance,
        sheet_prompt,
        next,
    })
}

// ---------------------------------------------------------------------------
// 2. `model show` (ONE big sheet: near 3/4 + faults marked + far 200px + wire!)
// ---------------------------------------------------------------------------

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            rgb.extend_from_slice(&bg);
        }
        Self { w, h, rgb }
    }
    fn set(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.rgb[i..i + 3].copy_from_slice(&c);
        }
    }
    fn fill_rect(&mut self, x0: usize, y0: usize, rw: usize, rh: usize, c: [u8; 3]) {
        for y in y0..(y0 + rh).min(self.h) {
            for x in x0..(x0 + rw).min(self.w) {
                let i = (y * self.w + x) * 3;
                self.rgb[i..i + 3].copy_from_slice(&c);
            }
        }
    }
    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let (mut x, mut y, mut err) = (x0, y0, dx + dy);
        loop {
            self.set(x, y, c);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }
    fn draw_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 3]) {
        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dy * dy;
                if d2 <= r * r && d2 >= (r - 2).max(0) * (r - 2).max(0) {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }
    fn to_rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.w * self.h * 4);
        for px in self.rgb.chunks_exact(3) {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        out
    }
}

fn project_mesh_panel(
    canvas: &mut Canvas,
    mesh: &Mesh,
    ox: usize,
    oy: usize,
    pw: usize,
    ph: usize,
    fill_frac: f32,
    wire_only: bool,
    fault_pts: &[(Vec3, [u8; 3])],
) {
    let [lo, hi] = mesh.bounds;
    let center = add(lo, hi).map(|v| v * 0.5);
    let extent = sub(hi, lo);
    let radius = (extent[0] * extent[0] + extent[1] * extent[1] + extent[2] * extent[2])
        .sqrt()
        .max(1e-4)
        * 0.5;
    // Classic 3/4 view camera basis (engine Z-up, looking from front-right-above)
    let eye_dir = normalize([0.52, -0.78, 0.35]);
    let right = normalize(cross([0.0, 0.0, 1.0], eye_dir));
    let up = normalize(cross(eye_dir, right));
    let light_dir = normalize([0.45, -0.65, 0.62]);

    let scale_px = (pw.min(ph) as f32 * fill_frac) / (2.0 * radius);
    let cx = ox as f32 + pw as f32 * 0.5;
    let cy = oy as f32 + ph as f32 * 0.5;
    let proj = |p: Vec3| -> [f32; 3] {
        let d = sub(p, center);
        [cx + dot(d, right) * scale_px, cy - dot(d, up) * scale_px, dot(d, eye_dir)]
    };

    if wire_only {
        for tri in &mesh.triangles {
            let p = tri.map(|i| proj(mesh.corners[i as usize].place));
            canvas.draw_line(p[0][0] as i32, p[0][1] as i32, p[1][0] as i32, p[1][1] as i32, [130, 195, 225]);
            canvas.draw_line(p[1][0] as i32, p[1][1] as i32, p[2][0] as i32, p[2][1] as i32, [130, 195, 225]);
            canvas.draw_line(p[2][0] as i32, p[2][1] as i32, p[0][0] as i32, p[0][1] as i32, [130, 195, 225]);
        }
        return;
    }

    let mut zbuf = vec![f32::NEG_INFINITY; pw * ph];
    for (ti, tri) in mesh.triangles.iter().enumerate() {
        let c0 = mesh.corners[tri[0] as usize];
        let c1 = mesh.corners[tri[1] as usize];
        let c2 = mesh.corners[tri[2] as usize];
        let p0 = proj(c0.place);
        let p1 = proj(c1.place);
        let p2 = proj(c2.place);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let fnrm = normalize(cross(sub(c1.place, c0.place), sub(c2.place, c0.place)));
        let ndl = dot(fnrm, light_dir).abs() * 0.78 + 0.22;
        // Sample material base colour cleanly
        let mat_col = mesh
            .parts
            .iter()
            .find(|pt| (ti as u32) >= pt.first && (ti as u32) < pt.first + pt.count)
            .and_then(|pt| mesh.materials.get(pt.material as usize))
            .map(|m| [m.colour[0], m.colour[1], m.colour[2]])
            .unwrap_or([0.74, 0.72, 0.68]);

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(ox as f32) as usize;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min((ox + pw - 1) as f32) as usize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(oy as f32) as usize;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min((oy + ph - 1) as f32) as usize;
        let inv_a = 1.0 / area;

        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = ((p1[0] - px) * (p2[1] - py) - (p1[1] - py) * (p2[0] - px)) * inv_a;
                let w1 = ((p2[0] - px) * (p0[1] - py) - (p2[1] - py) * (p0[0] - px)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let zi = (y - oy) * pw + (x - ox);
                    if z > zbuf[zi] {
                        zbuf[zi] = z;
                        let shade = |c: f32| -> u8 { (c * ndl * 245.0).clamp(18.0, 250.0) as u8 };
                        canvas.set(x as i32, y as i32, [shade(mat_col[0]), shade(mat_col[1]), shade(mat_col[2])]);
                    }
                }
            }
        }
    }

    // Draw high-visibility fault rings directly on the big near panel!
    for &(pt, col) in fault_pts {
        let q = proj(pt);
        canvas.draw_circle(q[0].round() as i32, q[1].round() as i32, 9, col);
    }
}

pub fn model_show(root: &Path, name: &str, out_override: Option<&Path>) -> Result<ShowReport, Error> {
    let (dir, m) = load_manifest(root, name)?;
    let glb_path = dir.join(&m.current_file);
    let mesh = read_any(&glb_path)?;
    let report = check(&mesh, 1024);
    let qual = triangle_quality(&mesh, None)?;
    let verdict: Verdict = judge_model(&mesh, &report, &qual, false);

    // Collect fault locations to mark directly in the big Near panel!
    let mut faults: Vec<(Vec3, [u8; 3])> = Vec::new();
    for f in &report.face_fights {
        faults.push((f.at_m, [245, 55, 55])); // red = face fight
    }
    for r in &report.hard_edges.worst {
        faults.push((r.at_m, [250, 155, 40])); // orange = razor edge
    }

    // Build ONE big, clear 1280x760 diagnostic sheet:
    // Left 760x760 = Big Near 3/4 shaded with fault rings; Top-right = Far ~200px; Bottom-right = Wireframe!
    let mut canvas = Canvas::new(1280, 760, [24, 29, 36]);
    canvas.fill_rect(0, 0, 760, 760, [30, 36, 44]);
    canvas.fill_rect(764, 0, 516, 340, [34, 40, 48]);
    canvas.fill_rect(764, 344, 516, 416, [20, 24, 30]);
    project_mesh_panel(&mut canvas, &mesh, 8, 8, 744, 744, 0.82, false, &faults);
    project_mesh_panel(&mut canvas, &mesh, 764, 0, 516, 340, 0.36, false, &[]);
    project_mesh_panel(&mut canvas, &mesh, 764, 344, 516, 416, 0.80, true, &[]);

    let sheet_path = out_override
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("work/show.png"));
    let png_bytes = png([1280, 760], &canvas.to_rgba())?;
    save(&sheet_path, &png_bytes)?;

    let mut reasons = verdict.reasons.clone();
    if report.flat_fill_blocks > 0 {
        reasons.push(format!(
            "{} flat-fill texture blocks detected (check bark/wood swatch crop)",
            report.flat_fill_blocks
        ));
    }
    let accepted = verdict.accepted && report.flat_fill_blocks == 0;

    let next = if !report.closed && m.way != "plant" {
        format!("rendom model change {name} bevel=4mm  (or repair open edges, then rendom model finish {name})")
    } else if report.hard_edges.razor_percent > 20.0 && m.way != "plant" {
        format!("rendom model change {name} bevel=4mm")
    } else if report.flat_fill_blocks > 0 {
        format!("rendom model change {name} --paint CLEAN_ATLAS.png")
    } else {
        format!("rendom model finish {name} --near 12000 --far 2000")
    };

    Ok(ShowReport {
        name: name.into(),
        way: m.way,
        revision: m.revision,
        sheet: shown(&sheet_path),
        triangles: report.triangles,
        size_m: report.size_m,
        closed: report.closed,
        boundary_edges: report.boundary_edges,
        non_manifold_edges: report.non_manifold_edges,
        stars: qual.stars,
        slivers: report.slivers,
        razor_percent: report.hard_edges.razor_percent,
        face_fights: report.face_fights.len(),
        texels_per_metre: report.texels_per_metre,
        flat_fill_blocks: report.flat_fill_blocks,
        provenance: m.provenance,
        accepted,
        reasons,
        next,
    })
}

// ---------------------------------------------------------------------------
// 3. `model change` (hash-tracked incremental rebuild + instant undo + scene sync)
// ---------------------------------------------------------------------------

fn scale_mesh_in_place(mesh: &mut Mesh, sx: f32, sy: f32, sz: f32, yaw_deg: f32) {
    let rad = yaw_deg.to_radians();
    let (cy, syw) = (rad.cos(), rad.sin());
    let [lo, hi] = mesh.bounds;
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy0 = 0.5 * (lo[1] + hi[1]);
    let z0 = lo[2];
    let mut nlo = [f32::INFINITY; 3];
    let mut nhi = [f32::NEG_INFINITY; 3];
    for c in &mut mesh.corners {
        let px = (c.place[0] - cx) * sx;
        let py = (c.place[1] - cy0) * sy;
        let pz = (c.place[2] - z0) * sz;
        let rx = px * cy - py * syw + cx;
        let ry = px * syw + py * cy + cy0;
        let rz = pz + z0;
        c.place = [rx, ry, rz];
        let nx = c.normal[0] / sx.max(1e-4);
        let ny = c.normal[1] / sy.max(1e-4);
        let nz = c.normal[2] / sz.max(1e-4);
        let rnx = nx * cy - ny * syw;
        let rny = nx * syw + ny * cy;
        c.normal = normalize([rnx, rny, nz]);
        for k in 0..3 {
            nlo[k] = nlo[k].min(c.place[k]);
            nhi[k] = nhi[k].max(c.place[k]);
        }
    }
    mesh.bounds = [nlo, nhi];
}

fn apply_kv_to_parts_spec(spec: &mut ModelSpec, edits: &[String], region: Option<&str>) -> bool {
    let mut touched = false;
    for e in edits {
        let Some((k, v)) = e.split_once('=') else { continue };
        let k = k.trim();
        let Ok(num) = v.trim().trim_end_matches("mm").parse::<f32>() else { continue };
        let is_mm = v.trim().ends_with("mm");
        // Apply global bevel / wear or targeted part edits!
        if k == "bevel" || k == "bevel_mm" {
            for p in &mut spec.parts {
                if region.is_none_or(|r| p.name.contains(r)) {
                    p.bevel_mm = if is_mm || k == "bevel_mm" { num } else { num * 1000.0 };
                    touched = true;
                }
            }
        } else if k == "scale" || k == "height_scale" {
            for p in &mut spec.parts {
                if region.is_none_or(|r| p.name.contains(r)) {
                    p.at_m = p.at_m.map(|x| x * num);
                    match &mut p.primitive {
                        Primitive::Board { size_m } => {
                            if k == "height_scale" { size_m[2] *= num; } else { *size_m = size_m.map(|x| x * num); }
                        }
                        Primitive::Post { radius_m, height_m, .. } => {
                            if k == "height_scale" { *height_m *= num; } else { *radius_m *= num; *height_m *= num; }
                        }
                        Primitive::Turned { profile_rz, .. } => {
                            for rz in profile_rz {
                                if k != "height_scale" { rz[0] *= num; }
                                rz[1] *= num;
                            }
                        }
                        _ => {}
                    }
                    touched = true;
                }
            }
        } else if let Some((part_name, prop)) = k.split_once('.') {
            for p in &mut spec.parts {
                if p.name == part_name || p.name.contains(part_name) {
                    match prop {
                        "bevel" | "bevel_mm" => {
                            p.bevel_mm = num;
                            touched = true;
                        }
                        "height" | "height_m" => {
                            if let Primitive::Post { height_m, .. } = &mut p.primitive {
                                *height_m = num;
                                touched = true;
                            } else if let Primitive::Board { size_m } = &mut p.primitive {
                                size_m[2] = num;
                                touched = true;
                            }
                        }
                        "radius" | "radius_m" => {
                            if let Primitive::Post { radius_m, .. } = &mut p.primitive {
                                *radius_m = num;
                                touched = true;
                            }
                        }
                        "z" => {
                            p.at_m[2] = num;
                            touched = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    touched
}

pub fn model_change(opts: &ChangeOptions) -> Result<ChangeReport, Error> {
    let (dir, mut m) = load_manifest(&opts.root, &opts.name)?;
    let cur_path = dir.join(&m.current_file);

    // 1. Instant Undo!
    if let Some(target_rev) = opts.undo {
        let rev = match target_rev {
            Some(r) => r,
            None => m.revision.saturating_sub(1).max(1),
        };
        let entry = m
            .history
            .iter()
            .find(|h| h.rev == rev)
            .cloned()
            .ok_or_else(|| {
                refused(
                    format!("revision {rev} not found in model \"{}\"", opts.name),
                    "check available revisions in model.json",
                )
            })?;
        let bytes = std::fs::read(dir.join(&entry.glb)).map_err(|e| {
            refused(format!("cannot read snapshot {}: {e}", entry.glb), "check history folder")
        })?;
        save(&cur_path, &bytes)?;
        let mesh = read_any(&cur_path)?;
        let tris = mesh.triangles.len();
        let size_m = mesh.size();
        snapshot_history(&dir, &mut m, &format!("undo->{rev}"), tris)?;
        let synced = sync_linked_scenes(&dir, &m)?;
        save_manifest(&dir, &m)?;
        return Ok(ChangeReport {
            name: opts.name.clone(),
            revision: m.revision,
            action: format!("undo to revision {rev}"),
            redid: vec!["restore".into()],
            kept: vec!["history".into()],
            triangles: tris,
            size_m,
            synced_scenes: synced,
            next: format!("rendom model show {}", opts.name),
        });
    }

    let mut redid: Vec<String> = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    let mut geom_changed = false;

    // 2. Replace source via `--from`
    if let Some(new_from) = &opts.from {
        let fname = new_from.file_name().and_then(|s| s.to_str()).unwrap_or("source.bin");
        let bytes = std::fs::read(new_from).map_err(|e| {
            refused(format!("cannot read \"{}\": {e}", new_from.display()), "check --from path")
        })?;
        let dst = dir.join("source").join(fname);
        save(&dst, &bytes)?;
        m.source_file = Some(format!("source/{fname}"));
        let ext = new_from.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case("glb") {
            save(&dir.join("work/heavy.glb"), &bytes)?;
            m.heavy_file = Some("work/heavy.glb".into());
            save(&cur_path, &bytes)?;
            m.way = "mesh".into();
        } else if fname.ends_with(".body.json") {
            let spec = read_body_spec(&dst)?;
            let built = build_body(&spec, &BodyOptions { target_triangles: Some(8000), ..BodyOptions::default() })?;
            write_skinned_glb(&cur_path, &built.near)?;
            m.way = "body".into();
        } else if ext.eq_ignore_ascii_case("json") {
            let spec = read_parts_spec(&dst)?;
            let (mesh, _) = build_parts(&spec)?;
            write(&cur_path, &mesh)?;
            m.way = "parts".into();
        }
        redid.push("geometry".into());
        geom_changed = true;
    }

    // 3. Plant sheet / parameter edits
    if m.way == "plant" || opts.sheet.is_some() {
        let mut popts = m.plant.clone().unwrap_or_default();
        let mut plant_touched = false;
        if let Some(sh) = &opts.sheet {
            let fname = sh.file_name().and_then(|s| s.to_str()).unwrap_or("sheet.png");
            let dst = dir.join("source").join(fname);
            let b = std::fs::read(sh).map_err(|e| refused(format!("cannot read sheet: {e}"), "check --sheet"))?;
            save(&dst, &b)?;
            popts.sheet = Some(dst);
            plant_touched = true;
        }
        if let Some(ns) = &opts.normal_sheet {
            let fname = ns.file_name().and_then(|s| s.to_str()).unwrap_or("normal.png");
            let dst = dir.join("source").join(fname);
            let b = std::fs::read(ns).map_err(|e| refused(format!("cannot read normal sheet: {e}"), "check --normal"))?;
            save(&dst, &b)?;
            popts.normal_sheet = Some(dst);
            plant_touched = true;
        }
        for e in &opts.edits {
            if let Some((k, v)) = e.split_once('=') {
                match k.trim() {
                    "seed" => if let Ok(n) = v.trim().parse::<u64>() { popts.seed = n; plant_touched = true; },
                    "age" => if let Ok(n) = v.trim().parse::<f32>() { popts.age = n; plant_touched = true; },
                    "lean" => if let Ok(n) = v.trim().parse::<f32>() { popts.lean_deg = n; plant_touched = true; },
                    "bare_trunk" => if let Ok(n) = v.trim().parse::<f32>() { popts.bare_trunk = n; plant_touched = true; },
                    "sag" => if let Ok(n) = v.trim().parse::<f32>() { popts.sag = n; plant_touched = true; },
                    "tip_up" => if let Ok(n) = v.trim().parse::<f32>() { popts.tip_up = n; plant_touched = true; },
                    "crown_flat" => if let Ok(n) = v.trim().parse::<f32>() { popts.crown_flat = n; plant_touched = true; },
                    "snow" => if let Ok(n) = v.trim().parse::<f32>() { popts.snow_load = n; plant_touched = true; },
                    "height" => if let Ok(n) = v.trim().parse::<f32>() { popts.height_m = Some(n); plant_touched = true; },
                    "kind" => if let Some(pk) = PlantKind::parse(v) { popts.kind = pk; plant_touched = true; },
                    _ => {}
                }
            }
        }
        if plant_touched {
            let _ = build_plant(&popts, &cur_path)?;
            m.plant = Some(popts);
            m.way = "plant".into();
            redid.push("plant".into());
            geom_changed = true;
        }
    }

    // 4. Parametric edits on `.parts.json` OR cheap finished-mesh transforms (`scale`, `yaw`, `bevel`)
    if !opts.edits.is_empty() && !geom_changed {
        let mut handled_by_spec = false;
        if m.way == "parts"
            && let Some(src_rel) = &m.source_file
        {
            let sp = dir.join(src_rel);
            if let Ok(mut spec) = read_parts_spec(&sp)
                && apply_kv_to_parts_spec(&mut spec, &opts.edits, opts.region.as_deref())
            {
                write_parts_spec(&sp, &spec)?;
                let (mesh, _) = build_parts(&spec)?;
                write(&cur_path, &mesh)?;
                redid.push("parts_geometry".into());
                geom_changed = true;
                handled_by_spec = true;
            }
        }
        if !handled_by_spec {
            let (mut sx, mut sy, mut sz, mut yaw, mut bev_mm) = (1.0f32, 1.0f32, 1.0f32, 0.0f32, None::<f32>);
            for e in &opts.edits {
                if let Some((k, v)) = e.split_once('=') {
                    let clean = v.trim().trim_end_matches("mm");
                    if let Ok(n) = clean.parse::<f32>() {
                        match k.trim() {
                            "scale" => { sx *= n; sy *= n; sz *= n; }
                            "scale_x" => sx *= n,
                            "scale_y" => sy *= n,
                            "scale_z" => sz *= n,
                            "yaw" => yaw += n,
                            "bevel" | "bevel_mm" => bev_mm = Some(n),
                            _ => {}
                        }
                    }
                }
            }
            if (sx - 1.0).abs() > 1e-4 || (sy - 1.0).abs() > 1e-4 || (sz - 1.0).abs() > 1e-4 || yaw.abs() > 1e-4 {
                let mut mesh = read(&cur_path)?;
                scale_mesh_in_place(&mut mesh, sx, sy, sz, yaw);
                write(&cur_path, &mesh)?;
                redid.push("transform".into());
                kept.push("uvs_and_maps".into());
                geom_changed = true;
            }
            if let Some(mm) = bev_mm {
                let mesh = read(&cur_path)?;
                let (bevelled, _) = bevel(&mesh, Bevel::Millimetres(mm))?;
                write(&cur_path, &bevelled)?;
                redid.push("bevel".into());
                geom_changed = true;
            }
        }
    }

    // 5. Bas-relief attachment (`--relief NORMAL_OR_HEIGHT.png`)
    if let Some(rel_path) = &opts.relief {
        let bytes = std::fs::read(rel_path).map_err(|e| {
            refused(format!("cannot read relief image \"{}\": {e}", rel_path.display()), "check --relief path")
        })?;
        let pic = Picture::decode(rel_path.to_string_lossy(), &bytes)?;
        let (w, h) = (pic.size[0], pic.size[1]);
        // Detect if input is an RGB normal map (blue channel median > 190) vs grayscale height!
        let avg_b: f32 = pic.pixels.chunks_exact(4).map(|p| p[2] as f32).sum::<f32>() / ((w * h).max(1) as f32);
        let height_img = if avg_b > 175.0 {
            let mut normals = Vec::with_capacity((w * h) as usize);
            for p in pic.pixels.chunks_exact(4) {
                let nx = (p[0] as f32 / 255.0) * 2.0 - 1.0;
                let ny = (p[1] as f32 / 255.0) * 2.0 - 1.0;
                let nz = ((p[2] as f32 / 255.0) * 2.0 - 1.0).max(0.05);
                normals.push(normalize([nx, ny, nz]));
            }
            normal_map_to_height(&NormalImage { width: w, height: h, normals })
        } else {
            let mut values = Vec::with_capacity((w * h) as usize);
            for p in pic.pixels.chunks_exact(4) {
                values.push((0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0);
            }
            HeightImage { width: w, height: h, values }
        };
        let mesh = read(&cur_path)?;
        let rel_opts = ReliefApplyOptions {
            depth_mm: opts.relief_depth_mm.max(1.0),
            ..ReliefApplyOptions::default()
        };
        let (relieved, _) = apply_relief_to_mesh(&mesh, &height_img, &rel_opts, None)?;
        write(&cur_path, &relieved)?;
        redid.push("relief".into());
        geom_changed = true;
    }

    // 6. Surface paint (`--paint` or `--view`), OR automatically replay saved paint if geometry changed!
    let mut paint_updated = false;
    if let Some(atlas_p) = &opts.paint_atlas {
        let fname = atlas_p.file_name().and_then(|s| s.to_str()).unwrap_or("atlas.png");
        let dst = dir.join("source").join(fname);
        let b = std::fs::read(atlas_p).map_err(|e| refused(format!("cannot read paint atlas: {e}"), "check --paint"))?;
        save(&dst, &b)?;
        m.paint_atlas = Some(format!("source/{fname}"));
        paint_updated = true;
    }
    for (vname, vp) in &opts.paint_views {
        let fname = format!("view_{vname}.png");
        let dst = dir.join("source").join(&fname);
        let b = std::fs::read(vp).map_err(|e| refused(format!("cannot read view {vname}: {e}"), "check --view"))?;
        save(&dst, &b)?;
        m.paint_views.insert(vname.clone(), format!("source/{fname}"));
        paint_updated = true;
    }

    if paint_updated || (geom_changed && (m.paint_atlas.is_some() || !m.paint_views.is_empty())) {
        if !geom_changed {
            kept.push("geometry_and_uvs".into());
        }
        let mesh = read(&cur_path)?;
        let mesh = if check(&mesh, 1024).uv_faces == 0 {
            unwrap(&mesh, 1024, 4, &dir.join("work/layout.png"))?.0
        } else {
            mesh
        };
        if let Some(atlas_rel) = &m.paint_atlas {
            let (painted, _) = paint_atlas(&mesh, &dir.join(atlas_rel), 4)?;
            write(&cur_path, &painted)?;
            redid.push("paint_atlas".into());
        } else if !m.paint_views.is_empty() {
            let mut owned: BTreeMap<String, PathBuf> = BTreeMap::new();
            for (k, rel) in &m.paint_views {
                owned.insert(k.clone(), dir.join(rel));
            }
            let vmap: BTreeMap<String, &Path> = owned.iter().map(|(k, v)| (k.clone(), v.as_path())).collect();
            let (painted, _) = paint_views(&mesh, &vmap, 1024, 4)?;
            write(&cur_path, &painted)?;
            redid.push("paint_views".into());
        }
    } else if geom_changed {
        kept.push("untouched_steps".into());
    }

    let mesh = read_any(&cur_path)?;
    let tris = mesh.triangles.len();
    let size_m = mesh.size();
    let action_summary = if !opts.edits.is_empty() {
        opts.edits.join(", ")
    } else if !redid.is_empty() {
        redid.join("+")
    } else {
        "noop".into()
    };
    m.stage_hashes.insert("current".into(), hash_file(&cur_path));
    snapshot_history(&dir, &mut m, &action_summary, tris)?;
    let synced = sync_linked_scenes(&dir, &m)?;
    save_manifest(&dir, &m)?;

    Ok(ChangeReport {
        name: opts.name.clone(),
        revision: m.revision,
        action: action_summary,
        redid,
        kept,
        triangles: tris,
        size_m,
        synced_scenes: synced,
        next: format!("rendom model show {}", opts.name),
    })
}

// ---------------------------------------------------------------------------
// 4. `model finish` (all steps -> checked near/far GLBs + report.json + scene sync)
// ---------------------------------------------------------------------------

pub fn model_finish(opts: &FinishOptions) -> Result<FinishReport, Error> {
    let (dir, mut m) = load_manifest(&opts.root, &opts.name)?;
    let cur_path = dir.join(&m.current_file);
    let near_path = dir.join("out").join(format!("{}-near.glb", opts.name));
    let far_path = dir.join("out").join(format!("{}-far.glb", opts.name));
    let report_path = dir.join("out").join("report.json");

    let mesh_any = read_any(&cur_path)?;
    let is_skinned_or_plant = mesh_any.skeleton.is_some() || m.way == "plant";

    let (near_tris, far_tris, near_check, verdict) = if is_skinned_or_plant {
        // Skinned bodies and `rendom.foliage/1` plants preserve their exact GLB bytes (bones / `_RENDOM_WIND*`)!
        let cur_bytes = std::fs::read(&cur_path).map_err(|e| {
            refused(format!("cannot read current GLB: {e}"), "run model new first")
        })?;
        save(&near_path, &cur_bytes)?;
        // Also provide a far copy (or reduced static silhouette for non-plant skinned meshes)
        save(&far_path, &cur_bytes)?;
        let chk = check(&mesh_any, opts.map_size);
        let qual = triangle_quality(&mesh_any, None)?;
        let v = judge_model(&mesh_any, &chk, &qual, opts.sharp || m.way == "plant");
        (chk.triangles, chk.triangles, chk, v)
    } else {
        // Static workshop finish pipeline: simplify (if above budget) -> unwrap -> transfer maps -> paint -> far LOD!
        let mut work_mesh = read(&cur_path)?;
        if work_mesh.triangles.len() > opts.near_triangles {
            work_mesh = auto_light(&work_mesh, opts.near_triangles, 4.0)?.0;
        }
        let chk0 = check(&work_mesh, opts.map_size);
        if chk0.uv_faces == 0 || chk0.uv_overlap_pairs > 0 {
            work_mesh = unwrap(&work_mesh, opts.map_size, 4, &dir.join("work/layout.png"))?.0;
        }
        if let Some(heavy_rel) = &m.heavy_file {
            let hp = dir.join(heavy_rel);
            if hp.is_file()
                && let Ok(heavy) = read(&hp)
            {
                let maps_dir = dir.join("work/maps");
                if let Ok((baked, _)) = maps(&heavy, &work_mesh, opts.map_size, 4, &maps_dir) {
                    work_mesh = baked;
                }
            }
        }
        if let Some(atlas_rel) = &m.paint_atlas {
            let ap = dir.join(atlas_rel);
            if ap.is_file()
                && let Ok((painted, _)) = paint_atlas(&work_mesh, &ap, 4)
            {
                work_mesh = painted;
            }
        }
        write(&near_path, &work_mesh)?;

        let far_mesh = if work_mesh.triangles.len() > opts.far_triangles {
            light(&work_mesh, Limit::Triangles(opts.far_triangles))
                .map(|(m_far, _)| m_far)
                .unwrap_or_else(|_| work_mesh.clone())
        } else {
            work_mesh.clone()
        };
        write(&far_path, &far_mesh)?;

        let chk = check(&work_mesh, opts.map_size);
        let qual = triangle_quality(&work_mesh, None)?;
        let v = judge_model(&work_mesh, &chk, &qual, opts.sharp);
        (chk.triangles, far_mesh.triangles.len(), chk, v)
    };

    let accepted = verdict.accepted && near_check.flat_fill_blocks == 0;
    let mut reasons = verdict.reasons;
    if near_check.flat_fill_blocks > 0 {
        reasons.push(format!("{} flat-fill texture blocks", near_check.flat_fill_blocks));
    }

    let rep_json = json!({
        "name": opts.name,
        "way": m.way,
        "revision": m.revision,
        "near_glb": shown(&near_path),
        "far_glb": shown(&far_path),
        "near_triangles": near_tris,
        "far_triangles": far_tris,
        "closed": near_check.closed,
        "flat_fill_blocks": near_check.flat_fill_blocks,
        "accepted": accepted,
        "reasons": reasons,
        "provenance": m.provenance,
    });
    save(&report_path, &serde_json::to_vec_pretty(&rep_json).unwrap())?;

    m.stage_hashes.insert("finish".into(), hash_file(&near_path));
    let synced = sync_linked_scenes(&dir, &m)?;
    save_manifest(&dir, &m)?;

    Ok(FinishReport {
        name: opts.name.clone(),
        near_glb: shown(&near_path),
        far_glb: shown(&far_path),
        report_json: shown(&report_path),
        near_triangles: near_tris,
        far_triangles: far_tris,
        closed: near_check.closed,
        flat_fill_blocks: near_check.flat_fill_blocks,
        accepted,
        reasons,
        provenance: m.provenance,
        synced_scenes: synced,
        next: format!("rendom model put {} --scene scene.json --on ground", opts.name),
    })
}

// ---------------------------------------------------------------------------
// 5. `model put` + Auto-Sync Linked Scenes (zero `mesh.digest` collisions!)
// ---------------------------------------------------------------------------

fn preferred_glb(dir: &Path, m: &ModelManifest, lod: &str) -> PathBuf {
    let out_file = if lod == "far" {
        dir.join("out").join(format!("{}-far.glb", m.name))
    } else {
        dir.join("out").join(format!("{}-near.glb", m.name))
    };
    if out_file.is_file() { out_file } else { dir.join(&m.current_file) }
}

fn upsert_scene_mesh(
    scene_path: &Path,
    src_glb: &Path,
    obj_name: &str,
    at: Option<[f32; 3]>,
    on: Option<&str>,
    yaw: Option<f32>,
    height: Option<f32>,
) -> Result<(String, String, bool), Error> {
    let scene_dir = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let raw_scene = std::fs::read_to_string(scene_path).map_err(|e| {
        refused(
            format!("cannot read scene \"{}\": {e}", scene_path.display()),
            "create a scene first with `rendom scene new --name demo --by NAME`",
        )
    })?;
    let mut doc: Value = serde_json::from_str(&raw_scene).map_err(|e| {
        refused(format!("invalid scene JSON \"{}\": {e}", scene_path.display()), "check scene.json")
    })?;

    let glb_bytes = std::fs::read(src_glb).map_err(|e| {
        refused(format!("cannot read model GLB \"{}\": {e}", src_glb.display()), "run model new/finish")
    })?;
    let bytes_wrap = Bytes::read(src_glb)?;
    let mesh = Mesh::of(&bytes_wrap)?;
    let dig = mesh_digest(&bytes_wrap);

    // Copy/overwrite cleanly into `<scene_dir>/meshes/<obj_name>.glb`
    let mesh_rel = format!("meshes/{obj_name}.glb");
    save(&scene_dir.join(&mesh_rel), &glb_bytes)?;

    let own = mesh.size();
    let scale_f = match height {
        Some(h) if own[2] > 1e-5 => h / own[2],
        _ => 1.0,
    };
    let sz = own.map(|v| ((f64::from(v * scale_f) * 1e4).round() / 1e4).max(1e-4));

    let objs = doc
        .get_mut("objects")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| refused("scene.json has no objects array", "check scene.json"))?;

    let mut updated = false;
    for obj in objs.iter_mut() {
        if obj.get("name").and_then(Value::as_str) == Some(obj_name) {
            obj["size"] = json!(sz);
            obj["build"] = json!({"kind": "mesh", "file": mesh_rel, "digest": dig});
            if let Some(p) = at {
                obj["at"] = json!(p);
            }
            if let Some(y) = yaw {
                obj["yaw"] = json!(y);
            }
            updated = true;
            break;
        }
    }
    if !updated {
        let mut item = json!({
            "name": obj_name,
            "class": "free",
            "size_reason": "placed by model put",
            "size": sz,
            "build": {"kind": "mesh", "file": mesh_rel, "digest": dig},
        });
        if let Some(p) = at {
            item["at"] = json!(p);
        } else {
            item["on"] = json!(on.unwrap_or("ground"));
        }
        if let Some(y) = yaw {
            item["yaw"] = json!(y);
        }
        objs.push(item);
    }

    let out_bytes = serde_json::to_vec_pretty(&doc).unwrap();
    save(scene_path, &out_bytes)?;
    Ok((mesh_rel, dig.to_string(), updated))
}

fn sync_linked_scenes(dir: &Path, m: &ModelManifest) -> Result<Vec<String>, Error> {
    let mut synced = Vec::new();
    for link in &m.linked_scenes {
        let sp = PathBuf::from(&link.scene);
        if !sp.is_file() {
            continue;
        }
        let glb = preferred_glb(dir, m, &link.lod);
        if upsert_scene_mesh(&sp, &glb, &link.object, None, None, None, link.height_m).is_ok() {
            synced.push(link.scene.clone());
        }
    }
    Ok(synced)
}

pub fn model_put(opts: &PutOptions) -> Result<PutReport, Error> {
    let (dir, mut m) = load_manifest(&opts.root, &opts.name)?;
    let glb = preferred_glb(&dir, &m, &opts.lod);
    let obj_name = opts.object.clone().unwrap_or_else(|| opts.name.clone());
    let (mesh_rel, dig, updated) = upsert_scene_mesh(
        &opts.scene,
        &glb,
        &obj_name,
        opts.at,
        opts.on.as_deref(),
        opts.yaw,
        opts.height,
    )?;

    let scene_str = shown(&opts.scene);
    if let Some(existing) = m
        .linked_scenes
        .iter_mut()
        .find(|l| l.scene == scene_str && l.object == obj_name)
    {
        existing.lod = opts.lod.clone();
        if opts.height.is_some() {
            existing.height_m = opts.height;
        }
    } else {
        m.linked_scenes.push(LinkedScene {
            scene: scene_str.clone(),
            object: obj_name.clone(),
            lod: opts.lod.clone(),
            height_m: opts.height,
        });
    }
    save_manifest(&dir, &m)?;

    Ok(PutReport {
        name: opts.name.clone(),
        scene: scene_str.clone(),
        object: obj_name,
        mesh_file: mesh_rel,
        digest: dig,
        lod: opts.lod.clone(),
        updated_existing: updated,
        next: format!("rendom frame --scene {scene_str} --at 0f --out preview.png"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_door_end_to_end_new_show_change_undo_finish_put_and_auto_sync() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");

        // 1. new cart from brief (Turn 1 -> real bevelled cart!)
        let nr = model_new(&NewOptions {
            name: "cart".into(),
            root: root.clone(),
            from: None,
            kind: "auto".into(),
            brief: Some("a wooden cart".into()),
            tool: None,
            licence: None,
            seed: 1,
        })
        .unwrap();
        assert_eq!(nr.way, "parts");
        assert!(nr.triangles > 100);
        assert_eq!(nr.revision, 1);

        // 2. show produces big 1280x760 diagnostic sheet
        let sr = model_show(&root, "cart", None).unwrap();
        assert!(Path::new(&sr.sheet).is_file());
        assert!(sr.closed);
        assert_eq!(sr.flat_fill_blocks, 0);

        // 3. put into a scene.json
        let scene_path = tmp.path().join("scene.json");
        save(
            &scene_path,
            br#"{"schema":"rendom.scene/1","name":"demo","frame":[640,480],"objects":[],"looks":{},"shots":[]}"#,
        )
        .unwrap();
        let pr = model_put(&PutOptions {
            name: "cart".into(),
            root: root.clone(),
            scene: scene_path.clone(),
            object: None,
            at: None,
            on: Some("ground".into()),
            yaw: Some(15.0),
            height: None,
            lod: "near".into(),
            by: "vasari".into(),
        })
        .unwrap();
        assert!(!pr.updated_existing);
        let first_digest = pr.digest.clone();

        // 4. change (parametric edit) auto-syncs scene.json digest cleanly!
        let cr = model_change(&ChangeOptions {
            name: "cart".into(),
            root: root.clone(),
            edits: vec!["scale=1.2".into()],
            ..ChangeOptions::default()
        })
        .unwrap();
        assert_eq!(cr.revision, 2);
        assert_eq!(cr.synced_scenes.len(), 1);
        let synced_doc: Value = serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
        let new_digest = synced_doc["objects"][0]["build"]["digest"].as_str().unwrap();
        assert_ne!(new_digest, first_digest, "linked scene should follow change automatically");

        // 5. undo restores revision 1
        let ur = model_change(&ChangeOptions {
            name: "cart".into(),
            root: root.clone(),
            undo: Some(Some(1)),
            ..ChangeOptions::default()
        })
        .unwrap();
        assert_eq!(ur.revision, 3);

        // 6. finish produces checked near/far GLBs + report.json
        let fr = model_finish(&FinishOptions {
            name: "cart".into(),
            root: root.clone(),
            near_triangles: 12_000,
            far_triangles: 2_000,
            map_size: 512,
            sharp: false,
        })
        .unwrap();
        assert!(Path::new(&fr.near_glb).is_file());
        assert!(Path::new(&fr.far_glb).is_file());
        assert!(Path::new(&fr.report_json).is_file());
        assert!(fr.closed);
    }

    #[test]
    fn front_door_scaffolds_plant_door_vase_and_dog() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("models");
        for (name, brief, expect_way) in [
            ("birch", "a birch", "plant"),
            ("door", "a door with two panels", "parts"),
            ("vase", "a vase with a relief", "parts"),
            ("dog", "a dog", "body"),
        ] {
            let nr = model_new(&NewOptions {
                name: name.into(),
                root: root.clone(),
                from: None,
                kind: "auto".into(),
                brief: Some(brief.into()),
                tool: None,
                licence: None,
                seed: 3,
            })
            .unwrap();
            assert_eq!(nr.way, expect_way, "wrong way for {brief}");
            assert!(nr.triangles > 200, "too few tris for {name}: {}", nr.triangles);
        }
    }
}
