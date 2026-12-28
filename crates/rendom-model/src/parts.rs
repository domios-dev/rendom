//! Build clean, star-free multi-part models directly from geometric primitives,
//! emit matching Slang distance functions from the same spec, and fit isolated
//! baked SDF parts back to clean primitives.

use crate::check::shape;
use crate::parts_ball::{BallParams, BallPolyhedron, ball_slang_expr, build_ball};
use crate::parts_flute::{FlutedShaftParams, build_fluted_shaft, fluted_slang_expr};
use crate::parts_leaf::{
    LeafParams, VoluteParams, build_leaf, build_volute, leaf_slang_expr, volute_slang_expr,
};
use crate::planar::{distance, make_tree};
use crate::relief::{HeightImage, NormalImage, ReliefSurface, build_relief_geometry, normal_map_to_height};
use crate::{refused, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, cross, dot, scale, sub};
use rendom_mesh::{Corner, Material, Mesh, Part};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    On,
    Above,
    Below,
    LeftOf,
    RightOf,
    FrontOf,
    BackOf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placement {
    pub relation: Relation,
    pub target: String,
    #[serde(default)]
    pub gap_m: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Wear {
    #[serde(default = "default_seed")]
    pub seed: u32,
    #[serde(default = "default_wear_mm")]
    pub amount_mm: f32,
    #[serde(default = "default_wear_freq")]
    pub frequency: f32,
}

fn default_seed() -> u32 {
    1
}
fn default_wear_mm() -> f32 {
    3.0
}
fn default_wear_freq() -> f32 {
    24.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Repeat {
    Linear {
        count: usize,
        step_m: Vec3,
    },
    Ring {
        count: usize,
        radius_m: f32,
        #[serde(default)]
        start_deg: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Primitive {
    Board {
        size_m: Vec3,
    },
    Post {
        radius_m: f32,
        height_m: f32,
        #[serde(default = "default_sides")]
        sides: u32,
    },
    Cone {
        bottom_radius_m: f32,
        top_radius_m: f32,
        height_m: f32,
        #[serde(default = "default_sides")]
        sides: u32,
    },
    Turned {
        /// Pairs of `[radius_m, z_m]` ordered from bottom to top.
        profile_rz: Vec<[f32; 2]>,
        #[serde(default = "default_sides")]
        sides: u32,
    },
    Swept {
        path_m: Vec<Vec3>,
        radius_m: f32,
        #[serde(default = "default_swept_sides")]
        sides: u32,
    },
    Plate {
        outline_m: Vec<[f32; 2]>,
        thickness_m: f32,
    },
    /// Wall/panel with a rounded rectangular cut-out opening (windows, doors, lantern walls).
    /// Lies in X × Z with thickness along Y. Built as pure quad rings: closed, 0 stars.
    Frame {
        outer_m: [f32; 2],
        inner_m: [f32; 2],
        thickness_m: f32,
        #[serde(default)]
        outer_corner_mm: f32,
        #[serde(default = "default_inner_corner_mm")]
        inner_corner_mm: f32,
        #[serde(default = "default_frame_segments")]
        corner_segments: u32,
        #[serde(default)]
        opening_offset_m: [f32; 2],
    },
    Roof {
        bottom_m: [f32; 2],
        top_m: [f32; 2],
        height_m: f32,
    },
    Knob {
        radius_m: Vec3,
        #[serde(default = "default_knob_segments")]
        segments: u32,
    },
    Hewn {
        size_m: Vec3,
        #[serde(default = "default_seed")]
        seed: u32,
        #[serde(default = "default_wear_mm")]
        chip_mm: f32,
    },
    /// Panelled ball from a spherical polyhedron (truncated_icosahedron, cube, dodecahedron, geodesic).
    Ball {
        radius_m: f32,
        #[serde(default)]
        polyhedron: BallPolyhedron,
        #[serde(default = "default_ball_subdivisions")]
        subdivisions: u32,
        #[serde(default = "default_ball_seam_width_mm")]
        seam_width_mm: f32,
        #[serde(default = "default_ball_seam_depth_mm")]
        seam_depth_mm: f32,
        #[serde(default = "default_ball_dome_mm")]
        dome_mm: f32,
        #[serde(default = "default_ball_frequency")]
        frequency: u32,
        #[serde(default)]
        alt_material_id: Option<u32>,
    },
    /// Fluted column shaft with classical entasis swelling and rounded conch flute ends.
    FlutedShaft {
        bottom_radius_m: f32,
        top_radius_m: f32,
        height_m: f32,
        #[serde(default = "default_entasis_mm")]
        entasis_mm: f32,
        #[serde(default = "default_flutes")]
        flutes: u32,
        #[serde(default = "default_flute_depth_mm")]
        flute_depth_mm: f32,
        #[serde(default = "default_fillet_share")]
        fillet_share: f32,
        #[serde(default = "default_end_margin_m")]
        end_margin_m: f32,
        #[serde(default = "default_end_round_m")]
        end_round_m: f32,
        #[serde(default = "default_samples_per_flute")]
        samples_per_flute: u32,
        #[serde(default = "default_axial_rings")]
        axial_rings: u32,
        #[serde(default)]
        chip_seed: u32,
        #[serde(default)]
        chip_breaks: u32,
    },
    /// Sculpted classical acanthus leaf with compound S-curve curl, serrated lobes, and bevelled edges.
    Leaf {
        height_m: f32,
        width_m: f32,
        #[serde(default = "default_leaf_thickness_mm")]
        thickness_mm: f32,
        #[serde(default = "default_leaf_curl_deg")]
        curl_deg: f32,
        #[serde(default = "default_leaf_lean_m")]
        outward_lean_m: f32,
        #[serde(default = "default_leaf_lobes")]
        lobes: u32,
        #[serde(default = "default_leaf_vein_mm")]
        vein_depth_mm: f32,
        #[serde(default)]
        cup_radius_m: f32,
        #[serde(default = "default_leaf_sub_u")]
        subdivisions_u: u32,
        #[serde(default = "default_leaf_sub_v")]
        subdivisions_v: u32,
        /// Optional 16-bit height picture driving the leaf silhouette and carved rib relief.
        #[serde(default)]
        height_png: Option<String>,
        /// Optional RGB normal map (e.g. StableNormal) baked onto every repeated leaf instance.
        #[serde(default)]
        normal_png: Option<String>,
    },
    /// Tapering 3D spiral scroll volute for Corinthian or Ionic capitals.
    Volute {
        start_radius_m: f32,
        end_radius_m: f32,
        stem_height_m: f32,
        stem_reach_m: f32,
        spiral_radius_m: f32,
        #[serde(default = "default_volute_turns")]
        scroll_turns: f32,
        #[serde(default = "default_volute_sides")]
        sides: u32,
        #[serde(default = "default_volute_steps")]
        steps: u32,
    },
    /// Displaced bas-relief part driven by a 16-bit height picture (and optional normal map)
    /// laid on a plate or cylinder.
    Relief {
        height_png: String,
        #[serde(default)]
        normal_png: Option<String>,
        surface: ReliefSurface,
        #[serde(default = "default_relief_depth_mm")]
        depth_mm: f32,
        #[serde(default = "default_relief_blur_px")]
        macro_blur_px: f32,
    },
    /// Reusable closed `.glb` mesh imported as a part primitive (works with `Repeat::Ring`,
    /// `at_m`, `rotate_deg`, and `mirror`, e.g. one sculpted acanthus leaf repeated 16x).
    Mesh {
        file: String,
        #[serde(default)]
        scale_m: Option<Vec3>,
        #[serde(default)]
        center_xy: bool,
        #[serde(default)]
        ground_z: bool,
    },
}

fn default_entasis_mm() -> f32 {
    10.0
}
fn default_flutes() -> u32 {
    24
}
fn default_flute_depth_mm() -> f32 {
    14.0
}
fn default_fillet_share() -> f32 {
    0.22
}
fn default_end_margin_m() -> f32 {
    0.055
}
fn default_end_round_m() -> f32 {
    0.045
}
fn default_samples_per_flute() -> u32 {
    6
}
fn default_axial_rings() -> u32 {
    26
}
fn default_leaf_thickness_mm() -> f32 {
    22.0
}
fn default_leaf_curl_deg() -> f32 {
    82.0
}
fn default_leaf_lean_m() -> f32 {
    0.055
}
fn default_leaf_lobes() -> u32 {
    7
}
fn default_leaf_vein_mm() -> f32 {
    8.5
}
fn default_leaf_sub_u() -> u32 {
    10
}
fn default_leaf_sub_v() -> u32 {
    14
}
fn default_volute_turns() -> f32 {
    1.35
}
fn default_volute_sides() -> u32 {
    8
}
fn default_volute_steps() -> u32 {
    24
}
fn default_relief_depth_mm() -> f32 {
    16.0
}
fn default_relief_blur_px() -> f32 {
    2.2
}

fn default_ball_subdivisions() -> u32 {
    5
}
fn default_ball_seam_width_mm() -> f32 {
    7.0
}
fn default_ball_seam_depth_mm() -> f32 {
    2.2
}
fn default_ball_dome_mm() -> f32 {
    3.2
}
fn default_ball_frequency() -> u32 {
    2
}

fn default_sides() -> u32 {
    16
}
fn default_swept_sides() -> u32 {
    10
}
fn default_knob_segments() -> u32 {
    4
}
fn default_inner_corner_mm() -> f32 {
    25.0
}
fn default_frame_segments() -> u32 {
    3
}
fn default_taper() -> [f32; 2] {
    [1.0, 1.0]
}
fn default_bevel_segments() -> u32 {
    2
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartSpec {
    pub name: String,
    pub primitive: Primitive,
    #[serde(default)]
    pub at_m: Vec3,
    #[serde(default)]
    pub rotate_deg: Vec3,
    #[serde(default)]
    pub place: Option<Placement>,
    #[serde(default)]
    pub bevel_mm: f32,
    #[serde(default = "default_bevel_segments")]
    pub bevel_segments: u32,
    #[serde(default = "default_taper")]
    pub taper: [f32; 2],
    #[serde(default)]
    pub lean: [f32; 2],
    #[serde(default)]
    pub bend_deg: f32,
    #[serde(default)]
    pub wear: Option<Wear>,
    #[serde(default)]
    pub mirror: Vec<Axis>,
    #[serde(default)]
    pub repeat: Option<Repeat>,
    #[serde(default)]
    pub material_id: u32,
    /// Optional explicit quad-row subdivisions `[nx, ny, nz]` along board/roof axes.
    #[serde(default)]
    pub subdivisions: Option<[u32; 3]>,
}

impl PartSpec {
    pub fn board(name: impl Into<String>, size_m: Vec3) -> Self {
        Self {
            name: name.into(),
            primitive: Primitive::Board { size_m },
            at_m: [0.0; 3],
            rotate_deg: [0.0; 3],
            place: None,
            bevel_mm: 0.0,
            bevel_segments: 2,
            taper: [1.0, 1.0],
            lean: [0.0, 0.0],
            bend_deg: 0.0,
            wear: None,
            mirror: Vec::new(),
            repeat: None,
            material_id: 0,
            subdivisions: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMaterialSpec {
    pub id: u32,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_mat_colour")]
    pub colour: [f32; 3],
    #[serde(default = "default_mat_rough")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
}

fn default_mat_colour() -> [f32; 3] {
    [0.72, 0.72, 0.72]
}
fn default_mat_rough() -> f32 {
    0.55
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    #[serde(default)]
    pub uv_size: Option<u32>,
    #[serde(default)]
    pub uv_texels_per_metre: Option<f32>,
    /// Optional surface grain hint for generated Slang colour/relief (`wood`, `stone`, or `leather`).
    #[serde(default)]
    pub grain: Option<String>,
    /// Optional material palette indexed by `material_id`.
    #[serde(default)]
    pub materials: Vec<ModelMaterialSpec>,
    pub parts: Vec<PartSpec>,
}

#[derive(Debug, Serialize)]
pub struct BuiltPart {
    pub name: String,
    pub source_part: String,
    pub material_id: u32,
    pub first_triangle: u32,
    pub triangle_count: u32,
    pub bounds_m: [Vec3; 2],
}

#[derive(Debug, Serialize)]
pub struct PartsReport {
    pub name: String,
    pub part_count: usize,
    pub triangles: usize,
    pub uv_size: u32,
    pub texels_per_metre: f32,
    pub parts: Vec<BuiltPart>,
}

pub fn read_parts_spec(path: &Path) -> Result<ModelSpec, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        refused(
            format!("could not read parts spec {}: {e}", path.display()),
            "check the path to your *.parts.json file",
        )
    })?;
    let trimmed = text.trim_start_matches('\u{feff}');
    serde_json::from_str(trimmed).map_err(|e| {
        refused(
            format!("invalid parts spec {}: {e}", path.display()),
            "fix the JSON fields against `rendom guide models`",
        )
    })
}

pub fn write_parts_spec(path: &Path, spec: &ModelSpec) -> Result<(), Error> {
    let bytes = serde_json::to_vec_pretty(spec).map_err(|e| {
        refused(
            format!("could not serialize parts spec: {e}"),
            "check part values are finite",
        )
    })?;
    save(path, &bytes)
}

#[derive(Clone)]
struct Chart {
    /// Local triangles referencing `positions`, `normals`, and `uvs` (in metres).
    positions: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    tris: Vec<[usize; 3]>,
    material_id: Option<u32>,
}

struct PartGeom {
    name: String,
    source_part: String,
    material_id: u32,
    /// Welded vertex positions and triangle indices (for exact closedness & smooth normals).
    positions: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    /// Per-triangle corner UV charts (each triangle belongs to one chart for clean packing).
    charts: Vec<Chart>,
    bounds: [Vec3; 2],
}

fn vlen(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

fn unit(v: Vec3) -> Vec3 {
    let l = vlen(v);
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0; 3]
    }
}

fn hash3(p: Vec3, seed: u32) -> f32 {
    let ix = (p[0] * 1000.0).round() as i32 as u32;
    let iy = (p[1] * 1000.0).round() as i32 as u32;
    let iz = (p[2] * 1000.0).round() as i32 as u32;
    let mut h = ix.wrapping_mul(0x9E37_79B9)
        ^ iy.wrapping_mul(0x85EB_CA6B)
        ^ iz.wrapping_mul(0xC2B2_AE35)
        ^ seed.wrapping_mul(0x27D4_EB2D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFFFF) as f32 / 65535.0
}

fn smooth_noise(p: Vec3, freq: f32, seed: u32) -> f32 {
    let s = seed as f32 * 1.37;
    let a =
        (p[0] * freq + s).sin() * (p[1] * freq * 1.13 + s * 0.7).cos() * (p[2] * freq * 0.91).sin();
    let b = (p[0] * freq * 2.31 - s).cos() * (p[1] * freq * 1.97 + p[2] * freq * 2.11).sin();
    0.65 * a + 0.35 * b
}

fn rotate_xyz(p: Vec3, deg: Vec3) -> Vec3 {
    let [rx, ry, rz] = deg.map(f32::to_radians);
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let [x, y, z] = p;
    let (y1, z1) = (y * cx - z * sx, y * sx + z * cx);
    let (x2, z2) = (x * cy + z1 * sy, -x * sy + z1 * cy);
    [x2 * cz - y1 * sz, x2 * sz + y1 * cz, z2]
}

fn bounds_of(pts: &[Vec3]) -> [Vec3; 2] {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    [lo, hi]
}

fn apply_modifiers(
    positions: &mut [Vec3],
    edge_weight: &[f32],
    spec: &PartSpec,
    extra_wear: Option<Wear>,
) {
    if positions.is_empty() {
        return;
    }
    let [lo, hi] = bounds_of(positions);
    let height = (hi[2] - lo[2]).max(1e-6);

    // 1. Taper along Z (1.0 at bottom -> taper at top).
    if (spec.taper[0] - 1.0).abs() > 1e-6 || (spec.taper[1] - 1.0).abs() > 1e-6 {
        for p in positions.iter_mut() {
            let t = ((p[2] - lo[2]) / height).clamp(0.0, 1.0);
            p[0] *= 1.0 + (spec.taper[0] - 1.0) * t;
            p[1] *= 1.0 + (spec.taper[1] - 1.0) * t;
        }
    }

    // 2. Bend in XZ plane along Z.
    if spec.bend_deg.abs() > 1e-4 {
        let ang = spec.bend_deg.to_radians();
        let radius = height / ang;
        let z_mid = 0.5 * (lo[2] + hi[2]);
        for p in positions.iter_mut() {
            let dz = p[2] - z_mid;
            let theta = dz / radius;
            let r = radius - p[0];
            p[0] = radius - r * theta.cos();
            p[2] = z_mid + r * theta.sin();
        }
    }

    // 3. Lean (shear along Z: x += lx*z, y += ly*z).
    if spec.lean[0].abs() > 1e-6 || spec.lean[1].abs() > 1e-6 {
        for p in positions.iter_mut() {
            p[0] += spec.lean[0] * p[2];
            p[1] += spec.lean[1] * p[2];
        }
    }

    // 4. Wear (seeded edge chips pushed inward along radial/bevel direction).
    let wear = spec.wear.or(extra_wear);
    if let Some(w) = wear
        && w.amount_mm > 0.0
    {
        let amp = w.amount_mm * 0.001;
        let center = scale(add(lo, hi), 0.5);
        for (i, p) in positions.iter_mut().enumerate() {
            let ew = edge_weight.get(i).copied().unwrap_or(0.5);
            let n = smooth_noise(*p, w.frequency.max(2.0), w.seed);
            let h = hash3(*p, w.seed) - 0.5;
            // Concentrate chips on edges/corners while keeping flat faces subtle.
            let chip = (ew * (n.max(0.0) * 0.85 + h.max(0.0) * 0.45) + 0.12 * n) * amp;
            let dir = unit(sub(*p, center));
            *p = sub(*p, scale(dir, chip));
        }
    }

    // 5. Rotate in local space.
    if spec.rotate_deg.iter().any(|&a| a.abs() > 1e-5) {
        for p in positions.iter_mut() {
            *p = rotate_xyz(*p, spec.rotate_deg);
        }
    }
}

/// Build a zero-star bevelled box/frustum directly from a closed cube-grid.
/// - `bevel_segments == 0` or `bevel_m <= 0`: crisp 12-tri box (or subdivided box).
/// - `bevel_segments == 1`: exact 44-tri chamfered box (max valence 6, 0 stars).
/// - `bevel_segments == 2`: exact 108-tri 2-quad rounded box (max valence 6, 0 stars).
/// - `bevel_segments >= 3`: exact 252-tri 4-quad ultra-smooth rounded box (0 stars).
fn build_bevelled_box(
    size: Vec3,
    top_scale: [f32; 2],
    bevel_m: f32,
    bevel_segments: u32,
    subdivs: [u32; 3],
) -> (Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>) {
    let half = scale(size, 0.5);
    let min_half = half[0].min(half[1]).min(half[2]);
    let r = bevel_m.clamp(0.0, min_half * 0.48);
    let nx = subdivs[0].max(1) as usize;
    let ny = subdivs[1].max(1) as usize;
    let nz = subdivs[2].max(1) as usize;

    if r <= 1e-5 || bevel_segments == 0 {
        return build_cube_grid(half, top_scale, 0.0, 0, [nx, ny, nz]);
    }
    if bevel_segments == 1 && top_scale == [1.0, 1.0] {
        return build_chamfer_box(half, r, [nx, ny, nz]);
    }
    let k = if bevel_segments <= 2 { 1 } else { 2 };
    build_cube_grid(half, top_scale, r, k, [nx, ny, nz])
}

/// Intrinsic metric UV chart referencing welded vertex indices in `positions`.
struct ChartRef {
    tris: Vec<[(u32, [f32; 2]); 3]>,
    material_id: Option<u32>,
}

impl ChartRef {
    fn plain(tris: Vec<[(u32, [f32; 2]); 3]>) -> Self {
        Self {
            tris,
            material_id: None,
        }
    }
}

/// Build a closed cube-grid rounded box/frustum with `k` bevel subdivisions on
/// each side of every cube edge (giving `2*k` quads across every 90-deg bevel
/// and `3*k*k` quads on every spherical corner — 100% pure quads, max degree 6!).
fn build_cube_grid(
    half: Vec3,
    top_scale: [f32; 2],
    r: f32,
    k: usize,
    n: [usize; 3],
) -> (Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>) {
    let inner = [
        (half[0] - r).max(1e-6),
        (half[1] - r).max(1e-6),
        (half[2] - r).max(1e-6),
    ];
    let dims = [2 * k + n[0], 2 * k + n[1], 2 * k + n[2]];

    // For axis index i in 0..=dims[axis], return (core_coord, sphere_dir_coord, is_bevel).
    let axis_coord = |axis: usize, i: usize| -> (f32, f32, bool) {
        if k == 0 {
            let t = i as f32 / n[axis] as f32;
            (-half[axis] + 2.0 * half[axis] * t, 0.0, false)
        } else if i < k {
            let frac = (k - i) as f32 / k as f32;
            let ang = frac * std::f32::consts::FRAC_PI_4;
            (-inner[axis], -ang.tan(), true)
        } else if i <= k + n[axis] {
            let t = (i - k) as f32 / n[axis] as f32;
            (-inner[axis] + 2.0 * inner[axis] * t, 0.0, false)
        } else {
            let frac = (i - (k + n[axis])) as f32 / k as f32;
            let ang = frac * std::f32::consts::FRAC_PI_4;
            (inner[axis], ang.tan(), true)
        }
    };

    // Cumulative metric arc length along each grid axis for exact zero-overlap UVs.
    let axis_arc: [Vec<f32>; 3] = std::array::from_fn(|axis| {
        let mut arc = vec![0.0_f32; dims[axis] + 1];
        for i in 1..=dims[axis] {
            let (c0, u0, _) = axis_coord(axis, i - 1);
            let (c1, u1, _) = axis_coord(axis, i);
            let step = (c1 - c0).abs() + r * (u1.atan() - u0.atan()).abs();
            arc[i] = arc[i - 1] + step.max(1e-4);
        }
        arc
    });

    let mut vert_map: HashMap<[usize; 3], u32> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();
    let mut edge_weight: Vec<f32> = Vec::new();

    let mut get_vert = |grid: [usize; 3], face_n: Vec3| -> u32 {
        *vert_map.entry(grid).or_insert_with(|| {
            let (cx, ux, bx) = axis_coord(0, grid[0]);
            let (cy, uy, by) = axis_coord(1, grid[1]);
            let (cz, uz, bz) = axis_coord(2, grid[2]);
            let mut u = [ux, uy, uz];
            if dot(u, u) < 1e-12 {
                u = face_n;
            }
            let z_frac = ((cz + inner[2]) / (2.0 * inner[2]).max(1e-6)).clamp(0.0, 1.0);
            let sx = 1.0 + (top_scale[0] - 1.0) * z_frac;
            let sy = 1.0 + (top_scale[1] - 1.0) * z_frac;
            let core = [cx * sx, cy * sy, cz];
            let dir = if r > 0.0 {
                let mut d = u;
                if (top_scale[0] - 1.0).abs() > 1e-4 && d[0].abs() > 1e-4 {
                    let slope = (1.0 - top_scale[0]) * inner[0] / (2.0 * inner[2]).max(1e-6);
                    d[2] += slope * d[0].abs();
                }
                if (top_scale[1] - 1.0).abs() > 1e-4 && d[1].abs() > 1e-4 {
                    let slope = (1.0 - top_scale[1]) * inner[1] / (2.0 * inner[2]).max(1e-6);
                    d[2] += slope * d[1].abs();
                }
                unit(d)
            } else {
                [0.0; 3]
            };
            let place = add(core, scale(dir, r));
            let bevel_axes = usize::from(bx) + usize::from(by) + usize::from(bz);
            let ew = match bevel_axes {
                0 => 0.0,
                1 => 0.35,
                2 => 0.85,
                _ => 1.0,
            };
            let id = positions.len() as u32;
            positions.push(place);
            edge_weight.push(ew);
            id
        })
    };

    // Orient face UVs so adjacent bevel borders share consistent tangent directions
    // (for example, +U along +X on +Z, -Z and -Y so roof eaves share one tangent frame).
    let faces: [(usize, bool, usize, usize, bool, bool, Vec3); 6] = [
        (2, true, 0, 1, false, false, [0.0, 0.0, 1.0]),
        (2, false, 0, 1, false, true, [0.0, 0.0, -1.0]),
        (0, true, 1, 2, false, false, [1.0, 0.0, 0.0]),
        (0, false, 1, 2, true, false, [-1.0, 0.0, 0.0]),
        (1, true, 0, 2, true, false, [0.0, 1.0, 0.0]),
        (1, false, 0, 2, false, false, [0.0, -1.0, 0.0]),
    ];

    let mut tris = Vec::new();
    let mut charts = Vec::with_capacity(6);
    for (fa, high, ua, va, flip_u, flip_v, fnrm) in faces {
        let fixed_i = if high { dims[fa] } else { 0 };
        let du = dims[ua];
        let dv = dims[va];
        let u_total = axis_arc[ua][du];
        let v_total = axis_arc[va][dv];
        let mut ctris = Vec::with_capacity(du * dv * 2);
        for iv in 0..dv {
            for iu in 0..du {
                let u0 = if flip_u { du - iu } else { iu };
                let u1 = if flip_u { du - iu - 1 } else { iu + 1 };
                let v0 = if flip_v { dv - iv } else { iv };
                let v1 = if flip_v { dv - iv - 1 } else { iv + 1 };
                let mk = |u, v| {
                    let mut g = [0usize; 3];
                    g[fa] = fixed_i;
                    g[ua] = u;
                    g[va] = v;
                    g
                };
                let a = get_vert(mk(u0, v0), fnrm);
                let b = get_vert(mk(u1, v0), fnrm);
                let c = get_vert(mk(u1, v1), fnrm);
                let d = get_vert(mk(u0, v1), fnrm);
                let uv_u = |ui: usize| {
                    if flip_u {
                        u_total - axis_arc[ua][ui]
                    } else {
                        axis_arc[ua][ui]
                    }
                };
                let uv_v = |vi: usize| {
                    if flip_v {
                        v_total - axis_arc[va][vi]
                    } else {
                        axis_arc[va][vi]
                    }
                };
                let uva = [uv_u(u0), uv_v(v0)];
                let uvb = [uv_u(u1), uv_v(v0)];
                let uvc = [uv_u(u1), uv_v(v1)];
                let uvd = [uv_u(u0), uv_v(v1)];
                tris.push([a, b, c]);
                tris.push([a, c, d]);
                ctris.push([(a, uva), (b, uvb), (c, uvc)]);
                ctris.push([(a, uva), (c, uvc), (d, uvd)]);
            }
        }
        charts.push(ChartRef::plain(ctris));
    }

    (positions, edge_weight, tris, charts)
}

/// Exact 44-triangle (for n=[1,1,1]) 1-segment chamfered box:
/// 6 flat faces + 12 bevel quads + 8 triangular corners. Max valence 6, 0 stars!
fn build_chamfer_box(
    half: Vec3,
    r: f32,
    n: [usize; 3],
) -> (Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>) {
    let inner = [
        (half[0] - r).max(1e-6),
        (half[1] - r).max(1e-6),
        (half[2] - r).max(1e-6),
    ];
    let mut positions = Vec::new();
    let mut edge_weight = Vec::new();
    let mut tris = Vec::new();
    let mut charts = Vec::new();

    let specs: [(usize, f32, usize, usize, bool); 6] = [
        (2, 1.0, 0, 1, false),
        (2, -1.0, 0, 1, true),
        (0, 1.0, 1, 2, false),
        (0, -1.0, 1, 2, true),
        (1, 1.0, 2, 0, false),
        (1, -1.0, 2, 0, true),
    ];
    let mut grids: Vec<Vec<Vec<u32>>> = Vec::with_capacity(6);
    for &(fa, sign, ua, va, flip_u) in &specs {
        let nu = n[ua];
        let nv = n[va];
        let mut grid = vec![vec![0u32; nv + 1]; nu + 1];
        for iu in 0..=nu {
            for iv in 0..=nv {
                let mut p = [0.0; 3];
                p[fa] = sign * half[fa];
                p[ua] = -inner[ua] + 2.0 * inner[ua] * (iu as f32 / nu as f32);
                p[va] = -inner[va] + 2.0 * inner[va] * (iv as f32 / nv as f32);
                let on_edge = iu == 0 || iu == nu || iv == 0 || iv == nv;
                let id = positions.len() as u32;
                positions.push(p);
                edge_weight.push(if on_edge { 0.9 } else { 0.0 });
                grid[iu][iv] = id;
            }
        }
        let wu = 2.0 * inner[ua];
        let wv = 2.0 * inner[va];
        let mut ctris = Vec::new();
        for iv in 0..nv {
            for iu in 0..nu {
                let (u0, u1) = if flip_u { (iu + 1, iu) } else { (iu, iu + 1) };
                let a = grid[u0][iv];
                let b = grid[u1][iv];
                let c = grid[u1][iv + 1];
                let d = grid[u0][iv + 1];
                let xu0 = wu * (iu as f32 / nu as f32);
                let xu1 = wu * ((iu + 1) as f32 / nu as f32);
                let yv0 = wv * (iv as f32 / nv as f32);
                let yv1 = wv * ((iv + 1) as f32 / nv as f32);
                tris.push([a, b, c]);
                tris.push([a, c, d]);
                ctris.push([(a, [xu0, yv0]), (b, [xu1, yv0]), (c, [xu1, yv1])]);
                ctris.push([(a, [xu0, yv0]), (c, [xu1, yv1]), (d, [xu0, yv1])]);
            }
        }
        charts.push(ChartRef::plain(ctris));
        grids.push(grid);
    }

    let face_vert = |f: usize, coord: [usize; 3]| -> u32 {
        let (_, _, ua, va, _) = specs[f];
        grids[f][coord[ua]][coord[va]]
    };

    let bevel_w = r * std::f32::consts::SQRT_2;
    for a1 in 0..3 {
        let a2 = (a1 + 1) % 3;
        let run = (a1 + 2) % 3;
        for &s1 in &[-1i32, 1] {
            for &s2 in &[-1i32, 1] {
                let f1 = match (a1, s1 > 0) {
                    (2, true) => 0,
                    (2, false) => 1,
                    (0, true) => 2,
                    (0, false) => 3,
                    (1, true) => 4,
                    _ => 5,
                };
                let f2 = match (a2, s2 > 0) {
                    (2, true) => 0,
                    (2, false) => 1,
                    (0, true) => 2,
                    (0, false) => 3,
                    (1, true) => 4,
                    _ => 5,
                };
                let mut n1 = [0.0; 3];
                n1[a1] = s1 as f32;
                let mut n2 = [0.0; 3];
                n2[a2] = s2 as f32;
                let out_hint = add(n1, n2);
                let i1 = if s1 > 0 { n[a1] } else { 0 };
                let i2 = if s2 > 0 { n[a2] } else { 0 };
                let run_len = 2.0 * inner[run];
                let mut ctris = Vec::new();
                for k in 0..n[run] {
                    let mut c0 = [0; 3];
                    c0[a1] = i1;
                    c0[a2] = i2;
                    c0[run] = k;
                    let mut c1 = c0;
                    c1[run] = k + 1;
                    let p0 = face_vert(f1, c0);
                    let p1 = face_vert(f1, c1);
                    let q1 = face_vert(f2, c1);
                    let q0 = face_vert(f2, c0);
                    let x0 = run_len * (k as f32 / n[run] as f32);
                    let x1 = run_len * ((k + 1) as f32 / n[run] as f32);
                    let cr = cross(
                        sub(positions[p1 as usize], positions[p0 as usize]),
                        sub(positions[q1 as usize], positions[p0 as usize]),
                    );
                    if dot(cr, out_hint) >= 0.0 {
                        tris.push([p0, p1, q1]);
                        tris.push([p0, q1, q0]);
                        ctris.push([(p0, [x0, 0.0]), (p1, [x1, 0.0]), (q1, [x1, bevel_w])]);
                        ctris.push([(p0, [x0, 0.0]), (q1, [x1, bevel_w]), (q0, [x0, bevel_w])]);
                    } else {
                        tris.push([p0, q1, p1]);
                        tris.push([p0, q0, q1]);
                        ctris.push([(p0, [x0, 0.0]), (q1, [x1, bevel_w]), (p1, [x1, 0.0])]);
                        ctris.push([(p0, [x0, 0.0]), (q0, [x0, bevel_w]), (q1, [x1, bevel_w])]);
                    }
                }
                charts.push(ChartRef::plain(ctris));
            }
        }
    }
    let tri_h = bevel_w * 0.8660254;
    for &sx in &[-1i32, 1] {
        for &sy in &[-1i32, 1] {
            for &sz in &[-1i32, 1] {
                let c = [
                    if sx > 0 { n[0] } else { 0 },
                    if sy > 0 { n[1] } else { 0 },
                    if sz > 0 { n[2] } else { 0 },
                ];
                let fx = if sx > 0 { 2 } else { 3 };
                let fy = if sy > 0 { 4 } else { 5 };
                let fz = if sz > 0 { 0 } else { 1 };
                let vx = face_vert(fx, c);
                let vy = face_vert(fy, c);
                let vz = face_vert(fz, c);
                let out_hint = [sx as f32, sy as f32, sz as f32];
                let cr = cross(
                    sub(positions[vy as usize], positions[vx as usize]),
                    sub(positions[vz as usize], positions[vx as usize]),
                );
                let ctri = if dot(cr, out_hint) >= 0.0 {
                    tris.push([vx, vy, vz]);
                    [
                        (vx, [0.0, 0.0]),
                        (vy, [bevel_w, 0.0]),
                        (vz, [0.5 * bevel_w, tri_h]),
                    ]
                } else {
                    tris.push([vx, vz, vy]);
                    [
                        (vx, [0.0, 0.0]),
                        (vz, [bevel_w, 0.0]),
                        (vy, [0.5 * bevel_w, tri_h]),
                    ]
                };
                charts.push(ChartRef::plain(vec![ctri]));
            }
        }
    }
    (positions, edge_weight, tris, charts)
}

/// Zero-star parallel-chord disk cap: connects a closed ring of `n` vertices
/// without any center pole (max extra valence per rim vertex <= 2!).
fn cap_ring_zero_star(
    ring: &[u32],
    ring_uv: &[[f32; 2]],
    flip: bool,
    tris: &mut Vec<[u32; 3]>,
) -> ChartRef {
    let n = ring.len();
    let mut ctris = Vec::with_capacity(n.saturating_sub(2));
    if n < 3 {
        return ChartRef::plain(ctris);
    }
    let min_u = ring_uv.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let min_v = ring_uv.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let uv = |idx: usize| [ring_uv[idx][0] - min_u, ring_uv[idx][1] - min_v];
    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mut emit = |a: usize, b: usize, c: usize| {
            if flip {
                tris.push([ring[a], ring[c], ring[b]]);
                ctris.push([(ring[a], uv(a)), (ring[c], uv(c)), (ring[b], uv(b))]);
            } else {
                tris.push([ring[a], ring[b], ring[c]]);
                ctris.push([(ring[a], uv(a)), (ring[b], uv(b)), (ring[c], uv(c))]);
            }
        };
        emit(lo, lo + 1, hi);
        if lo + 2 < hi {
            emit(lo + 1, hi - 1, hi);
        }
        lo += 1;
        hi -= 1;
    }
    ChartRef::plain(ctris)
}

/// Build a rotational lathe mesh from a profile `[(radius, z)]` with `sides`
/// equal angular steps and zero-star parallel-chord end caps.
fn build_lathe(
    profile: &[(f32, f32, f32)],
    sides: u32,
) -> (Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>) {
    let s = sides.clamp(6, 64) as usize;
    let mut positions = Vec::with_capacity(profile.len() * s);
    let mut edge_weight = Vec::with_capacity(profile.len() * s);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(profile.len());
    let mut ring_uvs: Vec<Vec<[f32; 2]>> = Vec::with_capacity(profile.len());
    let mut arc_v = vec![0.0_f32; profile.len()];
    let mut max_r = 0.0_f32;
    for (row, &(rad, z, ew)) in profile.iter().enumerate() {
        let r = rad.max(1e-5);
        max_r = max_r.max(r);
        if row > 0 {
            let (pr, pz, _) = profile[row - 1];
            arc_v[row] = arc_v[row - 1] + (r - pr).hypot(z - pz).max(1e-4);
        }
        let mut ring = Vec::with_capacity(s);
        let mut ruv = Vec::with_capacity(s);
        for i in 0..s {
            let ang = 2.0 * std::f32::consts::PI * (i as f32 / s as f32);
            let x = r * ang.cos();
            let y = r * ang.sin();
            let id = positions.len() as u32;
            positions.push([x, y, z]);
            edge_weight.push(ew);
            ring.push(id);
            ruv.push([x, y]);
        }
        rings.push(ring);
        ring_uvs.push(ruv);
    }

    let circum = 2.0 * std::f32::consts::PI * max_r.max(1e-4);
    let mut tris = Vec::new();
    let mut side_tris = Vec::new();
    for row in 0..rings.len().saturating_sub(1) {
        let v0 = arc_v[row];
        let v1 = arc_v[row + 1];
        for i in 0..s {
            let j = (i + 1) % s;
            let u0 = circum * (i as f32 / s as f32);
            let u1 = circum * ((i + 1) as f32 / s as f32);
            let a = rings[row][i];
            let b = rings[row][j];
            let c = rings[row + 1][j];
            let d = rings[row + 1][i];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
            side_tris.push([(a, [u0, v0]), (b, [u1, v0]), (c, [u1, v1])]);
            side_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }
    let bot_chart = cap_ring_zero_star(&rings[0], &ring_uvs[0], true, &mut tris);
    let top_chart = cap_ring_zero_star(
        rings.last().expect("non-empty profile"),
        ring_uvs.last().expect("non-empty profile"),
        false,
        &mut tris,
    );
    (
        positions,
        edge_weight,
        tris,
        vec![ChartRef::plain(side_tris), bot_chart, top_chart],
    )
}

fn post_profile(
    r_bot: f32,
    r_top: f32,
    height: f32,
    bevel_m: f32,
    segs: u32,
    rings_mid: usize,
) -> Vec<(f32, f32, f32)> {
    let hz = 0.5 * height;
    let min_r = r_bot.min(r_top);
    let b = bevel_m.clamp(0.0, min_r.min(hz) * 0.45);
    let s = if b > 1e-5 {
        segs.clamp(1, 3) as usize
    } else {
        0
    };
    let mut prof = Vec::new();
    if s == 0 {
        for i in 0..=rings_mid {
            let t = i as f32 / rings_mid as f32;
            let r = r_bot + (r_top - r_bot) * t;
            let ew = if i == 0 || i == rings_mid { 0.9 } else { 0.0 };
            prof.push((r, -hz + height * t, ew));
        }
        return prof;
    }
    // Bottom rim bevel arc.
    for i in 0..=s {
        let ang = std::f32::consts::FRAC_PI_2 * (i as f32 / s as f32);
        let r = (r_bot - b) + b * ang.sin();
        let z = (-hz + b) - b * ang.cos();
        prof.push((r, z, 0.9));
    }
    // Shaft interior rings.
    for i in 1..rings_mid {
        let t = i as f32 / rings_mid as f32;
        let z = (-hz + b) + (height - 2.0 * b) * t;
        let r = r_bot + (r_top - r_bot) * t;
        prof.push((r, z, 0.0));
    }
    // Top rim bevel arc.
    for i in 0..=s {
        let ang = std::f32::consts::FRAC_PI_2 * (i as f32 / s as f32);
        let r = (r_top - b) + b * ang.cos();
        let z = (hz - b) + b * ang.sin();
        prof.push((r, z, 0.9));
    }
    prof
}

/// Build a zero-star cubed-sphere ellipsoid knob (max valence 6!).
fn build_knob(radius: Vec3, segments: u32) -> (Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>) {
    let n = segments.clamp(2, 16) as usize;
    let avg_r = (radius[0] + radius[1] + radius[2]) / 3.0;
    let (mut pos, ew, tris, mut charts) =
        build_cube_grid([avg_r; 3], [1.0, 1.0], 0.0, 0, [n, n, n]);
    for p in &mut pos {
        let s = p.map(|v| ((v / avg_r.max(1e-5)) * std::f32::consts::FRAC_PI_4).tan());
        let d = unit(s);
        *p = [d[0] * radius[0], d[1] * radius[1], d[2] * radius[2]];
    }
    for ch in &mut charts {
        for tri in &mut ch.tris {
            for (_, uv) in tri {
                uv[0] *= 0.85;
                uv[1] *= 0.85;
            }
        }
    }
    (pos, ew, tris, charts)
}

/// Build a swept circular bar along a 3D polyline using parallel transport.
fn build_swept(
    path: &[Vec3],
    radius: f32,
    sides: u32,
    bevel_m: f32,
) -> Result<(Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>), Error> {
    if path.len() < 2 || radius <= 1e-5 {
        return Err(refused(
            "swept bar needs at least 2 path points and a positive radius",
            "provide path_m with >= 2 points and radius_m > 0",
        ));
    }
    let s = sides.clamp(6, 32) as usize;
    let mut tangents = Vec::with_capacity(path.len());
    for i in 0..path.len() {
        let t = if i == 0 {
            unit(sub(path[1], path[0]))
        } else if i + 1 == path.len() {
            unit(sub(path[i], path[i - 1]))
        } else {
            unit(add(
                unit(sub(path[i], path[i - 1])),
                unit(sub(path[i + 1], path[i])),
            ))
        };
        tangents.push(if vlen(t) > 1e-6 { t } else { [0.0, 0.0, 1.0] });
    }
    let mut u_axis = unit(cross(
        if tangents[0][2].abs() < 0.8 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        },
        tangents[0],
    ));
    let mut rings = Vec::new();
    let mut ring_uvs = Vec::new();
    let mut ring_v = Vec::new();
    let mut positions = Vec::new();
    let mut edge_weight = Vec::new();
    let b = bevel_m.clamp(0.0, radius * 0.45);
    let mut cum_v = 0.0_f32;
    let mut prev_center = path[0];

    let mut push_ring = |center: Vec3, u: Vec3, v: Vec3, rad: f32, ew: f32| {
        if !rings.is_empty() {
            cum_v += vlen(sub(center, prev_center)).max(1e-4);
        }
        prev_center = center;
        let mut ring = Vec::with_capacity(s);
        let mut ruv = Vec::with_capacity(s);
        for i in 0..s {
            let ang = 2.0 * std::f32::consts::PI * (i as f32 / s as f32);
            let cx = rad * ang.cos();
            let cy = rad * ang.sin();
            let off = add(scale(u, cx), scale(v, cy));
            let id = positions.len() as u32;
            positions.push(add(center, off));
            edge_weight.push(ew);
            ring.push(id);
            ruv.push([cx, cy]);
        }
        rings.push(ring);
        ring_uvs.push(ruv);
        ring_v.push(cum_v);
    };

    for i in 0..path.len() {
        let t = tangents[i];
        u_axis = unit(sub(u_axis, scale(t, dot(u_axis, t))));
        let v_axis = unit(cross(t, u_axis));
        if i == 0 && b > 1e-5 {
            push_ring(path[0], u_axis, v_axis, radius - b, 0.9);
            push_ring(add(path[0], scale(t, b)), u_axis, v_axis, radius, 0.7);
        } else if i + 1 == path.len() && b > 1e-5 {
            push_ring(sub(path[i], scale(t, b)), u_axis, v_axis, radius, 0.7);
            push_ring(path[i], u_axis, v_axis, radius - b, 0.9);
        } else {
            push_ring(path[i], u_axis, v_axis, radius, 0.25);
        }
    }

    let circum = 2.0 * std::f32::consts::PI * radius;
    let mut tris = Vec::new();
    let mut side_tris = Vec::new();
    for r in 0..rings.len() - 1 {
        let v0 = ring_v[r];
        let v1 = ring_v[r + 1];
        for i in 0..s {
            let j = (i + 1) % s;
            let u0 = circum * (i as f32 / s as f32);
            let u1 = circum * ((i + 1) as f32 / s as f32);
            let a = rings[r][i];
            let b = rings[r][j];
            let c = rings[r + 1][j];
            let d = rings[r + 1][i];
            tris.push([a, b, c]);
            tris.push([a, c, d]);
            side_tris.push([(a, [u0, v0]), (b, [u1, v0]), (c, [u1, v1])]);
            side_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }
    let cap0 = cap_ring_zero_star(&rings[0], &ring_uvs[0], true, &mut tris);
    let cap1 = cap_ring_zero_star(
        rings.last().unwrap(),
        ring_uvs.last().unwrap(),
        false,
        &mut tris,
    );
    Ok((
        positions,
        edge_weight,
        tris,
        vec![ChartRef::plain(side_tris), cap0, cap1],
    ))
}

/// Build an extruded 2D plate from a CCW outline with optional bevelled rims.
fn sd_round_rect_2d(p: [f32; 2], half: [f32; 2], r: f32) -> f32 {
    let qx = p[0].abs() - (half[0] - r);
    let qz = p[1].abs() - (half[1] - r);
    let out = qx.max(0.0).hypot(qz.max(0.0));
    let inn = qx.max(qz).min(0.0);
    out + inn - r
}

fn build_frame(
    outer_m: [f32; 2],
    inner_m: [f32; 2],
    thickness_m: f32,
    outer_corner_mm: f32,
    inner_corner_mm: f32,
    corner_segments: u32,
    opening_offset_m: [f32; 2],
    bevel_m: f32,
    bevel_segments: u32,
) -> Result<(Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>), Error> {
    if outer_m[0] <= 1e-4
        || outer_m[1] <= 1e-4
        || inner_m[0] <= 1e-4
        || inner_m[1] <= 1e-4
        || thickness_m <= 1e-4
    {
        return Err(refused(
            "frame needs positive outer_m, inner_m and thickness_m",
            "give positive dimensions in metres",
        ));
    }
    let oh = [0.5 * outer_m[0], 0.5 * outer_m[1]];
    let ih = [0.5 * inner_m[0], 0.5 * inner_m[1]];
    let ox = opening_offset_m[0];
    let oz = opening_offset_m[1];
    if ox.abs() + ih[0] >= oh[0] - 1e-4 || oz.abs() + ih[1] >= oh[1] - 1e-4 {
        return Err(refused(
            "frame inner opening must fit strictly inside outer_m",
            "reduce inner_m or opening_offset_m so wall bars have positive width",
        ));
    }
    let or = (outer_corner_mm.max(0.0) * 0.001)
        .max(bevel_m)
        .min(oh[0].min(oh[1]) * 0.95);
    let ir = (inner_corner_mm.max(0.0) * 0.001).min(ih[0].min(ih[1]) * 0.95);
    let mut inner_pts: Vec<[f32; 2]> = Vec::new();
    if ir <= 1e-4 && or <= 1e-4 {
        inner_pts.push([ox + ih[0], oz + ih[1]]);
        inner_pts.push([ox - ih[0], oz + ih[1]]);
        inner_pts.push([ox - ih[0], oz - ih[1]]);
        inner_pts.push([ox + ih[0], oz - ih[1]]);
    } else {
        let auto_s = ((inner_corner_mm.max(outer_corner_mm) / 6.5).ceil() as u32).clamp(4, 12);
        let s = if corner_segments == 0 {
            auto_s
        } else {
            corner_segments.clamp(1, 16)
        } as usize;
        let r_use = ir.max(1e-3);
        let corners = [
            ([ih[0] - r_use, ih[1] - r_use], 0.0_f32),
            ([-ih[0] + r_use, ih[1] - r_use], std::f32::consts::FRAC_PI_2),
            ([-ih[0] + r_use, -ih[1] + r_use], std::f32::consts::PI),
            (
                [ih[0] - r_use, -ih[1] + r_use],
                3.0 * std::f32::consts::FRAC_PI_2,
            ),
        ];
        for (c, a0) in corners {
            for step in 0..=s {
                let a = a0 + std::f32::consts::FRAC_PI_2 * (step as f32 / s as f32);
                inner_pts.push([ox + c[0] + r_use * a.cos(), oz + c[1] + r_use * a.sin()]);
            }
        }
    }
    let n = inner_pts.len();
    let max_r = oh[0].hypot(oh[1]) * 2.0;
    let mut outer_pts: Vec<[f32; 2]> = Vec::with_capacity(n);
    for &ip in &inner_pts {
        let dx = ip[0] - ox;
        let dz = ip[1] - oz;
        let len = dx.hypot(dz).max(1e-6);
        let dir = [dx / len, dz / len];
        let mut lo = len;
        let mut hi = max_r;
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            let pt = [ox + dir[0] * mid, oz + dir[1] * mid];
            if sd_round_rect_2d(pt, oh, or) <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        outer_pts.push([ox + dir[0] * lo, oz + dir[1] * lo]);
    }

    let hy = 0.5 * thickness_m;
    let segs = bevel_segments.clamp(1, 3) as usize;
    let use_bevel = bevel_m > 1e-5;
    let m = if use_bevel { 4 * (segs + 1) } else { 4 };

    let mut positions: Vec<Vec3> = Vec::with_capacity(n * m);
    let mut edge_weight: Vec<f32> = Vec::with_capacity(n * m);
    for r in 0..m {
        for i in 0..n {
            let ip = inner_pts[i];
            let op = outer_pts[i];
            let vx = op[0] - ip[0];
            let vz = op[1] - ip[1];
            let span = vx.hypot(vz).max(1e-5);
            let dir = [vx / span, vz / span];
            let bi = bevel_m.min(0.42 * thickness_m).min(0.35 * span);
            let (p2, y, ew) = if !use_bevel {
                match r {
                    0 => (ip, -hy, 0.9),
                    1 => (ip, hy, 0.9),
                    2 => (op, hy, 0.9),
                    _ => (op, -hy, 0.9),
                }
            } else {
                let corner = r / (segs + 1);
                let step = r % (segs + 1);
                let a = std::f32::consts::FRAC_PI_2 * (step as f32 / segs as f32);
                match corner {
                    0 => {
                        let d = bi * (1.0 - a.sin());
                        (
                            [ip[0] + dir[0] * d, ip[1] + dir[1] * d],
                            -hy + bi * (1.0 - a.cos()),
                            0.85,
                        )
                    }
                    1 => {
                        let d = bi * (1.0 - a.cos());
                        (
                            [ip[0] + dir[0] * d, ip[1] + dir[1] * d],
                            hy - bi * (1.0 - a.sin()),
                            0.85,
                        )
                    }
                    2 => {
                        let d = bi * (1.0 - a.sin());
                        (
                            [op[0] - dir[0] * d, op[1] - dir[1] * d],
                            hy - bi * (1.0 - a.cos()),
                            0.85,
                        )
                    }
                    _ => {
                        let d = bi * (1.0 - a.cos());
                        (
                            [op[0] - dir[0] * d, op[1] - dir[1] * d],
                            -hy + bi * (1.0 - a.sin()),
                            0.85,
                        )
                    }
                }
            };
            positions.push([p2[0], y, p2[1]]);
            edge_weight.push(ew);
        }
    }

    // Cumulative metric coordinates for clean monotonic zero-overlap torus UV unroll.
    let mut u_acc = vec![0.0_f32; n + 1];
    for i in 0..n {
        let j = (i + 1) % n;
        let mut avg = 0.0_f32;
        for r in 0..m {
            let p0 = positions[r * n + i];
            let p1 = positions[r * n + j];
            let d = sub(p1, p0);
            avg += dot(d, d).sqrt();
        }
        u_acc[i + 1] = u_acc[i] + (avg / m as f32).max(1e-4);
    }
    let mut v_acc = vec![0.0_f32; m + 1];
    for r in 0..m {
        let r2 = (r + 1) % m;
        let mut avg = 0.0_f32;
        for i in 0..n {
            let p0 = positions[r * n + i];
            let p1 = positions[r2 * n + i];
            let d = sub(p1, p0);
            avg += dot(d, d).sqrt();
        }
        v_acc[r + 1] = v_acc[r] + (avg / n as f32).max(1e-4);
    }

    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(n * m * 2);
    let mut chart_tris: Vec<[(u32, [f32; 2]); 3]> = Vec::with_capacity(n * m * 2);
    for r in 0..m {
        let r2 = (r + 1) % m;
        let v0 = v_acc[r];
        let v1 = v_acc[r + 1];
        for i in 0..n {
            let j = (i + 1) % n;
            let u0 = u_acc[i];
            let u1 = u_acc[i + 1];
            let a = (r * n + i) as u32;
            let b = (r * n + j) as u32;
            let c = (r2 * n + j) as u32;
            let d = (r2 * n + i) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
            chart_tris.push([(a, [u0, v0]), (b, [u1, v0]), (c, [u1, v1])]);
            chart_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }

    Ok((
        positions,
        edge_weight,
        tris,
        vec![ChartRef::plain(chart_tris)],
    ))
}

fn build_plate(
    outline: &[[f32; 2]],
    thickness: f32,
    bevel_m: f32,
) -> Result<(Vec<Vec3>, Vec<f32>, Vec<[u32; 3]>, Vec<ChartRef>), Error> {
    if outline.len() < 3 || thickness <= 1e-5 {
        return Err(refused(
            "plate needs at least 3 outline vertices and positive thickness",
            "provide a CCW 2D outline_m and thickness_m > 0",
        ));
    }
    let mut pts = outline.to_vec();
    let area2: f32 = pts
        .iter()
        .zip(pts.iter().cycle().skip(1))
        .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
        .sum();
    if area2 < 0.0 {
        pts.reverse();
    }
    let n = pts.len();
    let hz = 0.5 * thickness;
    let b = bevel_m.clamp(0.0, hz * 0.45);
    let centroid = [
        pts.iter().map(|p| p[0]).sum::<f32>() / n as f32,
        pts.iter().map(|p| p[1]).sum::<f32>() / n as f32,
    ];
    let inset_pts: Vec<[f32; 2]> = if b > 1e-5 {
        pts.iter()
            .map(|&p| {
                let d = [centroid[0] - p[0], centroid[1] - p[1]];
                let l = d[0].hypot(d[1]).max(1e-6);
                let step = b.min(0.35 * l);
                [p[0] + d[0] * (step / l), p[1] + d[1] * (step / l)]
            })
            .collect()
    } else {
        pts.clone()
    };

    let mut positions = Vec::new();
    let mut edge_weight = Vec::new();
    let mut add_ring = |ring2: &[[f32; 2]], z: f32, ew: f32| -> Vec<u32> {
        ring2
            .iter()
            .map(|&[x, y]| {
                let id = positions.len() as u32;
                positions.push([x, y, z]);
                edge_weight.push(ew);
                id
            })
            .collect()
    };

    let (rings, ring_v) = if b > 1e-5 {
        let diag = b * std::f32::consts::SQRT_2;
        let mid = (thickness - 2.0 * b).max(1e-4);
        (
            vec![
                add_ring(&inset_pts, -hz, 0.9),
                add_ring(&pts, -hz + b, 0.8),
                add_ring(&pts, hz - b, 0.8),
                add_ring(&inset_pts, hz, 0.9),
            ],
            vec![0.0, diag, diag + mid, 2.0 * diag + mid],
        )
    } else {
        (
            vec![add_ring(&pts, -hz, 0.9), add_ring(&pts, hz, 0.9)],
            vec![0.0, thickness],
        )
    };

    let mut perim = vec![0.0_f32; n + 1];
    for i in 0..n {
        let a = pts[i];
        let c = pts[(i + 1) % n];
        perim[i + 1] = perim[i] + (c[0] - a[0]).hypot(c[1] - a[1]).max(1e-4);
    }

    let mut tris = Vec::new();
    let mut side_tris = Vec::new();
    for r in 0..rings.len() - 1 {
        let v0 = ring_v[r];
        let v1 = ring_v[r + 1];
        for i in 0..n {
            let j = (i + 1) % n;
            let u0 = perim[i];
            let u1 = perim[i + 1];
            let a = rings[r][i];
            let bb = rings[r][j];
            let c = rings[r + 1][j];
            let d = rings[r + 1][i];
            tris.push([a, bb, c]);
            tris.push([a, c, d]);
            side_tris.push([(a, [u0, v0]), (bb, [u1, v0]), (c, [u1, v1])]);
            side_tris.push([(a, [u0, v0]), (c, [u1, v1]), (d, [u0, v1])]);
        }
    }

    let coords: Vec<f64> = inset_pts
        .iter()
        .flat_map(|&[x, y]| [f64::from(x), f64::from(y)])
        .collect();
    let cap_idx = earcutr::earcut(&coords, &[], 2).map_err(|_| {
        refused(
            "could not triangulate plate outline",
            "provide a simple non-self-intersecting 2D polygon",
        )
    })?;
    let min_x = inset_pts.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let min_y = inset_pts.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let cap_uv = |i: usize| [inset_pts[i][0] - min_x, inset_pts[i][1] - min_y];
    let mut bot_tris = Vec::new();
    let mut top_tris = Vec::new();
    let bot_ring = &rings[0];
    let top_ring = rings.last().unwrap();
    for tri in cap_idx.chunks_exact(3) {
        tris.push([bot_ring[tri[0]], bot_ring[tri[2]], bot_ring[tri[1]]]);
        bot_tris.push([
            (bot_ring[tri[0]], cap_uv(tri[0])),
            (bot_ring[tri[2]], cap_uv(tri[2])),
            (bot_ring[tri[1]], cap_uv(tri[1])),
        ]);
        tris.push([top_ring[tri[0]], top_ring[tri[1]], top_ring[tri[2]]]);
        top_tris.push([
            (top_ring[tri[0]], cap_uv(tri[0])),
            (top_ring[tri[1]], cap_uv(tri[1])),
            (top_ring[tri[2]], cap_uv(tri[2])),
        ]);
    }
    Ok((
        positions,
        edge_weight,
        tris,
        vec![
            ChartRef::plain(side_tris),
            ChartRef::plain(bot_tris),
            ChartRef::plain(top_tris),
        ],
    ))
}

fn materialize_charts(positions: &[Vec3], chart_refs: Vec<ChartRef>, flipped: bool) -> Vec<Chart> {
    let mut charts = Vec::with_capacity(chart_refs.len());
    for cr in chart_refs {
        if cr.tris.is_empty() {
            continue;
        }
        let mut cpos = Vec::with_capacity(cr.tris.len() * 3);
        let mut cuvs = Vec::with_capacity(cr.tris.len() * 3);
        let mut ctris = Vec::with_capacity(cr.tris.len());
        let mut min_u = f32::INFINITY;
        let mut min_v = f32::INFINITY;
        for mut t in cr.tris {
            if flipped {
                t.swap(1, 2);
            }
            let base = cpos.len();
            for (vi, uv) in t {
                min_u = min_u.min(uv[0]);
                min_v = min_v.min(uv[1]);
                cpos.push(positions[vi as usize]);
                cuvs.push(uv);
            }
            ctris.push([base, base + 1, base + 2]);
        }
        for uv in &mut cuvs {
            uv[0] -= min_u;
            uv[1] -= min_v;
        }
        charts.push(Chart {
            positions: cpos,
            uvs: cuvs,
            tris: ctris,
            material_id: cr.material_id,
        });
    }
    charts
}

fn build_single_instance(
    spec: &PartSpec,
    name: String,
    offset: Vec3,
    mirror_axes: &[Axis],
    extra_rot_z_deg: f32,
) -> Result<PartGeom, Error> {
    let bevel_m = spec.bevel_mm.max(0.0) * 0.001;
    let segs = spec.bevel_segments.clamp(1, 3);
    let has_deform = spec.bend_deg.abs() > 1e-4 || spec.wear.is_some();

    let mut extra_wear = None;
    let (mut pos, ew, mut tris, chart_refs) = match &spec.primitive {
        Primitive::Board { size_m } => {
            if size_m.iter().any(|&v| !v.is_finite() || v <= 1e-5) {
                return Err(refused(
                    format!("board {:?} needs positive finite size_m", spec.name),
                    "give size_m in metres > 0",
                ));
            }
            let subs = spec.subdivisions.unwrap_or_else(|| {
                if has_deform {
                    [
                        (size_m[0] / 0.04).ceil().clamp(2.0, 16.0) as u32,
                        (size_m[1] / 0.04).ceil().clamp(2.0, 16.0) as u32,
                        (size_m[2] / 0.04).ceil().clamp(2.0, 16.0) as u32,
                    ]
                } else {
                    [1, 1, 1]
                }
            });
            build_bevelled_box(*size_m, [1.0, 1.0], bevel_m, segs, subs)
        }
        Primitive::Hewn {
            size_m,
            seed,
            chip_mm,
        } => {
            if size_m.iter().any(|&v| !v.is_finite() || v <= 1e-5) {
                return Err(refused(
                    format!("hewn block {:?} needs positive size_m", spec.name),
                    "give size_m in metres > 0",
                ));
            }
            let subs = spec.subdivisions.unwrap_or_else(|| {
                [
                    (size_m[0] / 0.06).ceil().clamp(2.0, 12.0) as u32,
                    (size_m[1] / 0.06).ceil().clamp(2.0, 12.0) as u32,
                    (size_m[2] / 0.06).ceil().clamp(2.0, 12.0) as u32,
                ]
            });
            extra_wear = Some(Wear {
                seed: *seed,
                amount_mm: *chip_mm,
                frequency: 22.0,
            });
            let eff_bevel = if bevel_m > 0.0 {
                bevel_m
            } else {
                (*chip_mm * 1.5).max(4.0) * 0.001
            };
            build_bevelled_box(*size_m, [1.0, 1.0], eff_bevel, segs, subs)
        }
        Primitive::Roof {
            bottom_m,
            top_m,
            height_m,
        } => {
            if bottom_m[0] <= 1e-5 || bottom_m[1] <= 1e-5 || *height_m <= 1e-5 {
                return Err(refused(
                    format!("roof {:?} needs positive bottom_m and height_m", spec.name),
                    "give bottom_m, top_m and height_m in metres",
                ));
            }
            let top_scale = [
                (top_m[0] / bottom_m[0]).clamp(0.02, 2.0),
                (top_m[1] / bottom_m[1]).clamp(0.02, 2.0),
            ];
            let subs = spec.subdivisions.unwrap_or([1, 1, 1]);
            build_bevelled_box(
                [bottom_m[0], bottom_m[1], *height_m],
                top_scale,
                bevel_m,
                segs,
                subs,
            )
        }
        Primitive::Post {
            radius_m,
            height_m,
            sides,
        } => {
            if *radius_m <= 1e-5 || *height_m <= 1e-5 {
                return Err(refused(
                    format!("post {:?} needs positive radius_m and height_m", spec.name),
                    "give radius_m and height_m in metres",
                ));
            }
            let mid = if has_deform {
                (*height_m / 0.04).ceil().clamp(2.0, 16.0) as usize
            } else {
                1
            };
            let prof = post_profile(*radius_m, *radius_m, *height_m, bevel_m, segs, mid);
            build_lathe(&prof, *sides)
        }
        Primitive::Cone {
            bottom_radius_m,
            top_radius_m,
            height_m,
            sides,
        } => {
            if *bottom_radius_m <= 1e-5 || *top_radius_m <= 1e-5 || *height_m <= 1e-5 {
                return Err(refused(
                    format!("cone {:?} needs positive radii and height_m", spec.name),
                    "give bottom_radius_m, top_radius_m and height_m in metres",
                ));
            }
            let mid = if has_deform { 6 } else { 1 };
            let prof = post_profile(
                *bottom_radius_m,
                *top_radius_m,
                *height_m,
                bevel_m,
                segs,
                mid,
            );
            build_lathe(&prof, *sides)
        }
        Primitive::Turned { profile_rz, sides } => {
            if profile_rz.len() < 2 {
                return Err(refused(
                    format!(
                        "turned part {:?} needs at least 2 [radius, z] points",
                        spec.name
                    ),
                    "provide profile_rz ordered from bottom to top",
                ));
            }
            let prof: Vec<(f32, f32, f32)> = profile_rz
                .iter()
                .enumerate()
                .map(|(i, &[r, z])| {
                    let ew = if i == 0 || i + 1 == profile_rz.len() {
                        0.9
                    } else {
                        0.3
                    };
                    (r.max(1e-4), z, ew)
                })
                .collect();
            build_lathe(&prof, *sides)
        }
        Primitive::Swept {
            path_m,
            radius_m,
            sides,
        } => build_swept(path_m, *radius_m, *sides, bevel_m)?,
        Primitive::Plate {
            outline_m,
            thickness_m,
        } => build_plate(outline_m, *thickness_m, bevel_m)?,
        Primitive::Frame {
            outer_m,
            inner_m,
            thickness_m,
            outer_corner_mm,
            inner_corner_mm,
            corner_segments,
            opening_offset_m,
        } => build_frame(
            *outer_m,
            *inner_m,
            *thickness_m,
            *outer_corner_mm,
            *inner_corner_mm,
            *corner_segments,
            *opening_offset_m,
            bevel_m,
            segs,
        )?,
        Primitive::Knob { radius_m, segments } => {
            if radius_m.iter().any(|&v| !v.is_finite() || v <= 1e-5) {
                return Err(refused(
                    format!("knob {:?} needs positive radius_m", spec.name),
                    "give radius_m in metres > 0",
                ));
            }
            build_knob(*radius_m, *segments)
        }
        Primitive::Ball {
            radius_m,
            polyhedron,
            subdivisions,
            seam_width_mm,
            seam_depth_mm,
            dome_mm,
            frequency,
            alt_material_id,
        } => {
            let built = build_ball(&BallParams {
                radius_m: *radius_m,
                polyhedron: *polyhedron,
                subdivisions: *subdivisions,
                seam_width_mm: *seam_width_mm,
                seam_depth_mm: *seam_depth_mm,
                dome_mm: *dome_mm,
                frequency: *frequency,
                primary_material: spec.material_id,
                alt_material: *alt_material_id,
            })?;
            let cref = built
                .charts
                .into_iter()
                .map(|(material_id, tris)| ChartRef { tris, material_id })
                .collect();
            (built.positions, built.edge_weight, built.tris, cref)
        }
        Primitive::FlutedShaft {
            bottom_radius_m,
            top_radius_m,
            height_m,
            entasis_mm,
            flutes,
            flute_depth_mm,
            fillet_share,
            end_margin_m,
            end_round_m,
            samples_per_flute,
            axial_rings,
            chip_seed,
            chip_breaks,
        } => {
            let mut built = build_fluted_shaft(&FlutedShaftParams {
                bottom_radius_m: *bottom_radius_m,
                top_radius_m: *top_radius_m,
                height_m: *height_m,
                entasis_mm: *entasis_mm,
                flutes: *flutes,
                flute_depth_mm: *flute_depth_mm,
                fillet_share: *fillet_share,
                end_margin_m: *end_margin_m,
                end_round_m: *end_round_m,
                samples_per_flute: *samples_per_flute,
                axial_rings: *axial_rings,
                bevel_mm: spec.bevel_mm.max(4.0),
                chip_seed: *chip_seed,
                chip_breaks: *chip_breaks,
            })?;
            let bot_chart =
                cap_ring_zero_star(&built.bot_ring, &built.bot_uv, true, &mut built.tris);
            let top_chart =
                cap_ring_zero_star(&built.top_ring, &built.top_uv, false, &mut built.tris);
            (
                built.positions,
                built.edge_weight,
                built.tris,
                vec![ChartRef::plain(built.side_tris), bot_chart, top_chart],
            )
        }
        Primitive::Leaf {
            height_m,
            width_m,
            thickness_mm,
            curl_deg,
            outward_lean_m,
            lobes,
            vein_depth_mm,
            cup_radius_m,
            subdivisions_u,
            subdivisions_v,
            height_png,
            normal_png,
        } => {
            let pic_h = match (height_png, normal_png) {
                (Some(hp), _) => Some(HeightImage::read_png16(Path::new(hp))?),
                (None, Some(np)) => Some(normal_map_to_height(&NormalImage::read_png(Path::new(np))?)),
                (None, None) => None,
            };
            let built = build_leaf(
                &LeafParams {
                    height_m: *height_m,
                    width_m: *width_m,
                    thickness_mm: *thickness_mm,
                    curl_deg: *curl_deg,
                    outward_lean_m: *outward_lean_m,
                    lobes: *lobes,
                    vein_depth_mm: *vein_depth_mm,
                    cup_radius_m: *cup_radius_m,
                    subdivisions_u: *subdivisions_u,
                    subdivisions_v: *subdivisions_v,
                },
                pic_h.as_ref(),
            )?;
            (
                built.positions,
                built.edge_weight,
                built.tris,
                vec![
                    ChartRef::plain(built.front_tris),
                    ChartRef::plain(built.back_tris),
                    ChartRef::plain(built.edge_tris),
                ],
            )
        }
        Primitive::Volute {
            start_radius_m,
            end_radius_m,
            stem_height_m,
            stem_reach_m,
            spiral_radius_m,
            scroll_turns,
            sides,
            steps,
        } => {
            let mut built = build_volute(&VoluteParams {
                start_radius_m: *start_radius_m,
                end_radius_m: *end_radius_m,
                stem_height_m: *stem_height_m,
                stem_reach_m: *stem_reach_m,
                spiral_radius_m: *spiral_radius_m,
                scroll_turns: *scroll_turns,
                sides: *sides,
                steps: *steps,
            })?;
            let cap0 =
                cap_ring_zero_star(&built.start_ring, &built.start_uv, true, &mut built.tris);
            let cap1 = cap_ring_zero_star(&built.end_ring, &built.end_uv, false, &mut built.tris);
            (
                built.positions,
                built.edge_weight,
                built.tris,
                vec![ChartRef::plain(built.side_tris), cap0, cap1],
            )
        }
        Primitive::Relief {
            height_png,
            normal_png: _,
            surface,
            depth_mm,
            macro_blur_px,
        } => {
            let himg = HeightImage::read_png16(Path::new(height_png))?;
            let (built, _) = build_relief_geometry(&himg, surface, *depth_mm, *macro_blur_px)?;
            let crefs = built.charts.into_iter().map(ChartRef::plain).collect();
            (built.positions, built.edge_weight, built.tris, crefs)
        }
        Primitive::Mesh {
            file,
            scale_m,
            center_xy,
            ground_z,
        } => {
            let loaded = Mesh::read(Path::new(file))?;
            let sc = scale_m.unwrap_or([1.0, 1.0, 1.0]);
            // Weld coincident positions into indexed vertices while preserving UV seams in charts.
            let mut pos_map: HashMap<[u32; 3], u32> = HashMap::new();
            let mut positions: Vec<Vec3> = Vec::new();
            let mut corner_to_v: Vec<u32> = Vec::with_capacity(loaded.corners.len());
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for c in &loaded.corners {
                let p = [c.place[0] * sc[0], c.place[1] * sc[1], c.place[2] * sc[2]];
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
                let next = positions.len() as u32;
                let vid = *pos_map.entry(key).or_insert_with(|| {
                    positions.push(p);
                    next
                });
                corner_to_v.push(vid);
            }
            let ox = if *center_xy { 0.5 * (lo[0] + hi[0]) } else { 0.0 };
            let oy = if *center_xy { 0.5 * (lo[1] + hi[1]) } else { 0.0 };
            let oz = if *ground_z { lo[2] } else { 0.0 };
            for p in &mut positions {
                p[0] -= ox;
                p[1] -= oy;
                p[2] -= oz;
            }
            let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
            let mut tris = Vec::with_capacity(loaded.triangles.len());
            let mut chart = Vec::with_capacity(loaded.triangles.len());
            for &[a, b, c] in &loaded.triangles {
                let va = corner_to_v[a as usize];
                let vb = corner_to_v[b as usize];
                let vc = corner_to_v[c as usize];
                if va == vb || vb == vc || vc == va {
                    continue;
                }
                tris.push([va, vb, vc]);
                let uva = [
                    loaded.corners[a as usize].uv[0] * span,
                    loaded.corners[a as usize].uv[1] * span,
                ];
                let uvb = [
                    loaded.corners[b as usize].uv[0] * span,
                    loaded.corners[b as usize].uv[1] * span,
                ];
                let uvc = [
                    loaded.corners[c as usize].uv[0] * span,
                    loaded.corners[c as usize].uv[1] * span,
                ];
                chart.push([(va, uva), (vb, uvb), (vc, uvc)]);
            }
            let ew = vec![0.25_f32; positions.len()];
            (positions, ew, tris, vec![ChartRef::plain(chart)])
        }
    };

    apply_modifiers(&mut pos, &ew, spec, extra_wear);
    if extra_rot_z_deg.abs() > 1e-4 {
        for p in &mut pos {
            *p = rotate_xyz(*p, [0.0, 0.0, extra_rot_z_deg]);
        }
    }
    for p in &mut pos {
        *p = add(*p, offset);
    }
    // Apply mirror axes (and flip winding once per mirrored axis!).
    let mut flipped = false;
    for &ax in mirror_axes {
        let k = match ax {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        };
        for p in &mut pos {
            p[k] = -p[k];
        }
        flipped = !flipped;
    }
    if flipped {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }

    let charts = materialize_charts(&pos, chart_refs, flipped);
    let bounds = bounds_of(&pos);
    Ok(PartGeom {
        name,
        source_part: spec.name.clone(),
        material_id: spec.material_id,
        positions: pos,
        tris,
        charts,
        bounds,
    })
}

/// Build the complete multi-part closed `Mesh` directly from a `ModelSpec`.
/// Every part has clean quad rows, area-weighted normals (split at sharp creases),
/// non-overlapping UVs with uniform texel density, and zero stars.
pub fn build_parts(spec: &ModelSpec) -> Result<(Mesh, PartsReport), Error> {
    if spec.parts.is_empty() {
        return Err(refused(
            "a parts spec needs at least one part",
            "add parts to the model spec",
        ));
    }
    let uv_size = spec.uv_size.unwrap_or(2048).clamp(256, 4096);
    let mut placed_bounds: HashMap<String, [Vec3; 2]> = HashMap::new();
    let mut expanded: Vec<PartGeom> = Vec::new();

    for pspec in &spec.parts {
        // Compute local un-translated bounds first when resolving a relative `place`.
        let mut base_offset = pspec.at_m;
        if let Some(pl) = &pspec.place {
            let Some(&[tlo, thi]) = placed_bounds.get(&pl.target) else {
                return Err(refused(
                    format!(
                        "part {:?} references unknown earlier target {:?}",
                        pspec.name, pl.target
                    ),
                    "define the target part before parts placed relative to it",
                ));
            };
            let probe = build_single_instance(pspec, pspec.name.clone(), [0.0; 3], &[], 0.0)?;
            let [plo, phi] = probe.bounds;
            let tc = scale(add(tlo, thi), 0.5);
            let pc = scale(add(plo, phi), 0.5);
            base_offset = match pl.relation {
                Relation::On | Relation::Above => [
                    tc[0] - pc[0] + pspec.at_m[0],
                    tc[1] - pc[1] + pspec.at_m[1],
                    thi[2] - plo[2] + pl.gap_m + pspec.at_m[2],
                ],
                Relation::Below => [
                    tc[0] - pc[0] + pspec.at_m[0],
                    tc[1] - pc[1] + pspec.at_m[1],
                    tlo[2] - phi[2] - pl.gap_m + pspec.at_m[2],
                ],
                Relation::LeftOf => [
                    tlo[0] - phi[0] - pl.gap_m + pspec.at_m[0],
                    tc[1] - pc[1] + pspec.at_m[1],
                    tc[2] - pc[2] + pspec.at_m[2],
                ],
                Relation::RightOf => [
                    thi[0] - plo[0] + pl.gap_m + pspec.at_m[0],
                    tc[1] - pc[1] + pspec.at_m[1],
                    tc[2] - pc[2] + pspec.at_m[2],
                ],
                Relation::FrontOf => [
                    tc[0] - pc[0] + pspec.at_m[0],
                    tlo[1] - phi[1] - pl.gap_m + pspec.at_m[1],
                    tc[2] - pc[2] + pspec.at_m[2],
                ],
                Relation::BackOf => [
                    tc[0] - pc[0] + pspec.at_m[0],
                    thi[1] - plo[1] + pl.gap_m + pspec.at_m[1],
                    tc[2] - pc[2] + pspec.at_m[2],
                ],
            };
        }

        // Expand repeats.
        let mut instances: Vec<(String, Vec3, f32)> = Vec::new();
        match &pspec.repeat {
            None => instances.push((pspec.name.clone(), base_offset, 0.0)),
            Some(Repeat::Linear { count, step_m }) => {
                let n = (*count).clamp(1, 64);
                for i in 0..n {
                    let off = add(base_offset, scale(*step_m, i as f32));
                    let nm = if i == 0 {
                        pspec.name.clone()
                    } else {
                        format!("{}_{}", pspec.name, i + 1)
                    };
                    instances.push((nm, off, 0.0));
                }
            }
            Some(Repeat::Ring {
                count,
                radius_m,
                start_deg,
            }) => {
                let n = (*count).clamp(1, 64);
                for i in 0..n {
                    let deg = start_deg + 360.0 * (i as f32 / n as f32);
                    let rad = deg.to_radians();
                    let off = add(
                        base_offset,
                        [radius_m * rad.cos(), radius_m * rad.sin(), 0.0],
                    );
                    let nm = if i == 0 {
                        pspec.name.clone()
                    } else {
                        format!("{}_{}", pspec.name, i + 1)
                    };
                    instances.push((nm, off, deg));
                }
            }
        }

        // Expand mirrors (power set of mirror axes).
        let mut mirror_combos: Vec<(String, Vec<Axis>)> = vec![(String::new(), Vec::new())];
        for &ax in &pspec.mirror {
            let tag = match ax {
                Axis::X => "_mx",
                Axis::Y => "_my",
                Axis::Z => "_mz",
            };
            let existing = mirror_combos.clone();
            for (suffix, mut axes) in existing {
                axes.push(ax);
                mirror_combos.push((format!("{suffix}{tag}"), axes));
            }
        }

        for (inst_name, off, rot_z) in instances {
            for (suffix, m_axes) in &mirror_combos {
                let full_name = format!("{inst_name}{suffix}");
                let geom = build_single_instance(pspec, full_name.clone(), off, m_axes, rot_z)?;
                placed_bounds.entry(full_name).or_insert(geom.bounds);
                if suffix.is_empty() {
                    placed_bounds
                        .entry(pspec.name.clone())
                        .or_insert(geom.bounds);
                }
                expanded.push(geom);
            }
        }
    }

    // Orient every UV chart so its longer metric axis runs along U (horizontal grain).
    // That way wood/stone grain naturally follows the length of legs, posts, rails, and boards.
    for part in &mut expanded {
        for ch in &mut part.charts {
            let w = ch
                .uvs
                .iter()
                .map(|uv| uv[0])
                .fold(0.0_f32, f32::max)
                .max(1e-4);
            let h = ch
                .uvs
                .iter()
                .map(|uv| uv[1])
                .fold(0.0_f32, f32::max)
                .max(1e-4);
            if h > w * 1.01 {
                for uv in &mut ch.uvs {
                    *uv = [uv[1], uv[0]];
                }
            }
        }
    }

    // Shelf-pack all UV charts across all parts into [0, 1]^2 with padding!
    let mut rects: Vec<(usize, usize, f32, f32)> = Vec::new(); // (part_idx, chart_idx, w_m, h_m)
    for (pi, part) in expanded.iter().enumerate() {
        for (ci, ch) in part.charts.iter().enumerate() {
            let w = ch
                .uvs
                .iter()
                .map(|uv| uv[0])
                .fold(0.0_f32, f32::max)
                .max(1e-4);
            let h = ch
                .uvs
                .iter()
                .map(|uv| uv[1])
                .fold(0.0_f32, f32::max)
                .max(1e-4);
            rects.push((pi, ci, w, h));
        }
    }
    rects.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| b.2.total_cmp(&a.2)));

    let total_area_m2: f32 = rects
        .iter()
        .map(|&(_, _, w, h)| w * h)
        .sum::<f32>()
        .max(1e-6);
    let max_dim_m: f32 = rects
        .iter()
        .map(|&(_, _, w, h)| w.max(h))
        .fold(0.0_f32, f32::max)
        .max(1e-4);
    let pad_uv = (16.0 / uv_size as f32).max(0.012);

    // Binary search for the largest uniform scale (UV units per metre) that packs
    // all charts cleanly inside [pad_uv, 1.0 - pad_uv]^2 with zero overlap.
    let mut hi_scale = ((1.0 - 2.0 * pad_uv) / max_dim_m).min((0.92 / total_area_m2).sqrt());
    if let Some(req_tpm) = spec.uv_texels_per_metre
        && req_tpm > 0.0
    {
        hi_scale = hi_scale.min(req_tpm / uv_size as f32);
    }
    let mut lo_scale = 0.01 * hi_scale;
    let mut best_layout: Vec<(usize, usize, f32, f32)> = Vec::new();
    let mut best_scale = lo_scale;
    for _ in 0..24 {
        let mid = 0.5 * (lo_scale + hi_scale);
        if let Some(layout) = try_shelf_pack(&rects, mid, pad_uv) {
            best_layout = layout;
            best_scale = mid;
            lo_scale = mid;
        } else {
            hi_scale = mid;
        }
    }
    if best_layout.is_empty() {
        best_layout = try_shelf_pack(&rects, lo_scale * 0.5, pad_uv).ok_or_else(|| {
            refused(
                "could not pack part UVs into one atlas",
                "increase uv_size or reduce the number of parts",
            )
        })?;
        best_scale = lo_scale * 0.5;
    }

    let mut placements: HashMap<(usize, usize), [f32; 2]> =
        HashMap::with_capacity(best_layout.len());
    for (pi, ci, x, y) in best_layout {
        placements.insert((pi, ci), [x, y]);
    }

    // Assemble final multi-part Mesh with crisp area-weighted vertex normals per part.
    let mut corners: Vec<Corner> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut mesh_parts: Vec<Part> = Vec::new();
    let mut built_parts: Vec<BuiltPart> = Vec::new();
    let mut mat_map: HashMap<u32, usize> = HashMap::new();
    let mut materials: Vec<Material> = Vec::new();
    let mut all_lo = [f32::INFINITY; 3];
    let mut all_hi = [f32::NEG_INFINITY; 3];

    let mat_specs: HashMap<u32, &ModelMaterialSpec> =
        spec.materials.iter().map(|m| (m.id, m)).collect();
    let ensure_mat = |mid: u32,
                          mat_map: &mut HashMap<u32, usize>,
                          materials: &mut Vec<Material>|
     -> usize {
        *mat_map.entry(mid).or_insert_with(|| {
            let idx = materials.len();
            if let Some(ms) = mat_specs.get(&mid) {
                materials.push(Material {
                    name: ms
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("part_{mid}")),
                    colour: [ms.colour[0], ms.colour[1], ms.colour[2], 1.0],
                    rough: ms.roughness,
                    metal: ms.metallic,
                    ..Material::default()
                });
            } else {
                materials.push(Material {
                    name: format!("part_{mid}"),
                    ..Material::default()
                });
            }
            idx
        })
    };

    for (pi, part) in expanded.iter().enumerate() {
        // Compute area-weighted vertex normals per crease group on this part's welded mesh.
        let v_normals = part_vertex_normals(&part.positions, &part.tris);
        let mut pos_lookup: HashMap<[u32; 3], Vec<(Vec3, Vec3)>> = HashMap::new();
        for (ti, &t) in part.tris.iter().enumerate() {
            let [a, b, c] = t.map(|i| part.positions[i as usize]);
            let fnrm = unit(cross(sub(b, a), sub(c, a)));
            for k in 0..3 {
                let p = part.positions[t[k] as usize];
                let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
                pos_lookup
                    .entry(key)
                    .or_default()
                    .push((fnrm, v_normals[ti][k]));
            }
        }

        // Group charts by their material_id while preserving deterministic order.
        let mut group_order: Vec<u32> = Vec::new();
        for ch in &part.charts {
            let mid = ch.material_id.unwrap_or(part.material_id);
            if !group_order.contains(&mid) {
                group_order.push(mid);
            }
        }
        let multi_mat = group_order.len() > 1;

        for mid in group_order {
            let mat_idx = ensure_mat(mid, &mut mat_map, &mut materials);
            let first = triangles.len() as u32;
            for (ci, ch) in part.charts.iter().enumerate() {
                if ch.material_id.unwrap_or(part.material_id) != mid {
                    continue;
                }
                let [ox, oy] = placements[&(pi, ci)];
                for &[a, b, c] in &ch.tris {
                    let [pa, pb, pc] = [ch.positions[a], ch.positions[b], ch.positions[c]];
                    let fnrm = unit(cross(sub(pb, pa), sub(pc, pa)));
                    let mut tri_idx = [0u32; 3];
                    for (k, &vi) in [a, b, c].iter().enumerate() {
                        let place = ch.positions[vi];
                        let uv = [
                            ox + ch.uvs[vi][0] * best_scale,
                            oy + ch.uvs[vi][1] * best_scale,
                        ];
                        let key = place.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
                        let normal = pos_lookup
                            .get(&key)
                            .and_then(|list| {
                                list.iter()
                                    .max_by(|x, y| dot(x.0, fnrm).total_cmp(&dot(y.0, fnrm)))
                                    .map(|&(_, vn)| vn)
                            })
                            .unwrap_or(fnrm);
                        let cid = corners.len() as u32;
                        corners.push(Corner {
                            place,
                            normal,
                            uv,
                            colour: [1.0; 4],
                        });
                        tri_idx[k] = cid;
                    }
                    triangles.push(tri_idx);
                }
            }
            let count = triangles.len() as u32 - first;
            let part_node = if multi_mat {
                format!("{}_{}", part.name, materials[mat_idx].name)
            } else {
                part.name.clone()
            };
            mesh_parts.push(Part {
                node: part_node.clone(),
                material: mat_idx as u32,
                first,
                count,
                cut: false,
            });
            built_parts.push(BuiltPart {
                name: part_node,
                source_part: part.source_part.clone(),
                material_id: mid,
                first_triangle: first,
                triangle_count: count,
                bounds_m: part.bounds,
            });
        }
        for k in 0..3 {
            all_lo[k] = all_lo[k].min(part.bounds[0][k]);
            all_hi[k] = all_hi[k].max(part.bounds[1][k]);
        }
    }

    let mesh = Mesh {
        corners,
        triangles,
        parts: mesh_parts,
        materials,
        pictures: Vec::new(),
        bounds: [all_lo, all_hi],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };
    let report = PartsReport {
        name: spec.name.clone(),
        part_count: built_parts.len(),
        triangles: mesh.triangles.len(),
        uv_size,
        texels_per_metre: best_scale * uv_size as f32,
        parts: built_parts,
    };
    Ok((mesh, report))
}

fn try_shelf_pack(
    rects: &[(usize, usize, f32, f32)],
    scale_uv: f32,
    pad: f32,
) -> Option<Vec<(usize, usize, f32, f32)>> {
    let mut x = pad;
    let mut y = pad;
    let mut row_h = 0.0_f32;
    let mut out = Vec::with_capacity(rects.len());
    for &(pi, ci, w_m, h_m) in rects {
        let w = w_m * scale_uv;
        let h = h_m * scale_uv;
        if w > 1.0 - 2.0 * pad || h > 1.0 - 2.0 * pad {
            return None;
        }
        if x + w + pad > 1.0 {
            x = pad;
            y += row_h + pad;
            row_h = 0.0;
        }
        if y + h + pad > 1.0 {
            return None;
        }
        out.push((pi, ci, x, y));
        x += w + pad;
        row_h = row_h.max(h);
    }
    Some(out)
}

fn part_vertex_normals(positions: &[Vec3], tris: &[[u32; 3]]) -> Vec<[Vec3; 3]> {
    let fnorm: Vec<Vec3> = tris
        .iter()
        .map(|&[a, b, c]| {
            let [pa, pb, pc] = [a, b, c].map(|i| positions[i as usize]);
            cross(sub(pb, pa), sub(pc, pa))
        })
        .collect();
    let funit: Vec<Vec3> = fnorm.iter().map(|&n| unit(n)).collect();
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); positions.len()];
    for (ti, &t) in tris.iter().enumerate() {
        for v in t {
            inc[v as usize].push(ti);
        }
    }
    // Split normals across creases > 48 degrees so flat faces stay crisp
    // while bevel strips and curved surfaces shade smoothly.
    let crease_cos = 48.0_f32.to_radians().cos();
    let mut out = vec![[[0.0; 3]; 3]; tris.len()];
    for (ti, &t) in tris.iter().enumerate() {
        for k in 0..3 {
            let v = t[k] as usize;
            let mut sum = fnorm[ti];
            for &other in &inc[v] {
                if other != ti && dot(funit[ti], funit[other]) >= crease_cos {
                    sum = add(sum, fnorm[other]);
                }
            }
            out[ti][k] = unit(sum);
        }
    }
    out
}

/// Generate a standalone Slang distance function (plus companion colour and
/// grain relief) from the EXACT same `ModelSpec` so `rendom model maps` can
/// bake wear, grain, chips, and true inter-part ambient occlusion onto the parts.
pub fn parts_slang(spec: &ModelSpec, fn_name: &str) -> String {
    let mut s = String::new();
    writeln!(s, "// Generated from ModelSpec {:?}", spec.name).ok();
    s.push_str(
        r#"float _rp_box(float3 p, float3 half_size, float r) {
    r = clamp(r, 0.0, min(half_size.x, min(half_size.y, half_size.z)));
    float3 q = abs(p) - half_size + r;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}
float _rp_cyl(float3 p, float rad, float half_h, float r) {
    r = clamp(r, 0.0, min(rad, half_h));
    float2 q = float2(length(p.xy) - rad, abs(p.z) - half_h) + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
float _rp_roof(float3 p, float2 bot, float2 top, float h, float r) {
    float t = clamp((p.z + 0.5 * h) / max(h, 1e-5), 0.0, 1.0);
    float2 half_xy = lerp(bot, top, t) * 0.5;
    float2 slope = abs(bot - top) * 0.5 / max(h, 1e-5);
    float dx = (abs(p.x) - half_xy.x + r) / sqrt(1.0 + slope.x * slope.x);
    float dy = (abs(p.y) - half_xy.y + r) / sqrt(1.0 + slope.y * slope.y);
    float dz = abs(p.z) - 0.5 * h + r;
    float3 q = float3(dx, dy, dz);
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}
float _rp_knob(float3 p, float3 rad) {
    float k0 = length(p / max(rad, 1e-5));
    float k1 = length(p / max(rad * rad, 1e-6));
    return k0 * (k0 - 1.0) / max(k1, 1e-5);
}
float _rp_frame(float3 p, float2 outer_m, float2 inner_m, float thick, float outer_r, float inner_r, float2 off, float bev) {
    float2 q_out = abs(p.xz) - (outer_m * 0.5 - outer_r);
    float d2_out = length(max(q_out, 0.0)) + min(max(q_out.x, q_out.y), 0.0) - outer_r;
    float2 q_in = abs(p.xz - off) - (inner_m * 0.5 - inner_r);
    float d2_in = length(max(q_in, 0.0)) + min(max(q_in.x, q_in.y), 0.0) - inner_r;
    float d2 = max(d2_out, -d2_in);
    float2 w = float2(d2, abs(p.y) - 0.5 * thick) + bev;
    return length(max(w, 0.0)) + min(max(w.x, w.y), 0.0) - bev;
}
float3 _rp_inv_rot(float3 p, float3 deg) {
    float3 a = -deg * 0.0174532925;
    float cz = cos(a.z), sz = sin(a.z);
    float3 p1 = float3(p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z);
    float cy = cos(a.y), sy = sin(a.y);
    float3 p2 = float3(p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy);
    float cx = cos(a.x), sx = sin(a.x);
    return float3(p2.x, p2.y * cx - p2.z * sx, p2.y * sx + p2.z * cx);
}
float _rp_h3(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}
float _rp_n3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = _rp_h3(i + float3(0, 0, 0));
    float n100 = _rp_h3(i + float3(1, 0, 0));
    float n010 = _rp_h3(i + float3(0, 1, 0));
    float n110 = _rp_h3(i + float3(1, 1, 0));
    float n001 = _rp_h3(i + float3(0, 0, 1));
    float n101 = _rp_h3(i + float3(1, 0, 1));
    float n011 = _rp_h3(i + float3(0, 1, 1));
    float n111 = _rp_h3(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    return lerp(lerp(nx00, nx10, f.y), lerp(nx01, nx11, f.y), f.z);
}
float _rp_fbm(float3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int k = 0; k < 4; ++k) {
        v += a * _rp_n3(p);
        p = float3(
            0.80 * p.x + 0.60 * p.y,
            -0.48 * p.x + 0.64 * p.y + 0.60 * p.z,
            0.36 * p.x - 0.48 * p.y + 0.80 * p.z
        ) * 2.07 + float3(17.3, 31.7, 11.1);
        a *= 0.5;
    }
    return v;
}
float3 _rp_wood_sample(float3 g, float seed) {
    // g.x is the part's long axis; add per-board offset and slight organic run-out turn.
    float ang = (0.05 + 0.06 * frac(seed * 0.6180339)) * (frac(seed * 0.371) < 0.5 ? 1.0 : -1.0);
    float ca = cos(ang), sa = sin(ang);
    float3 u = float3(g.x * ca - g.y * sa, g.x * sa + g.y * ca, g.z);
    u += float3(
        frac(seed * 0.731) * 3.7 + 0.4,
        0.09 + frac(seed * 0.317) * 0.23,
        0.07 + frac(seed * 0.523) * 0.21
    );
    float3 wp = float3(u.x * 2.1, u.y * 8.5, u.z * 8.5);
    float w1 = _rp_fbm(wp) - 0.5;
    float w2 = _rp_fbm(wp * 2.3 + float3(4.1, 7.3, 2.9)) - 0.5;
    float r = length(float2(u.y + 0.024 * w1, u.z + 0.024 * w2));
    float ph = r * 54.0 + 1.9 * w1 + 0.55 * w2;
    float f = frac(ph);
    float ring = smoothstep(0.0, 0.16, f) * (1.0 - smoothstep(0.68, 1.0, f));
    float streak = _rp_fbm(float3(u.x * 3.8, u.y * 58.0, u.z * 58.0));
    float pore = smoothstep(0.77, 0.94, _rp_n3(float3(u.x * 22.0, u.y * 185.0, u.z * 185.0)));
    return float3(ring, streak, pore);
}
float _rp_wood_relief(float3 g, float seed) {
    float3 w = _rp_wood_sample(g, seed);
    return 0.00038 * (w.x - 0.5) + 0.00022 * (w.y - 0.5) - 0.00045 * w.z;
}
float3 _rp_wood_colour(float3 g, float seed) {
    float3 w = _rp_wood_sample(g, seed);
    float plank = 0.90 + 0.20 * frac(seed * 0.419);
    float3 early = float3(0.57, 0.39, 0.22) * plank;
    float3 late = float3(0.29, 0.17, 0.09) * plank;
    float t = saturate(0.18 + 0.56 * (1.0 - w.x) + 0.18 * (w.y - 0.5));
    float3 col = lerp(early, late, t);
    col *= 1.0 - 0.22 * w.z;
    return col;
}
float _rp_stone_relief(float3 p) {
    float3 warp = float3(
        _rp_fbm(p * 6.5 + float3(1.3, 5.7, 2.1)),
        _rp_fbm(p * 6.5 + float3(8.2, 1.9, 6.4)),
        _rp_fbm(p * 6.5 + float3(3.7, 9.1, 4.8))
    ) - 0.5;
    float macro = _rp_fbm(p * 9.5 + warp * 1.4) - 0.5;
    float medium = _rp_fbm(p * 28.0 + warp * 0.8) - 0.5;
    float pores = smoothstep(0.73, 0.92, _rp_n3(p * 95.0 + warp * 1.5));
    float chips = smoothstep(0.79, 0.95, _rp_fbm(p * 14.0 + float3(12.4, 3.1, 7.9)));
    return 0.0020 * macro + 0.0008 * medium - 0.0013 * pores - 0.0022 * chips;
}
float3 _rp_stone_colour(float3 p) {
    float3 warp = float3(
        _rp_fbm(p * 5.0 + float3(2.1, 4.3, 7.2)),
        _rp_fbm(p * 5.0 + float3(6.8, 1.4, 3.9)),
        _rp_fbm(p * 5.0 + float3(9.3, 5.2, 1.7))
    ) - 0.5;
    float lichen = _rp_fbm(p * 4.2 + warp * 1.2);
    float mineral = _rp_fbm(p * 22.0 + warp * 0.7);
    float pores = smoothstep(0.73, 0.92, _rp_n3(p * 95.0 + warp * 1.5));
    float3 warm = float3(0.56, 0.54, 0.49);
    float3 cool = float3(0.37, 0.38, 0.39);
    float3 col = lerp(cool, warm, saturate(0.25 + 0.85 * lichen));
    col *= 0.88 + 0.24 * mineral;
    col *= 1.0 - 0.28 * pores;
    return col;
}
"#,
    );

    let grain = spec.grain.as_deref().unwrap_or("");
    let emit_parts_eval = |s: &mut String| {
        writeln!(s, "    float d = 1e9;").ok();
        writeln!(s, "    float3 best_g = p;").ok();
        writeln!(s, "    float best_seed = 1.0;").ok();

        for (idx, part) in spec.parts.iter().enumerate() {
            let mut pexpr = String::from("p");
            let sym_x = part.mirror.contains(&Axis::X) && part.at_m[0] >= 0.0;
            let sym_y = part.mirror.contains(&Axis::Y) && part.at_m[1] >= 0.0;
            let sym_z = part.mirror.contains(&Axis::Z) && part.at_m[2] >= 0.0;
            if sym_x || sym_y || sym_z {
                let ex = if sym_x { "abs(p.x)" } else { "p.x" };
                let ey = if sym_y { "abs(p.y)" } else { "p.y" };
                let ez = if sym_z { "abs(p.z)" } else { "p.z" };
                pexpr = format!("float3({ex}, {ey}, {ez})");
            }
            writeln!(
                s,
                "    {{ float3 q = {pexpr} - float3({:.6}, {:.6}, {:.6});",
                part.at_m[0], part.at_m[1], part.at_m[2]
            )
            .ok();
            if part.rotate_deg.iter().any(|&a| a.abs() > 1e-4) {
                writeln!(
                    s,
                    "      q = _rp_inv_rot(q, float3({:.4}, {:.4}, {:.4}));",
                    part.rotate_deg[0], part.rotate_deg[1], part.rotate_deg[2]
                )
                .ok();
            }
            if part.lean[0].abs() > 1e-6 || part.lean[1].abs() > 1e-6 {
                writeln!(
                    s,
                    "      q.x -= {:.6} * q.z; q.y -= {:.6} * q.z;",
                    part.lean[0], part.lean[1]
                )
                .ok();
            }
            let r = part.bevel_mm.max(0.0) * 0.001;
            let long_axis: usize = match &part.primitive {
                Primitive::Board { size_m } | Primitive::Hewn { size_m, .. } => {
                    if size_m[0] >= size_m[1] && size_m[0] >= size_m[2] {
                        0
                    } else if size_m[1] >= size_m[2] {
                        1
                    } else {
                        2
                    }
                }
                Primitive::Frame { outer_m, .. } => {
                    if outer_m[0] >= outer_m[1] {
                        0
                    } else {
                        2
                    }
                }
                Primitive::Roof {
                    bottom_m, height_m, ..
                } => {
                    if bottom_m[0] >= bottom_m[1] && bottom_m[0] >= *height_m {
                        0
                    } else if bottom_m[1] >= *height_m {
                        1
                    } else {
                        2
                    }
                }
                _ => 2,
            };
            match &part.primitive {
                Primitive::Board { size_m } | Primitive::Hewn { size_m, .. } => {
                    writeln!(
                        s,
                        "      float dp = _rp_box(q, float3({:.6}, {:.6}, {:.6}), {:.6});",
                        0.5 * size_m[0],
                        0.5 * size_m[1],
                        0.5 * size_m[2],
                        r
                    )
                    .ok();
                }
                Primitive::Post {
                    radius_m, height_m, ..
                } => {
                    writeln!(
                        s,
                        "      float dp = _rp_cyl(q, {:.6}, {:.6}, {:.6});",
                        radius_m,
                        0.5 * height_m,
                        r
                    )
                    .ok();
                }
                Primitive::Cone {
                    bottom_radius_m,
                    top_radius_m,
                    height_m,
                    ..
                } => {
                    let avg_r = 0.5 * (bottom_radius_m + top_radius_m);
                    writeln!(
                        s,
                        "      float dp = _rp_cyl(q, {:.6}, {:.6}, {:.6});",
                        avg_r,
                        0.5 * height_m,
                        r
                    )
                    .ok();
                }
                Primitive::Roof {
                    bottom_m,
                    top_m,
                    height_m,
                } => {
                    writeln!(
                        s,
                        "      float dp = _rp_roof(q, float2({:.6}, {:.6}), float2({:.6}, {:.6}), {:.6}, {:.6});",
                        bottom_m[0], bottom_m[1], top_m[0], top_m[1], height_m, r
                    )
                    .ok();
                }
                Primitive::Knob { radius_m, .. } => {
                    writeln!(
                        s,
                        "      float dp = _rp_knob(q, float3({:.6}, {:.6}, {:.6}));",
                        radius_m[0], radius_m[1], radius_m[2]
                    )
                    .ok();
                }
                Primitive::Frame {
                    outer_m,
                    inner_m,
                    thickness_m,
                    outer_corner_mm,
                    inner_corner_mm,
                    opening_offset_m,
                    ..
                } => {
                    let eff_or = (outer_corner_mm * 0.001).max(r);
                    writeln!(
                        s,
                        "      float dp = _rp_frame(q, float2({:.6}, {:.6}), float2({:.6}, {:.6}), {:.6}, {:.6}, {:.6}, float2({:.6}, {:.6}), {:.6});",
                        outer_m[0],
                        outer_m[1],
                        inner_m[0],
                        inner_m[1],
                        thickness_m,
                        eff_or,
                        inner_corner_mm * 0.001,
                        opening_offset_m[0],
                        opening_offset_m[1],
                        r
                    )
                    .ok();
                }
                Primitive::Ball {
                    radius_m,
                    polyhedron,
                    subdivisions,
                    seam_width_mm,
                    seam_depth_mm,
                    dome_mm,
                    frequency,
                    alt_material_id,
                } => {
                    ball_slang_expr(
                        s,
                        &BallParams {
                            radius_m: *radius_m,
                            polyhedron: *polyhedron,
                            subdivisions: *subdivisions,
                            seam_width_mm: *seam_width_mm,
                            seam_depth_mm: *seam_depth_mm,
                            dome_mm: *dome_mm,
                            frequency: *frequency,
                            primary_material: part.material_id,
                            alt_material: *alt_material_id,
                        },
                    );
                }
                Primitive::FlutedShaft {
                    bottom_radius_m,
                    top_radius_m,
                    height_m,
                    entasis_mm,
                    flutes,
                    flute_depth_mm,
                    fillet_share,
                    end_margin_m,
                    end_round_m,
                    samples_per_flute,
                    axial_rings,
                    chip_seed,
                    chip_breaks,
                } => {
                    fluted_slang_expr(
                        s,
                        &FlutedShaftParams {
                            bottom_radius_m: *bottom_radius_m,
                            top_radius_m: *top_radius_m,
                            height_m: *height_m,
                            entasis_mm: *entasis_mm,
                            flutes: *flutes,
                            flute_depth_mm: *flute_depth_mm,
                            fillet_share: *fillet_share,
                            end_margin_m: *end_margin_m,
                            end_round_m: *end_round_m,
                            samples_per_flute: *samples_per_flute,
                            axial_rings: *axial_rings,
                            bevel_mm: part.bevel_mm,
                            chip_seed: *chip_seed,
                            chip_breaks: *chip_breaks,
                        },
                    );
                }
                Primitive::Leaf {
                    height_m,
                    width_m,
                    thickness_mm,
                    curl_deg,
                    outward_lean_m,
                    lobes,
                    vein_depth_mm,
                    cup_radius_m,
                    subdivisions_u,
                    subdivisions_v,
                    height_png: _,
                    normal_png: _,
                } => {
                    leaf_slang_expr(
                        s,
                        &LeafParams {
                            height_m: *height_m,
                            width_m: *width_m,
                            thickness_mm: *thickness_mm,
                            curl_deg: *curl_deg,
                            outward_lean_m: *outward_lean_m,
                            lobes: *lobes,
                            vein_depth_mm: *vein_depth_mm,
                            cup_radius_m: *cup_radius_m,
                            subdivisions_u: *subdivisions_u,
                            subdivisions_v: *subdivisions_v,
                        },
                    );
                }
                Primitive::Volute {
                    start_radius_m,
                    end_radius_m,
                    stem_height_m,
                    stem_reach_m,
                    spiral_radius_m,
                    scroll_turns,
                    sides,
                    steps,
                } => {
                    volute_slang_expr(
                        s,
                        &VoluteParams {
                            start_radius_m: *start_radius_m,
                            end_radius_m: *end_radius_m,
                            stem_height_m: *stem_height_m,
                            stem_reach_m: *stem_reach_m,
                            spiral_radius_m: *spiral_radius_m,
                            scroll_turns: *scroll_turns,
                            sides: *sides,
                            steps: *steps,
                        },
                    );
                }
                _ => {
                    writeln!(s, "      float dp = length(q) - 0.1;").ok();
                }
            }
            if let Some(w) = part.wear {
                let amp = w.amount_mm * 0.001;
                writeln!(
                    s,
                    "      dp += {:.6} * (_rp_fbm(q * {:.2} + float3({:.2}, {:.2}, {:.2})) - 0.5);",
                    amp,
                    w.frequency * 0.5,
                    (w.seed as f32 + idx as f32) * 1.7,
                    (w.seed as f32 + 3.0) * 2.3,
                    (idx as f32 + 5.0) * 1.1
                )
                .ok();
            }
            let gexpr = match long_axis {
                0 => "q",
                1 => "float3(q.y, q.x, q.z)",
                _ => "float3(q.z, q.x, q.y)",
            };
            let seed_extra = match (sym_x, sym_y) {
                (true, true) => " + (p.x < 0.0 ? 3.1 : 0.0) + (p.y < 0.0 ? 5.7 : 0.0)",
                (true, false) => " + (p.x < 0.0 ? 3.1 : 0.0)",
                (false, true) => " + (p.y < 0.0 ? 5.7 : 0.0)",
                (false, false) => "",
            };
            writeln!(
                s,
                "      if (dp < d) {{ d = dp; best_g = {gexpr}; best_seed = {:.3}{seed_extra}; }} }}",
                (idx as f32 + 1.0) * 1.37
            )
            .ok();
        }
    };

    writeln!(s, "float {fn_name}(float3 p) {{").ok();
    emit_parts_eval(&mut s);
    if grain == "wood" {
        writeln!(s, "    d += _rp_wood_relief(best_g, best_seed);").ok();
    } else if grain == "stone" {
        writeln!(s, "    d += _rp_stone_relief(p);").ok();
    }
    writeln!(s, "    return d * 0.85;\n}}").ok();

    // Companion colour function for rich formula baking.
    writeln!(s, "\nfloat3 {fn_name}_colour(float3 p) {{").ok();
    if grain == "wood" {
        emit_parts_eval(&mut s);
        writeln!(s, "    return _rp_wood_colour(best_g, best_seed);\n}}").ok();
    } else {
        writeln!(s, "    return _rp_stone_colour(p);\n}}").ok();
    }
    s
}

#[derive(Debug, Serialize)]
pub struct FittedPart {
    pub name: String,
    pub matched_primitive: String,
    pub input_triangles: usize,
    pub output_triangles: usize,
    pub sampled_error_mm: f32,
}

/// Fit an isolated baked single-part mesh (e.g. one beam or finial from
/// `rendom model fit`) directly to a clean star-free primitive when within
/// `error_mm`, returning both its `PartSpec` and rebuilt `Mesh`.
pub fn fit_part_mesh(
    heavy: &Mesh,
    name: &str,
    error_mm: f32,
) -> Result<(Option<PartSpec>, Mesh, FittedPart), Error> {
    let tol = (error_mm * 0.001).max(0.0005);
    let pts: Vec<Vec3> = heavy.corners.iter().map(|c| c.place).collect();
    if pts.is_empty() {
        return Err(refused(
            format!("part {name:?} baked empty"),
            "check the function name and bounding box",
        ));
    }
    let [lo, hi] = bounds_of(&pts);
    let size = sub(hi, lo);
    let centre = scale(add(lo, hi), 0.5);
    let heavy_tree = make_tree(heavy)?;

    // Detect if the part leans along Z (like chair rear posts/slats):
    // measure average (x, y) centroid of top slice vs bottom slice!
    let z_span = size[2].max(1e-5);
    let mut bot_sum = [0.0; 3];
    let mut bot_n = 0usize;
    let mut top_sum = [0.0; 3];
    let mut top_n = 0usize;
    for &p in &pts {
        let f = (p[2] - lo[2]) / z_span;
        if f < 0.12 {
            bot_sum = add(bot_sum, p);
            bot_n += 1;
        } else if f > 0.88 {
            top_sum = add(top_sum, p);
            top_n += 1;
        }
    }
    let lean = if bot_n > 8 && top_n > 8 {
        let bc = scale(bot_sum, 1.0 / bot_n as f32);
        let tc = scale(top_sum, 1.0 / top_n as f32);
        let dz = (tc[2] - bc[2]).max(1e-4);
        let lx = (tc[0] - bc[0]) / dz;
        let ly = (tc[1] - bc[1]) / dz;
        [
            if lx.abs() > 0.015 { lx } else { 0.0 },
            if ly.abs() > 0.015 { ly } else { 0.0 },
        ]
    } else {
        [0.0, 0.0]
    };

    // Un-lean points to measure exact local box extents & bevel radius!
    let unlean: Vec<Vec3> = pts
        .iter()
        .map(|&p| {
            let q = sub(p, centre);
            [q[0] - lean[0] * q[2], q[1] - lean[1] * q[2], q[2]]
        })
        .collect();
    let [ulo, uhi] = bounds_of(&unlean);
    let usize_m = sub(uhi, ulo);
    let ucentre = scale(add(ulo, uhi), 0.5);
    let world_centre = [
        centre[0] + ucentre[0] + lean[0] * ucentre[2],
        centre[1] + ucentre[1] + lean[1] * ucentre[2],
        centre[2] + ucentre[2],
    ];

    // Estimate corner bevel radius r from the closest point to the 8 bounding-box corners!
    // On a rounded box of half-size h and radius r, the sphere corner is at distance
    // r * (sqrt(3) - 1) from the sharp box corner h!
    let uhalf = scale(usize_m, 0.5);
    let mut corner_dists = Vec::with_capacity(8);
    for &sx in &[-1.0_f32, 1.0] {
        for &sy in &[-1.0_f32, 1.0] {
            for &sz in &[-1.0_f32, 1.0] {
                let corner = [
                    ucentre[0] + sx * uhalf[0],
                    ucentre[1] + sy * uhalf[1],
                    ucentre[2] + sz * uhalf[2],
                ];
                let min_d = unlean
                    .iter()
                    .map(|&p| vlen(sub(p, corner)))
                    .fold(f32::INFINITY, f32::min);
                corner_dists.push(min_d);
            }
        }
    }
    corner_dists.sort_unstable_by(|a, b| a.total_cmp(b));
    let med_corner = corner_dists[4];
    let est_r = (med_corner / (3.0_f32.sqrt() - 1.0))
        .clamp(0.0, uhalf[0].min(uhalf[1]).min(uhalf[2]) * 0.48);

    // Candidate 1: Bevelled Board (with detected lean & bevel radius).
    let mut candidates: Vec<(&str, PartSpec)> = Vec::new();
    let mut board = PartSpec::board(name, usize_m);
    board.at_m = world_centre;
    board.lean = lean;
    board.bevel_mm = if est_r > 0.0015 { est_r * 1000.0 } else { 0.0 };
    board.bevel_segments = 2;
    candidates.push(("board", board));

    // Candidate 2: Knob / ellipsoid.
    let mut knob = PartSpec::board(name, usize_m);
    knob.primitive = Primitive::Knob {
        radius_m: scale(size, 0.5),
        segments: 4,
    };
    knob.at_m = centre;
    candidates.push(("knob", knob));

    // Candidate 3: Post / cylinder along Z.
    let mut post = PartSpec::board(name, usize_m);
    post.primitive = Primitive::Post {
        radius_m: 0.25 * (usize_m[0] + usize_m[1]),
        height_m: usize_m[2],
        sides: 16,
    };
    post.at_m = world_centre;
    post.lean = lean;
    post.bevel_mm = (est_r * 1000.0).min(0.25 * usize_m[0].min(usize_m[2]) * 1000.0);
    candidates.push(("post", post));

    let mut best: Option<(&str, PartSpec, Mesh, f32)> = None;
    for (label, cspec) in candidates {
        let mspec = ModelSpec {
            name: name.into(),
            uv_size: Some(1024),
            uv_texels_per_metre: None,
            grain: None,
            materials: Vec::new(),
            parts: vec![cspec.clone()],
        };
        if let Ok((mesh, _)) = build_parts(&mspec)
            && let Ok(tree) = make_tree(&mesh)
        {
            let err = distance(&mesh, &heavy_tree).max(distance(heavy, &tree));
            if best.as_ref().is_none_or(|b| err < b.3) {
                best = Some((label, cspec, mesh, err));
            }
        }
    }

    if let Some((label, pspec, mesh, err)) = best
        && err <= tol
    {
        return Ok((
            Some(pspec),
            mesh.clone(),
            FittedPart {
                name: name.into(),
                matched_primitive: label.into(),
                input_triangles: heavy.triangles.len(),
                output_triangles: mesh.triangles.len(),
                sampled_error_mm: err * 1000.0,
            },
        ));
    }

    // Fallback: reduce isolated single part with mixed/light.
    let (reduced, report) = crate::mixed(heavy, error_mm)?;
    let out_tris = reduced.triangles.len();
    let _ = shape(&reduced);
    Ok((
        None,
        reduced,
        FittedPart {
            name: name.into(),
            matched_primitive: "mesh".into(),
            input_triangles: heavy.triangles.len(),
            output_triangles: out_tris,
            sampled_error_mm: report.sampled_error_mm,
        },
    ))
}
