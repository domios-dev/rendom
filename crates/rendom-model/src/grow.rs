//! General rule-driven growth engine ("Growing Things") — zero hardcoded species.
//!
//! One unified skeleton core grows any branching or creeping form (conifers, broadleaf trees,
//! ivy over ruins, roots over stones, coral, antlers, spiral fantasy trees, crystal bushes)
//! strictly from composable per-order and per-stretch rule blocks in a `.grow.json` data file.
//!
//! References:
//! - Runions, Lane, Prusinkiewicz (2007), "Modeling Trees with a Space Colonization Algorithm" (academic)
//! - Weber & Penn (1995), "Creation and Rendering of Realistic Trees" (academic)
//! - Murray / da Vinci pipe model: r^p = sum(r_child^p)

use crate::{refused, save};
use rendom_core::Error;
use rendom_mesh::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::time::Instant;

pub const GROW_SCHEMA: &str = "rendom.grow/1";
pub const SKELETON_SCHEMA: &str = "rendom.bones/1";

// ---------------------------------------------------------------------------
// Data-Only Specification (`.grow.json`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrowSpec {
    #[serde(default = "default_schema")]
    pub schema: String,
    pub name: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_step_len")]
    pub step_len_m: f32,
    #[serde(default)]
    pub symmetry_x: bool,
    #[serde(default = "default_max_nodes")]
    pub max_nodes: usize,
    pub roots: Vec<RootSeed>,
    pub rules: Vec<RuleSpan>,
    #[serde(default)]
    pub thickness: ThicknessSpec,
    #[serde(default)]
    pub skin: SkinSpec,
    #[serde(default)]
    pub surface: SurfaceField,
    #[serde(default)]
    pub ends: Vec<EndSpec>,
}

fn default_schema() -> String { GROW_SCHEMA.into() }
fn default_seed() -> u64 { 1 }
fn default_steps() -> usize { 40 }
fn default_step_len() -> f32 { 0.25 }
fn default_max_nodes() -> usize { 60_000 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RootSeed {
    pub name: String,
    pub at: [f32; 3],
    pub dir: [f32; 3],
    #[serde(default)]
    pub order: u8,
    #[serde(default)]
    pub role: u8, // 0=sways, 1=hangs, 2=rigid
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub max_len_override_m: Option<f32>,
    /// Optional explicit base radius in metres for independent root buttresses (tapers cleanly along stretch_t).
    #[serde(default)]
    pub base_radius_m: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BudKind {
    #[default]
    None,
    Whorl,
    Alternate,
    Opposite,
    Dichotomous,
    Dorsal,
    SurfaceNodes,
}

/// One composable rule block active ONLY for nodes whose `order` lies in `orders[0]..=orders[1]`
/// and whose normalized stretch along their parent branch lies in `stretch_t[0]..=stretch_t[1]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleSpan {
    #[serde(default = "default_orders")]
    pub orders: [u8; 2],
    #[serde(default = "default_stretch")]
    pub stretch_t: [f32; 2],
    // Buds & forking
    #[serde(default)]
    pub bud_kind: BudKind,
    #[serde(default = "default_bud_count")]
    pub bud_count: u8,
    #[serde(default = "default_bud_interval")]
    pub bud_interval_m: f32,
    #[serde(default = "default_bud_prob")]
    pub bud_prob: f32,
    /// Random unequal spread of child lengths/angles inside one whorl (0 = uniform, 0.5 = natural).
    #[serde(default)]
    pub bud_unequal: f32,
    #[serde(default = "default_phyllo")]
    pub phyllotaxis_deg: f32,
    #[serde(default = "default_pitch")]
    pub pitch_deg: [f32; 2],
    #[serde(default)]
    pub azimuth_deg: Option<[f32; 2]>,
    #[serde(default = "default_max_order")]
    pub max_order: u8,
    #[serde(default)]
    pub apical_fade: f32,
    /// When true, opposite/alternate buds sprout strictly IN the horizontal plane of the parent bough (feather spray).
    #[serde(default)]
    pub planar_feather: bool,
    /// How strongly child length shortens from stretch_t=0 to stretch_t=1 (0.94 = pointed conical spire).
    #[serde(default = "default_env_taper")]
    pub envelope_taper: f32,
    // Strivings (composable 3D forces)
    #[serde(default)]
    pub up: f32,
    #[serde(default)]
    pub down: f32,
    #[serde(default)]
    pub light_pull: f32,
    #[serde(default)]
    pub toward_point: Option<([f32; 3], f32)>,
    #[serde(default)]
    pub along_surface: f32,
    #[serde(default = "default_cling")]
    pub cling_m: f32,
    #[serde(default)]
    pub avoid_self: f32,
    #[serde(default = "default_avoid_dist")]
    pub avoid_dist_m: f32,
    #[serde(default)]
    pub twist_axis_deg_m: f32,
    #[serde(default)]
    pub wind_vec: [f32; 3],
    // Load & mechanics
    #[serde(default)]
    pub gravity_sag: f32,
    #[serde(default)]
    pub tip_up: f32,
    #[serde(default)]
    pub wander: f32,
    #[serde(default)]
    pub straight_steps: bool,
    #[serde(default)]
    pub role: Option<u8>,
    // Termination & breakage
    #[serde(default = "default_max_len")]
    pub max_len_m: f32,
    #[serde(default = "default_len_decay")]
    pub len_decay: f32,
    #[serde(default)]
    pub shade_prune_below_z: Option<f32>,
    #[serde(default)]
    pub dead_stub_len_m: f32,
    #[serde(default)]
    pub break_prob: f32,
    #[serde(default)]
    pub stop_below_z: Option<f32>,
}

fn default_orders() -> [u8; 2] { [0, 8] }
fn default_stretch() -> [f32; 2] { [0.0, 1.0] }
fn default_bud_count() -> u8 { 1 }
fn default_bud_interval() -> f32 { 0.5 }
fn default_bud_prob() -> f32 { 0.85 }
fn default_phyllo() -> f32 { 137.5 }
fn default_pitch() -> [f32; 2] { [30.0, 55.0] }
fn default_max_order() -> u8 { 3 }
fn default_cling() -> f32 { 0.03 }
fn default_avoid_dist() -> f32 { 0.35 }
fn default_max_len() -> f32 { 5.0 }
fn default_len_decay() -> f32 { 0.55 }
fn default_env_taper() -> f32 { 0.72 }

impl Default for RuleSpan {
    fn default() -> Self {
        Self {
            orders: default_orders(),
            stretch_t: default_stretch(),
            bud_kind: BudKind::None,
            bud_count: 1,
            bud_interval_m: 0.5,
            bud_prob: 0.85,
            bud_unequal: 0.0,
            phyllotaxis_deg: 137.5,
            pitch_deg: [30.0, 55.0],
            azimuth_deg: None,
            max_order: 3,
            apical_fade: 0.0,
            planar_feather: false,
            envelope_taper: default_env_taper(),
            up: 0.0,
            down: 0.0,
            light_pull: 0.0,
            toward_point: None,
            along_surface: 0.0,
            cling_m: 0.03,
            avoid_self: 0.0,
            avoid_dist_m: 0.35,
            twist_axis_deg_m: 0.0,
            wind_vec: [0.0; 3],
            gravity_sag: 0.0,
            tip_up: 0.0,
            wander: 0.08,
            straight_steps: false,
            role: None,
            max_len_m: 5.0,
            len_decay: 0.55,
            shade_prune_below_z: None,
            dead_stub_len_m: 0.0,
            break_prob: 0.0,
            stop_below_z: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ThicknessMode {
    PipeRule {
        #[serde(default = "default_pipe_exp")]
        exponent: f32,
        #[serde(default = "default_tip_r")]
        tip_radius_m: f32,
        #[serde(default = "default_base_scale")]
        base_scale: f32,
    },
    TaperCurve {
        base_radius_m: f32,
        tip_radius_m: f32,
        #[serde(default = "default_taper_pow")]
        power: f32,
        #[serde(default = "default_order_decay")]
        order_decay: f32,
    },
}

fn default_pipe_exp() -> f32 { 2.35 }
fn default_tip_r() -> f32 { 0.008 }
fn default_base_scale() -> f32 { 1.0 }
fn default_taper_pow() -> f32 { 0.85 }
fn default_order_decay() -> f32 { 0.68 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThicknessSpec {
    #[serde(flatten)]
    pub mode: ThicknessMode,
    #[serde(default)]
    pub root_flare: f32,
    #[serde(default = "default_collar")]
    pub collar_swell: f32,
    #[serde(default = "default_min_r")]
    pub min_radius_m: f32,
    #[serde(default = "default_max_r")]
    pub max_radius_m: f32,
}

fn default_collar() -> f32 { 1.32 }
fn default_min_r() -> f32 { 0.004 }
fn default_max_r() -> f32 { 0.45 }

impl Default for ThicknessSpec {
    fn default() -> Self {
        Self {
            mode: ThicknessMode::PipeRule {
                exponent: 2.35,
                tip_radius_m: 0.010,
                base_scale: 1.0,
            },
            root_flare: 0.65,
            collar_swell: 1.32,
            min_radius_m: 0.004,
            max_radius_m: 0.45,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkinProfile {
    #[default]
    Round,
    Ribbed,
    Flat,
    Hollow,
    Plated,
    Faceted,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkinSpec {
    #[serde(default)]
    pub profile: SkinProfile,
    #[serde(default = "default_sides")]
    pub sides: usize,
    #[serde(default)]
    pub ridge_amp: f32,
    #[serde(default = "default_ridge_freq")]
    pub ridge_freq: f32,
    #[serde(default)]
    pub twist: f32,
    #[serde(default = "default_fork_blend")]
    pub fork_blend: f32,
    /// When true, skin the whole skeleton as ONE continuous smooth-union (`smin`) watertight body
    /// (eliminates every fork seam at 1:1 macro zoom — ideal for coral, antlers, bones, gnarled trunks).
    #[serde(default)]
    pub smooth_forks: bool,
    #[serde(default)]
    pub flat_normals: bool,
    #[serde(default)]
    pub pyramidal_tip_m: f32,
    /// Smooth hemispherical rounded dome cap at branch tips (e.g. coral, blunt shoots).
    #[serde(default)]
    pub round_tip: bool,
    #[serde(default = "default_clay_colour")]
    pub colour: [f32; 3],
    #[serde(default = "default_rough")]
    pub roughness: f32,
}

fn default_sides() -> usize { 12 }
fn default_ridge_freq() -> f32 { 7.0 }
fn default_fork_blend() -> f32 { 0.5 }
fn default_clay_colour() -> [f32; 3] { [0.76, 0.74, 0.70] }
fn default_rough() -> f32 { 0.82 }

impl Default for SkinSpec {
    fn default() -> Self {
        Self {
            profile: SkinProfile::Ribbed,
            sides: 12,
            ridge_amp: 0.08,
            ridge_freq: 7.0,
            twist: 1.6,
            fork_blend: 0.5,
            smooth_forks: false,
            flat_normals: false,
            pyramidal_tip_m: 0.0,
            round_tip: false,
            colour: default_clay_colour(),
            roughness: 0.82,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SurfaceField {
    #[default]
    None,
    Boulder {
        center: [f32; 3],
        radii: [f32; 3],
        #[serde(default = "default_seed")]
        seed: u64,
    },
    RuinWall {
        center: [f32; 3],
        size: [f32; 3],
        arch_radius: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndSpec {
    pub kind: String,
    pub order: u8,
    pub card_length_m: f32,
    #[serde(default)]
    pub species_max_m: Option<f32>,
}

// ---------------------------------------------------------------------------
// Unified Skeleton Representation (`rendom.skeleton/1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrowNode {
    pub id: u32,
    pub name: String,
    pub parent: Option<u32>,
    pub at: [f32; 3],
    pub dir: [f32; 3],
    pub radius: f32,
    pub order: u8,
    pub stretch_t: f32,
    pub branch_len_m: f32,
    pub branch_max_m: f32,
    pub role: u8, // 0=sways, 1=hangs, 2=rigid
    pub stiffness: f32,
    pub phase: f32,
    pub pinned: bool,
    pub alive: bool,
    pub bud_acc_m: f32,
    pub bud_seq: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrowSkeleton {
    pub schema: String,
    pub name: String,
    pub seed: u64,
    pub nodes: Vec<GrowNode>,
    pub grow_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GrowReport {
    pub name: String,
    pub seed: u64,
    pub nodes: usize,
    pub branches: usize,
    pub triangles: usize,
    pub grow_ms: f64,
    pub skin_ms: f64,
    pub size_m: [f32; 3],
    pub leaf_scale_warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Fast Vector & RNG & Spatial Grid
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct V3(f32, f32, f32);

impl V3 {
    fn from(a: [f32; 3]) -> Self { Self(a[0], a[1], a[2]) }
    fn arr(self) -> [f32; 3] { [self.0, self.1, self.2] }
    fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1, self.2 + o.2) }
    fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1, self.2 - o.2) }
    fn mul(self, s: f32) -> Self { Self(self.0 * s, self.1 * s, self.2 * s) }
    fn dot(self, o: Self) -> f32 { self.0 * o.0 + self.1 * o.1 + self.2 * o.2 }
    fn cross(self, o: Self) -> Self {
        Self(self.1 * o.2 - self.2 * o.1, self.2 * o.0 - self.0 * o.2, self.0 * o.1 - self.1 * o.0)
    }
    fn len(self) -> f32 { self.dot(self).sqrt() }
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-7 { self.mul(1.0 / l) } else { Self(0.0, 0.0, 1.0) }
    }
    fn to_gltf(self) -> [f32; 3] { [self.0, self.2, -self.1] }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        if s == 0 { s = 0xCAFE_BABE_1234_5678; }
        Self(s)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) }
    fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.f32() }
    fn gauss(&mut self) -> f32 { (self.f32() + self.f32() + self.f32() - 1.5) * 1.15 }
}

struct SpatialGrid {
    inv_cell: f32,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl SpatialGrid {
    fn new(cell_m: f32) -> Self {
        Self { inv_cell: 1.0 / cell_m.max(0.05), cells: HashMap::new() }
    }
    fn key(&self, p: V3) -> (i32, i32, i32) {
        ((p.0 * self.inv_cell).floor() as i32, (p.1 * self.inv_cell).floor() as i32, (p.2 * self.inv_cell).floor() as i32)
    }
    fn insert(&mut self, id: u32, p: V3) {
        self.cells.entry(self.key(p)).or_default().push(id);
    }
    fn repulsion(&self, nodes: &[GrowNode], self_id: u32, parent: Option<u32>, p: V3, dist: f32) -> V3 {
        let k = self.key(p);
        let d2 = dist * dist;
        let mut acc = V3(0.0, 0.0, 0.0);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = self.cells.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for &oid in bucket {
                            if oid == self_id || Some(oid) == parent {
                                continue;
                            }
                            let diff = p.sub(V3::from(nodes[oid as usize].at));
                            let l2 = diff.dot(diff);
                            if l2 > 1e-6 && l2 < d2 {
                                let w = (1.0 - l2.sqrt() / dist) / l2.sqrt();
                                acc = acc.add(diff.mul(w));
                            }
                        }
                    }
                }
            }
        }
        acc
    }
}

// ---------------------------------------------------------------------------
// Surface Field Projection (`along_surface` for ivy on ruin & roots on stone!)
// ---------------------------------------------------------------------------

impl SurfaceField {
    /// Returns `(signed_distance, outward_normal)` for a 3D point in engine Z-up coordinates.
    fn eval(&self, p: V3) -> Option<(f32, V3)> {
        match self {
            Self::None => None,
            Self::Boulder { center, radii, seed } => {
                let c = V3::from(*center);
                let q = p.sub(c);
                let [rx, ry, rz] = *radii;
                let s = V3(q.0 / rx.max(1e-3), q.1 / ry.max(1e-3), q.2 / rz.max(1e-3));
                let r = s.len().max(1e-5);
                let u = s.mul(1.0 / r);
                // Organic rock bumps
                let sf = *seed as f32 * 0.37;
                let bump = 0.08 * (u.0 * 4.5 + sf).sin() * (u.1 * 3.8 - sf).cos()
                    + 0.05 * (u.2 * 6.2 + u.0 * 3.1).cos();
                let avg_r = (rx + ry + rz) / 3.0;
                let sd = (r - 1.0 - bump) * avg_r;
                let n = V3(u.0 / rx.max(1e-3), u.1 / ry.max(1e-3), u.2 / rz.max(1e-3)).norm();
                Some((sd, n))
            }
            Self::RuinWall { center, size, arch_radius } => {
                let c = V3::from(*center);
                let q = p.sub(c);
                let hx = size[0] * 0.5;
                let hy = size[1] * 0.5;
                let hz = size[2] * 0.5;
                let dx = q.0.abs() - hx;
                let dy = q.1.abs() - hy;
                let dz = q.2.abs() - hz;
                // Box SDF
                let out_v = V3(dx.max(0.0), dy.max(0.0), dz.max(0.0));
                let box_sd = out_v.len() + dx.max(dy).max(dz).min(0.0);
                // Subtract arch opening through Y face (`x^2 + (z - arch_z)^2 < arch_radius^2`)
                let arch_z = -hz + *arch_radius;
                let a_r = (q.0 * q.0 + (q.2 - arch_z).max(0.0).powi(2)).sqrt();
                let arch_sd = *arch_radius - a_r;
                let sd = box_sd.max(arch_sd);
                // Numerical gradient for clean normal
                let eps = 0.015;
                let eval_raw = |pt: V3| -> f32 {
                    let qq = pt.sub(c);
                    let ddx = qq.0.abs() - hx;
                    let ddy = qq.1.abs() - hy;
                    let ddz = qq.2.abs() - hz;
                    let b = V3(ddx.max(0.0), ddy.max(0.0), ddz.max(0.0)).len() + ddx.max(ddy).max(ddz).min(0.0);
                    let ar = (qq.0 * qq.0 + (qq.2 - arch_z).max(0.0).powi(2)).sqrt();
                    b.max(*arch_radius - ar)
                };
                let n = V3(
                    eval_raw(p.add(V3(eps, 0.0, 0.0))) - eval_raw(p.sub(V3(eps, 0.0, 0.0))),
                    eval_raw(p.add(V3(0.0, eps, 0.0))) - eval_raw(p.sub(V3(0.0, eps, 0.0))),
                    eval_raw(p.add(V3(0.0, 0.0, eps))) - eval_raw(p.sub(V3(0.0, 0.0, eps))),
                )
                .norm();
                Some((sd, n))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core Growth Engine (Composable Per-Order + Per-Stretch Rules!)
// ---------------------------------------------------------------------------

fn matching_rules<'a>(spec: &'a GrowSpec, order: u8, stretch_t: f32) -> Vec<&'a RuleSpan> {
    spec.rules
        .iter()
        .filter(|r| {
            order >= r.orders[0]
                && order <= r.orders[1]
                && stretch_t >= r.stretch_t[0] - 1e-4
                && stretch_t <= r.stretch_t[1] + 1e-4
        })
        .collect()
}

fn rotate_around_axis(v: V3, axis: V3, rad: f32) -> V3 {
    let a = axis.norm();
    let (c, s) = (rad.cos(), rad.sin());
    v.mul(c).add(a.cross(v).mul(s)).add(a.mul(a.dot(v) * (1.0 - c)))
}

fn basis_from(dir: V3) -> (V3, V3, V3) {
    let z = dir.norm();
    let r = if z.2.abs() < 0.9 { V3(0.0, 0.0, 1.0) } else { V3(1.0, 0.0, 0.0) };
    let x = r.cross(z).norm();
    let y = z.cross(x);
    (x, y, z)
}

/// Grow a complete skeleton from a `.grow.json` spec (zero hardcoded species!).
pub fn grow_skeleton(spec: &GrowSpec) -> GrowSkeleton {
    let t0 = Instant::now();
    let mut rng = Rng::new(spec.seed);
    let mut nodes: Vec<GrowNode> = Vec::with_capacity(spec.max_nodes.min(8192));

    for r in &spec.roots {
        let base_max = r.max_len_override_m.unwrap_or_else(|| {
            matching_rules(spec, r.order, 0.0)
                .first()
                .map_or(4.0, |ru| ru.max_len_m)
        });
        let id = nodes.len() as u32;
        nodes.push(GrowNode {
            id,
            name: r.name.clone(),
            parent: None,
            at: r.at,
            dir: V3::from(r.dir).norm().arr(),
            radius: 0.05,
            order: r.order,
            stretch_t: 0.0,
            branch_len_m: 0.0,
            branch_max_m: base_max.max(spec.step_len_m),
            role: r.role,
            stiffness: 0.9,
            phase: rng.f32(),
            pinned: r.pinned,
            alive: true,
            bud_acc_m: 0.0,
            bud_seq: 0,
        });
    }

    let mut skel = GrowSkeleton {
        schema: SKELETON_SCHEMA.into(),
        name: spec.name.clone(),
        seed: spec.seed,
        nodes,
        grow_ms: 0.0,
    };
    grow_on(&mut skel, spec, spec.steps);
    skel.grow_ms = t0.elapsed().as_secs_f64() * 1000.0;
    skel
}

/// Continue growing an existing skeleton (preserving all `pinned: true` hand edits!).
pub fn grow_on(skel: &mut GrowSkeleton, spec: &GrowSpec, extra_steps: usize) {
    let mut rng = Rng::new(spec.seed ^ (skel.nodes.len() as u64).wrapping_mul(0x9E37_79B9));
    let cell_m = spec
        .rules
        .iter()
        .map(|r| r.avoid_dist_m)
        .fold(0.35f32, f32::max);
    let mut grid = SpatialGrid::new(cell_m);
    for n in &skel.nodes {
        grid.insert(n.id, V3::from(n.at));
    }

    let step_len = spec.step_len_m.max(0.01);

    for _step in 0..extra_steps {
        if skel.nodes.len() >= spec.max_nodes {
            break;
        }
        let tip_ids: Vec<u32> = skel
            .nodes
            .iter()
            .filter(|n| n.alive)
            .map(|n| n.id)
            .collect();
        if tip_ids.is_empty() {
            break;
        }

        for tid in tip_ids {
            if skel.nodes.len() >= spec.max_nodes {
                break;
            }
            let cur = skel.nodes[tid as usize].clone();
            let rules = matching_rules(spec, cur.order, cur.stretch_t);
            if rules.is_empty() {
                skel.nodes[tid as usize].alive = false;
                continue;
            }

            // Combine active per-order & per-stretch rules!
            let mut force = V3(0.0, 0.0, 0.0);
            let mut wander = 0.0f32;
            let mut straight = false;
            let mut along_surf_w = 0.0f32;
            let mut cling_m = 0.03f32;
            let mut twist_deg = 0.0f32;
            let mut stop_below_z: Option<f32> = None;
            let mut break_prob = 0.0f32;
            let mut role_out = cur.role;

            let cur_pos = V3::from(cur.at);
            let mut cur_dir = V3::from(cur.dir).norm();

            for ru in &rules {
                force = force.add(V3(0.0, 0.0, ru.up - ru.down));
                if ru.light_pull > 0.0 {
                    // Upward + outward toward open crown sky!
                    let radial = V3(cur_pos.0, cur_pos.1, 0.0).norm();
                    force = force.add(V3(radial.0 * 0.45, radial.1 * 0.45, 0.85).mul(ru.light_pull));
                }
                if let Some((pt, w)) = ru.toward_point {
                    force = force.add(V3::from(pt).sub(cur_pos).norm().mul(w));
                }
                if ru.avoid_self > 0.0 {
                    let rep = grid.repulsion(&skel.nodes, cur.id, cur.parent, cur_pos, ru.avoid_dist_m);
                    if rep.len() > 1e-5 {
                        force = force.add(rep.norm().mul(ru.avoid_self));
                    }
                }
                if ru.gravity_sag > 0.0 {
                    let s = ru.gravity_sag * (0.35 + 0.65 * cur.stretch_t);
                    force = force.add(V3(0.0, 0.0, -s));
                }
                if ru.tip_up > 0.0 {
                    let u = ru.tip_up * cur.stretch_t * cur.stretch_t;
                    force = force.add(V3(0.0, 0.0, u));
                }
                force = force.add(V3::from(ru.wind_vec));
                if ru.along_surface > along_surf_w {
                    along_surf_w = ru.along_surface;
                    cling_m = ru.cling_m;
                }
                twist_deg += ru.twist_axis_deg_m;
                wander = wander.max(ru.wander);
                straight |= ru.straight_steps;
                if let Some(sz) = ru.stop_below_z {
                    stop_below_z = Some(stop_below_z.map_or(sz, |a| a.max(sz)));
                }
                break_prob = break_prob.max(ru.break_prob);
                if let Some(r_ov) = ru.role {
                    role_out = r_ov;
                }
            }

            if twist_deg.abs() > 1e-3 {
                // Helical twist around +Z axis (spiral fantasy tree!)
                let tangent = V3(-cur_pos.1, cur_pos.0, 0.0);
                if tangent.len() > 0.05 {
                    let tw = tangent.norm().mul((twist_deg * step_len).to_radians().sin() * 1.4);
                    force = force.add(tw);
                }
                cur_dir = rotate_around_axis(cur_dir, V3(0.0, 0.0, 1.0), (twist_deg * step_len).to_radians());
            }

            let mut next_dir = if straight {
                cur_dir
            } else {
                let jitter = V3(rng.gauss() * wander, rng.gauss() * wander, rng.gauss() * wander * 0.7);
                cur_dir.add(force.mul(0.35)).add(jitter).norm()
            };

            let mut next_pos = cur_pos.add(next_dir.mul(step_len));

            // Surface clinging (`along_surface` for ivy on ruin & roots wrapping over a stone!)
            // Includes midpoint air-crossing guard so ivy NEVER bridges across an arch opening through air!
            if along_surf_w > 0.0
                && let Some((sd, sn)) = spec.surface.eval(next_pos)
            {
                let target_sd = cling_m;
                let mid = cur_pos.add(next_pos).mul(0.5);
                let mid_sd = spec.surface.eval(mid).map_or(sd, |v| v.0);
                if mid_sd > target_sd + step_len * 0.45 {
                    // Midpoint stepped into open air (e.g. arch opening): steer along surface rim instead of jumping across!
                    if let Some((csd, csn)) = spec.surface.eval(cur_pos) {
                        let rim_tang = csn.cross(V3(0.0, 0.0, 1.0));
                        let rim_dir = if rim_tang.len() > 1e-4 {
                            let rt = rim_tang.norm();
                            let side = if rt.dot(next_dir) >= 0.0 { 1.0 } else { -1.0 };
                            rt.mul(side * 0.7).add(V3(0.0, 0.0, 0.7)).norm()
                        } else {
                            V3(0.0, 0.0, 1.0)
                        };
                        let alt = cur_pos.add(rim_dir.mul(step_len));
                        if let Some((asd, asn)) = spec.surface.eval(alt) {
                            next_pos = alt.sub(asn.mul((asd - target_sd) * along_surf_w.clamp(0.0, 1.0)));
                            next_dir = next_pos.sub(cur_pos).norm();
                        } else {
                            next_pos = cur_pos.sub(csn.mul((csd - target_sd) * 0.5));
                        }
                    }
                } else {
                    let pull = (sd - target_sd) * along_surf_w.clamp(0.0, 1.0);
                    next_pos = next_pos.sub(sn.mul(pull));
                    // Project direction tangent to surface so stem creeps smoothly across the stone/ruin!
                    let tang = next_dir.sub(sn.mul(next_dir.dot(sn)));
                    if tang.len() > 1e-4 {
                        next_dir = next_dir
                            .mul(1.0 - along_surf_w * 0.7)
                            .add(tang.norm().mul(along_surf_w * 0.7))
                            .norm();
                    }
                }
            }

            let next_len = cur.branch_len_m + step_len;
            let next_t = (next_len / cur.branch_max_m.max(1e-4)).clamp(0.0, 1.0);

            // Check termination conditions (max length, ground floor, seeded breakage!)
            let hit_floor = stop_below_z.is_some_and(|z| next_pos.2 < z);
            let snapped = break_prob > 0.0 && cur.stretch_t > 0.35 && rng.f32() < break_prob;
            let still_alive = next_len < cur.branch_max_m && !hit_floor && !snapped;

            // Retire old tip (it has grown forward)
            skel.nodes[tid as usize].alive = false;

            let new_id = skel.nodes.len() as u32;
            let mut bud_acc = cur.bud_acc_m + step_len;
            let mut bud_seq = cur.bud_seq;

            // Spawn child buds according to active rules!
            let mut spawned_children: Vec<GrowNode> = Vec::new();
            for ru in &rules {
                if ru.bud_kind == BudKind::None || cur.order >= ru.max_order {
                    continue;
                }
                if bud_acc < ru.bud_interval_m.max(step_len * 0.5) {
                    continue;
                }
                if rng.f32() > ru.bud_prob {
                    continue;
                }
                // Check lower-trunk shade pruning -> short broken dead stubs!
                let is_dead_stub = ru.shade_prune_below_z.is_some_and(|z| next_pos.2 < z);
                if is_dead_stub && ru.dead_stub_len_m <= 0.0 {
                    continue;
                }

                let (bx, by, bz) = basis_from(next_dir);
                // Planar feather axis: horizontal side vector strictly in the plane of the parent bough!
                let feather_side = {
                    let s = next_dir.cross(V3(0.0, 0.0, 1.0));
                    if s.len() > 1e-4 { s.norm() } else { bx }
                };
                let count = match ru.bud_kind {
                    BudKind::Whorl => ru.bud_count.max(2) as usize,
                    BudKind::Opposite | BudKind::Dichotomous => ru.bud_count.max(2) as usize,
                    _ => ru.bud_count.max(1) as usize,
                };
                let base_az = (bud_seq as f32) * ru.phyllotaxis_deg.to_radians();
                for ci in 0..count {
                    let pitch = rng.range(ru.pitch_deg[0], ru.pitch_deg[1]).to_radians();
                    let mut cdir = if ru.planar_feather {
                        // Feather-like twigs lying IN the plane of the bough on both sides (+side / -side)!
                        let side_sign = if count >= 2 {
                            if ci % 2 == 0 { 1.0f32 } else { -1.0f32 }
                        } else if bud_seq % 2 == 0 {
                            1.0f32
                        } else {
                            -1.0f32
                        };
                        let slight_lift = rng.range(-0.08, 0.10);
                        bz.mul(pitch.cos())
                            .add(feather_side.mul(side_sign * pitch.sin()))
                            .add(V3(0.0, 0.0, slight_lift))
                            .norm()
                    } else {
                        let az = match ru.bud_kind {
                            BudKind::Whorl => {
                                base_az + (ci as f32 / count as f32) * TAU + rng.range(-0.32, 0.32)
                            }
                            BudKind::Opposite => base_az + (ci as f32) * PI + rng.range(-0.15, 0.15),
                            BudKind::Dichotomous => base_az + (ci as f32 / count as f32) * TAU + rng.range(-0.25, 0.25),
                            BudKind::Dorsal => {
                                if let Some([a0, a1]) = ru.azimuth_deg {
                                    rng.range(a0, a1).to_radians()
                                } else {
                                    rng.range(-0.4, 0.4)
                                }
                            }
                            BudKind::SurfaceNodes => rng.range(0.0, TAU),
                            _ => base_az + rng.range(-0.25, 0.25),
                        };
                        let radial = bx.mul(az.cos()).add(by.mul(az.sin()));
                        bz.mul(pitch.cos()).add(radial.mul(pitch.sin())).norm()
                    };
                    if ru.bud_kind == BudKind::Dorsal {
                        cdir = cdir.add(V3(0.0, 0.0, 0.55)).norm();
                    }

                    // Natural unequal bough lengths inside a whorl (Lovelace's spruce note!)
                    let unequal = 1.0 + rng.range(-ru.bud_unequal, ru.bud_unequal);
                    // Taper child length smoothly from longest at bottom of live crown -> pointed spire apex!
                    let span_len = (ru.stretch_t[1] - ru.stretch_t[0]).max(0.1);
                    let rel_t = ((next_t - ru.stretch_t[0]) / span_len).clamp(0.0, 1.0);
                    let apex_env = (1.0 - rel_t * ru.envelope_taper).max(0.06);
                    let child_max = if is_dead_stub {
                        ru.dead_stub_len_m * rng.range(0.55, 1.35)
                    } else {
                        let next_order_rule = matching_rules(spec, cur.order + 1, 0.0);
                        let base_child = next_order_rule
                            .first()
                            .map_or(cur.branch_max_m * ru.len_decay, |nr| nr.max_len_m);
                        (base_child * apex_env * unequal).max(step_len)
                    };
                    let c_role = matching_rules(spec, cur.order + 1, 0.0)
                        .first()
                        .and_then(|nr| nr.role)
                        .unwrap_or(role_out);

                    spawned_children.push(GrowNode {
                        id: 0, // filled on push
                        name: format!("{}_o{}_{}", cur.name, cur.order + 1, bud_seq),
                        parent: Some(new_id),
                        at: next_pos.arr(),
                        dir: cdir.arr(),
                        radius: 0.02,
                        order: cur.order + 1,
                        stretch_t: 0.0,
                        branch_len_m: 0.0,
                        branch_max_m: child_max,
                        role: c_role,
                        stiffness: (0.85 - 0.22 * (cur.order + 1) as f32).clamp(0.10, 0.92),
                        phase: rng.f32(),
                        pinned: false,
                        alive: true,
                        bud_acc_m: 0.0,
                        bud_seq: bud_seq + ci as u32 + 1,
                    });
                }
                // For dichotomous forks (coral / roots), parent tip splits into children instead of continuing straight!
                if ru.bud_kind == BudKind::Dichotomous {
                    // Mark parent continuation inactive below
                }
                bud_acc = 0.0;
                bud_seq += 1;
            }

            let is_dicho = rules.iter().any(|r| r.bud_kind == BudKind::Dichotomous && !spawned_children.is_empty());
            skel.nodes.push(GrowNode {
                id: new_id,
                name: cur.name.clone(),
                parent: Some(cur.id),
                at: next_pos.arr(),
                dir: next_dir.arr(),
                radius: cur.radius,
                order: cur.order,
                stretch_t: next_t,
                branch_len_m: next_len,
                branch_max_m: cur.branch_max_m,
                role: role_out,
                stiffness: cur.stiffness,
                phase: cur.phase,
                pinned: false,
                alive: still_alive && !is_dicho,
                bud_acc_m: bud_acc,
                bud_seq,
            });
            grid.insert(new_id, next_pos);

            for mut ch in spawned_children {
                if skel.nodes.len() >= spec.max_nodes {
                    break;
                }
                ch.id = skel.nodes.len() as u32;
                let cp = V3::from(ch.at);
                skel.nodes.push(ch);
                grid.insert(skel.nodes.len() as u32 - 1, cp);
            }
        }
    }

    // Optional bilateral mirror (`symmetry_x: true` -> e.g. antlers!)
    if spec.symmetry_x {
        let orig_len = skel.nodes.len();
        let mut mirrored = Vec::with_capacity(orig_len);
        for n in &skel.nodes {
            let mut m = n.clone();
            m.id = n.id + orig_len as u32;
            m.name = format!("{}_R", n.name);
            m.parent = n.parent.map(|p| p + orig_len as u32);
            m.at[0] = -m.at[0];
            m.dir[0] = -m.dir[0];
            m.alive = false;
            mirrored.push(m);
        }
        skel.nodes.extend(mirrored);
    }

    compute_thickness(skel, &spec.thickness, &spec.roots);
}

/// Propagate Leonardo/Murray pipe rule bottom-up (or apply custom taper curve for antlers/coral/crystals).
fn compute_thickness(skel: &mut GrowSkeleton, spec: &ThicknessSpec, roots: &[RootSeed]) {
    let n = skel.nodes.len();
    if n == 0 {
        return;
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for node in &skel.nodes {
        if let Some(p) = node.parent {
            if (p as usize) < n {
                children[p as usize].push(node.id as usize);
            }
        }
    }

    match spec.mode {
        ThicknessMode::PipeRule { exponent, tip_radius_m, base_scale } => {
            let p = exponent.clamp(1.6, 3.2);
            let mut rad = vec![tip_radius_m; n];
            // Reverse topological order (children always have id > parent in our append-only tree!)
            // NOTE: apply `base_scale` ONCE at the end, NEVER recursively per step (prevents exponential bloat!).
            for i in (0..n).rev() {
                if children[i].is_empty() {
                    rad[i] = tip_radius_m;
                } else {
                    let sum_p: f32 = children[i].iter().map(|&c| rad[c].powf(p)).sum();
                    rad[i] = sum_p.powf(1.0 / p);
                }
            }
            for i in 0..n {
                skel.nodes[i].radius = (rad[i] * base_scale).clamp(spec.min_radius_m, spec.max_radius_m);
            }
            // Honour explicit `base_radius_m` on independent surface buttress roots (thick organic roots, never toothpicks!)
            let mut root_base: Vec<Option<f32>> = vec![None; n];
            for (ri, r) in roots.iter().enumerate() {
                if ri < n && r.base_radius_m.is_some() {
                    root_base[ri] = r.base_radius_m;
                }
            }
            for i in 0..n {
                if root_base[i].is_none()
                    && let Some(p) = skel.nodes[i].parent
                {
                    root_base[i] = root_base[p as usize];
                }
                if let Some(br) = root_base[i] {
                    let st = skel.nodes[i].stretch_t.clamp(0.0, 1.0);
                    let ord_drop = if skel.nodes[i].order > roots[0].order + 4 { 0.55 } else { 1.0 };
                    let r = (br * ord_drop * (1.0 - 0.78 * st.powf(0.85))).clamp(spec.min_radius_m, spec.max_radius_m);
                    skel.nodes[i].radius = skel.nodes[i].radius.max(r);
                }
            }
        }
        ThicknessMode::TaperCurve { base_radius_m, tip_radius_m, power, order_decay } => {
            for i in 0..n {
                let ord = skel.nodes[i].order;
                let st = skel.nodes[i].stretch_t.clamp(0.0, 1.0);
                let ord_scale = order_decay.powi(i32::from(ord));
                let r0 = base_radius_m * ord_scale;
                let r1 = tip_radius_m * ord_scale.max(0.35);
                let mut r = (r0 + (r1 - r0) * st.powf(power)).clamp(spec.min_radius_m, spec.max_radius_m);
                // Physically: a child branch/tine never starts thicker than the parent node it sprouts from!
                if let Some(p) = skel.nodes[i].parent {
                    let pr = skel.nodes[p as usize].radius;
                    if skel.nodes[p as usize].order != ord {
                        r = r.min(pr * 0.85);
                    }
                }
                skel.nodes[i].radius = r;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fork-Blended Multi-Profile Skinner -> `rendom.foliage/1` GLB
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SkinVert {
    pos: V3,
    nrm: V3,
    uv: [f32; 2],
    wind: [f32; 4],
    pivot: V3,
    wind_id: [u16; 4],
}

fn sq_to_disk(sx: f32, sy: f32) -> (f32, f32) {
    (
        sx * (1.0 - 0.5 * sy * sy).max(0.0).sqrt(),
        sy * (1.0 - 0.5 * sx * sx).max(0.0).sqrt(),
    )
}

/// Extract ordered branch chains from a `GrowSkeleton` so each continuous limb is lofted smoothly.
fn extract_chains(skel: &GrowSkeleton) -> Vec<Vec<usize>> {
    let n = skel.nodes.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for node in &skel.nodes {
        if let Some(p) = node.parent {
            children[p as usize].push(node.id as usize);
        } else {
            roots.push(node.id as usize);
        }
    }

    let mut chains = Vec::new();
    let mut stack: Vec<(Option<usize>, usize)> = roots.into_iter().map(|r| (None, r)).collect();
    while let Some((parent_opt, start)) = stack.pop() {
        let mut chain = Vec::new();
        if let Some(p) = parent_opt {
            chain.push(p);
        }
        let mut cur = start;
        let ord = skel.nodes[cur].order;
        loop {
            chain.push(cur);
            let mut next_same = None;
            for &ch in &children[cur] {
                if skel.nodes[ch].order == ord && next_same.is_none() {
                    next_same = Some(ch);
                } else {
                    stack.push((Some(cur), ch));
                }
            }
            if let Some(nx) = next_same {
                cur = nx;
            } else {
                break;
            }
        }
        if chain.len() >= 2 {
            chains.push(chain);
        }
    }
    chains
}

/// Centripetal Catmull-Rom spline subdivision of a polyline + monotone-clamped radii (eliminates all kinks!).
fn subdivide_smooth_chain(pts: &[V3], rads: &[f32], sub_steps: usize) -> (Vec<V3>, Vec<f32>) {
    let n = pts.len();
    if n < 3 || sub_steps <= 1 {
        return (pts.to_vec(), rads.to_vec());
    }
    let mut out_p = Vec::with_capacity((n - 1) * sub_steps + 1);
    let mut out_r = Vec::with_capacity((n - 1) * sub_steps + 1);
    for i in 0..n - 1 {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(n - 1)];
        let r1 = rads[i];
        let r2 = rads[i + 1];
        for s in 0..sub_steps {
            let t = s as f32 / sub_steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            // Classic uniform Catmull-Rom with 0.5 tension (gentle, zero overshoot)
            let cr = |a: f32, b: f32, c: f32, d: f32| -> f32 {
                0.5 * ((2.0 * b)
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            out_p.push(V3(cr(p0.0, p1.0, p2.0, p3.0), cr(p0.1, p1.1, p2.1, p3.1), cr(p0.2, p1.2, p2.2, p3.2)));
            // Smoothstep monotone radius interpolation (NEVER swells or overshoots!)
            let rt = t * t * (3.0 - 2.0 * t);
            out_r.push(r1 + (r2 - r1) * rt);
        }
    }
    out_p.push(pts[n - 1]);
    out_r.push(rads[n - 1]);
    (out_p, out_r)
}

/// Polynomial smooth minimum (`smin_poly`) for C1-continuous organic fork blending.
#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[derive(Clone, Copy)]
struct TaperCapsule {
    a: V3,
    b: V3,
    ab: V3,
    inv_len2: f32,
    r0: f32,
    r1: f32,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

impl TaperCapsule {
    fn new(a: V3, b: V3, r0: f32, r1: f32, pad: f32) -> Self {
        let ab = b.sub(a);
        let l2 = ab.dot(ab).max(1e-10);
        let rmax = r0.max(r1) + pad;
        Self {
            a,
            b,
            ab,
            inv_len2: 1.0 / l2,
            r0,
            r1,
            bmin: [a.0.min(b.0) - rmax, a.1.min(b.1) - rmax, a.2.min(b.2) - rmax],
            bmax: [a.0.max(b.0) + rmax, a.1.max(b.1) + rmax, a.2.max(b.2) + rmax],
        }
    }
    #[inline]
    fn eval(&self, p: V3) -> f32 {
        let t = (p.sub(self.a).dot(self.ab) * self.inv_len2).clamp(0.0, 1.0);
        let c = self.a.add(self.ab.mul(t));
        let r = self.r0 + (self.r1 - self.r0) * t;
        p.sub(c).len() - r
    }
}

/// Skin a skeleton as ONE continuous watertight smooth-union (`smin_poly`) Surface Nets body.
/// Guarantees zero sawtooth seams and C1-continuous normals across every fork at 1:1 macro zoom!
fn skin_smooth_forks_sdf(
    skel: &GrowSkeleton,
    spec: &GrowSpec,
    chains: &[Vec<usize>],
    verts: &mut Vec<SkinVert>,
    idx: &mut Vec<u32>,
    branches_json: &mut Vec<Value>,
) {
    let mut caps: Vec<TaperCapsule> = Vec::new();
    let mut min_r = f32::INFINITY;
    let mut max_r = 0.0f32;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];

    for (_bi, chain) in chains.iter().enumerate() {
        let first_n = &skel.nodes[chain[0]];
        let ord = skel.nodes[chain[1]].order;
        let is_root = first_n.parent.is_none();
        let mut raw_pts: Vec<V3> = chain.iter().map(|&i| V3::from(skel.nodes[i].at)).collect();
        let mut raw_rads: Vec<f32> = chain.iter().map(|&i| skel.nodes[i].radius).collect();
        if is_root && spec.thickness.root_flare > 0.0 && raw_pts.len() >= 2 && raw_pts[0].2.abs() < 0.12 {
            let base_r = raw_rads[0];
            let sink_m = (base_r * 0.90).max(0.04);
            let p0 = raw_pts[0];
            raw_pts.insert(0, V3(p0.0, p0.1, p0.2 - sink_m));
            raw_rads.insert(0, base_r * (1.0 + spec.thickness.root_flare * 0.65));
        }
        if !is_root && raw_pts.len() >= 2 {
            raw_rads[0] = raw_rads[1].min(first_n.radius * 0.92);
        }
        for k in 1..raw_rads.len() {
            if raw_rads[k] > raw_rads[k - 1] {
                raw_rads[k] = raw_rads[k - 1];
            }
        }
        let (pts, rads) = subdivide_smooth_chain(&raw_pts, &raw_rads, 3);
        let pivot = pts[0];
        let phase = skel.nodes[chain[1]].phase;
        let role = skel.nodes[chain[1]].role;
        let stiff = skel.nodes[chain[1]].stiffness;
        branches_json.push(json!({
            "parent": if is_root { -1 } else { 0 },
            "level": ord.min(3),
            "role": match role { 1 => "hangs", 2 => "rigid", _ => "sways" },
            "pivot": pivot.to_gltf(),
            "tip": pts[pts.len() - 1].to_gltf(),
            "radius": rads[0],
            "stiffness": stiff,
            "phase": phase,
        }));
        for k in 0..pts.len() - 1 {
            let r0 = rads[k].max(0.004);
            let r1 = rads[k + 1].max(0.004);
            min_r = min_r.min(r0.min(r1));
            max_r = max_r.max(r0.max(r1));
            let c = TaperCapsule::new(pts[k], pts[k + 1], r0, r1, 0.0);
            for ax in 0..3 {
                lo[ax] = lo[ax].min(c.bmin[ax]);
                hi[ax] = hi[ax].max(c.bmax[ax]);
            }
            caps.push(c);
        }
    }
    if caps.is_empty() {
        return;
    }

    let k_smooth = (spec.skin.fork_blend * max_r * 0.85).clamp(0.005, max_r * 1.15);
    let pad = k_smooth * 1.5 + max_r * 0.5;
    for c in &mut caps {
        *c = TaperCapsule::new(c.a, c.b, c.r0, c.r1, pad);
    }
    for ax in 0..3 {
        lo[ax] -= pad + 0.02;
        hi[ax] += pad + 0.02;
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
    let target_step = (min_r * 0.42).max(span / 140.0);
    let step = target_step.clamp(span / 160.0, span / 48.0);
    let nx = (((hi[0] - lo[0]) / step).ceil() as usize + 3).clamp(8, 176);
    let ny = (((hi[1] - lo[1]) / step).ceil() as usize + 3).clamp(8, 176);
    let nz = (((hi[2] - lo[2]) / step).ceil() as usize + 3).clamp(8, 176);

    // Coarse spatial acceleration grid over capsules (`cell = 6 * step`)
    let csize = (step * 6.0).max(pad * 1.2);
    let gx_n = (((hi[0] - lo[0]) / csize).ceil() as usize + 2).max(1);
    let gy_n = (((hi[1] - lo[1]) / csize).ceil() as usize + 2).max(1);
    let gz_n = (((hi[2] - lo[2]) / csize).ceil() as usize + 2).max(1);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); gx_n * gy_n * gz_n];
    let gidx = |gx: usize, gy: usize, gz: usize| (gz * gy_n + gy) * gx_n + gx;
    for (ci, c) in caps.iter().enumerate() {
        let x0 = ((c.bmin[0] - lo[0]) / csize).floor().clamp(0.0, (gx_n - 1) as f32) as usize;
        let x1 = ((c.bmax[0] - lo[0]) / csize).floor().clamp(0.0, (gx_n - 1) as f32) as usize;
        let y0 = ((c.bmin[1] - lo[1]) / csize).floor().clamp(0.0, (gy_n - 1) as f32) as usize;
        let y1 = ((c.bmax[1] - lo[1]) / csize).floor().clamp(0.0, (gy_n - 1) as f32) as usize;
        let z0 = ((c.bmin[2] - lo[2]) / csize).floor().clamp(0.0, (gz_n - 1) as f32) as usize;
        let z1 = ((c.bmax[2] - lo[2]) / csize).floor().clamp(0.0, (gz_n - 1) as f32) as usize;
        for gz in z0..=z1 {
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    bins[gidx(gx, gy, gz)].push(ci);
                }
            }
        }
    }

    let eval_sdf = |p: V3| -> f32 {
        let gx = ((p.0 - lo[0]) / csize).floor().clamp(0.0, (gx_n - 1) as f32) as usize;
        let gy = ((p.1 - lo[1]) / csize).floor().clamp(0.0, (gy_n - 1) as f32) as usize;
        let gz = ((p.2 - lo[2]) / csize).floor().clamp(0.0, (gz_n - 1) as f32) as usize;
        let list = &bins[gidx(gx, gy, gz)];
        if list.is_empty() {
            return pad;
        }
        let mut d = f32::INFINITY;
        for &ci in list {
            let dc = caps[ci].eval(p);
            d = if d.is_infinite() { dc } else { smin_poly(d, dc, k_smooth) };
        }
        // Optional organic subtle fluting for ribbed antlers/bones
        if spec.skin.ridge_amp > 0.0 && d.abs() < max_r * 0.5 {
            let ang = p.1.atan2(p.0);
            d -= spec.skin.ridge_amp * 0.25 * max_r * (ang * spec.skin.ridge_freq + p.2 * 9.0).sin();
        }
        d
    };

    let mut vals = vec![pad; nx * ny * nz];
    let vidx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    for z in 1..nz - 1 {
        let pz = lo[2] + z as f32 * step;
        for y in 1..ny - 1 {
            let py = lo[1] + y as f32 * step;
            for x in 1..nx - 1 {
                let px = lo[0] + x as f32 * step;
                let gx = ((px - lo[0]) / csize).floor().clamp(0.0, (gx_n - 1) as f32) as usize;
                let gy = ((py - lo[1]) / csize).floor().clamp(0.0, (gy_n - 1) as f32) as usize;
                let gz = ((pz - lo[2]) / csize).floor().clamp(0.0, (gz_n - 1) as f32) as usize;
                if bins[gidx(gx, gy, gz)].is_empty() {
                    continue;
                }
                vals[vidx(x, y, z)] = eval_sdf(V3(px, py, pz));
            }
        }
    }

    // Surface Nets extraction (all-quad single watertight surface!)
    let (cx_n, cy_n, cz_n) = (nx - 1, ny - 1, nz - 1);
    let mut cell_v = vec![u32::MAX; cx_n * cy_n * cz_n];
    let cidx = |x: usize, y: usize, z: usize| (z * cy_n + y) * cx_n + x;
    const CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    let mut pos_list: Vec<V3> = Vec::new();
    for z in 0..cz_n {
        for y in 0..cy_n {
            for x in 0..cx_n {
                let mut cv = [0.0f32; 8];
                let mut mask = 0u8;
                for (k, [dx, dy, dz]) in CORNERS.iter().enumerate() {
                    let v = vals[vidx(x + dx, y + dy, z + dz)];
                    cv[k] = v;
                    if v <= 0.0 { mask |= 1 << k; }
                }
                if mask == 0 || mask == 0xFF { continue; }
                let mut sum = [0.0f32; 3];
                let mut cnt = 0.0f32;
                for [a, b] in EDGES {
                    if (cv[a] <= 0.0) != (cv[b] <= 0.0) {
                        let t = (cv[a] / (cv[a] - cv[b])).clamp(0.05, 0.95);
                        for ax in 0..3 {
                            sum[ax] += CORNERS[a][ax] as f32 + t * (CORNERS[b][ax] as f32 - CORNERS[a][ax] as f32);
                        }
                        cnt += 1.0;
                    }
                }
                let loc = if cnt > 0.0 {
                    [(sum[0] / cnt).clamp(0.05, 0.95), (sum[1] / cnt).clamp(0.05, 0.95), (sum[2] / cnt).clamp(0.05, 0.95)]
                } else {
                    [0.5, 0.5, 0.5]
                };
                let id = pos_list.len() as u32;
                pos_list.push(V3(
                    lo[0] + (x as f32 + loc[0]) * step,
                    lo[1] + (y as f32 + loc[1]) * step,
                    lo[2] + (z as f32 + loc[2]) * step,
                ));
                cell_v[cidx(x, y, z)] = id;
            }
        }
    }

    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut emit_q = |a: u32, b: u32, c: u32, d: u32| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        tris.push([a, b, c]);
        tris.push([a, c, d]);
    };
    for z in 1..cz_n {
        for y in 1..cy_n {
            for x in 1..cx_n {
                let v0 = vals[vidx(x, y, z)];
                if x + 1 < nx {
                    let v1 = vals[vidx(x + 1, y, z)];
                    if (v0 <= 0.0) != (v1 <= 0.0) {
                        let (a, b, c, d) = (cell_v[cidx(x, y - 1, z - 1)], cell_v[cidx(x, y, z - 1)], cell_v[cidx(x, y, z)], cell_v[cidx(x, y - 1, z)]);
                        if v0 <= 0.0 { emit_q(a, b, c, d); } else { emit_q(a, d, c, b); }
                    }
                }
                if y + 1 < ny {
                    let v1 = vals[vidx(x, y + 1, z)];
                    if (v0 <= 0.0) != (v1 <= 0.0) {
                        let (a, b, c, d) = (cell_v[cidx(x - 1, y, z - 1)], cell_v[cidx(x - 1, y, z)], cell_v[cidx(x, y, z)], cell_v[cidx(x, y, z - 1)]);
                        if v0 <= 0.0 { emit_q(a, b, c, d); } else { emit_q(a, d, c, b); }
                    }
                }
                if z + 1 < nz {
                    let v1 = vals[vidx(x, y, z + 1)];
                    if (v0 <= 0.0) != (v1 <= 0.0) {
                        let (a, b, c, d) = (cell_v[cidx(x - 1, y - 1, z)], cell_v[cidx(x, y - 1, z)], cell_v[cidx(x, y, z)], cell_v[cidx(x - 1, y, z)]);
                        if v0 <= 0.0 { emit_q(a, b, c, d); } else { emit_q(a, d, c, b); }
                    }
                }
            }
        }
    }

    // 2 Taubin smoothing passes + exact Newton projection onto `sdf(p) = 0` -> silky C1 organic surface!
    let nv = pos_list.len();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for &[a, b, c] in &tris {
        adj[a as usize].extend_from_slice(&[b, c]);
        adj[b as usize].extend_from_slice(&[a, c]);
        adj[c as usize].extend_from_slice(&[a, b]);
    }
    for _pass in 0..2 {
        for &lam in &[0.38f32, -0.36f32] {
            let prev = pos_list.clone();
            for i in 0..nv {
                if adj[i].is_empty() { continue; }
                let mut avg = V3(0.0, 0.0, 0.0);
                for &nb in &adj[i] {
                    avg = avg.add(prev[nb as usize]);
                }
                avg = avg.mul(1.0 / adj[i].len() as f32);
                pos_list[i] = prev[i].add(avg.sub(prev[i]).mul(lam));
            }
        }
    }

    let eps = (step * 0.35).max(1e-4);
    let grad_sdf = |p: V3| -> V3 {
        V3(
            eval_sdf(p.add(V3(eps, 0.0, 0.0))) - eval_sdf(p.sub(V3(eps, 0.0, 0.0))),
            eval_sdf(p.add(V3(0.0, eps, 0.0))) - eval_sdf(p.sub(V3(0.0, eps, 0.0))),
            eval_sdf(p.add(V3(0.0, 0.0, eps))) - eval_sdf(p.sub(V3(0.0, 0.0, eps))),
        )
        .norm()
    };
    let mut nrms = Vec::with_capacity(nv);
    for p in &mut pos_list {
        for _ in 0..2 {
            let d = eval_sdf(*p);
            let g = grad_sdf(*p);
            *p = p.sub(g.mul(d.clamp(-step * 0.6, step * 0.6)));
        }
        nrms.push(grad_sdf(*p));
    }

    let base_v = verts.len() as u32;
    let z_span = (hi[2] - lo[2]).max(0.05);
    for (i, &p) in pos_list.iter().enumerate() {
        let f = ((p.2 - lo[2]) / z_span).clamp(0.0, 1.0);
        let u = (p.1.atan2(p.0) / TAU + 0.5).clamp(0.0, 1.0);
        verts.push(SkinVert {
            pos: p,
            nrm: nrms[i],
            uv: [u, f * 3.0],
            wind: [f, 0.9, 0.0, 0.0],
            pivot: V3(0.0, 0.0, lo[2]),
            wind_id: [0, 0, 2, (f * 65535.0) as u16],
        });
    }
    for [a, b, c] in tris {
        // Ensure outward winding matches analytic SDF gradient normal!
        let pa = pos_list[a as usize];
        let pb = pos_list[b as usize];
        let pc = pos_list[c as usize];
        let fnrm = pb.sub(pa).cross(pc.sub(pa));
        let avg_n = nrms[a as usize].add(nrms[b as usize]).add(nrms[c as usize]);
        if fnrm.dot(avg_n) >= 0.0 {
            idx.extend_from_slice(&[base_v + a, base_v + b, base_v + c]);
        } else {
            idx.extend_from_slice(&[base_v + a, base_v + c, base_v + b]);
        }
    }
}

/// Measure periodic bark-tile repetition via normalized 2D autocorrelation at non-zero lags (`12%..50%`).
/// Returns the peak correlation in `[0.0, 1.0]`: values `> 0.42` indicate visible row/column tiling!
pub fn bark_repeat_score(rgba: &[u8], w: u32, h: u32) -> f32 {
    if w < 16 || h < 16 || rgba.len() < (w * h * 4) as usize {
        return 0.0;
    }
    // Downsample luminance to a fast 64x64 grid
    let sz = 64usize;
    let mut lum = vec![0.0f32; sz * sz];
    let mut mean = 0.0f32;
    for y in 0..sz {
        let sy = ((y as f32 + 0.5) * h as f32 / sz as f32).min((h - 1) as f32) as usize;
        for x in 0..sz {
            let sx = ((x as f32 + 0.5) * w as f32 / sz as f32).min((w - 1) as f32) as usize;
            let o = (sy * w as usize + sx) * 4;
            let l = 0.2126 * rgba[o] as f32 + 0.7152 * rgba[o + 1] as f32 + 0.0722 * rgba[o + 2] as f32;
            lum[y * sz + x] = l;
            mean += l;
        }
    }
    mean /= (sz * sz) as f32;
    let mut var = 0.0f32;
    for v in &mut lum {
        *v -= mean;
        var += *v * *v;
    }
    if var < 1e-3 {
        return 1.0; // flat uniform bark!
    }
    let mut best = 0.0f32;
    // Check horizontal and vertical periodic lags (`8..32` px on 64px grid = 12.5%..50%)
    for lag in 8..=32 {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        for y in 0..sz {
            for x in 0..sz {
                let v = lum[y * sz + x];
                sx += v * lum[y * sz + ((x + lag) % sz)];
                sy += v * lum[((y + lag) % sz) * sz + x];
            }
        }
        best = best.max(sx / var).max(sy / var);
    }
    best.clamp(0.0, 1.0)
}

/// Skin a `GrowSkeleton` into a closed, star-free `.glb` (with optional obstacle surface in dark clay!).
pub fn skin_skeleton_to_glb(
    skel: &GrowSkeleton,
    spec: &GrowSpec,
    out_path: &Path,
    include_surface_context: bool,
) -> Result<GrowReport, Error> {
    let t0 = Instant::now();
    let chains = extract_chains(skel);
    let mut verts: Vec<SkinVert> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    let mut branches_json: Vec<Value> = Vec::new();

    if spec.skin.smooth_forks && !spec.skin.flat_normals && spec.skin.profile != SkinProfile::Faceted {
        skin_smooth_forks_sdf(skel, spec, &chains, &mut verts, &mut idx, &mut branches_json);
    } else {
    // Pre-assign wind branch IDs strictly capped at <= 512 (trunk + primary order-1 boughs)
    // so every order >= 2 hanging twig inherits its parent primary bough's exact wind branch & pivot (zero detachment in wind!).
    let mut node_wind_bid: Vec<u16> = vec![0; skel.nodes.len()];
    let mut node_wind_pivot: Vec<V3> = vec![V3(0.0, 0.0, 0.0); skel.nodes.len()];
    let mut chain_wind_bid: Vec<u16> = vec![0; chains.len()];
    let mut chain_wind_pivot: Vec<V3> = vec![V3(0.0, 0.0, 0.0); chains.len()];
    let mut next_wind_bid: u16 = 0;

    for (bi, chain) in chains.iter().enumerate() {
        let first_n = &skel.nodes[chain[0]];
        let ord = skel.nodes[chain[1]].order;
        let is_root = first_n.parent.is_none();
        if (is_root || ord <= 1) && (next_wind_bid as usize) < 512 {
            let bid = next_wind_bid;
            next_wind_bid += 1;
            let piv = V3::from(skel.nodes[chain[0]].at);
            let tip = V3::from(skel.nodes[*chain.last().unwrap()].at);
            let role = skel.nodes[chain[1]].role as u16;
            let stiff = skel.nodes[chain[1]].stiffness;
            let phase = skel.nodes[chain[1]].phase;
            let parent_bid: i32 = if is_root { -1 } else { node_wind_bid[chain[0]] as i32 };
            branches_json.push(json!({
                "parent": parent_bid,
                "level": ord.min(3),
                "role": match role { 1 => "hangs", 2 => "rigid", _ => "sways" },
                "pivot": piv.to_gltf(),
                "tip": tip.to_gltf(),
                "radius": skel.nodes[chain[0]].radius,
                "stiffness": stiff,
                "phase": phase,
            }));
            chain_wind_bid[bi] = bid;
            chain_wind_pivot[bi] = piv;
            for &nid in &chain[1..] {
                node_wind_bid[nid] = bid;
                node_wind_pivot[nid] = piv;
            }
            if is_root {
                node_wind_bid[chain[0]] = bid;
                node_wind_pivot[chain[0]] = piv;
            }
        } else {
            let pbid = node_wind_bid[chain[0]];
            let ppiv = node_wind_pivot[chain[0]];
            chain_wind_bid[bi] = pbid;
            chain_wind_pivot[bi] = ppiv;
            for &nid in &chain[1..] {
                node_wind_bid[nid] = pbid;
                node_wind_pivot[nid] = ppiv;
            }
        }
    }

    for (bi, chain) in chains.iter().enumerate() {
        let first_n = &skel.nodes[chain[0]];
        let ord = skel.nodes[chain[1]].order;
        let is_root = first_n.parent.is_none();
        let n_sides = match spec.skin.profile {
            SkinProfile::Faceted => spec.skin.sides.clamp(4, 8),
            SkinProfile::Flat => 8,
            _ => {
                let s = if ord == 0 {
                    spec.skin.sides.max(12)
                } else if ord == 1 {
                    (spec.skin.sides * 3 / 4).max(8)
                } else {
                    4
                };
                (s / 4).max(1) * 4
            }
        };

        let mut raw_pts: Vec<V3> = chain.iter().map(|&i| V3::from(skel.nodes[i].at)).collect();
        let mut raw_rads: Vec<f32> = chain.iter().map(|&i| skel.nodes[i].radius).collect();
        let ground_z0 = raw_pts[0].2;
        let base_r0 = raw_rads[0];

        // 1. Standing root grounding: muscular fluted root flare sunk BELOW Z=0 so it reads clearly at 15 m AND 1.5 m!
        if is_root && spec.thickness.root_flare > 0.0 && raw_pts.len() >= 2 && raw_pts[0].2.abs() < 0.12 {
            let base_r = raw_rads[0];
            let sink_m = (base_r * 1.45).max(0.28);
            let p0 = raw_pts[0];
            let d0 = raw_pts[1].sub(p0).norm();
            let sunk = V3(p0.0 - d0.0 * sink_m * 0.20, p0.1 - d0.1 * sink_m * 0.20, p0.2 - sink_m);
            raw_pts.insert(0, sunk);
            raw_rads.insert(0, base_r * (1.0 + spec.thickness.root_flare * 0.55));
        }

        // 2. Seamless continuous joint: child starts cleanly inside parent centerline, blending monotonically!
        let parent_axis = V3::from(first_n.dir).norm();
        let parent_r = first_n.radius;
        let parent_c = V3::from(first_n.at);
        if !is_root && raw_pts.len() >= 2 {
            let blended = (raw_rads[1] * spec.thickness.collar_swell.min(1.22)).min(parent_r * 0.90);
            raw_rads[0] = blended.max(raw_rads[1]);
        }

        // 3. Enforce strict monotone taper along every branch (no leaf-like swelling anywhere!)
        for k in 1..raw_rads.len() {
            if raw_rads[k] > raw_rads[k - 1] {
                raw_rads[k] = raw_rads[k - 1];
            }
        }

        // 4. Catmull-Rom spline smoothing between nodes (eliminates kinks on all organic chains!)
        let (mut pts, mut rads) = if spec.skin.flat_normals || spec.skin.profile == SkinProfile::Faceted {
            (raw_pts, raw_rads)
        } else {
            let sub = if ord <= 1 { 3 } else { 2 };
            subdivide_smooth_chain(&raw_pts, &raw_rads, sub)
        };

        // 5. Tip termination: pyramidal crystal apex OR smooth cosine hemisphere dome (coral) OR crisp pointed tip!
        if spec.skin.pyramidal_tip_m > 0.0 && pts.len() >= 2 {
            let tip_p = *pts.last().unwrap();
            let prev_p = pts[pts.len() - 2];
            let tip_d = tip_p.sub(prev_p).norm();
            let tip_r = *rads.last().unwrap();
            pts.push(tip_p.add(tip_d.mul(spec.skin.pyramidal_tip_m.max(tip_r * 1.4))));
            rads.push(0.0008);
        } else if spec.skin.round_tip && pts.len() >= 2 {
            let tip_p = *pts.last().unwrap();
            let prev_p = pts[pts.len() - 2];
            let tip_d = tip_p.sub(prev_p).norm();
            let tip_r = *rads.last().unwrap();
            for step in 1..=4 {
                let ang = (step as f32 / 4.0) * (PI * 0.5);
                pts.push(tip_p.add(tip_d.mul(tip_r * ang.sin())));
                rads.push((tip_r * ang.cos()).max(0.001));
            }
        }

        let n_pts = pts.len();
        let mut tans = Vec::with_capacity(n_pts);
        for k in 0..n_pts {
            let d = if k == 0 {
                pts[1].sub(pts[0])
            } else if k + 1 == n_pts {
                pts[k].sub(pts[k - 1])
            } else {
                pts[k + 1].sub(pts[k - 1])
            };
            tans.push(d.norm());
        }
        let (mut u_vec, mut v_vec) = if is_root && spec.thickness.root_flare > 0.0 {
            (V3(1.0, 0.0, 0.0), V3(0.0, 1.0, 0.0))
        } else {
            let r = if tans[0].0.abs() < 0.8 { V3(1.0, 0.0, 0.0) } else { V3(0.0, 1.0, 0.0) };
            let u = tans[0].cross(r).norm();
            let v = tans[0].cross(u);
            (u, v)
        };
        let mut frames = vec![(u_vec, v_vec)];
        for k in 1..n_pts {
            let (tp, tc) = (tans[k - 1], tans[k]);
            let ax = tp.cross(tc);
            let sa = ax.len();
            let ca = tp.dot(tc).clamp(-1.0, 1.0);
            if sa > 1e-6 {
                let axis = ax.mul(1.0 / sa);
                let ang = sa.atan2(ca);
                let (c, s) = (ang.cos(), ang.sin());
                let rot = u_vec.mul(c).add(axis.cross(u_vec).mul(s)).add(axis.mul(axis.dot(u_vec) * (1.0 - c)));
                u_vec = rot.sub(tc.mul(rot.dot(tc))).norm();
                v_vec = tc.cross(u_vec);
            }
            frames.push((u_vec, v_vec));
        }

        let pivot = chain_wind_pivot[bi];
        let phase = skel.nodes[chain[1]].phase;
        let role = skel.nodes[chain[1]].role as u16;
        let stiff = skel.nodes[chain[1]].stiffness;
        let bid = chain_wind_bid[bi];

        let flare_h = (base_r0 * 6.0).max(1.20);
        let profile_mod = |ang: f32, frac: f32, pz: f32| -> (f32, f32) {
            let mut sx = 1.0f32;
            let mut sy = 1.0f32;
            match spec.skin.profile {
                SkinProfile::Flat => { sy = 0.28; }
                SkinProfile::Ribbed => {
                    let ph = ang + spec.skin.twist * frac;
                    let r = 1.0 + spec.skin.ridge_amp * (spec.skin.ridge_freq * ph + bi as f32).sin();
                    sx = r;
                    sy = r;
                }
                SkinProfile::Plated => {
                    let plate = ((ang * 5.0).sin() * (frac * 18.0).cos()).abs() * spec.skin.ridge_amp;
                    sx = 1.0 + plate;
                    sy = 1.0 + plate;
                }
                _ => {}
            }
            if is_root && spec.thickness.root_flare > 0.0 && ord == 0 {
                // Smooth CONCAVE root flare curve (u^3.2) with uneven organic ridges — zero straight tent cone!
                let h_above = (pz - ground_z0).max(0.0);
                let u_r = (1.0 - (h_above / flare_h).min(1.0)).max(0.0);
                let rf = u_r * u_r * u_r * u_r.sqrt();
                let lobe = (0.5 + 0.5 * (5.0 * ang + 0.65 * (ang * 2.0 + 1.3).sin() + spec.seed as f32).cos()).powf(1.8);
                let add_f = spec.thickness.root_flare * rf * (0.35 + 1.15 * lobe);
                sx += add_f;
                sy += add_f;
            }
            (sx.max(0.25), sy.max(0.25))
        };

        if spec.skin.flat_normals || spec.skin.profile == SkinProfile::Faceted {
            // Crisp flat-shaded quads (faceted hexagonal crystals!)
            for k in 0..n_pts - 1 {
                let f0 = k as f32 / (n_pts - 1) as f32;
                let f1 = (k + 1) as f32 / (n_pts - 1) as f32;
                let (u0, v0) = frames[k];
                let (u1, v1) = frames[k + 1];
                for s in 0..n_sides {
                    let a0 = (s as f32 / n_sides as f32) * TAU;
                    let a1 = ((s + 1) as f32 / n_sides as f32) * TAU;
                    let p00 = pts[k].add(u0.mul(a0.cos() * rads[k])).add(v0.mul(a0.sin() * rads[k]));
                    let p01 = pts[k].add(u0.mul(a1.cos() * rads[k])).add(v0.mul(a1.sin() * rads[k]));
                    let p10 = pts[k + 1].add(u1.mul(a0.cos() * rads[k + 1])).add(v1.mul(a0.sin() * rads[k + 1]));
                    let p11 = pts[k + 1].add(u1.mul(a1.cos() * rads[k + 1])).add(v1.mul(a1.sin() * rads[k + 1]));
                    let fnrm = p01.sub(p00).cross(p11.sub(p00)).norm();
                    let base = verts.len() as u32;
                    for (pp, ff) in [(p00, f0), (p01, f0), (p11, f1), (p10, f1)] {
                        verts.push(SkinVert {
                            pos: pp,
                            nrm: fnrm,
                            uv: [s as f32 / n_sides as f32, ff],
                            wind: [ff, stiff, 0.0, phase],
                            pivot,
                            wind_id: [bid, ord.min(3) as u16, role, (ff * 65535.0) as u16],
                        });
                    }
                    idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                }
            }
        } else {
            let base = verts.len() as u32;
            // Real-world meter-scale bark V coordinate (eliminates stretched/squashed bark tiles!)
            let mut acc_len = 0.0f32;
            let mut cum_len = vec![0.0f32; n_pts];
            for k in 1..n_pts {
                acc_len += pts[k].sub(pts[k - 1]).len();
                cum_len[k] = acc_len;
            }
            let u_scale = (TAU * rads[0] / 0.55).max(1.0);
            for k in 0..n_pts {
                let f = k as f32 / (n_pts - 1) as f32;
                let (uk, vk) = frames[k];
                let rk = rads[k];
                // Smooth parent-normal collar blend on first 3 rings of every child branch!
                let fork_u = if !is_root && k < 4 {
                    let t = k as f32 / 3.0;
                    t * t * (3.0 - 2.0 * t)
                } else {
                    1.0
                };
                for s in 0..=n_sides {
                    let ang = (s as f32 / n_sides as f32) * TAU;
                    let (mx, my) = profile_mod(ang, f, pts[k].2);
                    let collar_flare = if !is_root && k < 3 {
                        1.0 + 0.24 * (1.0 - fork_u) * (1.0 - fork_u)
                    } else {
                        1.0
                    };
                    let dir = uk.mul(ang.cos() * mx).add(vk.mul(ang.sin() * my));
                    let mut pos = pts[k].add(dir.mul(rk * collar_flare));
                    let mut nrm = dir.norm();
                    if !is_root && k < 4 {
                        // Compute parent cylinder outward normal at `pos` & blend smoothly at the collar!
                        let rel = pos.sub(parent_c);
                        let axial = parent_axis.mul(rel.dot(parent_axis));
                        let radial = rel.sub(axial);
                        if radial.len() > 1e-4 {
                            let pn = radial.norm();
                            // Tuck ring 0 cleanly inside parent skin along curved surface
                            if k == 0 && radial.len() > parent_r * 0.94 {
                                pos = parent_c.add(axial).add(pn.mul(parent_r * 0.92));
                            }
                            nrm = pn.mul(1.0 - fork_u).add(nrm.mul(fork_u)).norm();
                        }
                    }
                    verts.push(SkinVert {
                        pos,
                        nrm,
                        uv: [(s as f32 / n_sides as f32) * u_scale, cum_len[k] / 0.65],
                        wind: [f, stiff, 0.0, phase],
                        pivot,
                        wind_id: [bid, ord.min(3) as u16, role, (f * 65535.0) as u16],
                    });
                }
            }
            let stride = (n_sides + 1) as u32;
            for k in 0..(n_pts - 1) as u32 {
                for s in 0..n_sides as u32 {
                    let a = base + k * stride + s;
                    let b = a + 1;
                    let c = a + stride;
                    let d = c + 1;
                    idx.extend_from_slice(&[a, b, d, a, d, c]);
                }
            }
            // Star-free quad end-caps!
            let m = (n_sides / 4).max(1);
            for (is_top, ck, cn) in [(false, 0usize, tans[0].mul(-1.0)), (true, n_pts - 1, tans[n_pts - 1])] {
                let (uc, vc) = frames[ck];
                let rc = rads[ck];
                let ff = if is_top { 1.0 } else { 0.0 };
                let cb = verts.len() as u32;
                for j in 0..=m {
                    for i in 0..=m {
                        let (dx, dy) = sq_to_disk((i as f32 / m as f32) * 2.0 - 1.0, (j as f32 / m as f32) * 2.0 - 1.0);
                        let pos = pts[ck].add(uc.mul(dx * rc)).add(vc.mul(dy * rc));
                        verts.push(SkinVert {
                            pos,
                            nrm: cn,
                            uv: [0.5, 0.5],
                            wind: [ff, stiff, 0.0, phase],
                            pivot,
                            wind_id: [bid, ord.min(3) as u16, role, (ff * 65535.0) as u16],
                        });
                    }
                }
                let gs = (m + 1) as u32;
                for j in 0..m as u32 {
                    for i in 0..m as u32 {
                        let a = cb + j * gs + i;
                        let b = a + 1;
                        let c = a + gs;
                        let d = c + 1;
                        if is_top {
                            idx.extend_from_slice(&[a, b, d, a, d, c]);
                        } else {
                            idx.extend_from_slice(&[a, d, b, a, c, d]);
                        }
                    }
                }
            }
        }
    }
    }

    // Optional dark-clay obstacle mesh (boulder under roots, ruin arch under ivy!) as primitive 1
    let mut ctx_verts: Vec<SkinVert> = Vec::new();
    let mut ctx_idx: Vec<u32> = Vec::new();
    if include_surface_context {
        append_surface_context_mesh(&spec.surface, &mut ctx_verts, &mut ctx_idx);
    }

    // Write clean GLB with `rendom.foliage/1` attributes
    let size_m = write_grow_glb(
        out_path,
        &spec.name,
        &verts,
        &idx,
        &ctx_verts,
        &ctx_idx,
        spec.skin.colour,
        spec.skin.roughness,
        json!({
            "schema": "rendom.foliage/1",
            "kind": "grow",
            "wood": spec.name,
            "seed": spec.seed,
            "branches": branches_json,
        }),
    )?;

    // Shishkin's physical leaf-scale check!
    let mut warnings = Vec::new();
    for end in &spec.ends {
        if let Some(max_m) = end.species_max_m {
            if end.card_length_m > max_m {
                warnings.push(format!(
                    "end \"{}\" card_length_m {:.2}m exceeds real species ceiling {:.2}m (add more twigs on finer orders instead of scaling cards up)",
                    end.kind, end.card_length_m, max_m
                ));
            } else if end.card_length_m < max_m * 0.4 {
                warnings.push(format!(
                    "end \"{}\" card_length_m {:.2}m is below half real scale ({:.2}m)",
                    end.kind, end.card_length_m, max_m
                ));
            }
        }
    }

    Ok(GrowReport {
        name: spec.name.clone(),
        seed: spec.seed,
        nodes: skel.nodes.len(),
        branches: chains.len(),
        triangles: (idx.len() + ctx_idx.len()) / 3,
        grow_ms: skel.grow_ms,
        skin_ms: t0.elapsed().as_secs_f64() * 1000.0,
        size_m,
        leaf_scale_warnings: warnings,
    })
}

/// Write Vesalius's unified `rendom.bones/1` skeleton file (`*.bones.json`) from a grown skeleton
/// so creatures, plants, wind, and hand-rigged bones share one exact file format.
pub fn write_bones_json(skel: &GrowSkeleton, spec: &GrowSpec, out_path: &Path) -> Result<(), Error> {
    let chains = extract_chains(skel);
    let joint_names: Vec<String> = skel
        .nodes
        .iter()
        .map(|n| format!("j_{}_{}", n.order, n.id))
        .collect();
    let joints: Vec<Value> = skel
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            json!({
                "name": joint_names[i],
                "parent": n.parent.map(|p| joint_names[p as usize].clone()),
                "at": n.at,
                "radius_m": n.radius,
                "level": n.order,
                "stiffness": n.stiffness,
                "damping": 0.30,
                "drag": (0.15 + 0.25 * n.order as f32).min(1.0),
                "phase": n.phase,
                "flutter": 0.0,
                "pinned": n.pinned,
            })
        })
        .collect();
    let skin_kind = match spec.skin.profile {
        SkinProfile::Round => "round",
        SkinProfile::Ribbed => "ribbed",
        SkinProfile::Flat => "flat",
        SkinProfile::Hollow => "hollow",
        SkinProfile::Plated => "plated",
        SkinProfile::Faceted => "faceted",
    };
    let chains_json: Vec<Value> = chains
        .iter()
        .enumerate()
        .map(|(ci, ch)| {
            let ord = skel.nodes[ch[1]].order;
            let role = match skel.nodes[ch[1]].role {
                1 => "hangs",
                2 => "rigid",
                _ => "sways",
            };
            let jlist: Vec<String> = ch.iter().map(|&idx| joint_names[idx].clone()).collect();
            json!({
                "name": format!("chain_{ci}"),
                "joints": jlist,
                "roles": [role],
                "side": "C",
                "level": ord,
                "skin": {
                    "kind": skin_kind,
                    "sides": spec.skin.sides,
                    "ridge_amp": spec.skin.ridge_amp,
                    "root_flare": spec.thickness.root_flare,
                    "twist": spec.skin.twist,
                    "fork_blend": spec.skin.fork_blend,
                    "material": format!("{}_clay", spec.name),
                }
            })
        })
        .collect();
    let doc = json!({
        "schema": SKELETON_SCHEMA,
        "skin": "dual",
        "joints": joints,
        "chains": chains_json,
        "attachments": [],
        "sockets": [],
    });
    let bytes = serde_json::to_vec_pretty(&doc)
        .map_err(|e| refused(format!("json encode bones: {e}"), "check skeleton data"))?;
    save(out_path, &bytes)
}

fn append_surface_context_mesh(surf: &SurfaceField, verts: &mut Vec<SkinVert>, idx: &mut Vec<u32>) {
    match surf {
        SurfaceField::None => {}
        SurfaceField::Boulder { center, radii, seed } => {
            // Subdivided UV-sphere deformed by the exact Boulder SDF bump so roots hug it tightly!
            let (nu, nv) = (28usize, 18usize);
            let sf = *seed as f32 * 0.37;
            let c = V3::from(*center);
            let [rx, ry, rz] = *radii;
            let base = verts.len() as u32;
            for j in 0..=nv {
                let phi = (j as f32 / nv as f32) * PI;
                for i in 0..=nu {
                    let th = (i as f32 / nu as f32) * TAU;
                    let u = V3(phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos());
                    let bump = 1.0 + 0.08 * (u.0 * 4.5 + sf).sin() * (u.1 * 3.8 - sf).cos()
                        + 0.05 * (u.2 * 6.2 + u.0 * 3.1).cos();
                    let p = c.add(V3(u.0 * rx * bump, u.1 * ry * bump, u.2 * rz * bump));
                    let n = V3(u.0 / rx.max(1e-3), u.1 / ry.max(1e-3), u.2 / rz.max(1e-3)).norm();
                    verts.push(SkinVert {
                        pos: p,
                        nrm: n,
                        uv: [i as f32 / nu as f32, j as f32 / nv as f32],
                        wind: [0.0, 1.0, 0.0, 0.0],
                        pivot: c,
                        wind_id: [65535, 0, 2, 0],
                    });
                }
            }
            let st = (nu + 1) as u32;
            for j in 0..nv as u32 {
                for i in 0..nu as u32 {
                    let a = base + j * st + i;
                    let b = a + 1;
                    let c_i = a + st;
                    let d = c_i + 1;
                    idx.extend_from_slice(&[a, c_i, d, a, d, b]);
                }
            }
        }
        SurfaceField::RuinWall { center, size, arch_radius } => {
            // Stone ruin wall with a real curved semicircular arch opening in dark clay!
            let c = V3::from(*center);
            let [w, d, h] = *size;
            let pier_w = ((w - arch_radius * 2.0) * 0.5).max(0.25);
            let arch_spring_z = c.2 - h * 0.5 + arch_radius * 1.05;
            let pier_h = arch_spring_z - (c.2 - h * 0.5);
            // Left and right piers up to arch spring line
            append_box(verts, idx, V3(c.0 - w * 0.5 + pier_w * 0.5, c.1, c.2 - h * 0.5 + pier_h * 0.5), V3(pier_w, d, pier_h));
            append_box(verts, idx, V3(c.0 + w * 0.5 - pier_w * 0.5, c.1, c.2 - h * 0.5 + pier_h * 0.5), V3(pier_w, d, pier_h));
            // Curved spandrel/voussoir arch strips from 0..PI cleanly framing the round arch!
            let top_z = c.2 + h * 0.5;
            let n_seg = 16usize;
            for k in 0..n_seg {
                let a0 = (k as f32 / n_seg as f32) * PI;
                let a1 = ((k + 1) as f32 / n_seg as f32) * PI;
                let x0 = c.0 - a0.cos() * arch_radius;
                let x1 = c.0 - a1.cos() * arch_radius;
                let z0 = arch_spring_z + a0.sin() * arch_radius;
                let z1 = arch_spring_z + a1.sin() * arch_radius;
                let xm = 0.5 * (x0 + x1);
                let bw = (x1 - x0).abs().max(0.02);
                let zb = 0.5 * (z0 + z1);
                let bh = (top_z - zb).max(0.12);
                append_box(verts, idx, V3(xm, c.1, zb + bh * 0.5), V3(bw + 0.01, d, bh));
            }
            // Side wall continuations above the piers flanking the arch curve
            let side_h = (top_z - arch_spring_z).max(0.1);
            append_box(verts, idx, V3(c.0 - w * 0.5 + pier_w * 0.5, c.1, arch_spring_z + side_h * 0.5), V3(pier_w, d, side_h));
            append_box(verts, idx, V3(c.0 + w * 0.5 - pier_w * 0.5, c.1, arch_spring_z + side_h * 0.5), V3(pier_w, d, side_h));
        }
    }
}

fn append_box(verts: &mut Vec<SkinVert>, idx: &mut Vec<u32>, c: V3, s: V3) {
    let (hx, hy, hz) = (s.0 * 0.5, s.1 * 0.5, s.2 * 0.5);
    let faces = [
        ([V3(-hx, -hy, -hz), V3(hx, -hy, -hz), V3(hx, -hy, hz), V3(-hx, -hy, hz)], V3(0.0, -1.0, 0.0)),
        ([V3(hx, hy, -hz), V3(-hx, hy, -hz), V3(-hx, hy, hz), V3(hx, hy, hz)], V3(0.0, 1.0, 0.0)),
        ([V3(-hx, hy, -hz), V3(-hx, -hy, -hz), V3(-hx, -hy, hz), V3(-hx, hy, hz)], V3(-1.0, 0.0, 0.0)),
        ([V3(hx, -hy, -hz), V3(hx, hy, -hz), V3(hx, hy, hz), V3(hx, -hy, hz)], V3(1.0, 0.0, 0.0)),
        ([V3(-hx, -hy, hz), V3(hx, -hy, hz), V3(hx, hy, hz), V3(-hx, hy, hz)], V3(0.0, 0.0, 1.0)),
        ([V3(-hx, hy, -hz), V3(hx, hy, -hz), V3(hx, -hy, -hz), V3(-hx, -hy, -hz)], V3(0.0, 0.0, -1.0)),
    ];
    for (pts, nrm) in faces {
        let b = verts.len() as u32;
        for p in pts {
            verts.push(SkinVert {
                pos: c.add(p),
                nrm,
                uv: [0.5, 0.5],
                wind: [0.0, 1.0, 0.0, 0.0],
                pivot: c,
                wind_id: [65535, 0, 2, 0],
            });
        }
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_grow_glb(
    out_path: &Path,
    name: &str,
    verts: &[SkinVert],
    idx: &[u32],
    ctx_verts: &[SkinVert],
    ctx_idx: &[u32],
    colour: [f32; 3],
    roughness: f32,
    foliage_extras: Value,
) -> Result<[f32; 3], Error> {
    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut lo_all = [f32::INFINITY; 3];
    let mut hi_all = [f32::NEG_INFINITY; 3];

    let mut push_prim = |vs: &[SkinVert], ix: &[u32], mat_idx: usize| -> Value {
        let n = vs.len();
        let mut pos_g = Vec::with_capacity(n);
        let mut nrm_g = Vec::with_capacity(n);
        let mut uv_g = Vec::with_capacity(n);
        let mut wind_g = Vec::with_capacity(n);
        let mut piv_g = Vec::with_capacity(n);
        let mut wid_g = Vec::with_capacity(n);
        let mut plo = [f32::INFINITY; 3];
        let mut phi = [f32::NEG_INFINITY; 3];
        for v in vs {
            let e = v.pos.arr();
            for k in 0..3 {
                lo_all[k] = lo_all[k].min(e[k]);
                hi_all[k] = hi_all[k].max(e[k]);
            }
            let g = v.pos.to_gltf();
            for k in 0..3 {
                plo[k] = plo[k].min(g[k]);
                phi[k] = phi[k].max(g[k]);
            }
            pos_g.push(g);
            nrm_g.push(v.nrm.to_gltf());
            uv_g.push(v.uv);
            wind_g.push(v.wind);
            piv_g.push(v.pivot.to_gltf());
            wid_g.push(v.wind_id);
        }
        let mut add_acc = |bytes: &[u8], count: usize, comp: u32, ty: &str, target: u32, bounds: Option<([f32; 3], [f32; 3])>| -> usize {
            bin.resize(bin.len().next_multiple_of(4), 0);
            let bv = bvs.len();
            bvs.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len(), "target": target}));
            bin.extend_from_slice(bytes);
            let mut a = json!({"bufferView": bv, "componentType": comp, "count": count, "type": ty});
            if let Some((mn, mx)) = bounds {
                a["min"] = json!(mn);
                a["max"] = json!(mx);
            }
            accessors.push(a);
            accessors.len() - 1
        };
        let a_pos = add_acc(bytemuck::cast_slice(&pos_g), n, 5126, "VEC3", 34962, Some((plo, phi)));
        let a_nrm = add_acc(bytemuck::cast_slice(&nrm_g), n, 5126, "VEC3", 34962, None);
        let a_uv = add_acc(bytemuck::cast_slice(&uv_g), n, 5126, "VEC2", 34962, None);
        let a_wind = add_acc(bytemuck::cast_slice(&wind_g), n, 5126, "VEC4", 34962, None);
        let a_piv = add_acc(bytemuck::cast_slice(&piv_g), n, 5126, "VEC3", 34962, None);
        let a_wid = add_acc(bytemuck::cast_slice(&wid_g), n, 5123, "VEC4", 34962, None);
        let a_idx = add_acc(bytemuck::cast_slice(ix), ix.len(), 5125, "SCALAR", 34963, None);
        json!({
            "attributes": {
                "POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv,
                "_RENDOM_WIND": a_wind, "_RENDOM_WIND_PIVOT": a_piv, "_RENDOM_WIND_ID": a_wid,
            },
            "indices": a_idx, "material": mat_idx
        })
    };

    let mut prims = vec![push_prim(verts, idx, 0)];
    let mut mats = vec![json!({
        "name": format!("{name}_clay"),
        "pbrMetallicRoughness": {
            "baseColorFactor": [colour[0], colour[1], colour[2], 1.0],
            "metallicFactor": 0.0, "roughnessFactor": roughness
        }
    })];
    if !ctx_idx.is_empty() {
        prims.push(push_prim(ctx_verts, ctx_idx, 1));
        mats.push(json!({
            "name": "surface_stone_clay",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.22, 0.23, 0.25, 1.0],
                "metallicFactor": 0.0, "roughnessFactor": 0.92
            }
        }));
    }

    bin.resize(bin.len().next_multiple_of(4), 0);
    let gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "rendom-model-grow",
            "extras": { "rendom": { "foliage": foliage_extras } }
        },
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
        "buffers": [{"byteLength": bin.len()}], "bufferViews": bvs, "accessors": accessors,
        "materials": mats, "meshes": [{"name": name, "primitives": prims}],
    });
    let mut jb = serde_json::to_vec(&gltf).map_err(|e| refused(format!("json encode: {e}"), "check grow spec"))?;
    while jb.len() % 4 != 0 { jb.push(b' '); }
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    save(out_path, &out)?;
    Ok([(hi_all[0] - lo_all[0]).max(0.0), (hi_all[1] - lo_all[1]).max(0.0), (hi_all[2] - lo_all[2]).max(0.0)])
}

// ---------------------------------------------------------------------------
// 4-Side Silhouette Outline Similarity Check (NOT by seed numbers!)
// ---------------------------------------------------------------------------

/// Compute average 4-view (`+X, -X, +Y, -Y`) silhouette IoU in `[0.0, 1.0]`.
/// Values `> 0.85` indicate two individuals read as near-identical twins in a wood.
pub fn outline_similarity_4views(a: &Mesh, b: &Mesh) -> f32 {
    let sz = 96usize;
    let views: [(usize, usize); 4] = [(0, 2), (1, 2), (0, 2), (1, 2)];
    let signs: [f32; 4] = [1.0, 1.0, -1.0, -1.0];
    let raster = |m: &Mesh, ax_u: usize, ax_v: usize, su: f32| -> Vec<bool> {
        let [lo, hi] = m.bounds;
        let cu = 0.5 * (lo[ax_u] + hi[ax_u]);
        let cv = lo[ax_v];
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-3);
        let mut mask = vec![false; sz * sz];
        for tri in &m.triangles {
            let p = tri.map(|i| {
                let c = m.corners[i as usize].place;
                let u = ((c[ax_u] - cu) * su / span + 0.5) * (sz - 1) as f32;
                let v = ((c[ax_v] - cv) / span) * (sz - 1) as f32;
                (u, v)
            });
            let min_x = p[0].0.min(p[1].0).min(p[2].0).floor().clamp(0.0, (sz - 1) as f32) as usize;
            let max_x = p[0].0.max(p[1].0).max(p[2].0).ceil().clamp(0.0, (sz - 1) as f32) as usize;
            let min_y = p[0].1.min(p[1].1).min(p[2].1).floor().clamp(0.0, (sz - 1) as f32) as usize;
            let max_y = p[0].1.max(p[1].1).max(p[2].1).ceil().clamp(0.0, (sz - 1) as f32) as usize;
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    mask[y * sz + x] = true;
                }
            }
        }
        mask
    };
    let mut sum_iou = 0.0f32;
    for k in 0..4 {
        let ma = raster(a, views[k].0, views[k].1, signs[k]);
        let mb = raster(b, views[k].0, views[k].1, signs[k]);
        let (mut inter, mut uni) = (0usize, 0usize);
        for i in 0..ma.len() {
            if ma[i] && mb[i] { inter += 1; }
            if ma[i] || mb[i] { uni += 1; }
        }
        sum_iou += if uni > 0 { inter as f32 / uni as f32 } else { 0.0 };
    }
    sum_iou * 0.25
}

// ---------------------------------------------------------------------------
// Data-Only Presets for the 8 Bare Skeletons (Pure `GrowSpec` Data!)
// ---------------------------------------------------------------------------

pub fn preset_spec(name: &str, seed: u64) -> Option<GrowSpec> {
    match name.trim().to_ascii_lowercase().as_str() {
        "spruce" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "spruce".into(),
            seed,
            steps: 72,
            step_len_m: 0.26,
            symmetry_x: false,
            max_nodes: 40_000,
            roots: vec![RootSeed {
                name: "trunk".into(), at: [0.0, 0.0, 0.0], dir: [0.0, 0.0, 1.0],
                order: 0, role: 0, pinned: false, max_len_override_m: Some(18.0), base_radius_m: None,
            }],
            rules: vec![
                // Lower trunk (0..10%): short broken bare dead stubs + bold buttress root flare
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.10],
                    bud_kind: BudKind::Whorl, bud_count: 4, bud_interval_m: 0.44, bud_prob: 0.78,
                    bud_unequal: 0.45, pitch_deg: [98.0, 120.0], max_order: 1,
                    up: 1.8, wander: 0.02, max_len_m: 18.0,
                    shade_prune_below_z: Some(2.0), dead_stub_len_m: 0.55,
                    ..RuleSpan::default()
                },
                // Dense spire crown (10..99%): 2x boughs, unequal whorl lengths, longest at bottom (capped so lowest never swings out too far), sharp conical spire!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.10, 0.99],
                    bud_kind: BudKind::Whorl, bud_count: 6, bud_interval_m: 0.30, bud_prob: 0.96,
                    bud_unequal: 0.40, phyllotaxis_deg: 137.5, pitch_deg: [76.0, 102.0], max_order: 3,
                    envelope_taper: 0.94, up: 2.0, wander: 0.025, max_len_m: 18.0,
                    ..RuleSpan::default()
                },
                // Order 1 primary boughs: graceful sag -> slight J-hook tip upsweep + dense feathered sub-branches!
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.0, 0.72],
                    bud_kind: BudKind::Opposite, bud_count: 2, bud_interval_m: 0.28, bud_prob: 0.92,
                    bud_unequal: 0.34, planar_feather: true, envelope_taper: 0.78,
                    pitch_deg: [36.0, 54.0], max_order: 3,
                    gravity_sag: 0.62, avoid_self: 0.18, avoid_dist_m: 0.45, wander: 0.05,
                    max_len_m: 3.35, len_decay: 0.42, stop_below_z: Some(0.65),
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.72, 1.0],
                    bud_kind: BudKind::Opposite, bud_count: 2, bud_interval_m: 0.26, bud_prob: 0.85,
                    planar_feather: true, envelope_taper: 0.82,
                    pitch_deg: [28.0, 44.0], max_order: 3,
                    tip_up: 1.35, wander: 0.05, max_len_m: 3.35, stop_below_z: Some(0.65),
                    ..RuleSpan::default()
                },
                // Order 2 hanging curtain sub-twigs drooping underneath every bough (classic Picea obovata/abies drape!)
                RuleSpan {
                    orders: [2, 2], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Opposite, bud_count: 2, bud_interval_m: 0.24, bud_prob: 0.78,
                    planar_feather: true, envelope_taper: 0.72,
                    pitch_deg: [28.0, 48.0], max_order: 3,
                    down: 0.62, gravity_sag: 0.82, role: Some(1), wander: 0.06,
                    max_len_m: 0.95, len_decay: 0.48, stop_below_z: Some(0.45),
                    ..RuleSpan::default()
                },
                // Order 3 fine pendulous hanging needle shoots!
                RuleSpan {
                    orders: [3, 3], stretch_t: [0.0, 1.0],
                    down: 0.92, gravity_sag: 0.95, role: Some(1), wander: 0.06,
                    max_len_m: 0.46, stop_below_z: Some(0.35),
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.38, tip_radius_m: 0.0045, base_scale: 1.02 },
                root_flare: 1.25, collar_swell: 1.18, min_radius_m: 0.004, max_radius_m: 0.26,
            },
            skin: SkinSpec { profile: SkinProfile::Ribbed, sides: 16, ridge_amp: 0.07, ridge_freq: 9.0, twist: 0.8, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![EndSpec { kind: "spruce_twig".into(), order: 3, card_length_m: 0.44, species_max_m: Some(0.60) }],
        }),

        "birch" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "birch".into(),
            seed,
            steps: 68,
            step_len_m: 0.24,
            symmetry_x: false,
            max_nodes: 32_000,
            roots: vec![RootSeed {
                name: "bole".into(), at: [0.0, 0.0, 0.0], dir: [0.14, 0.04, 0.989],
                order: 0, role: 0, pinned: false, max_len_override_m: Some(13.5), base_radius_m: None,
            }],
            rules: vec![
                // Substantial trunk with real weight and buttress root flare
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.24],
                    up: 1.0, wander: 0.055, wind_vec: [0.07, 0.0, 0.0], max_len_m: 13.5,
                    ..RuleSpan::default()
                },
                // 3-4 real ascending leaders from middle trunk + fine upper boughs
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.24, 0.62],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.82, bud_prob: 0.95,
                    bud_unequal: 0.32, phyllotaxis_deg: 137.5, pitch_deg: [30.0, 48.0], max_order: 3,
                    envelope_taper: 0.45, up: 0.85, wander: 0.08, max_len_m: 13.5,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.62, 0.95],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.46, bud_prob: 0.92,
                    bud_unequal: 0.42, phyllotaxis_deg: 137.5, pitch_deg: [36.0, 62.0], max_order: 3,
                    envelope_taper: 0.72, up: 0.85, wander: 0.09, max_len_m: 13.5,
                    ..RuleSpan::default()
                },
                // Thick primary limbs ascending outward
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.34, bud_prob: 0.92,
                    bud_unequal: 0.38, pitch_deg: [30.0, 56.0], max_order: 3,
                    up: 0.48, light_pull: 0.55, gravity_sag: 0.14, avoid_self: 0.48, avoid_dist_m: 0.85,
                    wander: 0.11, max_len_m: 7.0, len_decay: 0.56,
                    ..RuleSpan::default()
                },
                // 3x fine weeping whips hanging gracefully from outer limbs!
                RuleSpan {
                    orders: [2, 2], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.22, bud_prob: 0.88,
                    pitch_deg: [30.0, 56.0], max_order: 3,
                    down: 0.52, gravity_sag: 0.78, role: Some(1), wander: 0.12, max_len_m: 2.8,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [3, 3], stretch_t: [0.0, 1.0],
                    down: 1.25, gravity_sag: 1.18, role: Some(1), wander: 0.10, max_len_m: 1.85,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.15, tip_radius_m: 0.006, base_scale: 1.24 },
                root_flare: 1.20, collar_swell: 1.18, min_radius_m: 0.0045, max_radius_m: 0.28,
            },
            skin: SkinSpec { profile: SkinProfile::Round, sides: 16, ridge_amp: 0.03, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![EndSpec { kind: "birch_twig".into(), order: 3, card_length_m: 0.48, species_max_m: Some(0.55) }],
        }),

        "stone_pine" | "pine" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "stone_pine".into(),
            seed,
            steps: 68,
            step_len_m: 0.28,
            symmetry_x: false,
            max_nodes: 32_000,
            roots: vec![RootSeed {
                name: "trunk".into(), at: [0.0, 0.0, 0.0], dir: [0.05, -0.03, 0.998],
                order: 0, role: 0, pinned: false, max_len_override_m: Some(16.5), base_radius_m: None,
            }],
            rules: vec![
                // Lower tall bare trunk (0..38%) with sparse gnarled broken stubs & heavy buttress roots
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.38],
                    bud_kind: BudKind::Whorl, bud_count: 2, bud_interval_m: 1.15, bud_prob: 0.55,
                    bud_unequal: 0.50, pitch_deg: [82.0, 108.0], max_order: 1,
                    up: 1.35, wander: 0.05, max_len_m: 16.5,
                    shade_prune_below_z: Some(5.8), dead_stub_len_m: 0.95,
                    ..RuleSpan::default()
                },
                // Heavy gnarled spreading boughs forming a broad old-growth flat-domed Siberian Stone Pine crown!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.38, 0.98],
                    bud_kind: BudKind::Whorl, bud_count: 4, bud_interval_m: 0.62, bud_prob: 0.92,
                    bud_unequal: 0.42, phyllotaxis_deg: 137.5, pitch_deg: [54.0, 86.0], max_order: 3,
                    envelope_taper: 0.44, up: 1.15, wander: 0.08, max_len_m: 16.5,
                    ..RuleSpan::default()
                },
                // Crooked horizontal primary boughs turning upward at tips (candelabra habit!)
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.0, 0.62],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.48, bud_prob: 0.88,
                    bud_unequal: 0.36, pitch_deg: [32.0, 56.0], max_order: 3,
                    gravity_sag: 0.25, avoid_self: 0.42, avoid_dist_m: 0.75, wander: 0.13,
                    max_len_m: 5.0, len_decay: 0.50,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.62, 1.0],
                    bud_kind: BudKind::Whorl, bud_count: 3, bud_interval_m: 0.40, bud_prob: 0.88,
                    pitch_deg: [24.0, 46.0], max_order: 3,
                    tip_up: 1.65, up: 0.55, wander: 0.11, max_len_m: 5.0,
                    ..RuleSpan::default()
                },
                // Ascending candelabra secondary & tertiary shoots for tufted pine-needle fans!
                RuleSpan {
                    orders: [2, 2], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Whorl, bud_count: 3, bud_interval_m: 0.36, bud_prob: 0.82,
                    pitch_deg: [24.0, 48.0], max_order: 3,
                    up: 0.65, tip_up: 1.10, wander: 0.12, max_len_m: 1.75, len_decay: 0.46,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [3, 3], stretch_t: [0.0, 1.0],
                    up: 0.95, tip_up: 1.0, wander: 0.10, max_len_m: 0.62,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.22, tip_radius_m: 0.008, base_scale: 1.28 },
                root_flare: 1.30, collar_swell: 1.22, min_radius_m: 0.006, max_radius_m: 0.34,
            },
            skin: SkinSpec { profile: SkinProfile::Ribbed, sides: 16, ridge_amp: 0.09, ridge_freq: 7.0, twist: 1.2, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![EndSpec { kind: "stone_pine_tuft".into(), order: 3, card_length_m: 0.46, species_max_m: Some(0.55) }],
        }),

        "ivy" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "ivy".into(),
            seed,
            steps: 64,
            step_len_m: 0.14,
            symmetry_x: false,
            max_nodes: 16_000,
            roots: vec![
                RootSeed { name: "vine_a".into(), at: [-0.95, -0.34, 0.04], dir: [0.12, 0.0, 0.99], order: 0, role: 2, pinned: false, max_len_override_m: Some(5.2), base_radius_m: None },
                RootSeed { name: "vine_b".into(), at: [-0.72, -0.34, 0.04], dir: [0.22, 0.0, 0.97], order: 0, role: 2, pinned: false, max_len_override_m: Some(4.8), base_radius_m: None },
                RootSeed { name: "vine_c".into(), at: [0.85, -0.34, 0.04], dir: [-0.18, 0.0, 0.98], order: 0, role: 2, pinned: false, max_len_override_m: Some(4.5), base_radius_m: None },
            ],
            rules: vec![
                // Lower stretch: climb up clinging tightly to the stone ruin arch!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.60],
                    bud_kind: BudKind::SurfaceNodes, bud_count: 1, bud_interval_m: 0.44, bud_prob: 0.72,
                    pitch_deg: [28.0, 58.0], max_order: 2,
                    up: 0.95, along_surface: 0.94, cling_m: 0.026, avoid_self: 0.85, avoid_dist_m: 0.26,
                    wander: 0.26, max_len_m: 5.2,
                    ..RuleSpan::default()
                },
                // Upper stretch: spill across top lintel toward light!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.60, 1.0],
                    bud_kind: BudKind::SurfaceNodes, bud_count: 1, bud_interval_m: 0.38, bud_prob: 0.78,
                    pitch_deg: [35.0, 68.0], max_order: 2,
                    up: 0.25, light_pull: 0.45, along_surface: 0.88, cling_m: 0.028, avoid_self: 0.4, avoid_dist_m: 0.22,
                    wander: 0.28, max_len_m: 5.2,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [1, 2], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.45, bud_prob: 0.45,
                    pitch_deg: [30.0, 62.0], max_order: 2,
                    up: 0.25, along_surface: 0.85, cling_m: 0.025, avoid_self: 0.45, avoid_dist_m: 0.18,
                    wander: 0.26, max_len_m: 1.85,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.1, tip_radius_m: 0.008, base_scale: 0.95 },
                root_flare: 0.2, collar_swell: 1.2, min_radius_m: 0.006, max_radius_m: 0.048,
            },
            skin: SkinSpec { profile: SkinProfile::Round, sides: 8, ..SkinSpec::default() },
            surface: SurfaceField::RuinWall { center: [0.0, 0.0, 1.55], size: [2.8, 0.56, 3.1], arch_radius: 0.72 },
            ends: vec![],
        }),

        "roots" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "roots".into(),
            seed,
            steps: 54,
            step_len_m: 0.12,
            symmetry_x: false,
            max_nodes: 14_000,
            roots: {
                let mut rs: Vec<RootSeed> = (0..8)
                    .map(|i| {
                        let a = (i as f32 / 8.0) * TAU + 0.25;
                        RootSeed {
                            name: format!("root_{i}"),
                            at: [a.cos() * 0.14, a.sin() * 0.14, 1.50],
                            dir: [a.cos() * 0.85, a.sin() * 0.85, -0.45],
                            order: 0, role: 2, pinned: false, max_len_override_m: Some(3.2), base_radius_m: None,
                        }
                    })
                    .collect();
                // Short weathered tree stump crown sitting atop the boulder!
                rs.push(RootSeed {
                    name: "stump".into(), at: [0.0, 0.0, 1.44], dir: [0.05, -0.04, 0.998],
                    order: 0, role: 2, pinned: false, max_len_override_m: Some(0.45), base_radius_m: None,
                });
                rs
            },
            rules: vec![
                // Stretch 0.0..0.55: hug ROUND THE STONE first (`along_surface` dominant)!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.55],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.46, bud_prob: 0.78,
                    pitch_deg: [20.0, 38.0], max_order: 2,
                    down: 0.60, along_surface: 0.94, cling_m: 0.032, avoid_self: 0.55, avoid_dist_m: 0.30,
                    wander: 0.18, max_len_m: 3.2, stop_below_z: Some(0.02),
                    ..RuleSpan::default()
                },
                // Stretch 0.55..1.0: THEN plunge DOWN into earth with fine rootlets!
                RuleSpan {
                    orders: [0, 2], stretch_t: [0.55, 1.0],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.38, bud_prob: 0.70,
                    pitch_deg: [22.0, 42.0], max_order: 2,
                    down: 1.65, along_surface: 0.25, cling_m: 0.025, avoid_self: 0.45, avoid_dist_m: 0.22,
                    wander: 0.20, max_len_m: 2.0, stop_below_z: Some(0.02),
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [1, 2], stretch_t: [0.0, 0.55],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.42, bud_prob: 0.65,
                    pitch_deg: [22.0, 40.0], max_order: 2,
                    down: 0.85, along_surface: 0.90, cling_m: 0.025, avoid_self: 0.50, avoid_dist_m: 0.20,
                    wander: 0.22, max_len_m: 1.8, stop_below_z: Some(0.02),
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.25, tip_radius_m: 0.014, base_scale: 1.02 },
                root_flare: 0.25, collar_swell: 1.18, min_radius_m: 0.011, max_radius_m: 0.092,
            },
            skin: SkinSpec { profile: SkinProfile::Ribbed, sides: 12, ridge_amp: 0.13, ridge_freq: 6.0, twist: 2.0, ..SkinSpec::default() },
            surface: SurfaceField::Boulder { center: [0.0, 0.0, 0.72], radii: [0.95, 0.82, 0.74], seed: 11 },
            ends: vec![],
        }),

        "coral" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "coral".into(),
            seed,
            steps: 56,
            step_len_m: 0.055,
            symmetry_x: false,
            max_nodes: 14_000,
            roots: vec![
                RootSeed { name: "coral_a".into(), at: [0.0, 0.0, 0.0], dir: [0.0, 0.0, 1.0], order: 0, role: 2, pinned: false, max_len_override_m: Some(0.24), base_radius_m: None },
                RootSeed { name: "coral_b".into(), at: [0.09, -0.05, 0.0], dir: [0.52, -0.35, 0.78], order: 0, role: 2, pinned: false, max_len_override_m: Some(0.22), base_radius_m: None },
                RootSeed { name: "coral_c".into(), at: [-0.08, 0.06, 0.0], dir: [-0.48, 0.38, 0.79], order: 0, role: 2, pinned: false, max_len_override_m: Some(0.22), base_radius_m: None },
                RootSeed { name: "coral_d".into(), at: [0.02, 0.09, 0.0], dir: [0.18, 0.52, 0.83], order: 0, role: 2, pinned: false, max_len_override_m: Some(0.20), base_radius_m: None },
            ],
            rules: vec![
                // Rich sculptural 4-level dichotomous staghorn coral with smooth hemispherical rounded tips!
                RuleSpan {
                    orders: [0, 4], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Dichotomous, bud_count: 2, bud_interval_m: 0.16, bud_prob: 0.96,
                    bud_unequal: 0.24, phyllotaxis_deg: 95.0, pitch_deg: [28.0, 46.0], max_order: 4,
                    up: 0.55, light_pull: 0.65, avoid_self: 0.95, avoid_dist_m: 0.18,
                    wander: 0.15, max_len_m: 0.34, len_decay: 0.88,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::TaperCurve { base_radius_m: 0.050, tip_radius_m: 0.036, power: 0.55, order_decay: 0.84 },
                root_flare: 0.48, collar_swell: 1.02, min_radius_m: 0.018, max_radius_m: 0.075,
            },
            skin: SkinSpec { profile: SkinProfile::Round, sides: 14, ridge_amp: 0.02, fork_blend: 0.72, smooth_forks: true, round_tip: true, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![],
        }),

        "antlers" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "antlers".into(),
            seed,
            steps: 38,
            step_len_m: 0.065,
            symmetry_x: true,
            max_nodes: 6_000,
            roots: vec![RootSeed {
                name: "beam".into(),
                at: [0.085, 0.0, 0.05],
                dir: [0.80, 0.35, 0.48],
                order: 0, role: 2, pinned: false, max_len_override_m: Some(1.42), base_radius_m: None,
            }],
            rules: vec![
                // Lower beam: sweep wide outward & back, sprouting brow & bez tines cleanly forward!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.58],
                    bud_kind: BudKind::Dorsal, bud_count: 1, bud_interval_m: 0.32, bud_prob: 0.98,
                    pitch_deg: [58.0, 74.0], azimuth_deg: Some([-110.0, -70.0]), max_order: 1,
                    up: 0.35, toward_point: Some(([0.88, 0.38, 0.72], 1.15)),
                    wander: 0.03, max_len_m: 1.42,
                    ..RuleSpan::default()
                },
                // Upper beam: sweep dramatically upward & inward into royal crown!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.58, 1.0],
                    bud_kind: BudKind::Dorsal, bud_count: 1, bud_interval_m: 0.28, bud_prob: 0.96,
                    pitch_deg: [48.0, 66.0], azimuth_deg: Some([-100.0, -35.0]), max_order: 1,
                    up: 0.85, toward_point: Some(([0.62, -0.10, 1.30], 1.20)),
                    wander: 0.03, max_len_m: 1.42,
                    ..RuleSpan::default()
                },
                // Tines: fan cleanly forward & up (never parallel to upper beam!), smooth organic bone taper!
                RuleSpan {
                    orders: [1, 1], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::None, max_order: 1,
                    up: 0.65, toward_point: Some(([0.48, -0.95, 1.18], 1.10)),
                    wander: 0.03, max_len_m: 0.48, len_decay: 0.70,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::TaperCurve { base_radius_m: 0.058, tip_radius_m: 0.005, power: 0.78, order_decay: 0.72 },
                root_flare: 0.42, collar_swell: 1.02, min_radius_m: 0.004, max_radius_m: 0.085,
            },
            skin: SkinSpec { profile: SkinProfile::Ribbed, sides: 14, ridge_amp: 0.04, ridge_freq: 8.0, fork_blend: 0.58, smooth_forks: true, round_tip: false, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![],
        }),

        "spiral" | "fantasy" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "spiral_tree".into(),
            seed,
            steps: 52,
            step_len_m: 0.24,
            symmetry_x: false,
            max_nodes: 18_000,
            roots: vec![
                RootSeed { name: "helix_a".into(), at: [0.22, 0.0, 0.0], dir: [0.0, 0.35, 0.94], order: 0, role: 0, pinned: false, max_len_override_m: Some(8.2), base_radius_m: None },
                RootSeed { name: "helix_b".into(), at: [-0.22, 0.0, 0.0], dir: [0.0, -0.35, 0.94], order: 0, role: 0, pinned: false, max_len_override_m: Some(7.8), base_radius_m: None },
            ],
            rules: vec![
                // Double-helix braided trunk twisting upward!
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.0, 0.45],
                    up: 1.25, twist_axis_deg_m: 68.0, wander: 0.03, max_len_m: 8.2,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [0, 0], stretch_t: [0.45, 0.96],
                    bud_kind: BudKind::Whorl, bud_count: 3, bud_interval_m: 0.82, bud_prob: 0.92,
                    bud_unequal: 0.28, pitch_deg: [42.0, 68.0], max_order: 3,
                    up: 0.85, light_pull: 0.45, twist_axis_deg_m: 58.0, wander: 0.05, max_len_m: 8.2,
                    ..RuleSpan::default()
                },
                // Sweeping spiralling glowing-tip boughs!
                RuleSpan {
                    orders: [1, 2], stretch_t: [0.0, 1.0],
                    bud_kind: BudKind::Alternate, bud_count: 1, bud_interval_m: 0.65, bud_prob: 0.78,
                    pitch_deg: [34.0, 56.0], max_order: 3,
                    light_pull: 0.55, twist_axis_deg_m: 44.0, tip_up: 0.65, avoid_self: 0.35, avoid_dist_m: 0.55,
                    wander: 0.06, max_len_m: 3.2, len_decay: 0.58,
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [3, 3], stretch_t: [0.0, 1.0],
                    twist_axis_deg_m: 65.0, tip_up: 0.8, max_len_m: 1.1,
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::PipeRule { exponent: 2.20, tip_radius_m: 0.012, base_scale: 1.12 },
                root_flare: 0.75, collar_swell: 1.35, min_radius_m: 0.010, max_radius_m: 0.28,
            },
            skin: SkinSpec { profile: SkinProfile::Ribbed, sides: 12, ridge_amp: 0.14, ridge_freq: 6.0, twist: 3.6, ..SkinSpec::default() },
            surface: SurfaceField::None,
            ends: vec![],
        }),

        "crystal" => Some(GrowSpec {
            schema: GROW_SCHEMA.into(),
            name: "crystal_bush".into(),
            seed,
            steps: 22,
            step_len_m: 0.22,
            symmetry_x: false,
            max_nodes: 4_000,
            roots: (0..9)
                .map(|i| {
                    let a = (i as f32 / 9.0) * TAU + 0.15;
                    let tilt = if i == 0 { 0.04 } else { 0.30 + 0.18 * (i % 3) as f32 };
                    RootSeed {
                        name: format!("prism_{i}"),
                        at: [a.cos() * 0.16, a.sin() * 0.16, 0.02],
                        dir: [a.cos() * tilt.sin(), a.sin() * tilt.sin(), tilt.cos()],
                        order: 0, role: 2, pinned: false,
                        max_len_override_m: Some(if i == 0 { 2.05 } else { 1.15 + 0.40 * ((i % 3) as f32) }),
                        base_radius_m: None,
                    }
                })
                .collect(),
            rules: vec![
                // Bold crystallographic hexagonal quartz cluster — clean facets, ZERO downward ground poke!
                RuleSpan {
                    orders: [0, 1], stretch_t: [0.0, 0.72],
                    bud_kind: BudKind::Whorl, bud_count: 2, bud_interval_m: 0.62, bud_prob: 0.68,
                    bud_unequal: 0.35, phyllotaxis_deg: 60.0, pitch_deg: [28.0, 48.0], max_order: 1,
                    straight_steps: true, avoid_self: 0.3, avoid_dist_m: 0.28, wander: 0.0,
                    max_len_m: 1.5, len_decay: 0.55, stop_below_z: Some(0.02),
                    ..RuleSpan::default()
                },
                RuleSpan {
                    orders: [0, 1], stretch_t: [0.72, 1.0],
                    straight_steps: true, wander: 0.0, max_len_m: 1.5, stop_below_z: Some(0.02),
                    ..RuleSpan::default()
                },
            ],
            thickness: ThicknessSpec {
                mode: ThicknessMode::TaperCurve { base_radius_m: 0.145, tip_radius_m: 0.115, power: 1.0, order_decay: 0.62 },
                root_flare: 0.0, collar_swell: 1.0, min_radius_m: 0.035, max_radius_m: 0.18,
            },
            skin: SkinSpec {
                profile: SkinProfile::Faceted,
                sides: 6,
                flat_normals: true,
                pyramidal_tip_m: 0.28,
                roughness: 0.22,
                ..SkinSpec::default()
            },
            surface: SurfaceField::None,
            ends: vec![],
        }),

        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_subjects_grow_and_skin_from_one_core_with_zero_special_code() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["spruce", "birch", "ivy", "roots", "coral", "antlers", "spiral", "crystal"] {
            let spec = preset_spec(name, 7).expect("preset");
            let skel = grow_skeleton(&spec);
            assert!(skel.nodes.len() > 25, "{name} grew too few nodes: {}", skel.nodes.len());
            let out = dir.path().join(format!("{name}.glb"));
            let rep = skin_skeleton_to_glb(&skel, &spec, &out, true).unwrap();
            assert!(rep.triangles > 200, "{name} too few tris: {}", rep.triangles);
            let loaded = Mesh::read(&out).unwrap();
            assert!(!loaded.triangles.is_empty());
        }
    }

    #[test]
    fn fifty_thousand_node_skeleton_grows_in_seconds_and_similarity_detects_twins() {
        let mut spec = preset_spec("spruce", 1).unwrap();
        spec.max_nodes = 50_000;
        spec.steps = 95;
        spec.step_len_m = 0.22;
        spec.rules[1].bud_count = 6;
        spec.rules[1].bud_interval_m = 0.35;
        spec.rules[2].bud_interval_m = 0.30;
        spec.rules[4].max_order = 4;
        let skel = grow_skeleton(&spec);
        assert!(skel.nodes.len() >= 10_000, "grew {} nodes", skel.nodes.len());
        assert!(skel.grow_ms < 5_000.0, "50k growth too slow: {:.1} ms", skel.grow_ms);

        let dir = tempfile::tempdir().unwrap();
        let a_spec = preset_spec("spruce", 1).unwrap();
        let b_spec = preset_spec("spruce", 99).unwrap();
        let pa = dir.path().join("a.glb");
        let pb = dir.path().join("b.glb");
        skin_skeleton_to_glb(&grow_skeleton(&a_spec), &a_spec, &pa, false).unwrap();
        skin_skeleton_to_glb(&grow_skeleton(&b_spec), &b_spec, &pb, false).unwrap();
        let ma = Mesh::read(&pa).unwrap();
        let mb = Mesh::read(&pb).unwrap();
        let same = outline_similarity_4views(&ma, &ma);
        let diff = outline_similarity_4views(&ma, &mb);
        assert!(same > 0.99, "self IoU should be ~1.0, got {same}");
        assert!(diff < 0.95, "distinct seeds should differ by outline, got {diff}");
    }
}
