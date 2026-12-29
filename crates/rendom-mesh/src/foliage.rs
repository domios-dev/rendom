//! Plant wind maps, hierarchical length-preserving wind motion, and far-LOD payloads
//! (middle merged clusters, prefiltered anisotropic voxels, and octahedral impostors).
//!
//! # Contract (`rendom.foliage/1`)
//!
//! Plant `.glb` files keep `COLOR_0` and `TEXCOORD_0` untouched (preserving material tinting
//! and `alphaMode: MASK` cut-outs) and carry standard glTF 2.0 application-specific vertex
//! attributes:
//! - `_RENDOM_WIND` (`VEC4`, `FLOAT`): `[branch_along, stiffness, leaf_flutter, phase]`
//! - `_RENDOM_WIND_PIVOT` (`VEC3`, `FLOAT`): immediate parent turning point in glTF axes
//! - `_RENDOM_WIND_ID` (`VEC4`, `UNSIGNED_SHORT`): `[branch_id, level, role, trunk_flex_u16]`
//!
//! Species wind parameters, compact branch hierarchy (`branches[]`), and optional LOD payloads
//! live under `asset.extras.rendom.foliage` (referencing GLB `bufferView`s for binary LOD data).
//! When a hero plant carries the common `rendom.bones/1` skin (`skins[0].extras.rendom`),
//! [`bake_from_skeleton`] converts its `sways`/`hangs` bone chains directly into this layout.

use crate::{Corner, Mesh, Part, Skeleton};
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Schema version written under `asset.extras.rendom.foliage.schema`.
pub const FOLIAGE_SCHEMA: &str = "rendom.foliage/1";

/// Sentinel `branch_id` indicating a corner uses its direct `_RENDOM_WIND_PIVOT` without a branch table entry.
pub const NO_BRANCH: u16 = u16::MAX;

/// Maximum ancestor hops walked from leaf/twig up to root trunk.
pub const MAX_BRANCH_DEPTH: usize = 4;

/// High-level plant habit controlling wind defaults, LOD merging, and character brush-through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlantKind {
    #[default]
    Tree,
    Shrub,
    Grass,
    Fern,
    Moss,
    Lichen,
    Hedge,
}

impl PlantKind {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tree" => Self::Tree,
            "shrub" | "bush" => Self::Shrub,
            "grass" | "sedge" | "reed" => Self::Grass,
            "fern" => Self::Fern,
            "moss" => Self::Moss,
            "lichen" | "vine" => Self::Lichen,
            "hedge" | "wire" | "thorn" => Self::Hedge,
            _ => Self::Tree,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Shrub => "shrub",
            Self::Grass => "grass",
            Self::Fern => "fern",
            Self::Moss => "moss",
            Self::Lichen => "lichen",
            Self::Hedge => "hedge",
        }
    }

    /// True for low ground plants that bend aside when a person brushes through them.
    pub fn brushes(self) -> bool {
        matches!(self, Self::Grass | Self::Fern | Self::Shrub | Self::Moss)
    }
}

/// Mechanical role of a branch or bone chain, aligned with `rendom.bones/1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum WindRole {
    /// Cantilevered upward/outward limb, trunk, grass blade, or fern frond.
    #[default]
    Sways = 0,
    /// Pendulum-like drooping limb, weeping birch twig, hanging lichen, or moss.
    Hangs = 1,
    /// Immobile base, root collar, or rigid support.
    Rigid = 2,
}

impl WindRole {
    pub fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::Hangs,
            2 => Self::Rigid,
            _ => Self::Sways,
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hangs" | "hang" | "droops" | "weeping" => Self::Hangs,
            "rigid" | "fixed" | "root" => Self::Rigid,
            _ => Self::Sways,
        }
    }
}

/// One node in a plant's branch hierarchy (parents strictly precede children; `parent == -1` is root).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindBranch {
    /// Parent branch index in [`Foliage::branches`], or `-1` for trunk/root.
    pub parent: i32,
    /// Hierarchy level: `0` trunk/stem, `1` bough, `2` secondary branch/twig, `3` fine shoot/frond.
    pub level: u8,
    /// Mechanical role (`sways`, `hangs`, `rigid`).
    pub role: WindRole,
    /// Turning point where this branch leaves its parent, in engine axes (Z up, metres).
    pub pivot: Vec3,
    /// Distal end of this branch, in engine axes (Z up, metres).
    pub tip: Vec3,
    /// Nominal branch radius in metres (used for Murray's-law `r^4` stiffness when authored stiffness is omitted).
    pub radius: f32,
    /// Normalized bending stiffness in `[0.0, 1.0]` (`1.0` stiffest trunk, `0.0` most supple tip).
    pub stiffness: f32,
    /// Damping ratio in `[0.0, 1.0]`.
    pub damping: f32,
    /// Deterministic phase offset in `[0.0, 1.0)`.
    pub phase: f32,
    /// Aerodynamic drag / foliage sail-area multiplier (default `1.0`).
    pub drag: f32,
}

impl Default for WindBranch {
    fn default() -> Self {
        Self {
            parent: -1,
            level: 0,
            role: WindRole::Sways,
            pivot: [0.0; 3],
            tip: [0.0, 0.0, 1.0],
            radius: 0.1,
            stiffness: 0.8,
            damping: 0.35,
            phase: 0.0,
            drag: 1.0,
        }
    }
}

impl WindBranch {
    /// Unit rest axis from `pivot` to `tip`, and rest length in metres.
    pub fn axis_and_length(&self) -> (Vec3, f32) {
        let d = sub(self.tip, self.pivot);
        let len = dot(d, d).sqrt();
        if len > 1e-6 && len.is_finite() {
            (scale(d, 1.0 / len), len)
        } else {
            let fallback = match self.role {
                WindRole::Hangs => [0.0, 0.0, -1.0],
                _ => [0.0, 0.0, 1.0],
            };
            (fallback, 0.0)
        }
    }
}

/// Per-corner wind map attributes (1:1 with [`Mesh::corners`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindCorner {
    /// Index into [`Foliage::branches`], or [`NO_BRANCH`] when using `pivot` directly.
    pub branch_id: u16,
    /// Hierarchy level (`0` trunk .. `3` leaf/needle/frond card).
    pub level: u8,
    /// Mechanical role (`sways`, `hangs`, `rigid`).
    pub role: WindRole,
    /// Normalized distance `[0, 1]` along this corner's own branch from its turning point.
    pub branch_along: f32,
    /// Local stiffness `[0, 1]` incorporating thickness and wood kind.
    pub stiffness: f32,
    /// Leaf/frond edge flutter weight `[0, 1]` (`0` on wood and petiole/stalk, `1` on free edge/tip).
    pub leaf_flutter: f32,
    /// Deterministic per-twig/leaf phase offset `[0, 1)`.
    pub phase: f32,
    /// Normalized trunk flex `[0, 1]` at this corner's trunk attachment height.
    pub trunk_flex: f32,
    /// Immediate parent turning point (or leaf stalk attachment) in engine axes (Z up, metres).
    pub pivot: Vec3,
}

impl Default for WindCorner {
    fn default() -> Self {
        Self {
            branch_id: NO_BRANCH,
            level: 0,
            role: WindRole::Sways,
            branch_along: 0.0,
            stiffness: 1.0,
            leaf_flutter: 0.0,
            phase: 0.0,
            trunk_flex: 0.0,
            pivot: [0.0; 3],
        }
    }
}

/// Species-level wind tuning stored in `asset.extras.rendom.foliage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoliageSpecies {
    pub kind: PlantKind,
    /// Human-readable wood/plant name (e.g. `"olive"`, `"larch"`, `"birch"`, `"fern"`).
    pub wood: String,
    /// Overall stiffness multiplier (`0.1` supple grass/birch .. `2.0` rigid oak/spruce).
    pub stiffness: f32,
    /// Oscillation damping (`0.05..1.0`).
    pub damping: f32,
    /// Base leaf/needle flutter frequency in Hz.
    pub flutter_hz: f32,
    /// Wind speed (m/s) above which storm gusts begin tearing loose leaves (`0.0` = never).
    pub tear_speed: f32,
    /// Pale underside brightening when wind turns leaf backs toward the light (`0..1`).
    pub pale_underside: f32,
    /// Material indices classified as wood/bark.
    pub wood_materials: Vec<u32>,
    /// Material indices classified as foliage/leaves/needles/fronds.
    pub foliage_materials: Vec<u32>,
}

impl Default for FoliageSpecies {
    fn default() -> Self {
        Self {
            kind: PlantKind::Tree,
            wood: "generic".to_owned(),
            stiffness: 1.0,
            damping: 0.35,
            flutter_hz: 5.5,
            tear_speed: 22.0,
            pale_underside: 0.35,
            wood_materials: Vec::new(),
            foliage_materials: Vec::new(),
        }
    }
}

/// Compact GPU-ready per-corner wind record (**16 bytes**, 128-bit aligned, Rust/Slang identical).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuWindCorner {
    /// Low 16 bits: `branch_id` (`0xFFFF` = none); high 16 bits: `branch_along` unorm16.
    pub branch_and_along: u32,
    /// Byte 0: `stiffness` u8; Byte 1: `leaf_flutter` u8; Byte 2: `phase` u8;
    /// Byte 3: `flags` (`level:2 | role:2 << 2 | is_leaf:1 << 4`).
    pub params_and_flags: u32,
    /// Low 16 bits: `trunk_flex` unorm16; high 16 bits: `stalk_delta.x` IEEE fp16 (metres).
    pub trunk_and_dx: u32,
    /// Low 16 bits: `stalk_delta.y` fp16; high 16 bits: `stalk_delta.z` fp16.
    pub dy_and_dz: u32,
}

/// Compact GPU-ready branch node (**64 bytes** = `4 x float4`, Rust/Slang identical).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuWindBranch {
    /// `[pivot.x, pivot.y, pivot.z, radius]` in engine metres.
    pub pivot_radius: [f32; 4],
    /// `[axis.x, axis.y, axis.z, length]` unit rest direction and exact rest length.
    pub axis_length: [f32; 4],
    /// `[stiffness, damping, phase, drag]`.
    pub props: [f32; 4],
    /// `[parent (i32 bits), level, role, _pad]`.
    pub hierarchy: [u32; 4],
}

impl GpuWindBranch {
    pub fn from_branch(b: &WindBranch) -> Self {
        let (axis, length) = b.axis_and_length();
        Self {
            pivot_radius: [b.pivot[0], b.pivot[1], b.pivot[2], b.radius.max(0.001)],
            axis_length: [axis[0], axis[1], axis[2], length],
            props: [
                b.stiffness.clamp(0.0, 1.0),
                b.damping.clamp(0.05, 1.0),
                b.phase.rem_euclid(1.0),
                b.drag.max(0.05),
            ],
            hierarchy: [b.parent as u32, u32::from(b.level), b.role as u32, 0],
        }
    }
}

impl GpuWindCorner {
    pub fn pack(corner: &WindCorner, rest_place: Vec3) -> Self {
        let along_u16 = quant_u16(corner.branch_along);
        let stiff_u8 = quant_u8(corner.stiffness);
        let flutter_u8 = quant_u8(corner.leaf_flutter);
        let phase_u8 = quant_u8(corner.phase.rem_euclid(1.0));
        let is_leaf = u8::from(corner.level >= 3 || corner.leaf_flutter > 0.01);
        let flags = (corner.level & 0x3) | (((corner.role as u8) & 0x3) << 2) | (is_leaf << 4);
        let trunk_u16 = quant_u16(corner.trunk_flex);
        let delta = sub(rest_place, corner.pivot);
        Self {
            branch_and_along: u32::from(corner.branch_id) | (u32::from(along_u16) << 16),
            params_and_flags: u32::from(stiff_u8)
                | (u32::from(flutter_u8) << 8)
                | (u32::from(phase_u8) << 16)
                | (u32::from(flags) << 24),
            trunk_and_dx: u32::from(trunk_u16) | (u32::from(f32_to_f16(delta[0])) << 16),
            dy_and_dz: u32::from(f32_to_f16(delta[1])) | (u32::from(f32_to_f16(delta[2])) << 16),
        }
    }
}

/// Prefiltered anisotropic micro-voxel cell (**32 bytes** = `2 x 16 B`, GPU-ready).
///
/// Stores directional projected coverage (preserving crown silhouette density from every angle),
/// SGGX-style mean normal + spread (so sunlight turns smoothly across distant crowns),
/// pre-multiplied linear albedo, interior self-occlusion, and wind-gust binding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct FoliageVoxel {
    /// `x:10 | y:10 << 10 | z:10 << 20 | kind_bits:2` (`kind_bits`: 0 wood, 1 leaf, 2 mixed).
    pub cell_packed: u32,
    /// `sigma_x:u8 | sigma_y:u8 << 8 | sigma_z:u8 << 16 | leaf_share:u8 << 24`.
    pub coverage_xyz_leaf: u32,
    /// `r_sqrt:u8 | g_sqrt:u8 << 8 | b_sqrt:u8 << 16 | roughness:u8 << 24`.
    pub albedo_rough: u32,
    /// `oct_nx:i8 | oct_ny:i8 << 8 | normal_spread:u8 << 16 | translucency:u8 << 24`.
    pub normal_spread: u32,
    /// `trunk_flex:u8 | branch_flex:u8 << 8 | phase:u8 << 16 | flags:u8 << 24`.
    pub wind_meta: u32,
    /// Signed sub-cell centroid offset `[-127..127]` -> `[-0.5..0.5]` voxel widths (`dx, dy, dz, unused`).
    pub subcell_offset: [i8; 4],
    /// Effective micro-voxel radius multiplier relative to cell size (calibrated for exact projected area).
    pub radius_scale: f32,
    /// Interior crown self-occlusion in `[0.15, 1.0]`.
    pub ao: f32,
}

impl FoliageVoxel {
    pub fn cell_coords(self) -> [u32; 3] {
        [
            self.cell_packed & 0x3FF,
            (self.cell_packed >> 10) & 0x3FF,
            (self.cell_packed >> 20) & 0x3FF,
        ]
    }

    pub fn pack_cell(x: u32, y: u32, z: u32, kind: u32) -> u32 {
        (x & 0x3FF) | ((y & 0x3FF) << 10) | ((z & 0x3FF) << 20) | ((kind & 0x3) << 30)
    }

    /// Directional coverage `[sigma_x, sigma_y, sigma_z]` in `[0, 1]` and `leaf_share` in `[0, 1]`.
    pub fn coverage(self) -> ([f32; 3], f32) {
        let sx = (self.coverage_xyz_leaf & 0xFF) as f32 / 255.0;
        let sy = ((self.coverage_xyz_leaf >> 8) & 0xFF) as f32 / 255.0;
        let sz = ((self.coverage_xyz_leaf >> 16) & 0xFF) as f32 / 255.0;
        let leaf = ((self.coverage_xyz_leaf >> 24) & 0xFF) as f32 / 255.0;
        ([sx, sy, sz], leaf)
    }

    /// Linear RGB albedo and roughness.
    pub fn albedo_and_roughness(self) -> (Vec3, f32) {
        let r = ((self.albedo_rough & 0xFF) as f32 / 255.0).powi(2);
        let g = (((self.albedo_rough >> 8) & 0xFF) as f32 / 255.0).powi(2);
        let b = (((self.albedo_rough >> 16) & 0xFF) as f32 / 255.0).powi(2);
        let rough = ((self.albedo_rough >> 24) & 0xFF) as f32 / 255.0;
        ([r, g, b], rough)
    }

    /// Unpacks mean unit normal, SGGX spread (`0..1`), and translucency (`0..1`).
    pub fn normal_and_spread(self) -> (Vec3, f32, f32) {
        let nx = (self.normal_spread & 0xFF) as i8 as f32 / 127.0;
        let ny = ((self.normal_spread >> 8) & 0xFF) as i8 as f32 / 127.0;
        let spread = ((self.normal_spread >> 16) & 0xFF) as f32 / 255.0;
        let trans = ((self.normal_spread >> 24) & 0xFF) as f32 / 255.0;
        (unfold_oct_i8(nx, ny), spread, trans)
    }

    /// World-local center of this voxel inside `bounds` and `dims`.
    pub fn local_center(self, bounds: [Vec3; 2], dims: [u32; 3]) -> Vec3 {
        let c = self.cell_coords();
        std::array::from_fn(|a| {
            let step = (bounds[1][a] - bounds[0][a]) / dims[a].max(1) as f32;
            let off = self.subcell_offset[a] as f32 / 127.0 * 0.5;
            bounds[0][a] + (c[a] as f32 + 0.5 + off) * step
        })
    }
}

/// Sparse prefiltered voxel LOD for far-distance rendering of trees and airy geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelLod {
    pub bounds: [Vec3; 2],
    pub dims: [u32; 3],
    pub voxels: Vec<FoliageVoxel>,
    /// Half-resolution mip for extreme distances (> 350 m).
    pub coarse_dims: [u32; 3],
    pub coarse_voxels: Vec<FoliageVoxel>,
    /// Measured projected silhouette area ratio vs near model (target `~1.0`).
    pub area_ratio: f32,
}

/// Octahedral impostor atlas for head-to-head comparison against [`VoxelLod`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImpostorLod {
    /// Grid side `N` (`N x N` octahedral views, e.g. `8` -> 64 views).
    pub grid: u32,
    /// Pixels per view tile (e.g. `64` or `128`).
    pub tile_size: u32,
    /// Bounding sphere center in engine axes and radius in metres.
    pub center: Vec3,
    pub radius: f32,
    /// True = upper hemisphere (`z >= 0`), false = full sphere.
    pub hemisphere: bool,
    /// RGBA8 sRGB colour + coverage alpha (`(grid * tile_size)^2 * 4` bytes).
    pub albedo_alpha: Vec<u8>,
    /// RGBA8 world-space normal (`xyz * 0.5 + 0.5`) + normalized depth (`a`).
    pub normal_depth: Vec<u8>,
}

/// Area-preserving middle LOD mesh (merged twig clusters + simplified bark).
#[derive(Debug, Clone, PartialEq)]
pub struct MiddleLod {
    pub corners: Vec<Corner>,
    pub triangles: Vec<[u32; 3]>,
    pub parts: Vec<Part>,
    pub wind: Vec<WindCorner>,
    /// Measured projected silhouette area ratio vs near model (target `~1.0`).
    pub area_ratio: f32,
}

/// Complete foliage metadata, wind map, and embedded LODs attached to a [`Mesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct Foliage {
    pub species: FoliageSpecies,
    pub branches: Vec<WindBranch>,
    /// 1:1 with [`Mesh::corners`].
    pub corners: Vec<WindCorner>,
    /// Optional middle LOD (merged twig clusters with kept area & colour).
    pub middle: Option<MiddleLod>,
    /// Optional far prefiltered voxel LOD.
    pub voxels: Option<VoxelLod>,
    /// Optional far octahedral impostor LOD (for side-by-side comparison).
    pub impostor: Option<ImpostorLod>,
}

impl Foliage {
    /// Packs per-corner wind map into 16-byte GPU records matching [`Mesh::corners`].
    pub fn pack_gpu_corners(&self, corners: &[Corner]) -> Vec<GpuWindCorner> {
        self.corners
            .iter()
            .zip(corners)
            .map(|(w, c)| GpuWindCorner::pack(w, c.place))
            .collect()
    }

    /// Packs branch hierarchy into 64-byte GPU records.
    pub fn pack_gpu_branches(&self) -> Vec<GpuWindBranch> {
        if self.branches.is_empty() {
            vec![GpuWindBranch::from_branch(&WindBranch::default())]
        } else {
            self.branches.iter().map(GpuWindBranch::from_branch).collect()
        }
    }
}

/// Optional parsed `skins[0].extras.rendom` metadata from the common `rendom.bones/1` schema.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BonesWindMeta {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub joints: Vec<BoneJointWind>,
    #[serde(default)]
    pub chains: Vec<BoneChainWind>,
    #[serde(default)]
    pub sockets: Vec<BoneSocketWind>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BoneJointWind {
    #[serde(default = "default_radius")]
    pub radius_m: f32,
    #[serde(default)]
    pub stiffness: Option<f32>,
    #[serde(default = "default_damping")]
    pub damping: f32,
    #[serde(default)]
    pub level: u8,
    #[serde(default)]
    pub phase: f32,
    #[serde(default)]
    pub flutter: f32,
    #[serde(default = "default_one")]
    pub drag: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BoneChainWind {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub joints: Vec<usize>,
    #[serde(default)]
    pub level: u8,
    #[serde(default)]
    pub phase: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BoneSocketWind {
    pub joint: usize,
    #[serde(default)]
    pub t: f32,
    #[serde(default)]
    pub dir: Vec3,
    #[serde(default)]
    pub roll_rad: f32,
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default)]
    pub variant: u32,
    #[serde(default = "default_tint")]
    pub tint: [f32; 3],
}

fn default_radius() -> f32 { 0.05 }
fn default_damping() -> f32 { 0.35 }
fn default_one() -> f32 { 1.0 }
fn default_tint() -> [f32; 3] { [1.0; 3] }

/// Bakes a compact [`Foliage`] wind map directly from a rigged [`Mesh`]'s [`Skeleton`]
/// and optional `rendom.bones/1` metadata (`sways` / `hangs` roles, Murray's-law `r^4` stiffness).
pub fn bake_from_skeleton(
    mesh: &Mesh,
    skel: &Skeleton,
    meta: Option<&BonesWindMeta>,
    species: FoliageSpecies,
) -> Foliage {
    let locals = skel.eval_locals(None, 0.0, true);
    let mut worlds = vec![crate::skin::ONE_D; skel.nodes.len()];
    for (i, node) in skel.nodes.iter().enumerate() {
        worlds[i] = match node.parent {
            Some(parent) => crate::skin::mul_d(&worlds[parent as usize], &locals[i]),
            None => locals[i],
        };
    }
    let joint_pos = |ji: usize| -> Vec3 {
        let w = worlds[skel.joints[ji].node as usize];
        [w[3][0] as f32, w[3][1] as f32, w[3][2] as f32]
    };

    // Map each skeleton node to its joint index if any.
    let mut node_to_joint: Vec<Option<usize>> = vec![None; skel.nodes.len()];
    for (ji, j) in skel.joints.iter().enumerate() {
        node_to_joint[j.node as usize] = Some(ji);
    }

    // Build parent joint index and child lists.
    let n_joints = skel.joints.len();
    let mut parent_joint: Vec<Option<usize>> = vec![None; n_joints];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_joints];
    for (ji, j) in skel.joints.iter().enumerate() {
        let mut cur = skel.nodes[j.node as usize].parent;
        while let Some(pnode) = cur {
            if let Some(pji) = node_to_joint[pnode as usize] {
                parent_joint[ji] = Some(pji);
                children[pji].push(ji);
                break;
            }
            cur = skel.nodes[pnode as usize].parent;
        }
    }

    // Chain role & level lookup per joint from `rendom.bones/1` if present.
    let mut joint_role = vec![WindRole::Sways; n_joints];
    let mut joint_level = vec![0u8; n_joints];
    let mut joint_phase = vec![0.0f32; n_joints];
    if let Some(m) = meta {
        for (ji, jm) in m.joints.iter().enumerate().take(n_joints) {
            joint_level[ji] = jm.level.min(3);
            joint_phase[ji] = jm.phase.rem_euclid(1.0);
        }
        for chain in &m.chains {
            let role = if chain.roles.iter().any(|r| r.eq_ignore_ascii_case("hangs")) {
                WindRole::Hangs
            } else if chain.roles.iter().any(|r| r.eq_ignore_ascii_case("rigid")) {
                WindRole::Rigid
            } else {
                WindRole::Sways
            };
            for &ji in &chain.joints {
                if ji < n_joints {
                    joint_role[ji] = role;
                    if chain.level > 0 {
                        joint_level[ji] = chain.level.min(3);
                    }
                    if joint_phase[ji] == 0.0 && chain.phase != 0.0 {
                        joint_phase[ji] = chain.phase.rem_euclid(1.0);
                    }
                }
            }
        }
    } else {
        // Infer branch level from tree depth and name hints when no `rendom.bones/1` extras exist.
        for ji in 0..n_joints {
            let mut depth = 0u8;
            let mut cur = parent_joint[ji];
            while let Some(p) = cur {
                if children[p].len() > 1 {
                    depth = depth.saturating_add(1);
                }
                cur = parent_joint[p];
            }
            joint_level[ji] = depth.min(3);
            let lname = skel.joints[ji].name.to_ascii_lowercase();
            if lname.contains("hang") || lname.contains("weep") || lname.contains("droop") {
                joint_role[ji] = WindRole::Hangs;
            }
            joint_phase[ji] = hash_unit(ji as u32 ^ 0x9E37_79B9);
        }
    }

    // Compute root radius for Murray's-law r^4 stiffness normalization.
    let root_radius = meta
        .and_then(|m| m.joints.first().map(|j| j.radius_m))
        .unwrap_or(0.15)
        .max(0.01);

    // Group contiguous same-level single-chain segments or create 1 branch per bone segment.
    let mut branches = Vec::with_capacity(n_joints);
    for ji in 0..n_joints {
        let pivot = joint_pos(ji);
        let tip = if !children[ji].is_empty() {
            let mut sum = [0.0f32; 3];
            for &ch in &children[ji] {
                sum = add(sum, joint_pos(ch));
            }
            scale(sum, 1.0 / children[ji].len() as f32)
        } else if let Some(pji) = parent_joint[ji] {
            let d = sub(pivot, joint_pos(pji));
            add(pivot, scale(d, 0.5))
        } else {
            add(pivot, [0.0, 0.0, (mesh.bounds[1][2] - mesh.bounds[0][2]).max(0.2)])
        };
        let jm = meta.and_then(|m| m.joints.get(ji));
        let radius = jm.map_or(root_radius * 0.5f32.powi(i32::from(joint_level[ji])), |j| j.radius_m.max(0.002));
        let murray = (radius / root_radius).clamp(0.05, 1.5).powi(4).clamp(0.04, 1.0);
        let stiffness = jm
            .and_then(|j| j.stiffness)
            .unwrap_or(murray)
            .clamp(0.02, 1.0);
        let damping = jm.map_or(species.damping, |j| j.damping.clamp(0.05, 1.0));
        let drag = jm.map_or(1.0, |j| j.drag.max(0.05));
        branches.push(WindBranch {
            parent: parent_joint[ji].map_or(-1, |p| p as i32),
            level: joint_level[ji],
            role: joint_role[ji],
            pivot,
            tip,
            radius,
            stiffness,
            damping,
            phase: joint_phase[ji],
            drag,
        });
    }

    // Identify which corners belong to foliage/cut-out parts for leaf flutter.
    let mut corner_is_leaf = vec![false; mesh.corners.len()];
    for part in &mesh.parts {
        let is_leaf_mat = part.cut
            || species.foliage_materials.contains(&part.material)
            || mesh.materials.get(part.material as usize).is_some_and(|m| m.cut.is_some());
        if is_leaf_mat {
            let start = part.first as usize;
            let end = (start + part.count as usize).min(mesh.triangles.len());
            for tri in &mesh.triangles[start..end] {
                for &ci in tri {
                    if let Some(slot) = corner_is_leaf.get_mut(ci as usize) {
                        *slot = true;
                    }
                }
            }
        }
    }

    let z_min = mesh.bounds[0][2];
    let z_span = (mesh.bounds[1][2] - z_min).max(1e-3);
    let mut wind_corners = Vec::with_capacity(mesh.corners.len());
    for (ci, c) in mesh.corners.iter().enumerate() {
        let sw = skel.weights.get(ci).copied().unwrap_or_default();
        // Dominant joint determines primary branch ownership.
        let mut best_k = 0usize;
        for k in 1..4 {
            if sw.weights[k] > sw.weights[best_k] {
                best_k = k;
            }
        }
        let ji = if sw.weights[best_k] > 0.0 && usize::from(sw.joints[best_k]) < branches.len() {
            usize::from(sw.joints[best_k])
        } else {
            0
        };
        let br = branches.get(ji).copied().unwrap_or_default();
        let (axis, len) = br.axis_and_length();
        let rel = sub(c.place, br.pivot);
        let along = if len > 1e-4 {
            (dot(rel, axis) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let trunk_flex = ((c.place[2] - z_min) / z_span).clamp(0.0, 1.0);
        let is_leaf = corner_is_leaf[ci];
        let jm_flutter = meta.and_then(|m| m.joints.get(ji)).map_or(0.0, |j| j.flutter);
        let leaf_flutter = if is_leaf {
            let dist = dot(rel, rel).sqrt();
            let edge = (dist / (len.max(0.08))).clamp(0.0, 1.0);
            jm_flutter.max(edge)
        } else {
            0.0
        };
        wind_corners.push(WindCorner {
            branch_id: ji as u16,
            level: if is_leaf { 3 } else { br.level },
            role: br.role,
            branch_along: along,
            stiffness: br.stiffness,
            leaf_flutter,
            phase: if is_leaf {
                (br.phase + hash_unit(ci as u32) * 0.25).rem_euclid(1.0)
            } else {
                br.phase
            },
            trunk_flex,
            pivot: br.pivot,
        });
    }

    Foliage {
        species,
        branches,
        corners: wind_corners,
        middle: None,
        voxels: None,
        impostor: None,
    }
}

/// Dynamic character/object obstacle brushing through grass, ferns, or low branches.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct BrushObstacle {
    /// World-space center of the brushing capsule/sphere (metres) and influence radius.
    pub center_radius: [f32; 4],
    /// World-space horizontal velocity `[vx, vy, vz, strength]` (`strength` in `0..2`, default `1.0`).
    pub velocity_strength: [f32; 4],
}

/// Instantaneous wind state evaluated for one plant instance at one film time.
///
/// Pure and stateless: depends only on the scene wind field at `time_seconds`, guaranteeing
/// any single film frame rendered alone is bit-identical to the same frame in a sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindSample {
    /// Instantaneous air velocity at the plant's crown (m/s, world Z-up).
    pub velocity: Vec3,
    /// Mean wind velocity without rapid turbulence (m/s, world Z-up).
    pub mean_velocity: Vec3,
    /// Film time in seconds.
    pub time: f32,
    /// World-space plant root position (used for spatial gust wave phase).
    pub world_origin: Vec3,
    /// Per-instance deterministic seed.
    pub seed: u32,
    /// Optional storm intensity override (`0` = derived from `velocity` speed).
    pub gust_wave: f32,
}

/// Result of evaluating hierarchical wind on a plant mesh (positions, unit normals, snow-shake intensity, tear mask).
#[derive(Debug, Clone, PartialEq)]
pub struct BentFoliage {
    pub places: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Per-corner shake intensity in `[0, 1]` (can drive snow shedding from shaken branches).
    pub shake: Vec<f32>,
    /// Per-corner storm tear-off factor in `[0, 1]` (`>= 1.0` detached in extreme storm).
    pub torn: Vec<f32>,
}

/// Rodrigues rotation of vector `v` around unit `axis` by `angle` radians.
/// Preserves exact length `|v|` (zero rubber stretching).
#[inline]
pub fn rotate_around_axis(v: Vec3, axis: Vec3, angle: f32) -> Vec3 {
    if angle.abs() < 1e-7 {
        return v;
    }
    let (s, c) = angle.sin_cos();
    let k_dot_v = dot(axis, v);
    let k_cross_v = cross(axis, v);
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

/// Length-preserving arc bend of point `p` (and normal `n`) around `pivot` using branch rest `axis`,
/// perpendicular wind vector `wind_vec`, and signed bend angle `angle` (radians).
#[inline]
pub fn bend_point_around_pivot(
    p: Vec3,
    n: Vec3,
    pivot: Vec3,
    branch_axis: Vec3,
    wind_vec: Vec3,
    angle: f32,
) -> (Vec3, Vec3) {
    if angle.abs() < 1e-7 {
        return (p, n);
    }
    let ax_len2 = dot(branch_axis, branch_axis);
    let w_len2 = dot(wind_vec, wind_vec);
    if ax_len2 < 1e-10 || w_len2 < 1e-10 {
        return (p, n);
    }
    let u_ax = scale(branch_axis, 1.0 / ax_len2.sqrt());
    let u_w = scale(wind_vec, 1.0 / w_len2.sqrt());
    let cross_ax = cross(u_ax, u_w);
    let up_bend = cross([0.0, 0.0, 1.0], u_w);
    let alignment = dot(u_ax, u_w);
    let bend_axis_raw = if alignment < 0.0 {
        add(scale(cross_ax, 0.45), scale(up_bend, 0.55))
    } else {
        add(scale(cross_ax, 0.78), scale(up_bend, 0.22))
    };
    let len2 = dot(bend_axis_raw, bend_axis_raw);
    if len2 < 1e-10 {
        return (p, n);
    }
    let bend_axis = scale(bend_axis_raw, 1.0 / len2.sqrt());
    let aero = 0.58 + 0.42 * dot(cross_ax, cross_ax).sqrt();
    let eff_angle = angle * aero;
    let rel = sub(p, pivot);
    let rot_rel = rotate_around_axis(rel, bend_axis, eff_angle);
    let rot_n = normalize(rotate_around_axis(n, bend_axis, eff_angle));
    (add(pivot, rot_rel), rot_n)
}

/// Exact arc-length-preserving centerline integration for a circular arc of length `len` and sweep `ang`.
#[inline]
fn arc_step(len: f32, ang: f32) -> (f32, f32) {
    if ang.abs() < 1e-4 {
        (len * (1.0 - ang * ang / 6.0), len * (ang * 0.5))
    } else {
        (len * ang.sin() / ang, len * (1.0 - ang.cos()) / ang)
    }
}

/// Exact inextensible C1-arc cantilever bend of point `p` (and normal `n`) along a branch starting at
/// `pivot` with unit `branch_axis` and length `br_len`.
///
/// Centerline arc length is preserved identically (`|dC/ds| == 1.0` at every wind speed — zero rubber
/// stretching). `stiff_foot` in `[0, 0.8]` keeps the lower portion stiff (e.g. `0.34` for trunks so the
/// upper two-thirds bends cleanly while the foot stays rooted).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn bend_cantilever(
    p: Vec3,
    n: Vec3,
    pivot: Vec3,
    branch_axis: Vec3,
    br_len: f32,
    wind_vec: Vec3,
    angle: f32,
    s_eval: f32,
    stiff_foot: f32,
) -> (Vec3, Vec3) {
    if angle.abs() < 1e-7 || br_len < 1e-4 {
        return (p, n);
    }
    let ax_len2 = dot(branch_axis, branch_axis);
    let w_len2 = dot(wind_vec, wind_vec);
    if ax_len2 < 1e-10 || w_len2 < 1e-10 {
        return (p, n);
    }
    let u_ax = scale(branch_axis, 1.0 / ax_len2.sqrt());
    let u_w = scale(wind_vec, 1.0 / w_len2.sqrt());
    let cross_ax = cross(u_ax, u_w);
    let aero = 0.58 + 0.42 * dot(cross_ax, cross_ax).sqrt();
    let eff_angle = angle * aero;

    // Bend direction perpendicular to u_ax in the wind plane (orthonormal basis: u_ax, b_dir, rot_axis).
    let w_perp = sub(u_w, scale(u_ax, dot(u_w, u_ax)));
    let wp_l2 = dot(w_perp, w_perp);
    let b_dir = if wp_l2 > 1e-6 {
        scale(w_perp, 1.0 / wp_l2.sqrt())
    } else {
        let fallback = if u_ax[2].abs() < 0.9 {
            [0.0, 0.0, -1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        normalize(sub(fallback, scale(u_ax, dot(fallback, u_ax))))
    };
    let rot_axis = normalize(cross(u_ax, b_dir));

    let s = s_eval.clamp(0.0, br_len);
    let u0 = stiff_foot.clamp(0.0, 0.8);
    let l0 = u0 * br_len;
    let l1 = (br_len - l0).max(1e-5);
    let theta0 = if u0 > 1e-4 { eff_angle * 0.12 } else { 0.0 };
    let theta1 = eff_angle - theta0;

    let (c_pos, phi) = if l0 > 1e-4 && s <= l0 {
        let a = theta0 * (s / l0);
        let (da, dp) = arc_step(s, a);
        (add(pivot, add(scale(u_ax, da), scale(b_dir, dp))), a)
    } else if l0 > 1e-4 {
        let (da0, dp0) = arc_step(l0, theta0);
        let c0 = add(pivot, add(scale(u_ax, da0), scale(b_dir, dp0)));
        let (sn0, cs0) = theta0.sin_cos();
        let t0 = add(scale(u_ax, cs0), scale(b_dir, sn0));
        let b0 = add(scale(u_ax, -sn0), scale(b_dir, cs0));
        let s1 = s - l0;
        let a1 = theta1 * (s1 / l1);
        let (da1, dp1) = arc_step(s1, a1);
        (add(c0, add(scale(t0, da1), scale(b0, dp1))), theta0 + a1)
    } else {
        let a = eff_angle * (s / br_len);
        let (da, dp) = arc_step(s, a);
        (add(pivot, add(scale(u_ax, da), scale(b_dir, dp))), a)
    };

    let anchor_rest = add(pivot, scale(u_ax, s));
    let local_off = sub(p, anchor_rest);
    let rot_off = rotate_around_axis(local_off, rot_axis, phi);
    let rot_n = normalize(rotate_around_axis(n, rot_axis, phi));
    (add(c_pos, rot_off), rot_n)
}

/// Evaluates the exact CPU reference hierarchical wind pose for `mesh` (matching `foliage_wind.slang`).
///
/// - If `mesh.foliage` is `None`, returns rest places and normals untouched (plants without a map
///   behave identically to today).
/// - Strictly preserves branch segment lengths by composing rigid Rodrigues rotations around each
///   ancestor level's turning point (`leaf flutter -> twig -> branch -> bough -> trunk`).
/// - Pure stateless function of `(mesh, sample, obstacles)`: single-frame == sequence-frame bit-identically.
pub fn eval_wind_pose(
    mesh: &Mesh,
    sample: &WindSample,
    obstacles: &[BrushObstacle],
) -> BentFoliage {
    let n_corners = mesh.corners.len();
    let Some(foliage) = &mesh.foliage else {
        return BentFoliage {
            places: mesh.corners.iter().map(|c| c.place).collect(),
            normals: mesh.corners.iter().map(|c| c.normal).collect(),
            shake: vec![0.0; n_corners],
            torn: vec![0.0; n_corners],
        };
    };

    let wind_speed = dot(sample.velocity, sample.velocity).sqrt();
    let species_stiff = foliage.species.stiffness.clamp(0.1, 4.0);
    let flutter_hz = foliage.species.flutter_hz.clamp(0.5, 25.0);
    let tear_speed = foliage.species.tear_speed;
    let instance_phase = hash_unit(sample.seed ^ 0x517C_C1B7);

    // Precompute per-branch instantaneous bend axis + bend angle (shared by all corners on that branch).
    let mut branch_angles: Vec<(Vec3, f32, f32)> = Vec::with_capacity(foliage.branches.len());
    for (bi, br) in foliage.branches.iter().enumerate() {
        if br.role == WindRole::Rigid {
            branch_angles.push(([0.0, 0.0, 1.0], 0.0, 0.0));
            continue;
        }
        let (axis, _len) = br.axis_and_length();
        // Level-dependent natural beat frequency & time lag:
        // trunk leans slowly (~0.28 Hz), boughs swing (~0.65 Hz), twigs lag and oscillate (~1.45 Hz).
        let (base_hz, lag_s, max_rad, level_gain) = match br.level {
            0 => (0.34f32, 0.00f32, 0.42f32, 0.0155f32),
            1 => (0.72f32, 0.14f32, 0.58f32, 0.025f32),
            2 => (1.48f32, 0.25f32, 0.72f32, 0.036f32),
            _ => (2.25f32, 0.35f32, 0.80f32, 0.044f32),
        };
        let t_lvl = sample.time - lag_s;
        let phase_rad = (br.phase + instance_phase * 0.37 + bi as f32 * 0.013) * TAU;
        // Spatial gust wave phase across a forest: neighbours bow sequentially as a gust travels.
        let wind_dir = if wind_speed > 1e-4 {
            scale(sample.velocity, 1.0 / wind_speed)
        } else {
            [1.0, 0.0, 0.0]
        };
        let wave_proj = dot(add(sample.world_origin, br.pivot), wind_dir) * 0.18;
        let gust_mod = 1.0
            + 0.30 * (t_lvl * base_hz * TAU * 0.5 - wave_proj + phase_rad).sin()
            + 0.14 * sample.gust_wave;
        let osc = (t_lvl * base_hz * TAU + phase_rad).sin()
            + 0.34 * (t_lvl * base_hz * 1.618 * TAU + phase_rad * 1.7).sin();

        // Effective wind vector for this branch (sustained lean + dynamic gust swing with smooth tanh stiffening).
        let stiff_eff = (br.stiffness.max(0.22) * species_stiff).clamp(0.22, 4.0);
        let drag = br.drag.clamp(0.20, 2.0);
        let speed_eff = (wind_speed * drag).max(0.0);
        let steady_lean = level_gain * (wind_speed.powf(1.16) * drag) / stiff_eff;
        let dynamic_swing = level_gain * 0.42 * (speed_eff.powf(1.08) * gust_mod) * osc
            / (stiff_eff * (0.65 + br.damping));
        let lim = if br.role == WindRole::Hangs {
            (max_rad * 1.65).min(1.05)
        } else {
            max_rad
        };
        let angle = lim * ((steady_lean + dynamic_swing) / lim.max(0.05)).tanh();
        // Cross-wind sway gives natural 3D figure-8 branch paths instead of planar rocking.
        let side = cross([0.0, 0.0, 1.0], wind_dir);
        let side_sway = 0.22 * (t_lvl * base_hz * 0.77 * TAU + phase_rad + 1.1).sin();
        let eff_wind = add(sample.velocity, scale(side, wind_speed * side_sway));
        let shake_lvl = ((speed_eff * osc.abs()) / (stiff_eff * 12.0)).clamp(0.0, 1.0);
        branch_angles.push((eff_wind, angle, shake_lvl));
        let _ = axis;
    }

    let mut places = Vec::with_capacity(n_corners);
    let mut normals = Vec::with_capacity(n_corners);
    let mut shake_out = Vec::with_capacity(n_corners);
    let mut torn_out = Vec::with_capacity(n_corners);

    let root_pivot = foliage.branches.first().map_or(
        [
            0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
            0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
            mesh.bounds[0][2],
        ],
        |b| b.pivot,
    );

    for (ci, c) in mesh.corners.iter().enumerate() {
        let wc = foliage.corners.get(ci).copied().unwrap_or_default();
        let mut p = c.place;
        let mut n = c.normal;
        let mut shake = 0.0f32;
        let mut torn = 0.0f32;
        let is_leaf = wc.level >= 3 || wc.leaf_flutter > 0.01;

        // 1. Level 3: Rigid twig/leaf card flutter around its stem foot (`wc.pivot`).
        //    Every vertex of a card receives the SAME rigid twist angle -> 0% edge/area stretching!
        if is_leaf && wind_speed > 1e-4 {
            let phase = (wc.phase + instance_phase) * TAU;
            let flutter_wave = (sample.time * flutter_hz * TAU + phase).sin()
                + 0.42 * (sample.time * flutter_hz * 1.73 * TAU + phase * 1.9).sin();
            let stalk_vec = sub(p, wc.pivot);
            let stalk_len = dot(stalk_vec, stalk_vec).sqrt();
            if stalk_len > 1e-5 {
                let twist_amp = (0.016 * wind_speed.min(26.0) / species_stiff.sqrt()).clamp(0.0, 0.24);
                let wind_dir = scale(sample.velocity, 1.0 / wind_speed);
                let rot_axis = normalize(cross([0.0, 0.0, 1.0], wind_dir));
                let twist_angle = twist_amp * flutter_wave;
                let rel = rotate_around_axis(stalk_vec, rot_axis, twist_angle);
                p = add(wc.pivot, rel);
                n = normalize(rotate_around_axis(n, rot_axis, twist_angle));
            }
            shake = shake.max((wind_speed * wc.leaf_flutter * 0.06).clamp(0.0, 1.0));

            if tear_speed > 0.0 && wind_speed > tear_speed {
                let excess = (wind_speed - tear_speed) / tear_speed.max(1.0);
                let card_key = (u32::from(wc.branch_id) << 8) | ((wc.phase * 255.0).round() as u32 & 0xFF);
                let threshold = hash_unit(card_key ^ sample.seed ^ 0xA341_316C);
                if excess * wc.leaf_flutter > threshold * 0.65 {
                    torn = ((excess * wc.leaf_flutter - threshold * 0.65) * 4.0).clamp(0.0, 1.0);
                }
            }
        }

        // 2. Hierarchical branch chain (twig -> bough -> trunk):
        //    - Rigid leaf cards evaluate `along` at their stem foot `wc.pivot` (0% stretching!).
        //    - Ancestor hops (`depth > 0`) evaluate `along` at the child branch's attachment pivot
        //      so every bough and the crown leader stay 100% welded to the bent trunk!
        //    - Trunk (`level == 0`) uses stiff-foot cantilever `pow(along, 2.2)` (upper third bends).
        if usize::from(wc.branch_id) < foliage.branches.len() {
            let mut cur = wc.branch_id as i32;
            let mut child_pivot = wc.pivot;
            let mut depth = 0usize;
            while cur >= 0 && (cur as usize) < foliage.branches.len() && depth < MAX_BRANCH_DEPTH {
                let bi = cur as usize;
                let br = foliage.branches[bi];
                let (eff_wind, mut angle, br_shake) = branch_angles[bi];
                let (axis, br_len) = br.axis_and_length();
                // Damp extra independent bend on vertical crown leaders so they bend as part of the trunk.
                if br.level >= 1 && axis[2] > 0.65 {
                    let t = ((axis[2] - 0.65) / 0.27).clamp(0.0, 1.0);
                    let sm = t * t * (3.0 - 2.0 * t);
                    angle *= 1.0 - 0.85 * sm;
                }
                let br_len_eff = br_len.max(0.05);
                // Real wood snaps past ~4% outer-fiber strain: cap curvature on thick short stubs while
                // leaving slender limbs and full trunks completely unconstrained.
                let strain_cap = (0.024 * br_len_eff / br.radius.max(0.015)).clamp(0.04, 1.2);
                let angle_clamped = angle.clamp(-strain_cap, strain_cap);
                let s_eval = if depth == 0 {
                    if is_leaf {
                        if br_len > 0.05 {
                            dot(sub(wc.pivot, br.pivot), axis).clamp(0.0, br_len)
                        } else {
                            wc.branch_along.clamp(0.0, 1.0) * br_len
                        }
                    } else if br_len > 0.05 {
                        dot(sub(p, br.pivot), axis).clamp(0.0, br_len)
                    } else {
                        wc.branch_along.clamp(0.0, 1.0) * br_len
                    }
                } else if br_len > 0.05 {
                    dot(sub(child_pivot, br.pivot), axis).clamp(0.0, br_len)
                } else {
                    br_len
                };
                let stiff_foot = if br.level == 0 { 0.30f32 } else { 0.0f32 };
                let (np, nn) = bend_cantilever(
                    p,
                    n,
                    br.pivot,
                    axis,
                    br_len,
                    eff_wind,
                    angle_clamped,
                    s_eval,
                    stiff_foot,
                );
                p = np;
                n = nn;
                let along_w = if br_len > 1e-4 { (s_eval / br_len).clamp(0.0, 1.0) } else { 1.0 };
                shake = shake.max(br_shake * along_w);
                child_pivot = br.pivot;
                cur = br.parent;
                depth += 1;
            }
        } else if wc.role != WindRole::Rigid && wind_speed > 1e-4 {
            let phase_rad = (wc.phase + instance_phase) * TAU;
            let osc = (sample.time * 0.7 * TAU + phase_rad).sin();
            let stiff = (wc.stiffness.max(0.15) * species_stiff).max(0.15);
            // Each grass/fern blade island bends independently around its OWN root pivot `wc.pivot`
            // (zero stretching across a multi-blade tuft's roots!).
            let blade_root = if foliage.species.kind.brushes() {
                wc.pivot
            } else {
                root_pivot
            };
            let plant_h = (mesh.bounds[1][2] - blade_root[2]).max(0.15);
            let base_angle = 0.42 * ((0.0155 * wind_speed * (0.72 + 0.28 * osc) / stiff) / 0.42).tanh();
            let s_eval = if is_leaf {
                (wc.trunk_flex.clamp(0.0, 1.0) * plant_h).clamp(0.0, plant_h)
            } else {
                (p[2] - blade_root[2]).clamp(0.0, plant_h)
            };
            let (tp, tn) = bend_cantilever(
                p,
                n,
                blade_root,
                [0.0, 0.0, 1.0],
                plant_h,
                sample.velocity,
                base_angle,
                s_eval,
                0.08,
            );
            p = tp;
            n = tn;
        }

        // 3. Character / actor brush-through interaction (bends grass, fern, shrubs, low twigs cleanly away).
        if !obstacles.is_empty() && wc.role != WindRole::Rigid {
            let brushes = foliage.species.kind.brushes();
            let sample_p = if brushes {
                // Evaluate brushing against the lower stalk so the entire blade/frond bends smoothly from its root.
                add(sample.world_origin, [root_pivot[0], root_pivot[1], root_pivot[2] + (p[2] - root_pivot[2]).min(0.6)])
            } else {
                add(sample.world_origin, p)
            };
            for obs in obstacles {
                let obs_c = [obs.center_radius[0], obs.center_radius[1], obs.center_radius[2]];
                let radius = obs.center_radius[3];
                let strength = obs.velocity_strength[3].max(0.0);
                if radius <= 1e-4 || strength <= 1e-4 {
                    continue;
                }
                let diff = sub(sample_p, obs_c);
                let horiz = [diff[0], diff[1], 0.0];
                let dist = dot(horiz, horiz).sqrt();
                let vert = diff[2].abs();
                let influence_r = radius * 1.85;
                if dist < influence_r && vert < radius * 2.5 {
                    let t = (1.0 - dist / influence_r).clamp(0.0, 1.0);
                    let smooth = t * t * (3.0 - 2.0 * t);
                    let push_dir = if dist > 1e-4 {
                        scale(horiz, 1.0 / dist)
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let bend_pivot = if brushes { root_pivot } else { wc.pivot };
                    let flex = if brushes {
                        wc.trunk_flex.max(wc.branch_along)
                    } else {
                        wc.branch_along * (1.0 - 0.7 * wc.stiffness)
                    };
                    let brush_angle = (smooth * strength * flex * 1.15).clamp(0.0, 1.25);
                    let (bp, bn) = bend_point_around_pivot(
                        p,
                        n,
                        bend_pivot,
                        [0.0, 0.0, 1.0],
                        push_dir,
                        brush_angle,
                    );
                    p = bp;
                    n = bn;
                }
            }
        }

        places.push(p);
        normals.push(n);
        shake_out.push(shake);
        torn_out.push(torn);
    }

    BentFoliage {
        places,
        normals,
        shake: shake_out,
        torn: torn_out,
    }
}

/// Triangle edge-length, area distortion (%), and card-foot branch attachment drift (mm)
/// measured over a 26 m/s storm against the rest mesh.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StormDistortion {
    pub edge_p99_pct: f32,
    pub edge_max_pct: f32,
    pub area_p99_pct: f32,
    pub area_max_pct: f32,
    /// 99th-percentile drift (mm) between each twig/leaf card foot and its parent branch point.
    pub attach_p99_mm: f32,
    /// Worst-case drift (mm) between any twig/leaf card foot and its parent branch point (limit <= 5 mm).
    pub attach_max_mm: f32,
    /// True when edge/area distortion <= 5% AND worst card-foot attachment drift <= 5 mm.
    pub passed_5pct: bool,
}

/// Evaluates where a point `pt` rigidly attached to `branch_id` moves under `sample` (exact parent branch chain).
fn eval_branch_attach_point(
    foliage: &Foliage,
    branch_id: u16,
    pt: Vec3,
    sample: &WindSample,
) -> Vec3 {
    let wind_speed = dot(sample.velocity, sample.velocity).sqrt();
    if wind_speed <= 1e-4 || usize::from(branch_id) >= foliage.branches.len() {
        return pt;
    }
    let species_stiff = foliage.species.stiffness.clamp(0.1, 4.0);
    let instance_phase = hash_unit(sample.seed ^ 0x517C_C1B7);
    let wind_dir = scale(sample.velocity, 1.0 / wind_speed);

    let mut p = pt;
    let mut n = [0.0, 0.0, 1.0];
    let mut cur = branch_id as i32;
    let mut child_pivot = pt;
    let mut depth = 0usize;
    while cur >= 0 && (cur as usize) < foliage.branches.len() && depth < MAX_BRANCH_DEPTH {
        let bi = cur as usize;
        let br = foliage.branches[bi];
        if br.role != WindRole::Rigid {
            let (axis, br_len) = br.axis_and_length();
            let (base_hz, lag_s, max_rad, level_gain) = match br.level {
                0 => (0.34f32, 0.00f32, 0.42f32, 0.0155f32),
                1 => (0.72f32, 0.14f32, 0.58f32, 0.025f32),
                2 => (1.48f32, 0.25f32, 0.72f32, 0.036f32),
                _ => (2.25f32, 0.35f32, 0.80f32, 0.044f32),
            };
            let t_lvl = sample.time - lag_s;
            let phase_rad = (br.phase + instance_phase * 0.37 + bi as f32 * 0.013) * TAU;
            let wave_proj = dot(add(sample.world_origin, br.pivot), wind_dir) * 0.18;
            let gust_mod = 1.0
                + 0.30 * (t_lvl * base_hz * TAU * 0.5 - wave_proj + phase_rad).sin()
                + 0.14 * sample.gust_wave;
            let osc = (t_lvl * base_hz * TAU + phase_rad).sin()
                + 0.34 * (t_lvl * base_hz * 1.618 * TAU + phase_rad * 1.7).sin();
            let stiff_eff = (br.stiffness.max(0.22) * species_stiff).clamp(0.22, 4.0);
            let drag = br.drag.clamp(0.20, 2.0);
            let speed_eff = (wind_speed * drag).max(0.0);
            let steady = level_gain * (wind_speed.powf(1.16) * drag) / stiff_eff;
            let dyn_sw = level_gain * 0.42 * (speed_eff.powf(1.08) * gust_mod) * osc
                / (stiff_eff * (0.65 + br.damping));
            let lim = if br.role == WindRole::Hangs {
                (max_rad * 1.65).min(1.05)
            } else {
                max_rad
            };
            let mut angle = lim * ((steady + dyn_sw) / lim.max(0.05)).tanh();
            if br.level >= 1 && axis[2] > 0.65 {
                let t = ((axis[2] - 0.65) / 0.27).clamp(0.0, 1.0);
                let sm = t * t * (3.0 - 2.0 * t);
                angle *= 1.0 - 0.85 * sm;
            }
            let side = cross([0.0, 0.0, 1.0], wind_dir);
            let side_sway = 0.22 * (t_lvl * base_hz * 0.77 * TAU + phase_rad + 1.1).sin();
            let eff_wind = add(sample.velocity, scale(side, wind_speed * side_sway));
            let strain_cap = (0.024 * br_len.max(0.05) / br.radius.max(0.015)).clamp(0.04, 1.2);
            let angle_clamped = angle.clamp(-strain_cap, strain_cap);
            let s_eval = if br_len > 0.05 {
                dot(sub(child_pivot, br.pivot), axis).clamp(0.0, br_len)
            } else {
                br_len
            };
            let stiff_foot = if br.level == 0 { 0.30f32 } else { 0.0f32 };
            let (np, nn) = bend_cantilever(p, n, br.pivot, axis, br_len, eff_wind, angle_clamped, s_eval, stiff_foot);
            p = np;
            n = nn;
        }
        child_pivot = br.pivot;
        cur = br.parent;
        depth += 1;
    }
    p
}

/// Evaluates `mesh` across four phases of a 26 m/s storm and measures:
/// 1) triangle edge-length and area distortion (%) relative to rest geometry, and
/// 2) attachment drift (mm) between every twig/leaf card foot and the point of its parent branch.
pub fn measure_storm_distortion(mesh: &Mesh) -> StormDistortion {
    let mut edge_errs: Vec<f32> = Vec::new();
    let mut area_errs: Vec<f32> = Vec::new();
    let mut attach_errs_mm: Vec<f32> = Vec::new();

    for &t in &[0.0f32, 0.65, 1.35, 2.05] {
        let sample = WindSample {
            velocity: [26.0, 4.0, 0.0],
            mean_velocity: [22.0, 3.0, 0.0],
            time: t,
            gust_wave: 0.75,
            world_origin: [0.0; 3],
            seed: 42,
        };
        let bent = eval_wind_pose(mesh, &sample, &[]);
        for &[i0, i1, i2] in &mesh.triangles {
            let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
            if i0 >= mesh.corners.len() || i1 >= mesh.corners.len() || i2 >= mesh.corners.len() {
                continue;
            }
            let r0 = mesh.corners[i0].place;
            let r1 = mesh.corners[i1].place;
            let r2 = mesh.corners[i2].place;
            let b0 = bent.places[i0];
            let b1 = bent.places[i1];
            let b2 = bent.places[i2];
            for (ra, rb, ba, bb) in [(r0, r1, b0, b1), (r1, r2, b1, b2), (r2, r0, b2, b0)] {
                let lr = dot(sub(rb, ra), sub(rb, ra)).sqrt();
                if lr > 1e-4 {
                    let lb = dot(sub(bb, ba), sub(bb, ba)).sqrt();
                    edge_errs.push(((lb - lr).abs() / lr) * 100.0);
                }
            }
            let cr = cross(sub(r1, r0), sub(r2, r0));
            let ar = 0.5 * dot(cr, cr).sqrt();
            if ar > 1e-6 {
                let cb = cross(sub(b1, b0), sub(b2, b0));
                let ab = 0.5 * dot(cb, cb).sqrt();
                area_errs.push(((ab - ar).abs() / ar) * 100.0);
            }
        }
        // Check attachment drift (mm) at every foliage card/twig foot against its parent branch point!
        if let Some(fol) = &mesh.foliage {
            for (ci, wc) in fol.corners.iter().enumerate() {
                if ci >= mesh.corners.len() {
                    break;
                }
                let is_leaf = wc.level >= 3 || wc.leaf_flutter > 0.01;
                if !is_leaf {
                    continue;
                }
                let rest_p = mesh.corners[ci].place;
                let d_foot = sub(rest_p, wc.pivot);
                // Measure at card stem-foot corners (and verify distance preservation to moved branch anchor!).
                let rest_dist = dot(d_foot, d_foot).sqrt();
                let moved_branch_anchor = eval_branch_attach_point(fol, wc.branch_id, wc.pivot, &sample);
                let moved_vec = sub(bent.places[ci], moved_branch_anchor);
                let moved_dist = dot(moved_vec, moved_vec).sqrt();
                let drift_mm = if rest_dist < 1e-3 {
                    moved_dist * 1000.0
                } else {
                    (moved_dist - rest_dist).abs() * 1000.0
                };
                attach_errs_mm.push(drift_mm);
            }
        }
    }

    let stats = |mut v: Vec<f32>| -> (f32, f32) {
        if v.is_empty() {
            return (0.0, 0.0);
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let p99_idx = ((v.len() as f64 * 0.99).floor() as usize).min(v.len() - 1);
        (v[p99_idx], *v.last().unwrap_or(&0.0))
    };
    let (edge_p99_pct, edge_max_pct) = stats(edge_errs);
    let (area_p99_pct, area_max_pct) = stats(area_errs);
    let (attach_p99_mm, attach_max_mm) = stats(attach_errs_mm);
    StormDistortion {
        edge_p99_pct,
        edge_max_pct,
        area_p99_pct,
        area_max_pct,
        attach_p99_mm,
        attach_max_mm,
        passed_5pct: edge_p99_pct <= 5.0
            && area_p99_pct <= 5.0
            && edge_max_pct <= 5.0
            && area_max_pct <= 5.0
            && attach_max_mm <= 5.0,
    }
}

/// Deterministic MurmurHash3 finalizer (`aappleby/smhasher`, public domain) -> `[0, 1)`.
#[inline]
pub fn hash_unit(mut h: u32) -> f32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[inline]
pub fn quant_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub fn quant_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Packs a unit normal into signed 8-bit octahedral coordinates.
#[inline]
pub fn fold_oct_i8(n: Vec3) -> [i8; 2] {
    let sum = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let [x, y, z] = [n[0] / sum, n[1] / sum, n[2] / sum];
    let sign = |a: f32| if a >= 0.0 { 1.0 } else { -1.0 };
    let flat = if z >= 0.0 {
        [x, y]
    } else {
        [(1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)]
    };
    [
        (flat[0].clamp(-1.0, 1.0) * 127.0).round() as i8,
        (flat[1].clamp(-1.0, 1.0) * 127.0).round() as i8,
    ]
}

#[inline]
pub fn unfold_oct_i8(x: f32, y: f32) -> Vec3 {
    let z = 1.0 - x.abs() - y.abs();
    let back = (-z).max(0.0);
    let nx = x - if x >= 0.0 { back } else { -back };
    let ny = y - if y >= 0.0 { back } else { -back };
    normalize([nx, ny, z])
}

/// Compact IEEE 754 binary16 conversion for sub-millimetre stalk offsets in [`GpuWindCorner`].
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - exp);
        return sign | m as u16;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = i32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (f << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let bits = sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13);
    f32::from_bits(bits)
}

/// Does this `.glb` or `.gltf` say that wind moves it? Only its description is read, never its triangles.
/// A file that cannot be read says no: nothing can be drawn from it either.
pub fn carries_wind_map(path: &std::path::Path) -> bool {
    use std::io::Read;
    let description = || -> Option<Vec<u8>> {
        let mut file = std::fs::File::open(path).ok()?;
        let mut head = Vec::new();
        file.by_ref().take(20).read_to_end(&mut head).ok()?;
        let mut text = Vec::new();
        if head.len() == 20 && head.starts_with(b"glTF") {
            let long = u32::from_le_bytes(head[12..16].try_into().ok()?);
            file.take(long.into()).read_to_end(&mut text).ok()?;
        } else {
            text = head;
            file.read_to_end(&mut text).ok()?;
        }
        Some(text)
    };
    let json = description().and_then(|text| serde_json::from_slice::<serde_json::Value>(&text).ok());
    json.is_some_and(|json| !json["asset"]["extras"]["rendom"]["foliage"].is_null())
}
