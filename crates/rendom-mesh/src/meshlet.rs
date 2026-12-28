//! Dynamic Cluster-LOD / Meshlet hierarchy for static [`Mesh`] geometry.
//!
//! Partitions each [`Part`] of a [`Mesh`] independently into GPU-ready 64-triangle / 64-vertex
//! meshlets (strictly preserving part and material boundaries), builds a seamless multi-level
//! Cluster-LOD DAG with boundary-locked crease-preserving simplification, computes exact
//! bounding spheres and backface normal cones per cluster, and provides a screen-space
//! geometric-error selector (`<= 0.5 px`) with frustum and backface-cone culling.
//!
//! # Attribution & Licensing (MIT / Apache-2.0)
//!
//! Built on top of the `meshopt` Rust crate (`v0.7.0`, MIT License) wrapping `zeux/meshoptimizer`
//! (MIT License, Copyright (c) 2016-2026 Arseny Kapoulkine).
//!
//! The Cluster-LOD DAG construction (`lock_boundary`, monotonic group bounds merging, DAG-cut
//! visibility condition, and rotationally invariant screen-space error projection) is adapted from:
//! - Project: `zeux/meshoptimizer` (via `meshopt` crate `0.7.0`, crates.io checksum `a403c16e3ca5752600e1d4c5ba3ba2a6496f407ded66e767f05279514363f461`)
//! - Path: `vendor/demo/clusterlod.h` and `vendor/src/meshletutils.cpp`
//! - Licence: MIT License
//!
//! Parallelized per part and per simplification group with `rayon` (MIT / Apache-2.0).

use crate::{Corner, Mesh, Part};
use bytemuck::{Pod, Zeroable};
use meshopt::{
    ClodBounds, ClodGroup, PositionDataAdapter, RadiusDataAdapter, SimplifyOptions, SimplifyVertex,
    VertexDataAdapter,
};
use rayon::prelude::*;
use rendom_core::Camera;
use rendom_core::math::{Turn, UPRIGHT, Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub};
use serde::{Deserialize, Serialize};
use std::mem;
use std::time::Instant;

/// Version of the resolved library used to prepare meshlets.
pub const MESHOPT_VERSION: &str = env!("RENDOM_MESHOPT_VERSION");

/// Default maximum unique vertices per meshlet (fits 64-thread mesh shader workgroups).
pub const MAX_MESHLET_VERTICES: usize = 64;

/// Default maximum triangles per meshlet (divisible by 4, fits 64-primitive mesh shader groups).
pub const MAX_MESHLET_TRIANGLES: usize = 64;

/// Flag bit in [`MeshletDesc::lod_level_flags`] indicating the owning part is alpha-cut (`Part::cut`).
pub const MESHLET_FLAG_CUT: u32 = 1 << 0;

/// Flag bit in [`MeshletDesc::lod_level_flags`] indicating a valid backface culling cone (`cutoff < 1.0`).
pub const MESHLET_FLAG_HAS_CONE: u32 = 1 << 1;

/// BVH branching factor passed to `meshopt::clod_build_hierarchy`.
const BVH_NODE_WIDTH: usize = 8;

/// Conservative safety margin added to backface cone cutoff to prevent f32 grazing false culls.
const CONE_CUTOFF_EPS: f32 = 1e-4;

/// Relative safety factor on bounding sphere radii to guarantee exact containment under f32 rounding.
const SPHERE_RADIUS_EPS: f32 = 1e-6;

/// Configuration for building a [`MeshletHierarchy`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshletConfig {
    /// Maximum unique vertices per meshlet (`3..=256`, default `64`).
    pub max_vertices: usize,
    /// Minimum triangles per meshlet before spatial splitting (`4..=max_triangles`, divisible by 4, default `20`).
    pub min_triangles: usize,
    /// Maximum triangles per meshlet (`4..=512`, divisible by 4, default `64`).
    pub max_triangles: usize,
    /// Cone-orientation clustering weight in `[0.0, 1.0]` (default `0.0` for minimal group boundary
    /// perimeter and tightest LOD spheres, matching `zeux/meshoptimizer` `clusterlod.h`).
    pub cone_weight: f32,
    /// Bounding-sphere split factor for `meshopt::build_meshlets_flex` (default `2.0`).
    pub split_factor: f32,
    /// Target number of clusters grouped together for each simplification step (default `16`).
    pub partition_size: usize,
    /// Maximum number of LOD levels to generate (`1..=24`, default `16`).
    /// Level 0 is original geometry (100%); each level targets `simplify_ratio` of the previous (~50%, 25%, 12.5%, ...)
    /// until the part collapses to a single root cluster or reaches `max_levels`.
    pub max_levels: usize,
    /// Target triangle ratio per LOD step (default `0.5`).
    pub simplify_ratio: f32,
    /// Maximum kept triangle ratio before a group is considered stuck and marked terminal (default `0.85`).
    pub simplify_threshold: f32,
    /// Attribute weight for unit vertex normals in normalized `[0, 1]` group space (default `0.05`).
    /// Guides QEM to preserve silhouette curvature and sharp stone chamfers while keeping reported error
    /// proportional to true geometric deviation.
    pub normal_weight: f32,
    /// Attribute weight for texture UVs in normalized `[0, 1]` group space (default `0.05`).
    pub uv_weight: f32,
    /// Protect UV seams with `SimplifyVertex::Protect` during permissive simplification (default `true`).
    pub protect_uv_seams: bool,
    /// Also strictly lock normal-crease discontinuities (`< crease_cos_threshold`) against permissive
    /// cross-seam collapse even at coarse distant LODs (default `false`; normals are still preserved
    /// by `normal_weight` QEM so chamfers never melt above `0.5 px`).
    pub protect_creases: bool,
    /// Cosine threshold below which split normals at the same position are considered a sharp crease
    /// when `protect_creases` is enabled (default `cos(15 deg) ~= 0.9659`).
    pub crease_cos_threshold: f32,
    /// Enable `SimplifyOptions::PreserveFolds` (default `false`, matching `meshopt::clod_default_config`).
    pub preserve_folds: bool,
    /// Optional edge-length error cap multiplier (default `0.0` disabled; adapted from
    /// `zeux/meshoptimizer` `clodConfig::simplify_error_edge_limit`, MIT).
    pub error_edge_limit: f32,
    /// Allow sloppy simplification as a fallback when topology-preserving simplification gets stuck
    /// on coarse distant groups, with conservatively amplified error (default `true`).
    pub allow_sloppy_fallback: bool,
    /// Error multiplier applied when sloppy fallback is used (default `2.0`).
    pub sloppy_error_factor: f32,
    /// Previous-error multiplier when merging monotonic group errors (default `1.0`).
    pub error_merge_previous: f32,
    /// Additive error margin when merging monotonic group errors (default `0.0`).
    pub error_merge_additive: f32,
    /// `meshopt::optimize_meshlet_level` compression/locality level (`0..=9`, default `1`).
    pub optimize_level: u8,
}

impl Default for MeshletConfig {
    fn default() -> Self {
        Self {
            max_vertices: MAX_MESHLET_VERTICES,
            min_triangles: 20,
            max_triangles: MAX_MESHLET_TRIANGLES,
            cone_weight: 0.0,
            split_factor: 2.0,
            partition_size: 16,
            max_levels: 16,
            simplify_ratio: 0.5,
            simplify_threshold: 0.85,
            normal_weight: 0.05,
            uv_weight: 0.05,
            protect_uv_seams: true,
            protect_creases: false,
            crease_cos_threshold: 15.0f32.to_radians().cos(),
            preserve_folds: false,
            error_edge_limit: 0.0,
            allow_sloppy_fallback: true,
            sloppy_error_factor: 2.0,
            error_merge_previous: 1.0,
            error_merge_additive: 0.0,
            optimize_level: 1,
        }
    }
}

impl MeshletConfig {
    fn validated(mut self) -> Self {
        self.max_vertices = self.max_vertices.clamp(3, 256);
        self.max_triangles = (self.max_triangles.clamp(4, 512) / 4) * 4;
        self.min_triangles = (self.min_triangles.clamp(4, self.max_triangles) / 4) * 4;
        self.cone_weight = self.cone_weight.clamp(0.0, 1.0);
        self.split_factor = self.split_factor.max(0.0);
        self.partition_size = self.partition_size.max(2);
        self.max_levels = self.max_levels.clamp(1, 24);
        self.simplify_ratio = self.simplify_ratio.clamp(0.1, 0.9);
        self.simplify_threshold = self.simplify_threshold.clamp(self.simplify_ratio + 0.05, 0.99);
        self.normal_weight = self.normal_weight.max(0.0);
        self.uv_weight = self.uv_weight.max(0.0);
        self.error_edge_limit = self.error_edge_limit.max(0.0);
        self.sloppy_error_factor = self.sloppy_error_factor.max(1.0);
        self.error_merge_previous = self.error_merge_previous.max(1.0);
        self.error_merge_additive = self.error_merge_additive.max(0.0);
        self.optimize_level = self.optimize_level.min(9);
        self
    }
}

/// GPU-ready packed meshlet vertex (48 bytes = 3 x 16-byte groups, `std430` / Slang scalar compatible).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MeshletVertex {
    /// `[x, y, z, u]` — position in mesh space (metres) + texture coordinate `u`.
    pub place_u: [f32; 4],
    /// `[nx, ny, nz, v]` — unit outward normal + texture coordinate `v`.
    pub normal_v: [f32; 4],
    /// `[r, g, b, a]` — linear vertex colour multiplier.
    pub colour: [f32; 4],
}

impl From<&Corner> for MeshletVertex {
    #[inline]
    fn from(c: &Corner) -> Self {
        Self {
            place_u: [c.place[0], c.place[1], c.place[2], c.uv[0]],
            normal_v: [c.normal[0], c.normal[1], c.normal[2], c.uv[1]],
            colour: c.colour,
        }
    }
}

impl MeshletVertex {
    #[inline]
    pub fn place(&self) -> Vec3 {
        [self.place_u[0], self.place_u[1], self.place_u[2]]
    }

    #[inline]
    pub fn normal(&self) -> Vec3 {
        [self.normal_v[0], self.normal_v[1], self.normal_v[2]]
    }

    #[inline]
    pub fn uv(&self) -> [f32; 2] {
        [self.place_u[3], self.normal_v[3]]
    }
}

/// GPU-ready packed descriptor for a single meshlet (`<= 64` vertices, `<= 64` triangles).
///
/// Layout: **80 bytes** (`5 x 16`-byte groups), matching Rust `repr(C)`, Slang scalar, and Vulkan `std430`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct MeshletDesc {
    /// Bounding sphere in object space: `[center_x, center_y, center_z, radius]` (metres).
    pub sphere: [f32; 4],
    /// Backface cone apex in object space and cluster object-space geometric error:
    /// `[apex_x, apex_y, apex_z, error]` (metres).
    pub cone_apex_error: [f32; 4],
    /// Backface normal cone unit axis and perspective cutoff (`sin(half_angle)`, `>= 1.0` disables cone culling):
    /// `[axis_x, axis_y, axis_z, cutoff]`.
    pub cone_axis_cutoff: [f32; 4],
    /// Offset in `u32` elements into [`MeshletBuffers::meshlet_vertices`].
    pub vertex_offset: u32,
    /// Byte offset into [`MeshletBuffers::meshlet_triangles`] (4-byte aligned, 3 bytes per triangle).
    pub triangle_offset: u32,
    /// Owning [`ClusterGroupDesc`] index in [`MeshletBuffers::groups`].
    pub group_index: u32,
    /// More refined [`ClusterGroupDesc`] that simplified into this meshlet, or `-1` for LOD 0 original geometry.
    pub refined_group: i32,
    /// Part index in [`Mesh::parts`] (every meshlet belongs to strictly one part).
    pub part_index: u32,
    /// Material index in [`Mesh::materials`] (every meshlet has strictly one material).
    pub material_index: u32,
    /// Low 16 bits: `vertex_count`; high 16 bits: `triangle_count`.
    pub vertex_triangle_counts: u32,
    /// Low 16 bits: `lod_level`; high 16 bits: flags ([`MESHLET_FLAG_CUT`], [`MESHLET_FLAG_HAS_CONE`]).
    pub lod_level_flags: u32,
}

impl MeshletDesc {
    #[inline]
    pub fn center(&self) -> Vec3 {
        [self.sphere[0], self.sphere[1], self.sphere[2]]
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        self.sphere[3]
    }

    #[inline]
    pub fn cone_apex(&self) -> Vec3 {
        [self.cone_apex_error[0], self.cone_apex_error[1], self.cone_apex_error[2]]
    }

    /// Object-space geometric error (metres) of this cluster's simplified representation (`0.0` for LOD 0).
    #[inline]
    pub fn error(&self) -> f32 {
        self.cone_apex_error[3]
    }

    #[inline]
    pub fn cone_axis(&self) -> Vec3 {
        [self.cone_axis_cutoff[0], self.cone_axis_cutoff[1], self.cone_axis_cutoff[2]]
    }

    #[inline]
    pub fn cone_cutoff(&self) -> f32 {
        self.cone_axis_cutoff[3]
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_triangle_counts & 0xFFFF
    }

    #[inline]
    pub fn triangle_count(&self) -> u32 {
        (self.vertex_triangle_counts >> 16) & 0xFFFF
    }

    #[inline]
    pub fn lod_level(&self) -> u32 {
        self.lod_level_flags & 0xFFFF
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        (self.lod_level_flags >> 16) & 0xFFFF
    }

    #[inline]
    pub fn is_cut(&self) -> bool {
        (self.flags() & MESHLET_FLAG_CUT) != 0
    }

    #[inline]
    pub fn has_backface_cone(&self) -> bool {
        (self.flags() & MESHLET_FLAG_HAS_CONE) != 0 && self.cone_cutoff() < 1.0
    }
}

/// GPU-ready simplification group in the Cluster-LOD DAG.
///
/// Layout: **32 bytes** (`2 x 16`-byte groups), matching Rust `repr(C)`, Slang scalar, and Vulkan `std430`.
///
/// DAG-cut rule (adapted from `zeux/meshoptimizer` `vendor/demo/clusterlod.h`, MIT):
/// A meshlet `m` in group `g = groups[m.group_index]` is rendered if and only if:
/// 1. `projected_error(g.simplified_sphere, g.simplified_error) > max_pixel_error`
///    (coarser representation is too inaccurate; terminal groups have `simplified_error = f32::MAX`), AND
/// 2. `m.refined_group < 0` OR `projected_error(groups[m.refined_group].simplified) <= max_pixel_error`
///    (original geometry or finer group's simplification error is within tolerance).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ClusterGroupDesc {
    /// Conservative merged bounding sphere of the group in object space: `[cx, cy, cz, radius]` (metres).
    pub simplified_sphere: [f32; 4],
    /// Monotonic object-space error (metres) of simplifying this group (`f32::MAX` for terminal groups).
    pub simplified_error: f32,
    /// First meshlet index in [`MeshletBuffers::meshlets`] owned by this group.
    pub first_meshlet: u32,
    /// Number of meshlets owned by this group.
    pub meshlet_count: u32,
    /// DAG depth (`0` = finest/original geometry, increasing toward coarser levels).
    pub lod_level: u32,
}

impl ClusterGroupDesc {
    #[inline]
    pub fn center(&self) -> Vec3 {
        [self.simplified_sphere[0], self.simplified_sphere[1], self.simplified_sphere[2]]
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        self.simplified_sphere[3]
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        !self.simplified_error.is_finite() || self.simplified_error >= f32::MAX * 0.5
    }
}

/// GPU-ready spatial BVH node over [`ClusterGroupDesc`] for fast frustum and error culling.
///
/// Layout: **32 bytes** (`2 x 16`-byte groups), matching `meshopt::ClodNode` and Vulkan `std430`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ClusterBvhNode {
    /// Conservative bounding sphere enclosing the subtree: `[cx, cy, cz, radius]` (metres).
    pub sphere: [f32; 4],
    /// Maximum `simplified_error` across all groups in this subtree (`f32::MAX` if any group is terminal).
    pub max_error: f32,
    /// Leaf node: global index into [`MeshletBuffers::groups`]; internal node: `-1`.
    pub group_index: i32,
    /// Internal node: first child index in [`MeshletBuffers::bvh_nodes`].
    pub child_offset: u32,
    /// Internal node: number of children (`<= 8`).
    pub child_count: u32,
}

impl ClusterBvhNode {
    #[inline]
    pub fn center(&self) -> Vec3 {
        [self.sphere[0], self.sphere[1], self.sphere[2]]
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        self.sphere[3]
    }
}

/// Vulkan-compatible `VkDrawIndexedIndirectCommand` (20 bytes) for indirect draw fallback paths
/// alongside `VK_EXT_mesh_shader` task/mesh shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// Contiguous GPU-uploadable storage buffers for a [`MeshletHierarchy`].
///
/// Every slice can be cast directly to `&[u8]` via `bytemuck::cast_slice` for Vulkan SSBO / vertex
/// buffer uploads with zero layout conversion.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeshletBuffers {
    /// Packed vertex buffer (`48 B` per vertex, 1:1 with source `Mesh::corners`).
    #[serde(skip)]
    pub vertices: Vec<MeshletVertex>,
    /// Global vertex indices referenced by meshlets (`meshlet.vertex_offset..+vertex_count`).
    pub meshlet_vertices: Vec<u32>,
    /// Local micro-indices (`0..max_vertices-1`), 3 bytes per triangle, 4-byte padded per meshlet.
    pub meshlet_triangles: Vec<u8>,
    /// All meshlet descriptors across all parts and LOD levels (`80 B` each).
    pub meshlets: Vec<MeshletDesc>,
    /// All Cluster-LOD groups (`32 B` each).
    pub groups: Vec<ClusterGroupDesc>,
    /// Spatial BVH forest over groups for accelerated frustum + LOD culling (`32 B` each).
    pub bvh_nodes: Vec<ClusterBvhNode>,
    /// Root indices into [`Self::bvh_nodes`] (one per part per DAG level).
    pub bvh_roots: Vec<u32>,
}

impl MeshletBuffers {
    /// Total GPU buffer footprint in bytes across all meshlet buffers (excluding base vertex buffer).
    pub fn meshlet_bytes(&self) -> usize {
        self.meshlet_vertices.len() * mem::size_of::<u32>()
            + self.meshlet_triangles.len()
            + self.meshlets.len() * mem::size_of::<MeshletDesc>()
            + self.groups.len() * mem::size_of::<ClusterGroupDesc>()
            + self.bvh_nodes.len() * mem::size_of::<ClusterBvhNode>()
            + self.bvh_roots.len() * mem::size_of::<u32>()
    }

    /// Total GPU buffer footprint in bytes including the packed vertex buffer.
    pub fn total_bytes(&self) -> usize {
        self.vertices.len() * mem::size_of::<MeshletVertex>() + self.meshlet_bytes()
    }

    /// Raw byte view of `vertices` for Vulkan buffer upload.
    pub fn vertices_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.vertices)
    }

    /// Raw byte view of `meshlets` for Vulkan SSBO upload.
    pub fn meshlets_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.meshlets)
    }

    /// Raw byte view of `groups` for Vulkan SSBO upload.
    pub fn groups_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.groups)
    }

    /// Raw byte view of `bvh_nodes` for Vulkan SSBO upload.
    pub fn bvh_nodes_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.bvh_nodes)
    }

    /// Raw byte view of `meshlet_vertices` for Vulkan SSBO upload.
    pub fn meshlet_vertices_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.meshlet_vertices)
    }

    /// Raw byte view of `meshlet_triangles` for Vulkan SSBO upload.
    pub fn meshlet_triangles_bytes(&self) -> &[u8] {
        &self.meshlet_triangles
    }
}

/// Summary statistics for one LOD level across the entire [`MeshletHierarchy`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClusterLodLevel {
    pub level: u32,
    pub group_count: usize,
    pub meshlet_count: usize,
    pub triangle_count: usize,
    pub vertex_ref_count: usize,
    /// Smallest finite non-terminal `simplified_error` at this level (metres; `0.0` if none).
    pub min_error: f32,
    /// Largest finite non-terminal `simplified_error` at this level (metres; `0.0` if none).
    pub max_error: f32,
    /// Triangle count at this level divided by LOD 0 triangle count.
    pub triangle_ratio: f32,
}

/// Index ranges owned by one source [`Part`] inside [`MeshletHierarchy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartMeshletRange {
    pub part_index: u32,
    pub material_index: u32,
    pub node: String,
    pub cut: bool,
    pub first_group: u32,
    pub group_count: u32,
    pub first_meshlet: u32,
    pub meshlet_count: u32,
    pub lod_levels: u32,
    pub lod0_triangles: usize,
}

/// Object-to-world placement transform for a [`MeshletHierarchy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshTransform {
    /// World-space translation applied after rotation and scale (metres).
    pub translation: Vec3,
    /// Unit quaternion `[x, y, z, w]` rotating local axes into world axes.
    pub rotation: Turn,
    /// Per-axis scale applied in local space before rotation.
    pub scale: Vec3,
}

impl Default for MeshTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl MeshTransform {
    pub const IDENTITY: Self = Self {
        translation: [0.0; 3],
        rotation: UPRIGHT,
        scale: [1.0; 3],
    };

    /// Fits a mesh with local `bounds = [min, max]` into a RENDOM scene object box centred at `at`
    /// with full extents `size` and orientation `rotation` (matching `Build::Mesh` placement).
    pub fn fit_box(bounds: [Vec3; 2], at: Vec3, size: Vec3, rotation: Turn) -> Self {
        let local_mid = [
            0.5 * (bounds[0][0] + bounds[1][0]),
            0.5 * (bounds[0][1] + bounds[1][1]),
            0.5 * (bounds[0][2] + bounds[1][2]),
        ];
        let local_size = [
            bounds[1][0] - bounds[0][0],
            bounds[1][1] - bounds[0][1],
            bounds[1][2] - bounds[0][2],
        ];
        let s = std::array::from_fn(|i| {
            if local_size[i].abs() > 1e-9 {
                size[i] / local_size[i]
            } else {
                1.0
            }
        });
        let scaled_mid = [local_mid[0] * s[0], local_mid[1] * s[1], local_mid[2] * s[2]];
        let rotated_mid = rotate(rotation, scaled_mid);
        let translation = sub(at, rotated_mid);
        Self {
            translation,
            rotation,
            scale: s,
        }
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let scaled = [p[0] * self.scale[0], p[1] * self.scale[1], p[2] * self.scale[2]];
        add(self.translation, rotate(self.rotation, scaled))
    }

    #[inline]
    pub fn max_abs_scale(&self) -> f32 {
        self.scale[0].abs().max(self.scale[1].abs()).max(self.scale[2].abs())
    }

    /// Returns `Some(uniform_scale)` when all three scale axes are positive and equal within `1e-3`,
    /// which preserves triangle normals and backface cone geometry exactly in object space.
    #[inline]
    pub fn uniform_positive_scale(&self) -> Option<f32> {
        let [sx, sy, sz] = self.scale;
        if sx <= 0.0 || sy <= 0.0 || sz <= 0.0 {
            return None;
        }
        let max_s = sx.max(sy).max(sz);
        let min_s = sx.min(sy).min(sz);
        ((max_s - min_s) <= 1e-3 * max_s).then_some(max_s)
    }

    /// Transforms a world-space point back into local object space (valid when all scale axes are non-zero).
    #[inline]
    pub fn inverse_transform_point(&self, world_p: Vec3) -> Option<Vec3> {
        if self.scale.iter().any(|s| s.abs() < 1e-12) {
            return None;
        }
        let unrotated = rotate_back(self.rotation, sub(world_p, self.translation));
        Some([
            unrotated[0] / self.scale[0],
            unrotated[1] / self.scale[1],
            unrotated[2] / self.scale[2],
        ])
    }

    #[inline]
    pub fn transform_sphere(&self, center: Vec3, radius: f32) -> (Vec3, f32) {
        (self.transform_point(center), radius * self.max_abs_scale())
    }
}

/// Options controlling runtime LOD selection and culling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectOptions {
    /// Enable camera frustum culling on BVH nodes and meshlets (default `true`).
    pub frustum_cull: bool,
    /// Enable backface normal-cone culling on surviving meshlets (default `true`).
    pub backface_cull: bool,
    /// Allow backface cone culling on alpha-cut (`Part::cut`) parts (default `false` so thin foliage stays two-sided).
    pub backface_cull_cut_parts: bool,
    /// Positive near plane distance in metres (default `0.05`).
    pub near_plane: f32,
    /// Positive far plane distance in metres (default `f32::INFINITY`).
    pub far_plane: f32,
}

impl Default for SelectOptions {
    fn default() -> Self {
        Self {
            frustum_cull: true,
            backface_cull: true,
            backface_cull_cut_parts: false,
            near_plane: 0.05,
            far_plane: f32::INFINITY,
        }
    }
}

/// Output of [`MeshletHierarchy::select_lod_clusters`].
#[derive(Debug, Clone, Default)]
pub struct SelectionResult {
    /// Indices into [`MeshletBuffers::meshlets`] selected for rendering.
    pub selected_meshlets: Vec<u32>,
    /// Total triangles across all `selected_meshlets`.
    pub active_triangles: usize,
    /// Total LOD 0 triangles in the full mesh.
    pub lod0_triangles: usize,
    /// Number of DAG-cut meshlets rejected by frustum culling (excludes whole-BVH-subtree prunes).
    pub frustum_culled_meshlets: usize,
    /// Number of frustum-visible DAG-cut meshlets rejected by backface cone culling.
    pub backface_culled_meshlets: usize,
    /// Count of BVH nodes visited during selection.
    pub bvh_nodes_visited: usize,
    /// Selected meshlets broken down by LOD level.
    pub per_level_meshlets: Vec<usize>,
    /// Selected triangles broken down by LOD level.
    pub per_level_triangles: Vec<usize>,
}

impl SelectionResult {
    /// Active triangle reduction ratio (`lod0_triangles / active_triangles`, or `f32::INFINITY` if 0 active).
    pub fn reduction_factor(&self) -> f32 {
        if self.active_triangles == 0 {
            if self.lod0_triangles == 0 { 1.0 } else { f32::INFINITY }
        } else {
            self.lod0_triangles as f32 / self.active_triangles as f32
        }
    }
}

/// High-level diagnostic summary of a [`MeshletHierarchy`].
#[derive(Debug, Clone)]
pub struct MeshletSummary {
    pub build_seconds: f64,
    pub parts: usize,
    pub levels: usize,
    pub total_groups: usize,
    pub total_meshlets: usize,
    pub lod0_triangles: usize,
    pub total_triangles_all_lods: usize,
    pub meshlet_bytes: usize,
    pub total_bytes: usize,
}

/// Complete Cluster-LOD / Meshlet hierarchy for a static [`Mesh`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshletHierarchy {
    pub config: MeshletConfig,
    pub buffers: MeshletBuffers,
    pub levels: Vec<ClusterLodLevel>,
    pub parts: Vec<PartMeshletRange>,
    /// Local bounding box of the source mesh `[min, max]`.
    pub bounds: [Vec3; 2],
    /// Total valid LOD 0 triangles across all parts.
    pub lod0_triangles: usize,
    /// Wall-clock build time in seconds.
    pub build_seconds: f64,
}

impl MeshletHierarchy {
    /// Builds a Cluster-LOD meshlet hierarchy for a static [`Mesh`] using `config`.
    ///
    /// For multi-moment meshes (`!mesh.moments.is_empty()`), builds moment `0`; use
    /// [`Self::build_moment`] to build a specific moment.
    pub fn build(mesh: &Mesh, config: MeshletConfig) -> Self {
        Self::build_moment(mesh, 0, config)
    }

    /// Builds a Cluster-LOD meshlet hierarchy for a specific moment (or the sole static form when
    /// `mesh.moments` is empty).
    pub fn build_moment(mesh: &Mesh, moment_index: usize, config: MeshletConfig) -> Self {
        let start = Instant::now();
        let config = config.validated();

        let vertices: Vec<MeshletVertex> = mesh.corners.par_iter().map(MeshletVertex::from).collect();
        if mesh.triangles.is_empty() || mesh.corners.is_empty() {
            return Self {
                config,
                buffers: MeshletBuffers {
                    vertices,
                    ..MeshletBuffers::default()
                },
                levels: Vec::new(),
                parts: Vec::new(),
                bounds: mesh.bounds,
                lod0_triangles: 0,
                build_seconds: start.elapsed().as_secs_f64(),
            };
        }

        // Determine active part list (respecting moment boundaries if present).
        let moment_range = if let Some(m) = mesh.moments.get(moment_index) {
            m.first..(m.first + m.count)
        } else {
            0..(mesh.triangles.len() as u32)
        };

        let synthetic_part;
        let active_parts: Vec<(u32, &Part)> = if mesh.parts.is_empty() {
            synthetic_part = Part {
                node: "mesh".to_owned(),
                material: 0,
                first: moment_range.start,
                count: moment_range.end - moment_range.start,
                cut: false,
            };
            vec![(0, &synthetic_part)]
        } else {
            mesh.parts
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.count > 0 && p.first >= moment_range.start && (p.first + p.count) <= moment_range.end
                })
                .map(|(idx, p)| (idx as u32, p))
                .collect()
        };

        // Prepare shared read-only vertex arrays for meshopt across all parallel workers.
        let shared = SharedMeshData::new(&mesh.corners, &mesh.patterns, config);

        // Build each part's Cluster-LOD DAG independently in parallel (strictly preserving part/material boundaries!).
        let part_outputs: Vec<PartBuildOutput> = active_parts
            .par_iter()
            .filter_map(|&(part_index, part)| {
                build_part_dag(mesh, part_index, part, &shared, config)
            })
            .collect();

        // Merge all part outputs deterministically into contiguous GPU buffers.
        let mut buffers = MeshletBuffers {
            vertices,
            ..MeshletBuffers::default()
        };
        let mut part_ranges = Vec::with_capacity(part_outputs.len());
        let mut max_levels_seen = 0usize;
        let mut lod0_triangles = 0usize;

        for out in part_outputs {
            let group_base = buffers.groups.len() as u32;
            let meshlet_base = buffers.meshlets.len() as u32;
            let mvert_base = buffers.meshlet_vertices.len() as u32;
            let mtri_base = buffers.meshlet_triangles.len() as u32;
            let bvh_base = buffers.bvh_nodes.len() as u32;

            buffers.meshlet_vertices.extend_from_slice(&out.meshlet_vertices);
            buffers.meshlet_triangles.extend_from_slice(&out.meshlet_triangles);

            for mut g in out.groups {
                g.first_meshlet += meshlet_base;
                buffers.groups.push(g);
            }
            for mut m in out.meshlets {
                m.vertex_offset += mvert_base;
                m.triangle_offset += mtri_base;
                m.group_index += group_base;
                if m.refined_group >= 0 {
                    m.refined_group += group_base as i32;
                }
                buffers.meshlets.push(m);
            }
            for mut node in out.bvh_nodes {
                if node.group_index >= 0 {
                    node.group_index += group_base as i32;
                } else {
                    node.child_offset += bvh_base;
                }
                buffers.bvh_nodes.push(node);
            }
            for root in out.bvh_roots {
                buffers.bvh_roots.push(root + bvh_base);
            }

            max_levels_seen = max_levels_seen.max(out.lod_levels as usize);
            lod0_triangles += out.lod0_triangles;

            part_ranges.push(PartMeshletRange {
                part_index: out.part_index,
                material_index: out.material_index,
                node: out.node,
                cut: out.cut,
                first_group: group_base,
                group_count: out.group_count,
                first_meshlet: meshlet_base,
                meshlet_count: out.meshlet_count,
                lod_levels: out.lod_levels,
                lod0_triangles: out.lod0_triangles,
            });
        }

        let levels = summarize_levels(&buffers.groups, &buffers.meshlets, max_levels_seen, lod0_triangles);
        let build_seconds = start.elapsed().as_secs_f64();

        Self {
            config,
            buffers,
            levels,
            parts: part_ranges,
            bounds: mesh.bounds,
            lod0_triangles,
            build_seconds,
        }
    }

    /// Returns a compact summary of the hierarchy.
    pub fn summary(&self) -> MeshletSummary {
        let total_triangles_all_lods: usize =
            self.buffers.meshlets.iter().map(|m| m.triangle_count() as usize).sum();
        MeshletSummary {
            build_seconds: self.build_seconds,
            parts: self.parts.len(),
            levels: self.levels.len(),
            total_groups: self.buffers.groups.len(),
            total_meshlets: self.buffers.meshlets.len(),
            lod0_triangles: self.lod0_triangles,
            total_triangles_all_lods,
            meshlet_bytes: self.buffers.meshlet_bytes(),
            total_bytes: self.buffers.total_bytes(),
        }
    }

    /// Returns the global vertex indices (`[v0, v1, v2]`) for every triangle in meshlet `meshlet_idx`.
    pub fn meshlet_triangles_iter(&self, meshlet_idx: usize) -> impl Iterator<Item = [u32; 3]> + '_ {
        let desc = self.buffers.meshlets[meshlet_idx];
        let v_start = desc.vertex_offset as usize;
        let v_end = v_start + desc.vertex_count() as usize;
        let verts = &self.buffers.meshlet_vertices[v_start..v_end];

        let t_start = desc.triangle_offset as usize;
        let t_count = desc.triangle_count() as usize;
        let tris = &self.buffers.meshlet_triangles[t_start..t_start + t_count * 3];

        tris.as_chunks::<3>()
            .0
            .iter()
            .map(move |t| [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]])
    }

    /// Selects the coarsest crack-free set of meshlets whose projected screen-space error is
    /// `<= max_pixel_error` (e.g. `0.5` px), applying camera frustum and backface cone culling.
    ///
    /// Assumes the mesh is placed at [`MeshTransform::IDENTITY`] in world space and uses a `16:9`
    /// aspect ratio (`1920x1080` etc.) computed from `viewport_width / viewport_height`.
    pub fn select_lod_clusters(
        &self,
        camera: &Camera,
        viewport_width: u32,
        viewport_height: u32,
        max_pixel_error: f32,
    ) -> SelectionResult {
        self.select_lod_clusters_with_transform(
            camera,
            &MeshTransform::IDENTITY,
            viewport_width,
            viewport_height,
            max_pixel_error,
            SelectOptions::default(),
        )
    }

    /// Selects meshlets with an explicit world placement [`MeshTransform`] and [`SelectOptions`].
    pub fn select_lod_clusters_with_transform(
        &self,
        camera: &Camera,
        transform: &MeshTransform,
        viewport_width: u32,
        viewport_height: u32,
        max_pixel_error: f32,
        options: SelectOptions,
    ) -> SelectionResult {
        let level_count = self.levels.len();
        let mut result = SelectionResult {
            lod0_triangles: self.lod0_triangles,
            per_level_meshlets: vec![0; level_count],
            per_level_triangles: vec![0; level_count],
            ..SelectionResult::default()
        };
        if self.buffers.meshlets.is_empty() || viewport_width == 0 || viewport_height == 0 {
            return result;
        }

        let aspect = viewport_width as f32 / viewport_height as f32;
        let frustum = Frustum::from_camera(camera, aspect, options.near_plane, options.far_plane);
        let max_scale = transform.max_abs_scale();
        // Backface cone culling in object space is exact when scale is positive & uniform.
        let camera_obj = if options.backface_cull && transform.uniform_positive_scale().is_some() {
            transform.inverse_transform_point(camera.pos)
        } else {
            None
        };
        let threshold = max_pixel_error.max(0.0);

        let mut stack: Vec<u32> = Vec::with_capacity(64);
        for &root in &self.buffers.bvh_roots {
            stack.push(root);
        }

        while let Some(node_idx) = stack.pop() {
            result.bvh_nodes_visited += 1;
            let node = &self.buffers.bvh_nodes[node_idx as usize];
            let (world_center, world_radius) = transform.transform_sphere(node.center(), node.radius());

            if options.frustum_cull && !frustum.intersects_sphere(world_center, world_radius) {
                continue;
            }

            let node_error = projected_pixel_error(
                camera,
                world_center,
                world_radius,
                scale_error(node.max_error, max_scale),
                viewport_height,
                options.near_plane,
            );
            if node_error <= threshold {
                continue;
            }

            if node.group_index >= 0 {
                let g_idx = node.group_index as usize;
                let group = &self.buffers.groups[g_idx];
                let (gc, gr) = transform.transform_sphere(group.center(), group.radius());
                let g_err = projected_pixel_error(
                    camera,
                    gc,
                    gr,
                    scale_error(group.simplified_error, max_scale),
                    viewport_height,
                    options.near_plane,
                );
                if g_err <= threshold {
                    continue;
                }

                let m_first = group.first_meshlet as usize;
                let m_end = m_first + group.meshlet_count as usize;
                for m_idx in m_first..m_end {
                    let m = &self.buffers.meshlets[m_idx];
                    // DAG-cut condition 2: refined group must either not exist (LOD 0) or be within threshold.
                    if m.refined_group >= 0 {
                        let refined = &self.buffers.groups[m.refined_group as usize];
                        let (rc, rr) = transform.transform_sphere(refined.center(), refined.radius());
                        let r_err = projected_pixel_error(
                            camera,
                            rc,
                            rr,
                            scale_error(refined.simplified_error, max_scale),
                            viewport_height,
                            options.near_plane,
                        );
                        if r_err > threshold {
                            continue;
                        }
                    }

                    // Per-meshlet frustum cull.
                    if options.frustum_cull {
                        let (mc, mr) = transform.transform_sphere(m.center(), m.radius());
                        if !frustum.intersects_sphere(mc, mr) {
                            result.frustum_culled_meshlets += 1;
                            continue;
                        }
                    }

                    // Per-meshlet backface normal-cone cull (perspective apex test in object space).
                    if let Some(cam_obj) = camera_obj
                        && (!m.is_cut() || options.backface_cull_cut_parts)
                        && is_meshlet_backfacing(m, cam_obj)
                    {
                        result.backface_culled_meshlets += 1;
                        continue;
                    }

                    let tris = m.triangle_count() as usize;
                    let lvl = m.lod_level() as usize;
                    result.selected_meshlets.push(m_idx as u32);
                    result.active_triangles += tris;
                    if lvl < result.per_level_meshlets.len() {
                        result.per_level_meshlets[lvl] += 1;
                        result.per_level_triangles[lvl] += tris;
                    }
                }
            } else {
                let first = node.child_offset;
                let count = node.child_count;
                for child in (first..first + count).rev() {
                    stack.push(child);
                }
            }
        }

        // Preserve deterministic meshlet ordering regardless of BVH stack order.
        result.selected_meshlets.sort_unstable();
        result
    }

    /// Linearly scans every meshlet without BVH pruning (reference implementation for verification).
    pub fn select_lod_clusters_linear(
        &self,
        camera: &Camera,
        transform: &MeshTransform,
        viewport_width: u32,
        viewport_height: u32,
        max_pixel_error: f32,
        options: SelectOptions,
    ) -> SelectionResult {
        let level_count = self.levels.len();
        let mut result = SelectionResult {
            lod0_triangles: self.lod0_triangles,
            per_level_meshlets: vec![0; level_count],
            per_level_triangles: vec![0; level_count],
            ..SelectionResult::default()
        };
        if self.buffers.meshlets.is_empty() || viewport_width == 0 || viewport_height == 0 {
            return result;
        }

        let aspect = viewport_width as f32 / viewport_height as f32;
        let frustum = Frustum::from_camera(camera, aspect, options.near_plane, options.far_plane);
        let max_scale = transform.max_abs_scale();
        let camera_obj = if options.backface_cull && transform.uniform_positive_scale().is_some() {
            transform.inverse_transform_point(camera.pos)
        } else {
            None
        };
        let threshold = max_pixel_error.max(0.0);

        for (m_idx, m) in self.buffers.meshlets.iter().enumerate() {
            let group = &self.buffers.groups[m.group_index as usize];
            let (gc, gr) = transform.transform_sphere(group.center(), group.radius());
            let g_err = projected_pixel_error(
                camera,
                gc,
                gr,
                scale_error(group.simplified_error, max_scale),
                viewport_height,
                options.near_plane,
            );
            if g_err <= threshold {
                continue;
            }
            if m.refined_group >= 0 {
                let refined = &self.buffers.groups[m.refined_group as usize];
                let (rc, rr) = transform.transform_sphere(refined.center(), refined.radius());
                let r_err = projected_pixel_error(
                    camera,
                    rc,
                    rr,
                    scale_error(refined.simplified_error, max_scale),
                    viewport_height,
                    options.near_plane,
                );
                if r_err > threshold {
                    continue;
                }
            }
            if options.frustum_cull {
                let (mc, mr) = transform.transform_sphere(m.center(), m.radius());
                if !frustum.intersects_sphere(mc, mr) {
                    result.frustum_culled_meshlets += 1;
                    continue;
                }
            }
            if let Some(cam_obj) = camera_obj
                && (!m.is_cut() || options.backface_cull_cut_parts)
                && is_meshlet_backfacing(m, cam_obj)
            {
                result.backface_culled_meshlets += 1;
                continue;
            }

            let tris = m.triangle_count() as usize;
            let lvl = m.lod_level() as usize;
            result.selected_meshlets.push(m_idx as u32);
            result.active_triangles += tris;
            if lvl < result.per_level_meshlets.len() {
                result.per_level_meshlets[lvl] += 1;
                result.per_level_triangles[lvl] += tris;
            }
        }

        result
    }

    /// Returns `true` if any meshlet belongs to a non-zero part index (requiring a per-meshlet part buffer).
    pub fn has_multiple_parts(&self) -> bool {
        self.parts.iter().any(|p| p.part_index != 0)
    }

    /// Flattens every meshlet's triangles across all LOD levels into one compact GPU-uploadable
    /// `[u32; 3]` global corner-index array, returning:
    /// `(flat_triangles, meshlet_first_tri, meshlet_tri_counts, meshlet_parts)`.
    ///
    /// Built once per unique static mesh and kept GPU-resident in VRAM so per-frame rendering
    /// streams only compact indirect draw commands (`~36 B/meshlet`) instead of gathering triangles on CPU.
    pub fn flatten_all_triangles(&self) -> (Vec<[u32; 3]>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let meshlet_count = self.buffers.meshlets.len();
        let total_tris: usize = self
            .buffers
            .meshlets
            .iter()
            .map(|m| m.triangle_count() as usize)
            .sum();
        let mut triangles = Vec::with_capacity(total_tris);
        let mut first_tri = Vec::with_capacity(meshlet_count);
        let mut tri_counts = Vec::with_capacity(meshlet_count);
        let mut parts = Vec::with_capacity(meshlet_count);

        for desc in &self.buffers.meshlets {
            let offset = triangles.len() as u32;
            let t_count = desc.triangle_count();
            first_tri.push(offset);
            tri_counts.push(t_count);
            parts.push(desc.part_index);

            let v_start = desc.vertex_offset as usize;
            let v_end = v_start + desc.vertex_count() as usize;
            let verts = &self.buffers.meshlet_vertices[v_start..v_end];

            let t_start = desc.triangle_offset as usize;
            let tris = &self.buffers.meshlet_triangles[t_start..t_start + t_count as usize * 3];
            for tri in tris.as_chunks::<3>().0 {
                triangles.push([
                    verts[tri[0] as usize],
                    verts[tri[1] as usize],
                    verts[tri[2] as usize],
                ]);
            }
        }
        (triangles, first_tri, tri_counts, parts)
    }

    /// Appends global corner-index triangles (`[c0, c1, c2]`, exact 1:1 indices into `Mesh::corners`,
    /// `Mesh::patterns`, normals, colours, and UVs) for all `selected_meshlets` into `out_tris`.
    /// When `out_parts` is `Some`, appends each triangle's owning `Mesh::parts` index in lockstep.
    /// Returns the number of triangles appended.
    pub fn append_selected_triangles(
        &self,
        selected_meshlets: &[u32],
        out_tris: &mut Vec<[u32; 3]>,
        mut out_parts: Option<&mut Vec<u32>>,
    ) -> usize {
        let mut added = 0usize;
        for &m_idx in selected_meshlets {
            let desc = self.buffers.meshlets[m_idx as usize];
            let v_start = desc.vertex_offset as usize;
            let v_end = v_start + desc.vertex_count() as usize;
            let verts = &self.buffers.meshlet_vertices[v_start..v_end];

            let t_start = desc.triangle_offset as usize;
            let t_count = desc.triangle_count() as usize;
            let tris = &self.buffers.meshlet_triangles[t_start..t_start + t_count * 3];

            for tri in tris.as_chunks::<3>().0 {
                out_tris.push([
                    verts[tri[0] as usize],
                    verts[tri[1] as usize],
                    verts[tri[2] as usize],
                ]);
            }
            if let Some(parts) = out_parts.as_deref_mut() {
                parts.resize(parts.len() + t_count, desc.part_index);
            }
            added += t_count;
        }
        added
    }

    /// Materializes a flat global triangle index buffer and per-material/part
    /// [`DrawIndexedIndirectCommand`] list from a slice of selected meshlet indices.
    ///
    /// This enables direct integration with classic `vkCmdDrawIndexedIndirect` pipelines in addition
    /// to `VK_EXT_mesh_shader` pipelines consuming [`MeshletBuffers`] directly.
    pub fn emit_indirect_draws(
        &self,
        selected_meshlets: &[u32],
    ) -> (Vec<u32>, Vec<(u32, u32, DrawIndexedIndirectCommand)>) {
        // Group selected meshlets by (part_index, material_index) for minimal draw calls.
        let mut sorted: Vec<u32> = selected_meshlets.to_vec();
        sorted.sort_unstable_by_key(|&idx| {
            let m = &self.buffers.meshlets[idx as usize];
            (m.part_index, m.material_index, idx)
        });

        let total_indices: usize = sorted
            .iter()
            .map(|&idx| self.buffers.meshlets[idx as usize].triangle_count() as usize * 3)
            .sum();
        let mut indices = Vec::with_capacity(total_indices);
        let mut draws = Vec::new();

        let mut i = 0;
        while i < sorted.len() {
            let first_m = &self.buffers.meshlets[sorted[i] as usize];
            let part_index = first_m.part_index;
            let material_index = first_m.material_index;
            let first_index = indices.len() as u32;

            while i < sorted.len() {
                let idx = sorted[i] as usize;
                let m = &self.buffers.meshlets[idx];
                if m.part_index != part_index || m.material_index != material_index {
                    break;
                }
                for tri in self.meshlet_triangles_iter(idx) {
                    indices.extend_from_slice(&tri);
                }
                i += 1;
            }

            let index_count = indices.len() as u32 - first_index;
            if index_count > 0 {
                draws.push((
                    part_index,
                    material_index,
                    DrawIndexedIndirectCommand {
                        index_count,
                        instance_count: 1,
                        first_index,
                        vertex_offset: 0,
                        first_instance: part_index,
                    },
                ));
            }
        }

        (indices, draws)
    }
}

/// Rotationally invariant projected screen-space error in pixels for a bounding sphere `(center, radius)`
/// with object-space geometric error `error` (metres).
///
/// Matches `rendom_core::Camera::pixel_size` and `zeux/meshoptimizer` `clusterlod.h` (MIT).
#[inline]
pub fn projected_pixel_error(
    camera: &Camera,
    center: Vec3,
    radius: f32,
    error: f32,
    viewport_height: u32,
    near_plane: f32,
) -> f32 {
    if error <= 0.0 {
        return 0.0;
    }
    if !error.is_finite() {
        return f32::INFINITY;
    }
    let d = (length(sub(center, camera.pos)) - radius).max(near_plane.max(1e-5));
    let px_size = camera.pixel_size(d, viewport_height);
    if px_size <= 0.0 {
        f32::INFINITY
    } else {
        error / px_size
    }
}

/// Perspective backface normal-cone test in object space (adapted from `zeux/meshoptimizer`
/// `meshopt_computeClusterBounds`, MIT).
///
/// Returns `true` ONLY when every triangle in `meshlet` is guaranteed to face away from `camera_obj`.
#[inline]
pub fn is_meshlet_backfacing(meshlet: &MeshletDesc, camera_obj: Vec3) -> bool {
    if !meshlet.has_backface_cone() {
        return false;
    }
    let cutoff = meshlet.cone_cutoff();
    if cutoff >= 1.0 {
        return false;
    }
    let to_apex = sub(meshlet.cone_apex(), camera_obj);
    let len = length(to_apex);
    if len <= 1e-7 {
        return false;
    }
    dot(to_apex, meshlet.cone_axis()) >= cutoff * len
}

// ============================================================================
// Internal Frustum Math (matching rendom_core::Camera exact projection + shift)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Frustum {
    origin: Vec3,
    forward: Vec3,
    near_plane: f32,
    far_plane: f32,
    /// Four inward-pointing unit normals passing through `origin`: `[left, right, bottom, top]`.
    side_normals: [Vec3; 4],
}

impl Frustum {
    fn from_camera(camera: &Camera, aspect: f32, near_plane: f32, far_plane: f32) -> Self {
        let [right, forward, up] = camera.axes();
        let half = (camera.vfov.to_radians() * 0.5).tan();
        let aside = 2.0 * half * camera.shift[0];
        let higher = 2.0 * half * camera.shift[1];

        let left_n = normalize(sub(right, scale(forward, aside - half * aspect)));
        let right_n = normalize(sub(scale(forward, aside + half * aspect), right));
        let bottom_n = normalize(sub(up, scale(forward, higher - half)));
        let top_n = normalize(sub(scale(forward, higher + half), up));

        Self {
            origin: camera.pos,
            forward,
            near_plane,
            far_plane,
            side_normals: [left_n, right_n, bottom_n, top_n],
        }
    }

    #[inline]
    fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let rel = sub(center, self.origin);
        let depth = dot(rel, self.forward);
        if depth + radius < self.near_plane {
            return false;
        }
        if self.far_plane.is_finite() && depth - radius > self.far_plane {
            return false;
        }
        for n in &self.side_normals {
            if dot(rel, *n) < -radius {
                return false;
            }
        }
        true
    }
}

// ============================================================================
// Internal Cluster-LOD Builder (Parallel Rayon + meshopt 0.7.0)
// ============================================================================

/// Read-only vertex data shared across all parallel part & group simplification tasks.
struct SharedMeshData {
    positions: Vec<[f32; 3]>,
    /// Optional baked `_RENDOM_PATTERN` coordinates (1:1 with `Mesh::corners` when present).
    patterns: Vec<[f32; 3]>,
    /// Packed `[nx, ny, nz, u, v]` per vertex (`5` floats, stride `20` bytes).
    attributes: Vec<f32>,
    attribute_weights: [f32; 5],
    /// Position-only canonical vertex remap (`meshopt::generate_position_remap`).
    position_remap: Vec<u32>,
    /// Per-vertex crease/seam protect flags (`SimplifyVertex::Protect`).
    crease_flags: Vec<SimplifyVertex>,
    /// CSR table mapping each canonical vertex index `r` to all wedges sharing its exact 3D position.
    /// Used after permissive simplification to snap any crease-bleeding corner back to its matching face normal.
    wedge_offsets: Vec<u32>,
    wedge_vertices: Vec<u32>,
}

impl SharedMeshData {
    fn new(corners: &[Corner], patterns: &[Vec3], config: MeshletConfig) -> Self {
        let n = corners.len();
        let has_patterns = patterns.len() == n && !patterns.is_empty();
        let mut positions = Vec::with_capacity(n);
        let mut attributes = Vec::with_capacity(n * 5);

        for c in corners {
            let p = [
                sanitize_f32(c.place[0], 0.0),
                sanitize_f32(c.place[1], 0.0),
                sanitize_f32(c.place[2], 0.0),
            ];
            let mut nm = [
                sanitize_f32(c.normal[0], 0.0),
                sanitize_f32(c.normal[1], 0.0),
                sanitize_f32(c.normal[2], 1.0),
            ];
            let nlen = length(nm);
            if nlen > 1e-8 {
                nm = scale(nm, 1.0 / nlen);
            } else {
                nm = [0.0, 0.0, 1.0];
            }
            let uv = [sanitize_f32(c.uv[0], 0.0), sanitize_f32(c.uv[1], 0.0)];

            positions.push(p);
            attributes.extend_from_slice(&[nm[0], nm[1], nm[2], uv[0], uv[1]]);
        }

        let pos_adapter = VertexDataAdapter::new(bytemuck::cast_slice(&positions), 12, 0)
            .expect("positions have stride 12");
        let position_remap = meshopt::generate_position_remap(&pos_adapter);

        // Build CSR position-wedge table in O(n) for fast post-simplification crease rebinding.
        let mut wedge_offsets = vec![0u32; n + 1];
        for &r in &position_remap {
            wedge_offsets[r as usize + 1] += 1;
        }
        for i in 1..=n {
            wedge_offsets[i] += wedge_offsets[i - 1];
        }
        let mut write = wedge_offsets[..n].to_vec();
        let mut wedge_vertices = vec![0u32; n];
        for (i, &r) in position_remap.iter().enumerate() {
            let dst = write[r as usize] as usize;
            wedge_vertices[dst] = i as u32;
            write[r as usize] += 1;
        }

        let mut crease_flags = vec![SimplifyVertex::None; n];
        if config.protect_uv_seams || config.protect_creases || has_patterns {
            for i in 0..n {
                let r = position_remap[i] as usize;
                if r != i {
                    let normal_split = if config.protect_creases {
                        let ni = [attributes[i * 5], attributes[i * 5 + 1], attributes[i * 5 + 2]];
                        let nr = [attributes[r * 5], attributes[r * 5 + 1], attributes[r * 5 + 2]];
                        dot(ni, nr) < config.crease_cos_threshold
                    } else {
                        false
                    };
                    let uv_split = if config.protect_uv_seams {
                        let du = attributes[i * 5 + 3] - attributes[r * 5 + 3];
                        let dv = attributes[i * 5 + 4] - attributes[r * 5 + 4];
                        (du * du + dv * dv) > 1e-6
                    } else {
                        false
                    };
                    let pattern_split = if has_patterns {
                        let dp = sub(patterns[i], patterns[r]);
                        dot(dp, dp) > 1e-6
                    } else {
                        false
                    };
                    if normal_split || uv_split || pattern_split {
                        crease_flags[i] |= SimplifyVertex::Protect;
                        crease_flags[r] |= SimplifyVertex::Protect;
                    }
                }
            }
        }

        Self {
            positions,
            patterns: if has_patterns { patterns.to_vec() } else { Vec::new() },
            attributes,
            attribute_weights: [
                config.normal_weight,
                config.normal_weight,
                config.normal_weight,
                config.uv_weight,
                config.uv_weight,
            ],
            position_remap,
            crease_flags,
            wedge_offsets,
            wedge_vertices,
        }
    }

    #[inline]
    fn normal_of(&self, v: u32) -> Vec3 {
        let base = v as usize * 5;
        [self.attributes[base], self.attributes[base + 1], self.attributes[base + 2]]
    }

    #[inline]
    fn wedges_at(&self, v: u32) -> &[u32] {
        let r = self.position_remap[v as usize] as usize;
        let start = self.wedge_offsets[r] as usize;
        let end = self.wedge_offsets[r + 1] as usize;
        &self.wedge_vertices[start..end]
    }

    /// Rebinds any simplified triangle corner that landed on the wrong normal wedge across a sharp
    /// crease/chamfer back to the best-matching wedge at the exact same 3D position.
    ///
    /// Preserves vertex positions bit-identically (zero cracks), preserves smooth UV seams (only
    /// rebinds when normal alignment improves by `> 0.05`), and prevents permissive simplification
    /// from leaking 45-degree chamfer normals onto adjacent flat stone faces.
    fn rebind_crease_wedges(&self, indices: &mut [u32]) {
        for tri in indices.as_chunks_mut::<3>().0 {
            let pa = self.positions[tri[0] as usize];
            let pb = self.positions[tri[1] as usize];
            let pc = self.positions[tri[2] as usize];
            let fn_raw = cross(sub(pb, pa), sub(pc, pa));
            let fn_len = length(fn_raw);
            if fn_len <= 1e-12 {
                continue;
            }
            let face_n = scale(fn_raw, 1.0 / fn_len);

            for v in tri.iter_mut() {
                let cands = self.wedges_at(*v);
                if cands.len() <= 1 {
                    continue;
                }
                let has_pat = !self.patterns.is_empty();
                let cur_pat = if has_pat { self.patterns[*v as usize] } else { [0.0; 3] };
                let cur_score = dot(self.normal_of(*v), face_n);
                let mut best_v = *v;
                let mut best_score = cur_score;
                for &cand in cands {
                    if has_pat {
                        let dp = sub(self.patterns[cand as usize], cur_pat);
                        if dot(dp, dp) > 1e-6 {
                            continue;
                        }
                    }
                    let s = dot(self.normal_of(cand), face_n);
                    if s > best_score {
                        best_score = s;
                        best_v = cand;
                    }
                }
                if best_score > cur_score + 0.05 {
                    *v = best_v;
                }
            }
        }
    }

    #[inline]
    fn pos_adapter(&self) -> VertexDataAdapter<'_> {
        VertexDataAdapter::new(bytemuck::cast_slice(&self.positions), 12, 0)
            .expect("positions have stride 12")
    }
}

/// Working cluster inside a single part's DAG build.
#[derive(Clone)]
struct WorkingCluster {
    /// Local unique global vertex indices (`<= max_vertices`).
    vertices: Vec<u32>,
    /// Local micro-indices (`3 * triangle_count`, values in `0..vertices.len()`).
    triangles: Vec<u8>,
    /// Global triangle indices (`3 * triangle_count`), kept for fast partitioning & merging.
    global_indices: Vec<u32>,
    /// Index of the finer group that produced this cluster, or `-1` for LOD 0.
    refined_group: i32,
    /// Exact per-cluster bounds for culling (sphere + backface normal cone).
    cull_sphere: [f32; 4],
    cone_apex: Vec3,
    cone_axis: Vec3,
    cone_cutoff: f32,
    has_cone: bool,
    /// Monotonic conservative bounds carried upward through the DAG for group merging.
    dag_bounds: ClodBounds,
}

struct PartBuildOutput {
    part_index: u32,
    material_index: u32,
    node: String,
    cut: bool,
    lod_levels: u32,
    lod0_triangles: usize,
    group_count: u32,
    meshlet_count: u32,
    meshlet_vertices: Vec<u32>,
    meshlet_triangles: Vec<u8>,
    meshlets: Vec<MeshletDesc>,
    groups: Vec<ClusterGroupDesc>,
    bvh_nodes: Vec<ClusterBvhNode>,
    bvh_roots: Vec<u32>,
}

fn build_part_dag(
    mesh: &Mesh,
    part_index: u32,
    part: &Part,
    shared: &SharedMeshData,
    config: MeshletConfig,
) -> Option<PartBuildOutput> {
    let start = part.first as usize;
    let end = (part.first + part.count) as usize;
    if start >= end || end > mesh.triangles.len() {
        return None;
    }

    // Collect valid non-degenerate finite triangles for this part (checking raw mesh corners
    // BEFORE position sanitization so NaN/Inf vertices are rejected rather than clamped to origin).
    let mut part_indices = Vec::with_capacity((end - start) * 3);
    for &[a, b, c] in &mesh.triangles[start..end] {
        if is_valid_corner_triangle(&mesh.corners, a, b, c) {
            part_indices.push(a);
            part_indices.push(b);
            part_indices.push(c);
        }
    }
    let lod0_triangles = part_indices.len() / 3;
    if lod0_triangles == 0 {
        return None;
    }

    let pos_adapter = shared.pos_adapter();

    // LOD 0: Partition original triangles into 64-tri / 64-vert meshlets with cone weighting.
    let mut clusters = clusterize_indices(&part_indices, &pos_adapter, &shared.positions, config, -1, None);
    if clusters.is_empty() {
        return None;
    }

    let mut out_mverts: Vec<u32> = Vec::new();
    let mut out_mtris: Vec<u8> = Vec::new();
    let mut out_meshlets: Vec<MeshletDesc> = Vec::new();
    let mut out_groups: Vec<ClusterGroupDesc> = Vec::new();
    let mut clod_groups: Vec<ClodGroup> = Vec::new();

    let mut depth: u32 = 0;

    // Multi-level DAG build loop (adapted from zeux/meshoptimizer vendor/demo/clusterlod.h, MIT,
    // with rayon parallelization across independent simplification groups).
    while clusters.len() > 1 && (depth as usize) + 1 < config.max_levels {
        let group_offsets = partition_working_clusters(&mut clusters, shared, config);
        let group_count = group_offsets.len() - 1;

        // Lock vertices shared across different groups so adjacent LOD levels stitch crack-free.
        let locks = lock_boundary_vertices(
            &clusters,
            &group_offsets,
            &shared.position_remap,
            &shared.crease_flags,
        );

        // Process every group in this level independently in parallel via rayon.
        let group_results: Vec<GroupStepResult> = (0..group_count)
            .into_par_iter()
            .map(|gi| {
                let slice = &clusters[group_offsets[gi]..group_offsets[gi + 1]];
                simplify_group_step(slice, shared, &locks, config)
            })
            .collect();

        // Emit groups & meshlets deterministically and collect next level's clusters.
        let mut next_clusters: Vec<WorkingCluster> = Vec::new();
        for (gi, step) in group_results.into_iter().enumerate() {
            let g_start = group_offsets[gi];
            let g_end = group_offsets[gi + 1];
            let group_id = out_groups.len() as u32;

            emit_group(
                &clusters[g_start..g_end],
                step.group_bounds,
                depth,
                part_index,
                part.material,
                part.cut,
                group_id,
                &mut out_mverts,
                &mut out_mtris,
                &mut out_meshlets,
                &mut out_groups,
                &mut clod_groups,
            );

            if let Some(mut produced) = step.next_clusters {
                for c in &mut produced {
                    c.refined_group = group_id as i32;
                }
                next_clusters.extend(produced);
            }
        }

        clusters = next_clusters;
        depth += 1;

        if clusters.is_empty() {
            break;
        }
    }

    // Emit any remaining root clusters as terminal groups (simplified_error = f32::MAX).
    if !clusters.is_empty() {
        let group_offsets = if clusters.len() > config.partition_size {
            partition_working_clusters(&mut clusters, shared, config)
        } else {
            vec![0, clusters.len()]
        };
        for gi in 0..(group_offsets.len() - 1) {
            let slice = &clusters[group_offsets[gi]..group_offsets[gi + 1]];
            let mut merged = merge_clod_bounds(slice);
            merged.error = f32::MAX;
            let group_id = out_groups.len() as u32;
            emit_group(
                slice,
                merged,
                depth,
                part_index,
                part.material,
                part.cut,
                group_id,
                &mut out_mverts,
                &mut out_mtris,
                &mut out_meshlets,
                &mut out_groups,
                &mut clod_groups,
            );
        }
        depth += 1;
    }

    let level_count = depth as usize;
    let raw_bvh = meshopt::clod_build_hierarchy(&clod_groups, BVH_NODE_WIDTH, level_count);
    let bvh_nodes: Vec<ClusterBvhNode> = raw_bvh
        .into_iter()
        .map(|n| ClusterBvhNode {
            sphere: [n.bounds.center[0], n.bounds.center[1], n.bounds.center[2], n.bounds.radius],
            max_error: n.bounds.error,
            group_index: n.group,
            child_offset: n.child_offset,
            child_count: n.child_count,
        })
        .collect();
    let bvh_roots: Vec<u32> = (0..level_count as u32).collect();

    Some(PartBuildOutput {
        part_index,
        material_index: part.material,
        node: part.node.clone(),
        cut: part.cut,
        lod_levels: depth,
        lod0_triangles,
        group_count: out_groups.len() as u32,
        meshlet_count: out_meshlets.len() as u32,
        meshlet_vertices: out_mverts,
        meshlet_triangles: out_mtris,
        meshlets: out_meshlets,
        groups: out_groups,
        bvh_nodes,
        bvh_roots,
    })
}

struct GroupStepResult {
    group_bounds: ClodBounds,
    /// `Some(clusters)` if simplified successfully; `None` if terminal.
    next_clusters: Option<Vec<WorkingCluster>>,
}

/// Simplifies one spatial cluster group using a 4-tier crease-preserving cascade.
fn simplify_group_step(
    group: &[WorkingCluster],
    shared: &SharedMeshData,
    locks: &[SimplifyVertex],
    config: MeshletConfig,
) -> GroupStepResult {
    let total_indices: usize = group.iter().map(|c| c.global_indices.len()).sum();
    let mut merged_indices = Vec::with_capacity(total_indices);
    for c in group {
        merged_indices.extend_from_slice(&c.global_indices);
    }

    let mut bounds = merge_clod_bounds(group);
    let pos_adapter = shared.pos_adapter();

    let target_tris = (((merged_indices.len() / 3) as f32) * config.simplify_ratio).floor() as usize;
    let target_indices = (target_tris.max(1)) * 3;
    let max_kept = (((merged_indices.len() / 3) as f32) * config.simplify_threshold).floor() as usize * 3;

    let (mut simplified, mut step_error, used_sloppy) = simplify_with_crease_cascade(
        &merged_indices,
        &pos_adapter,
        shared,
        locks,
        target_indices,
        max_kept,
        config,
    );

    if simplified.is_empty() || simplified.len() > max_kept {
        // Terminal group: cannot simplify further within threshold.
        bounds.error = f32::MAX;
        return GroupStepResult {
            group_bounds: bounds,
            next_clusters: None,
        };
    }

    // Rebind any simplified corners that landed on the wrong side of a split-normal crease/chamfer.
    shared.rebind_crease_wedges(&mut simplified);

    // Optionally cap attribute-inflated error by characteristic triangle edge length so sub-pixel
    // triangles simplify cleanly (adapted from zeux/meshoptimizer vendor/demo/clusterlod.h, MIT).
    // Sloppy fallback uses a more conservative multiplier so it only engages when deeply sub-pixel.
    if config.error_edge_limit > 0.0 {
        let edge_bound = group_characteristic_edge(&merged_indices, &shared.positions);
        let limit = edge_bound
            * config.error_edge_limit
            * if used_sloppy { config.sloppy_error_factor } else { 1.0 };
        if limit > 0.0 {
            step_error = step_error.min(limit);
        }
    }

    // Monotonic error accumulation (adapted from zeux/meshoptimizer clusterlod.h, MIT).
    bounds.error = (bounds.error * config.error_merge_previous).max(step_error)
        + step_error * config.error_merge_additive;

    let produced = clusterize_indices(
        &simplified,
        &pos_adapter,
        &shared.positions,
        config,
        -1, // filled with actual group_id by caller
        Some(bounds),
    );

    if produced.is_empty() {
        bounds.error = f32::MAX;
        return GroupStepResult {
            group_bounds: bounds,
            next_clusters: None,
        };
    }

    GroupStepResult {
        group_bounds: bounds,
        next_clusters: Some(produced),
    }
}

/// Attribute-aware QEM simplification with crease/seam preservation and optional sloppy fallback
/// (adapted from `simplify` in `zeux/meshoptimizer` `vendor/demo/clusterlod.h`, MIT).
///
/// Uses `SimplifyOptions::Permissive` with normal + UV attribute weights so QEM collapses zero-error
/// flat interiors and collinear chamfer edges first, preserves sharp stone chamfers until their true
/// geometric + normal error falls below the screen-space threshold (`<= 0.5 px`), and respects group
/// boundary locks (`SimplifyVertex::Lock`) and protected seams (`SimplifyVertex::Protect`).
fn simplify_with_crease_cascade(
    indices: &[u32],
    pos_adapter: &VertexDataAdapter<'_>,
    shared: &SharedMeshData,
    locks: &[SimplifyVertex],
    target_indices: usize,
    max_kept: usize,
    config: MeshletConfig,
) -> (Vec<u32>, f32, bool) {
    let mut opts = SimplifyOptions::Sparse
        | SimplifyOptions::ErrorAbsolute
        | SimplifyOptions::ErrorClamped
        | SimplifyOptions::Permissive;
    if config.preserve_folds {
        opts |= SimplifyOptions::PreserveFolds;
    }
    let attr_stride = 5 * mem::size_of::<f32>();

    let mut err = 0.0f32;
    let mut best = meshopt::simplify_with_attributes_and_locks(
        indices,
        pos_adapter,
        &shared.attributes,
        &shared.attribute_weights,
        attr_stride,
        locks,
        target_indices,
        f32::MAX,
        opts,
        Some(&mut err),
    );
    filter_degenerate_in_place(&mut best, &shared.positions);
    if !best.is_empty() && best.len() <= max_kept {
        return (best, sanitize_error(err), false);
    }

    // If strict crease locks blocked simplification on coarse distant groups, try boundary-only QEM
    // before falling back to sloppy grid clustering.
    if config.protect_creases && best.len() > max_kept {
        let mut boundary_only_err = 0.0f32;
        let cand = simplify_subset_boundary_only(
            indices,
            shared,
            locks,
            target_indices,
            opts,
            &mut boundary_only_err,
        );
        if !cand.is_empty() && cand.len() <= max_kept {
            return (cand, sanitize_error(boundary_only_err), false);
        }
        if !cand.is_empty() && (best.is_empty() || cand.len() < best.len()) {
            best = cand;
            err = boundary_only_err;
        }
    }

    // Final sloppy fallback on compact subset (adapted from zeux/meshoptimizer clusterlod.h, MIT).
    if config.allow_sloppy_fallback && best.len() > max_kept {
        let (sloppy, sloppy_err) = simplify_subset_sloppy(indices, shared, locks, target_indices, config);
        if !sloppy.is_empty() && sloppy.len() <= max_kept {
            return (sloppy, sanitize_error(sloppy_err), true);
        }
    }

    (best, sanitize_error(err), false)
}

/// Characteristic edge length of a triangle group for capping attribute-inflated error
/// (adapted from `simplify` in `zeux/meshoptimizer` `vendor/demo/clusterlod.h`, MIT).
fn group_characteristic_edge(indices: &[u32], positions: &[[f32; 3]]) -> f32 {
    let mut max_edge_sq = 0.0f32;
    for tri in indices.as_chunks::<3>().0 {
        let va = positions[tri[0] as usize];
        let vb = positions[tri[1] as usize];
        let vc = positions[tri[2] as usize];
        let eab = dot(sub(va, vb), sub(va, vb));
        let eac = dot(sub(va, vc), sub(va, vc));
        let ebc = dot(sub(vb, vc), sub(vb, vc));
        let emax = eab.max(eac).max(ebc);
        let emin = eab.min(eac).min(ebc);
        max_edge_sq = max_edge_sq.max(emin.max(emax * 0.25));
    }
    max_edge_sq.sqrt()
}

/// Runs normal-weighted permissive QEM on a compact subset of vertices with only boundary `Lock` flags
/// (no `Protect` flags), avoiding copying the full-mesh lock array per group.
fn simplify_subset_boundary_only(
    indices: &[u32],
    shared: &SharedMeshData,
    locks: &[SimplifyVertex],
    target_indices: usize,
    options: SimplifyOptions,
    out_error: &mut f32,
) -> Vec<u32> {
    // Extract unique vertices referenced by this group.
    let mut unique: Vec<u32> = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();

    let mut sub_pos = Vec::with_capacity(unique.len());
    let mut sub_attr = Vec::with_capacity(unique.len() * 5);
    let mut sub_locks = Vec::with_capacity(unique.len());
    for &v in &unique {
        let vi = v as usize;
        sub_pos.push(shared.positions[vi]);
        sub_attr.extend_from_slice(&shared.attributes[vi * 5..vi * 5 + 5]);
        let l = if locks[vi].contains(SimplifyVertex::Lock) {
            SimplifyVertex::Lock
        } else {
            SimplifyVertex::None
        };
        sub_locks.push(l);
    }

    let sub_indices: Vec<u32> = indices
        .iter()
        .map(|v| unique.binary_search(v).expect("vertex in unique") as u32)
        .collect();

    let sub_adapter =
        VertexDataAdapter::new(bytemuck::cast_slice(&sub_pos), 12, 0).expect("sub_pos stride 12");
    let opts = options - SimplifyOptions::Sparse;
    let mut reduced = meshopt::simplify_with_attributes_and_locks(
        &sub_indices,
        &sub_adapter,
        &sub_attr,
        &shared.attribute_weights,
        5 * mem::size_of::<f32>(),
        &sub_locks,
        target_indices,
        f32::MAX,
        opts,
        Some(out_error),
    );
    for idx in &mut reduced {
        *idx = unique[*idx as usize];
    }
    filter_degenerate_in_place(&mut reduced, &shared.positions);
    reduced
}

/// Sloppy fallback on compact group subset (adapted from `simplifyFallback` in
/// `zeux/meshoptimizer` `vendor/demo/clusterlod.h`, MIT).
fn simplify_subset_sloppy(
    indices: &[u32],
    shared: &SharedMeshData,
    locks: &[SimplifyVertex],
    target_indices: usize,
    config: MeshletConfig,
) -> (Vec<u32>, f32) {
    let mut unique: Vec<u32> = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();

    let mut sub_pos = Vec::with_capacity(unique.len());
    let mut sub_locks = Vec::with_capacity(unique.len());
    for &v in &unique {
        let vi = v as usize;
        sub_pos.push(shared.positions[vi]);
        sub_locks.push(locks[vi].contains(SimplifyVertex::Lock));
    }
    let sub_indices: Vec<u32> = indices
        .iter()
        .map(|v| unique.binary_search(v).expect("vertex in unique") as u32)
        .collect();

    let sub_adapter =
        VertexDataAdapter::new(bytemuck::cast_slice(&sub_pos), 12, 0).expect("sub_pos stride 12");
    let mut rel_err = 0.0f32;
    let mut reduced = meshopt::simplify_sloppy_with_locks(
        &sub_indices,
        &sub_adapter,
        &sub_locks,
        target_indices,
        f32::MAX,
        Some(&mut rel_err),
    );
    let scale_factor = meshopt::simplify_scale(&sub_adapter);
    let abs_err = rel_err * scale_factor * config.sloppy_error_factor;

    for idx in &mut reduced {
        *idx = unique[*idx as usize];
    }
    filter_degenerate_in_place(&mut reduced, &shared.positions);
    (reduced, abs_err)
}

/// Splits `indices` into `<= max_triangles` / `<= max_vertices` meshlets, optimizes locality,
/// and computes exact bounding spheres and conservative backface normal cones.
fn clusterize_indices(
    indices: &[u32],
    pos_adapter: &VertexDataAdapter<'_>,
    positions: &[[f32; 3]],
    config: MeshletConfig,
    refined_group: i32,
    inherited_dag_bounds: Option<ClodBounds>,
) -> Vec<WorkingCluster> {
    if indices.is_empty() {
        return Vec::new();
    }

    // At higher LODs each group sees only a few of the source vertices. Give
    // the clusterizer compact indices so its adjacency and scratch arrays
    // scale with the group, while preserving triangle and vertex identity.
    let compact = inherited_dag_bounds.is_some()
        && indices.len().saturating_mul(8) < positions.len();
    let mut group_vertices = Vec::new();
    let mut group_positions = Vec::new();
    let mut group_indices = Vec::new();
    let mut group_adapter = None;
    if compact {
        group_vertices.extend_from_slice(indices);
        group_vertices.sort_unstable();
        group_vertices.dedup();
        group_positions.extend(group_vertices.iter().map(|&v| positions[v as usize]));
        group_indices.extend(indices.iter().map(|v| {
            group_vertices.binary_search(v).expect("vertex in group") as u32
        }));
        group_adapter = Some(
            VertexDataAdapter::new(bytemuck::cast_slice(&group_positions), 12, 0)
                .expect("group positions have stride 12"),
        );
    }
    let raw = meshopt::build_meshlets_flex(
        if compact { &group_indices } else { indices },
        group_adapter.as_ref().unwrap_or(pos_adapter),
        config.max_vertices,
        config.min_triangles,
        config.max_triangles,
        config.cone_weight,
        config.split_factor,
    );

    let count = raw.len();
    let build_one = |i: usize| -> Option<WorkingCluster> {
        let m = raw.get(i);
        if m.triangles.is_empty() || m.vertices.is_empty() {
            return None;
        }
        let mut local_verts = m.vertices.to_vec();
        if compact {
            for v in &mut local_verts {
                *v = group_vertices[*v as usize];
            }
        }
        let mut local_tris = m.triangles.to_vec();
        if config.optimize_level > 0 {
            meshopt::optimize_meshlet_level(&mut local_verts, &mut local_tris, config.optimize_level);
        }

        let mut global_indices = Vec::with_capacity(local_tris.len());
        for &local_idx in &local_tris {
            global_indices.push(local_verts[local_idx as usize]);
        }

        let (cull_sphere, cone_apex, cone_axis, cone_cutoff, has_cone) =
            compute_exact_cluster_bounds(&global_indices, &local_verts, pos_adapter, positions);

        let dag_bounds = inherited_dag_bounds.unwrap_or(ClodBounds {
            center: [cull_sphere[0], cull_sphere[1], cull_sphere[2]],
            radius: cull_sphere[3],
            error: 0.0,
        });

        Some(WorkingCluster {
            vertices: local_verts,
            triangles: local_tris,
            global_indices,
            refined_group,
            cull_sphere,
            cone_apex,
            cone_axis,
            cone_cutoff,
            has_cone,
            dag_bounds,
        })
    };

    // Use rayon for large initial clusterizations; stay sequential for tiny per-group outputs.
    if count >= 64 {
        (0..count).into_par_iter().filter_map(build_one).collect()
    } else {
        (0..count).filter_map(build_one).collect()
    }
}

/// Computes `meshopt::compute_cluster_bounds` and enforces exact bounding sphere containment
/// (`dist(v, center) <= radius` for all vertices) plus conservative backface cone cutoff margin.
fn compute_exact_cluster_bounds(
    global_indices: &[u32],
    unique_vertices: &[u32],
    pos_adapter: &VertexDataAdapter<'_>,
    positions: &[[f32; 3]],
) -> ([f32; 4], Vec3, Vec3, f32, bool) {
    let b = meshopt::compute_cluster_bounds(global_indices, pos_adapter);
    let center = [b.center[0], b.center[1], b.center[2]];

    // Enforce exact mathematical sphere containment across all cluster vertices.
    let mut max_dist_sq = 0.0f32;
    for &v in unique_vertices {
        let d = sub(positions[v as usize], center);
        let d2 = dot(d, d);
        if d2 > max_dist_sq {
            max_dist_sq = d2;
        }
    }
    let exact_radius = b.radius.max(max_dist_sq.sqrt());
    let radius = exact_radius * (1.0 + SPHERE_RADIUS_EPS) + 1e-7;

    let raw_cutoff = b.cone_cutoff;
    let axis = [b.cone_axis[0], b.cone_axis[1], b.cone_axis[2]];
    let axis_len = length(axis);
    let (cone_axis, cone_cutoff, has_cone) = if raw_cutoff < 1.0 && axis_len > 0.5 {
        let unit_axis = scale(axis, 1.0 / axis_len);
        let safe_cutoff = (raw_cutoff + CONE_CUTOFF_EPS).min(1.0);
        (unit_axis, safe_cutoff, safe_cutoff < 1.0)
    } else {
        ([0.0, 0.0, 0.0], 1.0, false)
    };

    (
        [center[0], center[1], center[2], radius],
        [b.cone_apex[0], b.cone_apex[1], b.cone_apex[2]],
        cone_axis,
        cone_cutoff,
        has_cone,
    )
}

/// Spatially partitions `clusters` into contiguous groups of ~`config.partition_size` clusters,
/// returning prefix-sum group offsets (`group_offsets.len() == group_count + 1`).
///
/// Adapted from `partition` in `zeux/meshoptimizer` `vendor/demo/clusterlod.h` (MIT).
fn partition_working_clusters(
    clusters: &mut Vec<WorkingCluster>,
    shared: &SharedMeshData,
    config: MeshletConfig,
) -> Vec<usize> {
    let n = clusters.len();
    if n <= config.partition_size {
        return vec![0, n];
    }

    let total_idx: usize = clusters.iter().map(|c| c.global_indices.len()).sum();
    let mut flat_remapped = Vec::with_capacity(total_idx);
    let mut counts = Vec::with_capacity(n);
    for c in clusters.iter() {
        counts.push(c.global_indices.len() as u32);
        for &v in &c.global_indices {
            flat_remapped.push(shared.position_remap[v as usize]);
        }
    }

    let pos_adapter = shared.pos_adapter();
    let mut part_ids = vec![0u32; n];
    let partition_count = meshopt::partition_clusters_with_positions(
        &mut part_ids,
        &flat_remapped,
        &counts,
        &pos_adapter,
        config.partition_size,
    );

    // Spatial Morton sort over partition representative points for cache-friendly group ordering.
    if partition_count > 1 {
        let mut part_centers = vec![[0.0f32; 3]; partition_count];
        for (c, &pid) in clusters.iter().zip(&part_ids) {
            part_centers[pid as usize] = [c.dag_bounds.center[0], c.dag_bounds.center[1], c.dag_bounds.center[2]];
        }
        let center_adapter =
            VertexDataAdapter::new(bytemuck::cast_slice(&part_centers), 12, 0).expect("centers stride 12");
        let sort_remap = meshopt::spatial_sort_remap(&center_adapter);
        for pid in &mut part_ids {
            *pid = sort_remap[*pid as usize];
        }
    }

    let mut offsets = vec![0usize; partition_count + 1];
    for &pid in &part_ids {
        offsets[pid as usize + 1] += 1;
    }
    for i in 1..=partition_count {
        offsets[i] += offsets[i - 1];
    }

    let mut write = offsets.clone();
    let mut order = vec![0usize; n];
    for (i, &pid) in part_ids.iter().enumerate() {
        let dst = write[pid as usize];
        order[dst] = i;
        write[pid as usize] += 1;
    }

    let old = mem::take(clusters);
    let mut slots: Vec<Option<WorkingCluster>> = old.into_iter().map(Some).collect();
    let mut reordered = Vec::with_capacity(n);
    for src in order {
        reordered.push(slots[src].take().expect("bijection"));
    }
    *clusters = reordered;

    offsets
}

/// Locks every vertex shared between two or more groups in this level so adjacent LOD cuts
/// remain 100% watertight with zero cracks.
///
/// Adapted from `lockBoundary` in `zeux/meshoptimizer` `vendor/demo/clusterlod.h` (MIT).
fn lock_boundary_vertices(
    clusters: &[WorkingCluster],
    group_offsets: &[usize],
    position_remap: &[u32],
    crease_flags: &[SimplifyVertex],
) -> Vec<SimplifyVertex> {
    let n = position_remap.len();
    // Bit 0 = locked (seen in >= 2 groups), Bit 7 = seen in any previous group.
    let mut state = vec![0u8; n];
    let group_count = group_offsets.len() - 1;

    for gi in 0..group_count {
        let slice = &clusters[group_offsets[gi]..group_offsets[gi + 1]];
        for c in slice {
            for &v in &c.global_indices {
                let r = position_remap[v as usize] as usize;
                state[r] |= state[r] >> 7;
            }
        }
        for c in slice {
            for &v in &c.global_indices {
                let r = position_remap[v as usize] as usize;
                state[r] |= 1 << 7;
            }
        }
    }

    let mut locks = Vec::with_capacity(n);
    for i in 0..n {
        let r = position_remap[i] as usize;
        let mut flag = crease_flags[i];
        if (state[r] & 1) != 0 {
            flag |= SimplifyVertex::Lock;
        }
        locks.push(flag);
    }
    locks
}

/// Computes a conservative bounding sphere + max error enclosing all clusters in `group`,
/// verifying exact sphere containment (`dist(c_i, C) + r_i <= R`) for monotonicity across the DAG.
///
/// Adapted from `boundsMerge` in `zeux/meshoptimizer` `vendor/demo/clusterlod.h` (MIT).
fn merge_clod_bounds(group: &[WorkingCluster]) -> ClodBounds {
    let mut centers = Vec::with_capacity(group.len());
    let mut radii = Vec::with_capacity(group.len());
    let mut max_err = 0.0f32;
    for c in group {
        centers.push(c.dag_bounds.center);
        radii.push(c.dag_bounds.radius);
        max_err = max_err.max(c.dag_bounds.error);
    }

    let merged = meshopt::compute_sphere_bounds(
        PositionDataAdapter {
            data: bytemuck::cast_slice(&centers),
            position_count: centers.len(),
            position_stride: 12,
            position_offset: 0,
        },
        Some(RadiusDataAdapter {
            data: bytemuck::cast_slice(&radii),
            radius_count: radii.len(),
            radius_stride: 4,
            radius_offset: 0,
        }),
    );

    // Guarantee exact containment of every child sphere (critical for monotonic screen error!).
    let mut radius = merged.radius;
    for (&c, &r) in centers.iter().zip(&radii) {
        let needed = length(sub(c, merged.center)) + r;
        if needed > radius {
            radius = needed;
        }
    }
    radius = radius * (1.0 + SPHERE_RADIUS_EPS) + 1e-7;

    ClodBounds {
        center: merged.center,
        radius,
        error: max_err,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_group(
    group: &[WorkingCluster],
    simplified: ClodBounds,
    depth: u32,
    part_index: u32,
    material_index: u32,
    cut: bool,
    group_id: u32,
    out_mverts: &mut Vec<u32>,
    out_mtris: &mut Vec<u8>,
    out_meshlets: &mut Vec<MeshletDesc>,
    out_groups: &mut Vec<ClusterGroupDesc>,
    clod_groups: &mut Vec<ClodGroup>,
) {
    let first_meshlet = out_meshlets.len() as u32;
    for c in group {
        let vertex_offset = out_mverts.len() as u32;
        out_mverts.extend_from_slice(&c.vertices);

        // Align triangle micro-index offset to 4 bytes for GPU word loads.
        while !out_mtris.len().is_multiple_of(4) {
            out_mtris.push(0);
        }
        let triangle_offset = out_mtris.len() as u32;
        out_mtris.extend_from_slice(&c.triangles);
        while !out_mtris.len().is_multiple_of(4) {
            out_mtris.push(0);
        }

        let vcount = c.vertices.len() as u32;
        let tcount = (c.triangles.len() / 3) as u32;
        let mut flags = 0u32;
        if cut {
            flags |= MESHLET_FLAG_CUT;
        }
        if c.has_cone {
            flags |= MESHLET_FLAG_HAS_CONE;
        }

        out_meshlets.push(MeshletDesc {
            sphere: c.cull_sphere,
            cone_apex_error: [c.cone_apex[0], c.cone_apex[1], c.cone_apex[2], c.dag_bounds.error],
            cone_axis_cutoff: [c.cone_axis[0], c.cone_axis[1], c.cone_axis[2], c.cone_cutoff],
            vertex_offset,
            triangle_offset,
            group_index: group_id,
            refined_group: c.refined_group,
            part_index,
            material_index,
            vertex_triangle_counts: (vcount & 0xFFFF) | ((tcount & 0xFFFF) << 16),
            lod_level_flags: (depth & 0xFFFF) | ((flags & 0xFFFF) << 16),
        });
    }

    out_groups.push(ClusterGroupDesc {
        simplified_sphere: [
            simplified.center[0],
            simplified.center[1],
            simplified.center[2],
            simplified.radius,
        ],
        simplified_error: simplified.error,
        first_meshlet,
        meshlet_count: group.len() as u32,
        lod_level: depth,
    });

    clod_groups.push(ClodGroup {
        depth: depth as i32,
        simplified,
    });
}

fn summarize_levels(
    groups: &[ClusterGroupDesc],
    meshlets: &[MeshletDesc],
    level_count: usize,
    lod0_triangles: usize,
) -> Vec<ClusterLodLevel> {
    let mut levels: Vec<ClusterLodLevel> = (0..level_count)
        .map(|lvl| ClusterLodLevel {
            level: lvl as u32,
            group_count: 0,
            meshlet_count: 0,
            triangle_count: 0,
            vertex_ref_count: 0,
            min_error: f32::INFINITY,
            max_error: 0.0,
            triangle_ratio: 0.0,
        })
        .collect();

    for g in groups {
        let lvl = g.lod_level as usize;
        if lvl < levels.len() {
            levels[lvl].group_count += 1;
            if !g.is_terminal() && g.simplified_error.is_finite() {
                levels[lvl].min_error = levels[lvl].min_error.min(g.simplified_error);
                levels[lvl].max_error = levels[lvl].max_error.max(g.simplified_error);
            }
        }
    }

    for m in meshlets {
        let lvl = m.lod_level() as usize;
        if lvl < levels.len() {
            levels[lvl].meshlet_count += 1;
            levels[lvl].triangle_count += m.triangle_count() as usize;
            levels[lvl].vertex_ref_count += m.vertex_count() as usize;
        }
    }

    for lvl in &mut levels {
        if !lvl.min_error.is_finite() {
            lvl.min_error = 0.0;
        }
        lvl.triangle_ratio = if lod0_triangles > 0 {
            lvl.triangle_count as f32 / lod0_triangles as f32
        } else {
            0.0
        };
    }

    levels
}

#[inline]
fn is_valid_corner_triangle(corners: &[Corner], a: u32, b: u32, c: u32) -> bool {
    if a == b || b == c || c == a {
        return false;
    }
    let (ai, bi, ci) = (a as usize, b as usize, c as usize);
    if ai >= corners.len() || bi >= corners.len() || ci >= corners.len() {
        return false;
    }
    let (pa, pb, pc) = (corners[ai].place, corners[bi].place, corners[ci].place);
    if !(pa[0].is_finite()
        && pa[1].is_finite()
        && pa[2].is_finite()
        && pb[0].is_finite()
        && pb[1].is_finite()
        && pb[2].is_finite()
        && pc[0].is_finite()
        && pc[1].is_finite()
        && pc[2].is_finite())
    {
        return false;
    }
    let n = cross(sub(pb, pa), sub(pc, pa));
    let area2_sq = dot(n, n);
    area2_sq.is_finite() && area2_sq > 0.0
}

#[inline]
fn is_valid_triangle(positions: &[[f32; 3]], a: u32, b: u32, c: u32) -> bool {
    if a == b || b == c || c == a {
        return false;
    }
    let (ai, bi, ci) = (a as usize, b as usize, c as usize);
    if ai >= positions.len() || bi >= positions.len() || ci >= positions.len() {
        return false;
    }
    let (pa, pb, pc) = (positions[ai], positions[bi], positions[ci]);
    if !(pa[0].is_finite()
        && pa[1].is_finite()
        && pa[2].is_finite()
        && pb[0].is_finite()
        && pb[1].is_finite()
        && pb[2].is_finite()
        && pc[0].is_finite()
        && pc[1].is_finite()
        && pc[2].is_finite())
    {
        return false;
    }
    let n = cross(sub(pb, pa), sub(pc, pa));
    let area2_sq = dot(n, n);
    area2_sq.is_finite() && area2_sq > 0.0
}

fn filter_degenerate_in_place(indices: &mut Vec<u32>, positions: &[[f32; 3]]) {
    let mut write = 0usize;
    let len = indices.len() - (indices.len() % 3);
    let mut i = 0;
    while i < len {
        let (a, b, c) = (indices[i], indices[i + 1], indices[i + 2]);
        if is_valid_triangle(positions, a, b, c) {
            indices[write] = a;
            indices[write + 1] = b;
            indices[write + 2] = c;
            write += 3;
        }
        i += 3;
    }
    indices.truncate(write);
}

#[inline]
fn length(v: Vec3) -> f32 {
    dot(v, v).sqrt()
}

#[inline]
fn sanitize_f32(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn sanitize_error(err: f32) -> f32 {
    if err.is_finite() && err >= 0.0 {
        err
    } else {
        f32::MAX
    }
}

#[inline]
fn scale_error(error: f32, max_scale: f32) -> f32 {
    if !error.is_finite() || error >= f32::MAX * 0.5 {
        f32::MAX
    } else {
        error * max_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn sparse_lod_group_keeps_the_same_triangle_order() {
        let positions: Vec<_> = (0..4096)
            .map(|i| [(i / 64) as f32, (i % 64) as f32, (i % 7) as f32 * 0.1])
            .collect();
        let indices: Vec<_> = (0..7)
            .flat_map(|x| (0..7).flat_map(move |y| {
                let a = x * 64 + y;
                [a, a + 1, a + 64, a + 1, a + 65, a + 64]
            }))
            .collect();
        assert!(indices.len() * 8 < positions.len());
        let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&positions), 12, 0).unwrap();
        let config = MeshletConfig::default();
        let original = clusterize_indices(&indices, &adapter, &positions, config, -1, None);
        let bounds = ClodBounds { center: [4.0, 4.0, 0.0], radius: 8.0, error: 1.0 };
        let compact = clusterize_indices(&indices, &adapter, &positions, config, -1, Some(bounds));
        assert!(!original.is_empty());
        assert_eq!(original.len(), compact.len());
        for (old, new) in original.iter().zip(&compact) {
            assert_eq!(old.vertices, new.vertices);
            assert_eq!(old.triangles, new.triangles);
            assert_eq!(old.cull_sphere, new.cull_sphere);
            assert_eq!(old.cone_axis, new.cone_axis);
            assert_eq!(old.cone_cutoff, new.cone_cutoff);
        }
    }

    #[test]
    fn gpu_struct_layouts_are_16_byte_aligned() {
        assert_eq!(size_of::<MeshletVertex>(), 48);
        assert_eq!(offset_of!(MeshletVertex, place_u), 0);
        assert_eq!(offset_of!(MeshletVertex, normal_v), 16);
        assert_eq!(offset_of!(MeshletVertex, colour), 32);

        assert_eq!(size_of::<MeshletDesc>(), 80);
        assert_eq!(offset_of!(MeshletDesc, sphere), 0);
        assert_eq!(offset_of!(MeshletDesc, cone_apex_error), 16);
        assert_eq!(offset_of!(MeshletDesc, cone_axis_cutoff), 32);
        assert_eq!(offset_of!(MeshletDesc, vertex_offset), 48);
        assert_eq!(offset_of!(MeshletDesc, triangle_offset), 52);
        assert_eq!(offset_of!(MeshletDesc, group_index), 56);
        assert_eq!(offset_of!(MeshletDesc, refined_group), 60);
        assert_eq!(offset_of!(MeshletDesc, part_index), 64);
        assert_eq!(offset_of!(MeshletDesc, material_index), 68);
        assert_eq!(offset_of!(MeshletDesc, vertex_triangle_counts), 72);
        assert_eq!(offset_of!(MeshletDesc, lod_level_flags), 76);

        assert_eq!(size_of::<ClusterGroupDesc>(), 32);
        assert_eq!(offset_of!(ClusterGroupDesc, simplified_sphere), 0);
        assert_eq!(offset_of!(ClusterGroupDesc, simplified_error), 16);
        assert_eq!(offset_of!(ClusterGroupDesc, first_meshlet), 20);
        assert_eq!(offset_of!(ClusterGroupDesc, meshlet_count), 24);
        assert_eq!(offset_of!(ClusterGroupDesc, lod_level), 28);

        assert_eq!(size_of::<ClusterBvhNode>(), 32);
        assert_eq!(offset_of!(ClusterBvhNode, sphere), 0);
        assert_eq!(offset_of!(ClusterBvhNode, max_error), 16);
        assert_eq!(offset_of!(ClusterBvhNode, group_index), 20);
        assert_eq!(offset_of!(ClusterBvhNode, child_offset), 24);
        assert_eq!(offset_of!(ClusterBvhNode, child_count), 28);

        assert_eq!(size_of::<DrawIndexedIndirectCommand>(), 20);
    }

    #[test]
    fn empty_mesh_builds_and_selects_cleanly() {
        let empty = Mesh {
            corners: Vec::new(),
            triangles: Vec::new(),
            parts: Vec::new(),
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [[0.0; 3]; 2],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: None,
            foliage: None,
            ignored: Vec::new(),
        };
        let h = MeshletHierarchy::build(&empty, MeshletConfig::default());
        assert_eq!(h.lod0_triangles, 0);
        assert!(h.buffers.meshlets.is_empty());
        assert!(h.levels.is_empty());

        let cam = Camera {
            pos: [0.0, -5.0, 1.0],
            target: [0.0, 0.0, 1.0],
            vfov: 50.0,
            focus: 5.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        };
        let sel = h.select_lod_clusters(&cam, 1920, 1080, 0.5);
        assert_eq!(sel.active_triangles, 0);
        assert!(sel.selected_meshlets.is_empty());
        assert!(!h.has_multiple_parts());
        let (tris, first, counts, parts) = h.flatten_all_triangles();
        assert!(tris.is_empty() && first.is_empty() && counts.is_empty() && parts.is_empty());
    }

    #[test]
    fn flatten_all_triangles_matches_append_selected_and_part_flags() {
        // Build a 2-part synthetic grid mesh so both part_index == 0 and part_index == 1 exist.
        let mut corners = Vec::new();
        let mut triangles = Vec::new();
        let mut add_grid = |x_offset: f32| -> (u32, u32) {
            let base_v = corners.len() as u32;
            let first_t = triangles.len() as u32;
            let n = 10u32;
            for j in 0..=n {
                for i in 0..=n {
                    corners.push(Corner {
                        place: [x_offset + i as f32 * 0.1, j as f32 * 0.1, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        uv: [i as f32 / n as f32, j as f32 / n as f32],
                        colour: [1.0, 1.0, 1.0, 1.0],
                    });
                }
            }
            let stride = n + 1;
            for j in 0..n {
                for i in 0..n {
                    let a = base_v + j * stride + i;
                    let b = a + 1;
                    let c = a + stride;
                    let d = c + 1;
                    triangles.push([a, b, d]);
                    triangles.push([a, d, c]);
                }
            }
            (first_t, triangles.len() as u32 - first_t)
        };
        let (p0_first, p0_count) = add_grid(0.0);
        let (p1_first, p1_count) = add_grid(2.0);
        let two_part = Mesh {
            corners: corners.clone(),
            triangles: triangles.clone(),
            parts: vec![
                Part { node: "a".into(), material: 0, first: p0_first, count: p0_count, cut: false },
                Part { node: "b".into(), material: 0, first: p1_first, count: p1_count, cut: false },
            ],
            materials: Vec::new(),
            pictures: Vec::new(),
            bounds: [[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: None,
            foliage: None,
            ignored: Vec::new(),
        };
        let h_multi = MeshletHierarchy::build(&two_part, MeshletConfig::default());
        assert!(h_multi.has_multiple_parts());
        let (flat, first_tri, tri_counts, parts) = h_multi.flatten_all_triangles();
        let all_ids: Vec<u32> = (0..h_multi.buffers.meshlets.len() as u32).collect();
        let mut expected_tris = Vec::new();
        let mut expected_parts = Vec::new();
        h_multi.append_selected_triangles(&all_ids, &mut expected_tris, Some(&mut expected_parts));
        assert_eq!(flat, expected_tris);
        assert_eq!(first_tri.len(), all_ids.len());
        assert_eq!(tri_counts.len(), all_ids.len());
        assert_eq!(parts.len(), all_ids.len());
        let mut cursor = 0usize;
        for m in 0..all_ids.len() {
            assert_eq!(first_tri[m] as usize, cursor);
            let c = tri_counts[m] as usize;
            assert!(expected_parts[cursor..cursor + c].iter().all(|&p| p == parts[m]));
            cursor += c;
        }
        assert_eq!(cursor, flat.len());

        // Single-part mesh must report has_multiple_parts() == false.
        let one_part = Mesh {
            parts: vec![Part { node: "all".into(), material: 0, first: 0, count: triangles.len() as u32, cut: false }],
            ..two_part
        };
        let h_single = MeshletHierarchy::build(&one_part, MeshletConfig::default());
        assert!(!h_single.has_multiple_parts());
    }
}
