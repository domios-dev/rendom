//! Hardware-instanced foliage, GPU culling, hierarchical shader wind, and multi-LOD rendering
//! (Near twigs -> Middle clusters -> Far prefiltered anisotropic SGGX micro-voxels or octahedral
//! impostors) for `Way::Fast`.
//!
//! Activates only when a scene has `Build::Copies` whose models carry a `rendom.foliage/1` map.
//! Non-foliage scenes compile zero shaders and incur zero runtime cost.

use super::Bind;
use super::hidden::{self, HiddenPyramid, QueryKernels};
use crate::error::of_card;
use crate::parts::{Film, Moment, World};
use crate::shaders::Shaders;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Vec3, add, cross, dot, normalize, rotate, scale};
use rendom_core::{Digest, Error, Name};
use rendom_gpu::{
    Buffer, ClearColor, CompareOp, Device, Filter, Format, GraphicsPipeline, GraphicsPipelineDesc,
    Image, ImageDesc, Kernel,
};
use rendom_graph::{BufferId, DrawBuilder, Graph as Passes, ImageId};
use rendom_mesh::{
    BrushObstacle, FoliageVoxel, GpuWindBranch, GpuWindCorner, Mesh, PlantKind, WindBranch,
    WindCorner,
};
use rendom_scene::{Build, Scene};
use rendom_shader::{ShaderSource, Stage};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const SHADOW_MAP_SIZE: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageCam {
    eye: [f32; 3],
    z_near: f32,
    right: [f32; 3],
    inv_half_x: f32,
    forward: [f32; 3],
    inv_half_y: f32,
    up: [f32; 3],
    shift_x: f32,
    shift_y: f32,
    pixel_per_m: f32,
    width: u32,
    height: u32,
    planes: [[f32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageLight {
    sun_dir: [f32; 3],
    sun_strength: f32,
    sun_colour: [f32; 3],
    shadow_bias: f32,
    sky_horizon: [f32; 3],
    sky_strength: f32,
    sky_zenith: [f32; 3],
    fog_density: f32,
    fog_colour: [f32; 3],
    fog_start: f32,
    shadow_origin: [f32; 3],
    shadow_inv_half: f32,
    shadow_right: [f32; 3],
    shadow_far: f32,
    shadow_up: [f32; 3],
    shadow_enabled: f32,
    shadow_fwd: [f32; 3],
    shadow_ground: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageWind {
    mean_time: [f32; 4],
    travel_speed: [f32; 4],
    gust_params: [f32; 4],
    height_params: [f32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageWindSrc {
    position_radius: [f32; 4],
    axis_height: [f32; 4],
    speeds: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageInstance {
    place_scale: [f32; 4],
    turn: [f32; 4],
    colour_meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageSpeciesInfo {
    bounds_min_r: [f32; 4],
    bounds_max_h: [f32; 4],
    root_stiff: [f32; 4],
    wind_tuning: [f32; 4],
    lod_counts: [u32; 4],
    lod_offsets: [u32; 4],
    branch_meta: [u32; 4],
    voxel_dims_rad: [f32; 4],
    impostor_info: [f32; 4],
    impostor_grid: [u32; 4],
    mid_corner_off: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    chunk_count: u32,
    species_count: u32,
    max_per_bucket: u32,
    force_lod: u32,
    near_lo_px: f32,
    near_hi_px: f32,
    far_lo_px: f32,
    far_hi_px: f32,
    horizon_px: f32,
    min_px: f32,
    grass_near_px: f32,
    grass_min_px: f32,
}

// Kept in step with foliage_cull.slang. Dispatch at most 32,768 groups on X.
const FOLIAGE_CHUNK_SIZE: u32 = 256;
const FOLIAGE_GROUPS_X: u32 = 32_768;
const FOLIAGE_BUCKETS: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullChunk {
    first: u32,
    count: u32,
    species: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BucketRange {
    first_chunk: u32,
    end_chunk: u32,
    first_entry: u32,
    end_entry: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IndirectEntry {
    bucket_slot: u32,
    count: u32,
    first: u32,
    kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IndirectParams {
    species_count: u32,
    max_per_bucket: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshDrawPush {
    species_id: u32,
    bucket_slot: u32,
    is_middle: u32,
    shadow_pass: u32,
    corner_offset: u32,
    mat_cut: u32,
    base_r: f32,
    base_g: f32,
    base_b: f32,
    roughness: f32,
    translucency: f32,
    max_per_bucket: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelDrawPush {
    species_id: u32,
    bucket_slot: u32,
    first_voxel: u32,
    voxel_count: u32,
    dims_x: u32,
    dims_y: u32,
    dims_z: u32,
    shadow_pass: u32,
    max_per_bucket: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImpostorDrawPush {
    species_id: u32,
    bucket_slot: u32,
    shadow_pass: u32,
    max_per_bucket: u32,
}

#[derive(Clone)]
struct PartDraw {
    entry_index: u32,
    corner_offset: u32,
    mat_cut: u32,
    base_rgb: [f32; 3],
    roughness: f32,
    translucency: f32,
    tex_index: usize,
}

struct SpeciesDraw {
    species_id: u32,
    is_grass: bool,
    near_parts: Vec<PartDraw>,
    mid_parts: Vec<PartDraw>,
    shadow_parts: Vec<PartDraw>,
    shadow_is_mid: bool,
    fine_vox_entry: Option<(u32, u32, u32, [u32; 3])>, // (entry_idx, first_voxel, count, dims)
    coarse_vox_entry: Option<(u32, u32, u32, [u32; 3])>,
    imp_fine_entry: Option<u32>,
    imp_coarse_entry: Option<u32>,
    imp_albedo_idx: usize,
    imp_normal_idx: usize,
}

/// GPU-driven instanced foliage renderer for `Way::Fast`.
pub(crate) struct FastFoliage {
    owned_rows: Vec<(u32, u32)>,
    species: Vec<SpeciesDraw>,
    species_count: u32,
    instance_count: u32,
    max_per_bucket: u32,
    entry_count: u32,
    chunk_count: u32,
    far_use_impostor: bool,
    force_lod: u32,
    shadow_ground: bool,
    write_style: bool,
    wind_field: Option<rendom_motion::wind::Field>,
    instances_buf: Buffer,
    species_buf: Buffer,
    corners_buf: Buffer,
    normals_buf: Buffer,
    uvs_buf: Buffer,
    wind_corners_buf: Buffer,
    wind_branches_buf: Buffer,
    indices_buf: Buffer,
    voxels_buf: Buffer,
    entries_buf: Buffer,
    chunks_buf: Buffer,
    bucket_ranges_buf: Buffer,
    entry_order_buf: Buffer,
    textures: Vec<Image>,
    cull_kernel: Kernel,
    hidden_cull_kernel: Option<QueryKernels>,
    hidden_work: Vec<hidden::Work>,
    indirect_kernel: Kernel,
    compact_kernel: Kernel,
    composite_kernel: Kernel,
    pipe_mesh_color: GraphicsPipeline,
    pipe_mesh_shadow: GraphicsPipeline,
    pipe_voxel_color: Option<GraphicsPipeline>,
    pipe_impostor_color: Option<GraphicsPipeline>,
}

fn pack_oct16(n: Vec3) -> u32 {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let [mut x, mut y, z] = if l1 > 1e-6 {
        [n[0] / l1, n[1] / l1, n[2] / l1]
    } else {
        [0.0, 0.0, 1.0]
    };
    if z < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    let ix = (x.clamp(-1.0, 1.0) * 32767.0).round() as i32 as i16 as u16;
    let iy = (y.clamp(-1.0, 1.0) * 32767.0).round() as i32 as i16 as u16;
    u32::from(ix) | (u32::from(iy) << 16)
}

fn pack_tint(c: [f32; 3]) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 1023.0).round() as u32 & 0x3FF;
    q(c[0]) | (q(c[1]) << 10) | (q(c[2]) << 20)
}

// The low 30 bits hold RGB10. The matching mask lives in foliage_common.slang.
const FOLIAGE_MIRROR_ONLY: u32 = 1 << 30;

fn hash_unit(mut h: u32) -> f32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn downsample_voxels_half(src: &[FoliageVoxel], src_dims: [u32; 3]) -> ([u32; 3], Vec<FoliageVoxel>) {
    let dst_dims = [
        src_dims[0].div_ceil(2).max(1),
        src_dims[1].div_ceil(2).max(1),
        src_dims[2].div_ceil(2).max(1),
    ];
    let mut acc: BTreeMap<[u32; 3], (f32, [f32; 3], f32, [f32; 3], f32, [f32; 3], f32, f32, f32, f32, u32)> =
        BTreeMap::new();
    for &v in src {
        let [x, y, z] = v.cell_coords();
        let key = [x / 2, y / 2, z / 2];
        let (sig, leaf) = v.coverage();
        let w = (sig[0] + sig[1] + sig[2]).max(0.05);
        let r = ((v.albedo_rough & 0xFF) as f32 / 255.0).powi(2);
        let g = (((v.albedo_rough >> 8) & 0xFF) as f32 / 255.0).powi(2);
        let b = (((v.albedo_rough >> 16) & 0xFF) as f32 / 255.0).powi(2);
        let rough = ((v.albedo_rough >> 24) & 0xFF) as f32 / 255.0;
        let nx = (v.normal_spread & 0xFF) as i8 as f32 / 127.0;
        let ny = ((v.normal_spread >> 8) & 0xFF) as i8 as f32 / 127.0;
        let nz = 1.0 - nx.abs() - ny.abs();
        let trans = ((v.normal_spread >> 24) & 0xFF) as f32 / 255.0;
        let flex = (v.wind_meta & 0xFF) as f32 / 255.0;
        let e = acc.entry(key).or_insert((0.0, [0.0; 3], 0.0, [0.0; 3], 0.0, [0.0; 3], 0.0, 0.0, 0.0, 0.0, 0));
        e.0 += w;
        for a in 0..3 {
            e.1[a] = (e.1[a] + sig[a] * 0.65).min(1.0);
        }
        e.2 += leaf * w;
        e.3[0] += r * w;
        e.3[1] += g * w;
        e.3[2] += b * w;
        e.4 += rough * w;
        e.5[0] += nx * w;
        e.5[1] += ny * w;
        e.5[2] += nz * w;
        e.6 += trans * w;
        e.7 += flex * w;
        e.8 += v.ao * w;
        e.9 += v.radius_scale * w;
        e.10 += 1;
    }
    let mut out = Vec::with_capacity(acc.len());
    for ([cx, cy, cz], (wsum, sig, leaf, alb, rough, nrm, trans, flex, ao, rad, cnt)) in acc {
        let inv = 1.0 / wsum.max(1e-5);
        let q8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF;
        let leaf_s = (leaf * inv).clamp(0.0, 1.0);
        let kind = if leaf_s > 0.65 { 1 } else if leaf_s < 0.25 { 0 } else { 2 };
        let n_unit = normalize(nrm);
        let l1 = (n_unit[0].abs() + n_unit[1].abs() + n_unit[2].abs()).max(1e-5);
        let ox = ((n_unit[0] / l1).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
        let oy = ((n_unit[1] / l1).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
        let density_boost = (cnt as f32 / 3.0).clamp(0.85, 1.25);
        out.push(FoliageVoxel {
            cell_packed: FoliageVoxel::pack_cell(cx, cy, cz, kind),
            coverage_xyz_leaf: q8(sig[0]) | (q8(sig[1]) << 8) | (q8(sig[2]) << 16) | (q8(leaf_s) << 24),
            albedo_rough: q8((alb[0] * inv).sqrt())
                | (q8((alb[1] * inv).sqrt()) << 8)
                | (q8((alb[2] * inv).sqrt()) << 16)
                | (q8(rough * inv) << 24),
            normal_spread: ox | (oy << 8) | (180u32 << 16) | (q8(trans * inv) << 24),
            wind_meta: q8(flex * inv) | (q8(flex * inv) << 8) | (((cx * 37 + cy * 73 + cz * 19) & 0xFF) << 16),
            subcell_offset: [0, 0, 0, 0],
            radius_scale: ((rad * inv) * 0.92 * density_boost).clamp(0.55, 1.25),
            ao: (ao * inv).clamp(0.25, 1.0),
        });
    }
    (dst_dims, out)
}

/// Transforms a mesh-space point into the model's local coordinate frame (matching `rendom-geometry`).
fn fit_to_model(
    p: Vec3,
    mesh_mid: Vec3,
    mesh_size: Vec3,
    obj_at: Vec3,
    obj_turn: [f32; 4],
    obj_size: Vec3,
) -> Vec3 {
    let scaled = std::array::from_fn(|i| {
        let ms = mesh_size[i];
        if ms > 1e-6 {
            (p[i] - mesh_mid[i]) / ms * obj_size[i]
        } else {
            0.0
        }
    });
    add(obj_at, rotate(obj_turn, scaled))
}

fn fit_normal_to_model(
    n: Vec3,
    mesh_size: Vec3,
    obj_turn: [f32; 4],
    obj_size: Vec3,
) -> Vec3 {
    let stretched = std::array::from_fn(|i| {
        let ms = mesh_size[i];
        let os = obj_size[i].max(1e-6);
        if ms > 1e-6 { n[i] * (ms / os) } else { n[i] }
    });
    let len2 = dot(stretched, stretched);
    let unit = if len2 > 1e-10 {
        scale(stretched, len2.sqrt().recip())
    } else {
        [0.0, 0.0, 1.0]
    };
    rotate(obj_turn, unit)
}

fn plane_from_eye(eye: Vec3, n: Vec3) -> [f32; 4] {
    let len = dot(n, n).sqrt().max(1e-6);
    let u = scale(n, 1.0 / len);
    [u[0], u[1], u[2], -dot(u, eye)]
}

fn extract_scene_light(
    scene: &Scene,
    moment: &Moment,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    focus_dist: f32,
    shadow_ground: bool,
) -> FoliageLight {
    let mut sun_dir = normalize([-0.80, 0.42, 0.36]);
    let mut sun_colour = [1.0, 0.94, 0.84];
    let mut sun_strength = 1.6_f32;
    let mut sky_horizon = [0.22, 0.28, 0.36];
    let mut sky_zenith = [0.07, 0.14, 0.28];
    let mut sky_strength = 0.85_f32;
    let mut fog_density = 0.0_f32;
    let mut fog_colour = [0.18, 0.24, 0.32];
    let mut fog_start = 8.0_f32;

    let track_val = |key: &str| {
        moment
            .state
            .values
            .iter()
            .find(|(k, _)| k.as_str() == key)
            .map(|(_, v)| *v)
    };

    for (name, look) in &scene.looks {
        let get_f = |field: &str, default: f32| -> f32 {
            track_val(&format!("{name}.{field}"))
                .or_else(|| {
                    Name::new(field)
                        .ok()
                        .and_then(|n| look.values.get(&n))
                        .and_then(|v| v.first().copied())
                })
                .unwrap_or(default)
        };
        let get_v3 = |field: &str, default: [f32; 3]| -> [f32; 3] {
            let base = Name::new(field)
                .ok()
                .and_then(|n| look.values.get(&n))
                .filter(|v| v.len() >= 3)
                .map(|v| [v[0], v[1], v[2]])
                .unwrap_or(default);
            [
                track_val(&format!("{name}.{field}.x")).unwrap_or(base[0]),
                track_val(&format!("{name}.{field}.y")).unwrap_or(base[1]),
                track_val(&format!("{name}.{field}.z")).unwrap_or(base[2]),
            ]
        };
        match look.kind.as_str() {
            "light.key" => {
                let d = get_v3("direction", [-0.80, 0.42, 0.36]);
                if dot(d, d) > 1e-6 {
                    sun_dir = normalize(d);
                }
                sun_colour = get_v3("colour", [0.62, 0.80, 1.0]);
                sun_strength = get_f("strength", 1.0);
            }
            "light.sky" => {
                let dawn = get_f("dawn", 0.0).clamp(0.0, 1.0);
                let dt = dawn * dawn;
                let low = get_v3("low", [0.015, 0.023, 0.037]);
                let high = get_v3("high", [0.0016, 0.0026, 0.0044]);
                let fill = get_v3("fill", [0.0, 0.0, 0.0]);
                let d_low = get_v3("dawn_low", [0.21, 0.12, 0.07]);
                let d_high = get_v3("dawn_high", [0.012, 0.03, 0.08]);
                let d_fill = get_v3("dawn_fill", [0.026, 0.034, 0.06]);
                let mix3 = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * dt);
                let l = mix3(low, d_low);
                let h = mix3(high, d_high);
                let f = mix3(fill, d_fill);
                sky_horizon = [0, 1, 2].map(|i| l[i] + f[i]);
                sky_zenith = [0, 1, 2].map(|i| h[i] + f[i]);
                sky_strength = 1.0;
            }
            "air.fog" | "air.cold_fog" => {
                fog_density = get_f("haze", 0.0004).max(0.0);
                let c = get_v3("colour", [0.015, 0.023, 0.037]);
                fog_colour = c;
                fog_start = 4.0;
            }
            _ => {}
        }
    }

    // Build adaptive texel-snapped orthographic directional shadow frustum ahead of the camera:
    // tight (~5.5 m half-extent = 0.54 cm/texel) when inspecting a near bough, widening smoothly
    // up to 42 m (~4.1 cm/texel) for broad forest views — zero 0.5 m square shadow blocks up close!
    let shadow_half = (focus_dist * 1.45).clamp(5.5, 42.0);
    let shadow_far = (shadow_half * 5.0).clamp(60.0, 260.0);
    let shadow_fwd = scale(sun_dir, -1.0);
    let up_hint = if shadow_fwd[2].abs() < 0.96 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let shadow_right = normalize(cross(shadow_fwd, up_hint));
    let shadow_up = normalize(cross(shadow_right, shadow_fwd));
    let raw_origin = add(cam_pos, scale(cam_fwd, shadow_half * 0.55));
    let texel_world = (2.0 * shadow_half) / SHADOW_MAP_SIZE as f32;
    let snap_x = (dot(raw_origin, shadow_right) / texel_world).floor() * texel_world;
    let snap_y = (dot(raw_origin, shadow_up) / texel_world).floor() * texel_world;
    let snap_z = dot(raw_origin, shadow_fwd);
    let shadow_origin = add(
        add(scale(shadow_right, snap_x), scale(shadow_up, snap_y)),
        scale(shadow_fwd, snap_z),
    );
    let shadow_bias = (texel_world * 1.45).clamp(0.015, 0.11);

    FoliageLight {
        sun_dir,
        sun_strength,
        sun_colour,
        shadow_bias,
        sky_horizon,
        sky_strength,
        sky_zenith,
        fog_density,
        fog_colour,
        fog_start,
        shadow_origin,
        shadow_inv_half: 1.0 / shadow_half,
        shadow_right,
        shadow_far,
        shadow_up,
        shadow_enabled: if sun_strength > 0.01 { 1.0 } else { 0.0 },
        shadow_fwd,
        shadow_ground: if shadow_ground { 1.0 } else { 0.0 },
    }
}

pub(super) struct FoliageDraw {
    cam: FoliageCam,
    light: FoliageLight,
    fol_color: ImageId,
    fol_albedo: Option<ImageId>,
    fol_meta: Option<ImageId>,
    fol_depth: ImageId,
    shadow_map: ImageId,
}

impl FoliageDraw {
    pub(super) fn bind_depth<'g, 'k>(&self, shade: Bind<'g, 'k>) -> Bind<'g, 'k> {
        shade
            .constants("foliage_cam", &self.cam)
            .read("foliage_depth", self.fol_depth)
    }
}

pub(super) struct FoliageTargets {
    pub(super) hits: BufferId,
    pub(super) mean_image: ImageId,
    pub(super) style: Option<FoliageStyleTargets>,
}

pub(super) struct FoliageStyleTargets {
    pub(super) shown: BufferId,
    pub(super) linear: BufferId,
    pub(super) share: BufferId,
    pub(super) air: BufferId,
}

impl FastFoliage {
    pub(super) fn hidden_work(&self) -> &[hidden::Work] {
        &self.hidden_work
    }

    pub(super) fn count(&self) -> u32 {
        self.instance_count
    }

    /// Inspects `scene` and builds GPU-resident instanced foliage structures when any `Build::Copies`
    /// object instances models carrying a `rendom.foliage/1` map. Returns `Ok(None)` otherwise.
    pub(crate) fn new(
        gpu: &Device,
        shaders: &mut Shaders,
        film: Film<'_>,
        world: &World,
        loaded_meshes: &BTreeMap<Digest, Arc<Mesh>>,
    ) -> Result<Option<Self>, Error> {
        let scene = film.scene;

        // Helper: resolve a model name in `scene.models` to its single foliage mesh object + Mesh.
        let resolve_foliage_model = |model_name: &Name| -> Option<(&rendom_scene::Object, Arc<Mesh>)> {
            let parts = scene.models.get(model_name)?;
            if parts.len() != 1 {
                return None;
            }
            let obj = &parts[0];
            let Build::Mesh { digest, .. } = &obj.build else {
                return None;
            };
            let mesh = loaded_meshes.get(digest)?;
            mesh.foliage.as_ref()?;
            Some((obj, Arc::clone(mesh)))
        };

        // 1. Identify all `Build::Copies` groups whose models are all foliage models.
        let mut owned_groups: Vec<(usize, &rendom_scene::Object, Vec<Name>)> = Vec::new();
        for (gi, group) in world.groups.iter().enumerate() {
            if !group.copies || group.hanging.is_some() {
                continue;
            }
            let Some(obj) = scene.objects.iter().find(|o| o.id() == group.object) else {
                continue;
            };
            let Build::Copies { of, hang: None, .. } = &obj.build else {
                continue;
            };
            if of.is_empty() || !of.iter().all(|m| resolve_foliage_model(m).is_some()) {
                continue;
            }
            owned_groups.push((gi, obj, of.clone()));
        }
        if owned_groups.is_empty() {
            return Ok(None);
        }

        // 2. Collect unique foliage species & concatenate GPU buffers.
        let mut model_to_species: HashMap<Name, u32> = HashMap::new();
        let mut species_list: Vec<SpeciesDraw> = Vec::new();
        let mut species_infos: Vec<FoliageSpeciesInfo> = Vec::new();
        let mut all_corners: Vec<[f32; 3]> = Vec::new();
        let mut all_normals: Vec<u32> = Vec::new();
        let mut all_uvs: Vec<[f32; 2]> = Vec::new();
        let mut all_wind_corners: Vec<GpuWindCorner> = Vec::new();
        let mut all_wind_branches: Vec<GpuWindBranch> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        let mut all_voxels: Vec<FoliageVoxel> = Vec::new();
        let mut entries: Vec<IndirectEntry> = Vec::new();

        // Pending 2D RGBA8 texture uploads (index 0 = 1x1 opaque white fallback).
        let mut pending_tex: Vec<(String, u32, u32, Vec<u8>)> = vec![(
            "foliage_white_1x1".into(),
            1,
            1,
            vec![255, 255, 255, 255],
        )];
        let mut species_pic_map: HashMap<(u32, u32), usize> = HashMap::new();

        // Pre-count unique species so bucket slots (`species_count * 4 + sp_id`) are exact.
        let mut unique_models: Vec<Name> = Vec::new();
        for (_, _, of) in &owned_groups {
            for m in of {
                if !model_to_species.contains_key(m) {
                    let id = unique_models.len() as u32;
                    model_to_species.insert(m.clone(), id);
                    unique_models.push(m.clone());
                }
            }
        }
        let species_count = unique_models.len() as u32;

        for (sp_idx, model_name) in unique_models.iter().enumerate() {
            let sp_id = sp_idx as u32;
            let (model_obj, mesh) = resolve_foliage_model(model_name).expect("verified foliage model");
            let fol = mesh.foliage.as_ref().expect("verified foliage");
            let mesh_mid = mesh.middle();
            let mesh_size = mesh.size();
            let obj_at = model_obj.at;
            let obj_turn = model_obj.turn();
            let obj_size = model_obj.size;
            let xform_pt = |p: Vec3| fit_to_model(p, mesh_mid, mesh_size, obj_at, obj_turn, obj_size);
            let xform_n = |n: Vec3| fit_normal_to_model(n, mesh_size, obj_turn, obj_size);

            // Register this species' mesh textures.
            for (pi, pic) in mesh.pictures.iter().enumerate() {
                let tid = pending_tex.len();
                pending_tex.push((
                    format!("foliage_sp{sp_id}_tex{pi}"),
                    pic.size[0],
                    pic.size[1],
                    pic.pixels.clone(),
                ));
                species_pic_map.insert((sp_id, pi as u32), tid);
            }

            // Compute model-space bounds & root pivot.
            let near_first_corner = all_corners.len() as u32;
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            for (ci, c) in mesh.corners.iter().enumerate() {
                let mp = xform_pt(c.place);
                let mn = xform_n(c.normal);
                for a in 0..3 {
                    bmin[a] = bmin[a].min(mp[a]);
                    bmax[a] = bmax[a].max(mp[a]);
                }
                all_corners.push(mp);
                all_normals.push(pack_oct16(mn));
                all_uvs.push(c.uv);
                let mut wc = fol.corners.get(ci).copied().unwrap_or_else(WindCorner::default);
                wc.pivot = xform_pt(wc.pivot);
                all_wind_corners.push(GpuWindCorner::pack(&wc, mp));
            }
            if !bmin[0].is_finite() {
                bmin = [-0.5, -0.5, 0.0];
                bmax = [0.5, 0.5, 1.0];
            }
            let mid = [0, 1, 2].map(|a| 0.5 * (bmin[a] + bmax[a]));
            let half = [0, 1, 2].map(|a| 0.5 * (bmax[a] - bmin[a]));
            let sphere_r = dot(half, half).sqrt().max(0.05);
            let height = (bmax[2] - bmin[2]).max(0.05);

            // Upload species wind branches (pivots & tips in model space).
            let first_branch = all_wind_branches.len() as u32;
            let scale_avg = (obj_size[0] / mesh_size[0].max(1e-5)
                + obj_size[1] / mesh_size[1].max(1e-5)
                + obj_size[2] / mesh_size[2].max(1e-5))
                / 3.0;
            for b in &fol.branches {
                let mut tb: WindBranch = *b;
                tb.pivot = xform_pt(b.pivot);
                tb.tip = xform_pt(b.tip);
                tb.radius = (b.radius * scale_avg).max(0.001);
                all_wind_branches.push(GpuWindBranch::from_branch(&tb));
            }
            let branch_count = fol.branches.len() as u32;
            let root_pivot = fol
                .branches
                .first()
                .map(|b| xform_pt(b.pivot))
                .unwrap_or([mid[0], mid[1], bmin[2]]);

            let is_foliage_mat = |mi: u32| -> bool {
                fol.species.foliage_materials.contains(&mi)
                    || mesh
                        .materials
                        .get(mi as usize)
                        .is_some_and(|m| m.cut.is_some())
            };

            // Near parts.
            let near_first_idx = all_indices.len() as u32;
            let mut near_parts = Vec::new();
            for part in &mesh.parts {
                if part.count == 0 {
                    continue;
                }
                let first_idx = all_indices.len() as u32;
                let tris = &mesh.triangles[part.first as usize..(part.first + part.count) as usize];
                for t in tris {
                    all_indices.extend_from_slice(t);
                }
                let idx_count = part.count * 3;
                let mat = mesh.materials.get(part.material as usize);
                let (base_rgb, roughness, has_cut, cutoff, tex_index) = match mat {
                    Some(m) => {
                        let tid = m
                            .colour_picture
                            .and_then(|cp| species_pic_map.get(&(sp_id, cp.picture)).copied())
                            .unwrap_or(0);
                        (
                            [m.colour[0], m.colour[1], m.colour[2]],
                            m.rough,
                            m.cut.is_some(),
                            m.cut.unwrap_or(0.5),
                            tid,
                        )
                    }
                    None => ([0.45, 0.52, 0.35], 0.78, false, 0.5, 0),
                };
                let cut_q = (cutoff.clamp(0.0, 1.0) * 65535.0).round() as u32;
                let mat_cut = u32::from(has_cut) | ((cut_q & 0xFFFF) << 16);
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: sp_id * 4,
                    count: idx_count,
                    first: first_idx,
                    kind: 0,
                });
                near_parts.push(PartDraw {
                    entry_index,
                    corner_offset: near_first_corner,
                    mat_cut,
                    base_rgb,
                    roughness,
                    translucency: if is_foliage_mat(part.material) { 0.45 } else { 0.0 },
                    tex_index,
                });
            }
            let near_indices = all_indices.len() as u32 - near_first_idx;

            // Middle LOD parts (if baked).
            let mid_first_corner = all_corners.len() as u32;
            let mid_first_idx = all_indices.len() as u32;
            let mut mid_parts = Vec::new();
            if let Some(mid_lod) = &fol.middle
                && !mid_lod.corners.is_empty()
                && !mid_lod.triangles.is_empty()
            {
                for (ci, c) in mid_lod.corners.iter().enumerate() {
                    let mp = xform_pt(c.place);
                    let mn = xform_n(c.normal);
                    all_corners.push(mp);
                    all_normals.push(pack_oct16(mn));
                    all_uvs.push(c.uv);
                    let mut wc = mid_lod
                        .wind
                        .get(ci)
                        .copied()
                        .unwrap_or_else(WindCorner::default);
                    wc.pivot = xform_pt(wc.pivot);
                    all_wind_corners.push(GpuWindCorner::pack(&wc, mp));
                }
                for part in &mid_lod.parts {
                    if part.count == 0 {
                        continue;
                    }
                    let first_idx = all_indices.len() as u32;
                    let tris = &mid_lod.triangles
                        [part.first as usize..(part.first + part.count) as usize];
                    for t in tris {
                        all_indices.extend_from_slice(t);
                    }
                    let idx_count = part.count * 3;
                    let mi = part.material;
                    let mat = mesh.materials.get(mi as usize);
                    let (base_rgb, roughness, has_cut, cutoff, tex_index) = match mat {
                        Some(m) => {
                            let tid = m
                                .colour_picture
                                .and_then(|cp| species_pic_map.get(&(sp_id, cp.picture)).copied())
                                .unwrap_or(0);
                            (
                                [m.colour[0], m.colour[1], m.colour[2]],
                                m.rough,
                                m.cut.is_some(),
                                m.cut.unwrap_or(0.5),
                                tid,
                            )
                        }
                        None => ([0.45, 0.52, 0.35], 0.80, false, 0.5, 0),
                    };
                    let cut_q = (cutoff.clamp(0.0, 1.0) * 65535.0).round() as u32;
                    let mat_cut = u32::from(has_cut) | ((cut_q & 0xFFFF) << 16);
                    let entry_index = entries.len() as u32;
                    entries.push(IndirectEntry {
                        bucket_slot: sp_id * 4 + 1,
                        count: idx_count,
                        first: first_idx,
                        kind: 0,
                    });
                    mid_parts.push(PartDraw {
                        entry_index,
                        corner_offset: mid_first_corner,
                        mat_cut,
                        base_rgb,
                        roughness,
                        translucency: if is_foliage_mat(mi) { 0.40 } else { 0.0 },
                        tex_index,
                    });
                }
            }
            let mid_indices = all_indices.len() as u32 - mid_first_idx;

            // Sort solid wood parts before alpha-cutout foliage parts for Early-Z rejection.
            near_parts.sort_by_key(|p| p.mat_cut & 1);
            mid_parts.sort_by_key(|p| p.mat_cut & 1);

            // Shadow parts: reuse Middle LOD geometry when available (4-6x faster shadows!), else Near.
            let shadow_is_mid = !mid_parts.is_empty();
            let src_shadow = if shadow_is_mid { &mid_parts } else { &near_parts };
            let mut shadow_parts = Vec::with_capacity(src_shadow.len());
            for p in src_shadow {
                let src_entry = entries[p.entry_index as usize];
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: species_count * 4 + sp_id,
                    count: src_entry.count,
                    first: src_entry.first,
                    kind: 0,
                });
                shadow_parts.push(PartDraw {
                    entry_index,
                    ..p.clone()
                });
            }

            // Far & horizon prefiltered anisotropic SGGX micro-voxels.
            // In auto forest mode: Bucket 2 uses crisp 12^3 coarse voxels (~200 cells) and Bucket 3 uses
            // 6^3 ultra-coarse horizon voxels (~35-55 cells) so 50,000 trees render in < 10 ms at 4K!
            // When RENDOM_FOLIAGE_FORCE_LOD=far_fine, Bucket 2 draws full 24^3 fine voxels for close inspection.
            let want_fine_b2 = std::env::var("RENDOM_FOLIAGE_FORCE_LOD")
                .ok()
                .is_some_and(|v| v == "far_fine" || v == "voxels" || v == "3");
            let (
                fine_first_vox,
                fine_vox_count,
                coarse_first_vox,
                coarse_vox_count,
                vox_dims,
                coarse_dims,
                vox_bmin,
                vox_bmax,
            ) = if let Some(vlod) = &fol.voxels
                && !vlod.voxels.is_empty()
            {
                let (b2_dims, b2_slice): ([u32; 3], &[FoliageVoxel]) =
                    if want_fine_b2 || vlod.coarse_voxels.is_empty() {
                        (vlod.dims, &vlod.voxels)
                    } else {
                        (vlod.coarse_dims, &vlod.coarse_voxels)
                    };
                let (b3_dims, b3_vec) = if !vlod.coarse_voxels.is_empty() {
                    downsample_voxels_half(&vlod.coarse_voxels, vlod.coarse_dims)
                } else {
                    downsample_voxels_half(&vlod.voxels, vlod.dims)
                };
                let f_first = all_voxels.len() as u32;
                all_voxels.extend_from_slice(b2_slice);
                let f_count = b2_slice.len() as u32;
                let c_first = all_voxels.len() as u32;
                all_voxels.extend_from_slice(&b3_vec);
                let c_count = b3_vec.len() as u32;
                let vb0 = xform_pt(vlod.bounds[0]);
                let vb1 = xform_pt(vlod.bounds[1]);
                let vmin = [0, 1, 2].map(|a| vb0[a].min(vb1[a]));
                let vmax = [0, 1, 2].map(|a| vb0[a].max(vb1[a]));
                (
                    f_first,
                    f_count,
                    c_first,
                    c_count,
                    b2_dims,
                    b3_dims,
                    vmin,
                    vmax,
                )
            } else {
                (0, 0, 0, 0, [1, 1, 1], [1, 1, 1], bmin, bmax)
            };

            let fine_vox_entry = (fine_vox_count > 0).then(|| {
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: sp_id * 4 + 2,
                    count: fine_vox_count * 6,
                    first: 0,
                    kind: 1,
                });
                (entry_index, fine_first_vox, fine_vox_count, vox_dims)
            });
            let coarse_vox_entry = (coarse_vox_count > 0).then(|| {
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: sp_id * 4 + 3,
                    count: coarse_vox_count * 6,
                    first: 0,
                    kind: 1,
                });
                (entry_index, coarse_first_vox, coarse_vox_count, coarse_dims)
            });

            // Octahedral impostor atlases (for head-to-head comparison or impostor far mode).
            let (imp_center, imp_radius, imp_grid, imp_tile, imp_hemi, imp_albedo_idx, imp_normal_idx) =
                if let Some(imp) = &fol.impostor
                    && imp.grid > 0
                    && imp.tile_size > 0
                    && !imp.albedo_alpha.is_empty()
                {
                    let side = imp.grid * imp.tile_size;
                    let a_idx = pending_tex.len();
                    pending_tex.push((
                        format!("foliage_sp{sp_id}_imp_albedo"),
                        side,
                        side,
                        imp.albedo_alpha.clone(),
                    ));
                    let n_idx = pending_tex.len();
                    pending_tex.push((
                        format!("foliage_sp{sp_id}_imp_normal"),
                        side,
                        side,
                        imp.normal_depth.clone(),
                    ));
                    let ic = xform_pt(imp.center);
                    let ir = (imp.radius * scale_avg).max(0.05);
                    (
                        ic,
                        ir,
                        imp.grid,
                        imp.tile_size,
                        u32::from(imp.hemisphere),
                        a_idx,
                        n_idx,
                    )
                } else {
                    (mid, sphere_r, 0, 0, 1, 0, 0)
                };

            let imp_fine_entry = (imp_grid > 0).then(|| {
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: sp_id * 4 + 2,
                    count: 6,
                    first: 0,
                    kind: 1,
                });
                entry_index
            });
            let imp_coarse_entry = (imp_grid > 0).then(|| {
                let entry_index = entries.len() as u32;
                entries.push(IndirectEntry {
                    bucket_slot: sp_id * 4 + 3,
                    count: 6,
                    first: 0,
                    kind: 1,
                });
                entry_index
            });

            let is_grass = matches!(
                fol.species.kind,
                PlantKind::Grass | PlantKind::Fern | PlantKind::Moss | PlantKind::Shrub
            );
            species_infos.push(FoliageSpeciesInfo {
                bounds_min_r: [vox_bmin[0], vox_bmin[1], vox_bmin[2], sphere_r],
                bounds_max_h: [vox_bmax[0], vox_bmax[1], vox_bmax[2], height],
                root_stiff: [
                    root_pivot[0],
                    root_pivot[1],
                    root_pivot[2],
                    fol.species.stiffness.clamp(0.1, 4.0),
                ],
                wind_tuning: [
                    fol.species.damping.clamp(0.05, 1.0),
                    fol.species.flutter_hz.clamp(0.5, 25.0),
                    fol.species.tear_speed.max(0.0),
                    fol.species.pale_underside.clamp(0.0, 1.0),
                ],
                lod_counts: [near_indices, mid_indices, fine_vox_count, coarse_vox_count],
                lod_offsets: [near_first_idx, mid_first_idx, fine_first_vox, coarse_first_vox],
                branch_meta: [first_branch, branch_count, u32::from(is_grass), sp_id],
                voxel_dims_rad: [
                    vox_dims[0] as f32,
                    vox_dims[1] as f32,
                    vox_dims[2] as f32,
                    (coarse_dims[0].max(1) as f32) / (vox_dims[0].max(1) as f32),
                ],
                impostor_info: [imp_center[0], imp_center[1], imp_center[2], imp_radius],
                impostor_grid: [imp_grid, imp_tile, imp_hemi, near_first_corner],
                mid_corner_off: [mid_first_corner, 0, 0, u32::from(is_grass)],
            });

            species_list.push(SpeciesDraw {
                species_id: sp_id,
                is_grass,
                near_parts,
                mid_parts,
                shadow_parts,
                shadow_is_mid,
                fine_vox_entry,
                coarse_vox_entry,
                imp_fine_entry,
                imp_coarse_entry,
                imp_albedo_idx,
                imp_normal_idx,
            });
        }

        // 3. Gather all instanced copy rows from owned `Build::Copies` groups.
        let mut instances: Vec<FoliageInstance> = Vec::new();
        let mut owned_rows: Vec<(u32, u32)> = Vec::new();
        let mut per_species_counts: Vec<u32> = vec![0; species_count as usize];
        let mut any_non_casting = false;

        for (gi, object, of) in &owned_groups {
            let group = &world.groups[*gi];
            let count = group.table.rows();
            if count == 0 {
                continue;
            }
            if !group.casts {
                any_non_casting = true;
            }
            let first = group.first;
            let camera_flags = if object.seen == rendom_scene::Seen::Mirror {
                FOLIAGE_MIRROR_ONLY
            } else {
                0
            };
            owned_rows.push((first, first + count as u32));
            let variants = group.table.u32s("variant").unwrap_or_default();
            let scales = group.table.f32s("scale").unwrap_or_default();
            let tints = group.table.vec3s("tint").unwrap_or_default();
            let rest_slice = &world.at_hand[first as usize..first as usize + count];

            for (row_i, rest) in rest_slice.iter().enumerate() {
                let var = variants.get(row_i).copied().unwrap_or(0) as usize;
                let model_name = &of[var.min(of.len() - 1)];
                let sp_id = model_to_species[model_name];
                per_species_counts[sp_id as usize] += 1;
                let sc = scales.get(row_i).copied().unwrap_or(1.0);
                let tint = if let Some(&t) = tints.get(row_i) {
                    t
                } else {
                    // Subtle organic variation (±6% luminance/warmth) so 50k trees feel alive.
                    let h1 = hash_unit(rest.seed ^ 0x1b87_3593) - 0.5;
                    let h2 = hash_unit(rest.seed ^ 0x85eb_ca6b) - 0.5;
                    [
                        (1.0 + h1 * 0.12 + h2 * 0.06).clamp(0.82, 1.18),
                        (1.0 + h1 * 0.12).clamp(0.84, 1.16),
                        (1.0 + h1 * 0.10 - h2 * 0.05).clamp(0.82, 1.16),
                    ]
                };
                instances.push(FoliageInstance {
                    place_scale: [rest.rest_place[0], rest.rest_place[1], rest.rest_place[2], sc],
                    turn: rest.rest_turn,
                    colour_meta: [pack_tint(tint) | camera_flags, sp_id, rest.seed, group.object.0],
                });
            }
        }
        if instances.is_empty() {
            return Ok(None);
        }
        if entries.is_empty() {
            entries.push(IndirectEntry::zeroed());
        }

        // All draws are already per species. Group resident instances by species while retaining
        // the authored row order within each species, then divide each group into fixed chunks.
        instances.sort_by_key(|instance| instance.colour_meta[1]);
        let mut chunks = Vec::new();
        let mut bucket_ranges = vec![BucketRange::zeroed(); (species_count * FOLIAGE_BUCKETS) as usize];
        let mut first = 0;
        for (species, &count) in per_species_counts.iter().enumerate() {
            let first_chunk = chunks.len() as u32;
            let species = species as u32;
            let end = first + count;
            while first < end {
                let count = (end - first).min(FOLIAGE_CHUNK_SIZE);
                chunks.push(CullChunk { first, count, species });
                first += count;
            }
            let end_chunk = chunks.len() as u32;
            for slot in (species * 4..species * 4 + 4).chain([species_count * 4 + species]) {
                bucket_ranges[slot as usize].first_chunk = first_chunk;
                bucket_ranges[slot as usize].end_chunk = end_chunk;
            }
        }
        let mut entry_order: Vec<u32> = (0..entries.len() as u32).collect();
        entry_order.sort_unstable_by_key(|&i| entries[i as usize].bucket_slot);
        let mut sorted = entry_order.iter().peekable();
        let mut cursor = 0;
        for (bucket, range) in bucket_ranges.iter_mut().enumerate() {
            range.first_entry = cursor;
            while sorted.next_if(|&&i| entries[i as usize].bucket_slot as usize == bucket).is_some() {
                cursor += 1;
            }
            range.end_entry = cursor;
        }

        // Pad any empty GPU buffers to >= 1 element so Vulkan bindings are always valid.
        if all_corners.is_empty() {
            all_corners.push([0.0; 3]);
            all_normals.push(pack_oct16([0.0, 0.0, 1.0]));
            all_uvs.push([0.0; 2]);
            all_wind_corners.push(GpuWindCorner::zeroed());
        }
        if all_wind_branches.is_empty() {
            all_wind_branches.push(GpuWindBranch::zeroed());
        }
        if all_indices.is_empty() {
            all_indices.extend_from_slice(&[0, 0, 0]);
        }
        if all_voxels.is_empty() {
            all_voxels.push(FoliageVoxel::zeroed());
        }
        // 4. Upload all buffers & batch-upload all 2D RGBA8 textures in a single submission.
        let instances_buf = gpu.upload("foliage instances", &instances).map_err(of_card)?;
        let species_buf = gpu.upload("foliage species", &species_infos).map_err(of_card)?;
        let corners_buf = gpu.upload("foliage corners", &all_corners).map_err(of_card)?;
        let normals_buf = gpu.upload("foliage normals", &all_normals).map_err(of_card)?;
        let uvs_buf = gpu.upload("foliage uvs", &all_uvs).map_err(of_card)?;
        let wind_corners_buf = gpu
            .upload("foliage wind corners", &all_wind_corners)
            .map_err(of_card)?;
        let wind_branches_buf = gpu
            .upload("foliage wind branches", &all_wind_branches)
            .map_err(of_card)?;
        let indices_buf = gpu.upload("foliage indices", &all_indices).map_err(of_card)?;
        let voxels_buf = gpu.upload("foliage voxels", &all_voxels).map_err(of_card)?;
        let entries_buf = gpu.upload("foliage indirect entries", &entries).map_err(of_card)?;
        let chunks_buf = gpu.upload("foliage chunks", &chunks).map_err(of_card)?;
        let bucket_ranges_buf = gpu.upload("foliage bucket ranges", &bucket_ranges).map_err(of_card)?;
        let entry_order_buf = gpu.upload("foliage entry order", &entry_order).map_err(of_card)?;

        let mut textures = Vec::with_capacity(pending_tex.len());
        let mut stages = Vec::with_capacity(pending_tex.len());
        let mut cmds = gpu.commands().map_err(of_card)?;
        for (name, w, h, pixels) in pending_tex {
            let w = w.max(1);
            let h = h.max(1);
            let need = (w as usize) * (h as usize) * 4;
            let data = if pixels.len() >= need {
                pixels[..need].to_vec()
            } else {
                vec![255u8; need]
            };
            let img = gpu
                .image(&name, ImageDesc::new(w, h, Format::Rgba8))
                .map_err(of_card)?;
            let stage = gpu.upload(&format!("{name} stage"), &data).map_err(of_card)?;
            cmds.copy_buffer_to_image(&stage, &img).map_err(of_card)?;
            textures.push(img);
            stages.push(stage);
        }
        let sub = gpu.submit(cmds).map_err(of_card)?;
        gpu.wait(&sub, "upload foliage textures").map_err(of_card)?;
        drop(stages);

        // 5. Compile foliage compute & dynamic-rendering graphics pipelines in one parallel wave.
        let far_use_impostor = std::env::var("RENDOM_FOLIAGE_FAR_LOD")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("impostor") || v.eq_ignore_ascii_case("impostors"));
        let has_voxels = species_list
            .iter()
            .any(|s| s.fine_vox_entry.is_some() || s.coarse_vox_entry.is_some());
        let has_impostors = far_use_impostor
            && species_list
                .iter()
                .any(|s| s.imp_fine_entry.is_some() || s.imp_coarse_entry.is_some());
        let write_style = scene.film.picture.is_some();
        let with_core = |src: ShaderSource| src.include_dir(rendom_core::SLANG_FOLDER);
        let cull_src = with_core(shaders.engine("fast/foliage_cull.slang"));
        let compact_src = cull_src.clone().define("FOLIAGE_COMPACT", 1).entry("compact");
        let indirect_src = shaders.engine("fast/foliage_indirect.slang");
        let comp_src = {
            let base = with_core(shaders.engine("fast/foliage_composite.slang"));
            if write_style { base.define("WRITE_STYLE", 1) } else { base }
        };

        let ws = u32::from(write_style);
        let mesh_color_base = with_core(shaders.engine("fast/foliage_mesh.slang")).define("WRITE_STYLE", ws);
        // SHADOW_PASS=1 never reads WRITE_STYLE: omit it so toggling film.picture never recompiles shadow shaders.
        let mesh_shadow_base = with_core(shaders.engine("fast/foliage_mesh.slang")).define("SHADOW_PASS", 1);
        let vox_base = with_core(shaders.engine("fast/foliage_voxel.slang")).define("WRITE_STYLE", ws);
        let imp_base = with_core(shaders.engine("fast/foliage_impostor.slang")).define("WRITE_STYLE", ws);

        let vs_mesh_c_src = mesh_color_base.clone().define("SHADOW_PASS", 0).entry("vs_foliage_mesh").stage(Stage::Vertex);
        let fs_mesh_c_src = mesh_color_base.define("SHADOW_PASS", 0).entry("fs_foliage_mesh").stage(Stage::Fragment);
        let vs_mesh_s_src = mesh_shadow_base.clone().entry("vs_foliage_mesh").stage(Stage::Vertex);
        let fs_mesh_s_src = mesh_shadow_base.entry("fs_foliage_mesh").stage(Stage::Fragment);

        let vox_srcs = has_voxels.then(|| {
            (
                vox_base.clone().define("SHADOW_PASS", 0).entry("vs_foliage_voxel").stage(Stage::Vertex),
                vox_base.define("SHADOW_PASS", 0).entry("fs_foliage_voxel").stage(Stage::Fragment),
            )
        });
        let imp_srcs = has_impostors.then(|| {
            (
                imp_base.clone().define("SHADOW_PASS", 0).entry("vs_foliage_impostor").stage(Stage::Vertex),
                imp_base.define("SHADOW_PASS", 0).entry("fs_foliage_impostor").stage(Stage::Fragment),
            )
        });

        let mut all_ahead: Vec<&ShaderSource> = vec![
            &cull_src,
            &indirect_src,
            &compact_src,
            &comp_src,
            &vs_mesh_c_src,
            &fs_mesh_c_src,
            &vs_mesh_s_src,
            &fs_mesh_s_src,
        ];
        if let Some((ref vs, ref fs)) = vox_srcs {
            all_ahead.push(vs);
            all_ahead.push(fs);
        }
        if let Some((ref vs, ref fs)) = imp_srcs {
            all_ahead.push(vs);
            all_ahead.push(fs);
        }
        shaders.ahead(&all_ahead);

        let cull_kernel = shaders.kernel(&cull_src)?;
        let hidden_cull_kernel = if hidden::enabled() {
            Some(QueryKernels::compile(shaders, cull_src.clone().define("HIDDEN_QUERY", 1))?)
        } else {
            None
        };
        let indirect_kernel = shaders.kernel(&indirect_src)?;
        let compact_kernel = shaders.kernel(&compact_src)?;
        let composite_kernel = shaders.kernel(&comp_src)?;

        let vs_mesh_c = shaders.compile(&vs_mesh_c_src)?;
        let fs_mesh_c = shaders.compile(&fs_mesh_c_src)?;
        let vs_mesh_s = shaders.compile(&vs_mesh_s_src)?;
        let fs_mesh_s = shaders.compile(&fs_mesh_s_src)?;

        let color_formats: &[Format] = if write_style {
            &[Format::Rgba16Float, Format::Rgba16Float, Format::Rg32Uint]
        } else {
            &[Format::Rgba16Float]
        };
        let make_color = |name: &'static str, vs: &rendom_shader::Shader, fs: &rendom_shader::Shader| {
            gpu.graphics_pipeline(&GraphicsPipelineDesc {
                name,
                vertex: vs,
                fragment: fs,
                color_formats,
                depth_format: Some(Format::Depth32Float),
                samples: 1,
                cull_back: false,
                depth_test: true,
                depth_write: true,
                depth_compare: CompareOp::GreaterOrEqual,
                blend: rendom_gpu::BlendMode::None,
            })
            .map_err(of_card)
        };
        let make_shadow = |name: &'static str, vs: &rendom_shader::Shader, fs: &rendom_shader::Shader| {
            gpu.graphics_pipeline(&GraphicsPipelineDesc {
                name,
                vertex: vs,
                fragment: fs,
                color_formats: &[],
                depth_format: Some(Format::Depth32Float),
                samples: 1,
                cull_back: false,
                depth_test: true,
                depth_write: true,
                depth_compare: CompareOp::GreaterOrEqual,
                blend: rendom_gpu::BlendMode::None,
            })
            .map_err(of_card)
        };

        let pipe_mesh_color = make_color("fast.foliage.mesh", &vs_mesh_c, &fs_mesh_c)?;
        let pipe_mesh_shadow = make_shadow("fast.foliage.mesh.shadow", &vs_mesh_s, &fs_mesh_s)?;
        let pipe_voxel_color = if let Some((ref vs_src, ref fs_src)) = vox_srcs {
            let vs = shaders.compile(vs_src)?;
            let fs = shaders.compile(fs_src)?;
            Some(make_color("fast.foliage.voxel", &vs, &fs)?)
        } else {
            None
        };
        let pipe_impostor_color = if let Some((ref vs_src, ref fs_src)) = imp_srcs {
            let vs = shaders.compile(vs_src)?;
            let fs = shaders.compile(fs_src)?;
            Some(make_color("fast.foliage.impostor", &vs, &fs)?)
        } else {
            None
        };

        let force_lod = match std::env::var("RENDOM_FOLIAGE_FORCE_LOD").ok().as_deref() {
            Some("near") | Some("1") => 1,
            Some("middle") | Some("mid") | Some("2") => 2,
            Some("far") | Some("far_fine") | Some("voxels") | Some("impostor") | Some("3") => 3,
            Some("far_coarse") | Some("coarse") | Some("horizon") | Some("4") => 4,
            _ => 0,
        };
        let shadow_ground = any_non_casting
            || std::env::var("RENDOM_FOLIAGE_SHADOW_GROUND")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let max_sp_inst = per_species_counts.into_iter().max().unwrap_or(1);
        let max_per_bucket = max_sp_inst.clamp(1024, 262_144);
        let wind_field = film.wind_field()?;

        Ok(Some(Self {
            owned_rows,
            species: species_list,
            species_count,
            instance_count: instances.len() as u32,
            max_per_bucket,
            entry_count: entries.len() as u32,
            chunk_count: chunks.len() as u32,
            far_use_impostor,
            force_lod,
            shadow_ground,
            write_style,
            wind_field,
            instances_buf,
            species_buf,
            corners_buf,
            normals_buf,
            uvs_buf,
            wind_corners_buf,
            wind_branches_buf,
            indices_buf,
            voxels_buf,
            entries_buf,
            chunks_buf,
            bucket_ranges_buf,
            entry_order_buf,
            textures,
            cull_kernel,
            hidden_cull_kernel,
            hidden_work: if hidden::enabled() {
                hidden::group_positions(instances.iter().filter_map(|instance| {
                    let sp = &species_infos[instance.colour_meta[1] as usize];
                    (instance.colour_meta[0] & FOLIAGE_MIRROR_ONLY == 0
                        && sp.branch_meta[2] == 0 && sp.lod_counts[1] == 0
                        && sp.lod_counts[2] == 0 && sp.impostor_grid[0] == 0)
                        .then(|| std::array::from_fn(|i| instance.place_scale[i]))
                }))
            } else {
                Vec::new()
            },
            indirect_kernel,
            compact_kernel,
            composite_kernel,
            pipe_mesh_color,
            pipe_mesh_shadow,
            pipe_voxel_color,
            pipe_impostor_color,
        }))
    }

    /// Row ranges `[first, end)` owned by [`FastFoliage`] so the default box rasterizer skips them in O(1).
    pub(crate) fn owned_rows(&self) -> &[(u32, u32)] {
        &self.owned_rows
    }

    /// Returns `true` if `row` belongs to a foliage `Build::Copies` group drawn by [`FastFoliage`]
    /// (so the default box rasterizer must skip it).
    pub(crate) fn owns_row(&self, row: u32) -> bool {
        self.owned_rows
            .iter()
            .any(|&(first, end)| row >= first && row < end)
    }

    /// Records GPU culling, indirect draw generation, 2048² swaying sun shadow pass,
    /// and the Near/Middle/Far-Voxel/Impostor color and camera depth pass.
    pub(super) fn record_draw(
        &self,
        passes: &mut Passes,
        moment: &Moment,
        pyramid: Option<&HiddenPyramid>,
    ) -> FoliageDraw {
        let size = moment.size;
        let camera = moment.camera();
        let [right, forward, up] = camera.axes();
        let aspect = size[0] as f32 / size[1].max(1) as f32;
        let half_y = (camera.vfov.to_radians() * 0.5).tan();
        let half_x = half_y * aspect;
        let shift_x = 2.0 * half_y * camera.shift[0];
        let shift_y = 2.0 * half_y * camera.shift[1];
        let z_near = 0.02_f32;
        let z_far = 25_000.0_f32;
        let eye = camera.pos;

        let planes = [
            // Left, Right, Bottom, Top, Near, Far (inward unit normals).
            plane_from_eye(eye, add(right, scale(forward, half_x - shift_x))),
            plane_from_eye(eye, add(scale(right, -1.0), scale(forward, half_x + shift_x))),
            plane_from_eye(eye, add(up, scale(forward, half_y - shift_y))),
            plane_from_eye(eye, add(scale(up, -1.0), scale(forward, half_y + shift_y))),
            [forward[0], forward[1], forward[2], -dot(forward, eye) - z_near],
            [-forward[0], -forward[1], -forward[2], dot(forward, eye) + z_far],
        ];
        let cam = FoliageCam {
            eye,
            z_near,
            right,
            inv_half_x: 1.0 / half_x,
            forward,
            inv_half_y: 1.0 / half_y,
            up,
            shift_x,
            shift_y,
            pixel_per_m: camera.pixel_size(1.0, size[1].max(1)),
            width: size[0],
            height: size[1],
            planes,
        };

        let focus_vec = rendom_core::math::sub(camera.target, camera.pos);
        let focus_dist = dot(focus_vec, focus_vec).sqrt().max(2.0);
        let light = extract_scene_light(moment.film.scene, moment, eye, forward, focus_dist, self.shadow_ground);

        // Evaluate scene wind + active character/moving brush obstacles at this frame tick.
        let time_s = moment.tick as f32 / 48_000.0;
        let mut obstacles: Vec<BrushObstacle> = Vec::new();
        for obj in &moment.film.scene.objects {
            if obj.hidden || !moment.film.can_lead(obj) {
                continue;
            }
            if let Some(space) = moment.state.object(obj.name.as_str()).and_then(|o| o.space().ok()) {
                let rad = (space.size[0].max(space.size[1]) * 0.55).clamp(0.25, 2.5);
                obstacles.push(BrushObstacle {
                    center_radius: [space.middle[0], space.middle[1], space.middle[2], rad],
                    velocity_strength: [0.0, 0.0, 0.0, 1.0],
                });
            }
        }
        let obs_count = obstacles.len() as u32;
        if obstacles.is_empty() {
            obstacles.push(BrushObstacle::default());
        }

        let mut wind_sources: Vec<FoliageWindSrc> = Vec::new();
        let fw = if let Some(field) = &self.wind_field {
            let (mean, travel, scalar_speed, gust_strength, _) = field.clock_packet(time_s);
            let s = &field.settings;
            for src in field.source_samples(time_s) {
                wind_sources.push(FoliageWindSrc {
                    position_radius: src.position_radius,
                    axis_height: src.axis_height,
                    speeds: src.speeds,
                });
            }
            let src_count = wind_sources.len() as u32;
            FoliageWind {
                mean_time: [mean[0], mean[1], mean[2], time_s],
                travel_speed: [travel[0], travel[1], travel[2], scalar_speed],
                gust_params: [
                    gust_strength,
                    s.gust_size.max(0.5),
                    s.irregularity,
                    s.turbulence,
                ],
                height_params: [
                    s.ground,
                    s.reference_height,
                    s.height_exponent,
                    f32::from_bits(s.seed),
                ],
                counts: [src_count, obs_count, 1, u32::from(self.far_use_impostor)],
            }
        } else {
            FoliageWind {
                mean_time: [0.0, 0.0, 0.0, time_s],
                travel_speed: [0.0; 4],
                gust_params: [0.0, 10.0, 1.0, 0.0],
                height_params: [0.0, 10.0, 0.25, 0.0],
                counts: [0, obs_count, 0, u32::from(self.far_use_impostor)],
            }
        };
        if wind_sources.is_empty() {
            wind_sources.push(FoliageWindSrc::zeroed());
        }

        let instances_id = passes.buffer(&self.instances_buf);
        let species_id = passes.buffer(&self.species_buf);
        let corners_id = passes.buffer(&self.corners_buf);
        let normals_id = passes.buffer(&self.normals_buf);
        let uvs_id = passes.buffer(&self.uvs_buf);
        let wind_corners_id = passes.buffer(&self.wind_corners_buf);
        let wind_branches_id = passes.buffer(&self.wind_branches_buf);
        let indices_id = passes.buffer(&self.indices_buf);
        let voxels_id = passes.buffer(&self.voxels_buf);
        let entries_id = passes.buffer(&self.entries_buf);
        let chunks = passes.buffer(&self.chunks_buf);
        let bucket_ranges = passes.buffer(&self.bucket_ranges_buf);
        let entry_order = passes.buffer(&self.entry_order_buf);
        let brushes_id = passes.temp_buffer("foliage brushes", size_of_val(obstacles.as_slice()) as u64);
        passes.upload(brushes_id, &obstacles);
        let wind_src_id = passes.temp_buffer("foliage wind sources", size_of_val(wind_sources.as_slice()) as u64);
        passes.upload(wind_src_id, &wind_sources);

        let total_buckets = self.species_count * FOLIAGE_BUCKETS;
        let chunk_slots = u64::from(self.chunk_count) * u64::from(FOLIAGE_BUCKETS);
        let picks = passes.temp_buffer("foliage picks", u64::from(self.instance_count) * 16);
        let chunk_counts = passes.temp_buffer("foliage chunk counts", chunk_slots * 4);
        let chunk_offsets = passes.temp_buffer("foliage chunk offsets", chunk_slots * 4);
        let chunk_masks = passes.temp_buffer(
            "foliage chunk masks", chunk_slots * u64::from(FOLIAGE_CHUNK_SIZE / 32) * 4,
        );
        let visible_lists = passes.temp_buffer(
            "foliage visible lists",
            u64::from(total_buckets) * u64::from(self.max_per_bucket) * 16,
        );
        let indexed_cmds = passes.temp_buffer("foliage indexed cmds", u64::from(self.entry_count) * 20);
        let direct_cmds = passes.temp_buffer("foliage direct cmds", u64::from(self.entry_count) * 16);

        // Pass 1: GPU frustum culling + screen-coverage LOD classification.
        // Scale pixel thresholds proportionally with height so LOD switching & low-res previews stay consistent.
        let res_scale = (size[1] as f32 / 1080.0).max(0.15);
        let cparams = CullParams {
            chunk_count: self.chunk_count,
            species_count: self.species_count,
            max_per_bucket: self.max_per_bucket,
            force_lod: self.force_lod,
            near_lo_px: 205.0 * res_scale,
            near_hi_px: 275.0 * res_scale,
            // Take over with prefiltered SGGX voxels BEFORE any conifer whorl card falls below ~16 dots across.
            far_lo_px: 128.0 * res_scale,
            far_hi_px: 176.0 * res_scale,
            horizon_px: 34.0 * res_scale,
            min_px: 1.5 * res_scale,
            grass_near_px: 44.0 * res_scale,
            grass_min_px: 15.0 * res_scale,
        };
        // Wind and brush interactions can move corners outside the rest sphere.
        let pyramid = pyramid.filter(|_| fw.counts[2] == 0 && obs_count == 0);
        let cull_kernel = match (pyramid, &self.hidden_cull_kernel) {
            (Some(pyramid), Some(kernels)) => kernels.for_frame(pyramid),
            _ => &self.cull_kernel,
        };
        let cull = Bind::new(passes, "foliage cull", cull_kernel)
            .constants("cparams", &cparams)
            .constants("cam", &cam)
            .constants("light", &light)
            .read("chunks", chunks)
            .read("instances", instances_id)
            .read("species_info", species_id)
            .write("picks", picks)
            .write("chunk_counts", chunk_counts)
            .write("chunk_masks", chunk_masks);
        let cull = if let Some(pyramid) = pyramid {
            pyramid.bind(cull)
        } else {
            cull
        };
        let threads = [
            self.chunk_count.min(FOLIAGE_GROUPS_X) * FOLIAGE_CHUNK_SIZE,
            self.chunk_count.div_ceil(FOLIAGE_GROUPS_X),
        ];
        cull.threads(threads);

        // Pass 2: Scan stable chunk ranges and build indirect draw commands.
        let iparams = IndirectParams {
            species_count: self.species_count,
            max_per_bucket: self.max_per_bucket,
            _pad0: 0,
            _pad1: 0,
        };
        passes
            .pass("foliage indirect", &self.indirect_kernel)
            .constants("iparams", &iparams)
            .read("bucket_ranges", bucket_ranges)
            .read("chunk_counts", chunk_counts)
            .read("entry_order", entry_order)
            .read("entries", entries_id)
            .write("chunk_offsets", chunk_offsets)
            .write("indexed_cmds", indexed_cmds)
            .write("direct_cmds", direct_cmds)
            .threads([total_buckets, 1, 1]);
        Bind::new(passes, "foliage compact", &self.compact_kernel)
            .constants("cparams", &cparams)
            .read("chunks", chunks)
            .read("picks", picks)
            .read("chunk_masks", chunk_masks)
            .read("chunk_offsets", chunk_offsets)
            .write("visible_lists", visible_lists)
            .threads(threads);

        let tex_ids: Vec<ImageId> = self.textures.iter().map(|t| passes.image(t)).collect();

        // Pass 3: Directional sun shadow depth pass (bent trees cast swaying shadows).
        let shadow_map = passes.temp_image(
            "foliage shadow map",
            ImageDesc::new(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, Format::Depth32Float),
        );
        let mut srp = passes
            .render_pass("foliage shadow", SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
            .depth_clear(shadow_map, 0.0);
        for sp in &self.species {
            if sp.is_grass {
                continue;
            }
            let shadow_bucket = self.species_count * 4 + sp.species_id;
            for part in &sp.shadow_parts {
                let tex_id = tex_ids[part.tex_index];
                let push = MeshDrawPush {
                    species_id: sp.species_id,
                    bucket_slot: shadow_bucket,
                    is_middle: u32::from(sp.shadow_is_mid),
                    shadow_pass: 1,
                    corner_offset: part.corner_offset,
                    mat_cut: part.mat_cut,
                    base_r: part.base_rgb[0],
                    base_g: part.base_rgb[1],
                    base_b: part.base_rgb[2],
                    roughness: part.roughness,
                    translucency: part.translucency,
                    max_per_bucket: self.max_per_bucket,
                };
                let draw = DrawBuilder::new(&self.pipe_mesh_shadow)
                    .constants("dpush", &push)
                    .constants("cam", &cam)
                    .constants("light", &light)
                    .constants("fw", &fw)
                    .read("instances", instances_id)
                    .read("species_info", species_id)
                    .read("visible_lists", visible_lists)
                    .read("fol_corners", corners_id)
                    .read("fol_normals", normals_id)
                    .read("fol_uvs", uvs_id)
                    .read("fol_wind_corners", wind_corners_id)
                    .read("fol_wind_branches", wind_branches_id)
                    .read("fol_wind_sources", wind_src_id)
                    .read("fol_brushes", brushes_id)
                    .read("fol_albedo_tex", tex_id)
                    .sampler("fol_sampler", Filter::Linear);
                srp = srp.draw_indexed_indirect(
                    draw,
                    indices_id,
                    indexed_cmds,
                    u64::from(part.entry_index) * 20,
                    1,
                    20,
                );
            }
        }
        srp.finish();

        // Pass 4: HDR Foliage color + reverse-Z depth pass, ordered front-to-back by LOD tier
        // (Near -> Middle -> Far -> Horizon) so closer trunks/crowns prime Early-Z for far ridges.
        let fol_color = passes.temp_image(
            "foliage color",
            ImageDesc::new(size[0], size[1], Format::Rgba16Float),
        );
        let fol_albedo = self.write_style.then(|| {
            passes.temp_image(
                "foliage albedo",
                ImageDesc::new(size[0], size[1], Format::Rgba16Float),
            )
        });
        let fol_meta = self.write_style.then(|| {
            passes.temp_image(
                "foliage meta",
                ImageDesc::new(size[0], size[1], Format::Rg32Uint),
            )
        });
        let fol_depth = passes.temp_image(
            "foliage depth",
            ImageDesc::new(size[0], size[1], Format::Depth32Float),
        );
        let mut rp = passes
            .render_pass("foliage draw", size[0], size[1])
            .color_clear(fol_color, ClearColor::Float([0.0, 0.0, 0.0, 0.0]));
        if let (Some(albedo), Some(meta)) = (fol_albedo, fol_meta) {
            rp = rp
                .color_clear(albedo, ClearColor::Float([0.0, 0.0, 0.0, 0.0]))
                .color_clear(meta, ClearColor::Uint([0, 0, 0, 0]));
        }
        rp = rp.depth_clear(fol_depth, 0.0);

        // Tier 0: Near LOD mesh parts across all species (solid wood sorted before MASK foliage).
        for sp in &self.species {
            let base_slot = sp.species_id * 4;
            for part in &sp.near_parts {
                let tex_id = tex_ids[part.tex_index];
                let push = MeshDrawPush {
                    species_id: sp.species_id,
                    bucket_slot: base_slot,
                    is_middle: 0,
                    shadow_pass: 0,
                    corner_offset: part.corner_offset,
                    mat_cut: part.mat_cut,
                    base_r: part.base_rgb[0],
                    base_g: part.base_rgb[1],
                    base_b: part.base_rgb[2],
                    roughness: part.roughness,
                    translucency: part.translucency,
                    max_per_bucket: self.max_per_bucket,
                };
                let draw = DrawBuilder::new(&self.pipe_mesh_color)
                    .constants("dpush", &push)
                    .constants("cam", &cam)
                    .constants("light", &light)
                    .constants("fw", &fw)
                    .read("instances", instances_id)
                    .read("species_info", species_id)
                    .read("visible_lists", visible_lists)
                    .read("fol_corners", corners_id)
                    .read("fol_normals", normals_id)
                    .read("fol_uvs", uvs_id)
                    .read("fol_wind_corners", wind_corners_id)
                    .read("fol_wind_branches", wind_branches_id)
                    .read("fol_wind_sources", wind_src_id)
                    .read("fol_brushes", brushes_id)
                    .read("fol_albedo_tex", tex_id)
                    .read("fol_shadow_map", shadow_map)
                    .sampler("fol_sampler", Filter::Linear);
                rp = rp.draw_indexed_indirect(
                    draw,
                    indices_id,
                    indexed_cmds,
                    u64::from(part.entry_index) * 20,
                    1,
                    20,
                );
            }
        }

        // Tier 1: Middle LOD merged foliage clusters across all species.
        for sp in &self.species {
            let base_slot = sp.species_id * 4;
            for part in &sp.mid_parts {
                let tex_id = tex_ids[part.tex_index];
                let push = MeshDrawPush {
                    species_id: sp.species_id,
                    bucket_slot: base_slot + 1,
                    is_middle: 1,
                    shadow_pass: 0,
                    corner_offset: part.corner_offset,
                    mat_cut: part.mat_cut,
                    base_r: part.base_rgb[0],
                    base_g: part.base_rgb[1],
                    base_b: part.base_rgb[2],
                    roughness: part.roughness,
                    translucency: part.translucency,
                    max_per_bucket: self.max_per_bucket,
                };
                let draw = DrawBuilder::new(&self.pipe_mesh_color)
                    .constants("dpush", &push)
                    .constants("cam", &cam)
                    .constants("light", &light)
                    .constants("fw", &fw)
                    .read("instances", instances_id)
                    .read("species_info", species_id)
                    .read("visible_lists", visible_lists)
                    .read("fol_corners", corners_id)
                    .read("fol_normals", normals_id)
                    .read("fol_uvs", uvs_id)
                    .read("fol_wind_corners", wind_corners_id)
                    .read("fol_wind_branches", wind_branches_id)
                    .read("fol_wind_sources", wind_src_id)
                    .read("fol_brushes", brushes_id)
                    .read("fol_albedo_tex", tex_id)
                    .read("fol_shadow_map", shadow_map)
                    .sampler("fol_sampler", Filter::Linear);
                rp = rp.draw_indexed_indirect(
                    draw,
                    indices_id,
                    indexed_cmds,
                    u64::from(part.entry_index) * 20,
                    1,
                    20,
                );
            }
        }

        // Tiers 2 & 3: Far Fine & Horizon Coarse LODs across all species (Voxels default / Impostors compare).
        for bucket_off in [2u32, 3u32] {
            for sp in &self.species {
                let base_slot = sp.species_id * 4;
                if self.far_use_impostor {
                    let alb_id = tex_ids[sp.imp_albedo_idx];
                    let nrm_id = tex_ids[sp.imp_normal_idx];
                    let entry_opt = if bucket_off == 2 {
                        sp.imp_fine_entry
                    } else {
                        sp.imp_coarse_entry
                    };
                    if let Some(entry_idx) = entry_opt {
                        let push = ImpostorDrawPush {
                            species_id: sp.species_id,
                            bucket_slot: base_slot + bucket_off,
                            shadow_pass: 0,
                            max_per_bucket: self.max_per_bucket,
                        };
                        let draw = DrawBuilder::new(
                            self.pipe_impostor_color
                                .as_ref()
                                .expect("impostor pipeline compiled when far_use_impostor is active"),
                        )
                            .constants("ipush", &push)
                            .constants("cam", &cam)
                            .constants("light", &light)
                            .constants("fw", &fw)
                            .read("instances", instances_id)
                            .read("species_info", species_id)
                            .read("visible_lists", visible_lists)
                            .read("fol_wind_sources", wind_src_id)
                            .read("imp_albedo_atlas", alb_id)
                            .read("imp_normal_atlas", nrm_id)
                            .read("fol_shadow_map", shadow_map)
                            .sampler("fol_sampler", Filter::Linear);
                        rp = rp.draw_indirect(draw, direct_cmds, u64::from(entry_idx) * 16, 1, 16);
                    }
                } else {
                    let vox_opt = if bucket_off == 2 {
                        sp.fine_vox_entry
                    } else {
                        sp.coarse_vox_entry
                    };
                    if let Some((entry_idx, first_voxel, voxel_count, dims)) = vox_opt {
                        let push = VoxelDrawPush {
                            species_id: sp.species_id,
                            bucket_slot: base_slot + bucket_off,
                            first_voxel,
                            voxel_count,
                            dims_x: dims[0],
                            dims_y: dims[1],
                            dims_z: dims[2],
                            shadow_pass: 0,
                            max_per_bucket: self.max_per_bucket,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        let draw = DrawBuilder::new(
                            self.pipe_voxel_color
                                .as_ref()
                                .expect("voxel pipeline compiled when species has voxels"),
                        )
                            .constants("vpush", &push)
                            .constants("cam", &cam)
                            .constants("light", &light)
                            .constants("fw", &fw)
                            .read("instances", instances_id)
                            .read("species_info", species_id)
                            .read("visible_lists", visible_lists)
                            .read("fol_voxels", voxels_id)
                            .read("fol_wind_sources", wind_src_id)
                            .read("fol_shadow_map", shadow_map)
                            .sampler("fol_sampler", Filter::Linear);
                        rp = rp.draw_indirect(draw, direct_cmds, u64::from(entry_idx) * 16, 1, 16);
                    }
                }
            }
        }
        rp.finish();
        FoliageDraw {
            cam,
            light,
            fol_color,
            fol_albedo,
            fol_meta,
            fol_depth,
            shadow_map,
        }
    }

    pub(super) fn record_composite(
        &self,
        passes: &mut Passes,
        draw: &FoliageDraw,
        targets: FoliageTargets,
    ) {
        let FoliageTargets { hits, mean_image, style } = targets;
        let FoliageDraw {
            cam,
            light,
            fol_color,
            fol_albedo,
            fol_meta,
            fol_depth,
            shadow_map,
        } = *draw;
        let size = [cam.width, cam.height];

        // Pass 5: Depth-aware HDR composite onto `mean_image` + bent canopy ground shadows
        // (plus `hits`/`shown`/`linear`/`share`/`air` writeback when a `film.picture` style is active).
        if let (Some(FoliageStyleTargets { shown, linear, share, air }), Some(albedo), Some(meta)) =
            (style, fol_albedo, fol_meta)
        {
            passes
                .pass("foliage composite", &self.composite_kernel)
                .constants("cam", &cam)
                .constants("light", &light)
                .update("hits", hits)
                .update("shown", shown)
                .update("linear_out", linear)
                .update("share_out", share)
                .update("air_out", air)
                .read("foliage_color", fol_color)
                .read("foliage_albedo", albedo)
                .read("foliage_meta", meta)
                .read("foliage_depth", fol_depth)
                .read("foliage_shadow", shadow_map)
                .sampler("fol_sampler", Filter::Linear)
                .update("mean_image", mean_image)
                .threads([size[0], size[1], 1]);
        } else {
            passes
                .pass("foliage composite", &self.composite_kernel)
                .constants("cam", &cam)
                .constants("light", &light)
                .read("hits", hits)
                .read("foliage_color", fol_color)
                .read("foliage_depth", fol_depth)
                .read("foliage_shadow", shadow_map)
                .sampler("fol_sampler", Filter::Linear)
                .update("mean_image", mean_image)
                .threads([size[0], size[1], 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn foliage_fast_shaders_compile() {
        let compiler = rendom_shader::Compiler::new();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("slang/fast");
        let load = |file: &str| {
            ShaderSource::file(dir.join(file))
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(&dir)
        };
        for file in ["foliage_cull.slang", "foliage_indirect.slang", "foliage_composite.slang"] {
            if let Err(err) = compiler.compile(&load(file)) {
                panic!("{file} failed to compile:\n{err}");
            }
        }
        if let Err(err) = compiler.compile(&load("foliage_composite.slang").define("WRITE_STYLE", 1)) {
            panic!("foliage_composite.slang (WRITE_STYLE=1) failed to compile:\n{err}");
        }
        for (file, vs, fs) in [
            ("foliage_mesh.slang", "vs_foliage_mesh", "fs_foliage_mesh"),
            ("foliage_voxel.slang", "vs_foliage_voxel", "fs_foliage_voxel"),
            ("foliage_impostor.slang", "vs_foliage_impostor", "fs_foliage_impostor"),
        ] {
            for shadow in [0u32, 1u32] {
                for ws in [0u32, 1u32] {
                    let base = load(file).define("SHADOW_PASS", shadow).define("WRITE_STYLE", ws);
                    if let Err(err) = compiler.compile(&base.clone().entry(vs).stage(Stage::Vertex)) {
                        panic!("{file} ({vs}, shadow={shadow}, style={ws}) failed:\n{err}");
                    }
                    if let Err(err) = compiler.compile(&base.entry(fs).stage(Stage::Fragment)) {
                        panic!("{file} ({fs}, shadow={shadow}, style={ws}) failed:\n{err}");
                    }
                }
            }
        }
    }
}
