//! Meshes of triangles on the card, each different one once (and each skinned instance with its own posed corners and BLAS).

use crate::cache::{CachedMeshlets, GeometryCache, GeometryCacheStats, MeshFormsKey, MeshesLayoutKey};
use crate::foliage::{FoliageActor, FoliageDeform};
use crate::water;
use crate::world::{World, refused};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use rendom_core::{Digest, Tick};
use rendom_core::math::Vec3;
use rendom_gpu::{Accel, Buffer, Device, Memory, Mesh as Triangles, Result, ShapeRef, ShapeTable};
use rendom_mesh::{Beyond, BoneMatrix, GpuWindBranch, GpuWindCorner, Mesh, MeshletHierarchy, Picture, Skeleton};
use std::sync::Arc;

/// Minimum triangle count for a static non-skinned mesh to build a Cluster-LOD [`MeshletHierarchy`].
/// Smaller meshes pay zero meshlet build time and draw directly from `mesh_triangles`.
pub const MESHLET_MIN_TRIANGLES: usize = 16_384;

/// The buffers of mesh.slang in rendom-core and of world.slang, in the order of [`Meshes::buffers`]. The passes that place instances read
/// the first two.
pub(crate) const NAMES: [&str; 6] = ["mesh_of", "meshes", "mesh_triangles", "mesh_corners", "mesh_normals", "mesh_colours"];

/// The same fields as in mesh.slang.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshRest {
    shape: ShapeRef,
    first_triangle: u32,
    first_corner: u32,
    size: Vec3,
    first_colour: u32,
    solid: u32,
    asks: u32,
}

/// Push constants for `skin.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SkinParams {
    pub middle: Vec3,
    pub count: u32,
    pub size: Vec3,
    pub first_rest: u32,
    pub first_out: u32,
    pub first_bone: u32,
    pub skin_mode: u32,
    pub _pad: u32,
}

/// Matches `SkinWeight` in `skin.slang` (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSkinWeight {
    joints: [u32; 4],
    weights: [f32; 4],
}

/// One skinned instance (actor) sharing bind-pose buffers with any other actor using the same model,
/// while owning its own posed corners slice and dynamic BLAS.
pub(crate) struct SkinnedActor {
    pub middle: Vec3,
    pub size: Vec3,
    pub corner_count: u32,
    pub first_rest: u32,
    pub first_out: u32,
    pub first_bone: u32,
    pub blas_corners: Buffer,
    pub blas: Accel,
    pub skeleton: Skeleton,
}

/// Shared bind-pose buffers and per-actor dynamic state for all skinned meshes in the world.
pub(crate) struct Skinning {
    /// `[rest_places, rest_normals, skin_weights]`, uploaded once per unique skinned model.
    pub rest_buffers: [Buffer; 3],
    pub actors: Vec<SkinnedActor>,
    pub total_bones: u32,
}

impl Skinning {
    pub fn bytes(&self) -> u64 {
        let rest: u64 = self.rest_buffers.iter().map(Buffer::size).sum();
        let actors: u64 = self.actors.iter().map(|a| a.blas_corners.size()).sum();
        rest + actors
    }

    /// Evaluates default bone matrices (clip 0 looping if present, else rest pose) for all actors at `tick`.
    pub fn default_bones(&self, tick: Tick) -> Vec<BoneMatrix> {
        let t = tick.0 as f32 / 48_000.0;
        let mut all = Vec::with_capacity(self.total_bones as usize);
        for actor in &self.actors {
            if actor.skeleton.clips.is_empty() {
                all.extend(actor.skeleton.rest_bones());
            } else {
                all.extend(actor.skeleton.bones_at(0, t, true));
            }
        }
        all
    }
}

/// The buffers of what pictures cut out, in the order of [`Cuts::buffers`]. Only trace and shadow read them.
pub(crate) const CUT_NAMES: [&str; 4] = ["cut_meshes", "cut_parts", "cut_uv", "cut_dots"];

/// The buffers of baked `pattern_point`, in the order of [`Patterns::buffers`]. Only trace reads them, and only when present.
pub(crate) const PATTERN_NAMES: [&str; 2] = ["mesh_pattern_first", "mesh_patterns"];

/// This mesh has no baked `pattern_point`.
const NO_PATTERNS: u32 = u32::MAX;

/// Baked `pattern_point` of meshes that carry `_RENDOM_PATTERN`.
struct Patterns {
    buffers: [Buffer; 2],
}

impl Patterns {
    fn new(gpu: &Device, entries: &[&Mesh]) -> Result<Option<Self>> {
        if !entries.iter().any(|mesh| !mesh.patterns.is_empty()) {
            return Ok(None);
        }
        let mut first: Vec<u32> = Vec::with_capacity(entries.len());
        let mut all: Vec<Vec3> = Vec::new();
        let mut seen: Vec<(*const Mesh, u32)> = Vec::new();
        for mesh in entries {
            if mesh.patterns.is_empty() {
                first.push(NO_PATTERNS);
            } else if let Some(&(_, offset)) = seen.iter().find(|(ptr, _)| std::ptr::eq(*ptr, *mesh)) {
                first.push(offset);
            } else {
                let offset = all.len() as u32;
                seen.push((std::ptr::from_ref(*mesh), offset));
                first.push(offset);
                all.extend_from_slice(&mesh.patterns);
            }
        }
        // a buffer cannot be empty
        all.resize(all.len().max(1), [0.0; 3]);
        Ok(Some(Self {
            buffers: [
                gpu.upload("first pattern of each mesh", &first)?,
                gpu.upload("patterns of meshes", &all)?,
            ],
        }))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CutMesh {
    first_triangle: u32,
    first_uv: u32,
    first_part: u32,
    parts: u32,
    /// Byte offset into `cut_dots` of a dense 3D prefiltered voxel density grid (`u32::MAX` when absent).
    voxel_dot: u32,
    voxel_dims: [u32; 3],
    /// Voxel grid bounds in normalized `[-1, 1]^3` `mesh_corners` space.
    voxel_min: [f32; 3],
    _pad0: u32,
    voxel_max: [f32; 3],
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct CutPart {
    first: u32,
    first_dot: u32,
    levels: u32,
    size: [u32; 2],
    beyond: u32,
}

/// What pictures cut out of meshes.
struct Cuts {
    buffers: [Buffer; 4],
}

/// Minimum side length (in texels) of cut-out coverage mip levels.
/// Stopping at 16 dots across prevents distant foliage whorl cards from collapsing into uniform
/// 4x4/2x2/1x1 dithered rectangles while conserving exact alpha coverage from level to level.
const MIN_CUT_MIP_SIDE: usize = 16;

/// Appends a picture as a shader asks it, and its smaller versions. In the first a half is where the edge runs; all others
/// hold the share of the first that is there, floored at `MIN_CUT_MIP_SIDE` dots per side.
fn dots_of(all: &mut Vec<u8>, picture: &Picture, share: f32, cut: f32) -> u32 {
    let alpha = || picture.pixels.iter().skip(3).step_by(4).map(|a| f32::from(*a) / 255.0 * share);
    all.extend(alpha().map(|a| (a / cut.max(1e-3) * 127.5).min(255.0).round() as u8));
    let mut dots: Vec<f32> = alpha().map(|a| f32::from(u8::from(a >= cut))).collect();
    let ([mut wide, mut high], mut levels) = (picture.size.map(|side| side as usize), 1);
    while (wide / 2) >= MIN_CUT_MIP_SIDE && (high / 2) >= MIN_CUT_MIP_SIDE {
        let (w, h) = (wide / 2, high / 2);
        // an odd side gives its last dots to the last one
        let from = |at: usize, less: usize, more: usize| at * more / less..((at + 1) * more).div_ceil(less).min(more);
        let mean = |x: usize, y: usize| {
            let own = from(y, h, high).flat_map(|v| from(x, w, wide).map(move |u| v * wide + u));
            let (sum, count) = own.fold((0.0, 0.0), |(sum, count), at| (sum + dots[at], count + 1.0));
            sum / count
        };
        let next: Vec<f32> = (0..w * h).map(|at| mean(at % w, at / w)).collect();
        all.extend(next.iter().map(|share| (share * 255.0).round() as u8));
        (dots, wide, high) = (next, w, h);
        levels += 1;
    }
    levels
}

impl Cuts {
    fn new(gpu: &Device, entries: &[&Mesh], first_triangles: &[u32]) -> Result<Option<Self>> {
        if !entries.iter().any(|mesh| mesh.parts.iter().any(|part| part.cut)) {
            return Ok(None);
        }
        let (mut meshes, mut parts) = (Vec::new(), Vec::<CutPart>::new());
        let (mut uv, mut dots) = (Vec::new(), Vec::<u8>::new());
        let mut seen: Vec<(*const Mesh, CutMesh)> = Vec::new();
        for (mesh, &first_triangle) in entries.iter().zip(first_triangles) {
            if let Some(&(_, cached)) = seen.iter().find(|(ptr, _)| std::ptr::eq(*ptr, *mesh)) {
                meshes.push(cached);
                continue;
            }
            let first_part = parts.len() as u32;
            // each material once, however many parts have it
            let mut done: Vec<(u32, CutPart)> = Vec::new();
            for part in mesh.parts.iter().filter(|part| part.cut) {
                let old = done.iter().find(|(material, _)| *material == part.material).map(|(_, old)| *old);
                let own = old.unwrap_or_else(|| {
                    let material = &mesh.materials[part.material as usize];
                    let paint = material.colour_picture.expect("only a picture cuts through a triangle");
                    let picture = &mesh.pictures[paint.picture as usize];
                    let first_dot = dots.len() as u32;
                    let levels = dots_of(&mut dots, picture, material.colour[3], material.cut.unwrap_or(0.5));
                    let beyond = paint.beyond.map(|how| match how {
                        Beyond::Repeat => 0,
                        Beyond::Mirror => 1,
                        Beyond::Hold => 2,
                    });
                    CutPart { first: 0, first_dot, levels, size: picture.size, beyond: beyond[0] | beyond[1] << 2 }
                });
                done.push((part.material, own));
                parts.push(CutPart { first: part.first, ..own });
            }
            let count = parts.len() as u32 - first_part;
            let (voxel_dot, voxel_dims, voxel_min, voxel_max) = if count > 0
                && let Some(vlod) = mesh.foliage.as_ref().and_then(|f| f.voxels.as_ref())
                && !vlod.voxels.is_empty()
                && vlod.dims[0] > 0
                && vlod.dims[1] > 0
                && vlod.dims[2] > 0
            {
                let [dx, dy, dz] = vlod.dims;
                let total = (dx as usize) * (dy as usize) * (dz as usize);
                let first_v = dots.len() as u32;
                let mut grid = vec![0u8; total];
                for v in &vlod.voxels {
                    let [vx, vy, vz] = v.cell_coords();
                    let (vx, vy, vz) = (vx as usize, vy as usize, vz as usize);
                    if vx < dx as usize && vy < dy as usize && vz < dz as usize {
                        let ([sx, sy, sz], _) = v.coverage();
                        let dens = (((sx + sy + sz) / 3.0).clamp(0.0, 1.0) * 255.0).round() as u8;
                        let idx = (vz * dy as usize + vy) * dx as usize + vx;
                        grid[idx] = grid[idx].max(dens);
                    }
                }
                dots.extend_from_slice(&grid);
                let (middle, msize) = (mesh.middle(), size(mesh));
                let into = |p: Vec3| {
                    std::array::from_fn(|a| (2.0 * (p[a] - middle[a]) / msize[a]).clamp(-1.0, 1.0))
                };
                (first_v, vlod.dims, into(vlod.bounds[0]), into(vlod.bounds[1]))
            } else {
                (u32::MAX, [0; 3], [-1.0; 3], [1.0; 3])
            };
            let entry = CutMesh {
                first_triangle,
                first_uv: uv.len() as u32,
                first_part,
                parts: count,
                voxel_dot,
                voxel_dims,
                voxel_min,
                _pad0: 0,
                voxel_max,
                _pad1: 0,
            };
            if count > 0 {
                uv.extend(mesh.corners.iter().map(|corner| corner.uv));
            }
            seen.push((std::ptr::from_ref(*mesh), entry));
            meshes.push(entry);
        }
        dots.resize(dots.len().next_multiple_of(4), 0);
        Ok(Some(Self {
            buffers: [
                gpu.upload("meshes that are cut", &meshes)?,
                gpu.upload("cut parts", &parts)?,
                gpu.upload("uv of cut meshes", &uv)?,
                gpu.upload("what is cut out", &dots)?,
            ],
        }))
    }
}

/// Per-entry static Cluster-LOD metadata linking a mesh entry to its slice in [`LodMeshletGpu`].
#[derive(Clone)]
pub(crate) struct StaticMeshletEntry {
    pub hierarchy: Arc<MeshletHierarchy>,
    pub meshlet_first_tri: Arc<[u32]>,
    pub meshlet_tri_counts: Arc<[u32]>,
    pub lod_tri_base: u32,
    pub lod_meshlet_base: u32,
}

/// GPU-resident static Cluster-LOD buffers shared across all instances of heavy static meshes.
pub(crate) struct LodMeshletGpu {
    /// Flat `[u32; 3]` original corner indices for all meshlets across all LOD levels (`Memory::Device`).
    pub triangles: Buffer,
    /// Per-meshlet starting triangle offset into `triangles` (1 `u32` per meshlet).
    pub meshlet_first_tri: Buffer,
    /// Per-meshlet `Mesh::parts` index (1 `u32` per meshlet); `None` when all LOD meshes are single-part.
    pub meshlet_parts: Option<Buffer>,
}

impl LodMeshletGpu {
    fn bytes(&self) -> u64 {
        self.triangles.size()
            + self.meshlet_first_tri.size()
            + self.meshlet_parts.as_ref().map_or(0, Buffer::size)
    }
}

pub(crate) struct Meshes {
    pub buffers: [Buffer; 6],
    /// One ray structure for each static form and one dynamic structure for each skinned actor.
    pub shapes: ShapeTable,
    /// What `meshes` holds at the end of the film.
    last: Vec<MeshRest>,
    /// Triangle count (`solid + asked`) for each entry in `last`, for direct raster draws.
    last_counts: Vec<u32>,
    /// The meshes that change by baked moments: their number, and from which tick on they are which of these.
    changing: Vec<(usize, Vec<(Tick, MeshRest, u32)>)>,
    /// CPU copy of `mesh_of` (1-based entry index per row, 0 = not a mesh) for building raster draw lists.
    of_cpu: Vec<u32>,
    cuts: Option<Cuts>,
    patterns: Option<Patterns>,
    /// Skinned actors and their shared bind-pose buffers, if any mesh carries a skeleton.
    pub skinning: Option<Skinning>,
    /// Wind-deformed foliage actors and their shared rest/wind buffers, if any standalone mesh carries a wind map.
    pub foliage: Option<FoliageDeform>,
    pub water: Vec<water::Actor>,
    /// Identity addresses used only for matching live inputs, not for accessing mesh data.
    /// One per entry of `meshes` (static deduplicated; one entry per skinned actor),
    /// their optional content digests, and whether each entry is skinned.
    entries: Vec<usize>,
    entry_keys: Vec<Option<Digest>>,
    entries_skinned: Vec<bool>,
    /// Number of static compacted BLASes inside `shapes` (for cache reuse accounting).
    static_blas_count: usize,
    /// Optional Cluster-LOD meshlet entry per mesh (populated for static single-moment meshes >= 16k tris
    /// when `World::meshlets` is enabled for `Way::Fast`).
    meshlets: Vec<Option<StaticMeshletEntry>>,
    /// GPU-resident Cluster-LOD index & per-meshlet lookup buffers shared across all instances.
    lod_gpu: Option<LodMeshletGpu>,
    /// Number of non-empty meshlet hierarchies held by this bundle (for cache reuse accounting).
    meshlet_count: usize,
}

/// A direction in two times 16 bits: folded onto an octahedron and that laid flat. No direction is off by more than
/// a hundredth of a degree.
fn fold(n: Vec3) -> u32 {
    let sum = n.iter().map(|x| x.abs()).sum::<f32>().max(1e-20);
    let [x, y, z] = n.map(|a| a / sum);
    let sign = |a: f32| if a >= 0.0 { 1.0 } else { -1.0 };
    let flat = if z >= 0.0 { [x, y] } else { [(1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)] };
    let [x, y] = flat.map(|a| (a * 32767.0).round() as i16 as u16);
    u32::from(x) | u32::from(y) << 16
}

/// This mesh has no colours at its corners.
const NO_COLOURS: u32 = u32::MAX;

/// A colour of linear light. Its roots are kept, so that dark ones have steps as fine as the eye.
fn pack([red, green, blue, _]: [f32; 4]) -> u32 {
    let ten = |x: f32| (x.clamp(0.0, 1.0).sqrt() * 1023.0).round() as u32;
    ten(red) | ten(green) << 10 | ten(blue) << 20
}

/// The box of a mesh; one without any thickness gets a little, for nothing can be measured by zero.
fn size(mesh: &Mesh) -> Vec3 {
    let size = mesh.size();
    let least = 1e-3 * size.iter().copied().fold(0.0, f32::max);
    size.map(|x| if x > 0.0 { x } else { least })
}

/// Its corners in the box from -1 to 1.
fn unit(mesh: &Mesh) -> Vec<Vec3> {
    let (middle, size) = (mesh.middle(), size(mesh));
    let into = |place: Vec3| std::array::from_fn(|i| (2.0 * (place[i] - middle[i]) / size[i]).clamp(-1.0, 1.0));
    mesh.corners.iter().map(|corner| into(corner.place)).collect()
}

/// Shared static data uploaded once per unique skinned `&Mesh`.
struct SharedSkinned {
    ptr: *const Mesh,
    first_triangle: u32,
    first_colour: u32,
    first_rest: u32,
    blas_indices: Buffer,
}

/// Shared static data uploaded once per unique wind-mapped foliage `&Mesh`.
struct SharedFoliage {
    ptr: *const Mesh,
    first_triangle: u32,
    first_colour: u32,
    first_rest: u32,
    first_branch: u32,
    branch_count: u32,
    blas_indices: Buffer,
}

impl Meshes {
    /// `None`: the world has no meshes. Waits until the card has built static meshes,
    /// reusing resident GPU buffers and compacted static BLASes from `cache` when unchanged.
    pub fn new_cached(
        gpu: &Device,
        world: &World,
        water_pools: &[water::Pool],
        mut cache: Option<&mut GeometryCache>,
    ) -> Result<Option<Arc<Self>>> {
        if let Some(c) = cache.as_deref_mut() {
            c.last_stats = GeometryCacheStats::default();
        }
        for model in &world.models {
            for pieces in &model.pieces {
                if pieces.shapes.mesh.is_some_and(|m| m.skeleton.is_some()) {
                    return refused(
                        "mesh.copies_skinned",
                        "a model for copies holds a mesh with a skeleton".into(),
                        "Put one object for each person instead of copies; they share the model on the card.",
                    );
                }
            }
        }
        let of_models = world.models.iter().flat_map(|model| &model.pieces);
        let all = || world.pieces.iter().chain(of_models.clone());

        // Check whole-bundle cache if every mesh carries a content digest.
        let mut all_have_keys = true;
        let mut any_mesh = false;
        let mut layout_groups = Vec::new();
        for pieces in all() {
            if let Some(mesh) = pieces.shapes.mesh {
                any_mesh = true;
                if mesh.skeleton.is_some() && mesh.moments.len() > 1 {
                    return refused(
                        "mesh.file",
                        format!("a skinned mesh carries {} baked moments", mesh.moments.len()),
                        "Use either a skeleton or --frames (one mesh per moment), not both.",
                    );
                }
                if let Some(key) = pieces.shapes.mesh_key {
                    layout_groups.push((pieces.rest.len(), Some((key, mesh.ticks(), pieces.shapes.mesh_colour_key))));
                } else {
                    all_have_keys = false;
                    layout_groups.push((pieces.rest.len(), None));
                }
            } else {
                layout_groups.push((pieces.rest.len(), None));
            }
        }
        if !any_mesh {
            return Ok(None);
        }
        let layout_key = (all_have_keys && cache.is_some() && water_pools.is_empty()).then_some(MeshesLayoutKey {
            groups: layout_groups,
            meshlets: world.meshlets,
        });
        if let (Some(c), Some(key)) = (cache.as_deref_mut(), &layout_key)
            && let Some(bundle) = c.get_meshes_bundle(key)
        {
            c.last_stats = GeometryCacheStats {
                blas_reused: bundle.static_blas_count,
                blas_built: 0,
                meshes_bundle_hit: true,
                meshlets_reused: if world.meshlets { bundle.meshlet_count } else { 0 },
                meshlets_built: 0,
            };
            return Ok(Some(bundle));
        }

        // Entries in `meshes`: static meshes deduplicated by key (or pointer); each skinned or wind-deformed
        // standalone foliage object gets its own dynamic actor entry.
        let mut entries: Vec<&Mesh> = Vec::new();
        let mut entry_keys: Vec<Option<Digest>> = Vec::new();
        let mut entry_foliage_piece: Vec<Option<rendom_core::PieceRest>> = Vec::new();
        let mut of: Vec<u32> = Vec::new();
        let world_piece_count = world.pieces.len();
        for (pi, pieces) in all().enumerate() {
            let in_model = pi >= world_piece_count;
            let number = pieces.shapes.mesh.map_or(0, |mesh| {
                let key = pieces.shapes.mesh_key;
                let is_foliage_actor = !in_model && mesh.skeleton.is_none() && mesh.foliage.is_some();
                if mesh.skeleton.is_some() {
                    entries.push(mesh);
                    entry_keys.push(key);
                    entry_foliage_piece.push(None);
                    entries.len() as u32
                } else if is_foliage_actor {
                    entries.push(mesh);
                    entry_keys.push(key);
                    entry_foliage_piece.push(pieces.rest.first().copied());
                    entries.len() as u32
                } else {
                    let place = entries.iter().zip(&entry_keys).zip(&entry_foliage_piece).position(|((old, old_key), fol_p)| {
                        old.skeleton.is_none()
                            && fol_p.is_none()
                            && match (key, *old_key) {
                                (Some(a), Some(b)) => a == b,
                                _ => std::ptr::eq(*old, mesh),
                            }
                    });
                    place.unwrap_or_else(|| {
                        entries.push(mesh);
                        entry_keys.push(key);
                        entry_foliage_piece.push(None);
                        entries.len() - 1
                    }) as u32
                        + 1
                }
            });
            of.resize(of.len() + pieces.rest.len(), number);
        }
        if entries.is_empty() {
            return Ok(None);
        }
        let pools: Vec<_> = entry_keys.iter().map(|key| {
            water_pools.iter().find(|pool| Some(pool.mesh) == *key)
        }).collect();
        // Check 32-bit buffer limits (accounting for shared triangles across skinned actors).
        let mut unique_tris = 0usize;
        let mut seen_ptrs: Vec<*const Mesh> = Vec::new();
        for mesh in &entries {
            if !seen_ptrs.iter().any(|p| std::ptr::eq(*p, *mesh)) {
                seen_ptrs.push(std::ptr::from_ref(*mesh));
                unique_tris += mesh.triangles.len();
            }
        }
        let total_corners: usize = entries.iter().map(|m| m.corners.len()).sum();
        if unique_tris.max(total_corners) * 12 > u32::MAX as usize {
            return refused(
                "mesh.too_many",
                format!("{} meshes with {unique_tris} triangles and {total_corners} corners together", entries.len()),
                "Use simpler files, or draw one static mesh many times: copies cost no triangles.",
            );
        }

        // Build or reuse static compacted BLASes (bit-identical to cold path; unchanged meshes skip GPU pack).
        enum StaticEntry {
            Cached(Vec<Accel>),
            Built { count: usize, key: Option<MeshFormsKey> },
        }
        let mut static_entries: Vec<StaticEntry> = Vec::new();
        let mut static_to_pack = Vec::new();
        let mut blas_reused = 0usize;
        let mut blas_built = 0usize;
        for (n, ((mesh, key), fol_piece)) in entries.iter().zip(&entry_keys).zip(&entry_foliage_piece).enumerate() {
            if mesh.skeleton.is_some() || fol_piece.is_some() || pools[n].is_some() {
                continue;
            }
            let blas_key = key.map(|digest| MeshFormsKey {
                digest,
                ticks: mesh.ticks(),
            });
            if let (Some(c), Some(k)) = (cache.as_deref(), &blas_key)
                && let Some(cached) = c.get_static_blas(k)
            {
                blas_reused += cached.len();
                static_entries.push(StaticEntry::Cached(cached.to_vec()));
                continue;
            }
            let corners = unit(mesh);
            let forms = mesh.forms();
            let present = forms.iter().filter(|form| form[1] > 0).count();
            blas_built += present;
            static_entries.push(StaticEntry::Built {
                count: present,
                key: blas_key,
            });
            for [first, count, solid] in forms {
                if count == 0 {
                    continue;
                }
                let own = &mesh.triangles[first as usize..(first + count) as usize];
                let low = own.iter().flatten().copied().min().unwrap_or(0);
                let high = own.iter().flatten().copied().max().unwrap_or(0);
                let own: Vec<[u32; 3]> = own.iter().map(|t| t.map(|n| n - low)).collect();
                let shape = Triangles {
                    corners: gpu.upload("corners of a mesh", &corners[low as usize..=high as usize])?,
                    corner_count: high - low + 1,
                    indices: gpu.upload("triangles of a mesh", &own)?,
                    triangles: solid,
                    asked: count - solid,
                };
                static_to_pack.push((format!("mesh {n}"), shape));
            }
        }
        let packed_shapes = if static_to_pack.is_empty() {
            Vec::new()
        } else {
            gpu.packed_meshes(static_to_pack)?
        };
        let mut packed_iter = packed_shapes.into_iter();
        let mut static_shapes_all: Vec<Accel> = Vec::with_capacity(blas_reused + blas_built);
        for entry in static_entries {
            match entry {
                StaticEntry::Cached(cached) => static_shapes_all.extend(cached),
                StaticEntry::Built { count, key } => {
                    let built: Vec<Accel> = packed_iter.by_ref().take(count).collect();
                    if let (Some(c), Some(k)) = (cache.as_deref_mut(), key) {
                        c.insert_static_blas(k, built.clone());
                    }
                    static_shapes_all.extend(built);
                }
            }
        }
        let static_blas_count = static_shapes_all.len();
        let mut shapes = ShapeTable::from_shapes(static_shapes_all);
        let mut packed_indices = 0..static_blas_count;

        // Assemble shared buffers + per-actor dynamic BLASes & skinning metadata.
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        let mut corners: Vec<Vec3> = Vec::new();
        let mut normals: Vec<u32> = Vec::new();
        let mut colours: Vec<u32> = Vec::new();
        let mut last: Vec<MeshRest> = Vec::new();
        let mut last_counts: Vec<u32> = Vec::new();
        let mut changing: Vec<(usize, Vec<(Tick, MeshRest, u32)>)> = Vec::new();
        let mut first_triangles: Vec<u32> = Vec::with_capacity(entries.len());

        let mut shared_skinned: Vec<SharedSkinned> = Vec::new();
        let mut rest_places: Vec<Vec3> = Vec::new();
        let mut rest_normals: Vec<Vec3> = Vec::new();
        let mut skin_weights: Vec<GpuSkinWeight> = Vec::new();
        let mut actors: Vec<SkinnedActor> = Vec::new();
        let mut total_bones: u32 = 0;

        let mut shared_foliage: Vec<SharedFoliage> = Vec::new();
        let mut fol_rest_places: Vec<Vec3> = Vec::new();
        let mut fol_rest_normals: Vec<Vec3> = Vec::new();
        let mut fol_wind_corners: Vec<GpuWindCorner> = Vec::new();
        let mut fol_wind_branches: Vec<GpuWindBranch> = Vec::new();
        let mut foliage_actors: Vec<FoliageActor> = Vec::new();
        let mut water = Vec::new();

        for (number, (mesh, fol_piece)) in entries.iter().zip(&entry_foliage_piece).enumerate() {
            if let Some(pool) = pools[number] {
                let first_triangle = triangles.len() as u32;
                let first_corner = corners.len() as u32;
                let resting = unit(mesh);
                let actor = water::Actor::new(gpu, pool, mesh, &resting, first_corner)?;
                triangles.extend_from_slice(&mesh.triangles);
                corners.extend(resting);
                normals.resize(corners.len(), fold([0.0, 0.0, 1.0]));
                let count = mesh.triangles.len() as u32;
                last.push(MeshRest {
                    shape: shapes.push(actor.blas.clone()),
                    first_triangle,
                    first_corner,
                    size: size(mesh),
                    first_colour: NO_COLOURS,
                    solid: count,
                    asks: 2,
                });
                last_counts.push(count);
                first_triangles.push(first_triangle);
                water.push(actor);
            } else if let Some(skel) = &mesh.skeleton {
                let shared_idx = if let Some(idx) = shared_skinned.iter().position(|s| std::ptr::eq(s.ptr, *mesh)) {
                    idx
                } else {
                    let first_triangle = triangles.len() as u32;
                    triangles.extend_from_slice(&mesh.triangles);
                    let coloured = mesh.corners.iter().any(|corner| corner.colour[..3] != [1.0; 3]);
                    let first_colour = if coloured { colours.len() as u32 } else { NO_COLOURS };
                    if coloured {
                        colours.extend(mesh.corners.iter().map(|corner| pack(corner.colour)));
                    }
                    let first_rest = rest_places.len() as u32;
                    rest_places.extend_from_slice(&skel.rest_places);
                    rest_normals.extend_from_slice(&skel.rest_normals);
                    skin_weights.extend(skel.weights.iter().map(|w| GpuSkinWeight {
                        joints: w.joints.map(u32::from),
                        weights: w.weights,
                    }));
                    let blas_indices = gpu.upload("triangles of skinned mesh", &mesh.triangles)?;
                    shared_skinned.push(SharedSkinned {
                        ptr: std::ptr::from_ref(*mesh),
                        first_triangle,
                        first_colour,
                        first_rest,
                        blas_indices,
                    });
                    shared_skinned.len() - 1
                };
                let shared = &shared_skinned[shared_idx];
                let first_out = corners.len() as u32;
                let init_corners = unit(mesh);
                corners.extend_from_slice(&init_corners);
                normals.extend(mesh.corners.iter().map(|c| fold(c.normal)));

                let [_, count, solid] = mesh.forms()[0];
                let blas_corners = gpu.upload(&format!("skinned corners {number}"), &init_corners)?;
                let blas = gpu.dynamic_mesh_accel(
                    &format!("skinned mesh {number}"),
                    Triangles {
                        corners: blas_corners.clone(),
                        corner_count: mesh.corners.len() as u32,
                        indices: shared.blas_indices.clone(),
                        triangles: solid,
                        asked: count - solid,
                    },
                )?;
                let rest = MeshRest {
                    shape: shapes.push(blas.clone()),
                    first_triangle: shared.first_triangle,
                    first_corner: first_out,
                    size: size(mesh),
                    first_colour: shared.first_colour,
                    solid,
                    asks: u32::from(solid < count),
                };
                last.push(rest);
                last_counts.push(count);
                first_triangles.push(shared.first_triangle);

                let bone_count = skel.joints.len() as u32;
                actors.push(SkinnedActor {
                    middle: mesh.middle(),
                    size: size(mesh),
                    corner_count: mesh.corners.len() as u32,
                    first_rest: shared.first_rest,
                    first_out,
                    first_bone: total_bones,
                    blas_corners,
                    blas,
                    skeleton: skel.clone(),
                });
                total_bones += bone_count;
            } else if let (Some(fol), Some(piece_rest)) = (&mesh.foliage, *fol_piece) {
                let shared_idx = if let Some(idx) = shared_foliage.iter().position(|s| std::ptr::eq(s.ptr, *mesh)) {
                    idx
                } else {
                    let first_triangle = triangles.len() as u32;
                    triangles.extend_from_slice(&mesh.triangles);
                    let coloured = mesh.corners.iter().any(|corner| corner.colour[..3] != [1.0; 3]);
                    let first_colour = if coloured { colours.len() as u32 } else { NO_COLOURS };
                    if coloured {
                        colours.extend(mesh.corners.iter().map(|corner| pack(corner.colour)));
                    }
                    let first_rest = fol_rest_places.len() as u32;
                    fol_rest_places.extend(mesh.corners.iter().map(|c| c.place));
                    fol_rest_normals.extend(mesh.corners.iter().map(|c| c.normal));
                    fol_wind_corners.extend(fol.pack_gpu_corners(&mesh.corners));
                    let first_branch = fol_wind_branches.len() as u32;
                    let packed_branches = fol.pack_gpu_branches();
                    let branch_count = packed_branches.len() as u32;
                    fol_wind_branches.extend(packed_branches);
                    let blas_indices = gpu.upload("triangles of foliage mesh", &mesh.triangles)?;
                    shared_foliage.push(SharedFoliage {
                        ptr: std::ptr::from_ref(*mesh),
                        first_triangle,
                        first_colour,
                        first_rest,
                        first_branch,
                        branch_count,
                        blas_indices,
                    });
                    shared_foliage.len() - 1
                };
                let shared = &shared_foliage[shared_idx];
                let first_out = corners.len() as u32;
                let init_corners = unit(mesh);
                corners.extend_from_slice(&init_corners);
                normals.extend(mesh.corners.iter().map(|c| fold(c.normal)));

                let [_, count, solid] = mesh.forms()[0];
                let blas_corners = gpu.upload(&format!("foliage corners {number}"), &init_corners)?;
                let blas = gpu.dynamic_mesh_accel(
                    &format!("foliage mesh {number}"),
                    Triangles {
                        corners: blas_corners.clone(),
                        corner_count: mesh.corners.len() as u32,
                        indices: shared.blas_indices.clone(),
                        triangles: solid,
                        asked: count - solid,
                    },
                )?;
                let msize = size(mesh);
                let rest = MeshRest {
                    shape: shapes.push(blas.clone()),
                    first_triangle: shared.first_triangle,
                    first_corner: first_out,
                    size: msize,
                    first_colour: shared.first_colour,
                    solid,
                    asks: u32::from(solid < count),
                };
                last.push(rest);
                last_counts.push(count);
                first_triangles.push(shared.first_triangle);

                let world_scale = std::array::from_fn(|k| {
                    if msize[k].abs() > 1e-6 { piece_rest.full_size[k] / msize[k] } else { 1.0 }
                });
                let root_pivot = fol.branches.first().map_or(
                    [
                        0.5 * (mesh.bounds[0][0] + mesh.bounds[1][0]),
                        0.5 * (mesh.bounds[0][1] + mesh.bounds[1][1]),
                        mesh.bounds[0][2],
                    ],
                    |b| b.pivot,
                );
                foliage_actors.push(FoliageActor {
                    middle: mesh.middle(),
                    size: msize,
                    root_pivot,
                    corner_count: mesh.corners.len() as u32,
                    first_rest: shared.first_rest,
                    first_out,
                    first_branch: shared.first_branch,
                    branch_count: shared.branch_count,
                    world_origin: piece_rest.rest_place,
                    world_turn: piece_rest.rest_turn,
                    world_scale,
                    species: [
                        fol.species.stiffness,
                        fol.species.damping,
                        fol.species.flutter_hz,
                        fol.species.tear_speed,
                    ],
                    seed: piece_rest.seed,
                    kind_brushes: u32::from(fol.species.kind.brushes()),
                    blas_corners,
                    blas,
                });
            } else {
                let first_triangle = triangles.len() as u32;
                let first_corner = corners.len() as u32;
                triangles.extend_from_slice(&mesh.triangles);
                corners.extend(unit(mesh));
                normals.extend(mesh.corners.iter().map(|c| fold(c.normal)));

                let coloured = mesh.corners.iter().any(|corner| corner.colour[..3] != [1.0; 3]);
                let first_colour = if coloured { colours.len() as u32 } else { NO_COLOURS };
                if coloured {
                    colours.extend(mesh.corners.iter().map(|corner| pack(corner.colour)));
                }
                let forms: Vec<(MeshRest, u32)> = mesh
                    .forms()
                    .into_iter()
                    .map(|[first, count, solid]| {
                        let shape = if count == 0 {
                            ShapeRef::default()
                        } else {
                            shapes.reference(packed_indices.next().expect("nonempty moment has a BLAS"))
                        };
                        (
                            MeshRest {
                                shape,
                                first_triangle: first_triangle + first,
                                first_corner,
                                size: size(mesh),
                                first_colour,
                                solid,
                                asks: u32::from(solid < count),
                            },
                            count,
                        )
                    })
                    .collect();
                let &(end_rest, end_count) = forms.last().expect("each mesh has a form");
                last.push(end_rest);
                last_counts.push(end_count);
                first_triangles.push(first_triangle);
                if forms.len() > 1 {
                    changing.push((
                        number,
                        mesh.ticks()
                            .into_iter()
                            .zip(forms)
                            .map(|(tick, (rest, count))| (tick, rest, count))
                            .collect(),
                    ));
                }
            }
        }
        // a buffer cannot be empty
        colours.resize(colours.len().max(1), 0);
        let skinning = if actors.is_empty() {
            None
        } else {
            let mut commands = gpu.commands()?;
            for actor in &actors {
                commands.build(&actor.blas, None)?;
            }
            let work = gpu.submit(commands)?;
            gpu.wait(&work, "build skinned meshes at rest")?;
            Some(Skinning {
                rest_buffers: [
                    gpu.upload("bind places of skinned meshes", &rest_places)?,
                    gpu.upload("bind normals of skinned meshes", &rest_normals)?,
                    gpu.upload("bone weights of skinned meshes", &skin_weights)?,
                ],
                actors,
                total_bones,
            })
        };
        let foliage = if foliage_actors.is_empty() {
            None
        } else {
            let mut commands = gpu.commands()?;
            for actor in &foliage_actors {
                commands.build(&actor.blas, None)?;
            }
            let work = gpu.submit(commands)?;
            gpu.wait(&work, "build foliage meshes at rest")?;
            Some(FoliageDeform {
                rest_buffers: [
                    gpu.upload("rest places of foliage meshes", &fol_rest_places)?,
                    gpu.upload("rest normals of foliage meshes", &fol_rest_normals)?,
                    gpu.upload("wind corners of foliage meshes", &fol_wind_corners)?,
                    gpu.upload("wind branches of foliage meshes", &fol_wind_branches)?,
                ],
                actors: foliage_actors,
            })
        };
        // Lazily build and cache Cluster-LOD meshlet hierarchies + GPU-resident flat triangle index buffers
        // in VRAM (shared across all instances of each unique static mesh).
        let mut cached_meshlets: Vec<Option<Arc<CachedMeshlets>>> = vec![None; entries.len()];
        let mut meshlets_reused = 0usize;
        let mut meshlets_built = 0usize;
        if world.meshlets {
            let mut to_build = Vec::new();
            for (idx, ((mesh, key), fol_p)) in entries.iter().zip(&entry_keys).zip(&entry_foliage_piece).enumerate() {
                if pools[idx].is_some()
                    || mesh.skeleton.is_some()
                    || fol_p.is_some()
                    || mesh.moments.len() > 1
                    || mesh.triangles.len() < MESHLET_MIN_TRIANGLES
                {
                    continue;
                }
                let key = key.map(|digest| MeshFormsKey { digest, ticks: mesh.ticks() });
                if let (Some(c), Some(key)) = (cache.as_deref(), &key)
                    && let Some(cached) = c.get_meshlets(key)
                {
                    cached_meshlets[idx] = Some(cached);
                    meshlets_reused += 1;
                    continue;
                }
                to_build.push((idx, *mesh, key));
            }
            let prepare = |(idx, mesh, key): (usize, &Mesh, Option<MeshFormsKey>)| {
                let hier = Arc::new(crate::cache::prepare_meshlets(mesh, key.as_ref(), world.meshlet_cache));
                let (tris, first_tri, tri_counts, parts) = hier.flatten_all_triangles();
                (idx, key, hier, tris, first_tri, tri_counts, parts)
            };
            let built_raw: Vec<_> = if to_build.len() > 1 {
                to_build.into_par_iter().map(prepare).collect()
            } else {
                to_build.into_iter().map(prepare).collect()
            };
            for (idx, key, hier, mut tris, first_tri, tri_counts, parts) in built_raw {
                let total_triangles = tris.len() as u32;
                let multi_part = hier.has_multiple_parts();
                if tris.is_empty() {
                    tris.push([0; 3]);
                }
                let gpu_triangles = gpu.upload("meshlet lod triangles", &tris)?;
                let meshlet_parts: Arc<[u32]> = if multi_part {
                    parts.into()
                } else {
                    Arc::from([])
                };
                let entry = Arc::new(CachedMeshlets {
                    hierarchy: hier,
                    meshlet_first_tri: first_tri.into(),
                    meshlet_tri_counts: tri_counts.into(),
                    meshlet_parts,
                    gpu_triangles,
                    total_triangles,
                    multi_part,
                });
                if let (Some(c), Some(key)) = (cache.as_deref_mut(), key) {
                    c.insert_meshlets(key, entry.clone());
                }
                cached_meshlets[idx] = Some(entry);
                meshlets_built += 1;
            }
        }

        // Pack all active static LOD meshes into one shared GPU-resident buffer set (zero-copy when 1 unique mesh).
        const MAX_GLOBAL_MESHLETS: u64 = 1 << 25;
        let mut meshlets: Vec<Option<StaticMeshletEntry>> = vec![None; entries.len()];
        let mut active_lod: Vec<(usize, Arc<CachedMeshlets>, u32, u32)> = Vec::new();
        let mut total_lod_tris: u64 = 0;
        let mut total_lod_meshlets: u64 = 0;
        let mut any_multi_part = false;
        for (idx, maybe) in cached_meshlets.into_iter().enumerate() {
            let Some(cm) = maybe else { continue };
            let m_count = cm.meshlet_first_tri.len() as u64;
            let t_count = u64::from(cm.total_triangles);
            if m_count == 0 || t_count == 0 {
                continue;
            }
            if (total_lod_tris + t_count) * 3 > u64::from(u32::MAX)
                || total_lod_meshlets + m_count >= MAX_GLOBAL_MESHLETS
            {
                continue;
            }
            let tri_base = total_lod_tris as u32;
            let meshlet_base = total_lod_meshlets as u32;
            total_lod_tris += t_count;
            total_lod_meshlets += m_count;
            any_multi_part |= cm.multi_part;
            meshlets[idx] = Some(StaticMeshletEntry {
                hierarchy: cm.hierarchy.clone(),
                meshlet_first_tri: cm.meshlet_first_tri.clone(),
                meshlet_tri_counts: cm.meshlet_tri_counts.clone(),
                lod_tri_base: tri_base,
                lod_meshlet_base: meshlet_base,
            });
            active_lod.push((idx, cm, tri_base, meshlet_base));
        }

        let lod_gpu = if active_lod.is_empty() {
            None
        } else {
            let triangles_buf = if active_lod.len() == 1 {
                // Zero-copy, zero extra VRAM when one unique heavy static mesh is instanced across the scene.
                active_lod[0].1.gpu_triangles.clone()
            } else {
                let combined = gpu.buffer(
                    "all meshlet lod triangles",
                    total_lod_tris * size_of::<[u32; 3]>() as u64,
                    Memory::Device,
                )?;
                let mut cmd = gpu.commands()?;
                for (_, cm, tri_base, _) in &active_lod {
                    let bytes = u64::from(cm.total_triangles) * size_of::<[u32; 3]>() as u64;
                    let dst = u64::from(*tri_base) * size_of::<[u32; 3]>() as u64;
                    cmd.copy_buffer_range(&cm.gpu_triangles, 0, &combined, dst, bytes)?;
                }
                gpu.submit(cmd)?;
                combined
            };

            let mut all_first_tri: Vec<u32> = Vec::with_capacity(total_lod_meshlets as usize);
            let mut all_parts: Vec<u32> = if any_multi_part {
                Vec::with_capacity(total_lod_meshlets as usize)
            } else {
                Vec::new()
            };
            for (_, cm, tri_base, _) in &active_lod {
                all_first_tri.extend(cm.meshlet_first_tri.iter().map(|&off| tri_base + off));
                if any_multi_part {
                    if cm.multi_part {
                        all_parts.extend_from_slice(&cm.meshlet_parts);
                    } else {
                        all_parts.resize(all_parts.len() + cm.meshlet_first_tri.len(), 0);
                    }
                }
            }
            let meshlet_first_tri_buf = gpu.upload("meshlet lod first tri", &all_first_tri)?;
            let meshlet_parts_buf = any_multi_part
                .then(|| gpu.upload("meshlet lod parts", &all_parts))
                .transpose()?;
            Some(LodMeshletGpu {
                triangles: triangles_buf,
                meshlet_first_tri: meshlet_first_tri_buf,
                meshlet_parts: meshlet_parts_buf,
            })
        };
        let meshlet_count = meshlets.iter().filter(|h| h.is_some()).count();

        if !water.is_empty() {
            let mut commands = gpu.commands()?;
            for pool in &water {
                commands.build(&pool.blas, None)?;
            }
            let work = gpu.submit(commands)?;
            gpu.wait(&work, "build the pool grids")?;
        }

        // A selected window can contain only empty mesh moments.
        triangles.resize(triangles.len().max(1), [0; 3]);
        corners.resize(corners.len().max(1), [0.0; 3]);
        normals.resize(normals.len().max(1), 0);
        let built = Arc::new(Self {
            buffers: [
                gpu.upload("mesh of each piece", &of)?,
                gpu.upload("meshes", &last)?,
                gpu.upload("triangles of all meshes", &triangles)?,
                gpu.upload("corners of all meshes", &corners)?,
                gpu.upload("normals of all meshes", &normals)?,
                gpu.upload("colours of all meshes", &colours)?,
            ],
            shapes,
            last,
            last_counts,
            changing,
            of_cpu: of,
            cuts: Cuts::new(gpu, &entries, &first_triangles)?,
            patterns: Patterns::new(gpu, &entries)?,
            skinning,
            foliage,
            water,
            entries_skinned: entries.iter().zip(&entry_foliage_piece).map(|(m, fp)| m.skeleton.is_some() || fp.is_some()).collect(),
            entries: entries.into_iter().map(|mesh| std::ptr::from_ref(mesh).addr()).collect(),
            entry_keys,
            static_blas_count,
            meshlets,
            lod_gpu,
            meshlet_count,
        });
        if let Some(c) = cache.as_deref_mut() {
            c.last_stats = GeometryCacheStats {
                blas_reused,
                blas_built,
                meshes_bundle_hit: false,
                meshlets_reused,
                meshlets_built,
            };
            if let Some(key) = layout_key {
                c.insert_meshes_bundle(key, built.clone());
            }
        }
        Ok(Some(built))
    }

    /// The buffers of what pictures cut out, if they do.
    pub fn cuts(&self) -> Option<&[Buffer; 4]> {
        self.cuts.as_ref().map(|cuts| &cuts.buffers)
    }

    /// The buffers of baked `pattern_point`, if any mesh carries them.
    pub fn patterns(&self) -> Option<&[Buffer; 2]> {
        self.patterns.as_ref().map(|patterns| &patterns.buffers)
    }

    /// Static entry index for `mesh` (used by `Copies` models; never returns a skinned actor entry).
    pub fn number(&self, mesh: &Mesh) -> Option<usize> {
        self.number_by_key(None, mesh)
    }

    /// Static entry index for `mesh`, matching by `key` when present so cached bundles never rely on raw pointers.
    pub fn number_by_key(&self, key: Option<Digest>, mesh: &Mesh) -> Option<usize> {
        if let Some(k) = key {
            return self
                .entry_keys
                .iter()
                .zip(&self.entries_skinned)
                .position(|(old, &skinned)| !skinned && *old == Some(k));
        }
        static_entry_index(&self.entries, &self.entries_skinned, std::ptr::from_ref(mesh).addr())
    }

    /// Every entry in `meshes`, in buffer order (for building `mesh_skins`).
    pub fn entries(&self) -> &[usize] {
        &self.entries
    }

    /// Content digests of every entry in `meshes`, in buffer order.
    pub fn entry_keys(&self) -> &[Option<Digest>] {
        &self.entry_keys
    }

    /// Are any meshes skinned?
    pub fn has_skinned(&self) -> bool {
        self.skinning.is_some()
    }

    /// Are any standalone meshes wind-deformed foliage actors?
    pub fn has_foliage(&self) -> bool {
        self.foliage.is_some()
    }

    /// What `meshes` holds at a moment: of each mesh that changes the form it has then. `None`: none of them changes.
    pub fn at(&self, tick: Tick) -> Option<Vec<u8>> {
        if self.changing.is_empty() {
            return None;
        }
        let mut all = self.last.clone();
        for (number, forms) in &self.changing {
            let before = forms.partition_point(|(from, ..)| *from <= tick);
            all[*number] = forms[before.saturating_sub(1)].1;
        }
        Some(bytemuck::cast_slice(&all).to_vec())
    }

    /// Raster draw info `(first_triangle, solid_count, triangle_count, first_corner)` for `row` at `tick`,
    /// or `None` if `row` is not a mesh. Triangles `0..solid_count` are opaque; `solid_count..triangle_count`
    /// are `alphaMode: MASK` cut-outs.
    pub fn draw_for_row(&self, row: u32, tick: Tick) -> Option<(u32, u32, u32, u32)> {
        let entry = *self.of_cpu.get(row as usize)?;
        if entry == 0 {
            return None;
        }
        let idx = (entry - 1) as usize;
        if let Some((_, forms)) = self.changing.iter().find(|(n, _)| *n == idx) {
            let before = forms.partition_point(|(from, ..)| *from <= tick);
            let (_, rest, count) = forms[before.saturating_sub(1)];
            return Some((rest.first_triangle, rest.solid, count, rest.first_corner));
        }
        let rest = self.last[idx];
        Some((rest.first_triangle, rest.solid, self.last_counts[idx], rest.first_corner))
    }

    /// GPU-resident static Cluster-LOD buffers, if any heavy static mesh has a meshlet hierarchy.
    pub fn lod_gpu(&self) -> Option<&LodMeshletGpu> {
        self.lod_gpu.as_ref()
    }

    /// Cached Cluster-LOD meshlet entry for `row`, if `row` is a heavy static single-moment mesh.
    pub fn meshlet_entry_for_row(&self, row: u32) -> Option<StaticMeshletEntry> {
        let entry = *self.of_cpu.get(row as usize)?;
        if entry == 0 {
            return None;
        }
        self.meshlets.get((entry - 1) as usize)?.clone()
    }

    /// The structure of one static mesh, matched by `key` when available.
    pub fn shape_by_key(&self, key: Option<Digest>, mesh: &Mesh) -> Accel {
        let place = self.number_by_key(key, mesh).expect("it is a mesh of this world");
        let shape = self.shapes.get(self.last[place].shape);
        shape.expect("each form has a structure").clone()
    }

    /// Memory on the card.
    pub fn bytes(&self) -> u64 {
        let structures: u64 = self.shapes.shapes().iter().map(Accel::bytes).sum();
        let cuts = self.cuts.iter().flat_map(|cuts| &cuts.buffers);
        let patterns = self.patterns.iter().flat_map(|patterns| &patterns.buffers);
        let skin = self.skinning.as_ref().map_or(0, Skinning::bytes);
        let fol = self.foliage.as_ref().map_or(0, FoliageDeform::bytes);
        let water: u64 = self.water.iter().map(water::Actor::corner_bytes).sum();
        let lod = self.lod_gpu.as_ref().map_or(0, LodMeshletGpu::bytes);
        structures + skin + fol + lod + water + self.buffers.iter().chain(cuts).chain(patterns).map(Buffer::size).sum::<u64>()
    }
}

/// Finds the static (non-skinned) entry matching `mesh` so a model lookup never aliases a skinned actor's BLAS.
fn static_entry_index(entries: &[usize], entries_skinned: &[bool], mesh: usize) -> Option<usize> {
    entries
        .iter()
        .zip(entries_skinned)
        .position(|(old, &skinned)| !skinned && *old == mesh)
}

#[test]
fn static_entry_lookup_never_aliases_a_skinned_actor() {
    let a = 1;
    let b = 2;
    let entries = [a, b, a];
    let skinned = [true, false, false];
    assert_eq!(static_entry_index(&entries, &skinned, a), Some(2));
    assert_eq!(static_entry_index(&[a], &[true], a), None);
}

#[test]
fn a_folded_normal_is_nearly_the_same() {
    let unfold = |packed: u32| -> Vec3 {
        let [x, y] = [packed as u16, (packed >> 16) as u16].map(|a| f32::from(a as i16) / 32767.0);
        let z = 1.0 - x.abs() - y.abs();
        let back = (-z).max(0.0);
        let own = |a: f32| if a >= 0.0 { a - back } else { a + back };
        rendom_core::math::normalize([own(x), own(y), z])
    };
    for n in 0..20_000 {
        let (a, b) = (n as f32 * 2.399_963, 1.0 - (n as f32 + 0.5) / 10_000.0);
        let r = (1.0 - b * b).sqrt();
        let normal = [r * a.cos(), r * a.sin(), b];
        let back = unfold(fold(normal));
        let off: f32 = (0..3).map(|i| (back[i] - normal[i]).powi(2)).sum::<f32>().sqrt();
        assert!(off < 1.5e-4, "{normal:?} became {back:?}");
    }
    for axis in 0..3 {
        for side in [-1.0, 1.0] {
            let mut normal = [0.0; 3];
            normal[axis] = side;
            assert_eq!(unfold(fold(normal)), normal);
        }
    }
}
