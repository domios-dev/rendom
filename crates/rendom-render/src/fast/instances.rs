//! GPU-resident spatial cell culler (192 m parent clusters -> 48 m Morton cells -> per-instance)
//! and indirect draw issuer for static `Build::Copies` meshes and boxes in `Way::Fast`.
//!
//! Layout matches the shared spatial cell contract (`CELL_SIZE_M = 48.0`, 4x4 = `192 m` parent
//! clusters, 32-byte `CellHeader`) so `rendom grow` Morton-sorted tables, per-kind ground-plant
//! distance fade, and far-cell micro-voxel LODs share one unified draw path.

use super::hidden::{self, HiddenPyramid, QueryKernels};
use super::kernels::{NamedKernels, ShaderBatch};
use super::surfaces::{DrawPush, KIND_MESH, RasterCam};
use super::Bind;
use crate::error::of_card;
use crate::parts::{Film, World};
use crate::shaders::Shaders;
use crate::simple::geometry::Geometry;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Vec3, add, rotate};
use rendom_core::{Camera, Error, PieceRest, Tick};
use rendom_geometry::RasterData;
use rendom_gpu::{Buffer, Device, GraphicsPipeline, Kernel};
use rendom_graph::{BufferId, DrawBuilder, Graph as Passes, RenderPassBuilder};
use rendom_mesh::DrawIndexedIndirectCommand;
use rendom_motion::Motion;
use rendom_scene::Seen;
use std::collections::HashMap;

/// World-space XY cell size in metres (shared contract with `rendom grow` and foliage voxels).
pub(crate) const CELL_SIZE_M: f32 = 48.0;
/// Parent cluster dimension in cells (`4 x 4` = `192 m x 192 m`).
pub(crate) const PARENT_CELLS: i32 = 4;

const CELL_SMALL_FADE: u32 = 1;
#[allow(dead_code)]
const CELL_HAS_VOXELS: u32 = 2;
const CELL_IS_BOX: u32 = 4;
const CHUNK_SIZE: u32 = 256;
const NO_CMD: u32 = u32::MAX;

/// Small-plant angular fade thresholds in 1080p-equivalent projected diameter pixels.
/// Small ground cover (`height < 1.5 m && xy_diam < 2.0 m`) renders at 100% density above
/// `SMALL_FADE_HI_PX`, smoothly thins via deterministic instance hash down to `SMALL_FADE_LO_PX`,
/// and culls whole 48 m cells below `SMALL_FADE_LO_PX`.
const SMALL_FADE_LO_PX: f32 = 1.5;
const SMALL_FADE_HI_PX: f32 = 4.0;
/// Sub-pixel cull floor for trees and larger static copies (keeps a 20 m tree visible past 40 km).
const LARGE_CULL_PX: f32 = 0.35;
/// Shared far micro-voxel handoff range (aligned with `foliage_voxel.slang`).
const VOXEL_LO_PX: f32 = 128.0;
const VOXEL_HI_PX: f32 = 176.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 5],
    eye: [f32; 3],
    z_near: f32,
    forward: [f32; 3],
    proj_y_1080: f32,
    up: [f32; 3],
    proj_x_1080: f32,
    right: [f32; 3],
    small_fade_lo: f32,
    small_fade_hi: f32,
    large_cull_px: f32,
    voxel_lo_px: f32,
    voxel_hi_px: f32,
    cell_count: u32,
    batch_count: u32,
    mesh_cmd_count: u32,
    box_cmd_count: u32,
    work_item_cap: u32,
    far_cell_cap: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParentCluster {
    bounds_min: [f32; 3],
    first_cell: u32,
    bounds_max: [f32; 3],
    cell_count: u32,
}

/// Shared 32-byte GPU spatial cell header (`48 m x 48 m` XY cell).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CellHeader {
    pub bounds_min: [f32; 3],
    pub first_instance: u32,
    pub bounds_max: [f32; 3],
    pub instance_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CellMeta {
    batch_idx: u32,
    parent_idx: u32,
    max_height: f32,
    max_xy_diam: f32,
    flags: u32,
    first_chunk: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceCull {
    center: [f32; 3],
    radius: f32,
    row: u32,
    height: f32,
    xy_diam: f32,
    hash: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchMeta {
    base_offset: u32,
    solid_cmd_idx: u32,
    cutout_cmd_idx: u32,
    box_cmd_idx: u32,
    first_chunk: u32,
    chunk_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndirectCommand {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

#[allow(dead_code)]
pub(crate) struct MeshBatchInfo {
    pub base_offset: u32,
    pub model_idx: u32,
    pub solid_cmd_idx: Option<u32>,
    pub cutout_cmd_idx: Option<u32>,
    pub solid_count: u32,
    pub first_corner: u32,
}

/// Prebuilt GPU buffers before shader kernels are attached.
pub(crate) struct BuiltInstances {
    owned_rows: Vec<(u32, u32)>,
    hidden_work: Vec<hidden::Work>,
    parents: Buffer,
    cells: Buffer,
    cell_meta: Buffer,
    instances: Buffer,
    batches: Buffer,
    init_mesh_cmds: Buffer,
    init_box_cmds: Buffer,
    mesh_batches: Vec<MeshBatchInfo>,
    has_boxes: bool,
    cell_count: u32,
    batch_count: u32,
    mesh_cmd_count: u32,
    box_cmd_count: u32,
    total_instances: u32,
    work_item_cap: u32,
}

/// GPU-resident static copy culler & indirect draw table for `Way::Fast`.
pub(crate) struct FastInstances {
    data: BuiltInstances,
    k_reset: Kernel,
    k_cells: Kernel,
    k_instances: Kernel,
    k_hidden: Option<(QueryKernels, QueryKernels)>,
    k_finalize: Kernel,
    k_compact: Kernel,
}

/// Per-frame culled GPU buffers produced by [`FastInstances::record_cull`].
pub(crate) struct CulledInstances {
    visible_rows: BufferId,
    mesh_cmds: BufferId,
    box_cmds: BufferId,
    #[allow(dead_code)]
    pub far_cells: BufferId,
    #[allow(dead_code)]
    pub far_cell_count: BufferId,
}

impl BuiltInstances {
    /// Scans static camera-visible `Build::Copies` groups once at `Fast::new`, sorts them by
    /// `(batch, 2D Morton of 48 m cell)`, builds 192 m parent clusters, and uploads all static
    /// culling tables to the GPU once (zero per-frame CPU row iteration or upload).
    pub(crate) fn build(
        gpu: &Device,
        film: Film,
        world: &World,
        geometry: &Geometry,
        already_owned_rows: &[(u32, u32)],
    ) -> Result<Option<Self>, Error> {
        if std::env::var_os("RENDOM_FAST_CULL").is_some_and(|v| v == "0") {
            return Ok(None);
        }
        let Some(copy_info) = geometry.copy_row_info() else {
            return Ok(None);
        };
        let scene = film.scene;
        let has_wind = scene.wind.is_some();
        let mut owned_rows: Vec<(u32, u32)> = Vec::new();

        // Collect all static, camera-visible copy instances grouped into mesh batches + 1 box batch.
        struct RawInst {
            batch_idx: u32,
            cx: i32,
            cy: i32,
            morton: u64,
            bmin: [f32; 3],
            bmax: [f32; 3],
            inst: InstanceCull,
            is_box: bool,
        }
        struct BatchAccum {
            is_box: bool,
            model_idx: u32,
            first_triangle: u32,
            solid_count: u32,
            triangle_count: u32,
            first_corner: u32,
            count: u32,
        }

        let mut batches_acc: Vec<BatchAccum> = Vec::new();
        let mut mesh_batch_map: HashMap<(u32, u32, u32, u32, u32), u32> = HashMap::new();
        let mut box_batch_idx: Option<u32> = None;
        let mut raw_instances: Vec<RawInst> = Vec::new();

        for group in &world.groups {
            if !group.copies || group.hanging.is_some() || group.keyed || group.stored.is_some() {
                continue;
            }
            let rows = group.table.rows();
            if rows == 0 {
                continue;
            }
            let g_start = group.first;
            let g_end = group.first + rows as u32;
            if already_owned_rows
                .iter()
                .any(|&(s, e)| g_start < e && g_end > s)
            {
                continue;
            }
            if group.changes_after(Tick(0)) {
                continue;
            }
            let obj = scene.objects.iter().find(|o| o.id() == group.object);
            if let Some(o) = obj
                && o.seen == Seen::Mirror
            {
                continue;
            }
            // Only static copy groups (all rows at rest across the film) enter the static cell table;
            // dynamically moving copy groups continue through the per-frame dynamic raster path.
            let motion = Motion::new(&group.table, &group.graph, &film.time.strikes)?;
            if motion.landed(Tick(0), film.time.end) != rows {
                continue;
            }

            let first = group.first as usize;
            let mut group_handled = true;
            let start_raw_len = raw_instances.len();
            let sway_pad = if has_wind { 0.12 } else { 0.0 };

            for off in 0..rows {
                let r = (first + off) as u32;
                let Some(&info) = copy_info.get(r as usize) else {
                    group_handled = false;
                    break;
                };
                if info.first == u32::MAX {
                    group_handled = false;
                    break;
                }
                let Some(&rest) = world.at_hand.get(r as usize) else {
                    group_handled = false;
                    break;
                };

                let (batch_idx, is_box, bmin, bmax) =
                    if let Some((ft, sc, tc, fc)) = geometry.mesh_draw_for_row(info.first) {
                        if tc == 0 {
                            continue;
                        }
                        let Some(&body) = world.at_hand.get(info.first as usize) else {
                            group_handled = false;
                            break;
                        };
                        let key = (info.model, ft, sc, tc, fc);
                        let bidx = *mesh_batch_map.entry(key).or_insert_with(|| {
                            let id = batches_acc.len() as u32;
                            batches_acc.push(BatchAccum {
                                is_box: false,
                                model_idx: info.model,
                                first_triangle: ft,
                                solid_count: sc,
                                triangle_count: tc,
                                first_corner: fc,
                                count: 0,
                            });
                            id
                        });
                        let (mn, mx) = copy_mesh_world_aabb(&rest, &body, info.scale, info.lean, sway_pad);
                        (bidx, false, mn, mx)
                    } else {
                        // Box copy (e.g. multi-blade ground plant model without a mesh):
                        // vs_boxes draws the outer piece's rest box.
                        let bidx = *box_batch_idx.get_or_insert_with(|| {
                            let id = batches_acc.len() as u32;
                            batches_acc.push(BatchAccum {
                                is_box: true,
                                model_idx: u32::MAX,
                                first_triangle: 0,
                                solid_count: 0,
                                triangle_count: 0,
                                first_corner: 0,
                                count: 0,
                            });
                            id
                        });
                        let (mn, mx) = piece_box_world_aabb(&rest);
                        (bidx, true, mn, mx)
                    };

                batches_acc[batch_idx as usize].count += 1;
                let center = [
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ];
                let hx = 0.5 * (bmax[0] - bmin[0]);
                let hy = 0.5 * (bmax[1] - bmin[1]);
                let hz = 0.5 * (bmax[2] - bmin[2]);
                let radius = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-3);
                let height = (bmax[2] - bmin[2]).max(1e-3);
                let xy_diam = (bmax[0] - bmin[0]).max(bmax[1] - bmin[1]).max(1e-3);
                let cx = (center[0] / CELL_SIZE_M).floor() as i32;
                let cy = (center[1] / CELL_SIZE_M).floor() as i32;
                let morton = morton2d(cx, cy);
                let hash = hash_u32(r.wrapping_mul(0x9e37_79b9) ^ rest.seed);

                raw_instances.push(RawInst {
                    batch_idx,
                    cx,
                    cy,
                    morton,
                    bmin,
                    bmax,
                    inst: InstanceCull {
                        center,
                        radius,
                        row: r,
                        height,
                        xy_diam,
                        hash,
                    },
                    is_box,
                });
            }

            if group_handled {
                owned_rows.push((g_start, g_end));
            } else {
                // Roll back if any row wasn't a valid copy (defensive).
                for removed in raw_instances.drain(start_raw_len..) {
                    batches_acc[removed.batch_idx as usize].count -= 1;
                }
            }
        }

        if raw_instances.is_empty() {
            return Ok(None);
        }

        // Ensure box batch (if present) is batch 0 so its visible_rows always start at offset 0
        // (vs_boxes indexes box_rows[iid] from 0 without a push-constant base offset).
        let mut remap: Vec<u32> = (0..batches_acc.len() as u32).collect();
        if let Some(bb) = box_batch_idx
            && bb != 0
        {
            batches_acc.swap(0, bb as usize);
            remap[0] = bb;
            remap[bb as usize] = 0;
            for item in &mut raw_instances {
                item.batch_idx = remap[item.batch_idx as usize];
            }
        }

        // Sort instances by (batch_idx, 2D Morton code of 48 m cell) — O(N) verify / O(N log N) sort.
        let already_sorted = raw_instances
            .windows(2)
            .all(|w| (w[0].batch_idx, w[0].morton) <= (w[1].batch_idx, w[1].morton));
        if !already_sorted {
            raw_instances.sort_unstable_by_key(|a| (a.batch_idx, a.morton));
        }

        // Build BatchMeta + initial indirect command templates.
        let mut gpu_batches: Vec<BatchMeta> = Vec::with_capacity(batches_acc.len());
        let mut mesh_batches: Vec<MeshBatchInfo> = Vec::new();
        let mut init_mesh_cmds: Vec<DrawIndexedIndirectCommand> = Vec::new();
        let mut init_box_cmds: Vec<DrawIndirectCommand> = Vec::new();
        let mut base_offset: u32 = 0;
        let mut has_boxes = false;

        for b in &batches_acc {
            if b.is_box {
                has_boxes = true;
                let cmd_idx = init_box_cmds.len() as u32;
                init_box_cmds.push(DrawIndirectCommand {
                    vertex_count: 36,
                    instance_count: 0,
                    first_vertex: 0,
                    first_instance: 0,
                });
                gpu_batches.push(BatchMeta {
                    base_offset,
                    solid_cmd_idx: NO_CMD,
                    cutout_cmd_idx: NO_CMD,
                    box_cmd_idx: cmd_idx,
                    first_chunk: 0,
                    chunk_count: 0,
                });
            } else {
                let solid_cmd_idx = if b.solid_count > 0 {
                    let idx = init_mesh_cmds.len() as u32;
                    init_mesh_cmds.push(DrawIndexedIndirectCommand {
                        index_count: b.solid_count * 3,
                        instance_count: 0,
                        first_index: b.first_triangle * 3,
                        vertex_offset: 0,
                        first_instance: 0,
                    });
                    Some(idx)
                } else {
                    None
                };
                let cutout_cmd_idx = if b.solid_count < b.triangle_count {
                    let asked = b.triangle_count - b.solid_count;
                    let idx = init_mesh_cmds.len() as u32;
                    init_mesh_cmds.push(DrawIndexedIndirectCommand {
                        index_count: asked * 3,
                        instance_count: 0,
                        first_index: (b.first_triangle + b.solid_count) * 3,
                        vertex_offset: 0,
                        first_instance: 0,
                    });
                    Some(idx)
                } else {
                    None
                };
                mesh_batches.push(MeshBatchInfo {
                    base_offset,
                    model_idx: b.model_idx,
                    solid_cmd_idx,
                    cutout_cmd_idx,
                    solid_count: b.solid_count,
                    first_corner: b.first_corner,
                });
                gpu_batches.push(BatchMeta {
                    base_offset,
                    solid_cmd_idx: solid_cmd_idx.unwrap_or(NO_CMD),
                    cutout_cmd_idx: cutout_cmd_idx.unwrap_or(NO_CMD),
                    box_cmd_idx: NO_CMD,
                    first_chunk: 0,
                    chunk_count: 0,
                });
            }
            base_offset += b.count;
        }

        // Pack sorted instances into 48 m cells and 4x4 (192 m) parent clusters.
        let mut cells: Vec<CellHeader> = Vec::new();
        let mut cell_meta: Vec<CellMeta> = Vec::new();
        let mut parents: Vec<ParentCluster> = Vec::new();
        let mut parent_map: HashMap<(u32, i32, i32), u32> = HashMap::new();
        let mut gpu_instances: Vec<InstanceCull> = Vec::with_capacity(raw_instances.len());
        let mut work_item_cap: u32 = 0;

        let mut i = 0usize;
        while i < raw_instances.len() {
            let bidx = raw_instances[i].batch_idx;
            let cx = raw_instances[i].cx;
            let cy = raw_instances[i].cy;
            let is_box = raw_instances[i].is_box;
            let first_instance = gpu_instances.len() as u32;
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            let mut max_height = 0.0f32;
            let mut max_xy_diam = 0.0f32;

            while i < raw_instances.len()
                && raw_instances[i].batch_idx == bidx
                && raw_instances[i].cx == cx
                && raw_instances[i].cy == cy
            {
                let item = &raw_instances[i];
                for k in 0..3 {
                    bmin[k] = bmin[k].min(item.bmin[k]);
                    bmax[k] = bmax[k].max(item.bmax[k]);
                }
                max_height = max_height.max(item.inst.height);
                max_xy_diam = max_xy_diam.max(item.inst.xy_diam);
                gpu_instances.push(item.inst);
                i += 1;
            }
            let instance_count = gpu_instances.len() as u32 - first_instance;
            let first_chunk = work_item_cap;
            let chunk_count = instance_count.div_ceil(CHUNK_SIZE);
            work_item_cap += chunk_count;
            let batch = &mut gpu_batches[bidx as usize];
            if batch.chunk_count == 0 {
                batch.first_chunk = first_chunk;
            }
            batch.chunk_count += chunk_count;

            let px = cx.div_euclid(PARENT_CELLS);
            let py = cy.div_euclid(PARENT_CELLS);
            let cell_idx = cells.len() as u32;
            let parent_idx = *parent_map.entry((bidx, px, py)).or_insert_with(|| {
                let pid = parents.len() as u32;
                parents.push(ParentCluster {
                    bounds_min: [f32::INFINITY; 3],
                    first_cell: cell_idx,
                    bounds_max: [f32::NEG_INFINITY; 3],
                    cell_count: 0,
                });
                pid
            });
            let parent = &mut parents[parent_idx as usize];
            for k in 0..3 {
                parent.bounds_min[k] = parent.bounds_min[k].min(bmin[k]);
                parent.bounds_max[k] = parent.bounds_max[k].max(bmax[k]);
            }
            parent.cell_count += 1;

            let mut flags = 0u32;
            if max_height < 1.5 && max_xy_diam < 2.0 {
                flags |= CELL_SMALL_FADE;
            }
            if is_box {
                flags |= CELL_IS_BOX;
            }
            cells.push(CellHeader {
                bounds_min: bmin,
                first_instance,
                bounds_max: bmax,
                instance_count,
            });
            cell_meta.push(CellMeta {
                batch_idx: bidx,
                parent_idx,
                max_height,
                max_xy_diam,
                flags,
                first_chunk,
                _pad: [0; 2],
            });
        }

        let mesh_cmd_count = init_mesh_cmds.len() as u32;
        let box_cmd_count = init_box_cmds.len() as u32;
        // Vulkan buffers cannot be zero-sized; keep a 1-element dummy when one kind is absent.
        if init_mesh_cmds.is_empty() {
            init_mesh_cmds.push(DrawIndexedIndirectCommand {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            });
        }
        if init_box_cmds.is_empty() {
            init_box_cmds.push(DrawIndirectCommand {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            });
        }

        let total_instances = gpu_instances.len() as u32;
        let cell_count = cells.len() as u32;
        let batch_count = gpu_batches.len() as u32;

        Ok(Some(Self {
            owned_rows,
            parents: gpu.upload("copy parent clusters", &parents).map_err(of_card)?,
            hidden_work: if hidden::enabled() {
                cells.iter().map(|cell| hidden::Work::from_bounds(
                    cell.bounds_min, cell.bounds_max, cell.instance_count as usize,
                )).collect()
            } else {
                Vec::new()
            },
            cells: gpu.upload("copy 48m cells", &cells).map_err(of_card)?,
            cell_meta: gpu.upload("copy cell meta", &cell_meta).map_err(of_card)?,
            instances: gpu.upload("copy cull instances", &gpu_instances).map_err(of_card)?,
            batches: gpu.upload("copy cull batches", &gpu_batches).map_err(of_card)?,
            init_mesh_cmds: gpu
                .upload("copy init mesh cmds", &init_mesh_cmds)
                .map_err(of_card)?,
            init_box_cmds: gpu
                .upload("copy init box cmds", &init_box_cmds)
                .map_err(of_card)?,
            mesh_batches,
            has_boxes,
            cell_count,
            batch_count,
            mesh_cmd_count,
            box_cmd_count,
            total_instances,
            work_item_cap: work_item_cap.max(1),
        }))
    }

    pub(super) fn push_sources(shaders: &Shaders, batch: &mut ShaderBatch) {
        let base = shaders
            .engine("fast/cull_copies.slang")
            .include_dir(rendom_core::SLANG_FOLDER);
        batch.push("cull_reset", base.clone().define("MODE", 0).entry("cull_reset"));
        batch.push("cull_cells", base.clone().define("MODE", 1).entry("cull_cells"));
        batch.push("cull_instances", base.clone().define("MODE", 2).entry("cull_instances"));
        if hidden::enabled() {
            let source = base.clone().define("HIDDEN_QUERY", 1);
            batch.push("cull_hidden_cells", source.clone().define("MODE", 1).entry("cull_cells"));
            batch.push("cull_hidden_instances", source.clone().define("MODE", 2).entry("cull_instances"));
            let source = source.define("HIDDEN_DIAGNOSTICS", 1);
            batch.push("diagnose_hidden_cells", source.clone().define("MODE", 1).entry("cull_cells"));
            batch.push("diagnose_hidden_instances", source.define("MODE", 2).entry("cull_instances"));
        }
        batch.push("cull_finalize", base.clone().define("MODE", 3).entry("cull_finalize"));
        batch.push("cull_compact", base.define("MODE", 4).entry("cull_compact"));
    }

    pub(super) fn finish(self, compiled: &mut NamedKernels) -> FastInstances {
        FastInstances {
            data: self,
            k_reset: compiled.take("cull_reset"),
            k_cells: compiled.take("cull_cells"),
            k_instances: compiled.take("cull_instances"),
            k_hidden: hidden::enabled().then(|| (
                QueryKernels::new(compiled.take("cull_hidden_cells"), compiled.take("diagnose_hidden_cells")),
                QueryKernels::new(compiled.take("cull_hidden_instances"), compiled.take("diagnose_hidden_instances")),
            )),
            k_finalize: compiled.take("cull_finalize"),
            k_compact: compiled.take("cull_compact"),
        }
    }
}

impl FastInstances {
    pub(super) fn hidden_work(&self) -> &[hidden::Work] {
        &self.data.hidden_work
    }

    pub(super) fn count(&self) -> u32 {
        self.data.total_instances
    }

    /// Contiguous row ranges `(first, end)` owned by GPU culling (skipped by `Now::raster_data_skip`).
    pub(crate) fn owned_rows(&self) -> &[(u32, u32)] {
        &self.data.owned_rows
    }

    /// Instanced mesh batch descriptors (including `model_idx` for per-species wind/voxel hooks).
    #[allow(dead_code)]
    pub(crate) fn mesh_batches(&self) -> &[MeshBatchInfo] {
        &self.data.mesh_batches
    }

    /// Culls copies and compacts visible rows in the resident batch and cell order.
    pub(super) fn record_cull(
        &self,
        passes: &mut Passes,
        camera: &Camera,
        cam: &RasterCam,
        now: BufferId,
        forest_light: bool,
        pyramid: Option<&HiddenPyramid>,
    ) -> CulledInstances {
        let d = &self.data;
        let params = build_cull_params(camera, cam, d, forest_light);

        let parents = passes.buffer(&d.parents);
        let cells = passes.buffer(&d.cells);
        let cell_meta = passes.buffer(&d.cell_meta);
        let instances = passes.buffer(&d.instances);
        let batches = passes.buffer(&d.batches);
        let init_mesh_cmds = passes.buffer(&d.init_mesh_cmds);
        let init_box_cmds = passes.buffer(&d.init_box_cmds);

        let mesh_cmd_cap = d.mesh_cmd_count.max(1);
        let box_cmd_cap = d.box_cmd_count.max(1);
        let mesh_cmds = passes.temp_buffer(
            "copy mesh indirect cmds",
            u64::from(mesh_cmd_cap) * size_of::<DrawIndexedIndirectCommand>() as u64,
        );
        let box_cmds = passes.temp_buffer(
            "copy box indirect cmds",
            u64::from(box_cmd_cap) * size_of::<DrawIndirectCommand>() as u64,
        );
        let chunk_bytes = u64::from(d.work_item_cap) * 4;
        let chunk_counts = passes.temp_buffer("copy chunk counts", chunk_bytes);
        let chunk_offsets = passes.temp_buffer("copy chunk offsets", chunk_bytes);
        let chunk_masks = passes.temp_buffer(
            "copy chunk masks",
            chunk_bytes * u64::from(CHUNK_SIZE / 32),
        );
        let dispatch_args = passes.temp_buffer("copy cull dispatch args", 16);
        let work_items = passes.temp_buffer(
            "copy cull work items",
            u64::from(d.work_item_cap) * 20,
        );
        let visible_rows = passes.temp_buffer(
            "copy visible rows",
            u64::from(d.total_instances.max(1)) * 4,
        );
        let far_cells = passes.temp_buffer(
            "copy far cells",
            u64::from(d.cell_count.max(1)) * 16,
        );
        let far_cell_count = passes.temp_buffer("copy far cell count", 16);

        let reset_n = d.mesh_cmd_count.max(d.box_cmd_count).max(1);
        Bind::new(passes, "cull copies reset", &self.k_reset)
            .constants("params", &params)
            .read("init_mesh_cmds", init_mesh_cmds)
            .read("init_box_cmds", init_box_cmds)
            .write("mesh_cmds", mesh_cmds)
            .write("box_cmds", box_cmds)
            .write("dispatch_args", dispatch_args)
            .write("far_cell_count", far_cell_count)
            .threads([reset_n, 1]);

        let (cells_kernel, instances_kernel) = match (pyramid, &self.k_hidden) {
            (Some(pyramid), Some((cells, instances))) => (cells.for_frame(pyramid), instances.for_frame(pyramid)),
            _ => (&self.k_cells, &self.k_instances),
        };
        let cell_pass = Bind::new(passes, "cull copies cells", cells_kernel)
            .constants("params", &params)
            .read("parents", parents)
            .read("cells", cells)
            .read("cell_meta", cell_meta)
            .write("work_items", work_items)
            .update("dispatch_args", dispatch_args)
            .write("far_cells", far_cells)
            .update("far_cell_count", far_cell_count);
        let cell_pass = if let Some(pyramid) = pyramid {
            pyramid.bind(cell_pass)
        } else {
            cell_pass
        };
        cell_pass.threads([d.cell_count.max(1), 1]);

        passes.fill(chunk_counts, 0);
        let inst_pass = Bind::new(passes, "cull copies instances", instances_kernel)
            .constants("params", &params)
            .read("work_items", work_items)
            .read("cell_meta", cell_meta)
            .read("instances", instances)
            .read("now", now)
            .update("chunk_counts", chunk_counts)
            .write("chunk_masks", chunk_masks);
        let inst_pass = if let Some(pyramid) = pyramid {
            pyramid.bind(inst_pass)
        } else {
            inst_pass
        };
        inst_pass.pass.dispatch_indirect(dispatch_args, 0);

        Bind::new(passes, "cull copies finalize", &self.k_finalize)
            .constants("params", &params)
            .read("batches", batches)
            .read("chunk_counts", chunk_counts)
            .write("chunk_offsets", chunk_offsets)
            .update("mesh_cmds", mesh_cmds)
            .update("box_cmds", box_cmds)
            .threads([d.batch_count.max(1), 1]);

        // Coplanar copies can tie in depth. Keep the instance order fixed for the raster pass.
        let compact = Bind::new(passes, "compact visible copies", &self.k_compact)
            .constants("params", &params)
            .read("work_items", work_items)
            .read("instances", instances)
            .read("chunk_offsets", chunk_offsets)
            .read("chunk_masks", chunk_masks)
            .write("visible_rows", visible_rows);
        compact.pass.dispatch_indirect(dispatch_args, 0);

        CulledInstances {
            visible_rows,
            mesh_cmds,
            box_cmds,
            far_cells,
            far_cell_count,
        }
    }

    /// Emits opaque GPU-culled instanced mesh draws (`vkCmdDrawIndexedIndirect`, 1 per mesh batch).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_opaque_meshes<'g>(
        &self,
        mut rp: RenderPassBuilder<'g>,
        pipe: &GraphicsPipeline,
        cam: &RasterCam,
        raster: &RasterData,
        copy_rest: BufferId,
        m: [BufferId; 6],
        culled: &CulledInstances,
    ) -> RenderPassBuilder<'g> {
        let stride = size_of::<DrawIndexedIndirectCommand>() as u32;
        for b in &self.data.mesh_batches {
            let Some(cmd_idx) = b.solid_cmd_idx else {
                continue;
            };
            let push = DrawPush {
                row: b.base_offset,
                first_corner: b.first_corner,
                kind: KIND_MESH,
                first_tri: 0,
            };
            let draw = DrawBuilder::new(pipe)
                .constants("cam", cam)
                .constants("draw", &push)
                .read("rest", raster.rest)
                .read("now", raster.now)
                .read("copy_rest", copy_rest)
                .read("copy_mesh_rows", culled.visible_rows)
                .read("mesh_corners", m[3]);
            rp = rp.draw_indexed_indirect(
                draw,
                m[2],
                culled.mesh_cmds,
                u64::from(cmd_idx) * u64::from(stride),
                1,
                stride,
            );
        }
        rp
    }

    /// Emits alpha-tested `MASK` cut-out GPU-culled instanced mesh draws (`vkCmdDrawIndexedIndirect`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_cutout_meshes<'g>(
        &self,
        mut rp: RenderPassBuilder<'g>,
        pipe: &GraphicsPipeline,
        cam: &RasterCam,
        raster: &RasterData,
        copy_rest: BufferId,
        m: [BufferId; 6],
        cuts: [BufferId; 4],
        culled: &CulledInstances,
    ) -> RenderPassBuilder<'g> {
        let stride = size_of::<DrawIndexedIndirectCommand>() as u32;
        for b in &self.data.mesh_batches {
            let Some(cmd_idx) = b.cutout_cmd_idx else {
                continue;
            };
            let push = DrawPush {
                row: b.base_offset,
                first_corner: b.first_corner,
                kind: KIND_MESH,
                first_tri: b.solid_count,
            };
            let draw = DrawBuilder::new(pipe)
                .constants("cam", cam)
                .constants("draw", &push)
                .read("rest", raster.rest)
                .read("now", raster.now)
                .read("copy_rest", copy_rest)
                .read("copy_mesh_rows", culled.visible_rows)
                .read("mesh_of", m[0])
                .read("meshes", m[1])
                .read("mesh_corners", m[3])
                .read("cut_meshes", cuts[0])
                .read("cut_parts", cuts[1])
                .read("cut_uv", cuts[2])
                .read("cut_dots", cuts[3]);
            rp = rp.draw_indexed_indirect(
                draw,
                m[2],
                culled.mesh_cmds,
                u64::from(cmd_idx) * u64::from(stride),
                1,
                stride,
            );
        }
        rp
    }

    /// Emits GPU-culled static box-copy draws (`vkCmdDrawIndirect`, single draw for all box copies).
    pub(crate) fn record_boxes<'g>(
        &self,
        mut rp: RenderPassBuilder<'g>,
        pipe: &GraphicsPipeline,
        cam: &RasterCam,
        raster: &RasterData,
        culled: &CulledInstances,
    ) -> RenderPassBuilder<'g> {
        if !self.data.has_boxes {
            return rp;
        }
        let stride = size_of::<DrawIndirectCommand>() as u32;
        let draw = DrawBuilder::new(pipe)
            .constants("cam", cam)
            .read("rest", raster.rest)
            .read("now", raster.now)
            .read("box_rows", culled.visible_rows);
        rp = rp.draw_indirect(draw, culled.box_cmds, 0, 1, stride);
        rp
    }
}

/// Extracts exact inward-pointing unit frustum planes matching `projectWorld` in `raster.slang`
/// (including lens `shift_x`/`shift_y` and infinite reversed-Z near plane).
fn extract_frustum_planes(cam: &RasterCam) -> [[f32; 4]; 5] {
    let half_x = 1.0 / cam.inv_half_x;
    let half_y = 1.0 / cam.inv_half_y;
    let eye = cam.eye;
    let fwd = cam.forward;
    let rt = cam.right;
    let up = cam.up;

    let make_plane = |n: [f32; 3], extra_w: f32| -> [f32; 4] {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let inv = 1.0 / len;
        let nx = n[0] * inv;
        let ny = n[1] * inv;
        let nz = n[2] * inv;
        let w = -(eye[0] * nx + eye[1] * ny + eye[2] * nz) + extra_w * inv;
        [nx, ny, nz, w]
    };

    let lin = |a: f32, v: Vec3, b: f32, u: Vec3| -> [f32; 3] {
        [
            a * v[0] + b * u[0],
            a * v[1] + b * u[1],
            a * v[2] + b * u[2],
        ]
    };

    [
        // 0: Near: dot(p - eye, fwd) - z_near >= 0
        make_plane(fwd, -cam.z_near),
        // 1: Right: dot(p - eye, (half_x + shift_x)*fwd - right) >= 0
        make_plane(lin(half_x + cam.shift_x, fwd, -1.0, rt), 0.0),
        // 2: Left: dot(p - eye, (half_x - shift_x)*fwd + right) >= 0
        make_plane(lin(half_x - cam.shift_x, fwd, 1.0, rt), 0.0),
        // 3: Top: dot(p - eye, (half_y + shift_y)*fwd - up) >= 0
        make_plane(lin(half_y + cam.shift_y, fwd, -1.0, up), 0.0),
        // 4: Bottom: dot(p - eye, (half_y - shift_y)*fwd + up) >= 0
        make_plane(lin(half_y - cam.shift_y, fwd, 1.0, up), 0.0),
    ]
}

fn build_cull_params(
    camera: &Camera,
    cam: &RasterCam,
    d: &BuiltInstances,
    forest_light: bool,
) -> CullParams {
    let planes = extract_frustum_planes(cam);
    let _ = camera;
    CullParams {
        planes,
        eye: cam.eye,
        z_near: cam.z_near,
        forward: cam.forward,
        proj_y_1080: cam.inv_half_y * 540.0,
        up: cam.up,
        proj_x_1080: cam.inv_half_x * 540.0,
        right: cam.right,
        small_fade_lo: if forest_light { SMALL_FADE_LO_PX } else { 0.0 },
        small_fade_hi: if forest_light { SMALL_FADE_HI_PX } else { 0.0 },
        large_cull_px: if forest_light { LARGE_CULL_PX } else { 0.0 },
        voxel_lo_px: VOXEL_LO_PX,
        voxel_hi_px: VOXEL_HI_PX,
        cell_count: d.cell_count,
        batch_count: d.batch_count,
        mesh_cmd_count: d.mesh_cmd_count,
        box_cmd_count: d.box_cmd_count,
        work_item_cap: d.work_item_cap,
        far_cell_cap: d.cell_count.max(1),
        _pad0: 0,
        _pad1: 0,
    }
}

/// Tight world-space AABB of a static mesh copy matching `vs_mesh_instanced` in `raster.slang`.
fn copy_mesh_world_aabb(
    rest: &PieceRest,
    body: &PieceRest,
    scale: f32,
    lean: [f32; 2],
    sway_pad: f32,
) -> ([f32; 3], [f32; 3]) {
    let apply_lean = |p: Vec3| -> Vec3 { [p[0] + lean[0] * p[2], p[1] + lean[1] * p[2], p[2]] };
    let c_model = [
        body.rest_place[0] * scale,
        body.rest_place[1] * scale,
        body.rest_place[2] * scale,
    ];
    let c_world = add(rest.rest_place, apply_lean(rotate(rest.rest_turn, c_model)));

    let mut ext = [0.0f32; 3];
    for axis in 0..3 {
        let mut local = [0.0f32; 3];
        local[axis] = 0.5 * body.full_size[axis] * scale;
        let in_model = rotate(body.rest_turn, local);
        let world_ax = apply_lean(rotate(rest.rest_turn, in_model));
        for k in 0..3 {
            ext[k] += world_ax[k].abs();
        }
    }
    if sway_pad > 0.0 {
        let pad_xy = (2.0 * ext[2]) * sway_pad;
        ext[0] += pad_xy;
        ext[1] += pad_xy;
    }
    (
        [c_world[0] - ext[0], c_world[1] - ext[1], c_world[2] - ext[2]],
        [c_world[0] + ext[0], c_world[1] + ext[1], c_world[2] + ext[2]],
    )
}

/// Tight world-space AABB of a static box piece matching `vs_boxes` in `raster.slang`.
fn piece_box_world_aabb(rest: &PieceRest) -> ([f32; 3], [f32; 3]) {
    let mut ext = [0.0f32; 3];
    for axis in 0..3 {
        let mut local = [0.0f32; 3];
        local[axis] = 0.5 * rest.full_size[axis];
        let world_ax = rotate(rest.rest_turn, local);
        for k in 0..3 {
            ext[k] += world_ax[k].abs();
        }
    }
    let c = rest.rest_place;
    (
        [c[0] - ext[0], c[1] - ext[1], c[2] - ext[2]],
        [c[0] + ext[0], c[1] + ext[1], c[2] + ext[2]],
    )
}

/// 2D Morton (Z-order) code for signed cell coordinates `(cx, cy)` (biased to unsigned 32-bit).
fn morton2d(cx: i32, cy: i32) -> u64 {
    let ux = (cx as u32).wrapping_add(0x8000_0000);
    let uy = (cy as u32).wrapping_add(0x8000_0000);
    part1by1(ux) | (part1by1(uy) << 1)
}

fn part1by1(n: u32) -> u64 {
    let mut x = u64::from(n);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_planes_match_project_world_with_shift() {
        let eye = [10.0f32, -25.0, 8.0];
        let forward = [0.0f32, 0.998_573_4, -0.053_395_5];
        let right = [1.0f32, 0.0, 0.0];
        let up = [0.0f32, 0.053_395_5, 0.998_573_4];
        let aspect = 16.0f32 / 9.0;
        let half = (40.0f32.to_radians() * 0.5).tan();
        let cam = RasterCam {
            eye,
            z_near: 0.02,
            right,
            inv_half_x: 1.0 / (half * aspect),
            forward,
            inv_half_y: 1.0 / half,
            up,
            shift_x: 2.0 * half * 0.15,
            shift_y: 2.0 * half * -0.1,
            _pad: [0; 3],
        };
        let planes = extract_frustum_planes(&cam);

        // Verify 500 sample points in world space agree between projectWorld NDC and 5 planes.
        for ix in -4..=4 {
            for iy in -4..=4 {
                for iz in -1..=4 {
                    let w = [
                        eye[0] + ix as f32 * 8.0,
                        eye[1] + iz as f32 * 12.0,
                        eye[2] + iy as f32 * 6.0,
                    ];
                    let rel = [w[0] - cam.eye[0], w[1] - cam.eye[1], w[2] - cam.eye[2]];
                    let d = rel[0] * forward[0] + rel[1] * forward[1] + rel[2] * forward[2];
                    let rx = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
                    let ry = rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2];
                    let cx = (rx - cam.shift_x * d) * cam.inv_half_x;
                    let cy = -(ry - cam.shift_y * d) * cam.inv_half_y;
                    let ndc_in = d >= cam.z_near && cx >= -d && cx <= d && cy >= -d && cy <= d;
                    let planes_in = planes
                        .iter()
                        .all(|pl| w[0] * pl[0] + w[1] * pl[1] + w[2] * pl[2] + pl[3] >= -1e-4);
                    if (d - cam.z_near).abs() > 1e-2
                        && (cx.abs() - d).abs() > 1e-2
                        && (cy.abs() - d).abs() > 1e-2
                    {
                        assert_eq!(ndc_in, planes_in, "mismatch at w={w:?} d={d} cx={cx} cy={cy}");
                    }
                }
            }
        }
    }

    #[test]
    fn morton2d_is_injective_and_ordered() {
        assert_ne!(morton2d(-1, 0), morton2d(0, 0));
        assert_ne!(morton2d(0, -1), morton2d(0, 0));
        assert!(morton2d(0, 0) < morton2d(1, 0));
        assert!(morton2d(1, 0) < morton2d(0, 1));
        assert!(morton2d(0, 1) < morton2d(1, 1));
    }
}
