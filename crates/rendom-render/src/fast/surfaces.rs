//! Visibility pipelines, mesh and instance draw state, and material surface passes.

use super::finish::RenderView;
use super::foliage::{FastFoliage, FoliageDraw, FoliageStyleTargets, FoliageTargets};
use super::hidden::{self, DepthDraw, Hidden, HiddenPyramid, MeshTest, Occluder};
use super::kernels::ShaderBatch;
use super::kernels::{NamedKernels, ShaderName};
use super::{Bind, FrameData, instances};
use crate::error::of_card;
use crate::parts::{Geometry as _, World};
use crate::shaders::Shaders;
use crate::simple::geometry::{Geometry, upload};
use rayon::prelude::*;
use rendom_core::math::Vec3;
use rendom_core::{Error, PieceRest};
use rendom_geometry::RasterData;
use rendom_gpu::{
    BlendMode, Buffer, ClearColor, CompareOp, Device, Format, GraphicsPipeline,
    GraphicsPipelineDesc, ImageDesc, Kernel, Memory,
};
use rendom_graph::{BufferId, DrawBuilder, Graph as Passes};
use rendom_look::{Look, with_library};
use rendom_mesh::{DrawIndexedIndirectCommand, MeshTransform, SelectOptions};
use rendom_shader::{ShaderSource, Stage};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const FAST_HIT_BYTES: u64 = 32;
const FAST_SHOWN_BYTES: u64 = 24;
const MAX_SURFACE_SLOTS: usize = 64;
pub(super) const KIND_MESH: u32 = 1;
pub(super) const DEFAULT_MAX_PIXEL_ERROR: f32 = 0.5;
const MATERIAL_BINDINGS: [&str; 5] = ["plains", "stones", "waters", "panes", "metals"];
const MESH_BUFFER_NAMES: [&str; 6] = [
    "mesh_of",
    "meshes",
    "mesh_triangles",
    "mesh_corners",
    "mesh_normals",
    "mesh_colours",
];

/// Cluster-LOD selection and triangle-reduction diagnostics from the most recent `Way::Fast` frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct FastLodStats {
    /// Number of static heavy mesh draws driven by Cluster-LOD meshlets this frame.
    pub lod_draws: usize,
    /// Total source LOD-0 triangles across all Cluster-LOD draws.
    pub source_triangles: usize,
    /// Total active triangles emitted after `<= 0.5 px` Cluster-LOD + frustum/cone culling.
    pub active_triangles: usize,
    /// Meshlets rejected by per-cluster frustum culling (excluding whole-BVH-subtree prunes).
    pub frustum_culled_meshlets: usize,
    /// Meshlets rejected by backface normal-cone culling.
    pub backface_culled_meshlets: usize,
    /// CPU time spent in `select_lod_clusters_with_transform` (milliseconds).
    pub select_ms: f64,
    /// CPU time spent gathering active corner-index triangles (milliseconds).
    pub gather_ms: f64,
}

impl FastLodStats {
    /// Active triangle reduction ratio (`source_triangles / active_triangles`).
    pub fn reduction_factor(&self) -> f64 {
        if self.active_triangles == 0 {
            if self.source_triangles == 0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            self.source_triangles as f64 / self.active_triangles as f64
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct RasterCam {
    pub eye: Vec3,
    pub z_near: f32,
    pub right: Vec3,
    pub inv_half_x: f32,
    pub forward: Vec3,
    pub inv_half_y: f32,
    pub up: Vec3,
    pub shift_x: f32,
    pub shift_y: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct DrawPush {
    pub row: u32,
    pub first_corner: u32,
    pub kind: u32,
    pub first_tri: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct LodDrawPush {
    pub(super) base_draw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct MeshletDrawMeta {
    row: u32,
    first_corner: u32,
    first_prim: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct ResolveParams {
    max_edges: u32,
    write_layers: u32,
    tiles_x: u32,
    total_tiles: u32,
    surface_count: u32,
    _pad: [u32; 3],
    surface_families: [[u32; 4]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct EdgeIndirectParams {
    max_edges: u32,
    surface_count: u32,
    _pad: [u32; 2],
    surface_families: [[u32; 4]; 16],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct SurfaceParams {
    tile_offset: u32,
    max_edges: u32,
    plane_count: u32,
    _pad: u32,
}

pub(super) struct FastSurfacePass {
    family: u32,
    pass: &'static str,
    is_plain: bool,
    is_mesh: bool,
    film_index: Option<u32>,
    primary: Kernel,
    edge: Kernel,
}

pub(super) struct Surfaces {
    hidden: Option<Hidden>,
    pipe_mesh: GraphicsPipeline,
    pipe_mesh_instanced: GraphicsPipeline,
    pipe_mesh_cutout: Option<GraphicsPipeline>,
    pipe_mesh_instanced_cutout: Option<GraphicsPipeline>,
    pipe_mesh_lod: GraphicsPipeline,
    pipe_boxes: GraphicsPipeline,
    pipe_planes: GraphicsPipeline,
    resolve_hits: Kernel,
    replay_edges: Kernel,
    edge_overflow: [Kernel; 3],
    fast_indirect: Kernel,
    passes: Vec<FastSurfacePass>,
    instances: Option<instances::FastInstances>,
    skip_rows: Vec<(u32, u32)>,
    foliage: Option<FastFoliage>,
    has_skins: bool,
    has_overpaint: bool,
    has_patterns: bool,
    has_lod_parts: bool,
    /// Rest transforms of mesh piece rows for static Cluster-LOD selection.
    mesh_rest: HashMap<u32, MeshRest>,
    /// Mean world-space rest center per object group `(first_row, end_row, center)` for front-to-back Early-Z ordering.
    group_bounds: Vec<(u32, u32, Vec3)>,
    /// Enable Cluster-LOD meshlet rasterization for heavy static meshes (`RENDOM_FAST_LOD != 0`).
    meshlet_lod: bool,
    /// Screen-space geometric error budget in pixels (`<= 0.5 px`).
    max_pixel_error: f32,
    /// Diagnostics recorded on the most recently started frame.
    last_lod_stats: FastLodStats,
    /// Reusable CPU scratch for compact per-meshlet `VkDrawIndexedIndirectCommand` entries (20 B/meshlet).
    lod_cmds_scratch: Vec<DrawIndexedIndirectCommand>,
    /// Reusable CPU scratch for per-meshlet draw metadata (`row`, `first_corner`, `first_prim`, 16 B/meshlet).
    lod_meta_scratch: Vec<MeshletDrawMeta>,
    lod_cmd_staging: Vec<Buffer>,
    lod_meta_staging: Vec<Buffer>,
    wire_resolve: Option<Kernel>,
}

pub(super) struct Rasterized {
    cam: RasterCam,
    vis_ms: rendom_graph::ImageId,
    pub(super) pyramid: Option<HiddenPyramid>,
}

pub(super) struct ResolveInputs<'a> {
    pub(super) rasterized: Rasterized,
    pub(super) view: &'a RenderView,
    pub(super) piece_values: &'a [(String, BufferId)],
    pub(super) geometry: &'a Geometry,
}

struct SurfaceInputs<'a> {
    data: &'a FrameData<'a>,
    hits: BufferId,
    skins: Option<BufferId>,
    mesh_buffers: &'a [(&'static str, BufferId)],
    pieces: &'a [(String, BufferId)],
    shown: BufferId,
    overpaint: Option<BufferId>,
    total_tiles: u32,
    max_edges: u32,
    dispatch: SurfaceDispatch,
}

enum SurfaceDispatch {
    Primary {
        lists: BufferId,
        msaa_meta: BufferId,
        indirect: BufferId,
    },
    Edge {
        counter: BufferId,
        pixels: BufferId,
        indirect: BufferId,
    },
}

pub(super) struct SurfaceFrame {
    pub(super) pyramid: Option<HiddenPyramid>,
    pub(super) cam: RasterCam,
    pub(super) hits: BufferId,
    pub(super) edge_hits: BufferId,
    pub(super) shown: BufferId,
    pub(super) edge_shown: BufferId,
    pub(super) msaa_meta: BufferId,
    pub(super) wire: Option<BufferId>,
    pub(super) skins: Option<BufferId>,
    pub(super) edge_skins: Option<BufferId>,
    pub(super) mesh_faces: Option<[BufferId; 2]>,
    pub(super) mesh_buffers: Vec<(&'static str, BufferId)>,
    pub(super) edge_pixels: BufferId,
    pub(super) edge_counter: BufferId,
    pub(super) edge_indirect: BufferId,
    pub(super) max_edges: u32,
    pub(super) overpaint_px: Option<BufferId>,
    pub(super) ids: BufferId,
    pub(super) depth: BufferId,
}

pub(super) struct RasterSources {
    vs_mesh_src: ShaderSource,
    vs_mesh_instanced_src: ShaderSource,
    vs_mesh_lod_src: ShaderSource,
    vs_boxes_src: ShaderSource,
    vs_planes_src: ShaderSource,
    fs_vis_src: ShaderSource,

    cutout_srcs: Option<(ShaderSource, ShaderSource, ShaderSource)>,
}

pub(super) struct RasterPipelines {
    hidden: Option<Hidden>,
    pub(super) pipe_mesh: GraphicsPipeline,
    pub(super) pipe_mesh_instanced: GraphicsPipeline,
    pub(super) pipe_mesh_cutout: Option<GraphicsPipeline>,
    pub(super) pipe_mesh_instanced_cutout: Option<GraphicsPipeline>,
    pub(super) pipe_mesh_lod: GraphicsPipeline,
    pub(super) pipe_boxes: GraphicsPipeline,
    pub(super) pipe_planes: GraphicsPipeline,
}

impl RasterSources {
    pub(super) fn new(shaders: &Shaders, has_cuts: bool) -> Self {
        // Compile Vulkan 1.3 dynamic rendering 4x MSAA visibility graphics pipelines in parallel.
        let raster_base = shaders
            .engine("fast/raster.slang")
            .include_dir(rendom_core::SLANG_FOLDER);
        let vs_mesh_src = raster_base
            .clone()
            .define("MODE", 0)
            .entry("vs_mesh")
            .stage(Stage::Vertex);
        let vs_mesh_instanced_src = raster_base
            .clone()
            .define("MODE", 5)
            .entry("vs_mesh_instanced")
            .stage(Stage::Vertex);
        let vs_mesh_lod_src = raster_base
            .clone()
            .define("MODE", 4)
            .entry("vs_mesh_lod")
            .stage(Stage::Vertex);
        let vs_boxes_src = raster_base
            .clone()
            .define("MODE", 1)
            .entry("vs_boxes")
            .stage(Stage::Vertex);
        let vs_planes_src = raster_base
            .clone()
            .define("MODE", 2)
            .entry("vs_planes")
            .stage(Stage::Vertex);
        let fs_vis_src = raster_base
            .clone()
            .define("MODE", 3)
            .entry("fs_vis")
            .stage(Stage::Fragment);
        // Prepare cutout raster sources + all compute shaders for one unified parallel wave.
        let cutout_srcs = has_cuts.then(|| {
            (
                raster_base
                    .clone()
                    .define("MODE", 6)
                    .entry("vs_mesh_cutout")
                    .stage(Stage::Vertex),
                raster_base
                    .clone()
                    .define("MODE", 7)
                    .entry("vs_mesh_instanced_cutout")
                    .stage(Stage::Vertex),
                raster_base
                    .define("MODE", 8)
                    .entry("fs_vis_cutout")
                    .stage(Stage::Fragment),
            )
        });
        Self {
            vs_mesh_src,
            vs_mesh_instanced_src,
            vs_mesh_lod_src,
            vs_boxes_src,
            vs_planes_src,
            fs_vis_src,
            cutout_srcs,
        }
    }

    pub(super) fn extend<'a>(&'a self, sources: &mut Vec<&'a ShaderSource>) {
        sources.extend([
            &self.vs_mesh_src,
            &self.vs_mesh_instanced_src,
            &self.vs_mesh_lod_src,
            &self.vs_boxes_src,
            &self.vs_planes_src,
            &self.fs_vis_src,
        ]);
        if let Some((vs_cut, vs_instanced, fs_cut)) = &self.cutout_srcs {
            sources.extend([vs_cut, vs_instanced, fs_cut]);
        }
    }

    pub(super) fn compile(
        &self,
        shaders: &mut Shaders,
        gpu: &Device,
    ) -> Result<RasterPipelines, Error> {
        let Self {
            vs_mesh_src,
            vs_mesh_instanced_src,
            vs_mesh_lod_src,
            vs_boxes_src,
            vs_planes_src,
            fs_vis_src,
            cutout_srcs,
        } = self;
        let vs_mesh = shaders.compile(vs_mesh_src)?;
        let vs_mesh_instanced = shaders.compile(vs_mesh_instanced_src)?;
        let vs_mesh_lod = shaders.compile(vs_mesh_lod_src)?;
        let vs_boxes = shaders.compile(vs_boxes_src)?;
        let vs_planes = shaders.compile(vs_planes_src)?;
        let fs_vis = shaders.compile(fs_vis_src)?;
        let hidden = if hidden::enabled() {
            Some(Hidden::compile(shaders, &vs_mesh, &vs_mesh_lod)?)
        } else {
            None
        };
        let make_pipe_with = |name: &'static str,
                              vertex: &rendom_shader::Shader,
                              fragment: &rendom_shader::Shader| {
            gpu.graphics_pipeline(&GraphicsPipelineDesc {
                name,
                vertex,
                fragment,
                color_formats: &[Format::Rg32Uint],
                depth_format: Some(Format::Depth32Float),
                samples: 4,
                cull_back: false,
                depth_test: true,
                depth_write: true,
                depth_compare: CompareOp::GreaterOrEqual,
                blend: BlendMode::None,
            })
            .map_err(of_card)
        };
        let make_pipe = |name: &'static str, vertex: &rendom_shader::Shader| {
            make_pipe_with(name, vertex, &fs_vis)
        };
        let pipe_mesh = make_pipe("fast.raster.mesh", &vs_mesh)?;
        let pipe_mesh_instanced = make_pipe("fast.raster.mesh_instanced", &vs_mesh_instanced)?;
        let pipe_mesh_lod = make_pipe("fast.raster.mesh_lod", &vs_mesh_lod)?;
        let pipe_boxes = make_pipe("fast.raster.boxes", &vs_boxes)?;
        let pipe_planes = make_pipe("fast.raster.planes", &vs_planes)?;
        let (pipe_mesh_cutout, pipe_mesh_instanced_cutout) =
            if let Some((vs_c, vs_ic, fs_c)) = cutout_srcs {
                let vs_cut = shaders.compile(vs_c)?;
                let vs_inst_cut = shaders.compile(vs_ic)?;
                let fs_cut = shaders.compile(fs_c)?;
                (
                    Some(make_pipe_with("fast.raster.mesh_cutout", &vs_cut, &fs_cut)?),
                    Some(make_pipe_with(
                        "fast.raster.mesh_instanced_cutout",
                        &vs_inst_cut,
                        &fs_cut,
                    )?),
                )
            } else {
                (None, None)
            };

        Ok(RasterPipelines {
            hidden,
            pipe_mesh,
            pipe_mesh_instanced,
            pipe_mesh_cutout,
            pipe_mesh_instanced_cutout,
            pipe_mesh_lod,
            pipe_boxes,
            pipe_planes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn surface_sources(
    shaders: &Shaders,
    look: &Look<'_>,
    geometry: &Geometry,
    has_skins: bool,
    has_patterns: bool,
    has_lod_meshlets: bool,
    has_lod_parts: bool,
) -> Result<
    (
        ShaderSource,
        ShaderSource,
        Vec<rendom_look::FastSurfaceSpec>,
    ),
    Error,
> {
    let resolve_src = resolve_source(shaders, look.fast_copy_bits(), geometry, has_skins);
    let indirect_src = shaders.engine("fast/fast_indirect.slang");

    let surf_template = shaders
        .engine("fast/surface_fast.slang")
        .define("PATTERNS", u32::from(has_patterns))
        .define("LOD_MESHLETS", u32::from(has_lod_meshlets))
        .define("LOD_PARTS", u32::from(has_lod_parts));
    let surf_specs = look.fast_surface_sources(surf_template)?;
    if surf_specs.len() > MAX_SURFACE_SLOTS {
        return Err(Error::new(
            rendom_core::Failure::Refused,
            "render.fast_surface_slots",
            format!(
                "Fast supports at most {MAX_SURFACE_SLOTS} distinct material families per scene (got {})",
                surf_specs.len()
            ),
            "reduce distinct material families or use --quality draft",
        ));
    }

    Ok((resolve_src, indirect_src, surf_specs))
}

fn push_sources(surf_specs: &[rendom_look::FastSurfaceSpec], batch: &mut ShaderBatch) {
    for spec in surf_specs {
        batch.push(
            ShaderName::Surface {
                pass: spec.pass,
                family: spec.family,
                edge: false,
            },
            spec.primary.clone(),
        );
        batch.push(
            ShaderName::Surface {
                pass: spec.pass,
                family: spec.family,
                edge: true,
            },
            spec.edge.clone(),
        );
    }
}

fn take_surfaces(
    compiled: &mut NamedKernels,
    built_instances: Option<instances::BuiltInstances>,
    foliage: Option<&FastFoliage>,
    surf_specs: Vec<rendom_look::FastSurfaceSpec>,
) -> (
    Option<instances::FastInstances>,
    Vec<(u32, u32)>,
    Vec<FastSurfacePass>,
    std::collections::BTreeSet<String>,
) {
    let instances = built_instances.map(|b| b.finish(compiled));
    let mut skip_rows: Vec<(u32, u32)> = Vec::new();
    if let Some(f) = foliage {
        skip_rows.extend_from_slice(f.owned_rows());
    }
    if let Some(inst) = &instances {
        skip_rows.extend_from_slice(inst.owned_rows());
    }
    let mut surfaces = Vec::with_capacity(surf_specs.len());
    let mut piece_values = std::collections::BTreeSet::new();
    for spec in surf_specs {
        let primary = compiled.take(ShaderName::Surface {
            pass: spec.pass,
            family: spec.family,
            edge: false,
        });
        let edge = compiled.take(ShaderName::Surface {
            pass: spec.pass,
            family: spec.family,
            edge: true,
        });
        if spec.film_index.is_some() {
            for param in primary.layout().params.iter().chain(&edge.layout().params) {
                if param.name.starts_with("piece_values_") {
                    piece_values.insert(param.name.clone());
                }
            }
        }
        surfaces.push(FastSurfacePass {
            family: spec.family,
            pass: spec.pass,
            is_plain: spec.is_plain,
            is_mesh: spec.is_mesh,
            film_index: spec.film_index,
            primary,
            edge,
        });
    }

    (instances, skip_rows, surfaces, piece_values)
}

fn resolve_source(
    shaders: &Shaders,
    copy_bits: u32,
    geometry: &Geometry,
    skins: bool,
) -> ShaderSource {
    let source = with_library(shaders.engine("fast/resolve_hits.slang"))
        .define("MESHES", u32::from(geometry.has_meshes()))
        .define("SKINS", u32::from(skins))
        .define("PATTERNS", u32::from(geometry.has_mesh_patterns()))
        .define("LOD_MESHLETS", u32::from(geometry.has_lod_meshlets()))
        .define("LOD_PARTS", u32::from(geometry.has_lod_parts()));
    let source = if geometry.has_pool_meshes() { source.define("POOL_MESHES", 1u32) } else { source };
    if copy_bits == 0 {
        source
    } else {
        source.define("COPY_BITS", copy_bits)
    }
}

pub(super) struct SurfaceSources {
    pub(super) raster: RasterSources,
    specs: Vec<rendom_look::FastSurfaceSpec>,
    pub(super) has_skins: bool,
    has_patterns: bool,
    has_lod_parts: bool,
}

impl SurfaceSources {
    pub(super) fn has_water(&self) -> bool {
        self.specs.iter().any(|spec| spec.pass == "surface.water")
    }

    pub(super) fn material_sources(&self, batch: &mut ShaderBatch) {
        push_sources(&self.specs, batch);
    }
}

pub(super) struct SurfaceBounds {
    mesh_rest: HashMap<u32, MeshRest>,
    group_bounds: Vec<(u32, u32, Vec3)>,
}

struct MeshRest {
    pose: PieceRest,
    opaque: bool,
}

pub(super) struct SurfaceBuild {
    pub(super) bounds: SurfaceBounds,
    pub(super) pipelines: RasterPipelines,
    pub(super) instances: Option<instances::BuiltInstances>,
    pub(super) foliage: Option<FastFoliage>,
    pub(super) has_overpaint: bool,
    pub(super) meshlet_lod: bool,
}

impl Surfaces {
    pub(super) fn bounds(world: &World, scene: &rendom_scene::Scene) -> SurfaceBounds {
        let mut mesh_rest = HashMap::new();
        let opaque_occluders: HashSet<_> = scene.objects.iter()
            .filter(|object| matches!(object.build, rendom_scene::Build::Mesh { .. }))
            .filter(|object| object.looks().all(|name| {
                let material = scene.looks.get(name).map(|look| look.kind.as_str())
                    .or_else(|| (name.as_str() == "mesh_colours").then_some(rendom_scene::OWN_COLOURS));
                // Skip transparent and film-defined materials for the private depth picture.
                matches!(material, Some("material.plain" | "material.mesh" | "material.slate" |
                    "material.honey" | "material.rock" | "material.metal"))
            }))
            .map(|object| object.id().0)
            .collect();
        let mut group_bounds = Vec::with_capacity(world.groups.len());
        for group in &world.groups {
            let first = group.first as usize;
            let count = group.table.rows();
            if count > 0 {
                let mut sum = [0.0f64; 3];
                let mut n = 0usize;
                for offset in 0..count {
                    if let Some(&r) = world.at_hand.get(first + offset) {
                        sum[0] += f64::from(r.rest_place[0]);
                        sum[1] += f64::from(r.rest_place[1]);
                        sum[2] += f64::from(r.rest_place[2]);
                        n += 1;
                        if group.mesh && !group.skinned {
                            mesh_rest.insert((first + offset) as u32, MeshRest {
                                pose: r, opaque: opaque_occluders.contains(&r.object),
                            });
                        }
                    }
                }
                if n > 0 {
                    let inv = 1.0 / n as f64;
                    group_bounds.push((
                        group.first,
                        group.first + count as u32,
                        [
                            (sum[0] * inv) as f32,
                            (sum[1] * inv) as f32,
                            (sum[2] * inv) as f32,
                        ],
                    ));
                }
            }
        }
        SurfaceBounds {
            mesh_rest,
            group_bounds,
        }
    }

    pub(super) fn sources(
        shaders: &Shaders,
        look: &Look<'_>,
        geometry: &Geometry,
        scene: &rendom_scene::Scene,
        batch: &mut ShaderBatch,
    ) -> Result<SurfaceSources, Error> {
        let raster = RasterSources::new(shaders, geometry.has_cuts());
        let has_meshes = geometry.has_meshes();
        let has_skins = has_meshes && rendom_look::asks_for_skins(scene);
        let has_patterns = has_meshes && geometry.has_mesh_patterns();
        let has_lod_parts = geometry.has_lod_parts();
        let (resolve, indirect, specs) = surface_sources(
            shaders,
            look,
            geometry,
            has_skins,
            has_patterns,
            geometry.has_lod_meshlets(),
            has_lod_parts,
        )?;
        batch.push("replay edges", resolve.clone().define("EDGE_REPLAY", 1));
        batch.push("resolve hits", resolve);
        let edge_overflow = shaders.engine("fast/edge_overflow.slang");
        for (mode, name) in ["edge fallback dispatch", "edge tile prefix", "edge block prefix"]
            .into_iter()
            .enumerate()
        {
            batch.push(name, edge_overflow.clone().define("MODE", mode as u32));
        }
        batch.push("fast indirect", indirect);
        Ok(SurfaceSources {
            raster,
            specs,
            has_skins,
            has_patterns,
            has_lod_parts,
        })
    }

    pub(super) fn take(
        compiled: &mut NamedKernels,
        sources: SurfaceSources,
        build: SurfaceBuild,
    ) -> (Self, std::collections::BTreeSet<String>) {
        let SurfaceBuild {
            bounds,
            pipelines,
            instances: built_instances,
            foliage,
            has_overpaint,
            meshlet_lod,
        } = build;
        let SurfaceSources {
            specs,
            has_skins,
            has_patterns,
            has_lod_parts,
            ..
        } = sources;
        let RasterPipelines {
            hidden,
            pipe_mesh,
            pipe_mesh_instanced,
            pipe_mesh_cutout,
            pipe_mesh_instanced_cutout,
            pipe_mesh_lod,
            pipe_boxes,
            pipe_planes,
        } = pipelines;
        let resolve_hits = compiled.take("resolve hits");
        let fast_indirect = compiled.take("fast indirect");
        let (instances, skip_rows, surfaces, piece_values) =
            take_surfaces(compiled, built_instances, foliage.as_ref(), specs);
        let SurfaceBounds {
            mesh_rest,
            group_bounds,
        } = bounds;
        (
            Self {
                hidden,
                pipe_mesh,
                pipe_mesh_instanced,
                pipe_mesh_cutout,
                pipe_mesh_instanced_cutout,
                pipe_mesh_lod,
                pipe_boxes,
                pipe_planes,
                resolve_hits,
                replay_edges: compiled.take("replay edges"),
                edge_overflow: [
                    compiled.take("edge fallback dispatch"),
                    compiled.take("edge tile prefix"),
                    compiled.take("edge block prefix"),
                ],
                fast_indirect,
                passes: surfaces,
                instances,
                skip_rows,
                foliage,
                has_skins,
                has_overpaint,
                has_patterns,
                has_lod_parts,
                mesh_rest,
                group_bounds,
                meshlet_lod,
                max_pixel_error: DEFAULT_MAX_PIXEL_ERROR,
                last_lod_stats: FastLodStats::default(),
                lod_cmds_scratch: Vec::new(),
                lod_meta_scratch: Vec::new(),
                lod_cmd_staging: Vec::new(),
                lod_meta_staging: Vec::new(),
                wire_resolve: None,
            },
            piece_values,
        )
    }

    pub(super) fn enable_wire(
        &mut self,
        gpu: &Device,
        folder: &std::path::Path,
        copy_bits: u32,
        geometry: &Geometry,
    ) -> Result<(), Error> {
        if self.wire_resolve.is_none() {
            let mut shaders = Shaders::new(gpu, folder);
            let source = resolve_source(&shaders, copy_bits, geometry, self.has_skins)
                .define("WIRE_VIEW", 1);
            self.wire_resolve = Some(shaders.kernel(&source)?);
        }
        Ok(())
    }

    pub(super) fn skip_rows(&self) -> &[(u32, u32)] {
        &self.skip_rows
    }

    pub(super) fn set_meshlet_lod(&mut self, on: bool) {
        self.meshlet_lod = on;
    }

    pub(super) fn lod_stats(&self) -> FastLodStats {
        self.last_lod_stats
    }

    fn record_surfaces(&self, passes: &mut Passes, inputs: SurfaceInputs<'_>) {
        let SurfaceInputs {
            data,
            hits,
            skins,
            mesh_buffers,
            pieces,
            shown,
            overpaint,
            total_tiles,
            max_edges,
            dispatch,
        } = inputs;
        let FrameData {
            stage,
            rest,
            raster,
            ..
        } = *data;
        let RasterData {
            now,
            planes,
            plane_count,
            lod_meshlets,
            patterns,
            ..
        } = *raster;
        for (slot, surf) in self.passes.iter().enumerate() {
            let kernel = if matches!(dispatch, SurfaceDispatch::Edge { .. }) {
                &surf.edge
            } else {
                &surf.primary
            };
            let values = surf
                .film_index
                .and_then(|i| stage.film.get(&i).copied())
                .unwrap_or(stage.film_light);
            let sparams = SurfaceParams {
                tile_offset: (slot as u32) * total_tiles,
                max_edges,
                plane_count,
                _pad: 0,
            };
            let mut pass = Bind::new(passes, surf.pass, kernel)
                .constants("frame", &stage.frame)
                .constants("surf_params", &sparams)
                .read("hits", hits)
                .read("named", stage.named)
                .read_optional("rest", rest)
                .read_optional("now", now)
                .read_optional("planes", planes)
                .read_optional("copy_rest", stage.copies)
                .read_optional("shape_rows", stage.shape_rows)
                .read_optional("shape_faces", stage.shape_faces)
                .read_optional("casts", stage.casts)
                .read_optional("screens", stage.screens)
                .read_optional("texels", stage.texels)
                .read_optional("part_named", stage.part_named)
                .read_optional("mesh_looks", stage.mesh_looks)
                .read_optional("film_values", values);
            pass = match dispatch {
                SurfaceDispatch::Primary {
                    lists, msaa_meta, ..
                } => pass.read("tile_lists", lists).read("msaa_meta", msaa_meta),
                SurfaceDispatch::Edge {
                    counter, pixels, ..
                } => pass
                    .read("edge_counter", counter)
                    .read("edge_pixels", pixels),
            };
            if let Some(skins) = skins {
                pass = pass.read_optional("skins", skins);
                for &(name, buf) in mesh_buffers {
                    pass = pass.read_optional(name, buf);
                }
                if self.has_skins {
                    for &(name, buf) in &stage.mesh_skin_buffers {
                        pass = pass.read_optional(name, buf);
                    }
                }
                if let Some((lod_tris, lod_first_tri, lod_parts)) = lod_meshlets {
                    pass = pass
                        .read_optional("lod_triangles", lod_tris)
                        .read_optional("lod_meshlet_first_tri", lod_first_tri);
                    if let Some(parts) = lod_parts {
                        pass = pass.read_optional("lod_meshlet_parts", parts);
                    }
                }
                if let Some(p) = patterns {
                    pass = pass
                        .read_optional("mesh_pattern_first", p[0])
                        .read_optional("mesh_patterns", p[1]);
                }
            }
            for (i, name) in MATERIAL_BINDINGS.iter().enumerate()
            {
                pass = pass.read_optional(name, stage.slots[i]);
            }
            if surf.film_index.is_some() {
                pass = pass.constants_optional("film_pass", &surf.family);
                for (name, buf) in pieces {
                    pass = pass.read_optional(name, *buf);
                }
            }
            let mut pass = if surf.is_plain {
                pass.write("shown", shown)
            } else {
                pass.update("shown", shown)
            };
            if surf.is_mesh
                && matches!(dispatch, SurfaceDispatch::Primary { .. })
                && let Some(ov) = overpaint
            {
                pass = pass.update("overpaint_px", ov);
            }
            match dispatch {
                SurfaceDispatch::Primary { indirect, .. } => {
                    pass.dispatch_indirect(indirect, (slot as u64) * 12)
                }
                SurfaceDispatch::Edge { indirect, .. } => {
                    pass.dispatch_indirect(indirect, ((slot + 1) as u64) * 12)
                }
            }
        }
    }

    pub(super) fn record_raster(
        &mut self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        gpu: &Device,
        hidden_diagnostics: bool,
    ) -> Result<Rasterized, Error> {
        let FrameData {
            moment,
            raster,
            stage,
            ..
        } = *data;
        let size = moment.size;
        let scene = moment.film.scene;
        // 1. Hardware 4x MSAA Visibility Rasterization Pass (Vulkan 1.3 Dynamic Rendering).
        let camera = moment.camera();
        let [right, forward, up] = camera.axes();
        let aspect = size[0] as f32 / size[1] as f32;
        let half = (camera.vfov.to_radians() * 0.5).tan();
        let cam = RasterCam {
            eye: camera.pos,
            z_near: 0.02,
            right,
            inv_half_x: 1.0 / (half * aspect),
            forward,
            inv_half_y: 1.0 / half,
            up,
            shift_x: 2.0 * half * camera.shift[0],
            shift_y: 2.0 * half * camera.shift[1],
            _pad: [0; 3],
        };

        // 1a. Cluster-LOD selection & zero-copy GPU-resident indirect meshlet draw emission.
        let dist2_of_row = |row: u32| -> f32 {
            let c = if let Some(r) = self.mesh_rest.get(&row) {
                r.pose.rest_place
            } else if let Some(&(_, _, center)) = self
                .group_bounds
                .iter()
                .find(|&&(first, end, _)| row >= first && row < end)
            {
                center
            } else {
                camera.pos
            };
            let dx = c[0] - camera.pos[0];
            let dy = c[1] - camera.pos[1];
            let dz = c[2] - camera.pos[2];
            dx * dx + dy * dy + dz * dz
        };

        enum MeshDrawPlan {
            Full {
                row: u32,
                first_triangle: u32,
                solid_count: u32,
                triangle_count: u32,
                first_corner: u32,
                solid_cmd: Option<u32>,
                cut_cmd: Option<u32>,
            },
            LodIndirect {
                first_draw: u32,
                draw_count: u32,
            },
        }
        let mut mesh_plan: Vec<MeshDrawPlan> = Vec::with_capacity(raster.mesh_draws.len());
        let mut depth_draws = Vec::new();
        let mut mesh_tests = Vec::new();
        let mut full_mesh_tests = Vec::new();
        let mut lod_stats = FastLodStats::default();
        self.lod_cmds_scratch.clear();
        self.lod_meta_scratch.clear();
        if raster.meshes.is_some() {
            let select_opts = SelectOptions {
                near_plane: cam.z_near,
                ..SelectOptions::default()
            };
            let max_px_err = self.max_pixel_error;
            let lod_enabled = self.meshlet_lod && raster.lod_meshlets.is_some();

            // Sort all mesh draws front-to-back first so indirect LOD meshlets stream in exact Early-Z order
            // and merge into minimal contiguous vkCmdDrawIndexedIndirect calls.
            let mut sorted_draws: Vec<(f32, usize)> = raster
                .mesh_draws
                .iter()
                .enumerate()
                .filter(|(_, d)| d.triangle_count > 0)
                .map(|(idx, d)| (dist2_of_row(d.row), idx))
                .collect();
            sorted_draws.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut lod_candidates: Vec<(usize, &rendom_mesh::MeshletHierarchy, MeshTransform)> =
                Vec::new();
            for &(_, idx) in &sorted_draws {
                let d = &raster.mesh_draws[idx];
                if lod_enabled
                    && d.is_static
                    && let Some(ref lod) = d.meshlets
                    && let Some(rest) = self.mesh_rest.get(&d.row)
                {
                    let rest = &rest.pose;
                    if moment.tick < rest.birth {
                        continue;
                    }
                    let xform = MeshTransform::fit_box(
                        lod.hierarchy.bounds,
                        rest.rest_place,
                        rest.full_size,
                        rest.rest_turn,
                    );
                    lod_candidates.push((idx, lod.hierarchy.as_ref(), xform));
                }
            }

            let t_sel = Instant::now();
            let coalesce = !self.has_lod_parts;
            let selections: Vec<(usize, rendom_mesh::SelectionResult)> = if lod_candidates.len() > 1
            {
                lod_candidates
                    .par_iter()
                    .map(|&(idx, hier, xform)| {
                        let mut sel = hier.select_lod_clusters_with_transform(
                            camera,
                            &xform,
                            size[0],
                            size[1],
                            max_px_err,
                            select_opts,
                        );
                        if coalesce {
                            sel.selected_meshlets.sort_unstable();
                        }
                        (idx, sel)
                    })
                    .collect()
            } else {
                lod_candidates
                    .iter()
                    .map(|&(idx, hier, xform)| {
                        let mut sel = hier.select_lod_clusters_with_transform(
                            camera,
                            &xform,
                            size[0],
                            size[1],
                            max_px_err,
                            select_opts,
                        );
                        if coalesce {
                            sel.selected_meshlets.sort_unstable();
                        }
                        (idx, sel)
                    })
                    .collect()
            };
            lod_stats.select_ms = t_sel.elapsed().as_secs_f64() * 1e3;

            let t_emit = Instant::now();
            let many_copies = self.instances.as_ref().is_some_and(|instances| instances.count() >= 1024)
                || self.foliage.as_ref().is_some_and(|foliage| foliage.count() >= 1024);
            let enough_meshes = || selections.iter().map(|(_, sel)| sel.active_triangles).sum::<usize>() >= 1_000_000;
            let occluders = if self.hidden.is_some() && (many_copies || enough_meshes()) {
                let with_selections = || {
                    let mut selected = selections.iter().peekable();
                    sorted_draws.iter().map(move |&(_, idx)| {
                        let lod = selected.next_if(|(sidx, _)| *sidx == idx);
                        (idx, &raster.mesh_draws[idx], lod)
                    })
                };
                let mut candidates: Vec<_> = with_selections()
                    .filter(|&(_, d, _)| d.is_static && d.solid_count == d.triangle_count)
                    .filter_map(|(idx, d, lod)| {
                        let count = lod.map_or(d.triangle_count as usize, |(_, sel)| sel.active_triangles);
                        let rest = self.mesh_rest.get(&d.row)?;
                        rest.opaque.then(|| Occluder::new(&cam, &rest.pose, count, idx)).flatten()
                    })
                    .collect();
                let mesh_work = with_selections().filter_map(|(_, d, lod)| {
                    if lod.is_none() && (!d.is_static || d.triangle_count < 2048) {
                        return None;
                    }
                    let rest = &self.mesh_rest.get(&d.row)?.pose;
                    Some(hidden::Work {
                        center: rest.rest_place,
                        radius: 0.5 * rendom_core::math::dot(rest.full_size, rest.full_size).sqrt(),
                        count: lod.map_or(d.triangle_count as usize, |(_, sel)| sel.active_triangles),
                    })
                });
                hidden::choose_occluders(
                    &mut candidates, &cam, mesh_work,
                    self.instances.as_ref().map_or(&[], instances::FastInstances::hidden_work),
                    self.foliage.as_ref().map_or(&[], FastFoliage::hidden_work),
                )
            } else {
                Vec::new()
            };
            let test_meshes = !occluders.is_empty();
            let total_meshlets: usize = selections
                .iter()
                .map(|(_, s)| s.selected_meshlets.len())
                .sum();
            if !coalesce {
                self.lod_cmds_scratch.reserve(total_meshlets);
                self.lod_meta_scratch.reserve(total_meshlets);
            }

            let mut sel_iter = selections.into_iter().peekable();
            for &(_, idx) in &sorted_draws {
                let d = &raster.mesh_draws[idx];
                let occluder = test_meshes && occluders.binary_search(&idx).is_ok();
                if sel_iter.peek().is_some_and(|(sidx, _)| *sidx == idx) {
                    let (_, sel) = sel_iter.next().unwrap();
                    let lod = d.meshlets.as_ref().expect("candidate has meshlets");
                    lod_stats.lod_draws += 1;
                    lod_stats.source_triangles += sel.lod0_triangles;
                    lod_stats.active_triangles += sel.active_triangles;
                    lod_stats.frustum_culled_meshlets += sel.frustum_culled_meshlets;
                    lod_stats.backface_culled_meshlets += sel.backface_culled_meshlets;

                    let first_draw = self.lod_cmds_scratch.len() as u32;
                    let first_tri_slice = &lod.meshlet_first_tri;
                    let tri_counts_slice = &lod.meshlet_tri_counts;
                    let lod_tri_base = lod.lod_tri_base;
                    let lod_meshlet_base = lod.lod_meshlet_base;
                    if coalesce {
                        // Single-part meshes: coalesce contiguous selected meshlets into larger indirect draws
                        // (cuts draw count & indirect buffer traffic by 5-15x while keeping direct lod_triangles[prim] lookup!).
                        let mut cur_start: u32 = 0;
                        let mut cur_count: u32 = 0;
                        for &m_idx in &sel.selected_meshlets {
                            let tri_count = tri_counts_slice[m_idx as usize];
                            if tri_count == 0 {
                                continue;
                            }
                            let lod_tri_offset = lod_tri_base + first_tri_slice[m_idx as usize];
                            if cur_count > 0 && lod_tri_offset == cur_start + cur_count {
                                cur_count += tri_count;
                            } else {
                                if cur_count > 0 {
                                    self.lod_cmds_scratch.push(DrawIndexedIndirectCommand {
                                        index_count: cur_count * 3,
                                        instance_count: 1,
                                        first_index: cur_start * 3,
                                        vertex_offset: 0,
                                        first_instance: 0,
                                    });
                                    self.lod_meta_scratch.push(MeshletDrawMeta {
                                        row: d.row,
                                        first_corner: d.first_corner,
                                        first_prim: cur_start,
                                        _pad: 0,
                                    });
                                }
                                cur_start = lod_tri_offset;
                                cur_count = tri_count;
                            }
                        }
                        if cur_count > 0 {
                            self.lod_cmds_scratch.push(DrawIndexedIndirectCommand {
                                index_count: cur_count * 3,
                                instance_count: 1,
                                first_index: cur_start * 3,
                                vertex_offset: 0,
                                first_instance: 0,
                            });
                            self.lod_meta_scratch.push(MeshletDrawMeta {
                                row: d.row,
                                first_corner: d.first_corner,
                                first_prim: cur_start,
                                _pad: 0,
                            });
                        }
                    } else {
                        for &m_idx in &sel.selected_meshlets {
                            let tri_count = tri_counts_slice[m_idx as usize];
                            if tri_count == 0 {
                                continue;
                            }
                            let lod_tri_offset = lod_tri_base + first_tri_slice[m_idx as usize];
                            self.lod_cmds_scratch.push(DrawIndexedIndirectCommand {
                                index_count: tri_count * 3,
                                instance_count: 1,
                                first_index: lod_tri_offset * 3,
                                vertex_offset: 0,
                                first_instance: 0,
                            });
                            self.lod_meta_scratch.push(MeshletDrawMeta {
                                row: d.row,
                                first_corner: d.first_corner,
                                first_prim: (lod_meshlet_base + m_idx) << 6,
                                _pad: 0,
                            });
                        }
                    }
                    let added_draws = self.lod_cmds_scratch.len() as u32 - first_draw;
                    if added_draws > 0 {
                        if test_meshes && mesh_tests.len() < hidden::MAX_MESH_TESTS {
                            mesh_tests.push(MeshTest {
                                row: d.row,
                                first_command: first_draw,
                                command_count: added_draws,
                                pad: 0,
                            });
                        }
                        if occluder {
                            depth_draws.push(DepthDraw::Lod { first_draw, draw_count: added_draws });
                        }
                        if let Some(MeshDrawPlan::LodIndirect { draw_count, .. }) =
                            mesh_plan.last_mut()
                        {
                            *draw_count += added_draws;
                        } else {
                            mesh_plan.push(MeshDrawPlan::LodIndirect {
                                first_draw,
                                draw_count: added_draws,
                            });
                        }
                    }
                } else {
                    if occluder {
                        depth_draws.push(DepthDraw::Mesh {
                            row: d.row,
                            first_triangle: d.first_triangle,
                            triangle_count: d.triangle_count,
                            first_corner: d.first_corner,
                        });
                    }
                    if test_meshes
                        && d.is_static
                        && d.triangle_count >= 2048
                        && self.mesh_rest.contains_key(&d.row)
                    {
                        full_mesh_tests.push(mesh_plan.len());
                    }
                    mesh_plan.push(MeshDrawPlan::Full {
                        row: d.row,
                        first_triangle: d.first_triangle,
                        solid_count: d.solid_count,
                        triangle_count: d.triangle_count,
                        first_corner: d.first_corner,
                        solid_cmd: None,
                        cut_cmd: None,
                    });
                }
            }
            lod_stats.gather_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        }
        self.last_lod_stats = lod_stats;

        if !depth_draws.is_empty() {
            let remaining = hidden::MAX_MESH_TESTS - mesh_tests.len();
            for index in full_mesh_tests.into_iter().take(remaining) {
                let MeshDrawPlan::Full {
                    row, first_triangle, solid_count, triangle_count, first_corner, solid_cmd, cut_cmd,
                } = &mut mesh_plan[index] else { unreachable!("only full meshes are in this list"); };
                let first_command = self.lod_cmds_scratch.len() as u32;
                let mut emit = |first_triangle, count| {
                    let slot = self.lod_cmds_scratch.len() as u32;
                    self.lod_cmds_scratch.push(DrawIndexedIndirectCommand {
                        index_count: count * 3,
                        instance_count: 1,
                        first_index: first_triangle * 3,
                        vertex_offset: 0,
                        first_instance: 0,
                    });
                    self.lod_meta_scratch.push(MeshletDrawMeta {
                        row: *row, first_corner: *first_corner, first_prim: 0, _pad: 0,
                    });
                    slot
                };
                *solid_cmd = (*solid_count > 0).then(|| emit(*first_triangle, *solid_count));
                *cut_cmd = (*solid_count < *triangle_count).then(|| {
                    emit(*first_triangle + *solid_count, *triangle_count - *solid_count)
                });
                mesh_tests.push(MeshTest {
                    row: *row,
                    first_command,
                    command_count: self.lod_cmds_scratch.len() as u32 - first_command,
                    pad: 0,
                });
            }
        }

        // Upload compact indirect draw commands + draw metadata (~36 B/selected meshlet, zero triangle gathering!).
        let lod_indirect_bufs = if !self.lod_cmds_scratch.is_empty() {
            let cmd_buf = stage_lod_stream(
                passes, gpu, "lod indirect cmds", &mut self.lod_cmd_staging, &self.lod_cmds_scratch,
            )?;
            let meta_buf = stage_lod_stream(
                passes, gpu, "lod draw meta", &mut self.lod_meta_staging, &self.lod_meta_scratch,
            )?;
            Some((cmd_buf, meta_buf))
        } else {
            None
        };
        let mut near_box_rows: Vec<u32> = Vec::new();
        let mut far_box_rows: Vec<u32> = Vec::new();
        if !raster.box_rows.is_empty() {
            // Group contiguous box runs by object group, sort groups front-to-back, split near vs far.
            let mut runs: Vec<(f32, usize, usize)> = Vec::new();
            let mut i = 0;
            while i < raster.box_rows.len() {
                let r0 = raster.box_rows[i];
                if self.foliage.as_ref().is_some_and(|f| f.owns_row(r0)) {
                    i += 1;
                    continue;
                }
                let grp = self
                    .group_bounds
                    .iter()
                    .find(|&&(first, end, _)| r0 >= first && r0 < end);
                let start = i;
                if let Some(&(first, end, center)) = grp {
                    while i < raster.box_rows.len()
                        && raster.box_rows[i] >= first
                        && raster.box_rows[i] < end
                    {
                        i += 1;
                    }
                    let dx = center[0] - camera.pos[0];
                    let dy = center[1] - camera.pos[1];
                    let dz = center[2] - camera.pos[2];
                    runs.push((dx * dx + dy * dy + dz * dz, start, i));
                } else {
                    i += 1;
                    runs.push((0.0, start, i));
                }
            }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            const NEAR_DIST2: f32 = 50.0 * 50.0;
            for (d2, start, end) in runs {
                if d2 <= NEAR_DIST2 {
                    near_box_rows.extend_from_slice(&raster.box_rows[start..end]);
                } else {
                    far_box_rows.extend_from_slice(&raster.box_rows[start..end]);
                }
            }
        }
        let near_box_buf =
            (!near_box_rows.is_empty()).then(|| upload(passes, "near box rows", &near_box_rows));
        let far_box_buf =
            (!far_box_rows.is_empty()).then(|| upload(passes, "far box rows", &far_box_rows));

        let mut copy_mesh_rows_all: Vec<u32> = Vec::new();
        let mut copy_mesh_batches: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::new();
        let mut copy_mesh_rows_count = 0u32;
        for batch in raster.instanced_mesh_draws.iter() {
            if batch.rows.is_empty() {
                continue;
            }
            let base = copy_mesh_rows_count;
            copy_mesh_rows_count += batch.rows.len() as u32;
            if raster.instanced_mesh_rows.is_none() {
                copy_mesh_rows_all.extend_from_slice(&batch.rows);
            }
            copy_mesh_batches.push((
                base,
                batch.rows.len() as u32,
                batch.first_triangle,
                batch.solid_count,
                batch.triangle_count,
                batch.first_corner,
            ));
        }
        let copy_mesh_rows_buf = raster.instanced_mesh_rows.or_else(|| {
            (!copy_mesh_rows_all.is_empty())
                .then(|| upload(passes, "copy mesh rows", &copy_mesh_rows_all))
        });

        let lod_meshlets = raster.lod_meshlets;
        let forest_light = matches!(scene.film.forest, rendom_scene::Forest::Light);
        let pyramid = self.hidden.as_ref().filter(|_| !depth_draws.is_empty())
            .and_then(|hidden| hidden.record(passes, hidden::Inputs {
                raster,
                camera: &cam,
                size,
                indirect: lod_indirect_bufs,
                occluders: &depth_draws,
                tests: &mesh_tests,
                diagnostics: hidden_diagnostics,
            }));
        let tested_direct_draws = pyramid.and(lod_indirect_bufs);
        let culled_instances = self.instances.as_ref().map(|inst| {
            inst.record_cull(passes, camera, &cam, raster.now, forest_light, pyramid.as_ref())
        });

        let vis_ms = passes.temp_image(
            "vis msaa",
            ImageDesc::msaa(size[0], size[1], Format::Rg32Uint, 4),
        );
        let depth_ms = passes.temp_image(
            "depth msaa",
            ImageDesc::msaa(size[0], size[1], Format::Depth32Float, 4),
        );
        let mut rp = passes
            .render_pass("raster vis", size[0], size[1])
            .color_clear(vis_ms, ClearColor::Uint([u32::MAX; 4]))
            .depth_clear_discard(depth_ms, 0.0);
        // Draw near opaque boxes first to prime hardware Early-Z before heavy meshes & distant scenery.
        if let Some(near_box_buf) = near_box_buf {
            let draw = DrawBuilder::new(&self.pipe_boxes)
                .constants("cam", &cam)
                .read("rest", raster.rest)
                .read("now", raster.now)
                .read("box_rows", near_box_buf);
            rp = rp.draw_direct(draw, 36, near_box_rows.len() as u32, 0, 0);
        }
        if raster.plane_count > 0 {
            let draw = DrawBuilder::new(&self.pipe_planes)
                .constants("cam", &cam)
                .read("planes", raster.planes);
            rp = rp.draw_direct(draw, 6, raster.plane_count, 0, 0);
        }
        if let Some(m) = raster.meshes {
            // 1. Opaque mesh draws (Early-Z enabled, zero alpha-test overhead).
            if let (Some(inst), Some(culled)) = (&self.instances, &culled_instances) {
                rp = inst.record_opaque_meshes(
                    rp,
                    &self.pipe_mesh_instanced,
                    &cam,
                    raster,
                    stage.copies,
                    m,
                    culled,
                );
            }
            if let Some(rows_buf) = copy_mesh_rows_buf {
                for &(
                    base_inst,
                    count,
                    first_triangle,
                    solid_count,
                    _triangle_count,
                    first_corner,
                ) in &copy_mesh_batches
                {
                    if solid_count == 0 {
                        continue;
                    }
                    let push = DrawPush {
                        row: base_inst,
                        first_corner,
                        kind: KIND_MESH,
                        first_tri: 0,
                    };
                    let draw = DrawBuilder::new(&self.pipe_mesh_instanced)
                        .constants("cam", &cam)
                        .constants("draw", &push)
                        .read("rest", raster.rest)
                        .read("now", raster.now)
                        .read("copy_rest", stage.copies)
                        .read("copy_mesh_rows", rows_buf)
                        .read("mesh_corners", m[3]);
                    rp = rp.draw_indexed(
                        draw,
                        m[2],
                        first_triangle * 3,
                        solid_count * 3,
                        0,
                        count,
                        0,
                    );
                }
            }
            let cmd_stride = size_of::<DrawIndexedIndirectCommand>() as u32;
            for plan in &mesh_plan {
                match *plan {
                    MeshDrawPlan::Full {
                        row,
                        first_triangle,
                        solid_count,
                        triangle_count: _,
                        first_corner,
                        solid_cmd,
                        cut_cmd: _,
                    } => {
                        if solid_count == 0 {
                            continue;
                        }
                        let push = DrawPush {
                            row,
                            first_corner,
                            kind: KIND_MESH,
                            first_tri: 0,
                        };
                        let draw = DrawBuilder::new(&self.pipe_mesh)
                            .constants("cam", &cam)
                            .constants("draw", &push)
                            .read("rest", raster.rest)
                            .read("now", raster.now)
                            .read("mesh_corners", m[3]);
                        rp = if let (Some(slot), Some((commands, _))) = (solid_cmd, tested_direct_draws) {
                            rp.draw_indexed_indirect(draw, m[2], commands, u64::from(slot) * u64::from(cmd_stride), 1, cmd_stride)
                        } else {
                            rp.draw_indexed(draw, m[2], first_triangle * 3, solid_count * 3, 0, 1, 0)
                        };
                    }
                    MeshDrawPlan::LodIndirect {
                        first_draw,
                        draw_count,
                    } => {
                        let (lod_tris_buf, _, _) = lod_meshlets
                            .expect("GPU-resident lod_meshlets present for LodIndirect");
                        let (cmd_buf, meta_buf) =
                            lod_indirect_bufs.expect("indirect buffers present for LodIndirect");
                        let push = LodDrawPush {
                            base_draw: first_draw,
                        };
                        let draw = DrawBuilder::new(&self.pipe_mesh_lod)
                            .constants("cam", &cam)
                            .constants("lod_base", &push)
                            .read("rest", raster.rest)
                            .read("now", raster.now)
                            .read("mesh_corners", m[3])
                            .read("lod_draws", meta_buf);
                        rp = rp.draw_indexed_indirect(
                            draw,
                            lod_tris_buf,
                            cmd_buf,
                            u64::from(first_draw) * u64::from(cmd_stride),
                            draw_count,
                            cmd_stride,
                        );
                    }
                }
            }
            // 2. Alpha-tested `MASK` cut-out draws (ONLY for meshes with `solid_count < triangle_count`).
            if let Some([cm, cp, cuv, cd]) = raster.cuts {
                if let (Some(inst), Some(culled), Some(pipe_inst_cut)) = (
                    &self.instances,
                    &culled_instances,
                    &self.pipe_mesh_instanced_cutout,
                ) {
                    rp = inst.record_cutout_meshes(
                        rp,
                        pipe_inst_cut,
                        &cam,
                        raster,
                        stage.copies,
                        m,
                        [cm, cp, cuv, cd],
                        culled,
                    );
                }
                if let (Some(pipe_inst_cut), Some(rows_buf)) =
                    (&self.pipe_mesh_instanced_cutout, copy_mesh_rows_buf)
                {
                    for &(
                        base_inst,
                        count,
                        first_triangle,
                        solid_count,
                        triangle_count,
                        first_corner,
                    ) in &copy_mesh_batches
                    {
                        if solid_count >= triangle_count {
                            continue;
                        }
                        let asked = triangle_count - solid_count;
                        let push = DrawPush {
                            row: base_inst,
                            first_corner,
                            kind: KIND_MESH,
                            first_tri: solid_count,
                        };
                        let draw = DrawBuilder::new(pipe_inst_cut)
                            .constants("cam", &cam)
                            .constants("draw", &push)
                            .read("rest", raster.rest)
                            .read("now", raster.now)
                            .read("copy_rest", stage.copies)
                            .read("copy_mesh_rows", rows_buf)
                            .read("mesh_of", m[0])
                            .read("meshes", m[1])
                            .read("mesh_corners", m[3])
                            .read("cut_meshes", cm)
                            .read("cut_parts", cp)
                            .read("cut_uv", cuv)
                            .read("cut_dots", cd);
                        rp = rp.draw_indexed(
                            draw,
                            m[2],
                            (first_triangle + solid_count) * 3,
                            asked * 3,
                            0,
                            count,
                            0,
                        );
                    }
                }
                if let Some(pipe_cut) = &self.pipe_mesh_cutout {
                    for plan in &mesh_plan {
                        if let MeshDrawPlan::Full {
                            row,
                            first_triangle,
                            solid_count,
                            triangle_count,
                            first_corner,
                            cut_cmd,
                            solid_cmd: _,
                        } = *plan
                            && solid_count < triangle_count
                        {
                            let asked = triangle_count - solid_count;
                            let push = DrawPush {
                                row,
                                first_corner,
                                kind: KIND_MESH,
                                first_tri: solid_count,
                            };
                            let draw = DrawBuilder::new(pipe_cut)
                                .constants("cam", &cam)
                                .constants("draw", &push)
                                .read("rest", raster.rest)
                                .read("now", raster.now)
                                .read("mesh_of", m[0])
                                .read("meshes", m[1])
                                .read("mesh_corners", m[3])
                                .read("cut_meshes", cm)
                                .read("cut_parts", cp)
                                .read("cut_uv", cuv)
                                .read("cut_dots", cd);
                            rp = if let (Some(slot), Some((commands, _))) = (cut_cmd, tested_direct_draws) {
                                rp.draw_indexed_indirect(draw, m[2], commands, u64::from(slot) * u64::from(cmd_stride), 1, cmd_stride)
                            } else {
                                rp.draw_indexed(draw, m[2], (first_triangle + solid_count) * 3, asked * 3, 0, 1, 0)
                            };
                        }
                    }
                }
            }
        }
        if let (Some(inst), Some(culled)) = (&self.instances, &culled_instances) {
            rp = inst.record_boxes(rp, &self.pipe_boxes, &cam, raster, culled);
        }
        if let Some(far_box_buf) = far_box_buf {
            let draw = DrawBuilder::new(&self.pipe_boxes)
                .constants("cam", &cam)
                .read("rest", raster.rest)
                .read("now", raster.now)
                .read("box_rows", far_box_buf);
            rp = rp.draw_direct(draw, 36, far_box_rows.len() as u32, 0, 0);
        }
        rp.finish();

        Ok(Rasterized { cam, vis_ms, pyramid })
    }

    pub(super) fn resolve_surfaces(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        inputs: ResolveInputs<'_>,
    ) -> SurfaceFrame {
        let ResolveInputs {
            rasterized,
            view,
            piece_values,
            geometry,
        } = inputs;
        let FrameData {
            moment,
            raster,
            stage,
            ..
        } = *data;
        let Rasterized { cam, vis_ms, pyramid } = rasterized;
        let RenderView {
            diagnostic,
            has_style,
            write_layers,
            ..
        } = *view;
        let size = moment.size;
        let pixels = u64::from(moment.pixels());
        let lod_meshlets = raster.lod_meshlets;
        // 2. Resolve 4x MSAA visibility into packed 32 B FastHit + compact edge list + indirect tile lists.
        let wire = view
            .wire
            .then(|| passes.temp_buffer("wire coverage", 4 * pixels));
        let tiles_x = size[0].div_ceil(8);
        let tiles_y = size[1].div_ceil(8);
        let total_tiles = tiles_x * tiles_y;
        // Upright and small films have denser silhouettes per pixel.
        let edge_share = if size[1] > size[0] || pixels <= 1920 * 1080 {
            (7 * pixels).div_ceil(32)
        } else {
            pixels / 8
        };
        // MSAA metadata stores the edge base in 22 bits.
        let max_edges = (edge_share.clamp(8192, 1 << 22) as u32).next_multiple_of(4096);
        let surf_count = self.passes.len();
        let mut surface_families = [[0u32; 4]; 16];
        for (slot, surf) in self.passes.iter().enumerate() {
            surface_families[slot >> 2][slot & 3] = surf.family;
        }

        let hits = passes.temp_buffer("hits", FAST_HIT_BYTES * pixels);
        let msaa_meta = passes.temp_buffer("msaa meta", 4 * pixels);
        let tile_lists = passes.temp_buffer(
            "tile lists",
            4 * u64::from(total_tiles) * surf_count.max(1) as u64,
        );
        let tile_indirect_init = vec![[0u32, 1u32, 1u32]; surf_count.max(1)];
        let tile_indirect = passes.temp_buffer("tile indirect", 12 * surf_count.max(1) as u64);
        passes.upload(tile_indirect, &tile_indirect_init);
        let edge_hits = passes.temp_buffer("edge hits", FAST_HIT_BYTES * u64::from(max_edges));
        let edge_pixels = passes.temp_buffer("edge image pixels", 4 * u64::from(max_edges));
        let edge_counter = passes.temp_buffer("edge counter", 16);
        passes.fill(edge_counter, 0);
        let edge_indirect = passes.temp_buffer("edge indirect", 12 * (1 + surf_count) as u64);
        let need_skins = self.has_skins || self.has_patterns;
        let skins = need_skins.then(|| passes.temp_buffer("skins", 8 * pixels));
        let edge_skins =
            need_skins.then(|| passes.temp_buffer("edge skins", 8 * u64::from(max_edges)));
        let mesh_faces = raster.meshes.map(|_| {
            [
                passes.temp_buffer("face normals", 4 * pixels),
                passes.temp_buffer("edge face normals", 4 * u64::from(max_edges)),
            ]
        });
        let ids = passes.temp_buffer("ids", if write_layers { 8 * pixels } else { 16 });
        let depth = passes.temp_buffer("depth", if write_layers { 4 * pixels } else { 16 });

        let rparams = ResolveParams {
            max_edges,
            write_layers: u32::from(write_layers),
            tiles_x,
            total_tiles,
            surface_count: surf_count as u32,
            _pad: [0; 3],
            surface_families,
        };
        // The overflow path replaces tile demand with exclusive offsets in the same buffer.
        let tile_demand = passes.temp_buffer("edge tile demand", 4 * u64::from(total_tiles));
        let block_count = total_tiles.div_ceil(256);
        let block_offsets = passes.temp_buffer("edge block offsets", 4 * u64::from(block_count));
        let fallback_args = passes.temp_buffer("edge replay dispatch", 36);
        let scan_params = [tiles_x, tiles_y, total_tiles, block_count];
        let resolve = if wire.is_some() {
            self.wire_resolve
                .as_ref()
                .expect("wire view kernel initialized")
        } else {
            &self.resolve_hits
        };
        for (name, kernel, replay) in [
            ("resolve hits", resolve, false),
            ("replay edges", &self.replay_edges, true),
        ] {
            let mut res = Bind::new(passes, name, kernel)
                .constants("frame", &stage.frame)
                .constants("rparams", &rparams)
                .read("vis_ms", vis_ms)
                .read_optional("rest", raster.rest)
                .read_optional("copy_rest", stage.copies)
                .read_optional("now", raster.now)
                .read_optional("planes", raster.planes)
                .read("named", stage.named);
            if replay {
                res = res
                    .read("edge_tile_offsets", tile_demand)
                    .read("edge_block_offsets", block_offsets)
                    .update("msaa_meta", msaa_meta)
                    .update("edge_hits", edge_hits)
                    .update("edge_pixels", edge_pixels);
            } else {
                res = res
                    .write("edge_tile_demand", tile_demand)
                    .write("hits", hits)
                    .write("msaa_meta", msaa_meta)
                    .write("tile_lists", tile_lists)
                    .update("tile_indirect", tile_indirect)
                    .write("edge_hits", edge_hits)
                    .write("edge_pixels", edge_pixels)
                    .write("out_ids", ids)
                    .write("out_depth", depth);
            }
            res = res.update("edge_counter", edge_counter);
            if let Some(m) = raster.meshes {
                for (name, buf) in MESH_BUFFER_NAMES.into_iter().zip(m) {
                    res = res.read_optional(name, buf);
                }
                if let Some((lod_tris, lod_first_tri, lod_parts)) = lod_meshlets {
                    res = res
                        .read_optional("lod_triangles", lod_tris)
                        .read_optional("lod_meshlet_first_tri", lod_first_tri);
                    if let Some(parts) = lod_parts {
                        res = res.read_optional("lod_meshlet_parts", parts);
                    }
                }
            }
            if let Some([faces, edge_faces]) = mesh_faces {
                res = if replay {
                    res.update("edge_face_normals", edge_faces)
                } else {
                    res.write("face_normals", faces).write("edge_face_normals", edge_faces)
                };
            }
            if let Some(p) = raster.patterns {
                res = res
                    .read_optional("mesh_pattern_first", p[0])
                    .read_optional("mesh_patterns", p[1]);
            }
            if let (Some(sk), Some(esk)) = (skins, edge_skins) {
                res = if replay {
                    res.update("edge_skins", esk)
                } else {
                    res.write("skins", sk).write("edge_skins", esk)
                };
                if self.has_skins {
                    res = res.read_optional("part_named", stage.part_named);
                    for &(name, buf) in &stage.mesh_skin_buffers {
                        res = res.read_optional(name, buf);
                    }
                }
            }
            if replay {
                res.dispatch_indirect(fallback_args, 24);
            } else {
                if let Some(wire) = wire {
                    res = res.constants("cam", &cam).write("wire_coverage", wire);
                }
                res.threads(size);

                let [dispatch, tile_scan, block_scan] = &self.edge_overflow;
                Bind::new(passes, "edge fallback dispatch", dispatch)
                    .constants("params", &scan_params)
                    .update("edge_counter", edge_counter)
                    .write("dispatch_args", fallback_args)
                    .threads([1, 1]);
                Bind::new(passes, "edge tile prefix", tile_scan)
                    .constants("params", &scan_params)
                    .update("tiles", tile_demand)
                    .write("blocks", block_offsets)
                    .dispatch_indirect(fallback_args, 0);
                Bind::new(passes, "edge block prefix", block_scan)
                    .constants("params", &scan_params)
                    .update("blocks", block_offsets)
                    .dispatch_indirect(fallback_args, 12);
            }
        }

        let eparams = EdgeIndirectParams {
            max_edges,
            surface_count: surf_count as u32,
            _pad: [0; 2],
            surface_families,
        };
        Bind::new(passes, "fast indirect", &self.fast_indirect)
            .constants("eparams", &eparams)
            .read("edge_counter", edge_counter)
            .write("edge_indirect", edge_indirect)
            .threads([1, 1]);

        // 3. Indirect tile-compacted primary surface passes + indirect edge surface passes.
        let mut mesh_buffers = geometry.meshes();
        if mesh_buffers.is_empty()
            && let Some(m) = raster.meshes
        {
            mesh_buffers.extend(MESH_BUFFER_NAMES.into_iter().zip(m));
        }
        let overpaint_px = if self.has_overpaint && has_style {
            let buf = passes.temp_buffer("overpaint px", 4 * pixels);
            passes.fill(buf, 0);
            Some(buf)
        } else {
            None
        };
        let (shown, edge_shown) = if !diagnostic || view.normals {
            let shown = passes.temp_buffer("shown", FAST_SHOWN_BYTES * pixels);
            let edge_shown =
                passes.temp_buffer("edge shown", FAST_SHOWN_BYTES * u64::from(max_edges));
            if diagnostic {
                passes.fill(shown, 0);
                passes.fill(edge_shown, 0);
            }
            self.record_surfaces(
                passes,
                SurfaceInputs {
                    data,
                    hits,
                    skins,
                    mesh_buffers: &mesh_buffers,
                    pieces: piece_values,
                    shown,
                    overpaint: overpaint_px,
                    total_tiles,
                    max_edges,
                    dispatch: SurfaceDispatch::Primary {
                        lists: tile_lists,
                        msaa_meta,
                        indirect: tile_indirect,
                    },
                },
            );
            self.record_surfaces(
                passes,
                SurfaceInputs {
                    data,
                    hits: edge_hits,
                    skins: edge_skins,
                    mesh_buffers: &mesh_buffers,
                    pieces: piece_values,
                    shown: edge_shown,
                    overpaint: None,
                    total_tiles,
                    max_edges,
                    dispatch: SurfaceDispatch::Edge {
                        counter: edge_counter,
                        pixels: edge_pixels,
                        indirect: edge_indirect,
                    },
                },
            );
            (shown, edge_shown)
        } else {
            // The clay and depth views do not read either surface binding.
            (hits, edge_hits)
        };

        SurfaceFrame {
            pyramid,
            cam,
            hits,
            edge_hits,
            shown,
            edge_shown,
            msaa_meta,
            wire,
            skins,
            edge_skins,
            mesh_faces,
            mesh_buffers,
            edge_pixels,
            edge_counter,
            edge_indirect,
            max_edges,
            overpaint_px,
            ids,
            depth,
        }
    }

    pub(super) fn show_hidden(
        &self, passes: &mut Passes, surfaces: &SurfaceFrame, picture: BufferId, colour: BufferId,
    ) {
        if let (Some(hidden), Some(pyramid)) = (&self.hidden, &surfaces.pyramid) {
            hidden.show(passes, pyramid, picture, colour);
        }
    }

    pub(super) fn record_foliage_draw(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        pyramid: Option<&HiddenPyramid>,
    ) -> Option<FoliageDraw> {
        self.foliage
            .as_ref()
            .map(|foliage| foliage.record_draw(passes, data.moment, pyramid))
    }

    pub(super) fn record_foliage_composite(
        &self,
        passes: &mut Passes,
        draw: Option<&FoliageDraw>,
        surfaces: &SurfaceFrame,
        lighting: &super::light::Lighting,
        view: &RenderView,
    ) {
        let SurfaceFrame { hits, shown, .. } = *surfaces;
        let super::light::Lighting {
            mean_image,
            linear,
            share,
            air,
            ..
        } = *lighting;
        if let Some((foliage, draw)) = self.foliage.as_ref().zip(draw) {
            let style = view.has_style.then_some(FoliageStyleTargets {
                shown,
                linear,
                share,
                air,
            });
            foliage.record_composite(
                passes,
                draw,
                FoliageTargets {
                    hits,
                    mean_image,
                    style,
                },
            );
        }
    }
}

fn stage_lod_stream<T: bytemuck::NoUninit>(
    passes: &mut Passes,
    gpu: &Device,
    name: &str,
    staging: &mut Vec<Buffer>,
    data: &[T],
) -> Result<BufferId, Error> {
    let _phase = rendom_graph::start_trace::scope(rendom_graph::start_trace::Phase::Upload);
    let bytes = size_of_val(data) as u64;
    let capacity = bytes.next_power_of_two().max(64 * 1024);
    // The graph and in-flight submission hold clones of sources that can still be read.
    let slot = if let Some(slot) = staging
        .iter()
        .position(|buffer| !buffer.is_shared() && buffer.size() >= bytes)
    {
        slot
    } else {
        let fresh = gpu
            .buffer(&format!("{name} staging"), capacity, Memory::Upload)
            .map_err(of_card)?;
        if let Some(slot) = staging.iter().position(|buffer| !buffer.is_shared()) {
            staging[slot] = fresh;
            slot
        } else {
            staging.push(fresh);
            staging.len() - 1
        }
    };
    let source = &staging[slot];
    source.write(0, data).map_err(of_card)?;
    let source = passes.buffer(source);
    let destination = passes.temp_buffer(name, capacity);
    passes.copy_buffer_prefix(source, destination, bytes);
    Ok(destination)
}
