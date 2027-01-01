//! Vulkan 1.3 dynamic-rendering 4x MSAA hardware rasterizer + 1-ray `VK_KHR_ray_query` shadow/bounce
//! stylized fast path (`Way::Fast`).
//!
//! Keeps the path tracer (`Way::Full`) 100% untouched while evaluating exact `STYLE.md` / `Look`
//! materials (`material.film`, `looks.<name>.values`, `material.plain/slate/honey/rock/water/pane/metal/screen/mesh`),
//! hardware RT shadows, light spill/bounce, sky, `air.fog`, and 3-ring bloom at >= 100 fps (1080p).

mod air;
mod foliage;
mod instances;
mod kernels;
pub mod light_grid;
mod mould;

use self::foliage::FastFoliage;
use self::kernels::{ShaderBatch, ShaderName};
use crate::{View, views::Views};
use crate::cache::{Cache, CacheStats};
use crate::error::{of_card, of_image};
use crate::frame::{Drawn, Layers, outside, pack};
use crate::memory::Remembered;
use crate::names::names;
use crate::parts::{Film, Geometry as _, Moment, Mover, Pieces, World, card_tick};
use crate::pack_out::{PackOutput, PackedTarget, PictureOut, take_gpu_image};
use crate::pictures::Pictures;
use crate::points::{self, FastPoints};
use crate::quality::{FileFormat, Quality};
use crate::shaders::{Cost, Shaders};
use crate::simple::geometry::{Geometry, upload};
use crate::simple::mover;
use crate::values::{COPY_ROWS, Values, buffer_name};
use rayon::prelude::*;
use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, PieceNow, PieceRest};
use rendom_geometry::{Now, RasterData};
use rendom_gpu::{
    BlendMode, ClearColor, CompareOp, Device, Format, GraphicsPipeline, GraphicsPipelineDesc,
    ImageDesc, Kernel,
};
use rendom_graph::{
    BufferId, DrawBuilder, Graph as Passes, Id, PassBuilder, Readback, Runner,
};
use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
use rendom_look::{FastStage, Look, asks_for_skins, with_library};
use rendom_mesh::{DrawIndexedIndirectCommand, MeshTransform, SelectOptions};
use rendom_scene::{FrameState, state_at, update_state_at};
use rendom_shader::{ShaderSource, Stage};
use rendom_sim::Bake;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

const FAST_HIT_BYTES: u64 = 32;
const FAST_SHOWN_BYTES: u64 = 24;
const MAX_SURFACE_SLOTS: usize = 64;
const SHAFT_COLUMN_BYTES: u64 = 32;
const BOUNCE_SAMPLE_BYTES: u64 = 28;
const SOFT_SHADOW_SAMPLE_BYTES: u64 = 40;
const KIND_MESH: u32 = 1;
const DEFAULT_MAX_PIXEL_ERROR: f32 = 0.5;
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
            if self.source_triangles == 0 { 1.0 } else { f64::INFINITY }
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
struct LodDrawPush {
    base_draw: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct MeshletDrawMeta {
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct FastShadeParams {
    has_landed: u32,
    has_flying: u32,
    planes: u32,
    foggy: u32,
    edge_mode: u32,
    max_edges: u32,
    shaft_grid: u32,
    has_unlit: u32,
    surface_bounce: u32,
    indirect: u32,
    soft_shadows: [u32; 2],
    shadow_carriers: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct FinishU8Params {
    size: [u32; 2],
    small_size: [u32; 2],
    frame: u32,
    share: f32,
    way: u32,
}

/// Optional-binding wrapper for compute passes (skips bindings dropped by Slang DCE).
pub(super) struct Bind<'g, 'k> {
    pub(super) pass: PassBuilder<'g>,
    kernel: &'k Kernel,
}

impl<'g, 'k> Bind<'g, 'k> {
    pub(super) fn new(g: &'g mut Passes, name: &str, kernel: &'k Kernel) -> Self {
        Self {
            pass: g.pass(name, kernel),
            kernel,
        }
    }
    fn wants(&self, name: &str) -> bool {
        self.kernel.layout().param(name).is_some()
    }
    pub(super) fn constants<T: bytemuck::NoUninit>(mut self, name: &str, value: &T) -> Self {
        if self.wants(name) {
            self.pass = self.pass.constants(name, value);
        }
        self
    }
    pub(super) fn read(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.read(name, id);
        }
        self
    }
    fn fog_wind(mut self, grid: Option<rendom_motion::card_air::FogGrid>) -> Self {
        if let Some(grid) = grid.filter(|_| self.wants("fogMotion")) {
            self.pass = grid.bind(self.pass);
        }
        self
    }
    fn reflection_geometry(mut self, raster: &RasterData, stage: &FastStage, with_unlit: bool) -> Self {
        self = self
            .read("refl_unlit", if with_unlit { raster.unlit } else { raster.landed })
            .read("refl_now", raster.now)
            .read("refl_named", stage.named)
            .read("refl_plain", stage.slots[0])
            .read("refl_stone", stage.slots[1])
            .read("refl_pane", stage.slots[3])
            .read("refl_metal", stage.slots[4])
            .read("refl_mesh_look", stage.mesh_looks);
        if let Some([mesh_of, meshes, triangles, corners, _, colours]) = raster.meshes {
            self = self
                .read("mesh_of", mesh_of)
                .read("meshes", meshes)
                .read("refl_triangles", triangles)
                .read("refl_corners", corners)
                .read("refl_colours", colours);
        }
        self
    }
    fn cut_rays(mut self, raster: &RasterData) -> Self {
        if let (Some([mesh_of, meshes, triangles, corners, _, _]), Some([cm, cp, cuv, cd])) =
            (raster.meshes, raster.cuts)
        {
            self = self
                .read("mesh_of", mesh_of)
                .read("meshes", meshes)
                .read("cut_triangles", triangles)
                .read("cut_corners", corners)
                .read("cut_meshes", cm)
                .read("cut_parts", cp)
                .read("cut_uv", cuv)
                .read("cut_dots", cd);
        }
        self
    }
    pub(super) fn write(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.write(name, id);
        }
        self
    }
    pub(super) fn update(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.update(name, id);
        }
        self
    }
    fn sampler(mut self, name: &str, f: rendom_gpu::Filter) -> Self {
        if self.wants(name) {
            self.pass = self.pass.sampler(name, f);
        }
        self
    }
    pub(super) fn threads(self, size: [u32; 2]) {
        self.pass.threads([size[0], size[1], 1]);
    }
    fn dispatch_indirect(self, indirect: BufferId, offset: u64) {
        self.pass.dispatch_indirect(indirect, offset);
    }
}

struct FastSurfacePass {
    family: u32,
    pass: &'static str,
    is_plain: bool,
    is_mesh: bool,
    film_index: Option<u32>,
    primary: Kernel,
    edge: Kernel,
}

/// Hardware 4x MSAA visibility rasterizer + 1-ray RT shadow/bounce stylized renderer.
pub(crate) struct Fast<'a> {
    film: Film<'a>,
    quality: &'a Quality,
    runner: Runner,
    world: World,
    values: Values,
    movers: Vec<Box<dyn Mover>>,
    geometry: Geometry,
    look: Look<'a>,
    last: Option<rendom_look::styles::Last<'a>>,
    pipe_mesh: GraphicsPipeline,
    pipe_mesh_instanced: GraphicsPipeline,
    pipe_mesh_cutout: Option<GraphicsPipeline>,
    pipe_mesh_instanced_cutout: Option<GraphicsPipeline>,
    pipe_mesh_lod: GraphicsPipeline,
    pipe_boxes: GraphicsPipeline,
    pipe_planes: GraphicsPipeline,
    resolve_hits: Kernel,
    fast_indirect: Kernel,
    surfaces: Vec<FastSurfacePass>,
    shade: [Kernel; 2],
    shaft_grid: Option<[Kernel; 2]>,
    cold_columns: Option<[Kernel; 2]>,
    froxel_air: Option<air::FroxelAir>,
    froxel_dummy: Option<air::FroxelDummy>,
    instances: Option<instances::FastInstances>,
    skip_rows: Vec<(u32, u32)>,
    light_grid: Option<light_grid::LightGrid>,
    water_reflection: bool,
    clear_screen: bool,
    has_spot_beams: bool,
    bounce_tints: Option<Kernel>,
    bounce_columns: [Kernel; 2],
    soft_shadows: Option<[Kernel; 2]>,
    points: Option<FastPoints>,
    foliage: Option<FastFoliage>,
    finish_u8: Kernel,
    has_skins: bool,
    has_overpaint: bool,
    has_patterns: bool,
    has_lod_parts: bool,
    shaders: Vec<(String, Digest)>,
    costs: Vec<Cost>,
    warnings: Vec<rendom_shader::Diagnostic>,
    kernels: Vec<Kernel>,
    waited: Duration,
    caches: Vec<Bake>,
    pictures: Arc<Pictures>,
    picture_only: bool,
    pack_out: PackOutput,
    open_stats: CacheStats,
    /// Rest transforms of mesh piece rows for static Cluster-LOD selection.
    mesh_rest: HashMap<u32, PieceRest>,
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
    /// Cached `FrameState` updated in place per frame to avoid re-cloning constant tracks on every frame.
    cached_state: Option<FrameState>,
    view: View,
    albedo_view: bool,
    views: Option<Views>,
    wire_resolve: Option<Kernel>,
    light_shade: Option<[Kernel; 2]>,
}

enum FastOutput {
    Rgba8(Readback),
    Packed(PackedTarget),
    FullLayers(Layers),
}

pub(crate) struct Started {
    frame: rendom_graph::Frame,
    metadata: FrameMetadata,
    output: FastOutput,
    asked: Option<Now>,
}

impl<'a> Fast<'a> {
    pub(crate) fn new(gpu: &Device, film: Film<'a>, quality: &'a Quality) -> Result<Self, Error> {
        Self::new_with_cache(gpu, film, quality, None)
    }

    pub(crate) fn new_with_cache(
        gpu: &Device,
        film: Film<'a>,
        quality: &'a Quality,
        mut cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        let _names_guard = crate::names::SceneNamesGuard::begin(film.scene);
        let mut errors = quality.check(film.scene);
        errors.extend(points::check(film.scene));
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let scene = film.scene;
        let pic_cache = cache.as_deref().map(|c| c.pictures.clone());
        let shader_cache = cache.as_deref().map(|c| c.shaders.clone());
        let pictures = Arc::new(Pictures::open_with_cache(scene, film.folder, pic_cache)?);
        let mut shaders = Shaders::with_cache(gpu, film.folder, shader_cache);
        let baked = rendom_sim::open(scene, film.time, film.folder)?;
        let mut world = World::new(&shaders, scene)?;
        world.attach(scene, &baked);
        let movers = mover::movers(&mut shaders, &world, film)?;
        let meshlet_lod = std::env::var_os("RENDOM_FAST_LOD").is_none_or(|v| v != "0");
        let mut geometry = Geometry::new_fast_with_cache(
            &mut shaders,
            &world,
            film,
            meshlet_lod,
            cache.as_deref_mut(),
        )?;
        for gi in geometry.skinned_groups() {
            if let Some(group) = world.groups.get_mut(gi) {
                group.skinned = true;
            }
        }
        let mut mesh_rest = HashMap::new();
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
                            mesh_rest.insert((first + offset) as u32, r);
                        }
                    }
                }
                if n > 0 {
                    let inv = 1.0 / n as f64;
                    group_bounds.push((
                        group.first,
                        group.first + count as u32,
                        [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32],
                    ));
                }
            }
        }
        let look_film = rendom_look::Film {
            scene,
            strikes: &film.time.strikes,
            folder: film.folder,
            names,
        };
        let mesh_skins = geometry.mesh_skins();
        let has_overpaint = mesh_skins.has_overpaint;
        let look = Look::new_fast(look_film, &mut |sources| shaders.kernels_of(sources))?
            .with_copies(geometry.copies())
            .with_meshes(mesh_skins);
        let foliage = FastFoliage::new(gpu, &mut shaders, film, &world, geometry.loaded_meshes())?;
        let foliage_rows = foliage.as_ref().map_or(&[][..], FastFoliage::owned_rows);
        let built_instances =
            instances::BuiltInstances::build(gpu, film, &world, &geometry, foliage_rows)?;
        world.at_hand = Vec::new();
        let points = FastPoints::new(&mut shaders, film)?;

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
        let has_meshes = geometry.has_meshes();
        let has_cuts = geometry.has_cuts();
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
        let has_skins = has_meshes && asks_for_skins(scene);
        let has_patterns = has_meshes && geometry.has_mesh_patterns();
        let has_lod_meshlets = geometry.has_lod_meshlets();
        let has_lod_parts = geometry.has_lod_parts();

        let resolve_src = resolve_source(&shaders, look.fast_copy_bits(), &geometry, has_skins);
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
        let key_shafts = look.fast_key_shafts();
        let cold_columns = look.fast_cold_fog();
        let volumetric_air = rendom_look::uses_volumetric_air(scene);
        // Key spot-beam shader support only by whether spotlights exist, not volumetric_air,
        // so toggling fog.froxel never recompiles shade.slang (gated at runtime by hasFroxelAir()).
        let has_spot_beams = scene.looks.values().any(|l| l.kind.as_str() == "light.spot");
        let use_light_grid = !scene.light_zones.is_empty();
        let water_reflection = surf_specs.iter().any(|spec| spec.pass == "surface.water");
        let clear_screen = look.fast_clear_screen();
        let need_refl = water_reflection || clear_screen;
        geometry.set_skip_unlit(!need_refl);
        let surface_bounce = look.fast_surface_bounce();
        let soft_shadows = look.fast_soft_shadows();
        let [shade_primary_tpl, shade_edge_tpl] = shade_sources(
            &shaders,
            &look,
            has_meshes,
            has_skins,
            has_cuts,
            water_reflection,
            clear_screen,
            points.is_some(),
            has_spot_beams,
            use_light_grid,
        );
        let shade_primary = look.fast_shade_sources(shade_primary_tpl)?[0].clone();
        let shade_edge = look.fast_shade_sources(shade_edge_tpl)?[1].clone();
        let finish_u8_src = with_library(shaders.engine("fast/composite.slang"))
            .define("COMPOSITE", 0)
            .define("FINISH_U8", 1);

        let mut batch = ShaderBatch::with_capacity(5 + surf_specs.len() * 2);
        batch.push("resolve hits", resolve_src);
        batch.push("fast indirect", indirect_src);
        batch.push("shade primary", shade_primary);
        batch.push("shade edge", shade_edge);
        batch.push("finish u8", finish_u8_src);
        if key_shafts {
            let shaft_src = shaders.engine("fast/shafts.slang");
            batch.push(
                "shaft march",
                look.fast_shaft_source(
                    shaft_src
                        .clone()
                        .define("CUTS", 0u32)
                        .define("SHAFT_FILTER", 0),
                )?,
            );
            batch.push("shaft filter", with_library(shaft_src.define("SHAFT_FILTER", 1)));
        }
        if cold_columns {
            let cold = shaders.engine("fast/cold_fog.slang");
            for (name, bounds) in [("cold bounds", 1), ("cold march", 0)] {
                batch.push(name, look.fast_air_source(cold.clone().define("COLD_BOUNDS", bounds)));
            }
        }
        if surface_bounce {
            batch.push(
                "bounce tints",
                with_library(shaders.engine("fast/bounce_tints.slang").define("BUILD_BOUNCE_TINTS", 1)),
            );
        }
        let bounce_base = shaders.engine("fast/bounce_columns.slang");
        let mut bounce_trace = look
            .fast_air_source(bounce_base.clone())
            .define("TRACE_SURFACE_BOUNCE", u32::from(surface_bounce))
            .define("USE_LIGHT_GRID", u32::from(use_light_grid))
            .define("MESHES", u32::from(has_meshes))
            .define("CUTS", 0u32)
            .define("BOUNCE_FILTER", 0);
        if look.fast_copy_bits() != 0 {
            bounce_trace = bounce_trace.define("COPY_BITS", look.fast_copy_bits());
        }
        batch.push("bounce trace", bounce_trace);
        batch.push("bounce filter", with_library(bounce_base.define("BOUNCE_FILTER", 1)));
        if soft_shadows {
            let visibility = with_library(shaders.engine("fast/soft_shadow_grid.slang"));
            let vis_trace = visibility
                .clone()
                .define("MESHES", u32::from(has_meshes))
                .define("CUTS", u32::from(has_cuts))
                .define("COPY_BITS", look.fast_copy_bits())
                .define("FILTER_GRID", 0);
            batch.push("area shadow trace", vis_trace);
            batch.push("area shadow filter", visibility.define("FILTER_GRID", 1));
        }
        if volumetric_air {
            air::FroxelAir::push_sources(&shaders, &look, use_light_grid, has_spot_beams, &mut batch)?;
        }
        if use_light_grid {
            light_grid::LightGrid::push_sources(&shaders, &look, &mut batch)?;
        }
        if built_instances.is_some() {
            instances::BuiltInstances::push_sources(&shaders, &mut batch);
        }
        for spec in &surf_specs {
            batch.push(ShaderName::Surface { pass: spec.pass, family: spec.family, edge: false }, spec.primary.clone());
            batch.push(ShaderName::Surface { pass: spec.pass, family: spec.family, edge: true }, spec.edge.clone());
        }

        let last_sources =
            rendom_look::styles::Last::fast_required_sources_with(look_film, has_overpaint)?;
        let ribbon_sources = volumetric_air.then(|| air::FroxelAir::ribbon_sources(&shaders));

        // Precompile ALL remaining shaders in ONE parallel wave (heaviest first: shade, style, then all others).
        let mut unified: Vec<&ShaderSource> = Vec::with_capacity(batch.sources().len() + last_sources.len() + 12);
        unified.push(batch.source("shade primary"));
        unified.push(batch.source("shade edge"));
        for s in &last_sources {
            unified.push(s);
        }
        unified.extend(batch.sources());
        if let Some([ref vs, ref fs]) = ribbon_sources {
            unified.push(vs);
            unified.push(fs);
        }
        unified.extend([
            &vs_mesh_src,
            &vs_mesh_instanced_src,
            &vs_mesh_lod_src,
            &vs_boxes_src,
            &vs_planes_src,
            &fs_vis_src,
        ]);
        if let Some((ref vs_c, ref vs_ic, ref fs_c)) = cutout_srcs {
            unified.extend([vs_c, vs_ic, fs_c]);
        }
        shaders.ahead(&unified);

        let last = match rendom_look::styles::Last::new_fast_with(
            look_film,
            has_overpaint,
            &mut |sources| shaders.kernels_of(sources),
        )? {
            Some(last) => Some(last.with_copies(geometry.copies()).with_gpu(gpu)?),
            None => None,
        };

        let vs_mesh = shaders.compile(&vs_mesh_src)?;
        let vs_mesh_instanced = shaders.compile(&vs_mesh_instanced_src)?;
        let vs_mesh_lod = shaders.compile(&vs_mesh_lod_src)?;
        let vs_boxes = shaders.compile(&vs_boxes_src)?;
        let vs_planes = shaders.compile(&vs_planes_src)?;
        let fs_vis = shaders.compile(&fs_vis_src)?;
        let make_pipe_with =
            |name: &'static str, vertex: &rendom_shader::Shader, fragment: &rendom_shader::Shader| {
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
        let make_pipe =
            |name: &'static str, vertex: &rendom_shader::Shader| make_pipe_with(name, vertex, &fs_vis);
        let pipe_mesh = make_pipe("fast.raster.mesh", &vs_mesh)?;
        let pipe_mesh_instanced = make_pipe("fast.raster.mesh_instanced", &vs_mesh_instanced)?;
        let pipe_mesh_lod = make_pipe("fast.raster.mesh_lod", &vs_mesh_lod)?;
        let pipe_boxes = make_pipe("fast.raster.boxes", &vs_boxes)?;
        let pipe_planes = make_pipe("fast.raster.planes", &vs_planes)?;
        let (pipe_mesh_cutout, pipe_mesh_instanced_cutout) =
            if let Some((ref vs_c, ref vs_ic, ref fs_c)) = cutout_srcs {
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

        let mut compiled = batch.compile(&mut shaders)?;
        let resolve_hits = compiled.take("resolve hits");
        let fast_indirect = compiled.take("fast indirect");
        let shade = [
            compiled.take("shade primary"),
            compiled.take("shade edge"),
        ];
        let finish_u8 = compiled.take("finish u8");
        let shaft_grid = key_shafts.then(|| {
            [
                compiled.take("shaft march"),
                compiled.take("shaft filter"),
            ]
        });
        let cold_columns = cold_columns.then(|| {
            [
                compiled.take("cold bounds"),
                compiled.take("cold march"),
            ]
        });
        let bounce_tints = surface_bounce.then(|| compiled.take("bounce tints"));
        let bounce_columns = [
            compiled.take("bounce trace"),
            compiled.take("bounce filter"),
        ];
        let soft_shadows = soft_shadows.then(|| {
            [
                compiled.take("area shadow trace"),
                compiled.take("area shadow filter"),
            ]
        });
        let (froxel_air, froxel_dummy) = if volumetric_air {
            (
                Some(air::FroxelAir::init(gpu, &mut shaders, &look, scene, film.folder, &mut compiled)?),
                None,
            )
        } else {
            (None, Some(air::FroxelDummy::new(gpu)?))
        };
        let light_grid = use_light_grid.then(|| light_grid::LightGrid::take_kernels(&mut compiled));
        let instances = built_instances.map(|b| b.finish(&mut compiled));
        let mut skip_rows: Vec<(u32, u32)> = Vec::new();
        if let Some(f) = &foliage {
            skip_rows.extend_from_slice(f.owned_rows());
        }
        if let Some(inst) = &instances {
            skip_rows.extend_from_slice(inst.owned_rows());
        }
        let mut surfaces = Vec::with_capacity(surf_specs.len());
        let mut piece_values = std::collections::BTreeSet::new();
        for spec in surf_specs {
            let primary = compiled.take(ShaderName::Surface { pass: spec.pass, family: spec.family, edge: false });
            let edge = compiled.take(ShaderName::Surface { pass: spec.pass, family: spec.family, edge: true });
            if spec.film_index.is_some() {
                for param in primary
                    .layout()
                    .params
                    .iter()
                    .chain(&edge.layout().params)
                {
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
        let values = Values::new(gpu, film, &world, &piece_values)?;

        let waited = shaders.wait()?;
        let costs = shaders.costs();
        let shaders_cached = shaders.cached_hits();
        let shaders_compiled = costs.iter().filter(|c| !c.compiled || !c.kept).count();
        let geom_stats = geometry.load_stats();
        let open_stats = CacheStats {
            shaders_cached,
            shaders_compiled,
            meshes_cached: geom_stats.meshes_cached,
            meshes_loaded: geom_stats.meshes_loaded,
            blas_cached: geom_stats.blas_cached,
            blas_built: geom_stats.blas_built,
            meshes_bundle_hit: geom_stats.meshes_bundle_hit,
            skins_cached: geom_stats.skins_cached,
            pictures_cached: 0,
            pictures_loaded: 0,
        };
        let runner = cache
            .and_then(|c| c.runner.take())
            .unwrap_or_else(|| Runner::new(gpu));
        Ok(Self {
            film,
            quality,
            runner,
            world,
            values,
            movers,
            geometry,
            look,
            last,
            pipe_mesh,
            pipe_mesh_instanced,
            pipe_mesh_cutout,
            pipe_mesh_instanced_cutout,
            pipe_mesh_lod,
            pipe_boxes,
            pipe_planes,
            resolve_hits,
            fast_indirect,
            surfaces,
            shade,
            shaft_grid,
            cold_columns,
            froxel_air,
            froxel_dummy,
            instances,
            skip_rows,
            light_grid,
            water_reflection,
            clear_screen,
            has_spot_beams,
            bounce_tints,
            bounce_columns,
            soft_shadows,
            points,
            foliage,
            finish_u8,
            has_skins,
            has_overpaint,
            has_patterns,
            has_lod_parts,
            shaders: shaders.files(),
            costs,
            warnings: shaders.warnings().to_vec(),
            kernels: shaders.kernels(),
            waited,
            caches: baked.bakes().to_vec(),
            pictures,
            picture_only: false,
            pack_out: PackOutput::new(gpu),
            open_stats,
            mesh_rest,
            group_bounds,
            meshlet_lod,
            max_pixel_error: DEFAULT_MAX_PIXEL_ERROR,
            last_lod_stats: FastLodStats::default(),
            lod_cmds_scratch: Vec::new(),
            lod_meta_scratch: Vec::new(),
            cached_state: None,
            view: View::Film,
            albedo_view: false,
            views: None,
            wire_resolve: None,
            light_shade: None,
        })
    }

    pub(crate) fn set_view(&mut self, view: View) -> Result<(), Error> {
        if view != View::Film {
            let objects = self.film.scene.objects.iter().chain(self.film.scene.models.values().flatten());
            if let Some(object) = objects.into_iter().find(|object| {
                matches!(object.build, rendom_scene::Build::Field { .. } | rendom_scene::Build::Letters { .. })
                    || !object.shapes().1.is_empty()
            }) {
                return Err(Error::new(
                    rendom_core::Failure::Refused,
                    "render.view_requires_baked_field",
                    format!("Fast cannot show the {view} view with the unbaked form {}", object.name),
                    format!("use --quality draft, or convert the form with rendom bake form {}", object.name),
                ));
            }
        }
        let gpu = self.pack_out.gpu();
        match view {
            View::Film => {}
            View::Clay | View::Depth | View::Normals | View::Wire => {
                if self.views.is_none() {
                    self.views = Some(Views::new(gpu, self.film, &self.world, true)?);
                }
                if view == View::Wire && self.wire_resolve.is_none() {
                    let mut shaders = Shaders::new(gpu, self.film.folder);
                    let source = resolve_source(&shaders, self.look.fast_copy_bits(), &self.geometry, self.has_skins)
                        .define("WIRE_VIEW", 1);
                    self.wire_resolve = Some(shaders.kernel(&source)?);
                }
            }
            View::Light => {
                if self.light_shade.is_none() {
                    let mut shaders = Shaders::new(gpu, self.film.folder);
                    let [primary_tpl, edge_tpl] = shade_sources(
                        &shaders, &self.look, self.geometry.has_meshes(),
                        self.has_skins, self.geometry.has_cuts(),
                        self.water_reflection, self.clear_screen,
                        self.points.is_some(), self.has_spot_beams, self.light_grid.is_some(),
                    );
                    let primary = self.look.fast_shade_sources(primary_tpl.define("LIGHT_VIEW", 1))?[0].clone();
                    let edge = self.look.fast_shade_sources(edge_tpl.define("LIGHT_VIEW", 1))?[1].clone();
                    let mut batch = ShaderBatch::with_capacity(2);
                    batch.push("light view primary", primary);
                    batch.push("light view edge", edge);
                    let mut kernels = batch.compile(&mut shaders)?;
                    self.light_shade = Some([
                        kernels.take("light view primary"),
                        kernels.take("light view edge"),
                    ]);
                }
            }
        }
        self.view = view;
        self.albedo_view = false;
        Ok(())
    }

    pub(crate) fn set_albedo_view(&mut self, on: bool) -> Result<(), Error> {
        if on && self.views.is_none() {
            let gpu = self.pack_out.gpu();
            self.views = Some(Views::new(gpu, self.film, &self.world, true)?);
        }
        self.albedo_view = on;
        Ok(())
    }

    pub(crate) fn learned(&mut self) -> (&mut Runner, &[Kernel]) {
        (&mut self.runner, &self.kernels)
    }

    pub(crate) fn recycle(&mut self, gpu: &Device, cache: &mut Cache) {
        let old = std::mem::replace(&mut self.runner, Runner::new(gpu));
        cache.runner = Some(old);
    }

    pub(crate) fn retain_in_cache(&self, cache: &mut Cache) {
        self.geometry.retain_in_cache(cache);
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        let (pictures_cached, pictures_loaded) = self.pictures.cache_counts();
        CacheStats {
            pictures_cached,
            pictures_loaded,
            ..self.open_stats
        }
    }

    pub(crate) fn shaders(&self) -> &[(String, Digest)] {
        &self.shaders
    }

    pub(crate) fn costs(&self) -> (&[Cost], Duration) {
        (&self.costs, self.waited)
    }

    pub(crate) fn warnings(&self) -> &[rendom_shader::Diagnostic] {
        &self.warnings
    }

    pub(crate) fn caches(&self) -> &[Bake] {
        &self.caches
    }

    pub(crate) fn pictures(&self) -> Arc<Pictures> {
        self.pictures.clone()
    }

    pub(crate) fn set_picture_only(&mut self, on: bool) {
        self.picture_only = on;
    }

    pub(crate) fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        self.pack_out.set_mode(mode, self.quality.size)
    }

    pub(crate) fn set_meshlet_lod(&mut self, on: bool) {
        self.meshlet_lod = on;
    }

    pub(crate) fn lod_stats(&self) -> FastLodStats {
        self.last_lod_stats
    }

    #[allow(clippy::too_many_arguments)]
    fn record_surfaces(
        &self,
        passes: &mut Passes,
        stage: &FastStage,
        rest: BufferId,
        now: BufferId,
        planes: BufferId,
        plane_count: u32,
        hits: BufferId,
        skins: Option<BufferId>,
        mesh_buffers: &[(&'static str, BufferId)],
        lod_buffers: Option<(BufferId, BufferId, Option<BufferId>)>,
        patterns: Option<[BufferId; 2]>,
        pieces: &[(String, BufferId)],
        shown: BufferId,
        overpaint: Option<BufferId>,
        total_tiles: u32,
        max_edges: u32,
        tile_lists: Option<(BufferId, BufferId, BufferId)>,
        edge_args: Option<(BufferId, BufferId, BufferId)>,
    ) {
        for (slot, surf) in self.surfaces.iter().enumerate() {
            let kernel = if edge_args.is_some() {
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
                .read("rest", rest)
                .read("now", now)
                .read("planes", planes)
                .read("copy_rest", stage.copies)
                .read("shape_rows", stage.shape_rows)
                .read("shape_faces", stage.shape_faces)
                .read("casts", stage.casts)
                .read("screens", stage.screens)
                .read("texels", stage.texels)
                .read("part_named", stage.part_named)
                .read("mesh_looks", stage.mesh_looks)
                .read("film_values", values);
            if let Some((lists, msaa_meta, _)) = tile_lists {
                pass = pass
                    .read("tile_lists", lists)
                    .read("msaa_meta", msaa_meta);
            }
            if let Some((counter, edge_pixels, _)) = edge_args {
                pass = pass
                    .read("edge_counter", counter)
                    .read("edge_pixels", edge_pixels);
            }
            if let Some(skins) = skins {
                pass = pass.read("skins", skins);
                for &(name, buf) in mesh_buffers {
                    pass = pass.read(name, buf);
                }
                if self.has_skins {
                    for &(name, buf) in &stage.mesh_skin_buffers {
                        pass = pass.read(name, buf);
                    }
                }
                if let Some((lod_tris, lod_first_tri, lod_parts)) = lod_buffers {
                    pass = pass
                        .read("lod_triangles", lod_tris)
                        .read("lod_meshlet_first_tri", lod_first_tri);
                    if let Some(parts) = lod_parts {
                        pass = pass.read("lod_meshlet_parts", parts);
                    }
                }
                if let Some(p) = patterns {
                    pass = pass
                        .read("mesh_pattern_first", p[0])
                        .read("mesh_patterns", p[1]);
                }
            }
            for (i, name) in ["plains", "stones", "waters", "panes", "metals"]
                .iter()
                .enumerate()
            {
                pass = pass.read(name, stage.slots[i]);
            }
            if surf.film_index.is_some() {
                pass = pass.constants("film_pass", &surf.family);
                for (name, buf) in pieces {
                    pass = pass.read(name, *buf);
                }
            }
            let mut pass = if surf.is_plain {
                pass.write("shown", shown)
            } else {
                pass.update("shown", shown)
            };
            if surf.is_mesh && tile_lists.is_some()
                && let Some(ov) = overpaint
            {
                pass = pass.update("overpaint_px", ov);
            }
            if let Some((_, _, tile_indirect)) = tile_lists {
                pass.dispatch_indirect(tile_indirect, (slot as u64) * 12);
            } else if let Some((_, _, edge_indirect)) = edge_args {
                pass.dispatch_indirect(edge_indirect, ((slot + 1) as u64) * 12);
            }
        }
    }

    pub(crate) fn start(&mut self, frame: u32) -> Result<Started, Error> {
        let Film { scene, time, .. } = self.film;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let mut state_slot = self.cached_state.take();
        if let Some(ref mut cached) = state_slot {
            update_state_at(scene, &time.strikes, open, cached)?;
        } else {
            state_slot = Some(state_at(scene, &time.strikes, open)?);
        }
        let state = state_slot.as_ref().expect("state initialized");
        let size = self.quality.size;
        let pixels = u64::from(size[0] * size[1]);
        let mut passes = Passes::new(format!("frame {frame}"));
        let moment = Moment {
            film: self.film,
            state: &state,
            tick: card_tick(open)?,
            frame,
            sample: 0,
            size,
        };

        let rest = passes.buffer(&self.world.rest);
        let rows = self.world.rows;
        let values_now = self.values.bind(&mut passes);
        let now = passes.temp_buffer("pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let pieces = Pieces {
            rest,
            now,
            rows,
            values: &values_now,
        };
        for mover in &self.movers {
            mover.record(&mut passes, pieces, &moment)?;
        }
        self.geometry.begin(&mut passes, self.film, open, open)?;
        self.geometry.set_fast_mode(true, self.water_reflection || self.clear_screen);
        self.geometry.build(&mut passes, pieces, &moment)?;
        let raster = self.geometry.raster_data_skip(&mut passes, &self.skip_rows);

        let piece_values: Vec<(String, BufferId)> = values_now
            .iter()
            .map(|v| (buffer_name(&v.name), v.buffer))
            .chain(
                self.values
                    .copy_rows(&mut passes)
                    .map(|rows| (COPY_ROWS.to_owned(), rows)),
            )
            .collect();
        let (dots, shown) = self.pictures.dots(scene, &time.strikes, open)?;
        let texels = (!dots.is_empty()).then(|| {
            let all: Vec<u32> = dots.iter().flat_map(|d| &d.texels).copied().collect();
            let texels = passes.temp_buffer("pictures", 4 * all.len() as u64);
            passes.upload(texels, &all);
            texels
        });
        let look_moment = rendom_look::Moment {
            hanging_lights: self.geometry.hanging_lights(),
            state: &state,
            tick: moment.tick,
            frame,
            sample: 0,
            size,
            pieces: &piece_values,
            pictures: rendom_look::Pictures {
                texels,
                shown: &shown,
            },
        };
        let stage = self.look.fast_stage(&mut passes, &look_moment, rest)?;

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
                r.rest_place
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
            },
            LodIndirect {
                first_draw: u32,
                draw_count: u32,
            },
        }
        let mut mesh_plan: Vec<MeshDrawPlan> = Vec::with_capacity(raster.mesh_draws.len());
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

            let mut lod_candidates: Vec<(usize, &rendom_mesh::MeshletHierarchy, MeshTransform)> = Vec::new();
            for &(_, idx) in &sorted_draws {
                let d = &raster.mesh_draws[idx];
                if lod_enabled
                    && d.is_static
                    && let Some(ref lod) = d.meshlets
                    && let Some(rest) = self.mesh_rest.get(&d.row)
                {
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
            let selections: Vec<(usize, rendom_mesh::SelectionResult)> = if lod_candidates.len() > 1 {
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
            let total_meshlets: usize = selections.iter().map(|(_, s)| s.selected_meshlets.len()).sum();
            if !coalesce {
                self.lod_cmds_scratch.reserve(total_meshlets);
                self.lod_meta_scratch.reserve(total_meshlets);
            }

            let mut sel_iter = selections.into_iter().peekable();
            for &(_, idx) in &sorted_draws {
                let d = &raster.mesh_draws[idx];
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
                        if let Some(MeshDrawPlan::LodIndirect { draw_count, .. }) = mesh_plan.last_mut() {
                            *draw_count += added_draws;
                        } else {
                            mesh_plan.push(MeshDrawPlan::LodIndirect {
                                first_draw,
                                draw_count: added_draws,
                            });
                        }
                    }
                } else {
                    mesh_plan.push(MeshDrawPlan::Full {
                        row: d.row,
                        first_triangle: d.first_triangle,
                        solid_count: d.solid_count,
                        triangle_count: d.triangle_count,
                        first_corner: d.first_corner,
                    });
                }
            }
            lod_stats.gather_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        }
        self.last_lod_stats = lod_stats;

        // Upload compact indirect draw commands + draw metadata (~36 B/selected meshlet, zero triangle gathering!).
        let lod_indirect_bufs: Option<(BufferId, BufferId)> = if !self.lod_cmds_scratch.is_empty() {
            let cmd_bytes = size_of_val(self.lod_cmds_scratch.as_slice()) as u64;
            let cmd_cap = cmd_bytes.next_power_of_two().max(64 * 1024);
            let cmd_buf = passes.temp_buffer("lod indirect cmds", cmd_cap);
            passes.upload(cmd_buf, &self.lod_cmds_scratch);

            let meta_bytes = size_of_val(self.lod_meta_scratch.as_slice()) as u64;
            let meta_cap = meta_bytes.next_power_of_two().max(64 * 1024);
            let meta_buf = passes.temp_buffer("lod draw meta", meta_cap);
            passes.upload(meta_buf, &self.lod_meta_scratch);
            Some((cmd_buf, meta_buf))
        } else {
            None
        };
        let lod_buffers = raster.lod_meshlets;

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
        let near_box_buf = (!near_box_rows.is_empty())
            .then(|| upload(&mut passes, "near box rows", &near_box_rows));
        let far_box_buf = (!far_box_rows.is_empty())
            .then(|| upload(&mut passes, "far box rows", &far_box_rows));

        let mut copy_mesh_rows_all: Vec<u32> = Vec::new();
        let mut copy_mesh_batches: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::new();
        for batch in &raster.instanced_mesh_draws {
            if batch.rows.is_empty() {
                continue;
            }
            let base = copy_mesh_rows_all.len() as u32;
            copy_mesh_rows_all.extend_from_slice(&batch.rows);
            copy_mesh_batches.push((
                base,
                batch.rows.len() as u32,
                batch.first_triangle,
                batch.solid_count,
                batch.triangle_count,
                batch.first_corner,
            ));
        }
        let copy_mesh_rows_buf = (!copy_mesh_rows_all.is_empty())
            .then(|| upload(&mut passes, "copy mesh rows", &copy_mesh_rows_all));

        let forest_light = matches!(scene.film.forest, rendom_scene::Forest::Light);
        let culled_instances = self
            .instances
            .as_ref()
            .map(|inst| inst.record_cull(&mut passes, camera, &cam, raster.now, forest_light));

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
                    &raster,
                    stage.copies,
                    m,
                    culled,
                );
            }
            if let Some(rows_buf) = copy_mesh_rows_buf {
                for &(base_inst, count, first_triangle, solid_count, _triangle_count, first_corner) in
                    &copy_mesh_batches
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
                        rp = rp.draw_indexed(
                            draw,
                            m[2],
                            first_triangle * 3,
                            solid_count * 3,
                            0,
                            1,
                            0,
                        );
                    }
                    MeshDrawPlan::LodIndirect {
                        first_draw,
                        draw_count,
                    } => {
                        let (lod_tris_buf, _, _) =
                            lod_buffers.expect("GPU-resident lod_meshlets present for LodIndirect");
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
                        &raster,
                        stage.copies,
                        m,
                        [cm, cp, cuv, cd],
                        culled,
                    );
                }
                if let (Some(pipe_inst_cut), Some(rows_buf)) =
                    (&self.pipe_mesh_instanced_cutout, copy_mesh_rows_buf)
                {
                    for &(base_inst, count, first_triangle, solid_count, triangle_count, first_corner) in
                        &copy_mesh_batches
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
                            rp = rp.draw_indexed(
                                draw,
                                m[2],
                                (first_triangle + solid_count) * 3,
                                asked * 3,
                                0,
                                1,
                                0,
                            );
                        }
                    }
                }
            }
        }
        if let (Some(inst), Some(culled)) = (&self.instances, &culled_instances) {
            rp = inst.record_boxes(rp, &self.pipe_boxes, &cam, &raster, culled);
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

        // 2. Resolve 4x MSAA visibility into packed 32 B FastHit + compact edge list + indirect tile lists.
        let out_mode = self.pack_out.mode();
        let use_u8 = match out_mode {
            PictureOut::GpuImage => false,
            PictureOut::Rgba8 => true,
            PictureOut::Default => self.picture_only || self.quality.file == FileFormat::Png8Fast,
        };
        let diagnostic = self.albedo_view
            || matches!(self.view, View::Clay | View::Wire | View::Depth | View::Normals);
        let wire = (!self.albedo_view && self.view == View::Wire)
            .then(|| passes.temp_buffer("wire coverage", 4 * pixels));
        let has_style = self.last.is_some();
        let write_layers = (out_mode == PictureOut::Default && (diagnostic || !use_u8)) || has_style;
        let tiles_x = size[0].div_ceil(8);
        let tiles_y = size[1].div_ceil(8);
        let total_tiles = tiles_x * tiles_y;
        let max_edges = ((pixels as u32) / 8).max(8192).next_multiple_of(4096);
        let surf_count = self.surfaces.len();
        let mut surface_families = [[0u32; 4]; 16];
        for (slot, surf) in self.surfaces.iter().enumerate() {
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
        let edge_skins = need_skins.then(|| passes.temp_buffer("edge skins", 8 * u64::from(max_edges)));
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
        let resolve = if wire.is_some() {
            self.wire_resolve.as_ref().expect("wire view kernel initialized")
        } else {
            &self.resolve_hits
        };
        let mut res = Bind::new(&mut passes, "resolve hits", resolve)
            .constants("frame", &stage.frame)
            .constants("rparams", &rparams)
            .read("vis_ms", vis_ms)
            .read("rest", raster.rest)
            .read("copy_rest", stage.copies)
            .read("now", raster.now)
            .read("planes", raster.planes)
            .read("named", stage.named)
            .write("hits", hits)
            .write("msaa_meta", msaa_meta)
            .write("tile_lists", tile_lists)
            .update("tile_indirect", tile_indirect)
            .write("edge_hits", edge_hits)
            .write("edge_pixels", edge_pixels)
            .update("edge_counter", edge_counter)
            .write("out_ids", ids)
            .write("out_depth", depth);
        if let Some(m) = raster.meshes {
            for (name, buf) in MESH_BUFFER_NAMES.into_iter().zip(m) {
                res = res.read(name, buf);
            }
            if let Some((lod_tris, lod_first_tri, lod_parts)) = lod_buffers {
                res = res
                    .read("lod_triangles", lod_tris)
                    .read("lod_meshlet_first_tri", lod_first_tri);
                if let Some(parts) = lod_parts {
                    res = res.read("lod_meshlet_parts", parts);
                }
            }
        }
        if let Some([faces, edge_faces]) = mesh_faces {
            res = res
                .write("face_normals", faces)
                .write("edge_face_normals", edge_faces);
        }
        if let Some(p) = raster.patterns {
            res = res
                .read("mesh_pattern_first", p[0])
                .read("mesh_patterns", p[1]);
        }
        if let (Some(sk), Some(esk)) = (skins, edge_skins) {
            res = res
                .write("skins", sk)
                .write("edge_skins", esk);
            if self.has_skins {
                res = res.read("part_named", stage.part_named);
                for &(name, buf) in &stage.mesh_skin_buffers {
                    res = res.read(name, buf);
                }
            }
        }
        if let Some(wire) = wire {
            res = res.constants("cam", &cam).write("wire_coverage", wire);
        }
        res.threads(size);

        let eparams = EdgeIndirectParams {
            max_edges,
            surface_count: surf_count as u32,
            _pad: [0; 2],
            surface_families,
        };
        Bind::new(&mut passes, "fast indirect", &self.fast_indirect)
            .constants("eparams", &eparams)
            .read("edge_counter", edge_counter)
            .write("edge_indirect", edge_indirect)
            .threads([1, 1]);

        // 3. Indirect tile-compacted primary surface passes + indirect edge surface passes.
        let mut mesh_buffers = self.geometry.meshes();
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
        let (shown, edge_shown) = if !diagnostic || self.view == View::Normals || self.albedo_view {
            let shown = passes.temp_buffer("shown", FAST_SHOWN_BYTES * pixels);
            let edge_shown = passes.temp_buffer("edge shown", FAST_SHOWN_BYTES * u64::from(max_edges));
            if diagnostic {
                passes.fill(shown, 0);
                passes.fill(edge_shown, 0);
            }
            self.record_surfaces(
                &mut passes, &stage, rest, raster.now, raster.planes, raster.plane_count,
                hits, skins, &mesh_buffers, lod_buffers, raster.patterns,
                &piece_values, shown, overpaint_px, total_tiles, max_edges,
                Some((tile_lists, msaa_meta, tile_indirect)), None,
            );
            self.record_surfaces(
                &mut passes, &stage, rest, raster.now, raster.planes, raster.plane_count,
                edge_hits, edge_skins, &mesh_buffers, lod_buffers, raster.patterns,
                &piece_values, edge_shown, None, total_tiles, max_edges,
                None, Some((edge_counter, edge_pixels, edge_indirect)),
            );
            (shown, edge_shown)
        } else {
            // The clay and depth views do not read either surface binding.
            (hits, edge_hits)
        };

        if diagnostic {
            let views = self.views.as_ref().expect("view kernel initialized");
            let view_code = if self.albedo_view {
                crate::views::VIEW_ALBEDO_CODE
            } else {
                self.view as u32
            };
            let (picture, colour) = views.record(
                &mut passes,
                view_code,
                size,
                camera,
                crate::views::Samples {
                    hits,
                    edges: Some(crate::views::Edges { hits: edge_hits, msaa: msaa_meta }),
                    normals: (self.view == View::Normals || self.albedo_view)
                        .then_some([shown, edge_shown]),
                    wire,
                },
                write_layers,
            );
            let asked = self.geometry.end(&mut passes);
            let output = match self.pack_out.emit(&mut passes, picture, size)? {
                PackedTarget::Default(picture) => FastOutput::FullLayers(Layers {
                    colour: Some(passes.read_back(colour)),
                    picture: PackedTarget::Default(picture),
                    ids: Some(passes.read_back(ids)),
                    depth: Some(passes.read_back(depth)),
                }),
                PackedTarget::Rgba8(readback) => FastOutput::Rgba8(readback),
                target @ PackedTarget::GpuImage(_) => FastOutput::Packed(target),
            };
            let mut metadata = FrameMetadata::new(frame);
            metadata.tick = Some(open.0);
            metadata.frame_rate = Some(time.rate.parts());
            metadata.seed = Some(scene.seed);
            metadata.samples = Some(4);
            metadata.shot = Some(state.shot.to_string());
            self.cached_state = state_slot;
            return Ok(Started {
                frame: self.runner.start(passes).map_err(of_card)?,
                metadata,
                output,
                asked,
            });
        }

        // 4. Fused stylized shading + 4x MSAA composite, hardware RT shadows, bounce, sky and air.fog.
        let edge_light = passes.temp_buffer("edge light", 12 * u64::from(max_edges));
        let mean_image = passes.temp_image(
            "mean",
            ImageDesc::new(size[0], size[1], Format::Rgba16Float),
        );
        let linear = passes.temp_buffer("linear", if write_layers { 12 * pixels } else { 16 });
        let share = passes.temp_buffer("share", if has_style { 4 * pixels } else { 16 });
        let air = passes.temp_buffer("style air", if has_style { 16 * pixels } else { 16 });
        let dust = self
            .points
            .as_ref()
            .map(|points| {
                let depth = rendom_dust::RasterDepth {
                    hits,
                    edge_hits,
                    msaa_meta,
                };
                points.draw(
                    &mut passes,
                    &moment,
                    &self.geometry,
                    &self.look,
                    &stage,
                    &depth,
                )
            })
            .transpose()?;
        let film_shade_values = if scene.film.light.is_some() {
            stage.film_light
        } else {
            stage.film_air
        };
        let key_shafts = self.shaft_grid.as_ref().filter(|_| {
            stage.key_shafts && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let surface_bounce = self.bounce_tints.as_ref().filter(|_| {
            stage.bounce_objects > 0
                && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let has_unlit = (self.water_reflection || self.clear_screen) && raster.has_unlit;
        let soft_shadows = self.soft_shadows.as_ref().filter(|_| {
            stage.soft_shadows[0] != u32::MAX
                && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let forest_light = matches!(self.film.scene.film.forest, rendom_scene::Forest::Light);
        let runtime_shade_flags =
            (u32::from(forest_light) << 2) | (u32::from(self.froxel_air.is_some()) << 3);
        let sparams_primary = FastShadeParams {
            has_landed: u32::from(raster.has_landed),
            has_flying: u32::from(raster.has_flying),
            planes: raster.plane_count,
            foggy: u32::from(stage.foggy),
            edge_mode: runtime_shade_flags,
            max_edges,
            shaft_grid: u32::from(key_shafts.is_some()),
            has_unlit: u32::from(has_unlit),
            surface_bounce: u32::from(surface_bounce.is_some()),
            indirect: u32::from(stage.indirect),
            soft_shadows: soft_shadows.map_or([u32::MAX; 2], |_| stage.soft_shadows),
            shadow_carriers: soft_shadows.map_or([0; 2], |_| stage.shadow_carriers),
        };
        let shaft_columns = if let Some([march, filter]) = key_shafts {
            let size = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(size[0]) * u64::from(size[1]) * 2 * SHAFT_COLUMN_BYTES;
            let raw = passes.temp_buffer("shaft columns", bytes);
            let filtered = passes.temp_buffer("filtered shaft columns", bytes);
            Bind::new(&mut passes, "fast shaft march", march)
                .constants("frame", &stage.frame)
                .constants("sparams", &sparams_primary)
                .fog_wind(stage.fog_wind)
                .read("hits", hits)
                .read("stage", stage.stage)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .cut_rays(&raster)
                .read("film_values", stage.film_air)
                .write("shaft_output", raw)
                .threads(size);
            Bind::new(&mut passes, "fast shaft filter", filter)
                .constants("frame", &stage.frame)
                .read("shaft_input", raw)
                .write("shaft_output", filtered)
                .threads(size);
            filtered
        } else {
            hits // No reads of the shaft binding when the grid is inactive.
        };
        let cold_columns = if let Some([bounds, march]) =
            self.cold_columns.as_ref().filter(|_| stage.cold_fog)
        {
            let size = size.map(|n| n.div_ceil(4));
            let ground = passes.temp_buffer("cold fog ground bounds", 12 * 12 * 8);
            let columns =
                passes.temp_buffer("cold fog columns", u64::from(size[0]) * u64::from(size[1]) * 32);
            Bind::new(&mut passes, "fast cold bounds", bounds)
                .constants("frame", &stage.frame)
                .fog_wind(stage.fog_wind)
                .read("stage", stage.stage)
                .write("coarse_out", ground)
                .threads([12, 12]);
            Bind::new(&mut passes, "fast cold march", march)
                .constants("frame", &stage.frame)
                .fog_wind(stage.fog_wind)
                .read("stage", stage.stage)
                .read("hits", hits)
                .read("coarse_in", ground)
                .write("cold_output", columns)
                .threads(size);
            columns
        } else {
            hits
        };
        let reflection_view = (hits, shown);
        let tints = if let Some(collect) = surface_bounce {
            let tints = passes.temp_buffer("bounce tints", 32 * u64::from(stage.bounce_objects));
            passes.fill(tints, 0);
            Bind::new(&mut passes, "fast bounce tints", collect)
                .constants("frame", &stage.frame)
                .read("hits", hits)
                .read("shown", shown)
                .read("names", stage.named)
                .update("bounce_tints", tints)
                .threads(size.map(|n| n.div_ceil(4)));
            tints
        } else {
            stage.named
        };
        let lg_binding = match &mut self.light_grid {
            Some(lg) => Some(lg.prepare_frame(
                self.pack_out.gpu(),
                &mut passes,
                self.film.scene,
                self.film.folder,
                state.camera.pos,
                &stage.lamp_looks,
            )?),
            None => None,
        };
        let bounce_columns = if stage.indirect {
            let [trace, filter] = &self.bounce_columns;
            let grid = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(grid[0]) * u64::from(grid[1]) * BOUNCE_SAMPLE_BYTES;
            let sampled = passes.temp_buffer("bounce samples", bytes);
            let across = passes.temp_buffer("bounce horizontal", bytes);
            let filtered = passes.temp_buffer("filtered bounce", bytes);
            let mut trace = Bind::new(&mut passes, "fast bounce trace", trace)
                .constants("frame", &stage.frame)
                .constants("sparams", &sparams_primary)
                .fog_wind(stage.fog_wind)
                .read("hits", hits)
                .read("shown", shown)
                .read("stage", stage.stage)
                .read("lamps", stage.lamps)
                .read("spots", stage.spots)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .read("bounce_tints", tints)
                .read("refl_view_hits", hits)
                .read("refl_view_surfaces", shown)
                .reflection_geometry(&raster, &stage, has_unlit)
                .cut_rays(&raster);
            if let Some([faces, _]) = mesh_faces {
                trace = trace.read("face_normals", faces);
            }
            if let Some(ref lg) = lg_binding {
                trace.pass = light_grid::bind_light_grid_read(trace.pass, trace.kernel, lg);
            }
            trace
                .write("bounce_out", sampled)
                .threads(grid);
            for (axis, (input, output)) in
                [(sampled, across), (across, filtered)].into_iter().enumerate()
            {
                let params = FastShadeParams {
                    edge_mode: axis as u32,
                    ..sparams_primary
                };
                Bind::new(&mut passes, "fast bounce filter", filter)
                    .constants("frame", &stage.frame)
                    .constants("sparams", &params)
                    .read("hits", hits)
                    .read("bounce_in", input)
                    .write("bounce_out", output)
                    .threads(grid);
            }
            filtered
        } else {
            stage.named
        };
        let area_visibility = if let Some([trace, filter]) = soft_shadows {
            let grid = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(grid[0]) * u64::from(grid[1]) * SOFT_SHADOW_SAMPLE_BYTES;
            let sampled = passes.temp_buffer("area shadow samples", bytes);
            let across = passes.temp_buffer("area shadow horizontal", bytes);
            let filtered = passes.temp_buffer("area shadow filtered", bytes);
            let mut area_trace = Bind::new(&mut passes, "fast area shadow trace", trace)
                .constants("frame", &stage.frame)
                .constants("sparams", &sparams_primary)
                .read("hits", hits)
                .read("stage", stage.stage)
                .read("lamps", stage.lamps)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .cut_rays(&raster);
            if let Some([faces, _]) = mesh_faces {
                area_trace = area_trace.read("face_normals", faces);
            }
            area_trace.write("area_out", sampled).threads(grid);
            for (axis, (input, output)) in
                [(sampled, across), (across, filtered)].into_iter().enumerate()
            {
                let params = FastShadeParams {
                    edge_mode: axis as u32,
                    ..sparams_primary
                };
                Bind::new(&mut passes, "fast area shadow filter", filter)
                    .constants("frame", &stage.frame)
                    .constants("sparams", &params)
                    .read("hits", hits)
                    .read("area_in", input)
                    .write("area_out", output)
                    .threads(grid);
            }
            filtered
        } else {
            hits
        };
        let froxel_out = match &self.froxel_air {
            Some(froxel) => froxel.record(
                &mut passes,
                self.film.scene,
                &self.film.time.strikes,
                &self.geometry,
                state,
                size,
                cam.forward,
                &cam,
                &stage,
                &raster,
                hits,
                &sparams_primary,
                lg_binding.as_ref(),
            )?,
            None => self
                .froxel_dummy
                .as_ref()
                .expect("froxel dummy allocated when froxel_air is None")
                .outputs(&mut passes),
        };
        let shade_kernels = if self.view == View::Light {
            self.light_shade.as_ref().expect("light view kernels initialized")
        } else {
            &self.shade
        };
        // Run edge shading first (indirectly) so primary shading fuses 4x MSAA composite + dust directly into Rgba16Float mean_image.
        let shade_passes = [
            (
                1usize,
                "fast shade edge",
                edge_hits,
                edge_shown,
                edge_skins,
            ),
            (0usize, "fast shade", hits, shown, skins),
        ];
        let primary_hits = hits;
        for (i, name, hits, shown, skins) in shade_passes {
            let params = FastShadeParams {
                edge_mode: runtime_shade_flags
                    | if i == 1 {
                        1
                    } else {
                        u32::from(write_layers) | (u32::from(has_style) << 1)
                    },
                ..sparams_primary
            };
            let mut shade = Bind::new(&mut passes, name, &shade_kernels[i])
                .constants("frame", &stage.frame)
                .fog_wind(stage.fog_wind)
                .constants("sparams", &params)
                .read("hits", hits)
                .read("primary_hits", primary_hits)
                .read("named", stage.named)
                .read("shown", shown)
                .read("now", raster.now)
                .read("stage", stage.stage)
                .read("shaft_columns", shaft_columns)
                .read("cold_columns", cold_columns)
                .read("bounce_columns", bounce_columns)
                .read("area_visibility", area_visibility)
                .read("lamps", stage.lamps)
                .read("briefs", stage.briefs)
                .read("clusters", stage.clusters)
                .read("spots", stage.spots)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("shape_rows", stage.shape_rows)
                .read("shape_faces", stage.shape_faces)
                .read("film_values", film_shade_values)
                .cut_rays(&raster);
            if i == 1 {
                shade = shade
                    .read("edge_counter", edge_counter)
                    .read("edge_pixels", edge_pixels)
                    .write("out_light", edge_light);
            } else {
                shade = shade
                    .read("msaa_meta", msaa_meta)
                    .read("edge_light", edge_light)
                    .write("mean_image", mean_image)
                    .write("linear_out", linear)
                    .write("out_share", share)
                    .write("out_air", air);
                if let Some([low, high]) = dust {
                    shade = shade.read("dust_low", low).read("dust_high", high);
                }
            }
            if self.water_reflection || self.clear_screen {
                shade = shade
                    .reflection_geometry(&raster, &stage, has_unlit)
                    .read("refl_view_hits", reflection_view.0)
                    .read("refl_view_surfaces", reflection_view.1);
            }
            if let Some(faces) = mesh_faces {
                shade = shade.read("face_normals", faces[i]);
            }
            if let Some(skins) = skins {
                shade = shade.read("skins", skins);
                for &(name, buf) in mesh_buffers.iter().chain(&stage.mesh_skin_buffers) {
                    shade = shade.read(name, buf);
                }
            }
            shade.pass = air::bind_froxel_read(shade.pass, shade.kernel, &froxel_out);
            if let Some(ref lg) = lg_binding {
                shade.pass = light_grid::bind_light_grid_read(shade.pass, shade.kernel, lg);
            }
            if i == 1 {
                shade.dispatch_indirect(edge_indirect, 0);
            } else {
                shade.threads(size);
            }
        }

        if let Some(ref foliage) = self.foliage {
            let style_targets = self.last.as_ref().map(|_| (shown, linear, share, air));
            foliage.record(&mut passes, &moment, size, hits, mean_image, style_targets);
        }

        // 5. 3-Ring Rgba16Float Combined Bloom -> Hardware-Sampled Fast Finish (skipped when style doesn't read finished_colour).
        let need_base_finish = self.last.as_ref().map_or(true, |last| last.wants_colour());
        let bloom_res = need_base_finish
            .then(|| self.look.fast_bloom_combined(&mut passes, mean_image, stage.post, size, frame));

        let asked = self.geometry.end(&mut passes);
        let output = if let Some(last) = &self.last {
            let share_buf = share;
            let air_buf = air;
            let finished_colour = bloom_res.map(|(glow, small)| {
                self.look.fast_finish_rgb32f_combined(
                    &mut passes,
                    mean_image,
                    glow,
                    stage.post,
                    size,
                    small,
                    frame,
                )
            });
            let even = time.rate.frame_to_tick(i64::from(frame & !1));
            let held = match state_at(scene, &time.strikes, even) {
                Ok(s) if s.shot == state.shot => s,
                Ok(_) => state.clone(),
                Err(error) if error.code == "clock.outside" => state.clone(),
                Err(error) => return Err(error),
            };
            if use_u8 && out_mode != PictureOut::GpuImage {
                let rgba8 = last.finish_fast_u8(
                    &mut passes,
                    hits,
                    shown,
                    raster.now,
                    stage.named,
                    stage.frame.objects,
                    finished_colour,
                    linear,
                    share_buf,
                    air_buf,
                    overpaint_px,
                    rest,
                    state,
                    &held,
                    size,
                    frame,
                )?;
                FastOutput::Rgba8(passes.read_back(rgba8))
            } else {
                let styled = last.finish_fast(
                    &mut passes,
                    hits,
                    shown,
                    raster.now,
                    stage.named,
                    stage.frame.objects,
                    finished_colour,
                    linear,
                    share_buf,
                    air_buf,
                    overpaint_px,
                    rest,
                    state,
                    &held,
                    size,
                    frame,
                )?;
                match self.pack_out.emit(&mut passes, styled.picture, size)? {
                    PackedTarget::Default(picture) => FastOutput::FullLayers(Layers {
                        colour: Some(passes.read_back(styled.linear)),
                        picture: PackedTarget::Default(picture),
                        ids: Some(passes.read_back(ids)),
                        depth: Some(passes.read_back(depth)),
                    }),
                    PackedTarget::Rgba8(rb) => FastOutput::Rgba8(rb),
                    target @ PackedTarget::GpuImage(_) => FastOutput::Packed(target),
                }
            }
        } else {
            let (glow, small) = bloom_res.expect("bloom computed when no style is active");
            if out_mode == PictureOut::GpuImage {
                let picture = self.look.fast_finish_rgb32f_combined(
                    &mut passes,
                    mean_image,
                    glow,
                    stage.post,
                    size,
                    small,
                    frame,
                );
                FastOutput::Packed(self.pack_out.emit(&mut passes, picture, size)?)
            } else if use_u8 {
                let rgba8 = passes.temp_buffer("picture rgba8", 4 * pixels);
                let f = FinishU8Params {
                    size,
                    small_size: small,
                    frame,
                    share: 1.0,
                    way: 0,
                };
                Bind::new(&mut passes, "finish u8", &self.finish_u8)
                    .constants("finish", &f)
                    .read("post", stage.post)
                    .read("picture", mean_image)
                    .read("glow", glow)
                    .sampler("linear_sampler", rendom_gpu::Filter::Linear)
                    .write("result_rgba8", rgba8)
                    .threads(size);
                FastOutput::Rgba8(passes.read_back(rgba8))
            } else {
                let picture = self.look.fast_finish_rgb32f_combined(
                    &mut passes,
                    mean_image,
                    glow,
                    stage.post,
                    size,
                    small,
                    frame,
                );
                FastOutput::FullLayers(Layers {
                    colour: Some(passes.read_back(linear)),
                    picture: PackedTarget::Default(passes.read_back(picture)),
                    ids: Some(passes.read_back(ids)),
                    depth: Some(passes.read_back(depth)),
                })
            }
        };

        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(time.rate.parts());
        metadata.seed = Some(scene.seed);
        metadata.samples = Some(4);
        metadata.shot = Some(state.shot.to_string());
        self.cached_state = state_slot;
        Ok(Started {
            frame: self.runner.start(passes).map_err(of_card)?,
            metadata,
            output,
            asked,
        })
    }

    pub(crate) fn bake_light_zones(
        &mut self,
        frame: u32,
        zone_filter: Option<&str>,
    ) -> Result<Vec<light_grid::ZoneStatus>, Error> {
        let Some(ref lg) = self.light_grid else {
            return Ok(Vec::new());
        };
        let scene = self.film.scene;
        let time = self.film.time;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let state = state_at(scene, &time.strikes, open)?;
        let size = self.quality.size;
        let mut passes = Passes::new(format!("bake light {frame}"));
        let moment = Moment {
            film: self.film,
            state: &state,
            tick: card_tick(open)?,
            frame,
            sample: 0,
            size,
        };
        let rest = passes.buffer(&self.world.rest);
        let rows = self.world.rows;
        let values_now = self.values.bind(&mut passes);
        let now = passes.temp_buffer("bake pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let pieces = Pieces {
            rest,
            now,
            rows,
            values: &values_now,
        };
        for mover in &self.movers {
            mover.record(&mut passes, pieces, &moment)?;
        }
        self.geometry.begin(&mut passes, self.film, open, open)?;
        self.geometry.set_fast_mode(true, self.water_reflection);
        self.geometry.build(&mut passes, pieces, &moment)?;
        let raster = self.geometry.raster_data(&mut passes);
        let piece_values: Vec<(String, BufferId)> = values_now
            .iter()
            .map(|v| (buffer_name(&v.name), v.buffer))
            .chain(
                self.values
                    .copy_rows(&mut passes)
                    .map(|rows| (COPY_ROWS.to_owned(), rows)),
            )
            .collect();
        let (dots, shown) = self.pictures.dots(scene, &time.strikes, open)?;
        let texels = (!dots.is_empty()).then(|| {
            let all: Vec<u32> = dots.iter().flat_map(|d| &d.texels).copied().collect();
            let texels = passes.temp_buffer("pictures", 4 * all.len() as u64);
            passes.upload(texels, &all);
            texels
        });
        let look_moment = rendom_look::Moment {
            hanging_lights: self.geometry.hanging_lights(),
            state: &state,
            tick: moment.tick,
            frame,
            sample: 0,
            size,
            pieces: &piece_values,
            pictures: rendom_look::Pictures {
                texels,
                shown: &shown,
            },
        };
        let stage = self.look.fast_stage(&mut passes, &look_moment, rest)?;
        let sparams = FastShadeParams {
            has_landed: u32::from(raster.has_landed),
            has_flying: u32::from(raster.has_flying),
            planes: raster.plane_count,
            foggy: u32::from(stage.foggy),
            edge_mode: 0,
            max_edges: 0,
            shaft_grid: 0,
            has_unlit: 0,
            surface_bounce: 1,
            indirect: 1,
            soft_shadows: [u32::MAX; 2],
            shadow_carriers: [0; 2],
        };

        let mut pending: Vec<(
            String,
            std::path::PathBuf,
            light_grid::BakedZoneMeta,
            Readback,
            Readback,
            Readback,
        )> = Vec::new();
        for zone in &scene.light_zones {
            if let Some(want_name) = zone_filter
                && zone.name.as_str() != want_name
            {
                continue;
            }
            let (meta, sh_buf, off_buf, vis_buf) =
                lg.record_bake_zone(&mut passes, scene, zone, &stage, &raster, rest, &sparams);
            let rb_sh = passes.read_back(sh_buf);
            let rb_off = passes.read_back(off_buf);
            let rb_vis = passes.read_back(vis_buf);
            let path = light_grid::zone_cache_path(self.film.folder, zone);
            pending.push((zone.name.as_str().to_owned(), path, meta, rb_sh, rb_off, rb_vis));
        }

        let asked = self.geometry.end(&mut passes);
        if !pending.is_empty() {
            let started = self.runner.start(passes).map_err(of_card)?;
            let done = self.runner.finish(started).map_err(of_card)?;
            if let Some(asked) = asked {
                let _ = self.geometry.finish(&done, asked)?;
            }
            for (name, path, meta, rb_sh, rb_off, rb_vis) in pending {
                let sh: Vec<[u32; 4]> =
                    bytemuck::cast_slice(done.bytes(rb_sh).map_err(of_card)?).to_vec();
                let offsets: Vec<[f32; 4]> =
                    bytemuck::cast_slice(done.bytes(rb_off).map_err(of_card)?).to_vec();
                let vis: Vec<u32> =
                    bytemuck::cast_slice(done.bytes(rb_vis).map_err(of_card)?).to_vec();
                let baked = light_grid::BakedZoneData {
                    digest: meta.digest,
                    box_min: meta.box_min,
                    box_max: meta.box_max,
                    dims: meta.dims,
                    spacing: meta.spacing,
                    fade: meta.fade,
                    max_dist: meta.max_dist,
                    sh,
                    offsets,
                    vis,
                };
                light_grid::write_rlight(&path, &baked)?;
                if let Some(ref mut lg_mut) = self.light_grid {
                    lg_mut.insert_baked(&name, baked);
                }
            }
        }
        Ok(light_grid::check_light_zones(scene, self.film.folder))
    }

    pub(crate) fn finish(&mut self, started: Started) -> Result<Drawn, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        let rays = match started.asked {
            Some(asked) => self.geometry.finish(&done, asked)?,
            None => rendom_geometry::Counts::default(),
        };
        let (frame, picture) = match started.output {
            FastOutput::Rgba8(rb) => {
                let bytes = done.bytes(rb).map_err(of_card)?;
                let pixels = (self.quality.size[0] * self.quality.size[1]) as usize;
                let mut rgb = Vec::with_capacity(pixels * 3);
                for chunk in bytes.chunks_exact(4) {
                    rgb.push(chunk[0]);
                    rgb.push(chunk[1]);
                    rgb.push(chunk[2]);
                }
                let extent = Extent2D::new(self.quality.size[0], self.quality.size[1])
                    .map_err(of_image)?;
                let picture = Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb)
                    .map_err(of_image)?;
                let frame = Frame::from_color(started.metadata, picture.clone()).map_err(of_image)?;
                (frame, picture)
            }
            FastOutput::Packed(_) => {
                return Err(Error::new(
                    rendom_core::Failure::Usage,
                    "render.picture_out",
                    "finish() cannot be called when PictureOut::GpuImage is active",
                    "call finish_gpu_image() instead",
                ));
            }
            FastOutput::FullLayers(layers) => {
                pack(&done, layers, started.metadata, self.quality.size)?
            }
        };
        Ok(Drawn {
            frame,
            picture,
            report: done.report,
            rays,
            remembered: Remembered::default(),
            focus_off: None,
        })
    }

    pub(crate) fn finish_gpu_image(
        &mut self,
        started: Started,
    ) -> Result<(rendom_gpu::Image, rendom_graph::Report), Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        let FastOutput::Packed(target) = started.output else {
            return Err(Error::new(
                rendom_core::Failure::Usage,
                "render.picture_out",
                "finish_gpu_image requires set_picture_out(PictureOut::GpuImage) before start()",
                "call renderer.set_picture_out(PictureOut::GpuImage) before starting frames",
            ));
        };
        let img = take_gpu_image(target)?;
        Ok((img, done.report))
    }

    pub(crate) fn finish_rgba8(
        &mut self,
        started: Started,
        out: &mut Vec<u8>,
    ) -> Result<rendom_graph::Report, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        let FastOutput::Rgba8(rb) = started.output else {
            return Err(Error::new(
                rendom_core::Failure::Usage,
                "render.picture_out",
                "finish_rgba8 requires set_picture_out(PictureOut::Rgba8) before start()",
                "call renderer.set_picture_out(PictureOut::Rgba8) before starting frames",
            ));
        };
        let bytes = done.bytes(rb).map_err(of_card)?;
        let used = self.quality.size[0] as usize * self.quality.size[1] as usize * 4;
        out.clear();
        out.extend_from_slice(&bytes[..used]);
        Ok(done.report)
    }
}

fn resolve_source(shaders: &Shaders, copy_bits: u32, geometry: &Geometry, skins: bool) -> ShaderSource {
    let source = with_library(shaders.engine("fast/resolve_hits.slang"))
        .define("MESHES", u32::from(geometry.has_meshes()))
        .define("SKINS", u32::from(skins))
        .define("PATTERNS", u32::from(geometry.has_mesh_patterns()))
        .define("LOD_MESHLETS", u32::from(geometry.has_lod_meshlets()))
        .define("LOD_PARTS", u32::from(geometry.has_lod_parts()));
    if copy_bits == 0 { source } else { source.define("COPY_BITS", copy_bits) }
}

#[allow(clippy::too_many_arguments)]
fn shade_sources(
    shaders: &Shaders,
    look: &Look<'_>,
    meshes: bool,
    skins: bool,
    cuts: bool,
    water: bool,
    clear_screen: bool,
    points: bool,
    froxel_spot_beams: bool,
    use_light_grid: bool,
) -> [ShaderSource; 2] {
    let base = shaders
        .engine("fast/shade.slang")
        .define("MESHES", u32::from(meshes))
        .define("SKINS", u32::from(skins))
        .define("CUTS", u32::from(cuts))
        .define("KEY_SHAFT_GRID", u32::from(look.fast_key_shafts()))
        .define("COLD_COLUMNS", u32::from(look.fast_cold_fog()))
        .define("WATER_REFLECTION", u32::from(water))
        .define("CLEAR_SCREEN_TRACE", u32::from(clear_screen))
        .define("SOFT_SHADOWS", u32::from(look.fast_soft_shadows()))
        .define("FROXEL_SPOT_BEAMS", u32::from(froxel_spot_beams))
        .define("USE_LIGHT_GRID", u32::from(use_light_grid));
    let mut primary = base.clone();
    if points {
        primary = primary
            .define("POINTS", 1)
            .include_dir(rendom_dust::SLANG_FOLDER);
    }
    // EDGE_PASS=1 never reads POINTS (only primary composites dust).
    [primary, base]
}
