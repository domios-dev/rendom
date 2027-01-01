//! Vulkan 1.3 dynamic-rendering 4x MSAA hardware rasterizer + 1-ray `VK_KHR_ray_query` shadow/bounce
//! stylized fast path (`Way::Fast`).
//!
//! Keeps the path tracer (`Way::Full`) 100% untouched while evaluating exact `STYLE.md` / `Look`
//! materials (`material.film`, `looks.<name>.values`, `material.plain/slate/honey/rock/water/pane/metal/screen/mesh`),
//! hardware RT shadows, light spill/bounce, sky, `air.fog`, and 3-ring bloom at >= 100 fps (1080p).

mod air;
mod finish;
mod foliage;
mod instances;
mod kernels;
mod light;
pub mod light_grid;
mod mirrors;
mod mould;
mod surfaces;

use self::air::Air;
use self::finish::{FastOutput, Finish};
use self::foliage::FastFoliage;
use self::kernels::ShaderBatch;
use self::light::Light;
use self::mirrors::Mirrors;
pub use self::surfaces::FastLodStats;
use self::surfaces::{DEFAULT_MAX_PIXEL_ERROR, Surfaces};
use crate::cache::{Cache, CacheStats};
use crate::error::of_card;
use crate::frame::outside;
use crate::names::names;
use crate::pack_out::{PackOutput, PictureOut};
use crate::parts::{Film, Geometry as _, Moment, Mover, Pieces, World, card_tick};
use crate::pictures::Pictures;
use crate::points::{self, FastPoints};
use crate::quality::Quality;
use crate::shaders::{Cost, Shaders};
use crate::simple::geometry::Geometry;
use crate::simple::mover;
use crate::values::{COPY_ROWS, Values, buffer_name};
use crate::{View, views::Views};
use rendom_core::{Digest, Error, PieceNow};
use rendom_geometry::{Now, RasterData};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Graph as Passes, Id, PassBuilder, Runner};
use rendom_graph::start_trace::{self, Phase};
use rendom_image::FrameMetadata;
use rendom_look::{FastStage, Look, asks_for_skins};
use rendom_scene::FrameState;
use rendom_shader::ShaderSource;
use rendom_sim::Bake;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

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
    surfaces: Surfaces,
    light: Light,
    mirrors: Mirrors,
    air: Air,
    finish: Finish<'a>,
    shaders: Vec<(String, Digest)>,
    costs: Vec<Cost>,
    warnings: Vec<rendom_shader::Diagnostic>,
    kernels: Vec<Kernel>,
    waited: Duration,
    caches: Vec<Bake>,
    pictures: Arc<Pictures>,
    open_stats: CacheStats,
    /// Cached `FrameState` updated in place per frame to avoid re-cloning constant tracks on every frame.
    cached_state: Option<FrameState>,
    view: View,
}

struct PreparedFrame {
    rest: BufferId,
    raster: RasterData,
    stage: FastStage,
    piece_values: Vec<(String, BufferId)>,
}

struct FrameData<'a> {
    moment: &'a Moment<'a>,
    raster: &'a RasterData,
    stage: &'a FastStage,
    rest: BufferId,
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
        let mut world = World::for_film(&shaders, film)?;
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
                        [
                            (sum[0] * inv) as f32,
                            (sum[1] * inv) as f32,
                            (sum[2] * inv) as f32,
                        ],
                    ));
                }
            }
        }
        let look_film = rendom_look::Film {
            resolved: Some(film),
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

        let has_meshes = geometry.has_meshes();
        let has_cuts = geometry.has_cuts();
        let raster_sources = surfaces::RasterSources::new(&shaders, has_cuts);
        let has_skins = has_meshes && asks_for_skins(scene);
        let has_patterns = has_meshes && geometry.has_mesh_patterns();
        let has_lod_meshlets = geometry.has_lod_meshlets();
        let has_lod_parts = geometry.has_lod_parts();

        let (resolve_src, indirect_src, surf_specs) = surfaces::surface_sources(
            &shaders,
            &look,
            &geometry,
            has_skins,
            has_patterns,
            has_lod_meshlets,
            has_lod_parts,
        )?;
        let key_shafts = look.fast_key_shafts();
        let cold_columns = look.fast_cold_fog();
        let volumetric_air = rendom_look::uses_volumetric_air(scene);
        // Key spot-beam shader support only by whether spotlights exist, not volumetric_air,
        // so toggling fog.froxel never recompiles shade.slang (gated at runtime by hasFroxelAir()).
        let has_spot_beams = scene
            .looks
            .values()
            .any(|l| l.kind.as_str() == "light.spot");
        let use_light_grid = !scene.light_zones.is_empty();
        let water_reflection = surf_specs.iter().any(|spec| spec.pass == "surface.water");
        let clear_screen = look.fast_clear_screen();
        let need_refl = water_reflection || clear_screen;
        geometry.set_skip_unlit(!need_refl);
        let surface_bounce = look.fast_surface_bounce();
        let soft_shadows = look.fast_soft_shadows();
        let mut batch = ShaderBatch::with_capacity(5 + surf_specs.len() * 2);
        batch.push("resolve hits", resolve_src);
        batch.push("fast indirect", indirect_src);
        light::shade_sources(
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
            &mut batch,
        )?;
        finish::push_sources(&shaders, &mut batch);
        air::column_sources(&shaders, &look, key_shafts, cold_columns, &mut batch)?;
        mirrors::push_sources(
            &shaders,
            &look,
            surface_bounce,
            use_light_grid,
            has_meshes,
            &mut batch,
        );
        light::shadow_sources(
            &shaders,
            &look,
            soft_shadows,
            has_meshes,
            has_cuts,
            &mut batch,
        );
        if volumetric_air {
            air::FroxelAir::push_sources(
                &shaders,
                &look,
                use_light_grid,
                has_spot_beams,
                &mut batch,
            )?;
        }
        if use_light_grid {
            light_grid::LightGrid::push_sources(&shaders, &look, &mut batch)?;
        }
        if built_instances.is_some() {
            instances::BuiltInstances::push_sources(&shaders, &mut batch);
        }
        surfaces::push_sources(&surf_specs, &mut batch);

        let last_sources = finish::style_sources(look_film, has_overpaint)?;
        let ribbon_sources = volumetric_air.then(|| air::FroxelAir::ribbon_sources(&shaders));

        // Precompile ALL remaining shaders in ONE parallel wave (heaviest first: shade, style, then all others).
        let mut unified: Vec<&ShaderSource> =
            Vec::with_capacity(batch.sources().len() + last_sources.len() + 12);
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
        raster_sources.extend(&mut unified);
        shaders.ahead(&unified);

        let last = finish::compile_style(look_film, &geometry, has_overpaint, &mut shaders, gpu)?;
        let surfaces::RasterPipelines {
            pipe_mesh,
            pipe_mesh_instanced,
            pipe_mesh_cutout,
            pipe_mesh_instanced_cutout,
            pipe_mesh_lod,
            pipe_boxes,
            pipe_planes,
        } = raster_sources.compile(&mut shaders, gpu)?;

        let mut compiled = batch.compile(&mut shaders)?;
        let resolve_hits = compiled.take("resolve hits");
        let fast_indirect = compiled.take("fast indirect");
        let shade = [compiled.take("shade primary"), compiled.take("shade edge")];
        let finish_u8 = compiled.take("finish u8");
        let shaft_grid =
            key_shafts.then(|| [compiled.take("shaft march"), compiled.take("shaft filter")]);
        let cold_columns =
            cold_columns.then(|| [compiled.take("cold bounds"), compiled.take("cold march")]);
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
                Some(air::FroxelAir::init(
                    gpu,
                    &mut shaders,
                    &look,
                    scene,
                    film.folder,
                    &mut compiled,
                )?),
                None,
            )
        } else {
            (None, Some(air::FroxelDummy::new(gpu)?))
        };
        let light_grid = use_light_grid.then(|| light_grid::LightGrid::take_kernels(&mut compiled));
        let (instances, skip_rows, surfaces, piece_values) =
            surfaces::take_surfaces(&mut compiled, built_instances, foliage.as_ref(), surf_specs);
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
            surfaces: Surfaces {
                pipe_mesh,
                pipe_mesh_instanced,
                pipe_mesh_cutout,
                pipe_mesh_instanced_cutout,
                pipe_mesh_lod,
                pipe_boxes,
                pipe_planes,
                resolve_hits,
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
                wire_resolve: None,
            },
            light: Light {
                shade,
                light_grid,
                has_spot_beams,
                soft_shadows,
                points,
                light_shade: None,
            },
            mirrors: Mirrors {
                water_reflection,
                clear_screen,
                bounce_tints,
                bounce_columns,
            },
            air: Air {
                shaft_grid,
                cold_columns,
                froxel_air,
                froxel_dummy,
            },
            finish: Finish {
                last,
                finish_u8,
                picture_only: false,
                pack_out: PackOutput::new(gpu),
                albedo_view: false,
                views: None,
            },
            shaders: shaders.files(),
            costs,
            warnings: shaders.warnings().to_vec(),
            kernels: shaders.kernels(),
            waited,
            caches: baked.bakes().to_vec(),
            pictures,
            open_stats,
            cached_state: None,
            view: View::Film,
        })
    }

    pub(crate) fn set_view(&mut self, view: View) -> Result<(), Error> {
        if view != View::Film {
            let objects = self
                .film
                .scene
                .objects
                .iter()
                .chain(self.film.scene.models.values().flatten());
            if let Some(object) = objects.into_iter().find(|object| {
                matches!(
                    object.build,
                    rendom_scene::Build::Field { .. } | rendom_scene::Build::Letters { .. }
                ) || !object.shapes().1.is_empty()
            }) {
                return Err(Error::new(
                    rendom_core::Failure::Refused,
                    "render.view_requires_baked_field",
                    format!(
                        "Fast cannot show the {view} view with the unbaked form {}",
                        object.name
                    ),
                    format!(
                        "use --quality draft, or convert the form with rendom bake form {}",
                        object.name
                    ),
                ));
            }
        }
        let gpu = self.finish.pack_out.gpu();
        match view {
            View::Film => {}
            View::Clay | View::Depth | View::Normals | View::Wire => {
                if self.finish.views.is_none() {
                    self.finish.views = Some(Views::new(gpu, self.film, &self.world, true)?);
                }
                if view == View::Wire && self.surfaces.wire_resolve.is_none() {
                    let mut shaders = Shaders::new(gpu, self.film.folder);
                    let source = surfaces::resolve_source(
                        &shaders,
                        self.look.fast_copy_bits(),
                        &self.geometry,
                        self.surfaces.has_skins,
                    )
                    .define("WIRE_VIEW", 1);
                    self.surfaces.wire_resolve = Some(shaders.kernel(&source)?);
                }
            }
            View::Light => {
                if self.light.light_shade.is_none() {
                    let mut shaders = Shaders::new(gpu, self.film.folder);
                    let [primary_tpl, edge_tpl] = light::shade_templates(
                        &shaders,
                        &self.look,
                        self.geometry.has_meshes(),
                        self.surfaces.has_skins,
                        self.geometry.has_cuts(),
                        self.mirrors.water_reflection,
                        self.mirrors.clear_screen,
                        self.light.points.is_some(),
                        self.light.has_spot_beams,
                        self.light.light_grid.is_some(),
                    );
                    let primary = self
                        .look
                        .fast_shade_sources(primary_tpl.define("LIGHT_VIEW", 1))?[0]
                        .clone();
                    let edge = self
                        .look
                        .fast_shade_sources(edge_tpl.define("LIGHT_VIEW", 1))?[1]
                        .clone();
                    let mut batch = ShaderBatch::with_capacity(2);
                    batch.push("light view primary", primary);
                    batch.push("light view edge", edge);
                    let mut kernels = batch.compile(&mut shaders)?;
                    self.light.light_shade = Some([
                        kernels.take("light view primary"),
                        kernels.take("light view edge"),
                    ]);
                }
            }
        }
        self.view = view;
        self.finish.albedo_view = false;
        Ok(())
    }

    pub(crate) fn set_albedo_view(&mut self, on: bool) -> Result<(), Error> {
        if on && self.finish.views.is_none() {
            let gpu = self.finish.pack_out.gpu();
            self.finish.views = Some(Views::new(gpu, self.film, &self.world, true)?);
        }
        self.finish.albedo_view = on;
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
        self.finish.picture_only = on;
    }

    pub(crate) fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        self.finish.pack_out.set_mode(mode, self.quality.size)
    }

    pub(crate) fn set_meshlet_lod(&mut self, on: bool) {
        self.surfaces.meshlet_lod = on;
    }

    pub(crate) fn lod_stats(&self) -> FastLodStats {
        self.surfaces.last_lod_stats
    }

    fn prepare_frame(
        &mut self,
        passes: &mut Passes,
        moment: &Moment<'_>,
        open: rendom_core::Tick,
    ) -> Result<PreparedFrame, Error> {
        let layout = start_trace::scope(Phase::Layout);
        let Film { scene, time, .. } = moment.film;
        let rest = passes.buffer(&self.world.rest);
        let rows = self.world.rows;
        let values_now = self.values.bind(passes);
        let now = passes.temp_buffer("pieces now", size_of::<PieceNow>() as u64 * u64::from(rows));
        passes.fill(now, 0);
        let pieces = Pieces {
            rest,
            now,
            rows,
            values: &values_now,
        };
        for mover in &self.movers {
            mover.record(passes, pieces, moment)?;
        }
        self.geometry.begin(passes, self.film, open, open)?;
        self.geometry.set_fast_mode(
            true,
            self.mirrors.water_reflection || self.mirrors.clear_screen,
        );
        self.geometry.build(passes, pieces, moment)?;
        let raster = self
            .geometry
            .raster_data_skip(passes, &self.surfaces.skip_rows);
        drop(layout);

        let piece_values: Vec<(String, BufferId)> = values_now
            .iter()
            .map(|v| (buffer_name(&v.name), v.buffer))
            .chain(
                self.values
                    .copy_rows(passes)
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
            state: moment.state,
            tick: moment.tick,
            frame: moment.frame,
            sample: 0,
            size: moment.size,
            pieces: &piece_values,
            pictures: rendom_look::Pictures {
                texels,
                shown: &shown,
            },
        };
        let stage = self.look.fast_stage(passes, &look_moment, rest)?;
        Ok(PreparedFrame {
            rest,
            raster,
            stage,
            piece_values,
        })
    }

    pub(crate) fn start(&mut self, frame: u32) -> Result<Started, Error> {
        let phase = start_trace::scope(Phase::State);
        let Film { scene, time, .. } = self.film;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let mut state_slot = self.cached_state.take();
        if let Some(ref mut cached) = state_slot {
            self.film.update_state_at(open, cached)?;
        } else {
            state_slot = Some(self.film.state_at(open)?);
        }
        let state = state_slot.as_ref().expect("state initialized");
        drop(phase);
        let _phase = start_trace::scope(Phase::Recording);
        let size = self.quality.size;
        let mut passes = Passes::new(format!("frame {frame}"));
        let moment = Moment {
            film: self.film,
            state: &state,
            tick: card_tick(open)?,
            frame,
            sample: 0,
            size,
        };

        let PreparedFrame {
            rest,
            raster,
            stage,
            piece_values,
        } = self.prepare_frame(&mut passes, &moment, open)?;
        let data = FrameData {
            moment: &moment,
            raster: &raster,
            stage: &stage,
            rest,
        };
        let rasterized = self.record_raster(&mut passes, &data);
        let view = self.render_view();
        let surfaces = self.resolve_surfaces(&mut passes, &data, rasterized, &view, &piece_values);
        let picture = if view.diagnostic {
            let (picture, colour) = self.record_view(&mut passes, &data, &surfaces, &view);
            finish::Picture::View { picture, colour }
        } else {
            let lighting = self.light_targets(&mut passes, &data, &surfaces, &view)?;
            let params = self.shade_params(&data, &surfaces);
            let columns = self.record_air_columns(&mut passes, &data, &surfaces, &params);
            let tints = self.record_bounce_tints(&mut passes, &data, &surfaces, &params);
            let grid = self.record_light_grid(&mut passes, &data)?;
            let bounce =
                self.record_bounce(&mut passes, &data, &surfaces, &params, tints, grid.as_ref());
            let shadows = self.record_area_shadows(&mut passes, &data, &surfaces, &params);
            let froxels =
                self.record_froxels(&mut passes, &data, &surfaces, &params, grid.as_ref())?;
            self.record_shade(
                &mut passes,
                &data,
                &surfaces,
                &view,
                &lighting,
                &params,
                columns,
                bounce,
                shadows,
                grid.as_ref(),
                &froxels,
            );
            {
                let _phase = start_trace::scope(Phase::Foliage);
                self.record_foliage(&mut passes, &data, &surfaces, &lighting, &view);
            }
            let bloom = self.record_bloom(&mut passes, &data, &lighting);
            finish::Picture::Film { lighting, bloom }
        };
        let asked = self.geometry.end(&mut passes);
        let output = self.record_finish(&mut passes, &data, &surfaces, &view, picture)?;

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
}
