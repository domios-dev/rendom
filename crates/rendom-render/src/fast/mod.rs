//! Vulkan 1.3 dynamic-rendering 4x MSAA hardware rasterizer + 1-ray `VK_KHR_ray_query` shadow/bounce
//! stylized fast path (`Way::Fast`).
//!
//! Keeps the path tracer (`Way::Full`) 100% untouched while evaluating exact `STYLE.md` / `Look`
//! materials (`material.film`, `looks.<name>.values`, `material.plain/slate/honey/rock/water/pane/metal/screen/mesh`),
//! hardware RT shadows, light spill/bounce, sky, `air.fog`, and 3-ring bloom at >= 100 fps (1080p).

mod air;
#[cfg(test)]
mod binding_names;
mod finish;
mod foliage;
mod hidden;
pub use hidden::HiddenCounts;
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
use self::surfaces::Surfaces;
use crate::View;
use crate::cache::{Cache, CacheStats};
use crate::error::of_card;
use crate::frame::outside;
use crate::names::names;
use crate::pack_out::PictureOut;
use crate::parts::{Film, Geometry as _, Moment, Pieces, World, card_tick};
use crate::pictures::Pictures;
use crate::points::{self, FastPoints};
use crate::quality::Quality;
use crate::shaders::{Cost, Shaders};
use crate::simple::geometry::Geometry;
use crate::simple::mover::FastMovers;
use crate::values::{COPY_ROWS, Values, buffer_name};
use rendom_core::{Digest, Error};
use rendom_geometry::{Now, RasterData};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Graph as Passes, Id, PassBuilder, Runner};
use rendom_graph::start_trace::{self, Phase};
use rendom_image::FrameMetadata;
use rendom_look::{FastStage, Look};
use rendom_scene::FrameState;
use rendom_shader::ShaderSource;
use rendom_sim::Bake;
use std::sync::Arc;
use std::time::Duration;

/// Binds reflected inputs. Mark inputs that a shader variant can omit as optional.
pub(super) struct Bind<'g, 'k> {
    pub(super) pass: PassBuilder<'g>,
    kernel: &'k Kernel,
    #[cfg(debug_assertions)]
    label: &'k str,
}

impl<'g, 'k> Bind<'g, 'k> {
    pub(super) fn new(g: &'g mut Passes, name: &'k str, kernel: &'k Kernel) -> Self {
        Self {
            pass: g.pass(name, kernel),
            kernel,
            #[cfg(debug_assertions)]
            label: name,
        }
    }
    fn wants(&self, name: &str) -> bool {
        self.kernel.layout().param(name).is_some()
    }
    fn requested(&self, name: &'static str) -> bool {
        let reflected = self.wants(name);
        #[cfg(debug_assertions)]
        if !reflected {
            report_missing_binding(self.label, name);
        }
        reflected
    }
    pub(super) fn constants<T: bytemuck::NoUninit>(
        mut self,
        name: &'static str,
        value: &T,
    ) -> Self {
        if self.requested(name) {
            self.pass = self.pass.constants(name, value);
        }
        self
    }
    pub(super) fn read(mut self, name: &'static str, id: impl Into<Id>) -> Self {
        if self.requested(name) {
            self.pass = self.pass.read(name, id);
        }
        self
    }
    pub(super) fn read_optional(mut self, name: &str, id: impl Into<Id>) -> Self {
        if self.wants(name) {
            self.pass = self.pass.read(name, id);
        }
        self
    }
    pub(super) fn constants_optional<T: bytemuck::NoUninit>(
        mut self,
        name: &str,
        value: &T,
    ) -> Self {
        if self.wants(name) {
            self.pass = self.pass.constants(name, value);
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
                .read_optional("mesh_of", mesh_of)
                .read_optional("meshes", meshes)
                .read_optional("cut_triangles", triangles)
                .read_optional("cut_corners", corners)
                .read_optional("cut_meshes", cm)
                .read_optional("cut_parts", cp)
                .read_optional("cut_uv", cuv)
                .read_optional("cut_dots", cd);
        }
        self
    }
    pub(super) fn write(mut self, name: &'static str, id: impl Into<Id>) -> Self {
        if self.requested(name) {
            self.pass = self.pass.write(name, id);
        }
        self
    }
    pub(super) fn update(mut self, name: &'static str, id: impl Into<Id>) -> Self {
        if self.requested(name) {
            self.pass = self.pass.update(name, id);
        }
        self
    }
    fn sampler(mut self, name: &'static str, f: rendom_gpu::Filter) -> Self {
        if self.requested(name) {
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

#[cfg(debug_assertions)]
fn report_missing_binding(pass: &str, binding: &'static str) {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    static REPORTED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let first = REPORTED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(binding);
    if first {
        eprintln!("Fast pass {pass:?}: shader does not request binding {binding:?}");
    }
}

/// Hardware 4x MSAA visibility rasterizer + 1-ray RT shadow/bounce stylized renderer.
pub(crate) struct Fast<'a> {
    film: Film<'a>,
    quality: &'a Quality,
    runner: Runner,
    world: World,
    values: Values,
    movers: FastMovers,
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
    collect_hidden_counts: bool,
    last_hidden_counts: HiddenCounts,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Preparation {
    Picture,
    ZoneBake,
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

impl FrameData<'_> {
    fn has_shadow_geometry(&self) -> bool {
        self.raster.has_landed || self.raster.has_flying || self.raster.plane_count > 0
    }
}

pub(crate) struct Started {
    frame: rendom_graph::Frame,
    metadata: FrameMetadata,
    output: FastOutput,
    asked: Option<Now>,
    hidden_counts: Option<rendom_graph::Readback>,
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
        let movers = FastMovers::new(&mut shaders, &world, film)?;
        let bounds = Surfaces::bounds(&world, scene);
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
            .with_meshes(mesh_skins)
            .with_prepared_materials(gpu)?;
        let foliage = FastFoliage::new(gpu, &mut shaders, film, &world, geometry.loaded_meshes())?;
        let foliage_rows = foliage.as_ref().map_or(&[][..], FastFoliage::owned_rows);
        let built_instances =
            instances::BuiltInstances::build(gpu, film, &world, &geometry, foliage_rows)?;
        world.at_hand = Vec::new();
        let points = FastPoints::new(&mut shaders, film)?;

        let mut batch = ShaderBatch::with_capacity(5);
        let surface_sources = Surfaces::sources(&shaders, &look, &geometry, scene, &mut batch)?;
        let reflection_features = mirrors::ReflectionFeatures::for_film(
            film, surface_sources.has_water(), look.fast_clear_screen(),
        );
        geometry.set_skip_unlit(!reflection_features.keeps_unlit());
        let use_light_grid = !scene.light_zones.is_empty();
        // Keep spot-beam shader support independent of the runtime fog toggle.
        let has_spot_beams = scene
            .looks
            .values()
            .any(|look| look.kind.as_str() == "light.spot");
        let shade_features = light::ShadeFeatures {
            meshes: geometry.has_meshes(),
            skins: surface_sources.has_skins,
            patterns: geometry.has_mesh_patterns(),
            cuts: geometry.has_cuts(),
            reflections: reflection_features,
            points: points.is_some(),
            froxel_spot_beams: has_spot_beams,
            light_grid: use_light_grid,
            foliage: foliage.is_some(),
            compact_receiver_area: foliage_rows.iter().map(|(first, end)| end - first).sum::<u32>()
                >= light::MIN_COMPACT_FOLIAGE_INSTANCES,
        };
        let air_features = air::AirFeatures {
            key_shafts: look.fast_key_shafts(),
            cold_columns: look.fast_cold_fog(),
            volumetric: rendom_look::uses_volumetric_air(scene, Some(film)),
            light_grid: use_light_grid,
            spot_beams: has_spot_beams,
        };
        let surface_bounce = look.fast_surface_bounce();
        let soft_shadows = look.fast_soft_shadows();

        Light::sources(&shaders, &look, shade_features, &mut batch)?;
        Finish::sources(&shaders, &mut batch);
        Air::sources(&shaders, &look, air_features, &mut batch)?;
        Mirrors::sources(
            &shaders,
            &look,
            shade_features,
            surface_bounce,
            air_features.volumetric,
            &mut batch,
        )?;
        Light::shadow_sources(
            &shaders,
            &look,
            soft_shadows,
            shade_features,
            &mut batch,
        );
        let ribbon_sources = Air::volume_sources(&shaders, &look, air_features, &mut batch)?;
        Light::grid_sources(&shaders, &look, shade_features, &mut batch)?;
        if built_instances.is_some() {
            instances::BuiltInstances::push_sources(&shaders, &mut batch);
        }
        surface_sources.material_sources(&mut batch);
        let last_sources = Finish::style_sources(look_film, has_overpaint)?;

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
        surface_sources.raster.extend(&mut unified);
        shaders.ahead(&unified);

        let last = Finish::compile_style(look_film, &geometry, has_overpaint, &mut shaders, gpu)?;
        let pipelines = surface_sources.raster.compile(&mut shaders, gpu)?;
        let mut compiled = batch.compile(&mut shaders)?;
        let air = Air::take(gpu, &mut shaders, &look, film, air_features, &mut compiled)?;
        let light = Light::take(&mut compiled, shade_features, soft_shadows, points);
        let mirrors = Mirrors::take(&mut compiled, reflection_features, surface_bounce);
        let (surfaces, piece_values) = Surfaces::take(
            &mut compiled,
            surface_sources,
            surfaces::SurfaceBuild {
                bounds,
                pipelines,
                instances: built_instances,
                foliage,
                has_overpaint,
                meshlet_lod,
            },
        );
        let finish = Finish::take(&mut compiled, gpu, last);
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
            surfaces,
            light,
            mirrors,
            air,
            finish,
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
            collect_hidden_counts: false,
            last_hidden_counts: HiddenCounts::default(),
        })
    }

    pub(crate) fn set_view(&mut self, view: View) -> Result<(), Error> {
        if !matches!(view, View::Film | View::Hidden | View::Mirrors) {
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
        match view {
            View::Film | View::Mirrors => {}
            View::Clay | View::Depth | View::Normals | View::Wire | View::Hidden => {
                self.finish.select_view(self.film, &self.world)?;
                if view == View::Wire {
                    self.surfaces.enable_wire(
                        self.finish.gpu(),
                        self.film.folder,
                        self.look.fast_copy_bits(),
                        &self.geometry,
                    )?;
                }
            }
            View::Light => {
                self.light
                    .enable_light_view(self.finish.gpu(), self.film.folder, &self.look)?;
            }
        }
        self.view = view;
        self.finish.set_albedo_view(false, self.film, &self.world)
    }

    pub(crate) fn set_albedo_view(&mut self, on: bool) -> Result<(), Error> {
        self.finish.set_albedo_view(on, self.film, &self.world)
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
        self.finish.set_picture_only(on);
    }

    pub(crate) fn set_picture_out(&mut self, mode: PictureOut) -> Result<(), Error> {
        self.finish.set_picture_out(mode, self.quality.size)
    }

    pub(crate) fn set_hidden_counts(&mut self, on: bool) {
        self.collect_hidden_counts = on;
    }

    pub(crate) fn hidden_counts(&self) -> HiddenCounts {
        self.last_hidden_counts
    }

    pub(crate) fn set_meshlet_lod(&mut self, on: bool) {
        self.surfaces.set_meshlet_lod(on);
    }

    pub(crate) fn lod_stats(&self) -> FastLodStats {
        self.surfaces.lod_stats()
    }

    fn prepare_frame(
        &mut self,
        passes: &mut Passes,
        moment: &Moment<'_>,
        open: rendom_core::Tick,
        preparation: Preparation,
    ) -> Result<PreparedFrame, Error> {
        let layout = start_trace::scope(Phase::Layout);
        let Film { scene, time, .. } = moment.film;
        let rest = passes.buffer(&self.world.rest);
        let rows = self.world.rows;
        let values_now = self.values.bind(passes);
        let piece_buffer = match preparation {
            Preparation::Picture => "pieces now",
            Preparation::ZoneBake => "bake pieces now",
        };
        let now = self.movers.now(passes, piece_buffer, rows);
        let pieces = Pieces {
            rest,
            now,
            rows,
            values: &values_now,
        };
        self.movers.record(passes, pieces, moment)?;
        self.geometry.begin(passes, self.film, open, open)?;
        self.geometry
            .set_fast_mode(true, self.mirrors.needs_reflections(preparation));
        self.geometry.build(passes, pieces, moment)?;
        let raster = match preparation {
            Preparation::Picture => self
                .geometry
                .raster_data_cached(passes, self.surfaces.skip_rows(), self.finish.gpu())?,
            Preparation::ZoneBake => self.geometry.raster_data(passes),
        };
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
        } = self.prepare_frame(&mut passes, &moment, open, Preparation::Picture)?;
        let data = FrameData {
            moment: &moment,
            raster: &raster,
            stage: &stage,
            rest,
        };
        let rasterized = self.surfaces.record_raster(
            &mut passes,
            &data,
            self.finish.gpu(),
            self.collect_hidden_counts || self.view == View::Hidden,
        )?;
        let mut view = self.finish.render_view(self.view, self.quality.file);
        let show_hidden = self.view == View::Hidden && rasterized.pyramid.is_some();
        if show_hidden {
            view.write_layers = true;
        }
        let surfaces = self.surfaces.resolve_surfaces(
            &mut passes,
            &data,
            surfaces::ResolveInputs {
                rasterized,
                view: &view,
                piece_values: &piece_values,
                geometry: &self.geometry,
            },
        );
        let picture = if view.diagnostic {
            self.finish
                .record_view(&mut passes, &data, &surfaces, &view)
        } else {
            let lighting = self.light.light_targets(
                &mut passes,
                &data,
                &surfaces,
                light::TargetInputs {
                    view: &view,
                    geometry: &self.geometry,
                    look: &self.look,
                },
            )?;
            let reflections = self.mirrors.frame(&data);
            let mirror_air = self.mirrors.air_targets(&mut passes, &data, &surfaces, self.view);
            let air = self.air.frame(&data);
            let params = self.light.shade_params(
                &data,
                light::ShadeContributions {
                    max_edges: surfaces.max_edges,
                    air,
                    mirrors: reflections,
                },
            );
            let columns = self
                .air
                .record_air_columns(&mut passes, &data, &surfaces, &params, air);
            let tints =
                self.mirrors
                    .record_bounce_tints(&mut passes, &data, &surfaces, reflections);
            let grid = self
                .light
                .record_light_grid(&mut passes, &data, self.finish.gpu())?;
            let bounce_columns = self.mirrors.record_bounce(
                &mut passes,
                mirrors::BounceInputs {
                    data: &data,
                    surfaces: &surfaces,
                    params: &params,
                    frame: reflections,
                    tints,
                    light_grid: grid.as_ref(),
                },
            );
            let foliage = {
                let _phase = start_trace::scope(Phase::Foliage);
                self.surfaces
                    .record_foliage_draw(&mut passes, &data, surfaces.pyramid.as_ref())
            };
            let foliage_coverage = foliage.as_ref().filter(|_| view.can_skip_foliage_covered());
            let area_visibility = self.light.record_area_shadows(
                &mut passes,
                &data,
                &surfaces,
                &params,
                foliage_coverage,
            );
            let froxels = self.air.record_froxels(
                &mut passes,
                air::FroxelInputs {
                    data: &data,
                    geometry: &self.geometry,
                    surfaces: &surfaces,
                    params: &params,
                    light_grid: grid.as_ref(),
                },
            )?;
            self.light.record_shade(
                &mut passes,
                light::ShadeInputs {
                    data: &data,
                    surfaces: &surfaces,
                    view: &view,
                    lighting: &lighting,
                    params: &params,
                    columns,
                    bounce_columns,
                    area_visibility,
                    light_grid: grid.as_ref(),
                    froxels: &froxels,
                    foliage: foliage.as_ref(),
                    reflections,
                    mirror_air,
                },
            );
            self.mirrors.record_mirrors(
                &mut passes,
                mirrors::MirrorInputs {
                    data: &data,
                    surfaces: &surfaces,
                    lighting: &lighting,
                    params: &params,
                    camera_air: mirror_air,
                    bounce_columns,
                    bounce_tints: tints,
                    light_grid: grid.as_ref(),
                    view: &view,
                    foliage: foliage.as_ref(),
                    froxels: &froxels,
                    piece_values: &piece_values,
                },
            );
            {
                let _phase = start_trace::scope(Phase::Foliage);
                self.surfaces.record_foliage_composite(
                    &mut passes,
                    foliage.as_ref(),
                    &surfaces,
                    &lighting,
                    &view,
                );
            }
            let bloom = self
                .finish
                .record_bloom(&mut passes, &data, &lighting, &self.look);
            finish::Picture::Film { lighting, bloom }
        };
        let picture = if show_hidden {
            let picture = self.finish.record_view(&mut passes, &data, &surfaces, &view);
            if let finish::Picture::View { picture, colour } = picture {
                self.surfaces.show_hidden(&mut passes, &surfaces, picture, colour);
            }
            picture
        } else {
            picture
        };
        let hidden_counts = if self.collect_hidden_counts {
            surfaces.pyramid.and_then(|pyramid| pyramid.read_back(&mut passes))
        } else {
            None
        };
        let asked = self.geometry.end(&mut passes);
        let output =
            self.finish
                .record_finish(&mut passes, &data, &surfaces, &view, picture, &self.look)?;

        let mut metadata = FrameMetadata::new(frame);
        metadata.tick = Some(open.0);
        metadata.frame_rate = Some(time.rate.parts());
        metadata.seed = Some(scene.seed);
        metadata.samples = Some(4);
        metadata.shot = Some(state.shot.to_string());
        self.cached_state = state_slot;
        let frame = self.runner.start(passes).map_err(of_card)?;
        self.geometry.raster_submitted();
        self.look.material_rows_submitted();
        Ok(Started {
            frame,
            metadata,
            output,
            asked,
            hidden_counts,
        })
    }
}
