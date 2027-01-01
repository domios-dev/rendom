//! Dust, lamp grids, shadow sampling and edge/primary lighting.

use super::finish::RenderView;
use super::kernels::ShaderBatch;
use super::light_grid::LightGridBinding;
use super::surfaces::SurfaceFrame;
use super::{Bind, Fast, FrameData, air, light_grid};
use crate::View;
use crate::error::of_card;
use crate::frame::outside;
use crate::parts::{Geometry as _, Moment, Pieces, card_tick};
use crate::points::FastPoints;
use crate::shaders::Shaders;
use crate::values::{COPY_ROWS, buffer_name};
use rendom_core::{Error, PieceNow};
use rendom_gpu::{Format, ImageDesc, Kernel};
use rendom_graph::ImageId;
use rendom_graph::{BufferId, Graph as Passes, Readback};
use rendom_look::{Look, with_library};
use rendom_scene::state_at;
use rendom_shader::ShaderSource;

const SOFT_SHADOW_SAMPLE_BYTES: u64 = 40;

pub(super) struct Light {
    pub(super) shade: [Kernel; 2],
    pub(super) light_grid: Option<light_grid::LightGrid>,
    pub(super) has_spot_beams: bool,
    pub(super) soft_shadows: Option<[Kernel; 2]>,
    pub(super) points: Option<FastPoints>,
    pub(super) light_shade: Option<[Kernel; 2]>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(super) struct FastShadeParams {
    pub(super) has_landed: u32,
    pub(super) has_flying: u32,
    pub(super) planes: u32,
    pub(super) foggy: u32,
    pub(super) edge_mode: u32,
    pub(super) max_edges: u32,
    pub(super) shaft_grid: u32,
    pub(super) has_unlit: u32,
    pub(super) surface_bounce: u32,
    pub(super) indirect: u32,
    pub(super) soft_shadows: [u32; 2],
    pub(super) shadow_carriers: [u32; 2],
}

pub(super) struct Lighting {
    edge_light: BufferId,
    pub(super) mean_image: ImageId,
    pub(super) linear: BufferId,
    pub(super) share: BufferId,
    pub(super) air: BufferId,
    dust: Option<[BufferId; 2]>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn shade_sources(
    shaders: &Shaders,
    look: &Look<'_>,
    has_meshes: bool,
    has_skins: bool,
    has_cuts: bool,
    water_reflection: bool,
    clear_screen: bool,
    has_points: bool,
    has_spot_beams: bool,
    use_light_grid: bool,
    batch: &mut ShaderBatch,
) -> Result<(), Error> {
    let [shade_primary_tpl, shade_edge_tpl] = shade_templates(
        shaders,
        look,
        has_meshes,
        has_skins,
        has_cuts,
        water_reflection,
        clear_screen,
        has_points,
        has_spot_beams,
        use_light_grid,
    );
    let shade_primary = look.fast_shade_sources(shade_primary_tpl)?[0].clone();
    let shade_edge = look.fast_shade_sources(shade_edge_tpl)?[1].clone();

    batch.push("shade primary", shade_primary);
    batch.push("shade edge", shade_edge);
    Ok(())
}

pub(super) fn shadow_sources(
    shaders: &Shaders,
    look: &Look<'_>,
    soft_shadows: bool,
    has_meshes: bool,
    has_cuts: bool,
    batch: &mut ShaderBatch,
) {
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
}

#[allow(clippy::too_many_arguments)]
pub(super) fn shade_templates(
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

impl Fast<'_> {
    pub(super) fn light_targets(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        view: &RenderView,
    ) -> Result<Lighting, Error> {
        let FrameData { moment, stage, .. } = *data;
        let SurfaceFrame {
            max_edges,
            hits,
            edge_hits,
            msaa_meta,
            ..
        } = *surfaces;
        let RenderView {
            write_layers,
            has_style,
            ..
        } = *view;
        let size = moment.size;
        let pixels = u64::from(moment.pixels());
        let edge_light = passes.temp_buffer("edge light", 12 * u64::from(max_edges));
        let mean_image = passes.temp_image(
            "mean",
            ImageDesc::new(size[0], size[1], Format::Rgba16Float),
        );
        let linear = passes.temp_buffer("linear", if write_layers { 12 * pixels } else { 16 });
        let share = passes.temp_buffer("share", if has_style { 4 * pixels } else { 16 });
        let air = passes.temp_buffer("style air", if has_style { 16 * pixels } else { 16 });
        let dust = self
            .light
            .points
            .as_ref()
            .map(|points| {
                let depth = rendom_dust::RasterDepth {
                    hits,
                    edge_hits,
                    msaa_meta,
                };
                points.draw(passes, moment, &self.geometry, &self.look, stage, &depth)
            })
            .transpose()?;

        Ok(Lighting {
            edge_light,
            mean_image,
            linear,
            share,
            air,
            dust,
        })
    }

    pub(super) fn shade_params(
        &self,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
    ) -> FastShadeParams {
        let FrameData { raster, stage, .. } = *data;
        let max_edges = surfaces.max_edges;
        let key_shafts = self.air.shaft_grid.as_ref().filter(|_| {
            stage.key_shafts && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let surface_bounce = self.mirrors.bounce_tints.as_ref().filter(|_| {
            stage.bounce_objects > 0
                && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let has_unlit =
            (self.mirrors.water_reflection || self.mirrors.clear_screen) && raster.has_unlit;
        let soft_shadows = self.light.soft_shadows.as_ref().filter(|_| {
            stage.soft_shadows[0] != u32::MAX
                && (raster.has_landed || raster.has_flying || raster.plane_count > 0)
        });
        let forest_light = matches!(self.film.scene.film.forest, rendom_scene::Forest::Light);
        let runtime_shade_flags =
            (u32::from(forest_light) << 2) | (u32::from(self.air.froxel_air.is_some()) << 3);
        FastShadeParams {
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
        }
    }

    pub(super) fn record_light_grid(
        &mut self,
        passes: &mut Passes,
        data: &FrameData<'_>,
    ) -> Result<Option<LightGridBinding>, Error> {
        let FrameData { moment, stage, .. } = *data;
        let state = moment.state;
        let lg_binding = match &mut self.light.light_grid {
            Some(lg) => Some(lg.prepare_frame(
                self.finish.pack_out.gpu(),
                passes,
                self.film.scene,
                self.film.folder,
                state.camera.pos,
                &stage.lamp_looks,
            )?),
            None => None,
        };

        Ok(lg_binding)
    }

    pub(super) fn record_area_shadows(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        sparams_primary: &FastShadeParams,
    ) -> BufferId {
        let FrameData {
            moment,
            stage,
            raster,
            rest,
        } = *data;
        let SurfaceFrame {
            hits, mesh_faces, ..
        } = *surfaces;
        let size = moment.size;
        let soft_shadows = self
            .light
            .soft_shadows
            .as_ref()
            .filter(|_| sparams_primary.soft_shadows[0] != u32::MAX);
        let area_visibility = if let Some([trace, filter]) = soft_shadows {
            let grid = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(grid[0]) * u64::from(grid[1]) * SOFT_SHADOW_SAMPLE_BYTES;
            let sampled = passes.temp_buffer("area shadow samples", bytes);
            let across = passes.temp_buffer("area shadow horizontal", bytes);
            let filtered = passes.temp_buffer("area shadow filtered", bytes);
            let mut area_trace = Bind::new(passes, "fast area shadow trace", trace)
                .constants("frame", &stage.frame)
                .constants("sparams", sparams_primary)
                .read("hits", hits)
                .read("stage", stage.stage)
                .read("lamps", stage.lamps)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .cut_rays(raster);
            if let Some([faces, _]) = mesh_faces {
                area_trace = area_trace.read("face_normals", faces);
            }
            area_trace.write("area_out", sampled).threads(grid);
            for (axis, (input, output)) in [(sampled, across), (across, filtered)]
                .into_iter()
                .enumerate()
            {
                let params = FastShadeParams {
                    edge_mode: axis as u32,
                    ..*sparams_primary
                };
                Bind::new(passes, "fast area shadow filter", filter)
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

        area_visibility
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_shade(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        view: &RenderView,
        lighting: &Lighting,
        sparams_primary: &FastShadeParams,
        [shaft_columns, cold_columns]: [BufferId; 2],
        bounce_columns: BufferId,
        area_visibility: BufferId,
        lg_binding: Option<&LightGridBinding>,
        froxel_out: &air::FroxelOutputs,
    ) {
        let FrameData {
            moment,
            stage,
            raster,
            rest,
        } = *data;
        let SurfaceFrame {
            hits,
            shown,
            edge_hits,
            edge_shown,
            skins,
            edge_skins,
            mesh_faces,
            ref mesh_buffers,
            msaa_meta,
            edge_counter,
            edge_pixels,
            edge_indirect,
            ..
        } = *surfaces;
        let RenderView {
            write_layers,
            has_style,
            ..
        } = *view;
        let Lighting {
            edge_light,
            mean_image,
            linear,
            share,
            air,
            dust,
        } = *lighting;
        let size = moment.size;
        let reflection_view = (hits, shown);
        let runtime_shade_flags = sparams_primary.edge_mode;
        let has_unlit = sparams_primary.has_unlit != 0;
        let film_shade_values = if moment.film.scene.film.light.is_some() {
            stage.film_light
        } else {
            stage.film_air
        };
        let shade_kernels = if self.view == View::Light {
            self.light
                .light_shade
                .as_ref()
                .expect("light view kernels initialized")
        } else {
            &self.light.shade
        };
        // Run edge shading first (indirectly) so primary shading fuses 4x MSAA composite + dust directly into Rgba16Float mean_image.
        let shade_passes = [
            (1usize, "fast shade edge", edge_hits, edge_shown, edge_skins),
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
                ..*sparams_primary
            };
            let mut shade = Bind::new(passes, name, &shade_kernels[i])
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
                .cut_rays(raster);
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
            if self.mirrors.water_reflection || self.mirrors.clear_screen {
                shade = shade
                    .reflection_geometry(raster, stage, has_unlit)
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
            shade.pass = air::bind_froxel_read(shade.pass, shade.kernel, froxel_out);
            if let Some(lg) = lg_binding {
                shade.pass = light_grid::bind_light_grid_read(shade.pass, shade.kernel, lg);
            }
            if i == 1 {
                shade.dispatch_indirect(edge_indirect, 0);
            } else {
                shade.threads(size);
            }
        }
    }

    pub(crate) fn bake_light_zones(
        &mut self,
        frame: u32,
        zone_filter: Option<&str>,
    ) -> Result<Vec<light_grid::ZoneStatus>, Error> {
        let Some(ref lg) = self.light.light_grid else {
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
        let now = passes.temp_buffer(
            "bake pieces now",
            size_of::<PieceNow>() as u64 * u64::from(rows),
        );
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
        self.geometry
            .set_fast_mode(true, self.mirrors.water_reflection);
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
            pending.push((
                zone.name.as_str().to_owned(),
                path,
                meta,
                rb_sh,
                rb_off,
                rb_vis,
            ));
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
                if let Some(ref mut lg_mut) = self.light.light_grid {
                    lg_mut.insert_baked(&name, baked);
                }
            }
        }
        Ok(light_grid::check_light_zones(scene, self.film.folder))
    }
}
