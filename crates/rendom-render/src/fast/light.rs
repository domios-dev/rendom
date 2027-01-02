//! Dust, lamp grids, shadow sampling and edge/primary lighting.

use super::finish::RenderView;
use super::foliage::FoliageDraw;
use super::kernels::{NamedKernels, ShaderBatch};
use super::light_grid::LightGridBinding;
use super::mirrors::{ReflectionFeatures, ReflectionFrame};
use super::surfaces::SurfaceFrame;
use super::{Bind, Fast, FrameData, Preparation, PreparedFrame, air, light_grid};
use crate::View;
use crate::error::of_card;
use crate::frame::outside;
use crate::parts::{Geometry as _, Moment, card_tick};
use crate::points::FastPoints;
use crate::shaders::Shaders;
use crate::simple::geometry::Geometry;
use rendom_core::Error;
use rendom_gpu::{Device, Format, ImageDesc, Kernel};
use rendom_graph::ImageId;
use rendom_graph::{BufferId, Graph as Passes, Readback};
use rendom_look::{Look, with_library};
use rendom_shader::ShaderSource;

pub(super) const BOUNCE_COLUMNS_BINDING: &str = "bounce_columns";
const SOFT_SHADOW_SAMPLE_BYTES: u64 = 40;
const FOLIAGE_COVERAGE_FLAG: u32 = 1 << 4;
// Keep the full-resolution visibility buffers off for sparse plantings.
pub(super) const MIN_COMPACT_FOLIAGE_INSTANCES: u32 = 512;

pub(super) struct Light {
    shade: [Kernel; 2],
    receiver_area: Option<[Kernel; 2]>,
    light_grid: Option<light_grid::LightGrid>,
    features: ShadeFeatures,
    soft_shadows: Option<[Kernel; 2]>,
    area_coverage: Option<[Kernel; 2]>,
    points: Option<FastPoints>,
    light_shade: Option<[Kernel; 2]>,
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

pub(super) struct TargetInputs<'a> {
    pub(super) view: &'a RenderView,
    pub(super) geometry: &'a Geometry,
    pub(super) look: &'a Look<'a>,
}

pub(super) struct ShadeContributions {
    pub(super) max_edges: u32,
    pub(super) air: air::AirFrame,
    pub(super) mirrors: ReflectionFrame,
}

pub(super) struct ShadeInputs<'a> {
    pub(super) data: &'a FrameData<'a>,
    pub(super) surfaces: &'a SurfaceFrame,
    pub(super) view: &'a RenderView,
    pub(super) lighting: &'a Lighting,
    pub(super) params: &'a FastShadeParams,
    pub(super) columns: air::Columns,
    pub(super) bounce_columns: Option<BufferId>,
    pub(super) area_visibility: Option<BufferId>,
    pub(super) light_grid: Option<&'a LightGridBinding>,
    pub(super) froxels: &'a air::FroxelOutputs,
    pub(super) foliage: Option<&'a FoliageDraw>,
    pub(super) reflections: ReflectionFrame,
    pub(super) mirror_air: Option<[BufferId; 2]>,
}

pub(super) struct Lighting {
    edge_light: BufferId,
    pub(super) mean_image: ImageId,
    pub(super) linear: BufferId,
    pub(super) share: BufferId,
    pub(super) air: BufferId,
    dust: Option<[BufferId; 2]>,
}

#[derive(Clone, Copy)]
pub(super) struct ShadeFeatures {
    pub(super) meshes: bool,
    pub(super) skins: bool,
    pub(super) patterns: bool,
    pub(super) cuts: bool,
    pub(super) reflections: ReflectionFeatures,
    pub(super) points: bool,
    pub(super) froxel_spot_beams: bool,
    pub(super) light_grid: bool,
    pub(super) foliage: bool,
    pub(super) compact_receiver_area: bool,
}

impl Light {
    pub(super) fn sources(
        shaders: &Shaders,
        look: &Look<'_>,
        features: ShadeFeatures,
        batch: &mut ShaderBatch,
    ) -> Result<(), Error> {
        let [shade_primary_tpl, shade_edge_tpl] = Self::shade_templates(shaders, look, features);
        let split = features.compact_receiver_area && look.fast_soft_shadows();
        if split {
            let primary = shade_primary_tpl.clone().define("AREA_SAMPLE_PASS", 1);
            let edge = shade_edge_tpl.clone().define("AREA_SAMPLE_PASS", 1);
            batch.push(
                "receiver area primary",
                look.fast_shade_sources(primary)?[0].clone(),
            );
            batch.push(
                "receiver area edge",
                look.fast_shade_sources(edge)?[1].clone(),
            );
        }
        let shade_primary =
            look.fast_shade_sources(shade_primary_tpl.define("SEPARATE_AREA", u32::from(split)))?[0].clone();
        let shade_edge =
            look.fast_shade_sources(shade_edge_tpl.define("SEPARATE_AREA", u32::from(split)))?[1].clone();

        batch.push("shade primary", shade_primary);
        batch.push("shade edge", shade_edge);
        Ok(())
    }

    pub(super) fn shadow_sources(
        shaders: &Shaders,
        look: &Look<'_>,
        soft_shadows: bool,
        features: ShadeFeatures,
        batch: &mut ShaderBatch,
    ) {
        if soft_shadows {
            let visibility = with_library(shaders.engine("fast/soft_shadow_grid.slang"));
            let mut vis_trace = visibility
                .clone()
                .define("MESHES", u32::from(features.meshes))
                .define("CUTS", u32::from(features.cuts))
                .define("COPY_BITS", look.fast_copy_bits())
                .define("FILTER_GRID", 0);
            if features.foliage {
                vis_trace = vis_trace.define("AREA_COVERAGE", 1);
                let coverage = with_library(shaders.engine("fast/area_coverage.slang"));
                batch.push("area shadow coverage", coverage.clone().define("COVERAGE_ROWS", 0));
                batch.push("area shadow coverage rows", coverage.define("COVERAGE_ROWS", 1));
            }
            batch.push("area shadow trace", vis_trace);
            batch.push("area shadow filter", visibility.define("FILTER_GRID", 1));
        }
    }

    fn shade_templates(
        shaders: &Shaders,
        look: &Look<'_>,
        features: ShadeFeatures,
    ) -> [ShaderSource; 2] {
        let ShadeFeatures {
            meshes,
            skins,
            patterns: _,
            cuts,
            reflections,
            points,
            froxel_spot_beams,
            light_grid,
            foliage,
            ..
        } = features;
        let mut base = shaders
            .engine("fast/shade.slang")
            .define("MESHES", u32::from(meshes))
            .define("SKINS", u32::from(skins))
            .define("CUTS", u32::from(cuts))
            .define("KEY_SHAFT_GRID", u32::from(look.fast_key_shafts()))
            .define("COLD_COLUMNS", u32::from(look.fast_cold_fog()))
            .define("WATER_REFLECTION", u32::from(reflections.water))
            .define("CLEAR_SCREEN_TRACE", u32::from(reflections.clear_screen))
            .define("SOFT_SHADOWS", u32::from(look.fast_soft_shadows()))
            .define("FROXEL_SPOT_BEAMS", u32::from(froxel_spot_beams))
            .define("USE_LIGHT_GRID", u32::from(light_grid));
        if reflections.sharp {
            base = base.define("SHARP_MIRRORS", 1);
        }
        if reflections.rules2 {
            base = base.define("RULES_TWO", 1);
        }
        if foliage {
            base = base.define("FOLIAGE_COVERAGE", 1);
        }
        let mut primary = base.clone();
        if points {
            primary = primary
                .define("POINTS", 1)
                .include_dir(rendom_dust::SLANG_FOLDER);
        }
        // EDGE_PASS=1 never reads POINTS (only primary composites dust).
        [primary, base]
    }

    pub(super) fn grid_sources(
        shaders: &Shaders,
        look: &Look<'_>,
        features: ShadeFeatures,
        batch: &mut ShaderBatch,
    ) -> Result<(), Error> {
        if features.light_grid {
            light_grid::LightGrid::push_sources(shaders, look, batch)?;
        }
        Ok(())
    }

    pub(super) fn take(
        compiled: &mut NamedKernels,
        features: ShadeFeatures,
        soft_shadows: bool,
        points: Option<FastPoints>,
    ) -> Self {
        Self {
            shade: [compiled.take("shade primary"), compiled.take("shade edge")],
            receiver_area: (soft_shadows && features.compact_receiver_area).then(|| {
                [
                    compiled.take("receiver area primary"),
                    compiled.take("receiver area edge"),
                ]
            }),
            light_grid: features
                .light_grid
                .then(|| light_grid::LightGrid::take_kernels(compiled)),
            features,
            soft_shadows: soft_shadows.then(|| {
                [
                    compiled.take("area shadow trace"),
                    compiled.take("area shadow filter"),
                ]
            }),
            area_coverage: (soft_shadows && features.foliage).then(|| {
                [
                    compiled.take("area shadow coverage"),
                    compiled.take("area shadow coverage rows"),
                ]
            }),
            points,
            light_shade: None,
        }
    }

    pub(super) fn enable_light_view(
        &mut self,
        gpu: &Device,
        folder: &std::path::Path,
        look: &Look<'_>,
    ) -> Result<(), Error> {
        if self.light_shade.is_none() {
            let mut shaders = Shaders::new(gpu, folder);
            let [primary_tpl, edge_tpl] = Self::shade_templates(&shaders, look, self.features);
            let primary = look.fast_shade_sources(primary_tpl.define("LIGHT_VIEW", 1))?[0].clone();
            let edge = look.fast_shade_sources(edge_tpl.define("LIGHT_VIEW", 1))?[1].clone();
            let mut batch = ShaderBatch::with_capacity(2);
            batch.push("light view primary", primary);
            batch.push("light view edge", edge);
            let mut kernels = batch.compile(&mut shaders)?;
            self.light_shade = Some([
                kernels.take("light view primary"),
                kernels.take("light view edge"),
            ]);
        }
        Ok(())
    }

    pub(super) fn light_targets(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        inputs: TargetInputs<'_>,
    ) -> Result<Lighting, Error> {
        let TargetInputs {
            view,
            geometry,
            look,
        } = inputs;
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
            .points
            .as_ref()
            .map(|points| {
                let depth = rendom_dust::RasterDepth {
                    hits,
                    edge_hits,
                    msaa_meta,
                };
                points.draw(passes, moment, geometry, look, stage, &depth)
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
        contributions: ShadeContributions,
    ) -> FastShadeParams {
        let FrameData {
            moment,
            raster,
            stage,
            ..
        } = *data;
        let ShadeContributions {
            max_edges,
            air,
            mirrors,
        } = contributions;
        let soft_shadows = self
            .soft_shadows
            .as_ref()
            .filter(|_| stage.soft_shadows[0] != u32::MAX && data.has_shadow_geometry());
        let forest_light = matches!(moment.film.scene.film.forest, rendom_scene::Forest::Light);
        let runtime_shade_flags = (u32::from(forest_light) << 2) | air.shade_flags();
        FastShadeParams {
            has_landed: u32::from(raster.has_landed),
            has_flying: u32::from(raster.has_flying),
            planes: raster.plane_count,
            foggy: u32::from(stage.foggy),
            edge_mode: runtime_shade_flags,
            max_edges,
            shaft_grid: u32::from(air.key_shafts),
            has_unlit: u32::from(mirrors.has_unlit),
            surface_bounce: u32::from(mirrors.surface_bounce),
            indirect: u32::from(mirrors.indirect),
            soft_shadows: soft_shadows.map_or([u32::MAX; 2], |_| stage.soft_shadows),
            shadow_carriers: soft_shadows.map_or([0; 2], |_| stage.shadow_carriers),
        }
    }

    pub(super) fn record_light_grid(
        &mut self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        gpu: &Device,
    ) -> Result<Option<LightGridBinding>, Error> {
        let FrameData { moment, stage, .. } = *data;
        let state = moment.state;
        let lg_binding = match &mut self.light_grid {
            Some(lg) => Some(lg.prepare_frame(
                gpu,
                passes,
                moment.film,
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
        foliage_coverage: Option<&FoliageDraw>,
    ) -> Option<BufferId> {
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
            .soft_shadows
            .as_ref()
            .filter(|_| sparams_primary.soft_shadows[0] != u32::MAX);
        let [trace, filter] = soft_shadows?;
        let grid = size.map(|n| n.div_ceil(4));
        let bytes = u64::from(grid[0]) * u64::from(grid[1]) * SOFT_SHADOW_SAMPLE_BYTES;
        let sampled = passes.temp_buffer("area shadow samples", bytes);
        let across = passes.temp_buffer("area shadow horizontal", bytes);
        let filtered = passes.temp_buffer("area shadow filtered", bytes);
        let covered_rows = self.area_coverage.as_ref().zip(foliage_coverage).map(
            |([tile_kernel, row_kernel], foliage)| {
                let tile_grid = grid.map(|n| n + 1);
                let row_grid = [grid[0], tile_grid[1]];
                let bytes = |size: [u32; 2]| 4 * u64::from(size[0]) * u64::from(size[1]);
                let tiles = passes.temp_buffer("area shadow covered tiles", bytes(tile_grid));
                let rows = passes.temp_buffer("area shadow covered rows", bytes(row_grid));
                let tile_pass = Bind::new(passes, "area shadow coverage", tile_kernel)
                    .constants("frame", &stage.frame)
                    .read("hits", hits)
                    .write("covered_tiles", tiles);
                foliage.bind_depth(tile_pass).threads(tile_grid);
                Bind::new(passes, "area shadow coverage rows", row_kernel)
                    .constants("frame", &stage.frame)
                    .read("covered_tiles", tiles)
                    .write("covered_rows", rows)
                    .threads(row_grid);
                rows
            },
        );
        let params = FastShadeParams {
            edge_mode: sparams_primary.edge_mode
                | (u32::from(covered_rows.is_some()) * FOLIAGE_COVERAGE_FLAG),
            ..*sparams_primary
        };
        let mut area_trace = Bind::new(passes, "fast area shadow trace", trace)
            .constants("frame", &stage.frame)
            .constants("sparams", &params)
            .read_optional("covered_rows", covered_rows.unwrap_or(hits))
            .read("hits", hits)
            .read("stage", stage.stage)
            .read("lamps", stage.lamps)
            .read_optional("rest", rest)
            .read_optional("copy_rest", stage.copies)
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
        Some(filtered)
    }

    pub(super) fn record_shade(&self, passes: &mut Passes, inputs: ShadeInputs<'_>) {
        let ShadeInputs {
            data,
            surfaces,
            view,
            lighting,
            params: sparams_primary,
            columns,
            bounce_columns,
            area_visibility,
            light_grid,
            froxels,
            foliage,
            reflections,
            mirror_air,
        } = inputs;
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
        // Keep the original stand-ins for inactive shader branches.
        let shaft_columns = columns.shafts.unwrap_or(hits);
        let cold_columns = columns.cold_fog.unwrap_or(hits);
        let bounce_columns = bounce_columns.unwrap_or(stage.named);
        let receiver_area_kernels = self
            .receiver_area
            .as_ref()
            .filter(|_| view.kind != View::Light && area_visibility.is_some());
        let area_visibility = area_visibility.unwrap_or(hits);
        // Styles and layer readbacks can still use the covered receiver's shaded data.
        let skip_covered = foliage.is_some() && view.can_skip_foliage_covered();
        let runtime_shade_flags =
            sparams_primary.edge_mode | (u32::from(skip_covered) * FOLIAGE_COVERAGE_FLAG);
        let film_shade_values = if moment.film.scene.film.light.is_some() {
            stage.film_light
        } else {
            stage.film_air
        };
        let shade_kernels = if view.kind == View::Light {
            self.light_shade
                .as_ref()
                .expect("light view kernels initialized")
        } else {
            &self.shade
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
            let receiver_area = receiver_area_kernels.map(|kernels| {
                let count = if i == 1 {
                    u64::from(surfaces.max_edges)
                } else {
                    u64::from(moment.pixels())
                };
                let result = passes.temp_buffer("receiver area visibility", 8 * count);
                let label = if i == 1 {
                    "fast receiver area edge"
                } else {
                    "fast receiver area"
                };
                (label, &kernels[i], result)
            });
            for (name, kernel, output) in receiver_area
                .map(|(name, kernel, output)| (name, kernel, Some(output)))
                .into_iter()
                .chain(std::iter::once((name, &shade_kernels[i], None)))
            {
                let mut shade = Bind::new(passes, name, kernel)
                    .constants("frame", &stage.frame)
                    .fog_wind(stage.fog_wind)
                    .constants("sparams", &params)
                    .read("hits", hits)
                    .read_optional("primary_hits", primary_hits)
                    .read_optional("named", stage.named)
                    .read("shown", shown)
                    .read("now", raster.now)
                    .read("stage", stage.stage)
                    .read_optional("shaft_columns", shaft_columns)
                    .read_optional("cold_columns", cold_columns)
                    .read_optional(BOUNCE_COLUMNS_BINDING, bounce_columns)
                    .read_optional("area_visibility", area_visibility)
                    .read("lamps", stage.lamps)
                    .read_optional("briefs", stage.briefs)
                    .read_optional("clusters", stage.clusters)
                    .read_optional("spots", stage.spots)
                    .read("planes", raster.planes)
                    .read("landed", raster.landed)
                    .read("flying", raster.flying)
                    .read_optional("rest", rest)
                    .read_optional("copy_rest", stage.copies)
                    .read("shape_rows", stage.shape_rows)
                    .read("shape_faces", stage.shape_faces)
                    .read_optional("film_values", film_shade_values)
                    .cut_rays(raster);
                if let Some(foliage) = foliage {
                    shade = foliage.bind_depth(shade);
                }
                if i == 1 {
                    shade = shade
                        .read("edge_counter", edge_counter)
                        .read("edge_pixels", edge_pixels);
                } else {
                    shade = shade
                        .read("msaa_meta", msaa_meta)
                        .read_optional("edge_light", edge_light);
                    if let Some([low, high]) = dust {
                        shade = shade.read_optional("dust_low", low).read_optional("dust_high", high);
                    }
                }
                if let Some(output) = output {
                    shade = shade.write("receiver_area", output);
                } else {
                    shade = shade.read_optional(
                        "receiver_area",
                        receiver_area.map_or(hits, |(_, _, id)| id),
                    );
                    shade = if i == 1 {
                        shade.write("out_light", edge_light)
                    } else {
                        shade
                            .write("mean_image", mean_image)
                            .write("linear_out", linear)
                            .write("out_share", share)
                            .write("out_air", air)
                    };
                    if let Some(camera_air) = mirror_air {
                        shade = shade.write("mirror_camera_air", camera_air[i]);
                    }
                }
                if reflections.trace {
                    shade = shade
                        .reflection_geometry(raster, stage, reflections.has_unlit)
                        .read_optional("refl_view_hits", reflection_view.0)
                        .read_optional("refl_view_surfaces", reflection_view.1);
                }
                if let Some(faces) = mesh_faces {
                    shade = shade.read("face_normals", faces[i]);
                }
                if let Some(skins) = skins {
                    shade = shade.read("skins", skins);
                    for &(name, buf) in mesh_buffers.iter().chain(&stage.mesh_skin_buffers) {
                        shade = shade.read_optional(name, buf);
                    }
                }
                shade.pass = air::bind_froxel_read(shade.pass, shade.kernel, froxels);
                if let Some(lg) = light_grid {
                    shade.pass = light_grid::bind_light_grid_read(shade.pass, shade.kernel, lg);
                }
                if i == 1 {
                    shade.dispatch_indirect(edge_indirect, 0);
                } else {
                    shade.threads(size);
                }
            }
        }
    }
}

impl Fast<'_> {
    pub(crate) fn bake_light_zones(
        &mut self,
        frame: u32,
        zone_filter: Option<&str>,
    ) -> Result<Vec<light_grid::ZoneStatus>, Error> {
        if self.light.light_grid.is_none() {
            return Ok(Vec::new());
        }
        let scene = self.film.scene;
        let time = self.film.time;
        let open = time.rate.frame_to_tick(i64::from(frame));
        if open >= time.end {
            return Err(outside(frame, open, time));
        }
        let state = self.film.state_at(open)?;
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
        let PreparedFrame {
            rest,
            raster,
            stage,
            ..
        } = self.prepare_frame(&mut passes, &moment, open, Preparation::ZoneBake)?;
        let lg = self
            .light
            .light_grid
            .as_ref()
            .expect("light grid checked above");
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
            let (meta, sh_buf, off_buf, vis_buf) = lg.record_bake_zone(
                &mut passes,
                self.film,
                zone,
                &stage,
                &raster,
                rest,
                &sparams,
            );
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
        Ok(light_grid::check_film_light_zones(self.film))
    }
}
