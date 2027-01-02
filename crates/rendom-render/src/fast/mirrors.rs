//! Reflection and diffuse bounce passes.

use super::finish::RenderView;
use super::kernels::{NamedKernels, ShaderBatch};
use super::light::{FastShadeParams, Lighting, ShadeFeatures};
use super::light_grid::LightGridBinding;
use super::surfaces::SurfaceFrame;
use super::{Bind, FrameData, light_grid};
use crate::shaders::Shaders;
use rendom_geometry::RasterData;
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph as Passes};
use rendom_look::{FastStage, Look, with_library};

const BOUNCE_SAMPLE_BYTES: u64 = 28;

pub(super) struct Mirrors {
    water_reflection: bool,
    clear_screen: bool,
    bounce_tints: Option<Kernel>,
    bounce_columns: [Kernel; 2],
    sharp: Option<Kernel>,
}

impl Mirrors {
    pub(super) fn air_targets(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        view: crate::View,
    ) -> Option<[BufferId; 2]> {
        self.sharp.as_ref()?;
        (view != crate::View::Light).then(|| {
            [
                passes.temp_buffer("mirror camera transmittance", u64::from(data.moment.pixels()) * 4),
                passes.temp_buffer("mirror edge transmittance", u64::from(surfaces.max_edges) * 4),
            ]
        })
    }

    pub(super) fn record_mirrors(
        &self,
        passes: &mut Passes,
        inputs: MirrorInputs<'_>,
    ) {
        let MirrorInputs {
            data,
            surfaces,
            lighting,
            params,
            camera_air,
            bounce_columns,
            bounce_tints,
            light_grid,
            view,
        } = inputs;
        let (Some(kernel), Some([camera_air, edge_air])) = (&self.sharp, camera_air) else {
            return;
        };
        let FrameData { moment, stage, raster, rest } = *data;
        let params = FastShadeParams {
            edge_mode: params.edge_mode
                | u32::from(view.write_layers)
                | (u32::from(view.kind == crate::View::Mirrors) << 4),
            ..*params
        };
        let mut bind = Bind::new(passes, "fast mirrors", kernel)
            .constants("frame", &stage.frame)
            .constants("sparams", &params)
            .fog_wind(stage.fog_wind)
            .read("stage", stage.stage)
            .read("hits", surfaces.hits)
            .read("shown", surfaces.shown)
            .read("edge_hits", surfaces.edge_hits)
            .read("edge_shown", surfaces.edge_shown)
            .read("edge_pixels", surfaces.edge_pixels)
            .read("msaa_meta", surfaces.msaa_meta)
            .read("mirror_camera_air", camera_air)
            .read("mirror_edge_air", edge_air)
            .read("bounce_columns", bounce_columns.unwrap_or(stage.named))
            .read("named", stage.named)
            .read("spots", stage.spots)
            .read("lamps", stage.lamps)
            .read("briefs", stage.briefs)
            .read("clusters", stage.clusters)
            .read_optional("bounce_tints", bounce_tints.unwrap_or(stage.named))
            .read_optional("waters", stage.slots[2])
            .read("screens", stage.screens)
            .read("texels", stage.texels)
            .read("planes", raster.planes)
            .read("landed", raster.landed)
            .read("flying", raster.flying)
            .read("rest", rest)
            .read_optional("copy_rest", stage.copies)
            .read_optional("part_named", stage.part_named)
            .reflection_geometry(raster, stage, params.has_unlit != 0)
            .cut_rays(raster)
            .update("mean_image", lighting.mean_image)
            .update("linear_out", lighting.linear);
        if let Some(skins) = surfaces.skins {
            bind = bind.read_optional("skins", skins);
        }
        if let Some([faces, edges]) = surfaces.mesh_faces {
            bind = bind.read_optional("face_normals", faces).read_optional("edge_face_normals", edges);
        }
        for &(name, buffer) in surfaces.mesh_buffers.iter().chain(&stage.mesh_skin_buffers) {
            bind = bind.read_optional(name, buffer);
        }
        if let Some(grid) = light_grid {
            bind.pass = light_grid::bind_light_grid_read(bind.pass, bind.kernel, grid);
        }
        bind.threads(moment.size);
    }

    pub(super) fn sources(
        shaders: &Shaders,
        look: &Look<'_>,
        features: ShadeFeatures,
        surface_bounce: bool,
        batch: &mut ShaderBatch,
    ) {
        if features.reflections.sharp {
            let source = look
                .fast_air_source(shaders.engine("fast/mirror.slang"))
                .define("MESHES", u32::from(features.meshes))
                .define("SKINS", u32::from(features.skins))
                .define("MIRROR_WATER_HIT", u32::from(features.reflections.water))
                .define("TRACE_SURFACE_BOUNCE", u32::from(surface_bounce))
                .define("CUTS", u32::from(features.cuts))
                .define("COPY_BITS", look.fast_copy_bits())
                .define("USE_LIGHT_GRID", u32::from(features.light_grid));
            batch.push("mirrors", source);
        }
        if surface_bounce {
            batch.push(
                "bounce tints",
                with_library(
                    shaders
                        .engine("fast/bounce_tints.slang")
                        .define("BUILD_BOUNCE_TINTS", 1),
                ),
            );
        }
        let bounce_base = shaders.engine("fast/bounce_columns.slang");
        let mut bounce_trace = look
            .fast_air_source(bounce_base.clone())
            .define("TRACE_SURFACE_BOUNCE", u32::from(surface_bounce))
            .define("USE_LIGHT_GRID", u32::from(features.light_grid))
            .define("MESHES", u32::from(features.meshes))
            .define("CUTS", 0u32)
            .define("BOUNCE_FILTER", 0);
        if look.fast_copy_bits() != 0 {
            bounce_trace = bounce_trace.define("COPY_BITS", look.fast_copy_bits());
        }
        batch.push("bounce trace", bounce_trace);
        batch.push(
            "bounce filter",
            with_library(bounce_base.define("BOUNCE_FILTER", 1)),
        );
    }

    pub(super) fn take(
        compiled: &mut NamedKernels,
        features: ReflectionFeatures,
        surface_bounce: bool,
    ) -> Self {
        Self {
            water_reflection: features.water,
            clear_screen: features.clear_screen,
            bounce_tints: surface_bounce.then(|| compiled.take("bounce tints")),
            bounce_columns: [
                compiled.take("bounce trace"),
                compiled.take("bounce filter"),
            ],
            sharp: features.sharp.then(|| compiled.take("mirrors")),
        }
    }

    pub(super) fn needs_reflections(&self, preparation: super::Preparation) -> bool {
        self.water_reflection
            || (preparation == super::Preparation::Picture && (self.clear_screen || self.sharp.is_some()))
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReflectionFeatures {
    pub(super) water: bool,
    pub(super) clear_screen: bool,
    pub(super) sharp: bool,
}

impl ReflectionFeatures {
    pub(super) fn keeps_unlit(self) -> bool {
        self.water || self.clear_screen || self.sharp
    }
}

pub(super) struct MirrorInputs<'a> {
    pub(super) data: &'a FrameData<'a>,
    pub(super) surfaces: &'a SurfaceFrame,
    pub(super) lighting: &'a Lighting,
    pub(super) params: &'a FastShadeParams,
    pub(super) camera_air: Option<[BufferId; 2]>,
    pub(super) bounce_columns: Option<BufferId>,
    pub(super) bounce_tints: Option<BufferId>,
    pub(super) light_grid: Option<&'a LightGridBinding>,
    pub(super) view: &'a RenderView,
}

impl<'g, 'k> Bind<'g, 'k> {
    pub(super) fn reflection_geometry(
        mut self,
        raster: &RasterData,
        stage: &FastStage,
        with_unlit: bool,
    ) -> Self {
        self = self
            .read_optional(
                "refl_unlit",
                if with_unlit {
                    raster.unlit
                } else {
                    raster.landed
                },
            )
            .read_optional("refl_now", raster.now)
            .read_optional("refl_named", stage.named)
            .read_optional("refl_plain", stage.slots[0])
            .read_optional("refl_stone", stage.slots[1])
            .read_optional("refl_pane", stage.slots[3])
            .read_optional("refl_metal", stage.slots[4])
            .read_optional("refl_mesh_look", stage.mesh_looks);
        if let Some([mesh_of, meshes, triangles, corners, normals, colours]) = raster.meshes {
            self = self
                .read_optional("mesh_of", mesh_of)
                .read_optional("meshes", meshes)
                .read_optional("refl_triangles", triangles)
                .read_optional("refl_corners", corners)
                .read_optional("refl_normals", normals)
                .read_optional("refl_colours", colours);
        }
        self
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReflectionFrame {
    pub(super) trace: bool,
    pub(super) has_unlit: bool,
    pub(super) surface_bounce: bool,
    pub(super) indirect: bool,
}

pub(super) struct BounceInputs<'a> {
    pub(super) data: &'a FrameData<'a>,
    pub(super) surfaces: &'a SurfaceFrame,
    pub(super) params: &'a FastShadeParams,
    pub(super) frame: ReflectionFrame,
    pub(super) tints: Option<BufferId>,
    pub(super) light_grid: Option<&'a LightGridBinding>,
}

impl Mirrors {
    pub(super) fn frame(&self, data: &FrameData<'_>) -> ReflectionFrame {
        let trace = self.sharp.is_none() && (self.water_reflection || self.clear_screen);
        ReflectionFrame {
            trace,
            has_unlit: (trace || self.sharp.is_some()) && data.raster.has_unlit,
            surface_bounce: self.bounce_tints.is_some()
                && data.stage.bounce_objects > 0
                && data.has_shadow_geometry(),
            indirect: data.stage.indirect,
        }
    }

    pub(super) fn record_bounce_tints(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        frame: ReflectionFrame,
    ) -> Option<BufferId> {
        let stage = data.stage;
        let size = data.moment.size;
        let SurfaceFrame { hits, shown, .. } = *surfaces;
        let surface_bounce = self.bounce_tints.as_ref().filter(|_| frame.surface_bounce);
        let collect = surface_bounce?;
        let tints = passes.temp_buffer("bounce tints", 32 * u64::from(stage.bounce_objects));
        passes.fill(tints, 0);
        Bind::new(passes, "fast bounce tints", collect)
            .constants("frame", &stage.frame)
            .read("hits", hits)
            .read("shown", shown)
            .read("names", stage.named)
            .update("bounce_tints", tints)
            .threads(size.map(|n| n.div_ceil(4)));
        Some(tints)
    }

    pub(super) fn record_bounce(
        &self,
        passes: &mut Passes,
        inputs: BounceInputs<'_>,
    ) -> Option<BufferId> {
        let BounceInputs {
            data,
            surfaces,
            params: sparams_primary,
            frame,
            tints,
            light_grid,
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
            mesh_faces,
            ..
        } = *surfaces;
        let size = moment.size;
        if frame.indirect {
            let [trace, filter] = &self.bounce_columns;
            let grid = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(grid[0]) * u64::from(grid[1]) * BOUNCE_SAMPLE_BYTES;
            let sampled = passes.temp_buffer("bounce samples", bytes);
            let across = passes.temp_buffer("bounce horizontal", bytes);
            let filtered = passes.temp_buffer("filtered bounce", bytes);
            let mut trace = Bind::new(passes, "fast bounce trace", trace)
                .constants("frame", &stage.frame)
                .constants("sparams", sparams_primary)
                .fog_wind(stage.fog_wind)
                .read("hits", hits)
                .read("shown", shown)
                .read("stage", stage.stage)
                .read("lamps", stage.lamps)
                .read("spots", stage.spots)
                .read("rest", rest)
                .read_optional("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .read_optional("bounce_tints", tints.unwrap_or(stage.named))
                .read_optional("refl_view_hits", hits)
                .read_optional("refl_view_surfaces", shown)
                .reflection_geometry(raster, stage, frame.has_unlit)
                .cut_rays(raster);
            if let Some([faces, _]) = mesh_faces {
                trace = trace.read("face_normals", faces);
            }
            if let Some(lg) = light_grid {
                trace.pass = light_grid::bind_light_grid_read(trace.pass, trace.kernel, lg);
            }
            trace.write("bounce_out", sampled).threads(grid);
            for (axis, (input, output)) in [(sampled, across), (across, filtered)]
                .into_iter()
                .enumerate()
            {
                let params = FastShadeParams {
                    edge_mode: axis as u32,
                    ..*sparams_primary
                };
                Bind::new(passes, "fast bounce filter", filter)
                    .constants("frame", &stage.frame)
                    .constants("sparams", &params)
                    .read("hits", hits)
                    .read("bounce_in", input)
                    .write("bounce_out", output)
                    .threads(grid);
            }
            Some(filtered)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use rendom_gpu::{Device, DeviceOptions};
    use rendom_graph::{Graph, Runner};
    use rendom_shader::{Compiler, ShaderSource, engine_path};

    #[test]
    fn mirror_mixture_matches_shader() {
        let roughness = [0.1_f32, 0.249, 0.25, 0.251, 0.3, 0.35, 0.4, 0.449, 0.45, 0.451, 0.6];
        let size = std::mem::size_of_val(&roughness) as u64;
        let gpu = Device::new(DeviceOptions::default()).unwrap();
        let source = ShaderSource::file(engine_path("render/fast/mirror.slang").unwrap())
            .define("MIRROR_PICK_TABLE", 1);
        let kernel = gpu.kernel(&Compiler::new().compile(&source).unwrap()).unwrap();
        let mut graph = Graph::new("mirror mixture");
        let in_buffer = graph.temp_buffer("roughness", size);
        let out_buffer = graph.temp_buffer("mixture", size);
        graph.upload(in_buffer, &roughness);
        graph
            .pass("mirror mixture", &kernel)
            .read("roughness", in_buffer)
            .write("mixture", out_buffer)
            .threads([roughness.len() as u32, 1, 1]);
        let readback = graph.read_back(out_buffer);
        let result = Runner::new(&gpu).run(graph).unwrap();
        for (r, actual) in roughness.into_iter().zip(result.values::<f32>(readback).unwrap()) {
            let t = ((r - 0.25) / (0.45 - 0.25)).clamp(0.0, 1.0);
            let expected = t * t * (3.0 - 2.0 * t);
            assert!((actual - expected).abs() < 1e-6, "roughness {r}: {actual} != {expected}");
        }
    }
}
