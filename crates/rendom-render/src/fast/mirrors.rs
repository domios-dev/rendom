//! Water and clear-screen reflection bindings and diffuse bounce passes.

use super::kernels::{NamedKernels, ShaderBatch};
use super::light::{FastShadeParams, Lighting};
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
}

impl Mirrors {
    // The reflection stage will record here before bloom.
    pub(super) fn record_mirrors(
        &self,
        _passes: &mut Passes,
        _data: &FrameData<'_>,
        _surfaces: &SurfaceFrame,
        _lighting: &Lighting,
        _view: crate::View,
    ) {
    }

    pub(super) fn sources(
        shaders: &Shaders,
        look: &Look<'_>,
        surface_bounce: bool,
        use_light_grid: bool,
        has_meshes: bool,
        batch: &mut ShaderBatch,
    ) {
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
            .define("USE_LIGHT_GRID", u32::from(use_light_grid))
            .define("MESHES", u32::from(has_meshes))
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
        }
    }

    pub(super) fn needs_reflections(&self, preparation: super::Preparation) -> bool {
        self.water_reflection || (preparation == super::Preparation::Picture && self.clear_screen)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReflectionFeatures {
    pub(super) water: bool,
    pub(super) clear_screen: bool,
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
        if let Some([mesh_of, meshes, triangles, corners, _, colours]) = raster.meshes {
            self = self
                .read_optional("mesh_of", mesh_of)
                .read_optional("meshes", meshes)
                .read_optional("refl_triangles", triangles)
                .read_optional("refl_corners", corners)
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
        let trace = self.water_reflection || self.clear_screen;
        ReflectionFrame {
            trace,
            has_unlit: trace && data.raster.has_unlit,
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
