//! Water and clear-screen reflection bindings and diffuse bounce passes.

use super::kernels::ShaderBatch;
use super::light::FastShadeParams;
use super::light_grid::LightGridBinding;
use super::surfaces::SurfaceFrame;
use super::{Bind, Fast, FrameData, light_grid};
use crate::shaders::Shaders;
use rendom_geometry::RasterData;
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph as Passes};
use rendom_look::{FastStage, Look, with_library};

const BOUNCE_SAMPLE_BYTES: u64 = 28;

pub(super) struct Mirrors {
    pub(super) water_reflection: bool,
    pub(super) clear_screen: bool,
    pub(super) bounce_tints: Option<Kernel>,
    pub(super) bounce_columns: [Kernel; 2],
}

pub(super) fn push_sources(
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

impl<'g, 'k> Bind<'g, 'k> {
    pub(super) fn reflection_geometry(
        mut self,
        raster: &RasterData,
        stage: &FastStage,
        with_unlit: bool,
    ) -> Self {
        self = self
            .read(
                "refl_unlit",
                if with_unlit {
                    raster.unlit
                } else {
                    raster.landed
                },
            )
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
}

impl Fast<'_> {
    pub(super) fn record_bounce_tints(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        params: &FastShadeParams,
    ) -> BufferId {
        let stage = data.stage;
        let size = data.moment.size;
        let SurfaceFrame { hits, shown, .. } = *surfaces;
        let surface_bounce = self
            .mirrors
            .bounce_tints
            .as_ref()
            .filter(|_| params.surface_bounce != 0);
        let tints = if let Some(collect) = surface_bounce {
            let tints = passes.temp_buffer("bounce tints", 32 * u64::from(stage.bounce_objects));
            passes.fill(tints, 0);
            Bind::new(passes, "fast bounce tints", collect)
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

        tints
    }

    pub(super) fn record_bounce(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        sparams_primary: &FastShadeParams,
        tints: BufferId,
        lg_binding: Option<&LightGridBinding>,
    ) -> BufferId {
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
        let has_unlit = sparams_primary.has_unlit != 0;
        let bounce_columns = if stage.indirect {
            let [trace, filter] = &self.mirrors.bounce_columns;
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
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .read("bounce_tints", tints)
                .read("refl_view_hits", hits)
                .read("refl_view_surfaces", shown)
                .reflection_geometry(raster, stage, has_unlit)
                .cut_rays(raster);
            if let Some([faces, _]) = mesh_faces {
                trace = trace.read("face_normals", faces);
            }
            if let Some(lg) = lg_binding {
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
            filtered
        } else {
            stage.named
        };

        bounce_columns
    }
}
