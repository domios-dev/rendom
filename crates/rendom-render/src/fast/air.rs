//! Unified realtime volumetric air pipeline:
//! - Unified 3D froxel grid (`froxel_inject/light/filter/march`) for local fog, hall beams, shadowed lamps & smoke
//! - GPU terrain height & valley hollowness map (`terrain_height`) for ground-hugging steam & wind-torn valley banks
//! - Precomputed tileable 3D Perlin-Worley + detail noise (`cloud_noise`)
//! - 2D world-space cloud shadow map (`cloud_shadow`) casting shadows onto terrain, trees & sunbeams
//! - Adaptive half/quarter-res cloud & valley-steam raymarcher + depth-aware bilateral resolve (`cloud_march/filter`)
//! - Painted 2D weather maps, drawn 2D outlines, `.glb` 3D mould SDFs & `.rvol` 3D grids (`mould.rs`)
//!
//! Strictly opt-in: compiled and dispatched only when `rendom_look::uses_volumetric_air(scene)`
//! is true, leaving existing scenes bit-for-bit untouched.

use super::kernels::{NamedKernels, ShaderBatch};
use super::mould::VolumeAssets;
use super::light::FastShadeParams;
use super::light_grid::LightGridBinding;
use super::surfaces::SurfaceFrame;
use super::{Bind, Fast, FrameData};
use crate::shaders::Shaders;
use crate::simple::geometry::Geometry;
use rendom_core::math::{Vec3, add, rotate};
use rendom_core::{Error, Failure, Strikes, Tick};
use rendom_geometry::RasterData;
use rendom_gpu::{
    BlendMode, ClearColor, CompareOp, Device, Filter, Format, GraphicsPipeline,
    GraphicsPipelineDesc, Image, ImageDesc, Kernel,
};
use rendom_graph::{BufferId, DrawBuilder, Graph as Passes, ImageId, Runner};
use rendom_look::{FastStage, Look, with_library};
use rendom_scene::{Build, FrameState, Scene, WorldBox, object_pose_at, turn_from_angles};
use rendom_shader::{ShaderSource, Stage};
use std::path::Path;

/// Maximum active named air volumes evaluated per frame.
pub(crate) const MAX_AIR_VOLUMES: usize = 64;

const EXTRA_FLAG_MAP: u32 = 1u32 << 24;
const EXTRA_FLAG_MOULD: u32 = 1u32 << 25;
const EXTRA_FLAG_GRID: u32 = 1u32 << 26;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit, bytemuck::Zeroable)]
pub(crate) struct FroxelParams {
    pub dims: [u32; 3],
    pub volume_count: u32,
    pub z_far: f32,
    pub log_k: f32,
    pub inv_log_k: f32,
    pub global_fog: u32,
    pub cam_forward: Vec3,
    pub time: f32,
    pub wind_drift: Vec3,
    pub flags: u32,
    pub cloud_shadow_bounds: [f32; 4],
    pub wind_gust: [f32; 4],
    pub terrain_bounds: [f32; 4],
    pub terrain_z_range: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct AirVolumeGpu {
    pub center_shape: [f32; 4],
    pub half_size_radius: [f32; 4],
    pub inv_turn: [f32; 4],
    pub albedo_dense: [f32; 4],
    pub scatter_params: [f32; 4],
    pub shape_params: [f32; 4],
    pub vertical_params: [f32; 4],
    pub motion_params: [f32; 4],
    pub ember_params: [f32; 4],
    pub extra_meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct AirObstacleGpu {
    pub pos_radius: [f32; 4],
    pub vel_height: [f32; 4],
}

/// Maximum obstacle + swept-wake trail nodes generating stateless fog parting and Karman swirls.
const MAX_AIR_OBSTACLES: usize = 64;

/// Deterministic past-time offsets (seconds) sampled per moving figure to build a stateless wake trail.
const WAKE_TRAIL_AGES: [f32; 10] = [0.0, 0.28, 0.58, 0.92, 1.30, 1.72, 2.20, 2.75, 3.35, 4.00];

/// One spine segment of an alpha-blended volumetric air ribbon sheet (crest sand plume or ground sand snake).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct AirRibbonSegGpu {
    pub p0_s0: [f32; 4],
    pub p1_s1: [f32; 4],
    pub flow_len: [f32; 4],
    pub meta: [u32; 4],
}

/// Downwind quad subdivisions per ribbon segment (matches `RIBBON_U_SEGS` in `air_ribbons.slang`).
const RIBBON_VERTS_PER_SEG: u32 = 12 * 6;

/// Compiled volumetric air + cloud kernels, ribbon graphics pipeline, and precomputed 3D noise / volume assets.
pub(crate) struct FroxelAir {
    inject: Kernel,
    light: Kernel,
    filter: Kernel,
    march: Kernel,
    terrain_trace: Kernel,
    terrain_hollow: Kernel,
    cloud_shadow: Kernel,
    cloud_march: Kernel,
    cloud_filter: Kernel,
    ribbon_pipe: GraphicsPipeline,
    shape_noise: Image,
    detail_noise: Image,
    dummy_scatter: Image,
    dummy_cloud: Image,
    dummy_depth: Image,
    dummy_terrain: Image,
    dummy_shadow: Image,
    dummy_ribbons: Image,
    assets: VolumeAssets,
}

/// Per-frame GPU outputs produced by [`FroxelAir::record`] for `shade.slang`.
pub(crate) struct FroxelOutputs {
    pub params: FroxelParams,
    pub scatter: ImageId,
    pub media: ImageId,
    pub cloud_scatter: ImageId,
    pub cloud_depth: ImageId,
    pub cloud_shadow: ImageId,
    pub ribbons: ImageId,
}

/// Tiny 1x1 / 1x1x2 neutral textures bound to `shade.slang` when `FroxelAir` is inactive,
/// so toggling `froxel` never recompiles `shade.slang`.
pub(crate) struct FroxelDummy {
    scatter: Image,
    cloud: Image,
    depth: Image,
    shadow: Image,
    ribbons: Image,
}

impl FroxelDummy {
    pub(crate) fn new(gpu: &Device) -> Result<Self, Error> {
        let gpu_err = |e: rendom_gpu::Error| Error::new(Failure::Engine, "air.gpu", e.message, e.next_step);
        let upload_tiny = |name: &str, desc: ImageDesc, bytes: &[u8]| -> Result<Image, Error> {
            let img = gpu.image(name, desc).map_err(gpu_err)?;
            let staging = gpu.upload(&format!("{name} upload"), bytes).map_err(gpu_err)?;
            let mut cmd = gpu.commands().map_err(gpu_err)?;
            cmd.copy_buffer_to_image(&staging, &img).map_err(gpu_err)?;
            gpu.submit(cmd).map_err(gpu_err)?;
            Ok(img)
        };
        Ok(Self {
            scatter: upload_tiny(
                "air dummy scatter",
                // Two layers: an image one layer deep counts as flat, and the shader reads a volume.
                ImageDesc::volume(1, 1, 2, Format::Rgba16Float),
                &[0u8, 0, 0, 0, 0, 0, 0x00, 0x3c, 0, 0, 0, 0, 0, 0, 0x00, 0x3c],
            )?,
            cloud: upload_tiny(
                "air dummy cloud",
                ImageDesc::new(1, 1, Format::Rgba16Float),
                &[0u8, 0, 0, 0, 0, 0, 0x00, 0x3c],
            )?,
            depth: upload_tiny(
                "air dummy depth",
                ImageDesc::new(1, 1, Format::R32Float),
                &1.0e5f32.to_le_bytes(),
            )?,
            shadow: upload_tiny(
                "air dummy shadow",
                ImageDesc::new(1, 1, Format::R16Float),
                &[0x00u8, 0x3c],
            )?,
            ribbons: upload_tiny(
                "air dummy ribbons",
                ImageDesc::new(1, 1, Format::Rgba16Float),
                &[0u8; 8],
            )?,
        })
    }

    pub(crate) fn outputs(&self, passes: &mut Passes) -> FroxelOutputs {
        let scatter = passes.image(&self.scatter);
        FroxelOutputs {
            params: bytemuck::Zeroable::zeroed(),
            scatter,
            media: scatter,
            cloud_scatter: passes.image(&self.cloud),
            cloud_depth: passes.image(&self.depth),
            cloud_shadow: passes.image(&self.shadow),
            ribbons: passes.image(&self.ribbons),
        }
    }
}

impl FroxelAir {
    pub(crate) fn ribbon_sources(shaders: &Shaders) -> [ShaderSource; 2] {
        let base = with_library(shaders.engine("fast/air_ribbons.slang"));
        [
            base.clone()
                .define("RIBBON_STAGE", 0)
                .entry("vs_ribbon")
                .stage(Stage::Vertex),
            base.define("RIBBON_STAGE", 1)
                .entry("fs_ribbon")
                .stage(Stage::Fragment),
        ]
    }

    pub(super) fn push_sources(
        shaders: &Shaders,
        look: &Look<'_>,
        use_light_grid: bool,
        has_spot_beams: bool,
        batch: &mut ShaderBatch,
    ) -> Result<(), Error> {
        let inject = look.fast_air_source(shaders.engine("fast/froxel_inject.slang"));
        let light = look
            .fast_air_source(shaders.engine("fast/froxel_light.slang"))
            .define("USE_LIGHT_GRID", u32::from(use_light_grid))
            .define("FROXEL_SPOT_BEAMS", u32::from(has_spot_beams));
        let filter = with_library(shaders.engine("fast/froxel_filter.slang"));
        let march = with_library(shaders.engine("fast/froxel_march.slang"));
        let noise0 = shaders.engine("fast/cloud_noise.slang").define("NOISE_PASS", 0);
        let noise1 = shaders.engine("fast/cloud_noise.slang").define("NOISE_PASS", 1);
        let terr0 = look
            .fast_air_source(shaders.engine("fast/terrain_height.slang"))
            .define("TERRAIN_HOLLOW", 0);
        let terr1 = with_library(
            shaders.engine("fast/terrain_height.slang").define("TERRAIN_HOLLOW", 1),
        );
        let cshadow = look.fast_air_source(shaders.engine("fast/cloud_shadow.slang"));
        let cmarch = look.fast_air_source(shaders.engine("fast/cloud_march.slang"));
        let cfilter = with_library(shaders.engine("fast/cloud_filter.slang"));

        batch.push("froxel inject", inject);
        batch.push("froxel light", light);
        batch.push("froxel filter", filter);
        batch.push("froxel march", march);
        batch.push("cloud noise base", noise0);
        batch.push("cloud noise detail", noise1);
        batch.push("terrain height trace", terr0);
        batch.push("terrain hollowness", terr1);
        batch.push("cloud shadow", cshadow);
        batch.push("cloud march", cmarch);
        batch.push("cloud filter", cfilter);
        Ok(())
    }

    pub(super) fn init(
        gpu: &Device,
        shaders: &mut Shaders,
        _look: &Look<'_>,
        scene: &Scene,
        folder: &Path,
        compiled: &mut NamedKernels,
    ) -> Result<Self, Error> {
        let inject = compiled.take("froxel inject");
        let light = compiled.take("froxel light");
        let filter = compiled.take("froxel filter");
        let march = compiled.take("froxel march");
        let noise0 = compiled.take("cloud noise base");
        let noise1 = compiled.take("cloud noise detail");
        let terrain_trace = compiled.take("terrain height trace");
        let terrain_hollow = compiled.take("terrain hollowness");
        let cloud_shadow = compiled.take("cloud shadow");
        let cloud_march = compiled.take("cloud march");
        let cloud_filter = compiled.take("cloud filter");

        let gpu_err = |e: rendom_gpu::Error| Error::new(Failure::Engine, "air.gpu", e.message, e.next_step);
        let [ribbon_vs_src, ribbon_fs_src] = Self::ribbon_sources(shaders);
        shaders.ahead(&[&ribbon_vs_src, &ribbon_fs_src]);
        let vs_ribbon = shaders.compile(&ribbon_vs_src)?;
        let fs_ribbon = shaders.compile(&ribbon_fs_src)?;
        let ribbon_pipe = gpu
            .graphics_pipeline(&GraphicsPipelineDesc {
                name: "fast.air.ribbons",
                vertex: &vs_ribbon,
                fragment: &fs_ribbon,
                color_formats: &[Format::Rgba16Float],
                depth_format: None,
                samples: 1,
                cull_back: false,
                depth_test: false,
                depth_write: false,
                depth_compare: CompareOp::Always,
                blend: BlendMode::Premultiplied,
            })
            .map_err(gpu_err)?;
        let shape_noise = gpu
            .image("cloud shape noise 128", ImageDesc::volume(128, 128, 128, Format::Rgba8))
            .map_err(gpu_err)?;
        let detail_noise = gpu
            .image("cloud detail noise 32", ImageDesc::volume(32, 32, 32, Format::Rgba8))
            .map_err(gpu_err)?;

        // Precompute tileable 3D Perlin-Worley + detail noise ONCE on startup (< 1.5 ms total).
        let mut runner = Runner::new(gpu);
        let mut g = Passes::new("cloud noise init");
        let s_id = g.image(&shape_noise);
        let d_id = g.image(&detail_noise);
        g.pass("cloud noise 128", &noise0)
            .write("out_noise", s_id)
            .threads([128, 128, 128]);
        g.pass("cloud noise 32", &noise1)
            .write("out_noise", d_id)
            .threads([32, 32, 32]);
        let frame = runner.start(g).map_err(gpu_err)?;
        runner.finish(frame).map_err(gpu_err)?;

        let assets = VolumeAssets::load(gpu, scene, folder)?;

        let upload_tiny = |name: &str, desc: ImageDesc, bytes: &[u8]| -> Result<Image, Error> {
            let img = gpu.image(name, desc).map_err(gpu_err)?;
            let staging = gpu.upload(&format!("{name} upload"), bytes).map_err(gpu_err)?;
            let mut cmd = gpu.commands().map_err(gpu_err)?;
            cmd.copy_buffer_to_image(&staging, &img).map_err(gpu_err)?;
            gpu.submit(cmd).map_err(gpu_err)?;
            Ok(img)
        };
        // Pre-initialized 1x1 / 1x1x2 neutral fallback textures (zero graph read-before-write errors
        // when a scene uses only froxels OR only clouds/valley-steam!).
        let dummy_scatter = upload_tiny(
            "air dummy scatter",
            // Two layers: an image one layer deep counts as flat, and the shader reads a volume.
            ImageDesc::volume(1, 1, 2, Format::Rgba16Float),
            &[0u8, 0, 0, 0, 0, 0, 0x00, 0x3c, 0, 0, 0, 0, 0, 0, 0x00, 0x3c], // (0, 0, 0, 1.0f16)
        )?;
        let dummy_cloud = upload_tiny(
            "air dummy cloud",
            ImageDesc::new(1, 1, Format::Rgba16Float),
            &[0u8, 0, 0, 0, 0, 0, 0x00, 0x3c], // (0, 0, 0, 1.0f16)
        )?;
        let dummy_depth = upload_tiny(
            "air dummy depth",
            ImageDesc::new(1, 1, Format::R32Float),
            &1.0e5f32.to_le_bytes(),
        )?;
        let dummy_terrain = upload_tiny(
            "air dummy terrain",
            ImageDesc::new(1, 1, Format::Rgba16Float),
            &[0u8; 8],
        )?;
        let dummy_shadow = upload_tiny(
            "air dummy shadow",
            ImageDesc::new(1, 1, Format::R16Float),
            &[0x00u8, 0x3c], // 1.0f16
        )?;
        let dummy_ribbons = upload_tiny(
            "air dummy ribbons",
            ImageDesc::new(1, 1, Format::Rgba16Float),
            &[0u8; 8], // (0, 0, 0, 0)
        )?;

        Ok(Self {
            inject,
            light,
            filter,
            march,
            terrain_trace,
            terrain_hollow,
            cloud_shadow,
            cloud_march,
            cloud_filter,
            ribbon_pipe,
            shape_noise,
            detail_noise,
            dummy_scatter,
            dummy_cloud,
            dummy_depth,
            dummy_terrain,
            dummy_shadow,
            dummy_ribbons,
            assets,
        })
    }

    /// Packs scene volumes, selects slice-free froxel, cloud & ribbon parameters, and records the GPU passes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        passes: &mut Passes,
        scene: &Scene,
        strikes: &Strikes,
        geometry: &Geometry,
        state: &FrameState,
        size: [u32; 2],
        cam_forward: Vec3,
        cam: &impl bytemuck::NoUninit,
        stage: &FastStage,
        raster: &RasterData,
        hits: BufferId,
        sparams: &impl bytemuck::NoUninit,
        light_grid: Option<&super::light_grid::LightGridBinding>,
    ) -> Result<FroxelOutputs, Error> {
        let packed = pack_volumes(scene, strikes, geometry, state, &self.assets)?;

        let global_fog = scene.looks.iter().any(|(name, look)| {
            matches!(look.kind.as_str(), "air.fog" | "air.cold_fog")
                && state
                    .values
                    .get(&rendom_core::Name::new(&format!("{name}.froxel")).unwrap_or_else(|_| name.clone()))
                    .copied()
                    .or_else(|| {
                        look.values
                            .iter()
                            .find(|(k, _)| k.as_str() == "froxel")
                            .and_then(|(_, v)| v.first().copied())
                    })
                    .unwrap_or(0.0)
                    > 0.5
        });

        let has_froxel_media = global_fog || packed.has_froxel_volume;
        let has_cloud_pass = packed.has_cloud_pass;
        let has_cloud_shadow = packed.cloud_shadow_bounds[2] > 0.0;
        let has_terrain_map = packed.terrain_bounds[2] > 0.0;

        // Resolution-adaptive budget:
        // - Froxels: 160x90x128 at 1080p, 160x90x96 at 4K (decoupled from 4K pixel count!)
        // - Cloud / valley steam raymarch: half-res (step=2) at 1080p, quarter-res (step=4) at 4K -> <= 3 ms at 4K!
        let is_4k = size[0] > 2048 || size[1] > 1200;
        let dims = if is_4k {
            [160u32, 90, 96]
        } else {
            [160u32, 90, 128]
        };
        let cloud_step: u32 = if is_4k { 4 } else { 2 };
        let cloud_dims = [size[0].div_ceil(cloud_step), size[1].div_ceil(cloud_step)];

        let z_far = packed.max_near_extent.clamp(24.0, 320.0);
        let k: f32 = 160.0;
        let log_k = k.ln();

        let (wind_drift, wind_gust) = scene.wind.as_ref().map_or(
            ([0.0; 3], [20.0, 0.0, 0.0, 0.0]),
            |w| {
                let s = w.settings();
                let rad = s.direction.to_radians();
                (
                    [s.speed * rad.cos(), s.speed * rad.sin(), 0.0],
                    [s.gust_size, s.gust_strength, s.turbulence, s.irregularity],
                )
            },
        );

        let has_ribbons = !packed.ribbon_segs.is_empty();
        let flags = u32::from(has_cloud_shadow)
            | (u32::from(has_cloud_pass) << 2)
            | (u32::from(has_terrain_map) << 3)
            | (u32::from(packed.has_desert_wind) << 4)
            | (u32::from(has_ribbons) << 5)
            | (((packed.obstacles.len().min(MAX_AIR_OBSTACLES)) as u32) << 24);

        let params = FroxelParams {
            dims,
            volume_count: packed.volumes.len() as u32,
            z_far,
            log_k,
            inv_log_k: 1.0 / log_k,
            global_fog: u32::from(global_fog),
            cam_forward,
            time: state.tick.seconds() as f32,
            wind_drift,
            flags,
            cloud_shadow_bounds: packed.cloud_shadow_bounds,
            wind_gust,
            terrain_bounds: packed.terrain_bounds,
            terrain_z_range: [
                packed.terrain_z[0],
                packed.terrain_z[1],
                cloud_step as f32,
                if has_froxel_media { 1.0 } else { 0.0 },
            ],
        };

        let upload_buf = |passes: &mut Passes, name: &str, bytes: &[u8]| -> BufferId {
            let id = passes.temp_buffer(name, bytes.len() as u64);
            passes.upload(id, bytes);
            id
        };
        let volumes_buf = if packed.volumes.is_empty() {
            upload_buf(passes, "air volumes", bytemuck::bytes_of(&zero_volume()))
        } else {
            upload_buf(passes, "air volumes", bytemuck::cast_slice(&packed.volumes))
        };
        let paths_buf = if packed.paths.is_empty() {
            upload_buf(passes, "air paths", bytemuck::cast_slice(&[[0.0f32; 4]]))
        } else {
            upload_buf(passes, "air paths", bytemuck::cast_slice(&packed.paths))
        };
        let outlines_buf = if packed.outlines.is_empty() {
            upload_buf(passes, "air outlines", bytemuck::cast_slice(&[[0.0f32; 2]]))
        } else {
            upload_buf(passes, "air outlines", bytemuck::cast_slice(&packed.outlines))
        };
        let obstacles_buf = if packed.obstacles.is_empty() {
            upload_buf(
                passes,
                "air obstacles",
                bytemuck::bytes_of(&AirObstacleGpu {
                    pos_radius: [0.0; 4],
                    vel_height: [0.0; 4],
                }),
            )
        } else {
            upload_buf(passes, "air obstacles", bytemuck::cast_slice(&packed.obstacles))
        };

        let shape_tex = passes.image(&self.shape_noise);
        let detail_tex = passes.image(&self.detail_noise);
        let weather_tex = passes.image(&self.assets.weather_map);
        let mould_tex = passes.image(&self.assets.mould_tex);

        // 1. Terrain height, crest/hollowness & slope map (512x512 RGBA16F, < 0.08 ms)
        //    drives both desert crest sand plumes/snakes AND wind-shredded valley steam!
        let terrain_tex = if has_terrain_map {
            let raw_h = passes.temp_image("air terrain height", ImageDesc::new(512, 512, Format::R32Float));
            let terr = passes.temp_image("air terrain hollow", ImageDesc::new(512, 512, Format::Rgba16Float));
            {
                let mut p = passes.pass("air terrain trace", &self.terrain_trace);
                p = bind_optional_common(p, &self.terrain_trace, stage);
                if self.terrain_trace.layout().param("sparams").is_some() {
                    p = p.constants("sparams", sparams);
                }
                p = p.constants("fp", &params).write("out_height", raw_h);
                if self.terrain_trace.layout().param("planes").is_some() {
                    p = p.read("planes", raster.planes);
                }
                if self.terrain_trace.layout().param("landed").is_some() {
                    p = p.read("landed", raster.landed);
                }
                if self.terrain_trace.layout().param("flying").is_some() {
                    p = p.read("flying", raster.flying);
                }
                p.threads([512, 512, 1]);
            }
            {
                let mut p = passes.pass("air terrain hollow", &self.terrain_hollow);
                p = bind_optional_common(p, &self.terrain_hollow, stage);
                p.constants("fp", &params)
                    .read("in_height", raw_h)
                    .write("out_terrain", terr)
                    .threads([512, 512, 1]);
            }
            terr
        } else {
            passes.image(&self.dummy_terrain)
        };

        // 2. 2D Cloud Shadow Map (512x512 R16F, < 0.15 ms) casting shadows onto terrain, trees & sunbeams!
        let cloud_shadow_img = if has_cloud_shadow {
            let cs = passes.temp_image("air cloud shadow", ImageDesc::new(512, 512, Format::R16Float));
            let mut p = passes.pass("air cloud shadow", &self.cloud_shadow);
            p = bind_optional_common(p, &self.cloud_shadow, stage);
            p = bind_cloud_textures(
                p,
                &self.cloud_shadow,
                shape_tex,
                detail_tex,
                weather_tex,
                mould_tex,
                terrain_tex,
            );
            p = p
                .constants("fp", &params)
                .read("stage", stage.stage)
                .read("volumes", volumes_buf)
                .read("air_paths", paths_buf)
                .read("air_outlines", outlines_buf)
                .write("out_shadow", cs);
            if self.cloud_shadow.layout().param("air_obstacles").is_some() {
                p = p.read("air_obstacles", obstacles_buf);
            }
            p.threads([512, 512, 1]);
            cs
        } else {
            passes.image(&self.dummy_shadow)
        };

        // 3. Unified Froxel Air Passes (only dispatched when near fog/smoke/global froxel fog is active!).
        let (scatter, media_img) = if has_froxel_media {
            let desc3d = ImageDesc::volume(dims[0], dims[1], dims[2], Format::Rgba16Float);
            let media = passes.temp_image("froxel media", desc3d);
            let emit = passes.temp_image("froxel emit", desc3d);
            let extra = passes.temp_image("froxel extra", desc3d);
            let light_raw = passes.temp_image("froxel light raw", desc3d);
            let light_flt = passes.temp_image("froxel light filtered", desc3d);
            let sc = passes.temp_image("froxel scatter", desc3d);

            {
                let mut p = passes.pass("froxel inject", &self.inject);
                p = bind_optional_common(p, &self.inject, stage);
                p = p
                    .constants("fp", &params)
                    .read("stage", stage.stage)
                    .read("volumes", volumes_buf)
                    .read("air_paths", paths_buf)
                    .read("air_outlines", outlines_buf)
                    .write("out_media", media)
                    .write("out_emit", emit)
                    .write("out_extra", extra);
                if self.inject.layout().param("air_obstacles").is_some() {
                    p = p.read("air_obstacles", obstacles_buf);
                }
                p.threads(dims);
            }
            {
                let mut p = passes.pass("froxel light", &self.light);
                p = bind_optional_common(p, &self.light, stage);
                if self.light.layout().param("sparams").is_some() {
                    p = p.constants("sparams", sparams);
                }
                p = p
                    .constants("fp", &params)
                    .read("stage", stage.stage)
                    .read("volumes", volumes_buf)
                    .read("air_paths", paths_buf)
                    .read("air_outlines", outlines_buf)
                    .read("in_media", media)
                    .read("in_emit", emit)
                    .read("in_extra", extra)
                    .write("out_light", light_raw);
                if self.light.layout().param("cloud_shadow_map").is_some() {
                    p = p.read("cloud_shadow_map", cloud_shadow_img);
                }
                if self.light.layout().param("froxel_sampler").is_some() {
                    p = p.sampler("froxel_sampler", Filter::Linear);
                }
                for (name, buf) in [
                    ("lamps", stage.lamps),
                    ("briefs", stage.briefs),
                    ("clusters", stage.clusters),
                    ("spots", stage.spots),
                    ("planes", raster.planes),
                ] {
                    if self.light.layout().param(name).is_some() {
                        p = p.read(name, buf);
                    }
                }
                if self.light.layout().param("landed").is_some() {
                    p = p.read("landed", raster.landed);
                }
                if self.light.layout().param("flying").is_some() {
                    p = p.read("flying", raster.flying);
                }
                if let Some(lg) = light_grid {
                    p = super::light_grid::bind_light_grid_read(p, &self.light, lg);
                }
                p.threads(dims);
            }
            {
                let mut p = passes.pass("froxel filter", &self.filter);
                p = bind_optional_common(p, &self.filter, stage);
                p.constants("fp", &params)
                    .read("in_light", light_raw)
                    .write("out_light", light_flt)
                    .threads(dims);
            }
            {
                let mut p = passes.pass("froxel march", &self.march);
                p = bind_optional_common(p, &self.march, stage);
                p.constants("fp", &params)
                    .read("in_light", light_flt)
                    .write("out_scatter", sc)
                    .threads([dims[0], dims[1], 1]);
            }
            (sc, media)
        } else {
            let dummy = passes.image(&self.dummy_scatter);
            (dummy, dummy)
        };

        // 4. Dedicated Half/Quarter-Res Cloud & Ground-Hugging Valley Steam Raymarcher + Bilateral Filter!
        let (cloud_scatter, cloud_depth) = if has_cloud_pass {
            let raw_c = passes.temp_image(
                "air cloud raw",
                ImageDesc::new(cloud_dims[0], cloud_dims[1], Format::Rgba16Float),
            );
            let flt_c = passes.temp_image(
                "air cloud filtered",
                ImageDesc::new(cloud_dims[0], cloud_dims[1], Format::Rgba16Float),
            );
            let depth_c = passes.temp_image(
                "air cloud depth",
                ImageDesc::new(cloud_dims[0], cloud_dims[1], Format::R32Float),
            );
            {
                let mut p = passes.pass("air cloud march", &self.cloud_march);
                p = bind_optional_common(p, &self.cloud_march, stage);
                if self.cloud_march.layout().param("sparams").is_some() {
                    p = p.constants("sparams", sparams);
                }
                p = bind_cloud_textures(
                    p,
                    &self.cloud_march,
                    shape_tex,
                    detail_tex,
                    weather_tex,
                    mould_tex,
                    terrain_tex,
                );
                p = p
                    .constants("fp", &params)
                    .read("stage", stage.stage)
                    .read("hits", hits)
                    .read("volumes", volumes_buf)
                    .read("air_paths", paths_buf)
                    .read("air_outlines", outlines_buf)
                    .write("out_cloud", raw_c)
                    .write("out_depth", depth_c);
                if self.cloud_march.layout().param("air_obstacles").is_some() {
                    p = p.read("air_obstacles", obstacles_buf);
                }
                if self.cloud_march.layout().param("cloud_shadow_map").is_some() {
                    p = p.read("cloud_shadow_map", cloud_shadow_img);
                }
                if self.cloud_march.layout().param("planes").is_some() {
                    p = p.read("planes", raster.planes);
                }
                if self.cloud_march.layout().param("landed").is_some() {
                    p = p.read("landed", raster.landed);
                }
                if self.cloud_march.layout().param("flying").is_some() {
                    p = p.read("flying", raster.flying);
                }
                p.threads([cloud_dims[0], cloud_dims[1], 1]);
            }
            {
                let mut p = passes.pass("air cloud filter", &self.cloud_filter);
                p = bind_optional_common(p, &self.cloud_filter, stage);
                if self.cloud_filter.layout().param("fp").is_some() {
                    p = p.constants("fp", &params);
                }
                p.read("in_cloud", raw_c)
                    .read("in_depth", depth_c)
                    .write("out_cloud", flt_c)
                    .threads([cloud_dims[0], cloud_dims[1], 1]);
            }
            (flt_c, depth_c)
        } else {
            (passes.image(&self.dummy_cloud), passes.image(&self.dummy_depth))
        };

        // 5. Full-Resolution Hardware Alpha-Blended Air Ribbon Sheets (crest sand plumes & ground snakes, < 0.2 ms!).
        let ribbons_img = if has_ribbons {
            let ribbon_buf = upload_buf(
                passes,
                "air ribbon segs",
                bytemuck::cast_slice(&packed.ribbon_segs),
            );
            let out_rb = passes.temp_image(
                "air ribbons",
                ImageDesc::new(size[0], size[1], Format::Rgba16Float),
            );
            let layout = self.ribbon_pipe.layout();
            let mut draw = DrawBuilder::new(&self.ribbon_pipe)
                .constants("fp", &params)
                .constants("cam", cam)
                .read("volumes", volumes_buf)
                .read("ribbon_segs", ribbon_buf)
                .read("air_obstacles", obstacles_buf)
                .read("hits", hits)
                .read("stage", stage.stage)
                .read("cloud_shape_tex", shape_tex)
                .read("cloud_detail_tex", detail_tex)
                .sampler("cloud_wrap_sampler", Filter::LinearWrap);
            if layout.param("frame").is_some() {
                draw = draw.constants("frame", &stage.frame);
            }
            if layout.param("sparams").is_some() {
                draw = draw.constants("sparams", sparams);
            }
            if layout.param("planes").is_some() {
                draw = draw.read("planes", raster.planes);
            }
            if layout.param("landed").is_some() {
                draw = draw.read("landed", raster.landed);
            }
            if layout.param("flying").is_some() {
                draw = draw.read("flying", raster.flying);
            }
            passes
                .render_pass("air ribbons", size[0], size[1])
                .color_clear(out_rb, ClearColor::Float([0.0; 4]))
                .draw_direct(
                    draw,
                    RIBBON_VERTS_PER_SEG,
                    packed.ribbon_segs.len() as u32,
                    0,
                    0,
                )
                .finish();
            out_rb
        } else {
            passes.image(&self.dummy_ribbons)
        };

        Ok(FroxelOutputs {
            params,
            scatter,
            media: media_img,
            cloud_scatter,
            cloud_depth,
            cloud_shadow: cloud_shadow_img,
            ribbons: ribbons_img,
        })
    }
}

fn bind_optional_common<'g>(
    mut pass: rendom_graph::PassBuilder<'g>,
    kernel: &Kernel,
    stage: &FastStage,
) -> rendom_graph::PassBuilder<'g> {
    let layout = kernel.layout();
    if layout.param("frame").is_some() {
        pass = pass.constants("frame", &stage.frame);
    }
    if let Some(grid) = stage.fog_wind {
        if layout.param("fogMotion").is_some() || layout.param("fogWindMap").is_some() {
            pass = grid.bind(pass);
        }
    }
    pass
}

fn bind_cloud_textures<'g>(
    mut pass: rendom_graph::PassBuilder<'g>,
    kernel: &Kernel,
    shape_tex: ImageId,
    detail_tex: ImageId,
    weather_tex: ImageId,
    mould_tex: ImageId,
    terrain_tex: ImageId,
) -> rendom_graph::PassBuilder<'g> {
    let layout = kernel.layout();
    for (name, img) in [
        ("cloud_shape_tex", shape_tex),
        ("cloud_detail_tex", detail_tex),
        ("weather_map", weather_tex),
        ("mould_tex", mould_tex),
        ("terrain_map", terrain_tex),
    ] {
        if layout.param(name).is_some() {
            pass = pass.read(name, img);
        }
    }
    if layout.param("cloud_wrap_sampler").is_some() {
        pass = pass.sampler("cloud_wrap_sampler", Filter::LinearWrap);
    }
    if layout.param("cloud_clamp_sampler").is_some() {
        pass = pass.sampler("cloud_clamp_sampler", Filter::Linear);
    }
    pass
}

/// Binds [`FroxelOutputs`] to `shade.slang` when `FROXEL_AIR` is active.
pub(crate) fn bind_froxel_read<'g>(
    mut pass: rendom_graph::PassBuilder<'g>,
    kernel: &Kernel,
    out: &FroxelOutputs,
) -> rendom_graph::PassBuilder<'g> {
    let layout = kernel.layout();
    if layout.param("froxel_params").is_some() {
        pass = pass.constants("froxel_params", &out.params);
    }
    if layout.param("froxel_scatter").is_some() {
        pass = pass.read("froxel_scatter", out.scatter);
    }
    if layout.param("froxel_media").is_some() {
        pass = pass.read("froxel_media", out.media);
    }
    if layout.param("cloud_scatter").is_some() {
        pass = pass.read("cloud_scatter", out.cloud_scatter);
    }
    if layout.param("cloud_depth").is_some() {
        pass = pass.read("cloud_depth", out.cloud_depth);
    }
    if layout.param("cloud_shadow_map").is_some() {
        pass = pass.read("cloud_shadow_map", out.cloud_shadow);
    }
    if layout.param("air_ribbons").is_some() {
        pass = pass.read("air_ribbons", out.ribbons);
    }
    if layout.param("froxel_sampler").is_some() {
        pass = pass.sampler("froxel_sampler", Filter::Linear);
    }
    pass
}

fn shape_code(shape: &str) -> u32 {
    match shape {
        "sphere" => 1,
        "slab" => 2,
        "path" => 3,
        "mould" => 4,
        "grid" => 5,
        "ribbon" => 6,
        _ => 0,
    }
}

fn zero_volume() -> AirVolumeGpu {
    AirVolumeGpu {
        center_shape: [0.0; 4],
        half_size_radius: [0.0; 4],
        inv_turn: [0.0, 0.0, 0.0, 1.0],
        albedo_dense: [0.0; 4],
        scatter_params: [0.0; 4],
        shape_params: [0.0; 4],
        vertical_params: [0.0; 4],
        motion_params: [0.0; 4],
        ember_params: [0.0; 4],
        extra_meta: [0; 4],
    }
}

struct PackedVolumes {
    volumes: Vec<AirVolumeGpu>,
    paths: Vec<[f32; 4]>,
    outlines: Vec<[f32; 2]>,
    obstacles: Vec<AirObstacleGpu>,
    ribbon_segs: Vec<AirRibbonSegGpu>,
    max_near_extent: f32,
    has_froxel_volume: bool,
    has_cloud_pass: bool,
    has_desert_wind: bool,
    cloud_shadow_bounds: [f32; 4],
    terrain_bounds: [f32; 4],
    terrain_z: [f32; 2],
}

fn pack_volumes(
    scene: &Scene,
    strikes: &Strikes,
    geometry: &Geometry,
    state: &FrameState,
    assets: &VolumeAssets,
) -> Result<PackedVolumes, Error> {
    let mut volumes = Vec::new();
    let mut paths = Vec::new();
    let mut outlines = Vec::new();
    let mut obstacles = Vec::new();
    let mut ribbon_segs = Vec::new();
    let mut max_extent: f32 = 80.0;
    let mut has_froxel_volume = false;
    let mut has_cloud_pass = false;
    let mut has_desert_wind = false;

    let mut cs_min = [f32::INFINITY; 2];
    let mut cs_max = [f32::NEG_INFINITY; 2];
    let mut cs_ref_z = f32::INFINITY;

    let mut terr_min = [f32::INFINITY; 2];
    let mut terr_max = [f32::NEG_INFINITY; 2];
    let mut terr_z = [f32::INFINITY, f32::NEG_INFINITY];
    let mut need_terrain = false;

    let eye = state.camera.pos;

    for obj in scene.by_name() {
        if obj.hidden || volumes.len() >= MAX_AIR_VOLUMES {
            continue;
        }
        let Build::Volume {
            shape,
            path,
            radius,
            outline,
            map,
            mould,
            grid,
            seed,
        } = &obj.build
        else {
            continue;
        };
        let Some(vol) = rendom_look::volume_of(scene, &obj.look, state)? else {
            continue;
        };
        if vol.dense <= 1e-6 && vol.embers <= 1e-6 {
            continue;
        }

        let (center, size, turn) = match state
            .objects
            .iter()
            .find(|s| s.name == obj.name)
            .and_then(|s| s.space().ok())
        {
            Some(wb) => (wb.middle, wb.size, wb.turn),
            None => (obj.at, obj.size, obj.turn()),
        };
        let half = [
            (size[0] * 0.5).max(0.05),
            (size[1] * 0.5).max(0.05),
            (size[2] * 0.5).max(0.05),
        ];

        let mode = vol.mode.round() as u32;
        let is_ribbon = shape == "ribbon" && path.len() >= 2;
        let is_cloud = !is_ribbon && mode == 1;
        // Ground-hugging valley steam OR desert wind volumes (crest plumes & ankle-high sand snakes)
        // use the 512x512 GPU terrain height/crest/slope map + continuous terrain-aware raymarching!
        let is_valley_steam =
            !is_ribbon && mode == 0 && vol.height_fall > 0.35 && half[0].max(half[1]) >= 20.0;
        if is_valley_steam && vol.anvil > 0.05 {
            has_desert_wind = true;
        }

        let dx = center[0] - eye[0];
        let dy = center[1] - eye[1];
        let dz = center[2] - eye[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let rad = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();

        if is_ribbon {
            let vol_idx = volumes.len() as u32;
            let is_snake = vol.anvil < 0.5;
            let layer_count: u32 = if is_snake { 2 } else { 4 };
            let ribbon_len = if *radius > 0.0 {
                *radius
            } else if is_snake {
                0.75
            } else {
                8.0
            };
            let world_pts: Vec<[f32; 3]> = path
                .iter()
                .map(|pt| add(center, rotate(turn, *pt)))
                .collect();
            let mut arc_s = Vec::with_capacity(world_pts.len());
            arc_s.push(0.0f32);
            for w in world_pts.windows(2) {
                let d0 = w[1][0] - w[0][0];
                let d1 = w[1][1] - w[0][1];
                let d2 = w[1][2] - w[0][2];
                arc_s.push(arc_s.last().copied().unwrap_or(0.0) + (d0 * d0 + d1 * d1 + d2 * d2).sqrt());
            }
            let seg_n = world_pts.len().saturating_sub(1);
            for si in 0..seg_n {
                let p0 = world_pts[si];
                let p1 = world_pts[si + 1];
                let mut rflags = u32::from(is_snake);
                if si == 0 {
                    rflags |= 2;
                }
                if si + 1 == seg_n {
                    rflags |= 4;
                }
                for layer in 0..layer_count {
                    ribbon_segs.push(AirRibbonSegGpu {
                        p0_s0: [p0[0], p0[1], p0[2], arc_s[si]],
                        p1_s1: [p1[0], p1[1], p1[2], arc_s[si + 1]],
                        flow_len: [0.99, 0.14, 0.0, ribbon_len],
                        meta: [vol_idx, layer, layer_count, rflags],
                    });
                }
            }
        } else if is_cloud {
            has_cloud_pass = true;
            if obj.casts && vol.shadow > 1e-3 {
                cs_min[0] = cs_min[0].min(center[0] - half[0]);
                cs_min[1] = cs_min[1].min(center[1] - half[1]);
                cs_max[0] = cs_max[0].max(center[0] + half[0]);
                cs_max[1] = cs_max[1].max(center[1] + half[1]);
                cs_ref_z = cs_ref_z.min(center[2] - half[2]);
            }
        } else if is_valley_steam {
            has_cloud_pass = true;
            need_terrain = true;
            terr_min[0] = terr_min[0].min(center[0] - half[0]);
            terr_min[1] = terr_min[1].min(center[1] - half[1]);
            terr_max[0] = terr_max[0].max(center[0] + half[0]);
            terr_max[1] = terr_max[1].max(center[1] + half[1]);
            terr_z[0] = terr_z[0].min(center[2] - half[2] - 200.0);
            terr_z[1] = terr_z[1].max(center[2] + half[2] + 350.0);
        } else {
            has_froxel_volume = true;
            if dist - rad < 320.0 {
                max_extent = max_extent.max((dist + rad).min(320.0));
            }
            if dist + rad > 320.0 {
                has_cloud_pass = true;
            }
        }

        let path_offset = paths.len() as u32;
        let path_count = if shape == "path" { path.len() as u32 } else { 0 };
        let base_r = if *radius > 0.0 {
            *radius
        } else {
            half[0].min(half[1]).max(0.5)
        };
        if shape == "path" {
            let n = path.len().max(2) as f32;
            for (idx, pt) in path.iter().enumerate() {
                let wp = add(center, rotate(turn, *pt));
                let grow = 1.0 + (idx as f32 / (n - 1.0)) * 0.85;
                paths.push([wp[0], wp[1], wp[2], base_r * grow]);
            }
        }

        let outline_offset = outlines.len() as u32;
        let outline_count = outline.len().min(65535) as u32;
        for pt in outline.iter().take(65535) {
            outlines.push(*pt);
        }

        let mut meta0 = seed.unwrap_or_else(|| obj.id().0) & 0x00ff_ffff;
        if map.is_some() && assets.has_weather {
            meta0 |= EXTRA_FLAG_MAP;
        }
        if mould.is_some() && assets.has_mould && !assets.is_grid {
            meta0 |= EXTRA_FLAG_MOULD;
        }
        if grid.is_some() && assets.has_mould && assets.is_grid {
            meta0 |= EXTRA_FLAG_GRID;
        }

        volumes.push(AirVolumeGpu {
            center_shape: [center[0], center[1], center[2], shape_code(shape) as f32],
            half_size_radius: [half[0], half[1], half[2], base_r],
            inv_turn: [-turn[0], -turn[1], -turn[2], turn[3]],
            albedo_dense: [vol.albedo[0], vol.albedo[1], vol.albedo[2], vol.dense],
            scatter_params: [vol.absorb, vol.forward, vol.back, vol.multi_scatter],
            shape_params: [vol.detail, vol.scale, vol.coverage, vol.softness],
            vertical_params: [
                vol.height_fall,
                vol.anvil,
                vol.stylise,
                if obj.casts { vol.shadow } else { 0.0 },
            ],
            motion_params: [vol.wind, vol.rise, vol.curl, vol.ambient],
            ember_params: [
                vol.ember_colour[0] * vol.embers,
                vol.ember_colour[1] * vol.embers,
                vol.ember_colour[2] * vol.embers,
                vol.mode,
            ],
            extra_meta: [
                meta0,
                path_offset,
                path_count,
                (outline_offset << 16) | outline_count,
            ],
        });
    }

    let cloud_shadow_bounds = if cs_min[0].is_finite() && cs_max[0] > cs_min[0] {
        // Clamp shadow frustum span to <= 12 km centered on the cloud box for sharp 512x512 resolution.
        let cx = 0.5 * (cs_min[0] + cs_max[0]);
        let cy = 0.5 * (cs_min[1] + cs_max[1]);
        let span = (cs_max[0] - cs_min[0]).max(cs_max[1] - cs_min[1]).clamp(20.0, 12000.0);
        [cx - 0.5 * span, cy - 0.5 * span, 1.0 / span, cs_ref_z]
    } else {
        [0.0; 4]
    };

    let terrain_bounds = if need_terrain && terr_min[0].is_finite() {
        let sx = (terr_max[0] - terr_min[0]).max(50.0);
        let sy = (terr_max[1] - terr_min[1]).max(50.0);
        [terr_min[0], terr_min[1], 1.0 / sx, 1.0 / sy]
    } else {
        [0.0; 4]
    };

    // Collect solid figure & wind-wake obstacle capsules for potential-flow parting + Karman lee wake!
    let mut wake_names: Vec<String> = Vec::new();
    if let Some(w) = &scene.wind {
        for src in &w.settings().sources {
            match src {
                rendom_scene::wind::Source::Wake { object, .. } => {
                    for n in object.names() {
                        wake_names.push(n.clone());
                    }
                }
                rendom_scene::wind::Source::Shelter { object } => wake_names.push(object.clone()),
                rendom_scene::wind::Source::ObstacleEddies { obstacle } => {
                    wake_names.push(obstacle.clone());
                }
                _ => {}
            }
        }
    }
    let now_sec = state.tick.seconds() as f32;
    let eval_world_box_at = |obj: &rendom_scene::Object, sec: f32| -> WorldBox {
        let tick = Tick((f64::from(sec.max(0.0)) * 48_000.0).round() as i64);
        if let Ok(Some(pose)) = object_pose_at(obj, strikes, tick) {
            let turn = turn_from_angles(pose.yaw, pose.pitch, pose.roll);
            let base = obj.body();
            let size = [
                base[0] * pose.scale[0],
                base[1] * pose.scale[1],
                base[2] * pose.scale[2],
            ];
            return WorldBox {
                middle: pose.pos,
                turn,
                size,
            };
        }
        if (sec - now_sec).abs() < 1e-4 {
            if let Some(wb) = state
                .objects
                .iter()
                .find(|s| s.name == obj.name)
                .and_then(|s| s.space().ok())
            {
                return wb;
            }
        }
        WorldBox {
            middle: obj.at,
            turn: obj.turn(),
            size: obj.body(),
        }
    };

    for obj in scene.by_name() {
        if obj.hidden || obstacles.len() >= MAX_AIR_OBSTACLES {
            continue;
        }
        if obj.class == "air" || matches!(obj.build, Build::Volume { .. } | Build::Points { .. }) {
            continue;
        }
        let is_person = obj.class == "person";
        let is_wake = wake_names.iter().any(|n| n == obj.name.as_str());
        if !is_person && !is_wake {
            continue;
        }
        let wb_now = eval_world_box_at(obj, now_sec);
        let radius = (0.5 * wb_now.size[0].max(wb_now.size[1])).clamp(0.38, 12.0);
        let height = wb_now.size[2].max(0.5);

        let foot_at = |sec: f32| -> Vec3 {
            let wb = eval_world_box_at(obj, sec);
            if let Some(root_foot) = geometry.actor_root_world_at(obj.name.as_str(), state, wb, sec) {
                return root_foot;
            }
            [wb.middle[0], wb.middle[1], wb.middle[2] - 0.5 * wb.size[2]]
        };

        let p_now = foot_at(now_sec);
        // Check if this figure actually moves (either via keys or skinned root motion) before emitting a full trail.
        let p_prev = foot_at((now_sec - 0.35).max(0.0));
        let p_earlier = foot_at((now_sec - 1.50).max(0.0));
        let moved = ((p_now[0] - p_prev[0]).hypot(p_now[1] - p_prev[1]) > 0.01)
            || ((p_now[0] - p_earlier[0]).hypot(p_now[1] - p_earlier[1]) > 0.02);

        if moved && obstacles.len() + WAKE_TRAIL_AGES.len() <= MAX_AIR_OBSTACLES {
            let mut trail_pts = [[0.0f32; 3]; WAKE_TRAIL_AGES.len()];
            for (k, &age) in WAKE_TRAIL_AGES.iter().enumerate() {
                trail_pts[k] = foot_at((now_sec - age).max(0.0));
            }
            for (k, &age) in WAKE_TRAIL_AGES.iter().enumerate() {
                let (vx, vy) = if k + 1 < WAKE_TRAIL_AGES.len() {
                    let dt = (WAKE_TRAIL_AGES[k + 1] - age).max(0.05);
                    (
                        (trail_pts[k][0] - trail_pts[k + 1][0]) / dt,
                        (trail_pts[k][1] - trail_pts[k + 1][1]) / dt,
                    )
                } else {
                    let dt = (age - WAKE_TRAIL_AGES[k - 1]).max(0.05);
                    (
                        (trail_pts[k - 1][0] - trail_pts[k][0]) / dt,
                        (trail_pts[k - 1][1] - trail_pts[k][1]) / dt,
                    )
                };
                let p = trail_pts[k];
                obstacles.push(AirObstacleGpu {
                    pos_radius: [p[0], p[1], p[2], radius],
                    vel_height: [vx, vy, age, height],
                });
            }
        } else {
            obstacles.push(AirObstacleGpu {
                pos_radius: [p_now[0], p_now[1], p_now[2], radius],
                vel_height: [0.0, 0.0, 0.0, height],
            });
        }
    }

    Ok(PackedVolumes {
        volumes,
        paths,
        outlines,
        obstacles,
        ribbon_segs,
        max_near_extent: max_extent,
        has_froxel_volume,
        has_cloud_pass,
        has_desert_wind,
        cloud_shadow_bounds,
        terrain_bounds,
        terrain_z: if need_terrain { terr_z } else { [-500.0, 2000.0] },
    })
}

const SHAFT_COLUMN_BYTES: u64 = 32;

pub(super) struct Air {
    pub(super) shaft_grid: Option<[Kernel; 2]>,
    pub(super) cold_columns: Option<[Kernel; 2]>,
    pub(super) froxel_air: Option<FroxelAir>,
    pub(super) froxel_dummy: Option<FroxelDummy>,
}


pub(super) fn column_sources(
    shaders: &Shaders, look: &Look<'_>, key_shafts: bool, cold_columns: bool, batch: &mut ShaderBatch,
) -> Result<(), Error> {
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

    Ok(())
}

impl Fast<'_> {
    pub(super) fn record_air_columns(
        &self, passes: &mut Passes, data: &FrameData<'_>, surfaces: &SurfaceFrame,
        sparams_primary: &FastShadeParams,
    ) -> [BufferId; 2] {
        let FrameData { moment, raster, rest, stage } = *data;
        let hits = surfaces.hits;
        let size = moment.size;
        let key_shafts = self.air.shaft_grid.as_ref().filter(|_| sparams_primary.shaft_grid != 0);
        let shaft_columns = if let Some([march, filter]) = key_shafts {
            let size = size.map(|n| n.div_ceil(4));
            let bytes = u64::from(size[0]) * u64::from(size[1]) * 2 * SHAFT_COLUMN_BYTES;
            let raw = passes.temp_buffer("shaft columns", bytes);
            let filtered = passes.temp_buffer("filtered shaft columns", bytes);
            Bind::new(passes, "fast shaft march", march)
                .constants("frame", &stage.frame)
                .constants("sparams", sparams_primary)
                .fog_wind(stage.fog_wind)
                .read("hits", hits)
                .read("stage", stage.stage)
                .read("rest", rest)
                .read("copy_rest", stage.copies)
                .read("planes", raster.planes)
                .read("landed", raster.landed)
                .read("flying", raster.flying)
                .cut_rays(raster)
                .read("film_values", stage.film_air)
                .write("shaft_output", raw)
                .threads(size);
            Bind::new(passes, "fast shaft filter", filter)
                .constants("frame", &stage.frame)
                .read("shaft_input", raw)
                .write("shaft_output", filtered)
                .threads(size);
            filtered
        } else {
            hits // No reads of the shaft binding when the grid is inactive.
        };
        let cold_columns = if let Some([bounds, march]) =
            self.air.cold_columns.as_ref().filter(|_| stage.cold_fog)
        {
            let size = size.map(|n| n.div_ceil(4));
            let ground = passes.temp_buffer("cold fog ground bounds", 12 * 12 * 8);
            let columns =
                passes.temp_buffer("cold fog columns", u64::from(size[0]) * u64::from(size[1]) * 32);
            Bind::new(passes, "fast cold bounds", bounds)
                .constants("frame", &stage.frame)
                .fog_wind(stage.fog_wind)
                .read("stage", stage.stage)
                .write("coarse_out", ground)
                .threads([12, 12]);
            Bind::new(passes, "fast cold march", march)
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

        [shaft_columns, cold_columns]
    }

    pub(super) fn record_froxels(
        &self, passes: &mut Passes, data: &FrameData<'_>, surfaces: &SurfaceFrame,
        sparams_primary: &FastShadeParams, lg_binding: Option<&LightGridBinding>,
    ) -> Result<FroxelOutputs, Error> {
        let FrameData { moment, raster, stage, .. } = *data;
        let SurfaceFrame { cam, hits, .. } = *surfaces;
        let size = moment.size;
        let state = moment.state;
        let froxel_out = match &self.air.froxel_air {
            Some(froxel) => froxel.record(
                passes,
                self.film.scene,
                &self.film.time.strikes,
                &self.geometry,
                state,
                size,
                cam.forward,
                &cam,
                stage,
                raster,
                hits,
                sparams_primary,
                lg_binding,
            )?,
            None => self.air.froxel_dummy
                .as_ref()
                .expect("froxel dummy allocated when froxel_air is None")
                .outputs(passes),
        };

        Ok(froxel_out)
    }
}
