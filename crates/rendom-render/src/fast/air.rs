//! Unified realtime volumetric air pipeline (froxel grid + named volumes + far air).
//!
//! Strictly opt-in: compiled and dispatched only when `rendom_look::uses_volumetric_air(scene)`
//! is true, leaving existing scenes bit-for-bit untouched.

use crate::shaders::Shaders;
use rendom_core::Error;
use rendom_core::math::{Vec3, add, rotate};
use rendom_geometry::RasterData;
use rendom_gpu::{Filter, Format, ImageDesc, Kernel};
use rendom_graph::{BufferId, Graph as Passes, ImageId};
use rendom_look::{FastStage, Look, with_library};
use rendom_scene::{Build, FrameState, Scene};
use rendom_shader::ShaderSource;

/// Maximum active named air volumes evaluated per frame.
pub(crate) const MAX_AIR_VOLUMES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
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

/// Compiled froxel compute kernels for `Way::Fast`.
pub(crate) struct FroxelAir {
    inject: Kernel,
    light: Kernel,
    filter: Kernel,
    march: Kernel,
}

/// Per-frame GPU outputs produced by [`FroxelAir::record`] for `shade.slang`.
pub(crate) struct FroxelOutputs {
    pub params: FroxelParams,
    pub scatter: ImageId,
    pub volumes: BufferId,
    pub paths: BufferId,
    pub outlines: BufferId,
}

impl FroxelAir {
    pub(crate) fn push_sources(
        shaders: &Shaders,
        look: &Look<'_>,
        batch: &mut Vec<ShaderSource>,
    ) -> Result<(), Error> {
        let inject = look.fast_shade_sources(shaders.engine("fast/froxel_inject.slang"))?;
        let light = look.fast_shade_sources(shaders.engine("fast/froxel_light.slang"))?;
        let filter = with_library(shaders.engine("fast/froxel_filter.slang"));
        let march = with_library(shaders.engine("fast/froxel_march.slang"));
        batch.push(inject[0].clone());
        batch.push(light[0].clone());
        batch.push(filter);
        batch.push(march);
        Ok(())
    }

    pub(crate) fn take_kernels(compiled: &mut impl Iterator<Item = Kernel>) -> Self {
        Self {
            inject: compiled.next().expect("froxel inject"),
            light: compiled.next().expect("froxel light"),
            filter: compiled.next().expect("froxel filter"),
            march: compiled.next().expect("froxel march"),
        }
    }

    /// Packs scene volumes, selects a slice-free froxel depth range, and records the 4 compute passes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        passes: &mut Passes,
        scene: &Scene,
        state: &FrameState,
        size: [u32; 2],
        cam_forward: Vec3,
        stage: &FastStage,
        raster: &RasterData,
        sparams: &impl bytemuck::NoUninit,
    ) -> Result<FroxelOutputs, Error> {
        let (volumes_cpu, paths_cpu, outlines_cpu, max_near_extent) =
            pack_volumes(scene, state)?;

        // Check whether global air.fog has froxel enabled at this frame.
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

        // Resolution-adaptive froxel dimensions: crisp near beams, <= 2 ms at 1080p / <= 5 ms at 4K.
        let dims = if size[0] > 2048 || size[1] > 1200 {
            [192u32, 108, 128]
        } else {
            [160u32, 90, 128]
        };

        // Keep froxel z_far tight around near/mid detail (capped at 320 m so 128 exponential
        // slices never stretch over kilometres; distant valleys & clouds use the continuous tail).
        let z_far = max_near_extent.clamp(48.0, 320.0);
        let k: f32 = 160.0;
        let log_k = k.ln();

        // Fallback global wind drift when fog_wind grid isn't active.
        let wind_drift = scene.wind.as_ref().map_or([0.0; 3], |w| {
            let s = w.settings();
            let rad = s.direction.to_radians();
            [s.speed * rad.cos(), s.speed * rad.sin(), 0.0]
        });

        let params = FroxelParams {
            dims,
            volume_count: volumes_cpu.len() as u32,
            z_far,
            log_k,
            inv_log_k: 1.0 / log_k,
            global_fog: u32::from(global_fog),
            cam_forward,
            time: state.tick.seconds() as f32,
            wind_drift,
            flags: 0,
            cloud_shadow_bounds: [0.0, 0.0, 0.0, 0.0],
        };

        // Ensure non-empty GPU buffers even when count == 0.
        let upload_buf = |passes: &mut Passes, name: &str, bytes: &[u8]| -> BufferId {
            let id = passes.temp_buffer(name, bytes.len() as u64);
            passes.upload(id, bytes);
            id
        };
        let volumes_buf = if volumes_cpu.is_empty() {
            upload_buf(passes, "air volumes", bytemuck::bytes_of(&zero_volume()))
        } else {
            upload_buf(passes, "air volumes", bytemuck::cast_slice(&volumes_cpu))
        };
        let paths_buf = if paths_cpu.is_empty() {
            upload_buf(passes, "air paths", bytemuck::cast_slice(&[[0.0f32; 4]]))
        } else {
            upload_buf(passes, "air paths", bytemuck::cast_slice(&paths_cpu))
        };
        let outlines_buf = if outlines_cpu.is_empty() {
            upload_buf(passes, "air outlines", bytemuck::cast_slice(&[[0.0f32; 2]]))
        } else {
            upload_buf(passes, "air outlines", bytemuck::cast_slice(&outlines_cpu))
        };

        let desc3d = ImageDesc::volume(dims[0], dims[1], dims[2], Format::Rgba16Float);
        let media = passes.temp_image("froxel media", desc3d);
        let emit = passes.temp_image("froxel emit", desc3d);
        let extra = passes.temp_image("froxel extra", desc3d);
        let light_raw = passes.temp_image("froxel light raw", desc3d);
        let light_flt = passes.temp_image("froxel light filtered", desc3d);
        let scatter = passes.temp_image("froxel scatter", desc3d);

        // Pass 1: inject density, scattering albedo, emission & phase.
        {
            let mut p = passes.pass("froxel inject", &self.inject);
            if self.inject.layout().param("frame").is_some() {
                p = p.constants("frame", &stage.frame);
            }
            p = p
                .constants("fp", &params)
                .read("stage", stage.stage)
                .read("volumes", volumes_buf)
                .read("air_paths", paths_buf)
                .read("air_outlines", outlines_buf)
                .write("out_media", media)
                .write("out_emit", emit)
                .write("out_extra", extra);
            if let Some(grid) = stage.fog_wind.filter(|_| self.inject.layout().param("fogMotion").is_some()) {
                p = grid.bind(p);
            }
            p.threads(dims);
        }

        // Pass 2: light every active froxel (sun + spots + lamps + RT shadows + multi-scatter + sky/bounce).
        {
            let mut p = passes.pass("froxel light", &self.light);
            if self.light.layout().param("frame").is_some() {
                p = p.constants("frame", &stage.frame);
            }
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
            if let Some(grid) = stage.fog_wind.filter(|_| self.light.layout().param("fogMotion").is_some()) {
                p = grid.bind(p);
            }
            p.threads(dims);
        }

        // Pass 3: depth-slice-preserving 3x3x1 bilateral spatial filter (zero temporal history).
        {
            let mut p = passes.pass("froxel filter", &self.filter);
            if self.filter.layout().param("frame").is_some() {
                p = p.constants("frame", &stage.frame);
            }
            p.constants("fp", &params)
                .read("in_light", light_raw)
                .write("out_light", light_flt)
                .threads(dims);
        }

        // Pass 4: front-to-back exact energy-conserving integration along each frustum column.
        {
            let mut p = passes.pass("froxel march", &self.march);
            if self.march.layout().param("frame").is_some() {
                p = p.constants("frame", &stage.frame);
            }
            p.constants("fp", &params)
                .read("in_light", light_flt)
                .write("out_scatter", scatter)
                .threads([dims[0], dims[1], 1]);
        }

        Ok(FroxelOutputs {
            params,
            scatter,
            volumes: volumes_buf,
            paths: paths_buf,
            outlines: outlines_buf,
        })
    }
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
    if layout.param("froxel_sampler").is_some() {
        pass = pass.sampler("froxel_sampler", Filter::Linear);
    }
    if layout.param("air_volumes").is_some() {
        pass = pass.read("air_volumes", out.volumes);
    }
    if layout.param("air_paths").is_some() {
        pass = pass.read("air_paths", out.paths);
    }
    if layout.param("air_outlines").is_some() {
        pass = pass.read("air_outlines", out.outlines);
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

fn pack_volumes(
    scene: &Scene,
    state: &FrameState,
) -> Result<(Vec<AirVolumeGpu>, Vec<[f32; 4]>, Vec<[f32; 2]>, f32), Error> {
    let mut volumes = Vec::new();
    let mut paths = Vec::new();
    let mut outlines = Vec::new();
    let mut max_extent: f32 = 80.0;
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
            seed,
            ..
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

        // Respect object keyframes (`state.objects`) when animated over time.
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

        // Estimate far distance of near/mid volumes from the camera for tight froxel depth.
        let dx = center[0] - eye[0];
        let dy = center[1] - eye[1];
        let dz = center[2] - eye[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let rad = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
        if dist - rad < 320.0 {
            max_extent = max_extent.max((dist + rad).min(320.0));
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
                // Natural plume expansion along the path (1.0x at nozzle -> 2.0x downstream).
                let grow = 1.0 + (idx as f32 / (n - 1.0)) * 0.85;
                paths.push([wp[0], wp[1], wp[2], base_r * grow]);
            }
        }

        let outline_offset = outlines.len() as u32;
        let outline_count = outline.len().min(65535) as u32;
        for pt in outline.iter().take(65535) {
            outlines.push(*pt);
        }

        let vol_seed = seed.unwrap_or_else(|| obj.id().0);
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
                vol_seed,
                path_offset,
                path_count,
                (outline_offset << 16) | outline_count,
            ],
        });
    }

    Ok((volumes, paths, outlines, max_extent))
}
