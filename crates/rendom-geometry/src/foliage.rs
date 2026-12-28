//! GPU foliage wind deformation buffers, per-actor state, and wind-frame uniforms.
//!
//! Keeps `rendom-geometry` strictly independent of `rendom-motion` (per `docs/ARCHITECTURE.md`):
//! `rendom-render` fills [`FoliageWindFrame`] from `Scene::wind` and active character brushers.

use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Turn, Vec3};
use rendom_gpu::{Accel, Buffer};
use rendom_mesh::BrushObstacle;

/// Upload-ready scene wind source matching `WindSource` in `foliage_wind.slang` and `VortexSample` in `rendom-motion`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct FoliageWindSource {
    pub position_radius: [f32; 4],
    pub axis_height: [f32; 4],
    pub speeds: [f32; 4],
}

/// Constant buffer (`FoliageWindState` in `foliage_wind.slang`) shared by all foliage actors in a sample.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct FoliageWindState {
    /// `[mean_wind.x, mean_wind.y, mean_wind.z, time_seconds]`.
    pub mean_time: [f32; 4],
    /// `[travel.x, travel.y, travel.z, scalar_speed]`.
    pub travel_speed: [f32; 4],
    /// `[gust_strength, gust_size, irregularity, turbulence]`.
    pub gust_params: [f32; 4],
    /// `[ground, reference_height, height_exponent, f32::from_bits(seed)]`.
    pub height_params: [f32; 4],
    /// `[source_count, obstacle_count, has_wind, _pad]`.
    pub counts: [u32; 4],
}

/// Per-frame wind + brush inputs passed from `rendom-render` to `rendom-geometry`.
#[derive(Debug, Clone, Default)]
pub struct FoliageWindFrame {
    pub state: FoliageWindState,
    pub sources: Vec<FoliageWindSource>,
    pub obstacles: Vec<BrushObstacle>,
}

/// Push constants for `foliage_wind.slang` (`FoliageActorParams`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct FoliageActorParams {
    pub middle: Vec3,
    pub count: u32,
    pub size: Vec3,
    pub first_rest: u32,
    pub world_origin: Vec3,
    pub first_out: u32,
    pub world_turn: Turn,
    pub world_scale: Vec3,
    pub first_branch: u32,
    pub species: [f32; 4],
    pub root_pivot: Vec3,
    pub branch_count: u32,
    pub seed: u32,
    pub kind_brushes: u32,
    pub gust_boost: f32,
    pub _pad: u32,
}

/// One wind-deformed foliage mesh instance (individual `Build::Mesh` plant or shared-phase prototype)
/// owning its posed vertex slice and dynamic BLAS while sharing rest & wind buffers per species.
pub(crate) struct FoliageActor {
    pub middle: Vec3,
    pub size: Vec3,
    pub root_pivot: Vec3,
    pub corner_count: u32,
    pub first_rest: u32,
    pub first_out: u32,
    pub first_branch: u32,
    pub branch_count: u32,
    pub world_origin: Vec3,
    pub world_turn: Turn,
    pub world_scale: Vec3,
    pub species: [f32; 4],
    pub seed: u32,
    pub kind_brushes: u32,
    pub blas_corners: Buffer,
    pub blas: Accel,
}

/// Shared rest/wind buffers and per-actor dynamic BLASes for all wind-mapped foliage objects.
pub(crate) struct FoliageDeform {
    /// `[rest_places, rest_normals, wind_corners, wind_branches]` uploaded once per unique species.
    pub rest_buffers: [Buffer; 4],
    pub actors: Vec<FoliageActor>,
}

impl FoliageDeform {
    pub fn bytes(&self) -> u64 {
        let rest: u64 = self.rest_buffers.iter().map(Buffer::size).sum();
        let actors: u64 = self.actors.iter().map(|a| a.blas_corners.size()).sum();
        rest + actors
    }
}
