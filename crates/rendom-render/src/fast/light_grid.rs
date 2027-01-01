//! Unified 3D Light Grid (L1 SH + 8x8 octahedral Chebyshev) and named baked-light zones for `fast`.
//!
//! - Strictly opt-in: compiled and dispatched only when `!scene.light_zones.is_empty()`, leaving
//!   existing scenes bit-for-bit untouched.
//! - Shared by surfaces (`shade.slang` / `bounce_columns.slang`), volumetric air (`froxel_light.slang`),
//!   and foliage through the single `light_grid.slang` header.
//! - Deterministic: zero cross-frame history; identical in any frame order and on any machine.
//! - Editing never waits for baking: moving a wall or lamp marks only affected zones `Stale` and
//!   falls back seamlessly to live bounce until baked on request.

use super::kernels::{NamedKernels, ShaderBatch};
use crate::shaders::Shaders;
use rendom_core::{Digest, Error, Failure, Name};
use rendom_geometry::RasterData;
use rendom_gpu::{Buffer, Device, Kernel, Memory};
use rendom_graph::{BufferId, Graph as Passes, PassBuilder};
use rendom_look::{FastStage, Look};
use rendom_scene::{Build, LightMode, LightZone, Object, Scene};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Maximum simultaneously VRAM-resident zones/cascades (sorted finest spacing first).
pub const LIGHT_GRID_MAX_ZONES: usize = 16;
/// Octahedral Chebyshev visibility resolution per probe (`8x8 = 64` RG16F texels).
pub const LIGHT_GRID_OCT_SIZE: usize = 64;
/// Maximum probes per zone to keep VRAM and bake times bounded.
pub const MAX_PROBES_PER_ZONE: u32 = 32_768;

const RLIGHT_MAGIC: &[u8; 4] = b"RLGT";
const RLIGHT_VERSION: u32 = 1;
const ZONE_FLAG_ACTIVE: u32 = 1;

/// Freshness state of one baked light zone on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ZoneState {
    /// On-disk `.rlight` exists and matches the current static scene & standing lamps.
    Fresh,
    /// On-disk `.rlight` exists, but static geometry or standing lamps changed since it was baked.
    Stale,
    /// No `.rlight` cache has been baked yet for this zone.
    Missing,
    /// Currently baking in a background job.
    Baking,
}

/// Inspectable status of one authored [`LightZone`].
#[derive(Debug, Clone, Serialize)]
pub struct ZoneStatus {
    pub name: String,
    pub state: ZoneState,
    pub path: String,
    pub dims: [u32; 3],
    pub probes: u32,
    pub spacing: f32,
    pub fade: f32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub vram_bytes: u64,
    pub est_bake_s: f64,
}

/// Automatically proposed light zone for a scene with estimated memory and bake cost.
#[derive(Debug, Clone, Serialize)]
pub struct ProposedZone {
    pub name: String,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub spacing: f32,
    pub fade: f32,
    pub dims: [u32; 3],
    pub probes: u32,
    pub vram_bytes: u64,
    pub est_bake_s: f64,
    pub reason: String,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightGridZoneGpu {
    pub box_min: [f32; 3],
    pub spacing: f32,
    pub inv_step: [f32; 3],
    pub fade: f32,
    pub dims: [u32; 3],
    pub probe_base: u32,
    pub box_max: [f32; 3],
    pub flags: u32,
    pub reserved: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightGridHeaderGpu {
    pub enabled: u32,
    pub zone_count: u32,
    pub live_zone_count: u32,
    pub flags: u32,
    pub baked_lamp_mask: [u32; 4],
    pub zones: [LightGridZoneGpu; LIGHT_GRID_MAX_ZONES],
}

impl Default for LightGridHeaderGpu {
    fn default() -> Self {
        Self {
            enabled: 0,
            zone_count: 0,
            live_zone_count: 0,
            flags: 0,
            baked_lamp_mask: [0; 4],
            zones: [LightGridZoneGpu::default(); LIGHT_GRID_MAX_ZONES],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct LightGridBakeParams {
    box_min: [f32; 3],
    spacing: f32,
    step: [f32; 3],
    max_dist: f32,
    dims: [u32; 3],
    probe_count: u32,
    rays: u32,
    bounce_idx: u32,
    seed: u32,
    flags: u32,
    lamp_mask: [u32; 4],
    baked_direct_mask: [u32; 4],
}

/// Decoded `.rlight` cache payload for one zone.
#[derive(Clone)]
pub struct BakedZoneData {
    pub digest: Digest,
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub dims: [u32; 3],
    pub spacing: f32,
    pub fade: f32,
    pub max_dist: f32,
    pub sh: Vec<[u32; 4]>,      // 2 * probe_count
    pub offsets: Vec<[f32; 4]>, // probe_count
    pub vis: Vec<u32>,          // 64 * probe_count
}

impl BakedZoneData {
    pub fn probe_count(&self) -> u32 {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

/// VRAM bytes consumed by `probes` probes (32 B SH + 16 B offset + 256 B 8x8 RG16F vis = 304 B/probe).
pub fn probe_vram_bytes(probes: u32) -> u64 {
    u64::from(probes) * (32 + 16 + (LIGHT_GRID_OCT_SIZE as u64) * 4)
}

/// Rough GPU bake time estimate in seconds on a desktop RT card (~250M rays/s effective with SH+Chebyshev).
pub fn estimate_bake_seconds(probes: u32, rays: u32, bounces: u32) -> f64 {
    let total_rays = f64::from(probes) * f64::from(rays.max(64)) * f64::from(bounces.max(1));
    (total_rays / 180_000_000.0).max(0.01)
}

/// Default on-disk `.rlight` path relative to `folder` for `zone`.
pub fn zone_cache_path(folder: &Path, zone: &LightZone) -> PathBuf {
    if let Some(ref rel) = zone.file {
        folder.join(rel)
    } else {
        folder
            .join(".rendom")
            .join("light")
            .join(format!("{}.rlight", zone.name.as_str()))
    }
}

fn object_aabb(o: &Object) -> ([f32; 3], [f32; 3]) {
    let half = [o.size[0].abs() * 0.5, o.size[1].abs() * 0.5, o.size[2].abs() * 0.5];
    let r = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    // Axis-aligned shortcut when unrotated; conservative bounding box when rotated.
    if o.yaw.abs() < 1e-4 && o.pitch.abs() < 1e-4 && o.roll.abs() < 1e-4 {
        (
            [o.at[0] - half[0], o.at[1] - half[1], o.at[2] - half[2]],
            [o.at[0] + half[0], o.at[1] + half[1], o.at[2] + half[2]],
        )
    } else {
        (
            [o.at[0] - r, o.at[1] - r, o.at[2] - r],
            [o.at[0] + r, o.at[1] + r, o.at[2] + r],
        )
    }
}

/// Resolves the world-space `[min, max]` box of `zone` from explicit `min`/`max` or `inside`.
pub fn resolve_zone_bounds(zone: &LightZone, scene: &Scene) -> ([f32; 3], [f32; 3]) {
    if let (Some(mn), Some(mx)) = (zone.min, zone.max) {
        return (
            [mn[0].min(mx[0]), mn[1].min(mx[1]), mn[2].min(mx[2])],
            [mn[0].max(mx[0]), mn[1].max(mx[1]), mn[2].max(mx[2])],
        );
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut found = false;
    if let Some(ref inside) = zone.inside {
        let mut names: Vec<&Name> = vec![inside];
        if let Some(grp) = scene.groups.iter().find(|g| g.name == *inside) {
            names.extend(grp.members.iter());
        }
        for o in &scene.objects {
            if names.contains(&&o.name) {
                let (a, b) = object_aabb(o);
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
                found = true;
            }
        }
    }
    if !found {
        // Fallback: enclose all static stage objects.
        for o in &scene.objects {
            if !o.hidden && o.casts {
                let (a, b) = object_aabb(o);
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
                found = true;
            }
        }
    }
    if !found {
        return ([-2.0, -2.0, 0.0], [2.0, 2.0, 3.0]);
    }
    for k in 0..3 {
        if hi[k] - lo[k] < 0.2 {
            hi[k] = lo[k] + 0.2;
        }
    }
    (lo, hi)
}

/// Computes probe grid dimensions `(dims, step, probe_count)` for `[min, max]` at `spacing`.
pub fn zone_grid_dims(min: [f32; 3], max: [f32; 3], spacing: f32) -> ([u32; 3], [f32; 3], u32) {
    let mut sp = spacing.clamp(0.15, 16.0);
    let extent = [
        (max[0] - min[0]).max(0.1),
        (max[1] - min[1]).max(0.1),
        (max[2] - min[2]).max(0.1),
    ];
    let compute = |s: f32| -> [u32; 3] {
        [
            ((extent[0] / s).ceil() as u32 + 1).clamp(2, 64),
            ((extent[1] / s).ceil() as u32 + 1).clamp(2, 64),
            ((extent[2] / s).ceil() as u32 + 1).clamp(2, 64),
        ]
    };
    let mut dims = compute(sp);
    while dims[0] * dims[1] * dims[2] > MAX_PROBES_PER_ZONE {
        sp *= 1.15;
        dims = compute(sp);
    }
    let step = [
        extent[0] / (dims[0] - 1) as f32,
        extent[1] / (dims[1] - 1) as f32,
        extent[2] / (dims[2] - 1) as f32,
    ];
    (dims, step, dims[0] * dims[1] * dims[2])
}

/// True when `o` is static geometry (contributes to baked zones; moving figures/doors are excluded).
fn is_static_object(o: &Object, can_lead: &impl Fn(&Object) -> bool) -> bool {
    !o.hidden
        && o.casts
        && !can_lead(o)
        && !matches!(o.build, Build::Pieces { ref operators, .. } if !operators.nodes.is_empty())
}

/// Deterministic content digest of everything affecting `zone`: static geometry, static materials,
/// key/sky/spots, standing `mixed`/`baked` lamps, and zone parameters.
///
/// Moving a `live` lamp or a dynamic figure does NOT change this digest!
pub fn zone_content_digest(scene: &Scene, zone: &LightZone) -> Digest {
    zone_digest(scene, zone, |object| scene.can_lead(object), |name, look| look.effective_light_mode(name, scene))
}

fn zone_digest(
    scene: &Scene, zone: &LightZone, can_lead: impl Fn(&Object) -> bool,
    mode: impl Fn(&Name, &rendom_scene::Look) -> LightMode,
) -> Digest {
    let (min, max) = resolve_zone_bounds(zone, scene);
    let mut parts: Vec<(&str, Vec<u8>)> = Vec::new();
    parts.push(("ver", RLIGHT_VERSION.to_le_bytes().to_vec()));
    parts.push(("zone", serde_json::to_vec(&(zone, min, max)).unwrap_or_default()));

    // Static geometry (sorted by name for determinism).
    let mut static_objs: Vec<&Object> = scene.objects.iter().filter(|o| is_static_object(o, &can_lead)).collect();
    static_objs.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    for o in static_objs {
        let sig = (
            o.name.as_str(),
            o.at,
            o.size,
            o.yaw,
            o.pitch,
            o.roll,
            o.look.as_str(),
            o.casts,
            o.seen,
        );
        parts.push(("obj", serde_json::to_vec(&sig).unwrap_or_default()));
    }

    // Materials, key, sky, spots, and standing mixed/baked lamps (live lamps excluded!).
    for (name, look) in &scene.looks {
        let kind = look.kind.as_str();
        let is_lamp = matches!(kind, "light.small" | "light.spot");
        if is_lamp {
            let mode = mode(name, look);
            if mode == LightMode::Live {
                continue;
            }
            if !zone.lamps.is_empty() && !zone.lamps.contains(name) {
                continue;
            }
        }
        if kind == "light.key" || kind == "light.sky" || kind == "light.moon" {
            let mode = mode(name, look);
            if mode == LightMode::Live {
                continue;
            }
        }
        parts.push(("look", serde_json::to_vec(&(name, look)).unwrap_or_default()));
    }

    let refs: Vec<(&str, &[u8])> = parts.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    Digest::of_parts(refs)
}

/// Checks on-disk `.rlight` freshness for every authored [`LightZone`] in `scene`.
pub fn check_light_zones(scene: &Scene, folder: &Path) -> Vec<ZoneStatus> {
    scan_zones(scene, folder, |zone| zone_content_digest(scene, zone))
}

pub fn check_film_light_zones(film: rendom_scene::Film<'_>) -> Vec<ZoneStatus> {
    scan_zones(film.scene, film.folder, |zone| {
        zone_digest(film.scene, zone, |object| film.can_lead(object), |name, look| look.film_light_mode(name, film))
    })
}

fn scan_zones(scene: &Scene, folder: &Path, digest: impl Fn(&LightZone) -> Digest) -> Vec<ZoneStatus> {
    scene
        .light_zones
        .iter()
        .map(|z| {
            let (min, max) = resolve_zone_bounds(z, scene);
            let (dims, _, probes) = zone_grid_dims(min, max, z.spacing);
            let path = zone_cache_path(folder, z);
            let want = digest(z);
            let state = match read_rlight_digest(&path) {
                Ok(Some(got)) if got == want => ZoneState::Fresh,
                Ok(Some(_)) => ZoneState::Stale,
                Ok(None) | Err(_) => ZoneState::Missing,
            };
            ZoneStatus {
                name: z.name.as_str().to_owned(),
                state,
                path: path.to_string_lossy().replace('\\', "/"),
                dims,
                probes,
                spacing: z.spacing,
                fade: z.fade,
                min,
                max,
                vram_bytes: probe_vram_bytes(probes),
                est_bake_s: estimate_bake_seconds(probes, z.rays, z.bounces),
            }
        })
        .collect()
}

/// Proposes candidate light zones from static architectural enclosures / dense static clusters.
pub fn propose_light_zones(scene: &Scene) -> Vec<ProposedZone> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut count = 0usize;
    for o in &scene.objects {
        if !is_static_object(o, &|object| scene.can_lead(object)) {
            continue;
        }
        // Skip huge terrain/ground planes (> 80 m) when finding architectural enclosures.
        if o.size[0] > 80.0 || o.size[1] > 80.0 {
            continue;
        }
        let (a, b) = object_aabb(o);
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(b[k]);
        }
        count += 1;
    }
    if count < 2 || !lo[0].is_finite() {
        return Vec::new();
    }
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let max_span = ext[0].max(ext[1]).max(ext[2]);
    let spacing: f32 = if max_span <= 12.0 {
        0.5
    } else if max_span <= 30.0 {
        1.0
    } else {
        2.0
    };
    let fade = (spacing * 1.5_f32).clamp(0.5, 2.0);
    let (dims, _, probes) = zone_grid_dims(lo, hi, spacing);
    vec![ProposedZone {
        name: "main_zone".to_owned(),
        min: lo,
        max: hi,
        spacing,
        fade,
        dims,
        probes,
        vram_bytes: probe_vram_bytes(probes),
        est_bake_s: estimate_bake_seconds(probes, 128, 2),
        reason: format!("{count} static architectural objects within {max_span:.1} m"),
    }]
}

/// Writes a baked zone atomically to `.rlight`.
pub fn write_rlight(path: &Path, data: &BakedZoneData) -> Result<(), Error> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "light.write",
                format!("cannot create {}: {e}", parent.display()),
                "check folder permissions",
            )
        })?;
    }
    let probes = data.probe_count();
    let mut bytes = Vec::with_capacity(
        80 + (probes as usize) * (32 + 16 + LIGHT_GRID_OCT_SIZE * 4),
    );
    bytes.extend_from_slice(RLIGHT_MAGIC);
    bytes.extend_from_slice(&RLIGHT_VERSION.to_le_bytes());
    bytes.extend_from_slice(&data.digest.0);
    for v in data.box_min {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in data.box_max {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for d in data.dims {
        bytes.extend_from_slice(&d.to_le_bytes());
    }
    bytes.extend_from_slice(&data.spacing.to_le_bytes());
    bytes.extend_from_slice(&data.fade.to_le_bytes());
    bytes.extend_from_slice(&data.max_dist.to_le_bytes());
    bytes.extend_from_slice(&probes.to_le_bytes());
    bytes.extend_from_slice(bytemuck::cast_slice(&data.sh));
    bytes.extend_from_slice(bytemuck::cast_slice(&data.offsets));
    bytes.extend_from_slice(bytemuck::cast_slice(&data.vis));

    let tmp = path.with_extension(format!("rlight.{}.tmp", std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| {
        Error::new(
            Failure::Engine,
            "light.write",
            format!("cannot write {}: {e}", tmp.display()),
            "check disk space and permissions",
        )
    })?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::new(
            Failure::Engine,
            "light.write",
            format!("cannot replace {}: {e}", path.display()),
            "close processes locking the light cache",
        )
    })
}

fn read_rlight_digest(path: &Path) -> Result<Option<Digest>, Error> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|e| {
        Error::new(
            Failure::Engine,
            "light.read",
            format!("cannot read {}: {e}", path.display()),
            "rebake the light zone",
        )
    })?;
    if bytes.len() < 40 || &bytes[0..4] != RLIGHT_MAGIC {
        return Ok(None);
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != RLIGHT_VERSION {
        return Ok(None);
    }
    let mut dig = [0u8; 32];
    dig.copy_from_slice(&bytes[8..40]);
    Ok(Some(Digest(dig)))
}

/// Reads a full `.rlight` file from disk.
pub fn read_rlight(path: &Path) -> Result<Option<BakedZoneData>, Error> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|e| {
        Error::new(
            Failure::Engine,
            "light.read",
            format!("cannot read {}: {e}", path.display()),
            "rebake the light zone",
        )
    })?;
    const HDR: usize = 4 + 4 + 32 + 12 + 12 + 12 + 16; // 92 bytes
    if bytes.len() < HDR || &bytes[0..4] != RLIGHT_MAGIC {
        return Ok(None);
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != RLIGHT_VERSION {
        return Ok(None);
    }
    let mut dig = [0u8; 32];
    dig.copy_from_slice(&bytes[8..40]);
    let rf32 = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let ru32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let box_min = [rf32(40), rf32(44), rf32(48)];
    let box_max = [rf32(52), rf32(56), rf32(60)];
    let dims = [ru32(64), ru32(68), ru32(72)];
    let spacing = rf32(76);
    let fade = rf32(80);
    let max_dist = rf32(84);
    let probes = ru32(88);
    if probes == 0 || probes != dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) {
        return Ok(None);
    }
    let sh_bytes = (probes as usize) * 32;
    let off_bytes = (probes as usize) * 16;
    let vis_bytes = (probes as usize) * LIGHT_GRID_OCT_SIZE * 4;
    if bytes.len() != HDR + sh_bytes + off_bytes + vis_bytes {
        return Ok(None);
    }
    let mut off = HDR;
    let sh: Vec<[u32; 4]> = bytemuck::cast_slice(&bytes[off..off + sh_bytes]).to_vec();
    off += sh_bytes;
    let offsets: Vec<[f32; 4]> = bytemuck::cast_slice(&bytes[off..off + off_bytes]).to_vec();
    off += off_bytes;
    let vis: Vec<u32> = bytemuck::cast_slice(&bytes[off..off + vis_bytes]).to_vec();
    Ok(Some(BakedZoneData {
        digest: Digest(dig),
        box_min,
        box_max,
        dims,
        spacing,
        fade,
        max_dist,
        sh,
        offsets,
        vis,
    }))
}

/// GPU buffers bound to `shade.slang`, `bounce_columns.slang`, and `froxel_light.slang`.
pub(crate) struct LightGridBinding {
    pub header: LightGridHeaderGpu,
    pub sh: BufferId,
    pub offsets: BufferId,
    pub vis: BufferId,
}

/// Compiled GPU kernels and resident zone buffers for the unified 3D Light Grid.
pub(crate) struct LightGrid {
    relocate: Kernel,
    bake: Kernel,
    smooth: Kernel,
    /// Cached GPU-resident combined buffers keyed by exact active zone digest list.
    resident_key: Vec<Digest>,
    resident_header: LightGridHeaderGpu,
    resident_sh: Option<Buffer>,
    resident_offsets: Option<Buffer>,
    resident_vis: Option<Buffer>,
    /// In-memory cache of loaded/baked `.rlight` zones by `(zone_name, digest)`.
    loaded: HashMap<String, BakedZoneData>,
}

impl LightGrid {
    pub(super) fn push_sources(
        shaders: &Shaders,
        look: &Look<'_>,
        batch: &mut ShaderBatch,
    ) -> Result<(), Error> {
        let base = shaders.engine("fast/light_grid_bake.slang");
        let reloc = look.fast_shade_sources(base.clone().define("LG_PASS", 0))?;
        let bake = look.fast_shade_sources(base.clone().define("LG_PASS", 1))?;
        let smooth = look.fast_shade_sources(base.define("LG_PASS", 2))?;
        batch.push("light grid relocate", reloc[0].clone());
        batch.push("light grid bake", bake[0].clone());
        batch.push("light grid smooth", smooth[0].clone());
        Ok(())
    }

    pub(super) fn take_kernels(compiled: &mut NamedKernels) -> Self {
        Self {
            relocate: compiled.take("light grid relocate"),
            bake: compiled.take("light grid bake"),
            smooth: compiled.take("light grid smooth"),
            resident_key: Vec::new(),
            resident_header: LightGridHeaderGpu::default(),
            resident_sh: None,
            resident_offsets: None,
            resident_vis: None,
            loaded: HashMap::new(),
        }
    }

    /// Computes the `(bounce_lamp_mask, baked_direct_mask)` 128-bit bitmasks for `zone` from `stage.lamp_looks`.
    pub(crate) fn compute_lamp_masks(
        film: rendom_scene::Film<'_>,
        zone: &LightZone,
        lamp_looks: &[Name],
    ) -> ([u32; 4], [u32; 4]) {
        let mut bounce_mask = [0u32; 4];
        let mut baked_direct = [0u32; 4];
        for (i, look_name) in lamp_looks.iter().take(128).enumerate() {
            if !zone.lamps.is_empty() && !zone.lamps.contains(look_name) {
                continue;
            }
            let mode = film.scene
                .looks
                .get(look_name)
                .map_or(LightMode::Mixed, |l| l.film_light_mode(look_name, film));
            match mode {
                LightMode::Live => {}
                LightMode::Mixed => {
                    bounce_mask[i >> 5] |= 1u32 << (i & 31);
                }
                LightMode::Baked => {
                    bounce_mask[i >> 5] |= 1u32 << (i & 31);
                    baked_direct[i >> 5] |= 1u32 << (i & 31);
                }
            }
        }
        (bounce_mask, baked_direct)
    }

    /// Computes the scene-wide 128-bit mask of `LightMode::Baked` lamps so `shade.slang` skips their direct pass inside fresh zones.
    pub(crate) fn scene_baked_lamp_mask(film: rendom_scene::Film<'_>, lamp_looks: &[Name]) -> [u32; 4] {
        let mut mask = [0u32; 4];
        for (i, look_name) in lamp_looks.iter().take(128).enumerate() {
            if film.scene
                .looks
                .get(look_name)
                .is_some_and(|l| l.film_light_mode(look_name, film) == LightMode::Baked)
            {
                mask[i >> 5] |= 1u32 << (i & 31);
            }
        }
        mask
    }

    /// Records GPU bake passes for one [`LightZone`] into `passes`, returning readback-ready buffers
    /// and zone metadata so the caller can execute and persist `.rlight`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_bake_zone(
        &self,
        passes: &mut Passes,
        film: rendom_scene::Film<'_>,
        zone: &LightZone,
        stage: &FastStage,
        raster: &RasterData,
        rest: BufferId,
        sparams: &impl bytemuck::NoUninit,
    ) -> (BakedZoneMeta, BufferId, BufferId, BufferId) {
        let scene = film.scene;
        let (lamp_mask, baked_direct_mask) =
            Self::compute_lamp_masks(film, zone, &stage.lamp_looks);
        let (box_min, box_max) = resolve_zone_bounds(zone, scene);
        let (dims, step, probe_count) = zone_grid_dims(box_min, box_max, zone.spacing);
        let diag = ((box_max[0] - box_min[0]).powi(2)
            + (box_max[1] - box_min[1]).powi(2)
            + (box_max[2] - box_min[2]).powi(2))
        .sqrt();
        let max_dist = (diag * 1.25).clamp(4.0, 64.0);
        let bounces = zone.bounces.clamp(1, 4);
        let rays = zone.rays.clamp(64, 512);

        let off_buf = passes.temp_buffer("lg bake offsets", u64::from(probe_count) * 16);
        let sh_a = passes.temp_buffer("lg bake sh a", u64::from(probe_count) * 32);
        let sh_b = passes.temp_buffer("lg bake sh b", u64::from(probe_count) * 32);
        let vis_buf = passes.temp_buffer(
            "lg bake vis",
            u64::from(probe_count) * (LIGHT_GRID_OCT_SIZE as u64) * 4,
        );
        let vis_dummy = passes.temp_buffer("lg bake vis dummy", 4);
        passes.fill(sh_a, 0);
        passes.fill(sh_b, 0);
        passes.fill(vis_buf, 0);
        passes.fill(vis_dummy, 0);

        let include_sky = scene
            .looks
            .iter()
            .find(|(_, l)| l.kind.as_str() == "light.sky")
            .is_none_or(|(n, l)| l.film_light_mode(n, film) != LightMode::Live);
        let include_key = scene
            .looks
            .iter()
            .find(|(_, l)| l.kind.as_str() == "light.key")
            .is_none_or(|(n, l)| l.film_light_mode(n, film) != LightMode::Live);
        let bake_flags = u32::from(include_sky) | (u32::from(include_key) << 1) | (1u32 << 2);

        let base_params = LightGridBakeParams {
            box_min,
            spacing: zone.spacing,
            step,
            max_dist,
            dims,
            probe_count,
            rays,
            bounce_idx: 0,
            seed: (scene.seed as u32) ^ 0x51a7_c319,
            flags: bake_flags,
            lamp_mask,
            baked_direct_mask,
        };

        let mut header = LightGridHeaderGpu::default();
        header.enabled = 1;
        header.zone_count = 1;
        header.zones[0] = LightGridZoneGpu {
            box_min,
            spacing: zone.spacing,
            inv_step: [1.0 / step[0], 1.0 / step[1], 1.0 / step[2]],
            fade: zone.fade.max(0.05),
            dims,
            probe_base: 0,
            box_max,
            flags: ZONE_FLAG_ACTIVE,
            reserved: [max_dist, 0.0, 0.0, 0.0],
        };

        // Pass 0: Probe relocation & inside-solid detection.
        {
            let mut p = passes.pass("light grid relocate", &self.relocate);
            p = bind_bake_common(p, &self.relocate, stage, raster, rest, sparams, &base_params, &header);
            p = p.write("lg_offsets_out", off_buf);
            p.threads([probe_count, 1, 1]);
        }

        // Pass 1: Multi-bounce SH + 8x8 octahedral Chebyshev bake (ping-ponging sh_a / sh_b).
        let mut final_sh = sh_a;
        for b in 0..bounces {
            let (sh_in, sh_out) = if b % 2 == 0 { (sh_b, sh_a) } else { (sh_a, sh_b) };
            let (vis_in, vis_out) = if b == 0 { (vis_dummy, vis_buf) } else { (vis_buf, vis_dummy) };
            let params = LightGridBakeParams {
                bounce_idx: b,
                ..base_params
            };
            let mut p = passes.pass("light grid bake", &self.bake);
            p = bind_bake_common(p, &self.bake, stage, raster, rest, sparams, &params, &header);
            p = bind_if(p, &self.bake, "lg_sh", sh_in);
            p = bind_if(p, &self.bake, "lg_offsets", off_buf);
            p = bind_if(p, &self.bake, "lg_vis", vis_in);
            p = p.write("lg_sh_out", sh_out);
            p = p.write("lg_vis_out", vis_out);
            p.threads([probe_count, 1, 1]);
            final_sh = sh_out;
        }

        // Pass 2: Two geometry-aware (two-way static LOS) 3x3x3 probe SH smoothing passes
        // at bake time (0.00 ms runtime cost) to remove Monte Carlo clouds without leaking past walls.
        for _ in 0..2 {
            let (sh_in, sh_out) = if final_sh == sh_a { (sh_a, sh_b) } else { (sh_b, sh_a) };
            let mut p = passes.pass("light grid smooth", &self.smooth);
            p = bind_bake_common(p, &self.smooth, stage, raster, rest, sparams, &base_params, &header);
            p = bind_if(p, &self.smooth, "lg_sh", sh_in);
            p = bind_if(p, &self.smooth, "lg_offsets", off_buf);
            p = bind_if(p, &self.smooth, "lg_vis", vis_buf);
            p = p.write("lg_sh_out", sh_out);
            p.threads([probe_count, 1, 1]);
            final_sh = sh_out;
        }

        let meta = BakedZoneMeta {
            digest: zone_digest(scene, zone, |object| film.can_lead(object), |name, look| look.film_light_mode(name, film)),
            box_min,
            box_max,
            dims,
            spacing: zone.spacing,
            fade: zone.fade,
            max_dist,
        };
        (meta, final_sh, off_buf, vis_buf)
    }

    /// Loads fresh `.rlight` zones near `camera_pos` (up to 16, sorted finest spacing first) and
    /// prepares GPU buffers for `shade.slang`, `bounce_columns.slang`, and `froxel_light.slang`.
    ///
    /// Stale or missing zones are skipped quietly (falling back to live bounce; editing never waits).
    pub(crate) fn prepare_frame(
        &mut self,
        gpu: &Device,
        passes: &mut Passes,
        film: rendom_scene::Film<'_>,
        camera_pos: [f32; 3],
        lamp_looks: &[Name],
    ) -> Result<LightGridBinding, Error> {
        let scene = film.scene;
        // Collect all fresh zones with distance to camera.
        let mut candidates: Vec<(f32, f32, String, BakedZoneData)> = Vec::new();
        for zone in &scene.light_zones {
            let want = zone_digest(scene, zone, |object| film.can_lead(object), |name, look| look.film_light_mode(name, film));
            let name = zone.name.as_str().to_owned();
            let cached_fresh = self.loaded.get(&name).filter(|z| z.digest == want).cloned();
            let data = if let Some(d) = cached_fresh {
                Some(d)
            } else {
                let path = zone_cache_path(film.folder, zone);
                match read_rlight(&path)? {
                    Some(d) if d.digest == want => {
                        self.loaded.insert(name.clone(), d.clone());
                        Some(d)
                    }
                    _ => None,
                }
            };
            if let Some(d) = data {
                let dist = point_box_distance(camera_pos, d.box_min, d.box_max);
                candidates.push((dist, d.spacing, name, d));
            }
        }

        if candidates.is_empty() {
            let dummy_sh = passes.temp_buffer("lg dummy sh", 32);
            let dummy_off = passes.temp_buffer("lg dummy off", 16);
            let dummy_vis = passes.temp_buffer("lg dummy vis", 4);
            passes.fill(dummy_sh, 0);
            passes.fill(dummy_off, 0);
            passes.fill(dummy_vis, 0);
            return Ok(LightGridBinding {
                header: LightGridHeaderGpu::default(),
                sh: dummy_sh,
                offsets: dummy_off,
                vis: dummy_vis,
            });
        }

        // Camera-proximity residency: keep nearest LIGHT_GRID_MAX_ZONES, then sort finest spacing first!
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.truncate(LIGHT_GRID_MAX_ZONES);
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)));

        let baked_lamp_mask = Self::scene_baked_lamp_mask(film, lamp_looks);
        let key: Vec<Digest> = candidates.iter().map(|c| c.3.digest).collect();
        if key != self.resident_key || self.resident_sh.is_none() {
            let mut header = LightGridHeaderGpu::default();
            header.enabled = 1;
            header.zone_count = candidates.len() as u32;
            header.baked_lamp_mask = baked_lamp_mask;
            let mut all_sh: Vec<[u32; 4]> = Vec::new();
            let mut all_off: Vec<[f32; 4]> = Vec::new();
            let mut all_vis: Vec<u32> = Vec::new();

            for (i, (_, _, _, z)) in candidates.iter().enumerate() {
                let base = (all_off.len()) as u32;
                let step = [
                    (z.box_max[0] - z.box_min[0]).max(0.1) / (z.dims[0] - 1) as f32,
                    (z.box_max[1] - z.box_min[1]).max(0.1) / (z.dims[1] - 1) as f32,
                    (z.box_max[2] - z.box_min[2]).max(0.1) / (z.dims[2] - 1) as f32,
                ];
                header.zones[i] = LightGridZoneGpu {
                    box_min: z.box_min,
                    spacing: z.spacing,
                    inv_step: [1.0 / step[0], 1.0 / step[1], 1.0 / step[2]],
                    fade: z.fade.max(0.05),
                    dims: z.dims,
                    probe_base: base,
                    box_max: z.box_max,
                    flags: ZONE_FLAG_ACTIVE,
                    reserved: [z.max_dist, 0.0, 0.0, 0.0],
                };
                all_sh.extend_from_slice(&z.sh);
                all_off.extend_from_slice(&z.offsets);
                all_vis.extend_from_slice(&z.vis);
            }

            let mk = |name: &str, data: &[u8]| -> Result<Buffer, Error> {
                let buf = gpu
                    .buffer(name, data.len().max(16) as u64, Memory::Device)
                    .map_err(crate::error::of_card)?;
                Ok(buf)
            };
            let sh_bytes: &[u8] = bytemuck::cast_slice(&all_sh);
            let off_bytes: &[u8] = bytemuck::cast_slice(&all_off);
            let vis_bytes: &[u8] = bytemuck::cast_slice(&all_vis);
            let sh_buf = mk("light grid sh", sh_bytes)?;
            let off_buf = mk("light grid offsets", off_bytes)?;
            let vis_buf = mk("light grid vis", vis_bytes)?;

            let sh_id = passes.buffer(&sh_buf);
            let off_id = passes.buffer(&off_buf);
            let vis_id = passes.buffer(&vis_buf);
            passes.upload(sh_id, &all_sh);
            passes.upload(off_id, &all_off);
            passes.upload(vis_id, &all_vis);

            self.resident_key = key;
            self.resident_header = header;
            self.resident_sh = Some(sh_buf);
            self.resident_offsets = Some(off_buf);
            self.resident_vis = Some(vis_buf);
            return Ok(LightGridBinding {
                header,
                sh: sh_id,
                offsets: off_id,
                vis: vis_id,
            });
        }

        let mut header = self.resident_header;
        header.baked_lamp_mask = baked_lamp_mask;
        let sh_id = passes.buffer(self.resident_sh.as_ref().unwrap());
        let off_id = passes.buffer(self.resident_offsets.as_ref().unwrap());
        let vis_id = passes.buffer(self.resident_vis.as_ref().unwrap());
        Ok(LightGridBinding {
            header,
            sh: sh_id,
            offsets: off_id,
            vis: vis_id,
        })
    }

    /// Injects freshly baked data directly into the in-memory cache so the next frame picks it up immediately.
    pub(crate) fn insert_baked(&mut self, zone_name: &str, data: BakedZoneData) {
        self.loaded.insert(zone_name.to_owned(), data);
        self.resident_key.clear();
    }
}

/// Metadata returned alongside GPU bake buffers from [`LightGrid::record_bake_zone`].
pub(crate) struct BakedZoneMeta {
    pub digest: Digest,
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub dims: [u32; 3],
    pub spacing: f32,
    pub fade: f32,
    pub max_dist: f32,
}

fn point_box_distance(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let dx = (mn[0] - p[0]).max(0.0).max(p[0] - mx[0]);
    let dy = (mn[1] - p[1]).max(0.0).max(p[1] - mx[1]);
    let dz = (mn[2] - p[2]).max(0.0).max(p[2] - mx[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn bind_if<'a>(pass: PassBuilder<'a>, kernel: &Kernel, name: &'static str, buf: BufferId) -> PassBuilder<'a> {
    if kernel.layout().param(name).is_some() {
        pass.read(name, buf)
    } else {
        pass
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_bake_common<'a>(
    mut p: PassBuilder<'a>,
    kernel: &Kernel,
    stage: &FastStage,
    raster: &RasterData,
    rest: BufferId,
    sparams: &impl bytemuck::NoUninit,
    bake: &LightGridBakeParams,
    header: &LightGridHeaderGpu,
) -> PassBuilder<'a> {
    if kernel.layout().param("frame").is_some() {
        p = p.constants("frame", &stage.frame);
    }
    if kernel.layout().param("sparams").is_some() {
        p = p.constants("sparams", sparams);
    }
    if kernel.layout().param("bake").is_some() {
        p = p.constants("bake", bake);
    }
    if kernel.layout().param("lg_header").is_some() {
        p = p.constants("lg_header", header);
    }
    p = bind_if(p, kernel, "stage", stage.stage);
    p = bind_if(p, kernel, "lamps", stage.lamps);
    p = bind_if(p, kernel, "spots", stage.spots);
    p = bind_if(p, kernel, "rest", rest);
    p = bind_if(p, kernel, "copy_rest", stage.copies);
    p = bind_if(p, kernel, "planes", raster.planes);
    if kernel.layout().param("landed").is_some() {
        p = p.read("landed", raster.landed);
    }
    if kernel.layout().param("flying").is_some() {
        p = p.read("flying", raster.flying);
    }
    if kernel.layout().param("refl_unlit").is_some() {
        p = p.read("refl_unlit", raster.landed);
    }
    p = bind_if(p, kernel, "refl_now", raster.now);
    p = bind_if(p, kernel, "refl_named", stage.named);
    p = bind_if(p, kernel, "refl_plain", stage.slots[0]);
    p = bind_if(p, kernel, "refl_stone", stage.slots[1]);
    p = bind_if(p, kernel, "refl_pane", stage.slots[3]);
    p = bind_if(p, kernel, "refl_metal", stage.slots[4]);
    p = bind_if(p, kernel, "refl_mesh_look", stage.mesh_looks);
    if let Some(m) = raster.meshes {
        p = bind_if(p, kernel, "mesh_of", m[0]);
        p = bind_if(p, kernel, "meshes", m[1]);
        p = bind_if(p, kernel, "refl_triangles", m[2]);
        p = bind_if(p, kernel, "refl_corners", m[3]);
        p = bind_if(p, kernel, "refl_colours", m[4]);
    }
    p
}

/// Binds the shared 3D Light Grid descriptors onto any compute pass (`shade.slang`,
/// `bounce_columns.slang`, or `froxel_light.slang`) if referenced by `kernel`.
pub(crate) fn bind_light_grid_read<'a>(
    mut pass: PassBuilder<'a>,
    kernel: &Kernel,
    lg: &LightGridBinding,
) -> PassBuilder<'a> {
    if kernel.layout().param("lg_header").is_some() {
        pass = pass.constants("lg_header", &lg.header);
    }
    if kernel.layout().param("lg_sh").is_some() {
        pass = pass.read("lg_sh", lg.sh);
    }
    if kernel.layout().param("lg_offsets").is_some() {
        pass = pass.read("lg_offsets", lg.offsets);
    }
    if kernel.layout().param("lg_vis").is_some() {
        pass = pass.read("lg_vis", lg.vis);
    }
    pass
}
