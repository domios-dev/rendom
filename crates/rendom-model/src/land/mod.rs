//! Procedural landscape generation (`rendom model land SPEC.land.json --out OUT.glb`).
//!
//! Builds seeded, crack-free, star-free adaptive landscapes from 100 m yards to 40 km
//! mountain ranges, with multi-layer geomorphology, hydraulic + thermal erosion (CPU
//! reference + GPU hooks), Slang height functions, 16-bit PNG heightmaps, flatten pads,
//! paths, bevelled hexagonal basalt columns, per-ring normal/AO/albedo/roughness maps,
//! terrain masks (slope, height, wetness, wind side), and mask-driven clumped scatter.

pub mod compose;
pub mod dream;
pub mod erosion;
pub mod height;
pub mod maps;
pub mod mesh;
pub mod overhang;
pub mod ridges;
pub mod scatter;
pub mod spec;

pub use compose::measure_skyline_error;
pub use erosion::{CpuOnlyHooks, ErosionParams, LandGpuHooks, erode_cpu};
pub use height::{DualHeightField, HeightGrid, HeightPicture};
pub use maps::{
    BakedRingTextures, bake_basalt_column_textures, bake_ring_textures, export_maps_dir,
    write_height16_png,
};
pub use mesh::{
    MeshBuild, TerrainIntegrity, build_terrain_mesh, build_terrain_mesh_result,
    verify_terrain_integrity, verify_terrain_integrity_with_bend,
};
pub use overhang::{OverhangBake, bake_overhang_layer, bake_overhang_material};
pub use scatter::{ScatterOutput, generate_scatter};
pub use spec::{
    AeolianMode, BaseForm, BlendMode, ComposeMaskKind, DuneStyle, FocusZone, GravityMode,
    GrowthKind, LAND_SCHEMA, LandSpec, LayerSpec, LodConfig, MaterialPreset, MaterialSpec,
    NoiseMode, OverhangKind, ResolvedMaterial, RidgeCrest, RidgeRiver, RingConfig, ScatterSpec,
    read_land_spec,
};

use rendom_core::Error;
use rendom_core::math::Vec3;
use rendom_mesh::{Material, Mesh, Picture};
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

/// Per-ring diagnostics returned in [`LandReport`].
#[derive(Debug, Clone, Serialize)]
pub struct RingReport {
    pub name: String,
    pub triangles: u32,
    pub texture_size: u32,
    pub bounds_xy: [f32; 4],
}

/// Summary report of a procedural landscape build.
#[derive(Debug, Clone, Serialize)]
pub struct LandReport {
    pub seed: u32,
    pub size_xy: [f32; 2],
    pub elevation_range: [f32; 2],
    pub bounds: [Vec3; 2],
    pub vertices: usize,
    pub triangles: usize,
    pub tiles: usize,
    pub lod_depths: [u32; 2],
    pub cell_range_m: [f32; 2],
    pub interior_cracks: usize,
    pub star_vertices: usize,
    pub max_valence: usize,
    pub basalt_columns: usize,
    pub overhang_formations: usize,
    pub overhang_max_error_m: f32,
    pub skyline_max_error_m: Option<f32>,
    pub skyline_rms_error_m: Option<f32>,
    pub used_gpu_erosion: bool,
    pub used_gpu_slang: bool,
    pub rings: Vec<RingReport>,
    pub scatter_counts: Vec<(String, usize)>,
    pub height_ms: f64,
    pub mesh_ms: f64,
    pub maps_ms: f64,
    pub total_ms: f64,
}

/// Complete output of [`build_land_with_hooks`]: ready-to-write `Mesh`, scatter tables,
/// baked ring textures, heightfield, and timing/integrity report.
pub struct LandOutput {
    pub mesh: Mesh,
    pub heightfield: DualHeightField,
    pub baked_rings: Vec<BakedRingTextures>,
    pub ring_names: Vec<String>,
    pub scatter: Vec<ScatterOutput>,
    pub report: LandReport,
}

/// Builds a landscape purely on CPU (suitable for tests and GPU-free workflows).
pub fn build_land(spec: &LandSpec, base_dir: &Path) -> Result<LandOutput, Error> {
    let mut hooks = CpuOnlyHooks;
    build_land_with_hooks(spec, base_dir, &mut hooks)
}

/// Builds a landscape using optional GPU compute hooks for erosion and Slang height layers.
pub fn build_land_with_hooks(
    spec: &LandSpec,
    base_dir: &Path,
    hooks: &mut dyn LandGpuHooks,
) -> Result<LandOutput, Error> {
    spec.validate()?;
    let t_total = Instant::now();

    // 1. Heightfield stack (macro + optional fine near cascade).
    let t0 = Instant::now();
    let hf = DualHeightField::build(spec, base_dir, hooks)?;
    let height_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 2. Adaptive restricted-quadtree mesh (+ optional basalt columns and SDF-baked overhangs).
    let t1 = Instant::now();
    let rings = spec.effective_rings();
    let built = build_terrain_mesh_result(spec, &hf, &rings)?;
    let mesh_ms = t1.elapsed().as_secs_f64() * 1e3;

    // Verify crack-free, star-free integrity on terrain surface triangles (excluding optional column/overhang overlays).
    let integrity = verify_terrain_integrity_with_bend(
        &built.corners,
        &built.triangles[..built.terrain_tri_end],
        spec.world_bounds(),
        built.world_bend,
    );
    let skyline_err = measure_skyline_error(spec, &hf);

    // 3. Per-ring texture baking (albedo, normal + micro-ripples, roughness, AO).
    let t2 = Instant::now();
    let mat = spec.material.resolve();
    let mut materials: Vec<Material> = Vec::new();
    let mut pictures: Vec<Picture> = Vec::new();
    let mut baked_rings: Vec<BakedRingTextures> = Vec::new();
    let mut ring_names: Vec<String> = Vec::new();
    let mut ring_reports: Vec<RingReport> = Vec::new();

    for (idx, (&ring_idx, &uv_bounds)) in built
        .ring_indices
        .iter()
        .zip(&built.ring_uv_bounds)
        .enumerate()
    {
        let ring = &rings[ring_idx];
        let first_pic = pictures.len() as u32;
        let baked = bake_ring_textures(spec, base_dir, &hf, ring, uv_bounds, mat, first_pic);
        materials.push(baked.material.clone());
        pictures.push(baked.albedo.clone());
        pictures.push(baked.normal.clone());
        pictures.push(baked.rough.clone());
        pictures.push(baked.ao.clone());
        ring_names.push(ring.name.clone());
        ring_reports.push(RingReport {
            name: ring.name.clone(),
            triangles: built.parts[idx].count,
            texture_size: ring.texture_size,
            bounds_xy: uv_bounds,
        });
        baked_rings.push(baked);
    }

    if built.has_basalt_columns {
        let first_pic = pictures.len() as u32;
        let btex = bake_basalt_column_textures(spec.seed, first_pic);
        materials.push(btex.material);
        pictures.push(btex.albedo);
        pictures.push(btex.normal);
        pictures.push(btex.rough);
        pictures.push(btex.ao);
    }
    if built.has_overhangs {
        let first_pic = pictures.len() as u32;
        let mut relief_path: Option<std::path::PathBuf> = None;
        let mut relief_strength = 2.4f32;
        for layer in &spec.layers {
            if let spec::LayerSpec::Overhang {
                relief_picture: Some(rel),
                relief_strength: rs,
                ..
            } = layer
            {
                let p = Path::new(rel);
                relief_path = Some(if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    base_dir.join(p)
                });
                relief_strength = *rs;
                break;
            }
        }
        let (omat, oalb, onrm) =
            bake_overhang_material(spec.seed, first_pic, relief_path.as_deref(), relief_strength);
        materials.push(omat);
        pictures.push(oalb);
        pictures.push(onrm);
    }
    let maps_ms = t2.elapsed().as_secs_f64() * 1e3;

    // 4. Bounds calculation across all emitted corners.
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for c in &built.corners {
        for i in 0..3 {
            bmin[i] = bmin[i].min(c.place[i]);
            bmax[i] = bmax[i].max(c.place[i]);
        }
    }
    if !bmin[0].is_finite() {
        bmin = [0.0; 3];
        bmax = [1.0; 3];
    }

    // 5. Optional mask-driven clumped scatter tables.
    let mut scatter_out = Vec::with_capacity(spec.scatter.len());
    let mut scatter_counts = Vec::with_capacity(spec.scatter.len());
    for sc in &spec.scatter {
        let out = generate_scatter(spec, &hf, sc)?;
        scatter_counts.push((out.name.clone(), out.count));
        scatter_out.push(out);
    }

    let mesh = Mesh {
        corners: built.corners,
        triangles: built.triangles,
        parts: built.parts,
        materials,
        pictures,
        bounds: [bmin, bmax],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    };

    let report = LandReport {
        seed: spec.seed,
        size_xy: spec.size,
        elevation_range: [hf.z_min, hf.z_max],
        bounds: [bmin, bmax],
        vertices: mesh.corners.len(),
        triangles: mesh.triangles.len(),
        tiles: built.tile_count,
        lod_depths: [built.min_depth, built.max_depth],
        cell_range_m: [built.min_cell_m, built.max_cell_m],
        interior_cracks: integrity.interior_cracks,
        star_vertices: integrity.star_vertices,
        max_valence: integrity.max_valence,
        basalt_columns: built.column_count,
        overhang_formations: built.overhang_count,
        overhang_max_error_m: built.overhang_max_error,
        skyline_max_error_m: skyline_err.map(|(m, _)| m),
        skyline_rms_error_m: skyline_err.map(|(_, r)| r),
        used_gpu_erosion: hf.used_gpu_erosion,
        used_gpu_slang: hf.used_gpu_slang,
        rings: ring_reports,
        scatter_counts,
        height_ms,
        mesh_ms,
        maps_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
    };

    Ok(LandOutput {
        mesh,
        heightfield: hf,
        baked_rings,
        ring_names,
        scatter: scatter_out,
        report,
    })
}
