//! Focused unit tests for procedural landscapes (`rendom-model::land`).
//!
//! Covers:
//! - Deterministic seed reproducibility (same seed -> identical mesh bit-for-bit).
//! - Zero interior cracks across tile and ring boundaries (100 m yard AND 40 km mountain range).
//! - Zero star vertices and bounded vertex valence across adaptive LOD transitions.
//! - Multi-level LOD depth span (fine near camera/focus & ridges, coarse far).
//! - Flatten pad accuracy and path carving.
//! - Hydraulic + thermal erosion carving valleys and accumulating wetness.
//! - 16-bit PNG heightmap round-trip.
//! - Bevelled star-free hexagonal basalt columns.
//! - Mask-driven clumped scatter lying flush on the ground and tilted to slope.

use rendom_model::{
    BaseForm, BlendMode, DuneStyle, FocusZone, LAND_SCHEMA, LandSpec, LayerSpec, LodConfig,
    MaterialPreset, MaterialSpec, NoiseMode, RingConfig, ScatterSpec, build_land, export_maps_dir,
    read, verify_terrain_integrity, write, write_height16_png,
};
use std::path::Path;

fn sample_dunes_spec(seed: u32) -> LandSpec {
    LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed,
        size: [600.0, 600.0],
        origin: [0.0, 0.0],
        grid: 128,
        detail_grid: None,
        wind_degrees: 30.0,
        focus: vec![FocusZone {
            at: [0.0, -40.0],
            radius: 60.0,
            cell: 2.0,
        }],
        lod: LodConfig {
            min_cell: 2.0,
            max_cell: 32.0,
            tile_cells: 8,
            ridge_threshold: 0.4,
            max_triangles: 80_000,
            distance_ratio: 0.03,
        },
        rings: vec![
            RingConfig {
                name: "near".to_owned(),
                radius: 110.0,
                texture_size: 128,
                ripple_wavelength: Some(0.5),
                ripple_strength: Some(0.5),
            },
            RingConfig {
                name: "far".to_owned(),
                radius: 400.0,
                texture_size: 64,
                ripple_wavelength: Some(0.0),
                ripple_strength: Some(0.0),
            },
        ],
        layers: vec![
            LayerSpec::Base {
                form: BaseForm::Dunes,
                height: 24.0,
                wavelength: 85.0,
                at: [0.0, 0.0],
                radius: None,
                angle_degrees: 0.0,
                wind_degrees: Some(30.0),
                slip_degrees: 33.0,
                style: DuneStyle::Mixed,
                sharpness: 0.85,
                peaks: 5,
                width: None,
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            LayerSpec::Path {
                points: vec![[-60.0, -80.0], [0.0, -40.0], [50.0, 30.0]],
                width: 4.0,
                falloff: 4.0,
                depth: 0.4,
                level: true,
            },
            LayerSpec::Flatten {
                at: [0.0, -40.0],
                size: [40.0, 30.0],
                yaw: 0.0,
                height: Some(8.0),
                falloff: 10.0,
            },
        ],
        material: MaterialSpec {
            preset: MaterialPreset::Dunes,
            ..MaterialSpec::default()
        },
        scatter: vec![ScatterSpec {
            name: "stones".to_owned(),
            models: vec!["rock_a".to_owned(), "rock_b".to_owned()],
            count: 120,
            clumps: 8,
            clump_radius: 10.0,
            scale: [0.5, 1.3],
            align_to_slope: 0.9,
            sink: 0.05,
            slope_range: [0.0, 28.0],
            height_range: [0.0, 1.0],
            wetness_range: [0.0, 1.0],
            wind_range: [0.0, 1.0],
            bounds: Some([-100.0, -100.0, 100.0, 100.0]),
            min_spacing: 0.8,
            seed: 99,
        }],
    }
}

#[test]
fn same_seed_produces_identical_mesh_and_zero_cracks() {
    let spec = sample_dunes_spec(42);
    let a = build_land(&spec, Path::new(".")).expect("first build");
    let b = build_land(&spec, Path::new(".")).expect("second build");

    assert_eq!(a.mesh.corners.len(), b.mesh.corners.len());
    assert_eq!(a.mesh.triangles, b.mesh.triangles);
    for (ca, cb) in a.mesh.corners.iter().zip(&b.mesh.corners) {
        assert_eq!(ca.place, cb.place, "vertex places must match bit-for-bit");
        assert_eq!(ca.normal, cb.normal, "vertex normals must match bit-for-bit");
        assert_eq!(ca.uv, cb.uv);
    }

    assert_eq!(a.report.interior_cracks, 0, "terrain must have zero cracks between tiles/rings");
    assert_eq!(a.report.star_vertices, 0, "terrain must have zero star vertices");
    assert!(a.report.max_valence <= 10, "max valence {} too high", a.report.max_valence);
    assert!(
        a.report.lod_depths[1] > a.report.lod_depths[0],
        "expected multi-level adaptive LOD depths, got {:?}",
        a.report.lod_depths
    );

    // Verify flatten pad holds exact elevation (8.0 m) across its interior.
    for dy in [-8.0f32, 0.0, 8.0] {
        for dx in [-12.0f32, 0.0, 12.0] {
            let z = a.heightfield.height_at(dx, -40.0 + dy);
            assert!(
                (z - 8.0).abs() < 0.5,
                "flatten pad at ({dx}, {}) expected ~8.0 m, got {z}",
                -40.0 + dy
            );
        }
    }

    // Verify scatter instances sit on the terrain surface with unit-length turns.
    assert_eq!(a.scatter.len(), 1);
    let sc = &a.scatter[0];
    assert!(sc.count > 40, "expected scatter rows, got {}", sc.count);
    let places = sc.table.vec3s("rest_place").unwrap();
    let turns = sc.table.turns("rest_turn").unwrap();
    for (p, t) in places.iter().zip(turns) {
        let ground = a.heightfield.height_at(p[0], p[1]);
        assert!(
            ((ground - 0.05) - p[2]).abs() < 1e-3,
            "scatter point should lie flush on terrain minus sink"
        );
        let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + t[3] * t[3]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "scatter turn must be unit quaternion");
    }

    // Different seed produces distinct terrain heights.
    let c = build_land(&sample_dunes_spec(777), Path::new(".")).expect("other seed");
    assert_ne!(a.heightfield.macro_grid.z, c.heightfield.macro_grid.z);
}

#[test]
fn forty_km_mountain_range_has_levels_and_zero_cracks() {
    let spec = LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed: 108,
        size: [40_000.0, 40_000.0],
        origin: [0.0, 0.0],
        grid: 128,
        detail_grid: Some(96),
        wind_degrees: 15.0,
        focus: vec![FocusZone {
            at: [0.0, -400.0],
            radius: 150.0,
            cell: 2.0,
        }],
        lod: LodConfig {
            min_cell: 2.0,
            max_cell: 600.0,
            tile_cells: 8,
            ridge_threshold: 8.0,
            max_triangles: 120_000,
            distance_ratio: 0.02,
        },
        rings: vec![
            RingConfig {
                name: "near".to_owned(),
                radius: 250.0,
                texture_size: 64,
                ripple_wavelength: None,
                ripple_strength: None,
            },
            RingConfig {
                name: "mid".to_owned(),
                radius: 3000.0,
                texture_size: 64,
                ripple_wavelength: None,
                ripple_strength: None,
            },
            RingConfig {
                name: "far".to_owned(),
                radius: 25_000.0,
                texture_size: 64,
                ripple_wavelength: None,
                ripple_strength: None,
            },
        ],
        layers: vec![
            LayerSpec::Base {
                form: BaseForm::Hills,
                height: 45.0,
                wavelength: 600.0,
                at: [0.0, 0.0],
                radius: None,
                angle_degrees: 0.0,
                wind_degrees: None,
                slip_degrees: 35.0,
                style: DuneStyle::Mixed,
                sharpness: 0.5,
                peaks: 3,
                width: None,
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            LayerSpec::Base {
                form: BaseForm::Massif,
                height: 3600.0,
                wavelength: 1800.0,
                at: [0.0, 12_000.0],
                radius: Some(9500.0),
                angle_degrees: 0.0,
                wind_degrees: None,
                slip_degrees: 38.0,
                style: DuneStyle::Mixed,
                sharpness: 0.85,
                peaks: 6,
                width: None,
                sea_level: 0.0,
                blend: BlendMode::Max,
                seed_offset: 5,
            },
            LayerSpec::Erosion {
                iterations: 20,
                rain: 0.015,
                evaporation: 0.02,
                capacity: 4.0,
                dissolve: 0.3,
                deposit: 0.3,
                talus_degrees: 38.0,
                thermal_iterations: 8,
                thermal_rate: 0.3,
                gpu: false,
            },
            LayerSpec::RockCliff {
                min_slope_degrees: 40.0,
                amplitude: 16.0,
                strata_scale: 35.0,
                crack_scale: 45.0,
                min_height: Some(300.0),
                seed_offset: 3,
                fracture_joints: false,
            },
        ],
        material: MaterialSpec {
            preset: MaterialPreset::Mountain,
            ..MaterialSpec::default()
        },
        scatter: Vec::new(),
    };

    let out = build_land(&spec, Path::new(".")).expect("40 km mountain build");
    assert_eq!(out.report.interior_cracks, 0, "40 km terrain must have zero interior cracks");
    assert_eq!(out.report.star_vertices, 0, "40 km terrain must have zero star vertices");
    assert!(
        out.report.lod_depths[1] - out.report.lod_depths[0] >= 3,
        "40 km landscape must span multiple quadtree LOD levels, got {:?}",
        out.report.lod_depths
    );
    assert!(
        out.report.elevation_range[1] > 1500.0,
        "mountain massif must reach alpine scale, got {:?}",
        out.report.elevation_range
    );
    assert!(
        out.report.cell_range_m[0] < out.report.cell_range_m[1] * 0.2,
        "near cells must be much finer than far cells: {:?}",
        out.report.cell_range_m
    );
    // Double-check GLB round-trip serialization & integrity.
    let tmp = tempfile::tempdir().unwrap();
    let glb_path = tmp.path().join("mountain.glb");
    write(&glb_path, &out.mesh).expect("write glb");
    let loaded = read(&glb_path).expect("read glb");
    assert_eq!(loaded.triangles.len(), out.mesh.triangles.len());
    let recheck = verify_terrain_integrity(&loaded.corners, &loaded.triangles, spec.world_bounds());
    assert_eq!(recheck.interior_cracks, 0);
}

#[test]
fn heightmap_16bit_roundtrip_and_basalt_columns() {
    let tmp = tempfile::tempdir().unwrap();
    let spec1 = LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed: 7,
        size: [160.0, 160.0],
        origin: [0.0, 0.0],
        grid: 64,
        detail_grid: None,
        wind_degrees: 0.0,
        focus: vec![FocusZone {
            at: [0.0, 0.0],
            radius: 50.0,
            cell: 2.0,
        }],
        lod: LodConfig {
            min_cell: 2.0,
            max_cell: 16.0,
            tile_cells: 8,
            ridge_threshold: 0.3,
            max_triangles: 50_000,
            distance_ratio: 0.03,
        },
        rings: vec![RingConfig {
            name: "land".to_owned(),
            radius: 120.0,
            texture_size: 64,
            ripple_wavelength: None,
            ripple_strength: None,
        }],
        layers: vec![
            LayerSpec::Noise {
                mode: NoiseMode::Ridged,
                octaves: 3,
                scale: 55.0,
                amplitude: 16.0,
                persistence: 0.5,
                lacunarity: 2.0,
                warp_strength: 0.0,
                warp_scale: 80.0,
                blend: BlendMode::Add,
                at: None,
                radius: None,
                min_height: None,
                max_height: None,
                seed_offset: 0,
            },
            LayerSpec::Basalt {
                cell_size: 4.5,
                height: 12.0,
                step: 1.5,
                bevel: 0.2,
                at: [0.0, 0.0],
                radius: 26.0,
                falloff: 10.0,
                add_columns: true,
            },
        ],
        material: MaterialSpec {
            preset: MaterialPreset::Basalt,
            ..MaterialSpec::default()
        },
        scatter: Vec::new(),
    };
    let out1 = build_land(&spec1, tmp.path()).expect("basalt build");
    assert!(out1.report.basalt_columns > 20, "expected bevelled basalt columns");
    assert_eq!(out1.report.interior_cracks, 0);

    let maps_dir = tmp.path().join("maps");
    let files = export_maps_dir(&maps_dir, &out1.heightfield, &out1.baked_rings, &out1.ring_names, 64)
        .expect("export maps");
    assert!(files.iter().any(|f| f == "height16.png"));
    assert!(files.iter().any(|f| f == "mask_slope.png"));
    assert!(files.iter().any(|f| f == "mask_wetness.png"));
    assert!(files.iter().any(|f| f == "mask_wind.png"));

    let h16 = tmp.path().join("h16.png");
    write_height16_png(&h16, &out1.heightfield, 64).expect("write 16-bit png");

    // Re-import the 16-bit PNG via a Heightmap layer and verify peak elevation matches.
    let spec2 = LandSpec {
        layers: vec![LayerSpec::Heightmap {
            file: "h16.png".to_owned(),
            min_height: out1.report.elevation_range[0],
            max_height: out1.report.elevation_range[1],
            blend: BlendMode::Replace,
            bounds: None,
        }],
        ..spec1
    };
    let out2 = build_land(&spec2, tmp.path()).expect("heightmap import");
    assert!(
        (out2.report.elevation_range[1] - out1.report.elevation_range[1]).abs() < 1.5,
        "16-bit PNG heightmap round-trip drifted too far: {:?} vs {:?}",
        out2.report.elevation_range,
        out1.report.elevation_range
    );

    // One-command elevation helper: from_heightmap builds a crack-free mountain with near focus,
    // 3D RockCliff strata, and a levelled courtyard pad directly from a tiny 16-bit PNG.
    let spec3 = LandSpec::from_heightmap(
        "h16.png".to_owned(),
        [600.0, 600.0],
        0.0,
        240.0,
        [0.0, -120.0],
        Some([0.0, 140.0]),
        MaterialPreset::Mountain,
        Some([0.0, -120.0, 40.0, 30.0]),
        99,
    )
    .expect("from_heightmap spec");
    let out3 = build_land(&spec3, tmp.path()).expect("from_heightmap build");
    assert_eq!(out3.report.interior_cracks, 0, "from_heightmap must have zero cracks");
    assert_eq!(out3.report.star_vertices, 0, "from_heightmap must have zero stars");
    assert!(out3.report.elevation_range[1] > 180.0);
}

/// Regression check: default mountain preset and from_heightmap must NEVER paint periodic
/// horizontal level strata bands across a smooth 24 deg slope (grass/scree/snow).
#[test]
fn mountain_smooth_slope_has_no_level_strata_bands() {
    let tmp = tempfile::tempdir().unwrap();
    // Write a pure smooth 24 deg inclined plane (y rises linearly from 0 to 1200 m over 2700 m) as 16-bit PNG.
    let sz = 64u32;
    let mut raw = vec![0u8; (sz * sz * 2) as usize];
    for py in 0..sz {
        let v = 1.0 - (py as f32 / (sz - 1) as f32);
        let u16v = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let be = u16v.to_be_bytes();
        for px in 0..sz {
            let off = ((py * sz + px) * 2) as usize;
            raw[off] = be[0];
            raw[off + 1] = be[1];
        }
    }
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, sz, sz);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Sixteen);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&raw).unwrap();
    }
    let hm_path = tmp.path().join("ramp16.png");
    std::fs::write(&hm_path, &png_bytes).unwrap();

    // Build with default Mountain material preset (strata_strength must be 0 by default!).
    let spec = LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed: 19,
        size: [2700.0, 2700.0],
        origin: [0.0, 0.0],
        grid: 64,
        detail_grid: None,
        wind_degrees: 0.0,
        focus: vec![FocusZone { at: [0.0, 0.0], radius: 400.0, cell: 20.0 }],
        lod: LodConfig {
            min_cell: 20.0,
            max_cell: 80.0,
            tile_cells: 8,
            ridge_threshold: 4.0,
            max_triangles: 20_000,
            distance_ratio: 0.05,
        },
        rings: vec![RingConfig {
            name: "slope".to_owned(),
            radius: 2000.0,
            texture_size: 128,
            ripple_wavelength: None,
            ripple_strength: None,
        }],
        layers: vec![LayerSpec::Heightmap {
            file: "ramp16.png".to_owned(),
            min_height: 0.0,
            max_height: 1200.0,
            blend: BlendMode::Replace,
            bounds: None,
        }],
        material: MaterialSpec {
            preset: MaterialPreset::Mountain,
            snow_line: None,
            ..MaterialSpec::default()
        },
        scatter: Vec::new(),
    };

    let out = build_land(&spec, tmp.path()).expect("smooth mountain slope build");
    let pic = &out.baked_rings[0].albedo;
    let w = pic.size[0] as usize;
    let h = pic.size[1] as usize;
    // Average luminance of each horizontal row across the interior [16..h-16]:
    // any periodic horizontal strata bands show up as large row-to-row sign-flipping oscillations!
    let mut row_lum = Vec::with_capacity(h);
    for y in 0..h {
        let mut sum = 0.0f32;
        for x in 16..(w - 16) {
            let o = (y * w + x) * 4;
            sum += (0.299 * pic.pixels[o] as f32
                + 0.587 * pic.pixels[o + 1] as f32
                + 0.114 * pic.pixels[o + 2] as f32)
                / 255.0;
        }
        row_lum.push(sum / (w - 32) as f32);
    }
    let mut max_second_diff = 0.0f32;
    let mut sign_flips = 0usize;
    let mut prev_d = 0.0f32;
    for y in 20..(h - 20) {
        let d1 = row_lum[y + 1] - row_lum[y];
        let d2 = (row_lum[y + 1] - 2.0 * row_lum[y] + row_lum[y - 1]).abs();
        max_second_diff = max_second_diff.max(d2);
        if d1.abs() > 0.008 && prev_d.abs() > 0.008 && d1 * prev_d < 0.0 {
            sign_flips += 1;
        }
        if d1.abs() > 0.004 {
            prev_d = d1;
        }
    }
    assert!(
        max_second_diff < 0.025 && sign_flips <= 2,
        "smooth 24 deg mountain slope must not have periodic level bands (max_d2={max_second_diff:.4}, sign_flips={sign_flips})"
    );

    // Also test a STEEP 50 deg alpine rock wall WITH active snow_line:
    // snow on steep rock must follow down-slope couloirs and broken patches, NEVER horizontal contour bands!
    let steep_spec = LandSpec {
        size: [1850.0, 1850.0],
        rings: vec![RingConfig {
            name: "steep_wall".to_owned(),
            radius: 1500.0,
            texture_size: 160,
            ripple_wavelength: None,
            ripple_strength: None,
        }],
        layers: vec![LayerSpec::Heightmap {
            file: "ramp16.png".to_owned(),
            min_height: 0.0,
            max_height: 2200.0,
            blend: BlendMode::Replace,
            bounds: None,
        }],
        material: MaterialSpec {
            preset: MaterialPreset::Mountain,
            snow_line: Some(1050.0),
            ..MaterialSpec::default()
        },
        ..spec
    };
    let steep_out = build_land(&steep_spec, tmp.path()).expect("steep mountain rock wall build");
    let spic = &steep_out.baked_rings[0].albedo;
    let sw = spic.size[0] as usize;
    let sh = spic.size[1] as usize;
    let mut s_row_lum = Vec::with_capacity(sh);
    for y in 0..sh {
        let mut sum = 0.0f32;
        for x in 16..(sw - 16) {
            let o = (y * sw + x) * 4;
            sum += (0.299 * spic.pixels[o] as f32
                + 0.587 * spic.pixels[o + 1] as f32
                + 0.114 * spic.pixels[o + 2] as f32)
                / 255.0;
        }
        s_row_lum.push(sum / (sw - 32) as f32);
    }
    let mut s_max_d2 = 0.0f32;
    let mut s_flips = 0usize;
    let mut s_prev_d = 0.0f32;
    for y in 20..(sh - 20) {
        let d1 = s_row_lum[y + 1] - s_row_lum[y];
        let d2 = (s_row_lum[y + 1] - 2.0 * s_row_lum[y] + s_row_lum[y - 1]).abs();
        s_max_d2 = s_max_d2.max(d2);
        if d1.abs() > 0.008 && s_prev_d.abs() > 0.008 && d1 * s_prev_d < 0.0 {
            s_flips += 1;
        }
        if d1.abs() > 0.004 {
            s_prev_d = d1;
        }
    }
    assert!(
        s_max_d2 < 0.030 && s_flips <= 3,
        "steep 50 deg rock wall with snow must not have periodic level contour bands (max_d2={s_max_d2:.4}, sign_flips={s_flips})"
    );
}

#[test]
fn drawn_ridges_layer_builds_concave_valley_with_river_and_spurs() {
    use rendom_model::land::{RidgeCrest, RidgeRiver};
    let tmp = tempfile::tempdir().unwrap();
    let spec = LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed: 11,
        size: [800.0, 800.0],
        origin: [0.0, 400.0],
        grid: 128,
        detail_grid: None,
        wind_degrees: 0.0,
        focus: vec![FocusZone { at: [0.0, 200.0], radius: 150.0, cell: 4.0 }],
        lod: LodConfig {
            min_cell: 4.0,
            max_cell: 32.0,
            tile_cells: 8,
            ridge_threshold: 1.5,
            max_triangles: 60_000,
            distance_ratio: 0.04,
        },
        rings: vec![RingConfig {
            name: "valley".to_owned(),
            radius: 600.0,
            texture_size: 64,
            ripple_wavelength: None,
            ripple_strength: None,
        }],
        layers: vec![LayerSpec::Ridges {
            crests: vec![
                RidgeCrest {
                    points: vec![[-200.0, 320.0, -80.0], [-100.0, 320.0, -105.0], [-10.0, 320.0, -145.0]],
                    slope_degrees: Some(36.0),
                    concavity: Some(2.2),
                    width: Some(180.0),
                    spur_strength: Some(0.75),
                    sharpness: Some(1.0),
                    skyline_relief: Some(0.22),
                },
                RidgeCrest {
                    points: vec![[30.0, 380.0, -145.0], [140.0, 380.0, -95.0], [240.0, 380.0, -85.0]],
                    slope_degrees: Some(36.0),
                    concavity: Some(2.2),
                    width: Some(180.0),
                    spur_strength: Some(0.75),
                    sharpness: Some(1.0),
                    skyline_relief: Some(0.22),
                },
            ],
            river: Some(RidgeRiver {
                points: vec![[10.0, 120.0], [20.0, 340.0], [50.0, 620.0]],
                height: -145.0,
                width: 32.0,
                far_width: Some(16.0),
                depth: 3.0,
                bank: 28.0,
            }),
            valley_height: -142.5,
            slope_degrees: 36.0,
            concavity: 2.2,
            spur_strength: 0.75,
            spur_spacing: 28.0,
            sharpness: 1.0,
            skyline_relief: 0.22,
            warp: 4.5,
            soften: 0.0,
            blend: BlendMode::Replace,
            seed_offset: 0,
        }],
        material: MaterialSpec {
            preset: MaterialPreset::Mountain,
            snow_line: None,
            ..MaterialSpec::default()
        },
        scatter: Vec::new(),
    };
    let out = build_land(&spec, tmp.path()).expect("drawn ridges build");
    assert_eq!(out.report.interior_cracks, 0, "ridges mesh must have zero cracks");
    assert_eq!(out.report.star_vertices, 0, "ridges mesh must have zero stars");
    // Verify ZERO folded/flipped triangles across the entire snapped terrain mesh!
    let mut flipped = 0usize;
    for &[a, b, c] in &out.mesh.triangles {
        let pa = out.mesh.corners[a as usize].place;
        let pb = out.mesh.corners[b as usize].place;
        let pc = out.mesh.corners[c as usize].place;
        let area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        if area2 <= 0.0 {
            flipped += 1;
        }
    }
    assert_eq!(flipped, 0, "ridges mesh must have zero flipped/folded triangles");
    // Crest control point (-200, 320) stays pinned near drawn height -80 m.
    let z_crest = out.heightfield.height_at(-200.0, 320.0);
    assert!(
        (z_crest - (-80.0)).abs() < 4.0,
        "crest at (-200,320) expected ~-80 m, got {z_crest:.2}"
    );
    // Average elevation across the concave foot (135 m downhill from crest) must sit below the
    // straight gable midpoint (-126.9 m) while staying dry above the river water plane (-145 m).
    let foot_xs = [-225.0f32, -210.0, -195.0, -180.0, -165.0];
    let avg_foot: f32 = foot_xs
        .iter()
        .map(|&x| out.heightfield.height_at(x, 185.0))
        .sum::<f32>()
        / foot_xs.len() as f32;
    assert!(
        avg_foot < -127.0 && avg_foot > -145.0,
        "average concave foot expected between -145 and -127 m, got {avg_foot:.2}"
    );
    // Bold two-faced downhill ribs must carve clear cross-slope relief along the mid-flank.
    let mut rib_min = f32::INFINITY;
    let mut rib_max = f32::NEG_INFINITY;
    for k in 0..25 {
        let x = -220.0 + k as f32 * 3.5;
        let z = out.heightfield.height_at(x, 250.0);
        rib_min = rib_min.min(z);
        rib_max = rib_max.max(z);
    }
    assert!(
        rib_max - rib_min > 3.5,
        "downhill ribs must create distinct relief across the slope, got {:.2} m",
        rib_max - rib_min
    );
    // River centreline (20, 340) must sit below water plane -145 m!
    let z_river = out.heightfield.height_at(20.0, 340.0);
    assert!(
        z_river <= -145.5,
        "river channel at (20,340) expected <= -145.5 m, got {z_river:.2}"
    );
}

#[test]
fn soften_rounds_peaks_and_leaves_the_valley() {
    let build = |soften: &str| {
        let text = format!(
            r#"{{"schema":"rendom.land/1","seed":5,"size":[800,800],"origin":[0,0],"grid":128,
            "layers":[{{"kind":"ridges","crests":[{{"points":[[-250,0,80],[0,0,220],[250,0,80]],"width":260}}],
            "valley_height":10{soften}}}]}}"#
        );
        let spec: LandSpec = serde_json::from_str(&text).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        build_land(&spec, tmp.path()).unwrap().heightfield
    };
    let drawn = build("");
    let same = build(r#","soften":0"#);
    for (x, y) in [(0.0, 0.0), (-120.0, 40.0), (90.0, -75.0), (0.0, 380.0)] {
        assert_eq!(drawn.height_at(x, y), same.height_at(x, y), "0 changes nothing");
    }
    let (little, much) = (build(r#","soften":30"#), build(r#","soften":90"#));
    let peak = |f: &dyn Fn(f32, f32) -> f32| f(0.0, 0.0);
    let (a, b, c) = (
        peak(&|x, y| drawn.height_at(x, y)),
        peak(&|x, y| little.height_at(x, y)),
        peak(&|x, y| much.height_at(x, y)),
    );
    assert!(a > b + 1.0 && b > c + 1.0, "peak {a} then {b} then {c}");
    assert!((drawn.height_at(0.0, 380.0) - much.height_at(0.0, 380.0)).abs() < 0.01, "valley stays");
}
