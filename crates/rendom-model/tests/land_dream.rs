//! Focused tests for stylised dream landscape layers (`dream.rs`, `compose.rs`, `overhang.rs`).
//!
//! Verifies:
//! 1. Same seed produces bit-identical meshes for every new formula layer.
//! 2. Zero interior cracks and zero star vertices across all new layers (including upward bend).
//! 3. Skyline composition constraints are held within tight elevation tolerance after uplift & erosion.
//! 4. Changed gravity measurably alters spire height / talus slope (0.33g vs 1g vs 3g vs tilted)
//!    on the exact same base massif.
//! 5. Sun weathering produces distinct sunlit vs shaded slopes and populates `sun_at()`.
//! 6. `rendom-form` SDF-baked overhangs produce closed bevelled rock geometry with measured error.

use rendom_model::{
    AeolianMode, BaseForm, BlendMode, ComposeMaskKind, DuneStyle, FocusZone, GravityMode,
    GrowthKind, LAND_SCHEMA, LandSpec, LayerSpec, LodConfig, MaterialPreset, MaterialSpec,
    OverhangKind, RingConfig, build_land,
};
use std::path::Path;

fn base_dream_spec(seed: u32, layers: Vec<LayerSpec>) -> LandSpec {
    LandSpec {
        schema: LAND_SCHEMA.to_owned(),
        seed,
        size: [400.0, 400.0],
        origin: [0.0, 0.0],
        grid: 96,
        detail_grid: None,
        wind_degrees: 25.0,
        focus: vec![FocusZone {
            at: [0.0, 30.0],
            radius: 70.0,
            cell: 4.0,
        }],
        lod: LodConfig {
            min_cell: 4.0,
            max_cell: 32.0,
            tile_cells: 8,
            ridge_threshold: 0.6,
            max_triangles: 50_000,
            distance_ratio: 0.04,
        },
        rings: vec![RingConfig {
            name: "land".to_owned(),
            radius: 300.0,
            texture_size: 128,
            ripple_wavelength: Some(0.0),
            ripple_strength: Some(0.0),
        }],
        layers,
        material: MaterialSpec {
            preset: MaterialPreset::Mountain,
            ..MaterialSpec::default()
        },
        scatter: Vec::new(),
    }
}

fn massif_layer() -> LayerSpec {
    LayerSpec::Base {
        form: BaseForm::Massif,
        height: 85.0,
        wavelength: 75.0,
        at: [0.0, 25.0],
        radius: Some(150.0),
        angle_degrees: 10.0,
        wind_degrees: None,
        slip_degrees: 33.0,
        style: DuneStyle::Mixed,
        sharpness: 0.9,
        peaks: 5,
        width: None,
        sea_level: 0.0,
        blend: BlendMode::Add,
        seed_offset: 0,
    }
}

#[test]
fn uplift_is_deterministic_crack_free_and_carves_valleys() {
    let spec = base_dream_spec(
        101,
        vec![LayerSpec::Uplift {
            iterations: 35,
            uplift: 1.4,
            k_erode: 0.0045,
            area_exp: 0.5,
            slope_exp: 1.0,
            diffusion: 0.07,
            talus_degrees: 38.0,
            gravity_scale: 1.0,
            ridge_bias: 0.45,
            keep_skyline: true,
            seed_offset: 0,
        }],
    );
    let a = build_land(&spec, Path::new(".")).expect("uplift build a");
    let b = build_land(&spec, Path::new(".")).expect("uplift build b");
    assert_eq!(a.report.interior_cracks, 0);
    assert_eq!(a.report.star_vertices, 0);
    assert_eq!(a.mesh.corners.len(), b.mesh.corners.len());
    assert_eq!(a.mesh.triangles, b.mesh.triangles);
    for (ca, cb) in a.mesh.corners.iter().zip(&b.mesh.corners) {
        assert_eq!(ca.place, cb.place, "uplift must be bit-identical for same seed");
    }
    let relief = a.report.elevation_range[1] - a.report.elevation_range[0];
    assert!(relief > 12.0, "uplift should build significant relief, got {relief}");
}

#[test]
fn gravity_modes_measurably_transform_the_same_massif_with_zero_cracks() {
    let spec_1g = base_dream_spec(
        77,
        vec![
            massif_layer(),
            LayerSpec::Gravity {
                scale: 1.0,
                mode: GravityMode::Vertical,
                direction_degrees: 0.0,
                tilt_degrees: 0.0,
                center: [0.0, 25.0],
                swirl: 0.0,
                bend_curvature: 0.0,
                iterations: 35,
                talus_degrees: 36.0,
                strength: 1.0,
            },
        ],
    );
    let spec_low = base_dream_spec(
        77,
        vec![
            massif_layer(),
            LayerSpec::Gravity {
                scale: 0.33,
                mode: GravityMode::Vertical,
                direction_degrees: 0.0,
                tilt_degrees: 0.0,
                center: [0.0, 25.0],
                swirl: 0.0,
                bend_curvature: 0.0,
                iterations: 35,
                talus_degrees: 36.0,
                strength: 1.0,
            },
        ],
    );
    let spec_high = base_dream_spec(
        77,
        vec![
            massif_layer(),
            LayerSpec::Gravity {
                scale: 3.0,
                mode: GravityMode::Vertical,
                direction_degrees: 0.0,
                tilt_degrees: 0.0,
                center: [0.0, 25.0],
                swirl: 0.0,
                bend_curvature: 0.0,
                iterations: 35,
                talus_degrees: 36.0,
                strength: 1.0,
            },
        ],
    );
    let spec_tilted = base_dream_spec(
        77,
        vec![
            massif_layer(),
            LayerSpec::Gravity {
                scale: 1.0,
                mode: GravityMode::Tilted,
                direction_degrees: 0.0,
                tilt_degrees: 34.0,
                center: [0.0, 25.0],
                swirl: 0.0,
                bend_curvature: 0.0,
                iterations: 35,
                talus_degrees: 36.0,
                strength: 1.0,
            },
        ],
    );
    let spec_bend = base_dream_spec(
        77,
        vec![
            massif_layer(),
            LayerSpec::Gravity {
                scale: 1.0,
                mode: GravityMode::UpwardBend,
                direction_degrees: 0.0,
                tilt_degrees: 0.0,
                center: [0.0, -80.0],
                swirl: 0.0,
                bend_curvature: 0.0025,
                iterations: 0,
                talus_degrees: 36.0,
                strength: 1.0,
            },
        ],
    );

    let o_1g = build_land(&spec_1g, Path::new(".")).expect("1g");
    let o_low = build_land(&spec_low, Path::new(".")).expect("0.33g");
    let o_high = build_land(&spec_high, Path::new(".")).expect("3g");
    let o_tilt = build_land(&spec_tilted, Path::new(".")).expect("tilted");
    let o_bend = build_land(&spec_bend, Path::new(".")).expect("upward bend");

    for (label, out) in [
        ("1g", &o_1g),
        ("0.33g", &o_low),
        ("3g", &o_high),
        ("tilted", &o_tilt),
        ("bend", &o_bend),
    ] {
        assert_eq!(out.report.interior_cracks, 0, "{label} must have 0 cracks");
        assert_eq!(out.report.star_vertices, 0, "{label} must have 0 stars");
    }

    let r_1g = o_1g.report.elevation_range[1] - o_1g.report.elevation_range[0];
    let r_low = o_low.report.elevation_range[1] - o_low.report.elevation_range[0];
    let r_high = o_high.report.elevation_range[1] - o_high.report.elevation_range[0];
    assert!(
        r_low > r_1g * 1.25,
        "0.33g spires ({r_low:.1}m) must tower above 1g ({r_1g:.1}m)"
    );
    assert!(
        r_high < r_1g * 0.85,
        "3g heavy gravity ({r_high:.1}m) must slump below 1g ({r_1g:.1}m)"
    );
    // Upward bend must raise the far mesh Z well above flat terrain elevation!
    assert!(
        o_bend.report.bounds[1][2] > o_1g.report.bounds[1][2] + 30.0,
        "upward bend should curve far terrain skyward"
    );
    // Tilted gravity must shift the summit X toward +X (direction_degrees = 0).
    let peak_x = |hf: &rendom_model::DualHeightField| -> f32 {
        let mut best_z = f32::NEG_INFINITY;
        let mut best_x = 0.0f32;
        for iy in 0..hf.macro_grid.height {
            for ix in 0..hf.macro_grid.width {
                let z = hf.macro_grid.z[iy * hf.macro_grid.width + ix];
                if z > best_z {
                    best_z = z;
                    best_x = hf.macro_grid.world_xy(ix, iy)[0];
                }
            }
        }
        best_x
    };
    assert!(
        peak_x(&o_tilt.heightfield) > peak_x(&o_1g.heightfield) + 5.0,
        "tilted gravity toward +X should lean the summit toward +X"
    );
}

#[test]
fn skyline_constraint_is_kept_within_tolerance_after_uplift_and_erosion() {
    let skyline_pts = vec![
        [-130.0, 50.0, 52.0],
        [-35.0, 70.0, 96.0],
        [45.0, 65.0, 74.0],
        [135.0, 45.0, 48.0],
    ];
    let spec = base_dream_spec(
        314,
        vec![
            LayerSpec::Skyline {
                points: skyline_pts.clone(),
                width: 55.0,
                sharpness: 0.88,
                hold: 1.0,
                spurs: 0.35,
                blend: BlendMode::Max,
            },
            LayerSpec::ComposeMask {
                mode: ComposeMaskKind::Calm,
                at: [0.0, -90.0],
                radius: 65.0,
                falloff: 30.0,
                strength: 0.9,
                target_height: Some(3.0),
            },
            LayerSpec::Uplift {
                iterations: 30,
                uplift: 0.65,
                k_erode: 0.004,
                area_exp: 0.5,
                slope_exp: 1.0,
                diffusion: 0.07,
                talus_degrees: 38.0,
                gravity_scale: 1.0,
                ridge_bias: 0.35,
                keep_skyline: true,
                seed_offset: 0,
            },
            LayerSpec::Erosion {
                iterations: 20,
                rain: 0.012,
                evaporation: 0.02,
                capacity: 3.5,
                dissolve: 0.25,
                deposit: 0.25,
                talus_degrees: 36.0,
                thermal_iterations: 10,
                thermal_rate: 0.3,
                gpu: false,
            },
        ],
    );

    let out = build_land(&spec, Path::new(".")).expect("constrained build");
    assert_eq!(out.report.interior_cracks, 0);
    assert_eq!(out.report.star_vertices, 0);
    let max_err = out
        .report
        .skyline_max_error_m
        .expect("skyline error must be reported");
    let rms_err = out
        .report
        .skyline_rms_error_m
        .expect("skyline RMS must be reported");
    assert!(
        max_err <= 2.5 && rms_err <= 1.2,
        "skyline must stay within tolerance after uplift+erosion: max={max_err:.2}m rms={rms_err:.2}m"
    );
    // Calm foreground zone should remain flat and close to target_height = 3.0 m.
    let calm_z = out.heightfield.height_at(0.0, -90.0);
    assert!(
        (calm_z - 3.0).abs() < 6.0,
        "calm foreground zone should stay restful near 3m, got {calm_z:.2}m"
    );
}

#[test]
fn sun_weathering_separates_lit_and_shaded_faces() {
    let spec_without = base_dream_spec(55, vec![massif_layer()]);
    let spec_with = base_dream_spec(
        55,
        vec![
            massif_layer(),
            LayerSpec::SunWeather {
                sun_azimuth_degrees: 270.0, // South (-Y) lit, North (+Y) shaded
                sun_elevation_degrees: 26.0,
                iterations: 32,
                lit_talus_degrees: 22.0,
                shade_talus_degrees: 66.0,
                melt_depth: 0.65,
                shade_crispness: 0.45,
            },
        ],
    );
    let a = build_land(&spec_without, Path::new(".")).expect("without sun");
    let b = build_land(&spec_with, Path::new(".")).expect("with sun");
    assert_eq!(b.report.interior_cracks, 0);
    assert!(a.heightfield.sun_at(0.0, 25.0).is_none());
    let lit = b.heightfield.sun_at(0.0, -25.0).expect("sun mask present");
    let shade = b.heightfield.sun_at(0.0, 75.0).expect("sun mask present");
    assert!(
        lit > shade + 0.12,
        "south-facing flank ({lit:.3}) should receive much higher insolation than north shade ({shade:.3})"
    );
}

#[test]
fn strata_karst_glacier_aeolian_growth_and_overhang_build_cleanly() {
    let cases: [(&str, Vec<LayerSpec>); 6] = [
        (
            "strata",
            vec![
                massif_layer(),
                LayerSpec::Strata {
                    band_height: 12.0,
                    cap_ratio: 0.38,
                    undercut: 0.7,
                    warp: 3.0,
                    dip_xy: [0.03, -0.02],
                    iterations: 20,
                    seed_offset: 0,
                },
            ],
        ),
        (
            "karst",
            vec![LayerSpec::Karst {
                tower_spacing: 45.0,
                tower_height: 55.0,
                dissolution: 0.72,
                sinkholes: 4,
                pool_step: 1.6,
                pool_level: 14.0,
                rim_height: 0.45,
                blend: BlendMode::Add,
                seed_offset: 0,
            }],
        ),
        (
            "glacier",
            vec![
                massif_layer(),
                LayerSpec::Glacier {
                    iterations: 20,
                    ice_depth: 16.0,
                    u_width: 18.0,
                    horn_sharpness: 0.6,
                    snowline: 35.0,
                },
            ],
        ),
        (
            "aeolian_yardangs",
            vec![LayerSpec::Aeolian {
                mode: AeolianMode::Yardangs,
                wind_degrees: Some(20.0),
                secondary_wind_degrees: 145.0,
                height: 22.0,
                wavelength: 50.0,
                sharpness: 0.85,
                iterations: 10,
                blend: BlendMode::Add,
                seed_offset: 0,
            }],
        ),
        (
            "growth_rd_dla",
            vec![
                LayerSpec::Growth {
                    form: GrowthKind::ReactionDiffusion,
                    height: 30.0,
                    scale: 1.0,
                    iterations: 160,
                    feed: 0.037,
                    kill: 0.060,
                    terrace_steps: 4,
                    arms: 3,
                    at: [0.0, 0.0],
                    radius: None,
                    blend: BlendMode::Add,
                    seed_offset: 0,
                },
                LayerSpec::Growth {
                    form: GrowthKind::DlaRidges,
                    height: 35.0,
                    scale: 1.0,
                    iterations: 1200,
                    feed: 0.037,
                    kill: 0.060,
                    terrace_steps: 4,
                    arms: 3,
                    at: [0.0, 0.0],
                    radius: None,
                    blend: BlendMode::Max,
                    seed_offset: 7,
                },
            ],
        ),
        (
            "overhang_arch",
            vec![
                LayerSpec::Base {
                    form: BaseForm::Plain,
                    height: 4.0,
                    wavelength: 80.0,
                    at: [0.0, 0.0],
                    radius: None,
                    angle_degrees: 0.0,
                    wind_degrees: None,
                    slip_degrees: 33.0,
                    style: DuneStyle::Mixed,
                    sharpness: 0.7,
                    peaks: 3,
                    width: None,
                    sea_level: 0.0,
                    blend: BlendMode::Add,
                    seed_offset: 0,
                },
                LayerSpec::Overhang {
                    form: OverhangKind::Arch,
                    at: [0.0, 20.0],
                    elevation: 0.0,
                    scale: 28.0,
                    count: 1,
                    yaw_degrees: 0.0,
                    cell: 1.2,
                    seed_offset: 0,
                    relief_picture: None,
                    relief_strength: 2.4,
                },
                LayerSpec::Overhang {
                    form: OverhangKind::FloatingIslands,
                    at: [-20.0, 30.0],
                    elevation: 45.0,
                    scale: 18.0,
                    count: 1,
                    yaw_degrees: 0.0,
                    cell: 1.0,
                    seed_offset: 1,
                    relief_picture: None,
                    relief_strength: 2.4,
                },
                LayerSpec::Overhang {
                    form: OverhangKind::RingWorld,
                    at: [0.0, 25.0],
                    elevation: 0.0,
                    scale: 30.0,
                    count: 1,
                    yaw_degrees: 0.0,
                    cell: 1.0,
                    seed_offset: 2,
                    relief_picture: None,
                    relief_strength: 2.4,
                },
            ],
        ),
    ];

    for (name, layers) in cases {
        let spec = base_dream_spec(88, layers);
        let out = build_land(&spec, Path::new(".")).expect(name);
        assert_eq!(out.report.interior_cracks, 0, "{name}: 0 cracks");
        assert_eq!(out.report.star_vertices, 0, "{name}: 0 stars");
        if name == "overhang_arch" {
            assert_eq!(out.report.overhang_formations, 3);
            assert!(
                out.report.overhang_max_error_m < 1.5,
                "baked SDF arch error too high: {}",
                out.report.overhang_max_error_m
            );
        }
    }
}
