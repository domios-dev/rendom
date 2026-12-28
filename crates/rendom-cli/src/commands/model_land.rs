//! `rendom model land`: procedural landscape mesh, maps, masks, and scatter generator.
//!
//! Runs GPU-accelerated Mei-Decaudin-Hu (2007) shallow-water hydraulic + thermal erosion
//! and user Slang height functions on Vulkan compute via `rendom-gpu` / `rendom-shader` /
//! `rendom-graph` (with automatic CPU fallback for erosion when `--no-gpu` is set).

use super::draw::open_gpu;
use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure};
use rendom_gpu::Device;
use rendom_graph::{Graph as Passes, Runner};
use rendom_model::{
    AeolianMode, BaseForm, BlendMode, ComposeMaskKind, CpuOnlyHooks, DuneStyle, ErosionParams,
    FocusZone, GravityMode, GrowthKind, LAND_SCHEMA, LandGpuHooks, LandSpec, LayerSpec, LodConfig,
    MaterialPreset, MaterialSpec, OverhangKind, build_land_with_hooks, export_maps_dir,
    read_land_spec, write,
};
use rendom_scene::table_bin::write_rtab_file;
use rendom_scene::{TABLE_BIN_SCHEMA, TableFile, TableMaker};
use rendom_shader::{Compiler, ShaderSource};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The *.land.json specification or heightmap input is invalid.",
    },
    ErrorDoc {
        code: "model.function",
        failure: Failure::Engine,
        when: "A Slang height function or GPU erosion shader could not be compiled or run.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB, map, or scatter table could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A map or heightmap PNG could not be read or encoded.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "land"],
    topic: "land",
    summary: "Build a crack-free adaptive landscape GLB, maps, masks and scatter tables from a *.land.json file or directly from an elevation picture.",
    usage: "rendom model land [SPEC.land.json] [--from-heightmap PNG] [--layers LIST] [--gravity SPEC] [--skyline PTS] [--leading-line PTS] [--focus SPEC] [--sun AZ,EL] [--size W,H] [--relief M] [--min-height M] [--camera X,Y] [--target X,Y] [--preset NAME] [--flatten X,Y,W,D] --out OUT.glb [--maps DIR] [--scatter DIR] [--mask-size N] [--seed N] [--no-gpu]",
    args: &[
        Arg {
            name: "<spec>",
            value: "",
            required: false,
            unit: "path",
            default: "none (required unless --from-heightmap or --layers is set)",
            about: "JSON landscape specification (*.land.json, schema rendom.land/1).",
        },
        Arg {
            name: "--from-heightmap",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Build directly from a 16-bit or 8-bit elevation PNG (e.g. public-domain USGS 3DEP DEM) without writing a JSON spec.",
        },
        Arg {
            name: "--layers",
            value: "LIST",
            required: false,
            unit: "names",
            default: "none",
            about: "Comma-separated named layers to build or append: uplift, massif, ridge, dunes, canyon, gravity, sun_weather, strata, karst, glacier, yardangs, star_dunes, stone_waves, dla, rd, spiral, crystals, basalt, arch, hoodoo, floating_islands, ring_world, erosion, rock_cliff, calm.",
        },
        Arg {
            name: "--gravity",
            value: "SPEC",
            required: false,
            unit: "g|mode",
            default: "none",
            about: "Changed gravity: scale like 0.33 or 3.0, or tilted:TILT[:AZ], radial_in[:SWIRL], radial_out[:SWIRL], bend:CURVATURE (1/m).",
        },
        Arg {
            name: "--skyline",
            value: "PTS",
            required: false,
            unit: "x,y,z;...",
            default: "none",
            about: "Semicolon-separated 3D ridge/skyline control points x,y,z in metres kept by subsequent uplift and erosion.",
        },
        Arg {
            name: "--leading-line",
            value: "PTS",
            required: false,
            unit: "x,y[,z];...",
            default: "none",
            about: "Semicolon-separated valley/path polyline guiding the eye from foreground toward focus (matches `rendom compose from`).",
        },
        Arg {
            name: "--focus",
            value: "SPEC",
            required: false,
            unit: "x,y[,r[,cell]]",
            default: "none",
            about: "Semicolon-separated focus zones x,y[,radius[,cell]] concentrating mesh density and detail.",
        },
        Arg {
            name: "--sun",
            value: "AZ,EL",
            required: false,
            unit: "degrees",
            default: "none",
            about: "Append directional sun/insolation weathering with sun azimuth and elevation in degrees (e.g. 165,28).",
        },
        Arg {
            name: "--size",
            value: "W,H",
            required: false,
            unit: "metres",
            default: "10000,10000",
            about: "World width and depth in metres for --from-heightmap (e.g. 26000,26000).",
        },
        Arg {
            name: "--relief",
            value: "M",
            required: false,
            unit: "metres",
            default: "2000",
            about: "Elevation span from black to white in metres for --from-heightmap.",
        },
        Arg {
            name: "--min-height",
            value: "M",
            required: false,
            unit: "metres",
            default: "0",
            about: "Minimum elevation in metres for --from-heightmap.",
        },
        Arg {
            name: "--camera",
            value: "X,Y",
            required: false,
            unit: "metres",
            default: "0,0",
            about: "Near focus / camera ground coordinate for --from-heightmap.",
        },
        Arg {
            name: "--target",
            value: "X,Y",
            required: false,
            unit: "metres",
            default: "none",
            about: "Optional distant peak or face focus coordinate for --from-heightmap.",
        },
        Arg {
            name: "--preset",
            value: "NAME",
            required: false,
            unit: "name",
            default: "mountain",
            about: "Material & cliff preset: mountain, dunes, canyon, coast, basalt, meadow, karst, coral.",
        },
        Arg {
            name: "--flatten",
            value: "X,Y,W,D",
            required: false,
            unit: "metres",
            default: "none",
            about: "Optional level courtyard pad at X,Y of size W x D metres for --from-heightmap.",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Output GLB path.",
        },
        Arg {
            name: "--maps",
            value: "DIR",
            required: false,
            unit: "path",
            default: "none",
            about: "Write standalone height16.png, mask_{slope,height,wetness,wind}.png, masks_rgba.png, and per-ring normal/AO/albedo PNGs.",
        },
        Arg {
            name: "--scatter",
            value: "DIR",
            required: false,
            unit: "path",
            default: "none",
            about: "Write binary *.rtab copy tables for every scatter layer defined in the spec.",
        },
        Arg {
            name: "--mask-size",
            value: "N",
            required: false,
            unit: "pixels",
            default: "1024",
            about: "Square resolution for standalone mask and 16-bit heightmap PNGs under --maps.",
        },
        Arg {
            name: "--seed",
            value: "N",
            required: false,
            unit: "integer",
            default: "spec.seed",
            about: "Override the landscape random seed.",
        },
        Arg {
            name: "--no-gpu",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Run erosion on CPU without opening the graphics card (slang layers still require GPU).",
        },
    ],
    example: Example {
        command: "rendom model land valley.land.json --out valley.glb --maps maps --no-gpu",
        needs_gpu: false,
        expect: "data.file, triangles, tiles, lod_depths, interior_cracks=0, star_vertices=0, and elevation_range",
    },
    errors: ERRORS,
    next: "rendom scene mesh add terrain OUT.glb --by NAME",
    needs_gpu: false,
    run: Action::Json(run_land),
}];

fn run_land(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), exec_land(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn parse_pair(words: &Words, flag: &str, text: &str) -> Result<[f32; 2], Error> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 2 {
        return Err(words.wrong(format!("{flag} expects X,Y, got {text}")));
    }
    let a: f32 = parts[0]
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("{flag} first number invalid: {text}")))?;
    let b: f32 = parts[1]
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("{flag} second number invalid: {text}")))?;
    Ok([a, b])
}

fn parse_quad(words: &Words, flag: &str, text: &str) -> Result<[f32; 4], Error> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 4 {
        return Err(words.wrong(format!("{flag} expects X,Y,W,D, got {text}")));
    }
    let mut out = [0.0f32; 4];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("{flag} invalid number in {text}")))?;
    }
    Ok(out)
}

fn parse_preset(words: &Words, name: &str) -> Result<MaterialPreset, Error> {
    match name {
        "mountain" => Ok(MaterialPreset::Mountain),
        "dunes" => Ok(MaterialPreset::Dunes),
        "canyon" => Ok(MaterialPreset::Canyon),
        "coast" => Ok(MaterialPreset::Coast),
        "basalt" => Ok(MaterialPreset::Basalt),
        "meadow" => Ok(MaterialPreset::Meadow),
        "karst" => Ok(MaterialPreset::Karst),
        "coral" => Ok(MaterialPreset::Coral),
        other => Err(words.wrong(format!(
            "--preset {other} unknown; use mountain, dunes, canyon, coast, basalt, meadow, karst or coral"
        ))),
    }
}

fn parse_skyline(words: &Words, text: &str) -> Result<Vec<[f32; 3]>, Error> {
    let mut pts = Vec::new();
    for seg in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = seg.split(',').collect();
        if parts.len() != 3 {
            return Err(words.wrong(format!(
                "--skyline expects x,y,z points separated by ';', got {seg}"
            )));
        }
        let x: f32 = parts[0]
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("--skyline invalid x in {seg}")))?;
        let y: f32 = parts[1]
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("--skyline invalid y in {seg}")))?;
        let z: f32 = parts[2]
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("--skyline invalid z in {seg}")))?;
        pts.push([x, y, z]);
    }
    if pts.len() < 2 {
        return Err(words.wrong("--skyline requires at least 2 x,y,z points"));
    }
    Ok(pts)
}

fn parse_focus_list(words: &Words, text: &str) -> Result<Vec<FocusZone>, Error> {
    let mut zones = Vec::new();
    for seg in text.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = seg.split(',').collect();
        if !(2..=4).contains(&parts.len()) {
            return Err(words.wrong(format!(
                "--focus expects x,y[,radius[,cell]] separated by ';', got {seg}"
            )));
        }
        let x: f32 = parts[0]
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("--focus invalid x in {seg}")))?;
        let y: f32 = parts[1]
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("--focus invalid y in {seg}")))?;
        let radius: f32 = if parts.len() >= 3 {
            parts[2]
                .trim()
                .parse()
                .map_err(|_| words.wrong(format!("--focus invalid radius in {seg}")))?
        } else {
            80.0
        };
        let cell: f32 = if parts.len() >= 4 {
            parts[3]
                .trim()
                .parse()
                .map_err(|_| words.wrong(format!("--focus invalid cell in {seg}")))?
        } else {
            1.5
        };
        zones.push(FocusZone {
            at: [x, y],
            radius,
            cell,
        });
    }
    Ok(zones)
}

fn parse_gravity(words: &Words, text: &str, focus: [f32; 2]) -> Result<LayerSpec, Error> {
    let s = text.trim();
    if let Ok(scale) = s.parse::<f32>() {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(words.wrong("--gravity scale must be > 0"));
        }
        return Ok(LayerSpec::Gravity {
            scale,
            mode: GravityMode::Vertical,
            direction_degrees: 0.0,
            tilt_degrees: 0.0,
            center: focus,
            swirl: 0.0,
            bend_curvature: 0.0,
            iterations: 42,
            talus_degrees: 36.0,
            strength: 1.0,
        });
    }
    let parts: Vec<&str> = s.split(':').collect();
    match parts[0] {
        "tilted" | "sideways" => {
            let tilt: f32 = parts
                .get(1)
                .map(|v| v.parse())
                .transpose()
                .map_err(|_| words.wrong(format!("--gravity invalid tilt in {text}")))?
                .unwrap_or(32.0);
            let az: f32 = parts
                .get(2)
                .map(|v| v.parse())
                .transpose()
                .map_err(|_| words.wrong(format!("--gravity invalid azimuth in {text}")))?
                .unwrap_or(15.0);
            Ok(LayerSpec::Gravity {
                scale: 1.0,
                mode: GravityMode::Tilted,
                direction_degrees: az,
                tilt_degrees: tilt,
                center: focus,
                swirl: 0.0,
                bend_curvature: 0.0,
                iterations: 45,
                talus_degrees: 38.0,
                strength: 1.0,
            })
        }
        "radial" | "radial_in" | "radial_out" => {
            let mode = if parts[0] == "radial_out" {
                GravityMode::RadialOut
            } else {
                GravityMode::RadialIn
            };
            let swirl: f32 = parts
                .get(1)
                .map(|v| v.parse())
                .transpose()
                .map_err(|_| words.wrong(format!("--gravity invalid swirl in {text}")))?
                .unwrap_or(0.55);
            Ok(LayerSpec::Gravity {
                scale: 0.85,
                mode,
                direction_degrees: 0.0,
                tilt_degrees: 28.0,
                center: focus,
                swirl,
                bend_curvature: 0.0,
                iterations: 40,
                talus_degrees: 38.0,
                strength: 1.0,
            })
        }
        "bend" | "upward_bend" => {
            let curv: f32 = parts
                .get(1)
                .map(|v| v.parse())
                .transpose()
                .map_err(|_| words.wrong(format!("--gravity invalid curvature in {text}")))?
                .unwrap_or(0.0022);
            Ok(LayerSpec::Gravity {
                scale: 1.0,
                mode: GravityMode::UpwardBend,
                direction_degrees: 0.0,
                tilt_degrees: 0.0,
                center: focus,
                swirl: 0.0,
                bend_curvature: curv,
                iterations: 0,
                talus_degrees: 36.0,
                strength: 1.0,
            })
        }
        _ => Err(words.wrong(format!(
            "--gravity {text} unknown; use a positive scale (0.33, 3.0) or tilted:DEG[:AZ], radial_in[:SWIRL], radial_out[:SWIRL], bend:CURV"
        ))),
    }
}

fn parse_named_layers(
    words: &Words,
    list: &str,
    size: [f32; 2],
    relief: f32,
    focus: [f32; 2],
) -> Result<Vec<LayerSpec>, Error> {
    let span = size[0].max(size[1]);
    let mut out = Vec::new();
    for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let layer = match name {
            "uplift" => LayerSpec::Uplift {
                iterations: 55,
                uplift: (relief / 85.0).clamp(0.35, 6.0),
                k_erode: 0.0045,
                area_exp: 0.5,
                slope_exp: 1.0,
                diffusion: 0.07,
                talus_degrees: 38.0,
                gravity_scale: 1.0,
                ridge_bias: 0.45,
                keep_skyline: true,
                seed_offset: 0,
            },
            "massif" => LayerSpec::Base {
                form: BaseForm::Massif,
                height: relief,
                wavelength: span * 0.22,
                at: focus,
                radius: Some(span * 0.42),
                angle_degrees: 12.0,
                wind_degrees: None,
                slip_degrees: 33.0,
                style: DuneStyle::Mixed,
                sharpness: 0.85,
                peaks: 5,
                width: None,
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "ridge" => LayerSpec::Base {
                form: BaseForm::Ridge,
                height: relief,
                wavelength: span * 0.24,
                at: focus,
                radius: Some(span * 0.45),
                angle_degrees: 10.0,
                wind_degrees: None,
                slip_degrees: 33.0,
                style: DuneStyle::Mixed,
                sharpness: 0.9,
                peaks: 4,
                width: Some(span * 0.22),
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "dunes" => LayerSpec::Base {
                form: BaseForm::Dunes,
                height: relief * 0.35,
                wavelength: span * 0.16,
                at: [0.0, 0.0],
                radius: None,
                angle_degrees: 0.0,
                wind_degrees: None,
                slip_degrees: 33.0,
                style: DuneStyle::Mixed,
                sharpness: 0.9,
                peaks: 5,
                width: None,
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "canyon" => LayerSpec::Base {
                form: BaseForm::Canyon,
                height: relief * 0.65,
                wavelength: span * 0.22,
                at: focus,
                radius: None,
                angle_degrees: 0.0,
                wind_degrees: None,
                slip_degrees: 33.0,
                style: DuneStyle::Mixed,
                sharpness: 0.85,
                peaks: 5,
                width: Some(span * 0.14),
                sea_level: 0.0,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "sun_weather" | "sun" => LayerSpec::SunWeather {
                sun_azimuth_degrees: 165.0,
                sun_elevation_degrees: 28.0,
                iterations: 35,
                lit_talus_degrees: 24.0,
                shade_talus_degrees: 64.0,
                melt_depth: 0.55,
                shade_crispness: 0.40,
            },
            "strata" => LayerSpec::Strata {
                band_height: (relief * 0.14).clamp(4.0, 28.0),
                cap_ratio: 0.35,
                undercut: 0.65,
                warp: (relief * 0.04).clamp(1.5, 10.0),
                dip_xy: [0.035, -0.018],
                iterations: 24,
                seed_offset: 0,
            },
            "karst" => LayerSpec::Karst {
                tower_spacing: (span * 0.085).clamp(24.0, 120.0),
                tower_height: relief * 0.72,
                dissolution: 0.72,
                sinkholes: 5,
                pool_step: 1.6,
                pool_level: (relief * 0.18).clamp(8.0, 32.0),
                rim_height: 0.45,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "glacier" => LayerSpec::Glacier {
                iterations: 28,
                ice_depth: (relief * 0.22).clamp(8.0, 60.0),
                u_width: (span * 0.045).clamp(12.0, 90.0),
                horn_sharpness: 0.65,
                snowline: relief * 0.42,
            },
            "yardangs" | "aeolian" => LayerSpec::Aeolian {
                mode: AeolianMode::Yardangs,
                wind_degrees: None,
                secondary_wind_degrees: 145.0,
                height: relief * 0.38,
                wavelength: (span * 0.11).clamp(25.0, 140.0),
                sharpness: 0.85,
                iterations: 12,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "star_dunes" => LayerSpec::Aeolian {
                mode: AeolianMode::StarDunes,
                wind_degrees: None,
                secondary_wind_degrees: 140.0,
                height: relief * 0.42,
                wavelength: (span * 0.16).clamp(35.0, 180.0),
                sharpness: 0.9,
                iterations: 18,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "stone_waves" => LayerSpec::Aeolian {
                mode: AeolianMode::StoneWaves,
                wind_degrees: None,
                secondary_wind_degrees: 145.0,
                height: relief * 0.36,
                wavelength: (span * 0.14).clamp(30.0, 160.0),
                sharpness: 0.88,
                iterations: 8,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "dla" => LayerSpec::Growth {
                form: GrowthKind::DlaRidges,
                height: relief * 0.75,
                scale: 1.0,
                iterations: 3600,
                feed: 0.037,
                kill: 0.060,
                terrace_steps: 5,
                arms: 3,
                at: focus,
                radius: None,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "rd" | "reaction_diffusion" => LayerSpec::Growth {
                form: GrowthKind::ReactionDiffusion,
                height: relief * 0.45,
                scale: 1.0,
                iterations: 320,
                feed: 0.037,
                kill: 0.060,
                terrace_steps: 5,
                arms: 3,
                at: focus,
                radius: None,
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "spiral" => LayerSpec::Growth {
                form: GrowthKind::Spiral,
                height: relief * 0.65,
                scale: 1.0,
                iterations: 0,
                feed: 0.037,
                kill: 0.060,
                terrace_steps: 5,
                arms: 3,
                at: focus,
                radius: Some(span * 0.44),
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "crystals" => LayerSpec::Growth {
                form: GrowthKind::Crystals,
                height: relief * 0.72,
                scale: 1.0,
                iterations: 0,
                feed: 0.037,
                kill: 0.060,
                terrace_steps: 5,
                arms: 5,
                at: focus,
                radius: Some(span * 0.40),
                blend: BlendMode::Add,
                seed_offset: 0,
            },
            "basalt" => LayerSpec::Basalt {
                cell_size: 2.2,
                height: (relief * 0.25).clamp(12.0, 45.0),
                step: 1.8,
                bevel: 0.14,
                at: focus,
                radius: (span * 0.18).clamp(35.0, 120.0),
                falloff: 20.0,
                add_columns: true,
            },
            "arch" => LayerSpec::Overhang {
                form: OverhangKind::Arch,
                at: focus,
                elevation: 0.0,
                scale: (span * 0.11).clamp(18.0, 80.0),
                count: 1,
                yaw_degrees: 0.0,
                cell: 0.8,
                seed_offset: 0,
                relief_picture: None,
                relief_strength: 2.4,
            },
            "hoodoo" => LayerSpec::Overhang {
                form: OverhangKind::Hoodoo,
                at: focus,
                elevation: 0.0,
                scale: (span * 0.06).clamp(12.0, 45.0),
                count: 5,
                yaw_degrees: 0.0,
                cell: 0.65,
                seed_offset: 0,
                relief_picture: None,
                relief_strength: 2.4,
            },
            "floating_islands" => LayerSpec::Overhang {
                form: OverhangKind::FloatingIslands,
                at: focus,
                elevation: (relief * 0.55).clamp(24.0, 140.0),
                scale: (span * 0.10).clamp(18.0, 75.0),
                count: 6,
                yaw_degrees: 0.0,
                cell: 0.85,
                seed_offset: 0,
                relief_picture: None,
                relief_strength: 2.4,
            },
            "ring_world" => LayerSpec::Overhang {
                form: OverhangKind::RingWorld,
                at: focus,
                elevation: (relief * 0.45).clamp(20.0, 120.0),
                scale: (span * 0.085).clamp(16.0, 65.0),
                count: 7,
                yaw_degrees: 0.0,
                cell: 0.85,
                seed_offset: 0,
                relief_picture: None,
                relief_strength: 2.4,
            },
            "erosion" => LayerSpec::Erosion {
                iterations: 80,
                rain: 0.012,
                evaporation: 0.018,
                capacity: 4.0,
                dissolve: 0.30,
                deposit: 0.30,
                talus_degrees: 36.0,
                thermal_iterations: 20,
                thermal_rate: 0.35,
                gpu: true,
            },
            "rock_cliff" => LayerSpec::RockCliff {
                min_slope_degrees: 38.0,
                amplitude: (relief * 0.035).clamp(2.5, 22.0),
                strata_scale: (relief * 0.09).clamp(6.0, 32.0),
                crack_scale: (relief * 0.12).clamp(8.0, 42.0),
                min_height: None,
                seed_offset: 0,
                fracture_joints: false,
            },
            "calm" => LayerSpec::ComposeMask {
                mode: ComposeMaskKind::Calm,
                at: [focus[0], focus[1] - span * 0.25],
                radius: span * 0.18,
                falloff: span * 0.10,
                strength: 0.88,
                target_height: Some(2.0),
            },
            other => {
                return Err(words.wrong(format!(
                    "--layers unknown layer \"{other}\"; use uplift, massif, ridge, dunes, canyon, sun_weather, strata, karst, glacier, yardangs, star_dunes, stone_waves, dla, rd, spiral, crystals, basalt, arch, hoodoo, floating_islands, ring_world, erosion, rock_cliff, or calm"
                )));
            }
        };
        out.push(layer);
    }
    Ok(out)
}

fn exec_land(words: &Words) -> Answer {
    let out_arg = words
        .get("--out")
        .ok_or_else(|| words.wrong("--out PATH is required"))?;
    let out_path = Path::new(out_arg);

    let (mut spec, base_dir_buf) = if let Some(hm_arg) = words.get("--from-heightmap") {
        if !words.plain.is_empty() {
            return Err(words.wrong("pass either SPEC.land.json or --from-heightmap PNG, not both"));
        }
        let size = match words.get("--size") {
            Some(s) => parse_pair(words, "--size", s)?,
            None => [10_000.0, 10_000.0],
        };
        let relief = words.number::<f32>("--relief")?.unwrap_or(2000.0);
        let min_height = words.number::<f32>("--min-height")?.unwrap_or(0.0);
        let camera = match words.get("--camera") {
            Some(s) => parse_pair(words, "--camera", s)?,
            None => [0.0, 0.0],
        };
        let target = match words.get("--target") {
            Some(s) => Some(parse_pair(words, "--target", s)?),
            None => None,
        };
        let preset = match words.get("--preset") {
            Some(s) => parse_preset(words, s)?,
            None => MaterialPreset::Mountain,
        };
        let flatten = match words.get("--flatten") {
            Some(s) => Some(parse_quad(words, "--flatten", s)?),
            None => None,
        };
        let seed = words.number::<u32>("--seed")?.unwrap_or(314);
        let spec = LandSpec::from_heightmap(
            hm_arg.to_owned(),
            size,
            min_height,
            relief,
            camera,
            target,
            preset,
            flatten,
            seed,
        )?;
        (spec, std::path::PathBuf::from("."))
    } else if words.plain.is_empty()
        && (words.get("--layers").is_some()
            || words.get("--skyline").is_some()
            || words.get("--gravity").is_some())
    {
        // Spec-free dream landscape creation in one concise command!
        let size = match words.get("--size") {
            Some(s) => parse_pair(words, "--size", s)?,
            None => [500.0, 500.0],
        };
        let relief = words.number::<f32>("--relief")?.unwrap_or(90.0);
        let preset = match words.get("--preset") {
            Some(s) => parse_preset(words, s)?,
            None => MaterialPreset::Mountain,
        };
        let seed = words.number::<u32>("--seed")?.unwrap_or(42);
        let span = size[0].max(size[1]);
        let mut focus = if let Some(f_str) = words.get("--focus") {
            parse_focus_list(words, f_str)?
        } else {
            vec![FocusZone {
                at: [0.0, 0.0],
                radius: (span * 0.22).clamp(40.0, 220.0),
                cell: (span / 300.0).clamp(0.8, 3.0),
            }]
        };
        if let Some(cam_str) = words.get("--camera") {
            let cam = parse_pair(words, "--camera", cam_str)?;
            focus.insert(
                0,
                FocusZone {
                    at: cam,
                    radius: (span * 0.14).clamp(30.0, 120.0),
                    cell: (span / 350.0).clamp(0.6, 2.5),
                },
            );
        }
        let spec = LandSpec {
            schema: LAND_SCHEMA.to_owned(),
            seed,
            size,
            origin: [0.0, 0.0],
            grid: if span >= 2000.0 { 512 } else { 256 },
            detail_grid: None,
            wind_degrees: 28.0,
            focus,
            lod: LodConfig {
                min_cell: (span / 350.0).clamp(0.6, 4.0),
                max_cell: (span / 24.0).clamp(12.0, 120.0),
                tile_cells: 8,
                ridge_threshold: (relief * 0.005).clamp(0.25, 2.5),
                max_triangles: 260_000,
                distance_ratio: 0.025,
            },
            rings: Vec::new(),
            layers: Vec::new(),
            material: MaterialSpec {
                preset,
                ..MaterialSpec::default()
            },
            scatter: Vec::new(),
        };
        (spec, std::path::PathBuf::from("."))
    } else {
        let [spec_arg] = words.exactly::<1>(
            "a *.land.json specification (or pass --from-heightmap PNG or --layers LIST)",
        )?;
        let spec_path = Path::new(spec_arg);
        let mut spec = read_land_spec(spec_path)?;
        if let Some(seed_str) = words.get("--seed") {
            let seed: u32 = seed_str
                .parse()
                .map_err(|_| words.wrong(format!("--seed {seed_str} is not an unsigned integer")))?;
            spec.seed = seed;
        }
        let base_dir = spec_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        (spec, base_dir)
    };
    let spec_path_base = base_dir_buf.as_path();

    // Apply optional dream/composition CLI modifiers (`--focus`, `--skyline`, `--layers`, `--gravity`, `--sun`)
    // cleanly on top of any spec, `--from-heightmap`, or spec-free invocation!
    if let Some(f_str) = words.get("--focus") {
        let zones = parse_focus_list(words, f_str)?;
        if !zones.is_empty() {
            spec.focus = zones;
        }
    }
    if let Some(sky_str) = words.get("--skyline") {
        let pts = parse_skyline(words, sky_str)?;
        let span = spec.size[0].max(spec.size[1]);
        spec.layers.insert(
            0,
            LayerSpec::Skyline {
                points: pts,
                width: (span * 0.12).clamp(24.0, 240.0),
                sharpness: 0.88,
                hold: 0.94,
                spurs: 0.35,
                blend: BlendMode::Max,
            },
        );
    }
    if let Some(lead_str) = words.get("--leading-line") {
        let mut pts2 = Vec::new();
        for seg in lead_str.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let parts: Vec<&str> = seg.split(',').collect();
            if !(2..=3).contains(&parts.len()) {
                return Err(words.wrong(format!(
                    "--leading-line expects x,y[,z] points separated by ';', got {seg}"
                )));
            }
            let x: f32 = parts[0]
                .trim()
                .parse()
                .map_err(|_| words.wrong(format!("--leading-line invalid x in {seg}")))?;
            let y: f32 = parts[1]
                .trim()
                .parse()
                .map_err(|_| words.wrong(format!("--leading-line invalid y in {seg}")))?;
            pts2.push([x, y]);
        }
        if pts2.len() < 2 {
            return Err(words.wrong("--leading-line requires at least 2 points"));
        }
        let span = spec.size[0].max(spec.size[1]);
        spec.layers.push(LayerSpec::Path {
            points: pts2,
            width: (span * 0.035).clamp(8.0, 80.0),
            falloff: (span * 0.045).clamp(10.0, 100.0),
            depth: (span * 0.012).clamp(2.5, 25.0),
            level: true,
        });
    }
    if let Some(layers_str) = words.get("--layers") {
        let relief = words.number::<f32>("--relief")?.unwrap_or(90.0);
        let primary = spec.primary_focus();
        let added = parse_named_layers(words, layers_str, spec.size, relief, primary)?;
        spec.layers.extend(added);
    }
    if let Some(grav_str) = words.get("--gravity") {
        let primary = spec.primary_focus();
        let grav_layer = parse_gravity(words, grav_str, primary)?;
        spec.layers.push(grav_layer);
    }
    if let Some(sun_str) = words.get("--sun") {
        let [az, el] = parse_pair(words, "--sun", sun_str)?;
        spec.layers.push(LayerSpec::SunWeather {
            sun_azimuth_degrees: az,
            sun_elevation_degrees: el,
            iterations: 35,
            lit_talus_degrees: 24.0,
            shade_talus_degrees: 64.0,
            melt_depth: 0.55,
            shade_crispness: 0.40,
        });
    }
    spec.validate()?;

    let mask_size: u32 = if let Some(ms) = words.get("--mask-size") {
        let n: u32 = ms
            .parse()
            .map_err(|_| words.wrong(format!("--mask-size {ms} is not an integer")))?;
        if !(32..=4096).contains(&n) {
            return Err(words.wrong("--mask-size must be in 32..=4096"));
        }
        n
    } else {
        1024
    };

    let base_dir = spec_path_base;

    let needs_gpu = !words.has("--no-gpu")
        && spec.layers.iter().any(|l| {
            matches!(
                l,
                LayerSpec::Slang { .. } | LayerSpec::Erosion { gpu: true, .. }
            )
        });

    let built = if needs_gpu {
        let gpu = open_gpu()?;
        let mut hooks = GpuLandHooks::new(&gpu);
        build_land_with_hooks(&spec, base_dir, &mut hooks)?
    } else {
        let mut hooks = CpuOnlyHooks;
        build_land_with_hooks(&spec, base_dir, &mut hooks)?
    };

    write(out_path, &built.mesh)?;

    let mut written_maps = Vec::new();
    if let Some(maps_dir) = words.get("--maps") {
        written_maps = export_maps_dir(
            Path::new(maps_dir),
            &built.heightfield,
            &built.baked_rings,
            &built.ring_names,
            mask_size,
        )?;
    }

    let mut written_scatter = Vec::new();
    if let Some(scatter_dir) = words.get("--scatter") {
        let dir = Path::new(scatter_dir);
        std::fs::create_dir_all(dir).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.write",
                format!("{}: {e}", dir.display()),
                "check the --scatter directory",
            )
        })?;
        for sc in &built.scatter {
            let file_path = dir.join(format!("{}.rtab", sc.name));
            let mut parameters = BTreeMap::new();
            parameters.insert("seed".to_owned(), json!(spec.seed));
            parameters.insert("layer".to_owned(), json!(sc.name));
            parameters.insert("models".to_owned(), json!(sc.models));
            let maker_digest = Digest::of(
                serde_json::to_vec(&parameters)
                    .unwrap_or_default()
                    .as_slice(),
            );
            let tf = TableFile {
                schema: TABLE_BIN_SCHEMA.to_owned(),
                maker: TableMaker {
                    script: "land_scatter".to_owned(),
                    parameters,
                    digest: maker_digest,
                },
                columns: sc.table.clone(),
                shapes: Vec::new(),
            };
            let digest = write_rtab_file(&tf, &file_path)?;
            written_scatter.push(json!({
                "name": sc.name,
                "file": shown(&file_path),
                "digest": digest.to_string(),
                "count": sc.count,
                "clumps": sc.clumps_placed,
                "models": sc.models,
                "bounds": sc.bounds,
            }));
        }
    }

    let r = &built.report;
    let size_xyz = [
        r.bounds[1][0] - r.bounds[0][0],
        r.bounds[1][1] - r.bounds[0][1],
        r.bounds[1][2] - r.bounds[0][2],
    ];
    let center = [
        0.5 * (r.bounds[0][0] + r.bounds[1][0]),
        0.5 * (r.bounds[0][1] + r.bounds[1][1]),
        0.5 * (r.bounds[0][2] + r.bounds[1][2]),
    ];

    let data = json!({
        "file": shown(out_path),
        "seed": r.seed,
        "size_xy": r.size_xy,
        "size": size_xyz,
        "at": center,
        "elevation_range": r.elevation_range,
        "bounds": r.bounds,
        "vertices": r.vertices,
        "triangles": r.triangles,
        "tiles": r.tiles,
        "lod_depths": r.lod_depths,
        "cell_range_m": r.cell_range_m,
        "interior_cracks": r.interior_cracks,
        "star_vertices": r.star_vertices,
        "max_valence": r.max_valence,
        "basalt_columns": r.basalt_columns,
        "overhang_formations": r.overhang_formations,
        "overhang_max_error_m": r.overhang_max_error_m,
        "skyline_max_error_m": r.skyline_max_error_m,
        "skyline_rms_error_m": r.skyline_rms_error_m,
        "used_gpu_erosion": r.used_gpu_erosion,
        "used_gpu_slang": r.used_gpu_slang,
        "rings": r.rings,
        "maps": written_maps,
        "scatter": written_scatter,
        "timing_ms": {
            "height": (r.height_ms * 100.0).round() / 100.0,
            "mesh": (r.mesh_ms * 100.0).round() / 100.0,
            "maps": (r.maps_ms * 100.0).round() / 100.0,
            "total": (r.total_ms * 100.0).round() / 100.0,
        },
    });

    let next = vec![format!(
        "rendom scene mesh add terrain {} --by NAME",
        shown(out_path)
    )];
    Ok((data, next))
}

// ---------------------------------------------------------------------------
// GPU compute acceleration (Slang + Vulkan): hydraulic/thermal erosion & Slang height layers
// ---------------------------------------------------------------------------

fn erosion_uniform_words(
    width: u32,
    height: u32,
    cell_x: f32,
    cell_y: f32,
    dt: f32,
    rain_step: f32,
    evap_keep: f32,
    k_c: f32,
    k_s: f32,
    k_d: f32,
    tan_talus: f32,
    thermal_rate: f32,
) -> [u32; 12] {
    [
        width,
        height,
        cell_x.to_bits(),
        cell_y.to_bits(),
        dt.to_bits(),
        rain_step.to_bits(),
        evap_keep.to_bits(),
        k_c.to_bits(),
        k_s.to_bits(),
        k_d.to_bits(),
        tan_talus.to_bits(),
        thermal_rate.to_bits(),
    ]
}

fn slang_height_uniform_words(
    width: u32,
    height: u32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> [u32; 8] {
    [
        width,
        height,
        min_x.to_bits(),
        min_y.to_bits(),
        max_x.to_bits(),
        max_y.to_bits(),
        0,
        0,
    ]
}

/// Shared push-constant header for GPU erosion compute passes.
const EROSION_HEADER_SLANG: &str = r#"
struct ErosionParams {
    uint width;
    uint height;
    float cell_x;
    float cell_y;
    float dt;
    float rain_step;
    float evap_keep;
    float k_c;
    float k_s;
    float k_d;
    float tan_talus;
    float thermal_rate;
};
[[vk::push_constant]] ConstantBuffer<ErosionParams> p;
"#;

/// Pass 1: rainfall + hydrostatic outflow flux update (Mei-Decaudin-Hu 2007).
const EROSION_FLUX_SLANG: &str = r#"
StructuredBuffer<float> terrain_in;
RWStructuredBuffer<float> water;
RWStructuredBuffer<float4> flux;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_flux(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float w_here = water[i] + p.rain_step;
    water[i] = w_here;

    float h = terrain_in[i] + w_here;
    float pipe_len = 0.5 * (p.cell_x + p.cell_y);
    float flux_scale = p.dt * 9.81 / max(pipe_len, 0.25);
    float4 f = flux[i];

    f.x = (id.x > 0u) ? max(0.0, f.x + flux_scale * (h - (terrain_in[i - 1u] + water[i - 1u] + p.rain_step))) : 0.0;
    f.y = (id.x + 1u < p.width) ? max(0.0, f.y + flux_scale * (h - (terrain_in[i + 1u] + water[i + 1u] + p.rain_step))) : 0.0;
    f.z = (id.y > 0u) ? max(0.0, f.z + flux_scale * (h - (terrain_in[i - p.width] + water[i - p.width] + p.rain_step))) : 0.0;
    f.w = (id.y + 1u < p.height) ? max(0.0, f.w + flux_scale * (h - (terrain_in[i + p.width] + water[i + p.width] + p.rain_step))) : 0.0;

    float sum = f.x + f.y + f.z + f.w;
    if (sum > 1e-8) {
        float k = min(1.0, (w_here * p.cell_x * p.cell_y) / (sum * p.dt));
        f *= k;
    }
    flux[i] = f;
}
"#;

/// Pass 2: water depth, velocity, erosion & deposition, wetness accumulation.
const EROSION_ERODE_SLANG: &str = r#"
StructuredBuffer<float4> flux_in;
StructuredBuffer<float> water_in;
StructuredBuffer<float> terrain_in;
StructuredBuffer<float> sediment_in;
StructuredBuffer<float> sed_acc_in;
RWStructuredBuffer<float> water;
RWStructuredBuffer<float2> vel;
RWStructuredBuffer<float> terrain_out;
RWStructuredBuffer<float> sediment;
RWStructuredBuffer<float> sed_acc_out;
RWStructuredBuffer<float> wetness;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_erode(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float cell_area = p.cell_x * p.cell_y;

    float4 f = flux_in[i];
    float in_l = (id.x > 0u) ? flux_in[i - 1u].y : 0.0;
    float in_r = (id.x + 1u < p.width) ? flux_in[i + 1u].x : 0.0;
    float in_t = (id.y > 0u) ? flux_in[i - p.width].w : 0.0;
    float in_b = (id.y + 1u < p.height) ? flux_in[i + p.width].z : 0.0;

    float d1 = water_in[i];
    float dv = p.dt * ((in_l + in_r + in_t + in_b) - (f.x + f.y + f.z + f.w));
    float d2 = max(0.0, d1 + dv / cell_area);
    water[i] = d2;

    float d_avg = 0.5 * (d1 + d2);
    float2 v = float2(0.0, 0.0);
    if (d_avg > 1e-5) {
        float wx = 0.5 * (in_l - f.x + f.y - in_r);
        float wy = 0.5 * (in_t - f.z + f.w - in_b);
        v = clamp(float2(wx / (p.cell_y * d_avg), wy / (p.cell_x * d_avg)), float2(-40.0), float2(40.0));
    }
    vel[i] = v;

    uint xm = (id.x > 0u) ? (id.x - 1u) : 0u;
    uint xp = (id.x + 1u < p.width) ? (id.x + 1u) : (p.width - 1u);
    uint ym = (id.y > 0u) ? (id.y - 1u) : 0u;
    uint yp = (id.y + 1u < p.height) ? (id.y + 1u) : (p.height - 1u);

    float gx = (terrain_in[id.y * p.width + xp] - terrain_in[id.y * p.width + xm]) / (float(max(xp - xm, 1u)) * p.cell_x);
    float gy = (terrain_in[yp * p.width + id.x] - terrain_in[ym * p.width + id.x]) / (float(max(yp - ym, 1u)) * p.cell_y);
    float grad = sqrt(gx * gx + gy * gy);
    float sin_a = max(0.03, grad / sqrt(1.0 + grad * grad));
    float speed = length(v);
    float cap = p.k_c * sin_a * speed;
    float cur_sed = sediment_in[i];
    float h = terrain_in[i];
    float s_acc = sed_acc_in[i];

    if (cap > cur_sed) {
        float delta = min(p.k_s * (cap - cur_sed), 0.25 * p.cell_x);
        h -= delta;
        cur_sed += delta;
        s_acc -= delta;
    } else {
        float delta = min(p.k_d * (cur_sed - cap), cur_sed);
        h += delta;
        cur_sed -= delta;
        s_acc += delta;
    }
    terrain_out[i] = h;
    sediment[i] = cur_sed;
    sed_acc_out[i] = s_acc;
    wetness[i] = wetness[i] + d2 * (0.25 + min(speed, 6.0));
}
"#;

/// Pass 3: semi-Lagrangian sediment advection + evaporation.
const EROSION_ADVECT_SLANG: &str = r#"
StructuredBuffer<float2> vel_in;
StructuredBuffer<float> sediment_in;
StructuredBuffer<float> water_in;
RWStructuredBuffer<float> sediment;
RWStructuredBuffer<float> water;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_advect(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float2 v = vel_in[i];
    float sx = clamp(float(id.x) - v.x * p.dt / p.cell_x, 0.0, float(p.width - 1u));
    float sy = clamp(float(id.y) - v.y * p.dt / p.cell_y, 0.0, float(p.height - 1u));
    uint x0 = uint(floor(sx));
    uint y0 = uint(floor(sy));
    uint x1 = min(x0 + 1u, p.width - 1u);
    uint y1 = min(y0 + 1u, p.height - 1u);
    float fx = sx - float(x0);
    float fy = sy - float(y0);
    float s00 = sediment_in[y0 * p.width + x0];
    float s10 = sediment_in[y0 * p.width + x1];
    float s01 = sediment_in[y1 * p.width + x0];
    float s11 = sediment_in[y1 * p.width + x1];
    float top = lerp(s00, s10, fx);
    float bot = lerp(s01, s11, fx);
    sediment[i] = lerp(top, bot, fy);
    water[i] = water_in[i] * p.evap_keep;
}
"#;

/// Pass 4: thermal talus relaxation (pull/push gather formulation, race-free).
const EROSION_THERMAL_SLANG: &str = r#"
StructuredBuffer<float> terrain_in;
StructuredBuffer<float> sed_acc_in;
RWStructuredBuffer<float> terrain_out;
RWStructuredBuffer<float> sed_acc_out;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_thermal(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float h = terrain_in[i];
    if (id.x == 0u || id.y == 0u || id.x + 1u >= p.width || id.y + 1u >= p.height) {
        terrain_out[i] = h;
        sed_acc_out[i] = sed_acc_in[i];
        return;
    }
    static const int2 OFF[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    float ddiag = sqrt(p.cell_x * p.cell_x + p.cell_y * p.cell_y);
    float DIST[8] = { p.cell_x, p.cell_x, p.cell_y, p.cell_y, ddiag, ddiag, ddiag, ddiag };

    float max_out = 0.0;
    for (int k = 0; k < 8; k++) {
        uint ni = uint(int(id.y) + OFF[k].y) * p.width + uint(int(id.x) + OFF[k].x);
        float diff = h - terrain_in[ni];
        float thresh = p.tan_talus * DIST[k];
        if (diff > thresh) {
            max_out = max(max_out, diff - thresh);
        }
    }
    float outflow = 0.5 * p.thermal_rate * max_out;

    float inflow = 0.0;
    for (int k = 0; k < 8; k++) {
        int nx = int(id.x) + OFF[k].x;
        int ny = int(id.y) + OFF[k].y;
        if (nx <= 0 || ny <= 0 || nx + 1 >= int(p.width) || ny + 1 >= int(p.height)) continue;
        uint ni = uint(ny) * p.width + uint(nx);
        float nh = terrain_in[ni];
        float diff_to_me = nh - h;
        float thresh_me = p.tan_talus * DIST[k];
        if (diff_to_me <= thresh_me) continue;
        float ex_me = diff_to_me - thresh_me;
        float sum_n = 0.0;
        float max_n = 0.0;
        for (int j = 0; j < 8; j++) {
            uint nni = uint(ny + OFF[j].y) * p.width + uint(nx + OFF[j].x);
            float d2 = nh - terrain_in[nni];
            float t2 = p.tan_talus * DIST[j];
            if (d2 > t2) {
                float e2 = d2 - t2;
                sum_n += e2;
                max_n = max(max_n, e2);
            }
        }
        if (sum_n > 1e-6) {
            inflow += 0.5 * p.thermal_rate * max_n * (ex_me / sum_n);
        }
    }
    terrain_out[i] = h - outflow + inflow;
    sed_acc_out[i] = sed_acc_in[i] + inflow;
}
"#;

struct GpuLandHooks<'a> {
    gpu: &'a Device,
    compiler: Compiler,
}

impl<'a> GpuLandHooks<'a> {
    fn new(gpu: &'a Device) -> Self {
        Self {
            gpu,
            compiler: Compiler::new(),
        }
    }

    fn compile_kernel(&self, src: &ShaderSource) -> Result<rendom_gpu::Kernel, Error> {
        let shader = self.compiler.compile(src).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land shader compile failed: {e}"),
                "check the Slang syntax or run with --no-gpu",
            )
        })?;
        self.gpu.kernel(&shader).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land GPU kernel failed: {e}"),
                "check GPU driver status or run with --no-gpu",
            )
        })
    }
}

impl LandGpuHooks for GpuLandHooks<'_> {
    fn run_erosion(
        &mut self,
        width: usize,
        height: usize,
        cell_x: f32,
        cell_y: f32,
        params: &ErosionParams,
        terrain: &mut [f32],
        wetness: &mut [f32],
        sediment_acc: &mut [f32],
    ) -> Result<bool, Error> {
        let n = width * height;
        if n == 0 || width < 3 || height < 3 {
            return Ok(true);
        }

        let k_flux = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_flux.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_FLUX_SLANG}"),
            )
            .entry("step_flux"),
        )?;
        let k_erode = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_erode.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_ERODE_SLANG}"),
            )
            .entry("step_erode"),
        )?;
        let k_advect = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_advect.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_ADVECT_SLANG}"),
            )
            .entry("step_advect"),
        )?;
        let k_thermal = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_thermal.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_THERMAL_SLANG}"),
            )
            .entry("step_thermal"),
        )?;

        let dt: f32 = 0.025;
        let uniforms = erosion_uniform_words(
            width as u32,
            height as u32,
            cell_x.max(0.25),
            cell_y.max(0.25),
            dt,
            params.rain * dt * 20.0,
            (1.0 - params.evaporation.clamp(0.0, 0.9) * dt * 4.0).clamp(0.1, 1.0),
            params.capacity.max(0.0),
            params.dissolve.clamp(0.0, 1.0),
            params.deposit.clamp(0.0, 1.0),
            params.talus_degrees.clamp(5.0, 82.0).to_radians().tan(),
            params.thermal_rate.clamp(0.01, 0.5),
        );

        let gpu_err = |e: rendom_gpu::Error| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land GPU erosion failed: {e}"),
                "retry or run with --no-gpu",
            )
        };

        let mut b_terrain_a = self.gpu.upload("land_terrain_a", terrain).map_err(gpu_err)?;
        let mut b_terrain_b = self.gpu.upload("land_terrain_b", terrain).map_err(gpu_err)?;
        let b_water_a = self.gpu.upload("land_water_a", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_water_b = self.gpu.upload("land_water_b", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_sed_a = self.gpu.upload("land_sed_a", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_sed_b = self.gpu.upload("land_sed_b", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_flux = self
            .gpu
            .upload("land_flux", &vec![[0.0f32; 4]; n])
            .map_err(gpu_err)?;
        let b_vel = self
            .gpu
            .upload("land_vel", &vec![[0.0f32; 2]; n])
            .map_err(gpu_err)?;
        let b_wet = self.gpu.upload("land_wetness", wetness).map_err(gpu_err)?;
        let mut b_sacc_a = self.gpu.upload("land_sacc_a", sediment_acc).map_err(gpu_err)?;
        let mut b_sacc_b = self.gpu.upload("land_sacc_b", sediment_acc).map_err(gpu_err)?;

        let mut runner = Runner::new(self.gpu);
        let threads = [width as u32, height as u32, 1];

        // Keep each Vulkan submission short (<= 16 iterations per batch) so we stay well below the 2 s TDR limit.
        let batch_size = 16u32;
        if params.iterations > 0 && params.rain > 0.0 {
            let mut rem = params.iterations;
            while rem > 0 {
                let steps = rem.min(batch_size);
                let mut g = Passes::new("land_hydraulic_erosion");
                let mut t_a = g.buffer(&b_terrain_a);
                let mut t_b = g.buffer(&b_terrain_b);
                let w_a = g.buffer(&b_water_a);
                let w_b = g.buffer(&b_water_b);
                let s_a = g.buffer(&b_sed_a);
                let s_b = g.buffer(&b_sed_b);
                let flux_id = g.buffer(&b_flux);
                let vel_id = g.buffer(&b_vel);
                let wet_id = g.buffer(&b_wet);
                let mut sa_a = g.buffer(&b_sacc_a);
                let mut sa_b = g.buffer(&b_sacc_b);

                for _ in 0..steps {
                    g.pass("flux", &k_flux)
                        .constants("p", &uniforms)
                        .read("terrain_in", t_a)
                        .update("water", w_a)
                        .update("flux", flux_id)
                        .threads(threads);

                    g.pass("erode", &k_erode)
                        .constants("p", &uniforms)
                        .read("flux_in", flux_id)
                        .read("water_in", w_a)
                        .read("terrain_in", t_a)
                        .read("sediment_in", s_a)
                        .read("sed_acc_in", sa_a)
                        .write("water", w_b)
                        .write("vel", vel_id)
                        .write("terrain_out", t_b)
                        .write("sediment", s_b)
                        .write("sed_acc_out", sa_b)
                        .update("wetness", wet_id)
                        .threads(threads);

                    g.pass("advect", &k_advect)
                        .constants("p", &uniforms)
                        .read("vel_in", vel_id)
                        .read("sediment_in", s_b)
                        .read("water_in", w_b)
                        .write("sediment", s_a)
                        .write("water", w_a)
                        .threads(threads);

                    std::mem::swap(&mut t_a, &mut t_b);
                    std::mem::swap(&mut sa_a, &mut sa_b);
                }
                runner.run(g).map_err(gpu_err)?;
                if steps % 2 == 1 {
                    std::mem::swap(&mut b_terrain_a, &mut b_terrain_b);
                    std::mem::swap(&mut b_sacc_a, &mut b_sacc_b);
                }
                rem -= steps;
            }
        }

        if params.thermal_iterations > 0 && params.thermal_rate > 0.0 {
            let mut rem = params.thermal_iterations;
            while rem > 0 {
                let steps = rem.min(batch_size);
                let mut g = Passes::new("land_thermal_erosion");
                let mut t_a = g.buffer(&b_terrain_a);
                let mut t_b = g.buffer(&b_terrain_b);
                let mut sa_a = g.buffer(&b_sacc_a);
                let mut sa_b = g.buffer(&b_sacc_b);
                for _ in 0..steps {
                    g.pass("thermal", &k_thermal)
                        .constants("p", &uniforms)
                        .read("terrain_in", t_a)
                        .read("sed_acc_in", sa_a)
                        .write("terrain_out", t_b)
                        .write("sed_acc_out", sa_b)
                        .threads(threads);
                    std::mem::swap(&mut t_a, &mut t_b);
                    std::mem::swap(&mut sa_a, &mut sa_b);
                }
                runner.run(g).map_err(gpu_err)?;
                if steps % 2 == 1 {
                    std::mem::swap(&mut b_terrain_a, &mut b_terrain_b);
                    std::mem::swap(&mut b_sacc_a, &mut b_sacc_b);
                }
                rem -= steps;
            }
        }

        // Read back final terrain, wetness, and sediment accumulation buffers.
        let mut g_rb = Passes::new("land_erosion_readback");
        let id_t = g_rb.buffer(&b_terrain_a);
        let id_w = g_rb.buffer(&b_wet);
        let id_s = g_rb.buffer(&b_sacc_a);
        let rb_t = g_rb.read_back(id_t);
        let rb_w = g_rb.read_back(id_w);
        let rb_s = g_rb.read_back(id_s);
        let done = runner.run(g_rb).map_err(gpu_err)?;
        let t_out: Vec<f32> = done.values(rb_t).map_err(gpu_err)?;
        let w_out: Vec<f32> = done.values(rb_w).map_err(gpu_err)?;
        let s_out: Vec<f32> = done.values(rb_s).map_err(gpu_err)?;
        terrain.copy_from_slice(&t_out[..n]);
        wetness.copy_from_slice(&w_out[..n]);
        sediment_acc.copy_from_slice(&s_out[..n]);
        Ok(true)
    }

    fn eval_slang_height(
        &mut self,
        file: &Path,
        function: &str,
        bounds: [f32; 4],
        width: usize,
        height: usize,
        current: &[f32],
    ) -> Result<Vec<f32>, Error> {
        if !function
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
            || function.is_empty()
        {
            return Err(Error::new(
                Failure::Refused,
                "model.function",
                format!("invalid Slang height function name \"{function}\""),
                "use a plain identifier like land_height",
            ));
        }
        let user_text = std::fs::read_to_string(file).map_err(|e| {
            Error::new(
                if e.kind() == std::io::ErrorKind::NotFound {
                    Failure::NotFound
                } else {
                    Failure::Engine
                },
                "model.function",
                format!("slang height file {}: {e}", file.display()),
                "check the slang layer file path",
            )
        })?;

        let wrapper = format!(
            r#"
{user_text}

struct LandSlangParams {{
    uint width;
    uint height;
    float min_x;
    float min_y;
    float max_x;
    float max_y;
    uint _pad0;
    uint _pad1;
}};
[[vk::push_constant]] ConstantBuffer<LandSlangParams> p;
StructuredBuffer<float> current_z;
RWStructuredBuffer<float> out_z;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float u = float(id.x) / float(max(p.width - 1u, 1u));
    float v = float(id.y) / float(max(p.height - 1u, 1u));
    float2 place = float2(lerp(p.min_x, p.max_x, u), lerp(p.min_y, p.max_y, v));
    out_z[i] = {function}(place, current_z[i]);
}}
"#
        );

        let mut src = ShaderSource::text("land_slang_height.slang", wrapper);
        if let Some(parent) = file.parent()
            && !parent.as_os_str().is_empty()
        {
            src = src.include_dir(parent);
        }
        let kernel = self.compile_kernel(&src)?;
        let gpu_err = |e: rendom_gpu::Error| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("slang height GPU dispatch failed: {e}"),
                "check the Slang height function",
            )
        };
        let n = width * height;
        let b_in = self.gpu.upload("land_slang_in", current).map_err(gpu_err)?;
        let uniforms = slang_height_uniform_words(
            width as u32,
            height as u32,
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
        );
        let mut g = Passes::new("land_slang_height");
        let id_in = g.buffer(&b_in);
        let id_out = g.temp_buffer("land_slang_out", (n * 4) as u64);
        g.pass("eval", &kernel)
            .constants("p", &uniforms)
            .read("current_z", id_in)
            .write("out_z", id_out)
            .threads([width as u32, height as u32, 1]);
        let rb = g.read_back(id_out);
        let mut runner = Runner::new(self.gpu);
        let done = runner.run(g).map_err(gpu_err)?;
        let out: Vec<f32> = done.values(rb).map_err(gpu_err)?;
        Ok(out[..n].to_vec())
    }
}
