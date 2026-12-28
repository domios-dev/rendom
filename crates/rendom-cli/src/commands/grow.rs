//! `rendom scene plant`: place trees, shrubs, and ground plants across a landscape by ecological
//! rules (height, tree line, slope, sun side, water, wetness, open paths, neighbour spacing, young
//! around old) with composition masks and hand-placed hero plants overruling them.

use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure};
use rendom_image::{Image, PixelBuffer, PixelFormat};
use rendom_motion::grow::{
    GrowSpec, HeightField, MaskKind, MaskZone, ZoneShape, grow, placements_to_table,
};
use rendom_output::read_png;
use rendom_scene::{TABLE_BIN_SCHEMA, TableFile, TableMaker};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const GROW_USAGE: &str = "rendom scene plant [--spec SPEC.json | --preset taiga] --out DIR \
                          [--heightmap HEIGHT.png] [--bounds X0,Y0,X1,Y1] [--elevation Z0,Z1] \
                          [--masks MASKS.png] [--compose PLAN.json] [--compose-mask MASK.png] \
                          [--seed N] [--origin X,Y,Z] [--dry-run] [--json]";

const GROW_ARGS: &[Arg] = &[
    Arg {
        name: "--spec",
        value: "FILE",
        required: false,
        unit: "path (.json)",
        default: "none (or use --preset)",
        about: "Ecological growing rules JSON (rendom.grow/1) listing species, rivers, paths, masks, and hero plants.",
    },
    Arg {
        name: "--preset",
        value: "NAME",
        required: false,
        unit: "preset (taiga)",
        default: "none",
        about: "Built-in ecological forest preset (`taiga`) when no --spec file is passed.",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: true,
        unit: "folder path",
        default: "none (required)",
        about: "Folder where per-species .rtab copy tables and grow_report.json are written.",
    },
    Arg {
        name: "--heightmap",
        value: "FILE",
        required: false,
        unit: "path (.png)",
        default: "from spec, else flat terrain",
        about: "16-bit or 8-bit PNG heightfield (row 0 = +Y north, matching `rendom model land`).",
    },
    Arg {
        name: "--bounds",
        value: "X0,Y0,X1,Y1",
        required: false,
        unit: "metres",
        default: "from spec, else -500,-500,500,500",
        about: "World XY extent of the heightfield.",
    },
    Arg {
        name: "--elevation",
        value: "Z0,Z1",
        required: false,
        unit: "metres",
        default: "from spec, else 0,1000",
        about: "Elevation range mapped to 0..1 in the heightmap PNG.",
    },
    Arg {
        name: "--masks",
        value: "FILE",
        required: false,
        unit: "path (.png)",
        default: "none",
        about: "Optional RGBA mask PNG (B = wetness, A = wind) emitted by `rendom model land`.",
    },
    Arg {
        name: "--compose",
        value: "FILE",
        required: false,
        unit: "path (.json)",
        default: "none",
        about: "Optional composition plan JSON (`rendom compose from`) importing calm/detail masks.",
    },
    Arg {
        name: "--compose-mask",
        value: "FILE",
        required: false,
        unit: "path (.png)",
        default: "none",
        about: "Optional grayscale PNG composition density mask (0 clear, 128 neutral, 255 boost).",
    },
    Arg {
        name: "--seed",
        value: "N",
        required: false,
        unit: "whole number",
        default: "from spec",
        about: "Override the random seed for a deterministic forest variant.",
    },
    Arg {
        name: "--origin",
        value: "X,Y,Z",
        required: false,
        unit: "metres",
        default: "0,0,0",
        about: "Copies object origin subtracted from rest_place in the written .rtab tables.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Evaluate rules and report placement/rejection counts without writing files.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const GROW_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "grow.spec",
        failure: Failure::Refused,
        when: "The growing rules JSON could not be parsed or is invalid.",
    },
    ErrorDoc {
        code: "grow.heightfield",
        failure: Failure::Refused,
        when: "The heightmap PNG could not be read or is smaller than 2x2.",
    },
    ErrorDoc {
        code: "grow.no_species",
        failure: Failure::Refused,
        when: "The spec lists no plant species.",
    },
    ErrorDoc {
        code: "grow.unknown_species",
        failure: Failure::Refused,
        when: "A hero plant names a species absent from the spec.",
    },
    ErrorDoc {
        code: "cli.no_file",
        failure: Failure::NotFound,
        when: "The spec, heightmap, mask, or composition file does not exist.",
    },
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing required flags or malformed numeric list.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["scene", "plant"],
    topic: "plant",
    summary: "Plant trees and undergrowth on terrain by ecological rules and composition overrides.",
    usage: GROW_USAGE,
    args: GROW_ARGS,
    example: Example {
        command: "rendom scene plant --preset taiga --out out/taiga_demo --dry-run",
        needs_gpu: false,
        expect: "JSON envelope with per-species placed counts and rejection stats",
    },
    errors: GROW_ERRORS,
    next: "Reference the written .rtab files from Build::Copies objects in scene.json",
    needs_gpu: false,
    run: Action::Json(run_grow),
}];

/// Optional terrain/IO fields allowed alongside [`GrowSpec`] inside a `.grow.json` file.
#[derive(Debug, Deserialize)]
struct SpecFile {
    #[serde(flatten)]
    spec: GrowSpec,
    #[serde(default)]
    heightmap: Option<String>,
    #[serde(default)]
    bounds: Option<[f32; 4]>,
    #[serde(default)]
    elevation: Option<[f32; 2]>,
    #[serde(default)]
    flat_height_m: Option<f32>,
    #[serde(default)]
    masks: Option<String>,
    #[serde(default)]
    compose: Option<String>,
    #[serde(default)]
    compose_mask: Option<String>,
    #[serde(default)]
    origin: Option<[f32; 3]>,
}

fn run_grow(rest: &[String]) -> Envelope {
    Envelope {
        command: "scene plant".into(),
        result: exec_grow(rest),
    }
}

const TAIGA_PRESET_JSON: &str = include_str!("../../../../examples/grow_forest.grow.json");

fn exec_grow(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[0], rest)?;
    let out_dir = words.get("--out").ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "cli.usage",
            "missing required --out DIR",
            GROW_USAGE,
        )
    })?;

    let (spec_dir, mut parsed): (PathBuf, SpecFile) = if let Some(spec_path) = words.get("--spec") {
        let spec_file_path = PathBuf::from(spec_path);
        let dir = spec_file_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let spec_text = std::fs::read_to_string(&spec_file_path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "cli.no_file",
                format!("cannot read spec {}: {e}", shown(&spec_file_path)),
                "pass a readable rendom.grow/1 JSON file with --spec",
            )
        })?;
        let p: SpecFile = serde_json::from_str(&spec_text).map_err(|e| {
            Error::new(
                Failure::Refused,
                "grow.spec",
                format!("invalid grow spec {}: {e}", shown(&spec_file_path)),
                "check JSON syntax against `rendom guide plant`",
            )
        })?;
        (dir, p)
    } else if let Some(preset) = words.get("--preset") {
        if preset != "taiga" {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown --preset \"{preset}\" (expected \"taiga\")"),
                GROW_USAGE,
            ));
        }
        let p: SpecFile = serde_json::from_str(TAIGA_PRESET_JSON).map_err(|e| {
            Error::new(
                Failure::Refused,
                "grow.spec",
                format!("built-in taiga preset invalid: {e}"),
                "pass a custom --spec JSON file",
            )
        })?;
        (PathBuf::from("."), p)
    } else {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            "missing --spec FILE or --preset taiga",
            GROW_USAGE,
        ));
    };
    let spec_dir = spec_dir.as_path();

    if let Some(seed_str) = words.get("--seed") {
        parsed.spec.seed = seed_str.parse::<u32>().map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid --seed value \"{seed_str}\""),
                "pass an unsigned integer seed",
            )
        })?;
    }

    let bounds = match words.get("--bounds") {
        Some(s) => parse_f32_4(s, "--bounds")?,
        None => parsed
            .bounds
            .or(parsed.spec.bounds)
            .unwrap_or([-500.0, -500.0, 500.0, 500.0]),
    };
    let elevation = match words.get("--elevation") {
        Some(s) => parse_f32_2(s, "--elevation")?,
        None => parsed.elevation.unwrap_or([0.0, 1000.0]),
    };
    let origin = match words.get("--origin") {
        Some(s) => parse_f32_3(s, "--origin")?,
        None => parsed.origin.unwrap_or([0.0, 0.0, 0.0]),
    };

    let heightmap_path = words
        .get("--heightmap")
        .map(PathBuf::from)
        .or_else(|| parsed.heightmap.as_ref().map(|p| resolve_rel(spec_dir, p)));
    let masks_path = words
        .get("--masks")
        .map(PathBuf::from)
        .or_else(|| parsed.masks.as_ref().map(|p| resolve_rel(spec_dir, p)));
    let compose_path = words
        .get("--compose")
        .map(PathBuf::from)
        .or_else(|| parsed.compose.as_ref().map(|p| resolve_rel(spec_dir, p)));
    let compose_mask_path = words
        .get("--compose-mask")
        .map(PathBuf::from)
        .or_else(|| parsed.compose_mask.as_ref().map(|p| resolve_rel(spec_dir, p)));

    // Import `rendom.compose_from_picture/1` masks when supplied.
    if let Some(ref cpath) = compose_path {
        import_compose_plan(cpath, &mut parsed.spec)?;
    }

    let mut field = if let Some(ref hpath) = heightmap_path {
        load_heightmap(hpath, bounds, elevation)?
    } else {
        let z = parsed.flat_height_m.unwrap_or(elevation[0]);
        HeightField {
            width: 32,
            height: 32,
            bounds,
            heights: vec![z; 32 * 32],
            wetness: None,
            wind: None,
            compose_mask: None,
        }
    };

    if let Some(ref mpath) = masks_path {
        let (wet, wind) = load_land_masks(mpath, field.width, field.height)?;
        field.wetness = Some(wet);
        field.wind = Some(wind);
    }
    if let Some(ref cmpath) = compose_mask_path {
        field.compose_mask = Some(load_single_channel_mask(cmpath, field.width, field.height)?);
    }

    let result = grow(&field, &parsed.spec)?;
    let dry_run = words.has("--dry-run");
    let out_path = PathBuf::from(out_dir);
    let mut written_tables: BTreeMap<String, Value> = BTreeMap::new();

    if !dry_run {
        std::fs::create_dir_all(&out_path).map_err(|e| {
            Error::new(
                Failure::Engine,
                "grow.write",
                format!("cannot create {}: {e}", shown(&out_path)),
                "check write permissions for --out",
            )
        })?;
        for (species, items) in &result.placements {
            let table = placements_to_table(items, origin)?;
            let mut knobs = Map::new();
            knobs.insert("species".into(), json!(species));
            knobs.insert("seed".into(), json!(parsed.spec.seed));
            knobs.insert("origin".into(), json!(origin));
            let parameters: BTreeMap<String, Value> = knobs.into_iter().collect();
            let digest = Digest::of(
                serde_json::to_string(&parameters)
                    .unwrap_or_default()
                    .as_bytes(),
            );
            let tf = TableFile {
                schema: TABLE_BIN_SCHEMA.into(),
                maker: TableMaker {
                    script: "rendom grow".into(),
                    digest,
                    parameters,
                },
                columns: table,
                shapes: Vec::new(),
            };
            let file_path = out_path.join(format!("{species}.rtab"));
            tf.write_rtab(&file_path)?;
            let file_bytes = std::fs::read(&file_path).unwrap_or_default();
            let file_digest = Digest::of(&file_bytes);
            written_tables.insert(
                species.clone(),
                json!({
                    "file": shown(&file_path),
                    "digest": file_digest.to_string(),
                    "rows": items.len(),
                }),
            );
        }
    } else {
        for (species, items) in &result.placements {
            written_tables.insert(
                species.clone(),
                json!({
                    "rows": items.len(),
                    "dry_run": true,
                }),
            );
        }
    }

    let data = json!({
        "dry_run": dry_run,
        "seed": parsed.spec.seed,
        "bounds": bounds,
        "origin": origin,
        "total_placed": result.total_placed(),
        "tables": written_tables,
        "stats": result.stats,
    });

    if !dry_run {
        let report_path = out_path.join("grow_report.json");
        let pretty = serde_json::to_string_pretty(&data).unwrap_or_default();
        let _ = std::fs::write(&report_path, pretty);
    }

    let next = if dry_run {
        vec!["repeat without --dry-run to write .rtab tables".into()]
    } else {
        vec![format!(
            "reference the .rtab files in {} from Build::Copies objects",
            shown(&out_path)
        )]
    };
    Ok((data, next))
}

fn resolve_rel(base: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

fn load_heightmap(path: &Path, bounds: [f32; 4], elevation: [f32; 2]) -> Result<HeightField, Error> {
    if !path.exists() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("heightmap {} does not exist", shown(path)),
            "pass an existing 16-bit or 8-bit PNG heightmap",
        ));
    }
    let img = read_png(path).map_err(|e| {
        Error::new(
            Failure::Refused,
            "grow.heightfield",
            format!("failed to read heightmap {}: {e}", shown(path)),
            "supply a valid 8-bit or 16-bit PNG",
        )
    })?;
    let w = img.width();
    let h = img.height();
    let norm = image_channel_f32(&img, 0)?;
    let span = elevation[1] - elevation[0];
    let heights = norm.into_iter().map(|t| elevation[0] + t * span).collect();
    Ok(HeightField {
        width: w,
        height: h,
        bounds,
        heights,
        wetness: None,
        wind: None,
        compose_mask: None,
    })
}

fn load_land_masks(path: &Path, tw: u32, th: u32) -> Result<(Vec<f32>, Vec<f32>), Error> {
    if !path.exists() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("masks file {} does not exist", shown(path)),
            "pass masks_rgba.png from `rendom model land`",
        ));
    }
    let img = read_png(path).map_err(|e| {
        Error::new(
            Failure::Refused,
            "grow.heightfield",
            format!("failed to read masks {}: {e}", shown(path)),
            "supply a valid RGBA PNG",
        )
    })?;
    let sw = img.width();
    let sh = img.height();
    let wet = resample_nearest(&image_channel_f32(&img, 2)?, sw, sh, tw, th);
    let wind = resample_nearest(&image_channel_f32(&img, 3)?, sw, sh, tw, th);
    Ok((wet, wind))
}

fn load_single_channel_mask(path: &Path, tw: u32, th: u32) -> Result<Vec<f32>, Error> {
    if !path.exists() {
        return Err(Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("compose mask {} does not exist", shown(path)),
            "pass a grayscale PNG composition mask",
        ));
    }
    let img = read_png(path).map_err(|e| {
        Error::new(
            Failure::Refused,
            "grow.heightfield",
            format!("failed to read compose mask {}: {e}", shown(path)),
            "supply a valid PNG",
        )
    })?;
    let raw = image_channel_f32(&img, 0)?;
    Ok(resample_nearest(&raw, img.width(), img.height(), tw, th))
}

fn image_channel_f32(img: &Image, ch: usize) -> Result<Vec<f32>, Error> {
    let channels = match img.format() {
        PixelFormat::R8 | PixelFormat::R16 => 1,
        PixelFormat::Rg8 => 2,
        PixelFormat::Rgb8 | PixelFormat::Rgb16 => 3,
        PixelFormat::Rgba8 | PixelFormat::Rgba16 => 4,
        other => {
            return Err(Error::new(
                Failure::Refused,
                "grow.heightfield",
                format!("unsupported PNG pixel format {other:?}"),
                "convert image to 8-bit or 16-bit grayscale, RGB, or RGBA PNG",
            ));
        }
    };
    let use_ch = ch.min(channels - 1);
    let n = (img.width() as usize) * (img.height() as usize);
    let mut out = Vec::with_capacity(n);
    match img.pixels() {
        PixelBuffer::U8(data) => {
            for px in data.chunks_exact(channels) {
                out.push(f32::from(px[use_ch]) / 255.0);
            }
        }
        PixelBuffer::U16(data) => {
            for px in data.chunks_exact(channels) {
                out.push(f32::from(px[use_ch]) / 65535.0);
            }
        }
        _ => {
            return Err(Error::new(
                Failure::Refused,
                "grow.heightfield",
                "floating-point pixel buffer unsupported for PNG heightmaps",
                "convert to 16-bit integer PNG",
            ));
        }
    }
    Ok(out)
}

fn resample_nearest(src: &[f32], sw: u32, sh: u32, tw: u32, th: u32) -> Vec<f32> {
    if sw == tw && sh == th {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; (tw as usize) * (th as usize)];
    for y in 0..th {
        let sy = (((y as f32 + 0.5) / th as f32) * sh as f32)
            .floor()
            .clamp(0.0, (sh - 1) as f32) as usize;
        for x in 0..tw {
            let sx = (((x as f32 + 0.5) / tw as f32) * sw as f32)
                .floor()
                .clamp(0.0, (sw - 1) as f32) as usize;
            dst[(y as usize) * (tw as usize) + (x as usize)] = src[sy * (sw as usize) + sx];
        }
    }
    dst
}

fn import_compose_plan(path: &Path, spec: &mut GrowSpec) -> Result<(), Error> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "cli.no_file",
            format!("cannot read compose plan {}: {e}", shown(path)),
            "pass a JSON file written by `rendom compose from`",
        )
    })?;
    let val: Value = serde_json::from_str(&text).map_err(|e| {
        Error::new(
            Failure::Refused,
            "grow.spec",
            format!("invalid compose plan JSON {}: {e}", shown(path)),
            "check `rendom compose from` output",
        )
    })?;
    let Some(masks) = val.get("compose_masks").and_then(Value::as_array) else {
        return Ok(());
    };
    for (idx, m) in masks.iter().enumerate() {
        let kind_str = m.get("kind").and_then(Value::as_str).unwrap_or("");
        let Some(center) = m.get("world_xy_center").and_then(Value::as_array) else {
            continue;
        };
        if center.len() < 2 {
            continue;
        }
        let Some(cx) = center[0].as_f64() else { continue };
        let Some(cy) = center[1].as_f64() else { continue };
        let r = m
            .get("world_radius_m")
            .and_then(Value::as_f64)
            .unwrap_or(30.0) as f32;
        let kind = match kind_str {
            "calm" => MaskKind::Suppress,
            "detail" => MaskKind::Boost,
            _ => continue,
        };
        spec.overrides.push(MaskZone {
            name: format!("compose_{kind_str}_{idx}"),
            kind,
            shape: ZoneShape::Circle {
                at: [cx as f32, cy as f32],
                radius_m: r.max(2.0),
                feather_m: (r * 0.25).max(4.0),
            },
            strength: if kind == MaskKind::Suppress { 0.85 } else { 0.65 },
            species: Vec::new(),
        });
    }
    Ok(())
}

fn parse_f32_2(s: &str, flag: &str) -> Result<[f32; 2], Error> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid {flag} \"{s}\" (expected two numbers A,B)"),
                GROW_USAGE,
            )
        })?;
    if parts.len() != 2 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("{flag} expects 2 comma-separated values, got {}", parts.len()),
            GROW_USAGE,
        ));
    }
    Ok([parts[0], parts[1]])
}

fn parse_f32_3(s: &str, flag: &str) -> Result<[f32; 3], Error> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid {flag} \"{s}\" (expected three numbers X,Y,Z)"),
                GROW_USAGE,
            )
        })?;
    if parts.len() != 3 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("{flag} expects 3 comma-separated values, got {}", parts.len()),
            GROW_USAGE,
        ));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn parse_f32_4(s: &str, flag: &str) -> Result<[f32; 4], Error> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid {flag} \"{s}\" (expected four numbers X0,Y0,X1,Y1)"),
                GROW_USAGE,
            )
        })?;
    if parts.len() != 4 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("{flag} expects 4 comma-separated values, got {}", parts.len()),
            GROW_USAGE,
        ));
    }
    Ok([parts[0], parts[1], parts[2], parts[3]])
}
