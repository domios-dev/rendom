//! General bas-relief authoring command: `rendom model relief`.
//! Converts 3D models standing in a row (or an existing 16-bit height picture)
//! into a sculptor's bas-relief height image and lays it onto a plate, cylinder,
//! or arbitrary UV-charted mesh with real macro displacement + fine normal/AO maps.

use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_mesh::Mesh;
use rendom_model::{
    HeightImage, NormalImage, ReliefApplyOptions, ReliefCompressOptions, ReliefModelInput,
    ReliefSurface, apply_relief_to_mesh, build_relief_mesh, check, models_to_relief_height,
    normal_map_to_height, read, triangle_quality, write,
};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The relief inputs, height picture, or surface dimensions are invalid.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB, height PNG, or texture map could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A relief image could not be encoded.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "relief"],
    topic: "meshes",
    summary: "Compress 3D models into a sculptor's bas-relief height picture and lay it on a plate, cylinder, or mesh.",
    usage: "rendom model relief (--models A.glb[,B.glb,...] | --height H.png | --from-normal N.png) [--normal-map N.png] [--height-out OUT.png] [--height-size WxH] [--surface plate|cylinder|mesh] [--target MESH.glb] [--width M] [--radius M] [--top-radius M] [--band-height M] [--thickness M] [--margin M] [--depth MM] [--displace-share F] [--alpha A] [--detail-boost D] [--subdivs U,V] [--tile N] [--map-size N] [--maps DIR] [--out OUT.glb]",
    args: &[
        Arg {
            name: "--models",
            value: "LIST",
            required: false,
            unit: "comma-separated GLBs",
            default: "none",
            about: "One or more 3D models placed in a row; append :yaw=DEG or :time=0.5 or :clip=NAME per model.",
        },
        Arg {
            name: "--height",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Existing 16-bit (or 8-bit) grayscale height picture to lay onto a surface.",
        },
        Arg {
            name: "--from-normal",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Integrate a tangent/camera-space RGB normal map (e.g. StableNormal) into a 16-bit relief height picture.",
        },
        Arg {
            name: "--normal-map",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Optional high-detail RGB normal map blended onto the relief band during map baking.",
        },
        Arg {
            name: "--height-out",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Write the compressed 16-bit grayscale height picture here.",
        },
        Arg {
            name: "--height-size",
            value: "WxH",
            required: false,
            unit: "pixels",
            default: "1024x512",
            about: "Resolution of the rendered and compressed relief height picture.",
        },
        Arg {
            name: "--gap",
            value: "FRAC",
            required: false,
            unit: "share of height",
            default: "0.14",
            about: "Horizontal gap between models standing in a row.",
        },
        Arg {
            name: "--alpha",
            value: "A",
            required: false,
            unit: "number",
            default: "18.0",
            about: "Weyrich gradient compression strength (higher = flatter macro depth, stronger detail).",
        },
        Arg {
            name: "--detail-boost",
            value: "D",
            required: false,
            unit: "multiplier",
            default: "1.45",
            about: "High-frequency detail boost in gradient domain.",
        },
        Arg {
            name: "--surface",
            value: "KIND",
            required: false,
            unit: "plate|cylinder|mesh",
            default: "plate",
            about: "Target surface kind when --out is given.",
        },
        Arg {
            name: "--target",
            value: "GLB",
            required: false,
            unit: "path",
            default: "none",
            about: "Target UV-charted mesh when --surface mesh is chosen.",
        },
        Arg {
            name: "--width",
            value: "M",
            required: false,
            unit: "metres",
            default: "1.2",
            about: "Plate width in metres.",
        },
        Arg {
            name: "--radius",
            value: "M",
            required: false,
            unit: "metres",
            default: "0.22",
            about: "Cylinder bottom radius in metres.",
        },
        Arg {
            name: "--top-radius",
            value: "M",
            required: false,
            unit: "metres",
            default: "same as --radius",
            about: "Cylinder top radius in metres (for tapered column drums).",
        },
        Arg {
            name: "--band-height",
            value: "M",
            required: false,
            unit: "metres",
            default: "0.72",
            about: "Height of the plate or cylindrical relief drum in metres.",
        },
        Arg {
            name: "--thickness",
            value: "M",
            required: false,
            unit: "metres",
            default: "0.08",
            about: "Plate thickness in metres.",
        },
        Arg {
            name: "--margin",
            value: "M",
            required: false,
            unit: "metres",
            default: "0.045",
            about: "Smooth top and bottom collar margin on a cylindrical drum.",
        },
        Arg {
            name: "--depth",
            value: "MM",
            required: false,
            unit: "millimetres",
            default: "18",
            about: "Maximum physical relief height in millimetres.",
        },
        Arg {
            name: "--displace-share",
            value: "F",
            required: false,
            unit: "0..1",
            default: "0.82",
            about: "Fraction of relief depth carried by real geometry displacement (rest in normal map).",
        },
        Arg {
            name: "--subdivs",
            value: "U,V",
            required: false,
            unit: "grid",
            default: "128,56",
            about: "Mesh grid subdivisions along U and V.",
        },
        Arg {
            name: "--tile",
            value: "N",
            required: false,
            unit: "count",
            default: "1",
            about: "Horizontal wrap count on a cylinder.",
        },
        Arg {
            name: "--map-size",
            value: "N",
            required: false,
            unit: "pixels",
            default: "1024",
            about: "Atlas size for baked fine relief normal, AO, colour, and roughness maps.",
        },
        Arg {
            name: "--maps",
            value: "DIR",
            required: false,
            unit: "path",
            default: "none",
            about: "Optional directory to write relief texture map PNGs.",
        },
        Arg {
            name: "--out",
            value: "GLB",
            required: false,
            unit: "path",
            default: "none",
            about: "Output relief GLB path.",
        },
    ],
    example: Example {
        command: "rendom model relief --models fig1.glb,fig2.glb,fig3.glb,fig4.glb --height-size 256x128 --height-out frieze.png --surface cylinder --radius 0.22 --band-height 0.72 --depth 18 --subdivs 40,20 --map-size 256 --out drum.glb --maps maps",
        needs_gpu: false,
        expect: "compressed 16-bit height picture and closed zero-star displaced relief GLB",
    },
    errors: ERRORS,
    next: "rendom model check drum.glb",
    needs_gpu: false,
    run: Action::Json(run_relief),
}];

fn parse_f32_opt(words: &Words, flag: &str) -> Result<Option<f32>, Error> {
    let Some(s) = words.get(flag) else {
        return Ok(None);
    };
    let v: f32 = s
        .strip_suffix("mm")
        .or_else(|| s.strip_suffix("MM"))
        .unwrap_or(s)
        .parse()
        .map_err(|_| words.wrong(format!("{flag} must be a finite number, got {s:?}")))?;
    if !v.is_finite() {
        return Err(words.wrong(format!("{flag} must be finite")));
    }
    Ok(Some(v))
}

fn parse_size_pair(raw: &str, words: &Words, flag: &str) -> Result<(u32, u32), Error> {
    let sep = if raw.contains('x') {
        'x'
    } else if raw.contains('X') {
        'X'
    } else {
        ','
    };
    let Some((a, b)) = raw.split_once(sep) else {
        return Err(words.wrong(format!("{flag} expects WxH or U,V, got {raw:?}")));
    };
    let w: u32 = a
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("invalid first integer in {flag}: {a:?}")))?;
    let h: u32 = b
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("invalid second integer in {flag}: {b:?}")))?;
    Ok((w, h))
}

/// Parse one entry of `--models`, e.g. `path/to/fig.glb:yaw=65:time=0.25:clip=joints:mirror=1:depth=0.06:dx=-0.1`.
/// Handles Windows drive letters like `C:\foo\bar.glb` cleanly!
fn parse_model_entry(entry: &str, words: &Words) -> Result<ReliefModelInput, Error> {
    // Split options starting at the first modifier tag (preserving drive letter `C:`).
    let mut path_end = entry.len();
    for tag in [
        ":yaw=",
        ":time=",
        ":clip=",
        ":scale=",
        ":mirror=",
        ":depth=",
        ":dx=",
        ":dz=",
    ] {
        if let Some(pos) = entry.find(tag) {
            path_end = path_end.min(pos);
        }
    }
    let path_str = entry[..path_end].trim();
    let opts_str = &entry[path_end..];
    let mesh = Mesh::read(Path::new(path_str))?;
    let mut yaw_deg = 0.0_f32;
    let mut time_fraction = 0.0_f32;
    let mut scale = 1.0_f32;
    let mut clip = None;
    let mut mirror_x = false;
    let mut depth_offset_m = 0.0_f32;
    let mut x_offset_m = 0.0_f32;
    let mut z_offset_m = 0.0_f32;
    for tok in opts_str.split(':').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "yaw" => {
                    yaw_deg = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid yaw {v:?}")))?;
                }
                "time" => {
                    time_fraction = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid time {v:?}")))?;
                }
                "scale" => {
                    scale = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid scale {v:?}")))?;
                }
                "clip" => clip = Some(v.to_string()),
                "mirror" => {
                    mirror_x = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes");
                }
                "depth" => {
                    depth_offset_m = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid depth {v:?}")))?;
                }
                "dx" => {
                    x_offset_m = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid dx {v:?}")))?;
                }
                "dz" => {
                    z_offset_m = v
                        .parse()
                        .map_err(|_| words.wrong(format!("invalid dz {v:?}")))?;
                }
                other => {
                    return Err(words.wrong(format!(
                        "unknown model modifier {other:?} (use yaw, time, scale, clip, mirror, depth, dx, dz)"
                    )));
                }
            }
        }
    }
    Ok(ReliefModelInput {
        mesh,
        clip,
        time_fraction,
        yaw_deg,
        scale,
        mirror_x,
        depth_offset_m,
        x_offset_m,
        z_offset_m,
    })
}

fn run_relief(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read_repeating(command, rest, &[]) {
        Ok(words) => words.envelope(command.name(), execute_relief(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn execute_relief(words: &Words) -> Answer {
    let models_arg = words.get("--models");
    let height_arg = words.get("--height");
    let from_normal_arg = words.get("--from-normal");
    let sources = usize::from(models_arg.is_some())
        + usize::from(height_arg.is_some())
        + usize::from(from_normal_arg.is_some());
    if sources == 0 {
        return Err(words.wrong("provide --models A.glb,..., --height H.png, or --from-normal N.png"));
    }
    if sources > 1 {
        return Err(words.wrong("choose only one of --models, --height, or --from-normal"));
    }

    let mut parsed_normal: Option<NormalImage> = None;
    let height_img = if let Some(csv) = models_arg {
        let (hw, hh) = match words.get("--height-size") {
            Some(s) => parse_size_pair(s, words, "--height-size")?,
            None => (1024, 512),
        };
        let gap = parse_f32_opt(words, "--gap")?.unwrap_or(0.14);
        let mut comp = ReliefCompressOptions::default();
        if let Some(a) = parse_f32_opt(words, "--alpha")? {
            comp.alpha = a;
        }
        if let Some(d) = parse_f32_opt(words, "--detail-boost")? {
            comp.detail_boost = d;
        }
        let mut inputs = Vec::new();
        for tok in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            inputs.push(parse_model_entry(tok, words)?);
        }
        models_to_relief_height(&inputs, hw, hh, gap, &comp)?
    } else if let Some(npath) = from_normal_arg {
        let nmap = NormalImage::read_png(Path::new(npath))?;
        let h = normal_map_to_height(&nmap);
        parsed_normal = Some(nmap);
        h
    } else {
        HeightImage::read_png16(Path::new(height_arg.unwrap()))?
    };

    let height_out = words.get("--height-out").map(Path::new);
    if let Some(hpath) = height_out {
        height_img.write_png16(hpath)?;
    }

    let mut out_json = json!({
        "height_size": [height_img.width, height_img.height],
        "height_out": height_out.map(shown),
    });
    let mut next = Vec::new();

    if let Some(out_str) = words.get("--out") {
        let out_path = Path::new(out_str);
        let maps_dir = words.get("--maps").map(Path::new);
        let mut apply = ReliefApplyOptions::default();
        if let Some(npath) = words.get("--normal-map") {
            apply.external_normal = Some(NormalImage::read_png(Path::new(npath))?);
        } else if let Some(nmap) = parsed_normal {
            apply.external_normal = Some(nmap);
        }
        if let Some(d) = parse_f32_opt(words, "--depth")? {
            apply.depth_mm = d;
        }
        if let Some(ds) = parse_f32_opt(words, "--displace-share")? {
            apply.displace_share = ds;
        }
        if let Some(ms) = words.number::<u32>("--map-size")? {
            apply.map_size = ms;
        }
        let surface_kind = words.get("--surface").unwrap_or("plate");
        let (mesh, report) = match surface_kind {
            "plate" => {
                let (nx, nz) = match words.get("--subdivs") {
                    Some(s) => parse_size_pair(s, words, "--subdivs")?,
                    None => (96, 64),
                };
                let surface = ReliefSurface::Plate {
                    width_m: parse_f32_opt(words, "--width")?.unwrap_or(1.2),
                    height_m: parse_f32_opt(words, "--band-height")?.unwrap_or(0.72),
                    thickness_m: parse_f32_opt(words, "--thickness")?.unwrap_or(0.08),
                    bevel_mm: 8.0,
                    subdivisions_x: nx,
                    subdivisions_z: nz,
                };
                build_relief_mesh(&height_img, &surface, &apply, maps_dir)?
            }
            "cylinder" => {
                let (nu, nv) = match words.get("--subdivs") {
                    Some(s) => parse_size_pair(s, words, "--subdivs")?,
                    None => (128, 56),
                };
                let r_bot = parse_f32_opt(words, "--radius")?.unwrap_or(0.22);
                let r_top = parse_f32_opt(words, "--top-radius")?.unwrap_or(r_bot);
                let surface = ReliefSurface::Cylinder {
                    bottom_radius_m: r_bot,
                    top_radius_m: r_top,
                    height_m: parse_f32_opt(words, "--band-height")?.unwrap_or(0.72),
                    band_margin_m: parse_f32_opt(words, "--margin")?.unwrap_or(0.045),
                    bevel_mm: 6.0,
                    subdivisions_u: nu,
                    subdivisions_v: nv,
                    tile_x: words.number::<u32>("--tile")?.unwrap_or(1),
                };
                build_relief_mesh(&height_img, &surface, &apply, maps_dir)?
            }
            "mesh" => {
                let target_path = words
                    .get("--target")
                    .ok_or_else(|| words.wrong("--surface mesh requires --target IN.glb"))?;
                let target = read(Path::new(target_path))?;
                apply_relief_to_mesh(&target, &height_img, &apply, maps_dir)?
            }
            other => {
                return Err(words.wrong(format!(
                    "unknown --surface {other:?} (use plate, cylinder, or mesh)"
                )));
            }
        };
        write(out_path, &mesh)?;
        let audit = check(&mesh, apply.map_size);
        let quality = triangle_quality(&mesh, None)?;
        out_json["file"] = json!(shown(out_path));
        out_json["surface"] = json!(surface_kind);
        out_json["relief"] = json!(report);
        out_json["check"] = json!(audit);
        out_json["triangle_quality"] = json!(quality);
        next.push(format!("rendom model check \"{}\"", shown(out_path)));
    } else if height_out.is_none() {
        return Err(words.wrong("provide --height-out PNG and/or --out GLB"));
    }

    Ok((out_json, next))
}
