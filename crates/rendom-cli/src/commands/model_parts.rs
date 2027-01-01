//! Parts-based model authoring and per-part formula fitting:
//! `rendom model make`, `rendom model part`, and `rendom model fit`.

use super::draw::open_gpu;
use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::math::Vec3;
use rendom_core::{Envelope, Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_form::{Options as FormOptions, Said, bake as bake_form, write_glb};
use rendom_mesh::{Material, Mesh, Part};
use rendom_model::{
    Axis, BallParams, BallPolyhedron, HeightImage, ModelSpec, PartSpec, Placement, Primitive,
    Relation, ReliefApplyOptions, Wear, bake_ball_leather_maps, bake_relief_maps_at, build_parts,
    check, compare, fit_part_mesh, parts_slang, read, read_parts_spec, triangle_quality, write,
    write_parts_spec,
};
use rendom_render::{Film, field::Field};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The parts spec or primitive parameters are invalid.",
    },
    ErrorDoc {
        code: "model.function",
        failure: Failure::Engine,
        when: "A Slang formula wrapper could not be compiled or evaluated.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB, JSON or Slang file could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A preview picture could not be encoded.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "make"],
        topic: "workshop",
        summary: "Build a star-free multi-part GLB from a parts spec.",
        usage: "rendom model make SPEC.parts.json --out OUT.glb [--preview WIRE.png] [--against HEAVY.glb] [--slang OUT.slang] [--maps DIR] [--uv-size N]",
        args: &[
            Arg {
                name: "<spec>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "JSON parts specification (*.parts.json).",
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
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Write a wire view (side-by-side when --against is given).",
            },
            Arg {
                name: "--against",
                value: "GLB",
                required: false,
                unit: "path",
                default: "none",
                about: "Optional heavy reference GLB for wire comparison and silhouette check.",
            },
            Arg {
                name: "--slang",
                value: "PATH",
                required: false,
                unit: "path",
                default: "none",
                about: "Write the matching Slang distance and colour functions from the same spec.",
            },
            Arg {
                name: "--maps",
                value: "DIR",
                required: false,
                unit: "path",
                default: "none",
                about: "Bake procedural surface maps (e.g. leather grain and stitches for Ball parts) into DIR and embed in the GLB.",
            },
            Arg {
                name: "--uv-size",
                value: "N",
                required: false,
                unit: "pixels",
                default: "spec or 2048",
                about: "Override atlas size used for UV padding and texel density.",
            },
        ],
        example: Example {
            command: "rendom model make chair.parts.json --out chair.glb --slang chair.slang --preview chair-wire.png",
            needs_gpu: false,
            expect: "triangle counts, part list, 0 stars, and clean UV density",
        },
        errors: ERRORS,
        next: "rendom model check chair.glb",
        needs_gpu: false,
        run: Action::Json(run_make),
    },
    Command {
        path: &["model", "part", "add"],
        topic: "workshop",
        summary: "Add or replace a named part in a parts spec.",
        usage: "rendom model part add SPEC.parts.json NAME KIND [--size X,Y,Z] [--radius R] [--height H] [--bevel MM] [--segments N] [--at X,Y,Z] [--lean X,Y] [--taper X,Y] [--bend DEG] [--rotate X,Y,Z] [--mirror X,Y,Z] [--wear MM] [--on TARGET] [--out OUT.glb] [--preview WIRE.png]",
        args: &[
            Arg {
                name: "<spec>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Parts JSON file (created if missing).",
            },
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "identifier",
                default: "none (required)",
                about: "Part name.",
            },
            Arg {
                name: "<kind>",
                value: "",
                required: true,
                unit: "board|post|cone|roof|knob|hewn|frame",
                default: "none (required)",
                about: "Direct primitive kind.",
            },
            Arg {
                name: "--size",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "0.2,0.2,0.2",
                about: "Full box dimensions for board/hewn or bottom/height for roof.",
            },
            Arg {
                name: "--top",
                value: "X,Y",
                required: false,
                unit: "metres",
                default: "half of bottom",
                about: "Top X,Y dimensions for roof.",
            },
            Arg {
                name: "--opening",
                value: "W,H",
                required: false,
                unit: "metres",
                default: "half of size",
                about: "Inner cut-out width,height for frame.",
            },
            Arg {
                name: "--corner-radius",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "25mm",
                about: "Rounded opening corner radius for frame.",
            },
            Arg {
                name: "--radius",
                value: "R",
                required: false,
                unit: "metres",
                default: "0.05",
                about: "Radius for post/cone/knob (or RX,RY,RZ for knob).",
            },
            Arg {
                name: "--top-radius",
                value: "R",
                required: false,
                unit: "metres",
                default: "0.02",
                about: "Top radius for cone.",
            },
            Arg {
                name: "--height",
                value: "H",
                required: false,
                unit: "metres",
                default: "0.4",
                about: "Height for post/cone/roof.",
            },
            Arg {
                name: "--bevel",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "0",
                about: "Edge bevel radius in mm (accepts suffix mm).",
            },
            Arg {
                name: "--segments",
                value: "N",
                required: false,
                unit: "count",
                default: "2",
                about: "Bevel segments (1 to 3).",
            },
            Arg {
                name: "--at",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "0,0,0",
                about: "Part centre in metres (or offset when --on is used).",
            },
            Arg {
                name: "--lean",
                value: "LX,LY",
                required: false,
                unit: "ratio",
                default: "0,0",
                about: "Shear along Z (x += LX*z, y += LY*z).",
            },
            Arg {
                name: "--taper",
                value: "TX,TY",
                required: false,
                unit: "scale",
                default: "1,1",
                about: "Top scale relative to bottom.",
            },
            Arg {
                name: "--bend",
                value: "DEG",
                required: false,
                unit: "degrees",
                default: "0",
                about: "Bend angle along Z.",
            },
            Arg {
                name: "--rotate",
                value: "X,Y,Z",
                required: false,
                unit: "degrees",
                default: "0,0,0",
                about: "Local Euler XYZ rotation in degrees.",
            },
            Arg {
                name: "--mirror",
                value: "AXES",
                required: false,
                unit: "x,y,z",
                default: "none",
                about: "Mirror axes, e.g. x or x,y.",
            },
            Arg {
                name: "--wear",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "off",
                about: "Seeded edge wear/chip amplitude in mm.",
            },
            Arg {
                name: "--on",
                value: "PART",
                required: false,
                unit: "part name",
                default: "none",
                about: "Place directly on top of an earlier named part.",
            },
            Arg {
                name: "--material",
                value: "ID",
                required: false,
                unit: "integer",
                default: "0",
                about: "Material ID tag for separating joints.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "none",
                about: "Optionally build and write the GLB immediately.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Optionally render a wire preview immediately.",
            },
        ],
        example: Example {
            command: "rendom model part add chair.parts.json seat board --size 0.59,0.538,0.096 --bevel 12mm --at 0,0,-0.022 --out chair.glb --preview chair.png",
            needs_gpu: false,
            expect: "updated parts spec and optional built GLB + preview",
        },
        errors: ERRORS,
        next: "rendom model make chair.parts.json --out chair.glb",
        needs_gpu: false,
        run: Action::Json(run_part_add),
    },
    Command {
        path: &["model", "part", "list"],
        topic: "workshop",
        summary: "List parts in a parts spec.",
        usage: "rendom model part list SPEC.parts.json",
        args: &[Arg {
            name: "<spec>",
            value: "",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Parts JSON file.",
        }],
        example: Example {
            command: "rendom model part list chair.parts.json",
            needs_gpu: false,
            expect: "list of parts and primitive kinds",
        },
        errors: ERRORS,
        next: "rendom model make chair.parts.json --out chair.glb",
        needs_gpu: false,
        run: Action::Json(run_part_list),
    },
    Command {
        path: &["model", "part", "remove"],
        topic: "workshop",
        summary: "Remove a named part from a parts spec.",
        usage: "rendom model part remove SPEC.parts.json NAME [--out OUT.glb]",
        args: &[
            Arg {
                name: "<spec>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Parts JSON file.",
            },
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "identifier",
                default: "none (required)",
                about: "Part name to remove.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "none",
                about: "Optionally rebuild GLB after removing the part.",
            },
        ],
        example: Example {
            command: "rendom model part remove chair.parts.json rail --out chair.glb",
            needs_gpu: false,
            expect: "updated parts spec",
        },
        errors: ERRORS,
        next: "rendom model make chair.parts.json --out chair.glb",
        needs_gpu: false,
        run: Action::Json(run_part_remove),
    },
    Command {
        path: &["model", "fit"],
        topic: "workshop",
        summary: "Bake and fit named Slang part functions into one GLB.",
        usage: "rendom model fit FILE.slang --parts A,B,... --box X0,Y0,Z0,X1,Y1,Z1 [--cell M] [--error MM] --out OUT.glb [--spec OUT.parts.json] [--preview WIRE.png] [--against HEAVY.glb]",
        args: &[
            Arg {
                name: "<file>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Slang file defining one distance function per named part.",
            },
            Arg {
                name: "--parts",
                value: "A,B,...",
                required: true,
                unit: "names",
                default: "none (required)",
                about: "Comma-separated Slang function names to bake and fit individually.",
            },
            Arg {
                name: "--box",
                value: "X0,Y0,Z0,X1,Y1,Z1",
                required: true,
                unit: "metres",
                default: "none (required)",
                about: "Bounding box in metres enclosing all parts.",
            },
            Arg {
                name: "--cell",
                value: "M",
                required: false,
                unit: "metres",
                default: "0.014",
                about: "Cell size in metres for per-part baking.",
            },
            Arg {
                name: "--error",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "4",
                about: "Maximum sampled error in mm for primitive fitting.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Output merged GLB path.",
            },
            Arg {
                name: "--spec",
                value: "PATH",
                required: false,
                unit: "path",
                default: "none",
                about: "Optionally save the fitted parts as a *.parts.json spec.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Optionally write a wire comparison preview.",
            },
            Arg {
                name: "--against",
                value: "GLB",
                required: false,
                unit: "path",
                default: "none",
                about: "Optional heavy reference GLB for wire comparison and silhouette check.",
            },
        ],
        example: Example {
            command: "rendom model fit chair-parts.slang --parts seat,front_leg_l,front_leg_r --box -0.4,-0.4,-0.6,0.4,0.4,0.6 --out chair-fit.glb --spec chair-fit.parts.json",
            needs_gpu: true,
            expect: "per-part primitive fit report, 0 stars, and merged GLB",
        },
        errors: ERRORS,
        next: "rendom model check chair-fit.glb",
        needs_gpu: true,
        run: Action::Json(run_fit),
    },
];

fn run(index: usize, rest: &[String], answer: impl FnOnce(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read_repeating(command, rest, &[]) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn need_flag<'a>(words: &'a Words, flag: &str) -> Result<&'a str, Error> {
    words
        .get(flag)
        .ok_or_else(|| words.wrong(format!("missing required {flag}")))
}

fn run_make(rest: &[String]) -> Envelope {
    run(0, rest, |words| {
        let [spec_arg] = words.exactly("a parts spec JSON")?;
        let spec_path = Path::new(spec_arg);
        let out_path = Path::new(need_flag(words, "--out")?);
        let mut spec = read_parts_spec(spec_path)?;
        if let Some(sz) = words.get("--uv-size") {
            let n: u32 = sz
                .parse()
                .map_err(|_| words.wrong("--uv-size must be a positive integer"))?;
            spec.uv_size = Some(n);
        }
        let (mut mesh, report) = build_parts(&spec)?;
        if let Some(maps_dir) = words.get("--maps") {
            let padding = (report.uv_size / 128).clamp(4, 12);
            if let Some(ball_part) = spec.parts.iter().find(|p| matches!(p.primitive, Primitive::Ball { .. }))
                && let Primitive::Ball {
                    radius_m,
                    polyhedron,
                    subdivisions,
                    seam_width_mm,
                    seam_depth_mm,
                    dome_mm,
                    frequency,
                    alt_material_id,
                } = ball_part.primitive
            {
                let params = BallParams {
                    radius_m,
                    polyhedron,
                    subdivisions,
                    seam_width_mm,
                    seam_depth_mm,
                    dome_mm,
                    frequency,
                    primary_material: ball_part.material_id,
                    alt_material: alt_material_id,
                };
                mesh = bake_ball_leather_maps(
                    &mesh,
                    &params,
                    ball_part.at_m,
                    ball_part.rotate_deg,
                    report.uv_size,
                    padding,
                    Path::new(maps_dir),
                )?;
            } else if let Some(rel_part) = spec
                .parts
                .iter()
                .find(|p| matches!(p.primitive, Primitive::Relief { .. }))
                && let Primitive::Relief {
                    ref height_png,
                    ref normal_png,
                    ref surface,
                    depth_mm,
                    macro_blur_px,
                } = rel_part.primitive
            {
                let himg = HeightImage::read_png16(Path::new(height_png))?;
                let ext_normal = match normal_png {
                    Some(np) => Some(rendom_model::NormalImage::read_png(Path::new(np))?),
                    None => None,
                };
                let relief_origin = report
                    .parts
                    .iter()
                    .find(|bp| bp.source_part == rel_part.name)
                    .map(|bp| {
                        [
                            0.5 * (bp.bounds_m[0][0] + bp.bounds_m[1][0]),
                            0.5 * (bp.bounds_m[0][1] + bp.bounds_m[1][1]),
                            0.5 * (bp.bounds_m[0][2] + bp.bounds_m[1][2]),
                        ]
                    })
                    .unwrap_or(rel_part.at_m);
                let mut leaf_normals = Vec::new();
                for lp in &spec.parts {
                    if let Primitive::Leaf {
                        ref height_png,
                        ref normal_png,
                        ..
                    } = lp.primitive
                        && let Some(np) = normal_png
                    {
                        let nmap = rendom_model::NormalImage::read_png(Path::new(np))?;
                        let lh = match height_png {
                            Some(hp) => HeightImage::read_png16(Path::new(hp))?,
                            None => rendom_model::normal_map_to_height(&nmap),
                        };
                        leaf_normals.push((lp.name.clone(), nmap, lh));
                    }
                }
                let mut opts = ReliefApplyOptions {
                    depth_mm,
                    macro_blur_px,
                    map_size: report.uv_size,
                    external_normal: ext_normal,
                    leaf_normals,
                    ..ReliefApplyOptions::default()
                };
                if let Some(m0) = spec.materials.first() {
                    opts.stone_colour = m0.colour;
                    opts.stone_roughness = m0.roughness;
                }
                mesh = bake_relief_maps_at(
                    &mesh,
                    &himg,
                    Some(surface),
                    relief_origin,
                    &opts,
                    Some(Path::new(maps_dir)),
                )?;
            }
        }
        write(out_path, &mesh)?;
        let audit = check(&mesh, report.uv_size);
        let quality = triangle_quality(&mesh, None)?;

        let mut slang_written = None;
        if let Some(slang_path) = words.get("--slang") {
            let fn_name: String = spec
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            let fn_name = if fn_name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
                fn_name
            } else {
                format!("m_{fn_name}")
            };
            let code = parts_slang(&spec, &fn_name);
            std::fs::write(slang_path, code).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "model.write",
                    format!("{slang_path}: {e}"),
                    "check the --slang output path",
                )
            })?;
            slang_written = Some(shown(Path::new(slang_path)));
        }

        let silhouette = if let Some(ref_path) = words.get("--against") {
            let heavy = read(Path::new(ref_path))?;
            Some(compare(
                &heavy,
                &mesh,
                words.get("--preview").map(Path::new),
            )?)
        } else {
            if let Some(preview) = words.get("--preview") {
                compare(&mesh, &mesh, Some(Path::new(preview)))?;
            }
            None
        };

        Ok((
            json!({
                "file": shown(out_path),
                "spec": shown(spec_path),
                "slang": slang_written,
                "preview": words.get("--preview").map(|p| shown(Path::new(p))),
                "parts": report,
                "check": audit,
                "triangle_quality": quality,
                "silhouette": silhouette,
            }),
            vec![format!("rendom model check \"{}\"", shown(out_path))],
        ))
    })
}

fn run_part_add(rest: &[String]) -> Envelope {
    run(1, rest, |words| {
        let [spec_arg, name, kind] =
            words.exactly("a parts spec JSON, part name, and primitive kind")?;
        let spec_path = Path::new(spec_arg);
        let name = name.to_string();
        let mut spec = if spec_path.exists() {
            read_parts_spec(spec_path)?
        } else {
            let model_name = spec_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .trim_end_matches(".parts")
                .to_string();
            ModelSpec {
                name: model_name,
                uv_size: Some(2048),
                uv_texels_per_metre: None,
                grain: None,
                materials: Vec::new(),
                parts: Vec::new(),
            }
        };

        let size = parse_vec3_opt(words, "--size")?.unwrap_or([0.2, 0.2, 0.2]);
        let primitive = match kind {
            "board" | "box" => Primitive::Board { size_m: size },
            "hewn" => Primitive::Hewn {
                size_m: size,
                seed: 1,
                chip_mm: parse_mm_opt(words, "--wear")?.unwrap_or(4.0),
            },
            "post" | "cylinder" => Primitive::Post {
                radius_m: parse_f32_opt(words, "--radius")?.unwrap_or(0.05),
                height_m: parse_f32_opt(words, "--height")?.unwrap_or(0.4),
                sides: 16,
            },
            "cone" => Primitive::Cone {
                bottom_radius_m: parse_f32_opt(words, "--radius")?.unwrap_or(0.06),
                top_radius_m: parse_f32_opt(words, "--top-radius")?.unwrap_or(0.02),
                height_m: parse_f32_opt(words, "--height")?.unwrap_or(0.4),
                sides: 16,
            },
            "roof" | "wedge" => {
                let top = parse_vec2_opt(words, "--top")?.unwrap_or([size[0] * 0.5, size[1] * 0.5]);
                let h = parse_f32_opt(words, "--height")?.unwrap_or(size[2]);
                Primitive::Roof {
                    bottom_m: [size[0], size[1]],
                    top_m: top,
                    height_m: h,
                }
            }
            "knob" | "sphere" => {
                let rad = if let Some(s) = words.get("--radius") {
                    if s.contains(',') {
                        parse_vec3_str(s, words, "--radius")?
                    } else {
                        let r: f32 = s
                            .parse()
                            .map_err(|_| words.wrong("--radius must be a positive number"))?;
                        [r; 3]
                    }
                } else {
                    [0.08; 3]
                };
                Primitive::Knob {
                    radius_m: rad,
                    segments: 4,
                }
            }
            "frame" => {
                let inner =
                    parse_vec2_opt(words, "--opening")?.unwrap_or([size[0] * 0.5, size[1] * 0.5]);
                let cr = parse_mm_opt(words, "--corner-radius")?.unwrap_or(25.0);
                Primitive::Frame {
                    outer_m: [size[0], size[1]],
                    inner_m: inner,
                    thickness_m: size[2],
                    outer_corner_mm: 0.0,
                    inner_corner_mm: cr,
                    corner_segments: 3,
                    opening_offset_m: [0.0, 0.0],
                }
            }
            "ball" => Primitive::Ball {
                radius_m: parse_f32_opt(words, "--radius")?.unwrap_or(0.11),
                polyhedron: BallPolyhedron::TruncatedIcosahedron,
                subdivisions: 5,
                seam_width_mm: 7.0,
                seam_depth_mm: 2.2,
                dome_mm: 3.2,
                frequency: 2,
                alt_material_id: Some(1),
            },
            other => {
                return Err(words.wrong(format!(
                    "unknown part kind {other:?} (use board, post, cone, roof, knob, hewn, frame, ball)"
                )));
            }
        };

        let mut part = PartSpec::board(name.clone(), [0.2; 3]);
        part.primitive = primitive;
        part.at_m = parse_vec3_opt(words, "--at")?.unwrap_or([0.0; 3]);
        part.rotate_deg = parse_vec3_opt(words, "--rotate")?.unwrap_or([0.0; 3]);
        part.bevel_mm = parse_mm_opt(words, "--bevel")?.unwrap_or(0.0);
        if let Some(s) = words.get("--segments") {
            part.bevel_segments = s
                .parse()
                .map_err(|_| words.wrong("--segments must be 1, 2 or 3"))?;
        }
        part.lean = parse_vec2_opt(words, "--lean")?.unwrap_or([0.0, 0.0]);
        part.taper = parse_vec2_opt(words, "--taper")?.unwrap_or([1.0, 1.0]);
        part.bend_deg = parse_f32_opt(words, "--bend")?.unwrap_or(0.0);
        if let Some(w_mm) = parse_mm_opt(words, "--wear")? {
            part.wear = Some(Wear {
                seed: 1,
                amount_mm: w_mm,
                frequency: 24.0,
            });
        }
        if let Some(m) = words.get("--mirror") {
            for tok in m.split(',') {
                match tok.trim().to_ascii_lowercase().as_str() {
                    "x" => part.mirror.push(Axis::X),
                    "y" => part.mirror.push(Axis::Y),
                    "z" => part.mirror.push(Axis::Z),
                    "" => {}
                    bad => {
                        return Err(
                            words.wrong(format!("unknown mirror axis {bad:?} (use x, y, z)"))
                        );
                    }
                }
            }
        }
        if let Some(target) = words.get("--on") {
            part.place = Some(Placement {
                relation: Relation::On,
                target: target.to_string(),
                gap_m: 0.0,
            });
        }
        if let Some(mid) = words.get("--material") {
            part.material_id = mid
                .parse()
                .map_err(|_| words.wrong("--material must be a non-negative integer"))?;
        }

        if let Some(existing) = spec.parts.iter_mut().find(|p| p.name == name) {
            *existing = part;
        } else {
            spec.parts.push(part);
        }
        write_parts_spec(spec_path, &spec)?;

        let mut built = None;
        if let Some(out) = words.get("--out") {
            let (mesh, report) = build_parts(&spec)?;
            write(Path::new(out), &mesh)?;
            if let Some(prev) = words.get("--preview") {
                compare(&mesh, &mesh, Some(Path::new(prev)))?;
            }
            built = Some(json!({
                "file": shown(Path::new(out)),
                "triangles": report.triangles,
                "part_count": report.part_count,
                "texels_per_metre": report.texels_per_metre,
            }));
        }

        Ok((
            json!({
                "spec": shown(spec_path),
                "part": name,
                "part_specs": spec.parts.len(),
                "built": built,
            }),
            vec![format!(
                "rendom model make \"{}\" --out model.glb",
                shown(spec_path)
            )],
        ))
    })
}

fn run_part_list(rest: &[String]) -> Envelope {
    run(2, rest, |words| {
        let [spec_arg] = words.exactly("a parts spec JSON")?;
        let spec_path = Path::new(spec_arg);
        let spec = read_parts_spec(spec_path)?;
        Ok((
            json!({
                "spec": shown(spec_path),
                "name": spec.name,
                "parts": spec.parts,
            }),
            vec![format!(
                "rendom model make \"{}\" --out model.glb",
                shown(spec_path)
            )],
        ))
    })
}

fn run_part_remove(rest: &[String]) -> Envelope {
    run(3, rest, |words| {
        let [spec_arg, name] = words.exactly("a parts spec JSON and part name")?;
        let spec_path = Path::new(spec_arg);
        let mut spec = read_parts_spec(spec_path)?;
        let before = spec.parts.len();
        spec.parts.retain(|p| p.name != name);
        if spec.parts.len() == before {
            return Err(words.wrong(format!("no part named {name:?} in {}", spec_path.display())));
        }
        write_parts_spec(spec_path, &spec)?;
        if let Some(out) = words.get("--out") {
            let (mesh, _) = build_parts(&spec)?;
            write(Path::new(out), &mesh)?;
        }
        Ok((
            json!({
                "spec": shown(spec_path),
                "removed": name,
                "remaining": spec.parts.len(),
            }),
            vec![format!(
                "rendom model make \"{}\" --out model.glb",
                shown(spec_path)
            )],
        ))
    })
}

fn run_fit(rest: &[String]) -> Envelope {
    run(4, rest, |words| {
        let [file_arg] = words.exactly("a Slang file")?;
        let file = Path::new(file_arg);
        let parts_csv = need_flag(words, "--parts")?;
        let box_str = need_flag(words, "--box")?;
        let out_path = Path::new(need_flag(words, "--out")?);
        let cell = parse_f32_opt(words, "--cell")?.unwrap_or(0.014);
        let error_mm = parse_f32_opt(words, "--error")?.unwrap_or(4.0);
        let bounds = parse_box(box_str, words)?;

        let names: Vec<String> = parts_csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if names.is_empty() {
            return Err(words.wrong("--parts must list at least one function name"));
        }

        let canonical_file = std::fs::canonicalize(file).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "model.function",
                format!("cannot open {}: {e}", file.display()),
                "check the Slang file path",
            )
        })?;
        let source = canonical_file
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .replace('\\', "/");
        let folder = canonical_file.parent().unwrap_or(Path::new("."));
        let scene = Scene::read(
            "model-fit.json",
            &json!({
                "schema":"rendom.scene/1", "name":"model_fit", "frame":[256,256], "seed":1,
                "objects":[], "looks":{},
                "shots":[{"name":"s1","from":0,"to":1,"camera":[{"at":0,"pos":[0,-5,0],"target":[0,0,0],"vfov":30}]}]
            })
            .to_string(),
        )?;
        let time = FilmTime {
            rate: FrameRate::new(24, 1)?,
            end: Tick(48000),
            strikes: Strikes::default(),
        };
        let film = Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        };
        let card = open_gpu()?;
        let tmp = tempfile::tempdir().map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.write",
                e.to_string(),
                "check temporary directory permissions",
            )
        })?;

        let mut fitted_specs = Vec::new();
        let mut fallback_meshes: Vec<(String, Mesh)> = Vec::new();
        let mut reports = Vec::new();

        for (idx, part_fn) in names.iter().enumerate() {
            let mut wrap = tempfile::Builder::new()
                .prefix("rendom_fit_")
                .suffix(".slang")
                .tempfile_in(tmp.path())
                .map_err(|e| {
                    Error::new(
                        Failure::Engine,
                        "model.function",
                        e.to_string(),
                        "check temporary directory",
                    )
                })?;
            write!(
                wrap,
                "import film;\n#include \"{source}\"\nFieldPoint film_distance(float3 place, FilmMoment moment) {{ FieldPoint found; found.object = 1; found.pattern_point = place; found.distance = {part_fn}(place); return found; }}\n"
            )
            .map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "model.function",
                    e.to_string(),
                    "check temporary directory",
                )
            })?;
            wrap.flush().ok();
            let mut field = Field::of_file(&card, film, wrap.path(), Tick(0))?;
            let mut ask = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
                Ok(field
                    .ask(places)?
                    .into_iter()
                    .map(|(distance, _)| Said {
                        distance,
                        ours: true,
                    })
                    .collect())
            };
            let mut opts = FormOptions::new(cell);
            opts.keep = 0.0;
            let baked = bake_form(&mut ask, bounds, &opts, &mut |_| {})?;
            let tmp_glb = tmp.path().join(format!("{part_fn}.glb"));
            let glb_bytes = write_glb(part_fn, &[baked.mesh], &rendom_form::Extras::default());
            std::fs::write(&tmp_glb, glb_bytes).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "model.write",
                    e.to_string(),
                    "check temp folder",
                )
            })?;
            let heavy_part = read(&tmp_glb)?;
            let (maybe_spec, part_mesh, rep) = fit_part_mesh(&heavy_part, part_fn, error_mm)?;
            if let Some(mut ps) = maybe_spec {
                ps.material_id = idx as u32;
                fitted_specs.push(ps);
            } else {
                fallback_meshes.push((part_fn.clone(), part_mesh));
            }
            reports.push(rep);
        }

        let model_name = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("fitted")
            .to_string();
        let full_spec = ModelSpec {
            name: model_name,
            uv_size: Some(2048),
            uv_texels_per_metre: None,
            grain: None,
            materials: Vec::new(),
            parts: fitted_specs,
        };
        if let Some(spec_out) = words.get("--spec") {
            write_parts_spec(Path::new(spec_out), &full_spec)?;
        }

        let mut merged = if !full_spec.parts.is_empty() {
            build_parts(&full_spec)?.0
        } else {
            Mesh {
                corners: Vec::new(),
                triangles: Vec::new(),
                parts: Vec::new(),
                materials: vec![Material::default()],
                pictures: Vec::new(),
                bounds,
                moments: Vec::new(),
                patterns: Vec::new(),
                skeleton: None,
                foliage: None,
                ignored: Vec::new(),
            }
        };
        for (pname, pm) in fallback_meshes {
            append_part_mesh(&mut merged, &pname, &pm);
        }
        write(out_path, &merged)?;
        let audit = check(&merged, 2048);
        let quality = triangle_quality(&merged, None)?;
        let silhouette = if let Some(ref_path) = words.get("--against") {
            let heavy = read(Path::new(ref_path))?;
            Some(compare(
                &heavy,
                &merged,
                words.get("--preview").map(Path::new),
            )?)
        } else {
            if let Some(preview) = words.get("--preview") {
                compare(&merged, &merged, Some(Path::new(preview)))?;
            }
            None
        };

        Ok((
            json!({
                "file": shown(out_path),
                "spec": words.get("--spec").map(|p| shown(Path::new(p))),
                "parts": reports,
                "check": audit,
                "triangle_quality": quality,
                "silhouette": silhouette,
            }),
            vec![format!("rendom model check \"{}\"", shown(out_path))],
        ))
    })
}

fn append_part_mesh(dst: &mut Mesh, name: &str, src: &Mesh) {
    let base_c = dst.corners.len() as u32;
    let first_t = dst.triangles.len() as u32;
    dst.corners.extend(src.corners.iter().copied());
    dst.triangles
        .extend(src.triangles.iter().map(|t| t.map(|i| i + base_c)));
    let mat_idx = dst.materials.len() as u32;
    dst.materials.push(Material {
        name: name.to_string(),
        ..Material::default()
    });
    dst.parts.push(Part {
        node: name.to_string(),
        material: mat_idx,
        first: first_t,
        count: src.triangles.len() as u32,
        cut: false,
    });
    let mut lo = dst.bounds[0];
    let mut hi = dst.bounds[1];
    for c in &src.corners {
        for k in 0..3 {
            lo[k] = lo[k].min(c.place[k]);
            hi[k] = hi[k].max(c.place[k]);
        }
    }
    dst.bounds = [lo, hi];
}

fn parse_f32_opt(words: &Words, flag: &str) -> Result<Option<f32>, Error> {
    let Some(s) = words.get(flag) else {
        return Ok(None);
    };
    let v: f32 = s
        .parse()
        .map_err(|_| words.wrong(format!("{flag} must be a finite number")))?;
    if !v.is_finite() {
        return Err(words.wrong(format!("{flag} must be a finite number")));
    }
    Ok(Some(v))
}

fn parse_mm_opt(words: &Words, flag: &str) -> Result<Option<f32>, Error> {
    let Some(s) = words.get(flag) else {
        return Ok(None);
    };
    let trimmed = s.strip_suffix("mm").unwrap_or(s);
    let v: f32 = trimmed
        .parse()
        .map_err(|_| words.wrong(format!("{flag} must be millimetres (e.g. 12mm)")))?;
    if !v.is_finite() || v < 0.0 {
        return Err(words.wrong(format!("{flag} must be a non-negative number")));
    }
    Ok(Some(v))
}

fn parse_vec2_opt(words: &Words, flag: &str) -> Result<Option<[f32; 2]>, Error> {
    let Some(s) = words.get(flag) else {
        return Ok(None);
    };
    let vals: Vec<f32> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok().filter(|x| x.is_finite()))
        .collect();
    if vals.len() != 2 {
        return Err(words.wrong(format!("{flag} must be X,Y")));
    }
    Ok(Some([vals[0], vals[1]]))
}

fn parse_vec3_str(s: &str, words: &Words, flag: &str) -> Result<Vec3, Error> {
    let vals: Vec<f32> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok().filter(|x| x.is_finite()))
        .collect();
    if vals.len() != 3 {
        return Err(words.wrong(format!("{flag} must be X,Y,Z")));
    }
    Ok([vals[0], vals[1], vals[2]])
}

fn parse_vec3_opt(words: &Words, flag: &str) -> Result<Option<Vec3>, Error> {
    let Some(s) = words.get(flag) else {
        return Ok(None);
    };
    Ok(Some(parse_vec3_str(s, words, flag)?))
}

fn parse_box(s: &str, words: &Words) -> Result<[Vec3; 2], Error> {
    let vals: Vec<f32> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok().filter(|x| x.is_finite()))
        .collect();
    if vals.len() != 6 {
        return Err(words.wrong("--box must be X0,Y0,Z0,X1,Y1,Z1"));
    }
    Ok([[vals[0], vals[1], vals[2]], [vals[3], vals[4], vals[5]]])
}
