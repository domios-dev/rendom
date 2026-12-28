use super::model::ERRORS;
use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::{Envelope, Error};
use rendom_model::{FromViewsMethod, FromViewsOptions, ViewsInOptions};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "views-in"],
        topic: "from-pictures",
        summary: "Cut a turnaround sheet on a plain background into calibrated orthographic views.",
        usage: "rendom model views-in SHEET.png --out DIR [--layout front,right,back,front_right,top] [--size N] [--height-m H] [--top-rot DEG] [--threshold F] [--no-fit-heights]",
        args: &[
            Arg {
                name: "<sheet>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Turnaround PNG on a plain chroma-key background (default #00FF00).",
            },
            Arg {
                name: "--out",
                value: "DIR",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Directory for cut views, masks and views-in.json.",
            },
            Arg {
                name: "--layout",
                value: "LIST",
                required: false,
                unit: "comma-separated view names",
                default: "front,right,back,front_right,top",
                about: "Ordered view names left-to-right, top-to-bottom.",
            },
            Arg {
                name: "--size",
                value: "N",
                required: false,
                unit: "pixels",
                default: "512",
                about: "Square output size for each calibrated view.",
            },
            Arg {
                name: "--height-m",
                value: "H",
                required: false,
                unit: "metres",
                default: "0.375",
                about: "Standing height of the subject in metres.",
            },
            Arg {
                name: "--top-rot",
                value: "DEG",
                required: false,
                unit: "degrees (0|90|180|270)",
                default: "180",
                about: "Clockwise rotation applied to the top view so -Y (front) points up.",
            },
            Arg {
                name: "--threshold",
                value: "F",
                required: false,
                unit: "0..1",
                default: "0.24",
                about: "Chroma-key green-excess threshold for border flood-fill.",
            },
            Arg {
                name: "--no-fit-heights",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Keep raw relative scales across views instead of normalizing heights.",
            },
        ],
        example: Example {
            command: "rendom model views-in turnaround.png --out views_in --size 128 --height-m 0.375",
            needs_gpu: false,
            expect: "calibrated views, masks and cross-view consistency report",
        },
        errors: ERRORS,
        next: "rendom model from-views views_in --out model.glb",
        needs_gpu: false,
        run: Action::Json(run_views_in),
    },
    Command {
        path: &["model", "from-views"],
        topic: "from-pictures",
        summary: "Build a closed, star-free static model from calibrated turnaround views.",
        usage: "rendom model from-views VIEWS_DIR --out OUT.glb [--method hull|skeleton] [--skeleton BODY.json] [--body-out FITTED.body.json] [--triangles N] [--resolution N] [--smooth N] [--roundness-mm MM] [--no-symmetric]",
        args: &[
            Arg {
                name: "<views-dir>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Directory produced by rendom model views-in.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Output closed .glb path.",
            },
            Arg {
                name: "--method",
                value: "MODE",
                required: false,
                unit: "hull|skeleton",
                default: "hull",
                about: "Shape reconstruction method: visual hull or silhouette-fitted skeleton volumes.",
            },
            Arg {
                name: "--skeleton",
                value: "BODY.json",
                required: false,
                unit: "path",
                default: "none",
                about: "Seed *.body.json skeleton file (required for --method skeleton).",
            },
            Arg {
                name: "--body-out",
                value: "BODY.json",
                required: false,
                unit: "path",
                default: "none",
                about: "Write the fitted *.body.json skeleton after optimization.",
            },
            Arg {
                name: "--triangles",
                value: "N",
                required: false,
                unit: "triangles",
                default: "12000",
                about: "Target triangle count after isotropic remeshing (0 keeps raw Surface Nets mesh).",
            },
            Arg {
                name: "--resolution",
                value: "N",
                required: false,
                unit: "voxels",
                default: "128",
                about: "Grid resolution along the longest axis.",
            },
            Arg {
                name: "--smooth",
                value: "N",
                required: false,
                unit: "passes",
                default: "8",
                about: "Taubin volume-preserving smoothing passes.",
            },
            Arg {
                name: "--roundness-mm",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "12",
                about: "Smooth intersection rounding radius for visual hull cross-sections.",
            },
            Arg {
                name: "--no-symmetric",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Disable left/right X symmetry enforcement.",
            },
        ],
        example: Example {
            command: "rendom model from-views views_in --out hull.glb --method hull --triangles 1200 --resolution 40",
            needs_gpu: false,
            expect: "closed mesh metrics and per-view silhouette IoU",
        },
        errors: ERRORS,
        next: "rendom model check hull.glb",
        needs_gpu: false,
        run: Action::Json(run_from_views),
    },
    Command {
        path: &["model", "raking"],
        topic: "from-pictures",
        summary: "Render a 2x2 diagnostic sheet under 4-side grazing raking light to verify normal direction.",
        usage: "rendom model raking IN.glb --out SHEET.png [--camera front|right|front_right|...] [--size N]",
        args: &[
            Arg {
                name: "<input>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Static GLB with maps.",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Output 2x2 raking-light PNG.",
            },
            Arg {
                name: "--camera",
                value: "NAME",
                required: false,
                unit: "camera",
                default: "front_right",
                about: "Orthographic inspection camera.",
            },
            Arg {
                name: "--size",
                value: "N",
                required: false,
                unit: "pixels",
                default: "512",
                about: "Size of each quadrant panel.",
            },
        ],
        example: Example {
            command: "rendom model raking painted.glb --out raking.png --camera front_right --size 256",
            needs_gpu: false,
            expect: "2x2 Left/Right/Top/Bottom grazing light sheet",
        },
        errors: ERRORS,
        next: "rendom model check painted.glb",
        needs_gpu: false,
        run: Action::Json(run_raking),
    },
    Command {
        path: &["model", "clean"],
        topic: "from-pictures",
        summary: "Clean and retopologize a raw heavy mesh into a closed, star-free surface near a triangle budget.",
        usage: "rendom model clean HEAVY.glb --out OUT.glb [--triangles N] [--resolution N] [--height-m H] [--refine-box X0,Y0,Z0,X1,Y1,Z1 ...]",
        args: &[
            Arg {
                name: "<heavy>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Raw heavy GLB source (may contain non-manifold edges or stars).",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Output closed .glb path.",
            },
            Arg {
                name: "--triangles",
                value: "N",
                required: false,
                unit: "triangles",
                default: "12000",
                about: "Target triangle count.",
            },
            Arg {
                name: "--resolution",
                value: "N",
                required: false,
                unit: "voxels",
                default: "96",
                about: "Initial voxel grid resolution along the longest axis.",
            },
            Arg {
                name: "--height-m",
                value: "H",
                required: false,
                unit: "metres",
                default: "none",
                about: "Optional target height in metres (centers X/Y and places base on Z = 0).",
            },
            Arg {
                name: "--refine-box",
                value: "X0,Y0,Z0,X1,Y1,Z1",
                required: false,
                unit: "metres",
                default: "none",
                about: "Repeatable 3D box (post-scaling) receiving watertight 2x edge-density local subdivision.",
            },
        ],
        example: Example {
            command: "rendom model clean heavy.glb --out clean.glb --triangles 1200 --resolution 40 --height-m 0.44",
            needs_gpu: false,
            expect: "closed manifold mesh metrics and surface projection error",
        },
        errors: ERRORS,
        next: "rendom model check clean.glb",
        needs_gpu: false,
        run: Action::Json(run_clean),
    },
];

fn run(index: usize, rest: &[String], answer: impl FnOnce(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    let repeat: &[&str] = if command.path == ["model", "clean"] {
        &["--refine-box"]
    } else {
        &[]
    };
    match Words::read_repeating(command, rest, repeat) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn run_views_in(rest: &[String]) -> Envelope {
    run(0, rest, |words| {
        let [sheet] = words.exactly("one turnaround PNG sheet")?;
        let out_dir = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output directory with --out"))?,
        );
        let mut opts = ViewsInOptions::default();
        if let Some(layout) = words.get("--layout") {
            opts.layout = layout
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if let Some(size) = words.number("--size")? {
            opts.size = size;
        }
        if let Some(h) = words.number("--height-m")? {
            opts.height_m = h;
        }
        if let Some(rot) = words.number("--top-rot")? {
            opts.top_rotation_deg = rot;
        }
        if let Some(th) = words.number("--threshold")? {
            opts.chroma_threshold = th;
        }
        opts.fit_heights = !words.has("--no-fit-heights");
        let manifest = rendom_model::views_in(Path::new(sheet), out_dir, &opts)?;
        Ok((
            json!({
                "manifest": shown(&out_dir.join("views-in.json")),
                "views": manifest.views.len(),
                "bounds_m": manifest.bounds_m,
                "consistency": manifest.consistency,
            }),
            vec![format!(
                "rendom model from-views {:?} --out model.glb --method hull",
                shown(out_dir)
            )],
        ))
    })
}

fn run_from_views(rest: &[String]) -> Envelope {
    run(1, rest, |words| {
        let [views_dir] = words.exactly("one views-in directory")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output .glb path with --out"))?,
        );
        let method = match words.get("--method").unwrap_or("hull") {
            "hull" => FromViewsMethod::Hull,
            "skeleton" => FromViewsMethod::Skeleton,
            other => {
                return Err(words.wrong(format!(
                    "unknown --method {other:?}; choose hull or skeleton"
                )));
            }
        };
        let mut opts = FromViewsOptions {
            method,
            ..FromViewsOptions::default()
        };
        if let Some(t) = words.number("--triangles")? {
            opts.target_triangles = t;
        }
        if let Some(r) = words.number("--resolution")? {
            opts.resolution = r;
        }
        if let Some(s) = words.number("--smooth")? {
            opts.smooth_passes = s;
        }
        if let Some(mm) = words.number::<f32>("--roundness-mm")? {
            opts.roundness_m = mm * 0.001;
        }
        opts.symmetric = !words.has("--no-symmetric");

        let (mesh, report) = match method {
            FromViewsMethod::Hull => rendom_model::from_views_hull(Path::new(views_dir), &opts)?,
            FromViewsMethod::Skeleton => {
                let skel = words
                    .get("--skeleton")
                    .ok_or_else(|| words.wrong("--method skeleton requires --skeleton BODY.json"))?;
                let body_out = words.get("--body-out").map(Path::new);
                let (m, rep, _) = rendom_model::from_views_skeleton(
                    Path::new(views_dir),
                    Path::new(skel),
                    &opts,
                    body_out,
                )?;
                (m, rep)
            }
        };
        rendom_model::write(out_path, &mesh)?;
        Ok((
            json!({
                "file": shown(out_path),
                "reconstruction": report,
            }),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_raking(rest: &[String]) -> Envelope {
    run(2, rest, |words| {
        let [input] = words.exactly("one input GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output .png path with --out"))?,
        );
        let camera = words.get("--camera").unwrap_or("front_right");
        let size = words.number("--size")?.unwrap_or(512_u32);
        let mesh = rendom_model::read(Path::new(input))?;
        rendom_model::raking_light_sheet(&mesh, camera, size, out_path)?;
        Ok((
            json!({
                "file": shown(out_path),
                "camera": camera,
                "panel_size": size,
            }),
            vec![format!("rendom model check {:?}", shown(Path::new(input)))],
        ))
    })
}

fn parse_box6(words: &Words, raw: &str) -> Result<[[f32; 3]; 2], Error> {
    let vals: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("invalid box {raw:?}; use X0,Y0,Z0,X1,Y1,Z1")))?;
    if vals.len() != 6 || vals.iter().any(|v| !v.is_finite()) {
        return Err(words.wrong(format!("invalid box {raw:?}; use X0,Y0,Z0,X1,Y1,Z1")));
    }
    Ok([
        [vals[0].min(vals[3]), vals[1].min(vals[4]), vals[2].min(vals[5])],
        [vals[0].max(vals[3]), vals[1].max(vals[4]), vals[2].max(vals[5])],
    ])
}

fn run_clean(rest: &[String]) -> Envelope {
    run(3, rest, |words| {
        let [input] = words.exactly("one raw heavy GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output .glb path with --out"))?,
        );
        let triangles = words.number("--triangles")?.unwrap_or(12_000_usize);
        let resolution = words.number("--resolution")?.unwrap_or(96_usize);
        let height_m = words.number("--height-m")?;
        let mut boxes = Vec::new();
        for (_, raw) in words.given().filter(|(f, _)| *f == "--refine-box") {
            boxes.push(parse_box6(words, raw)?);
        }
        let heavy = rendom_model::read(Path::new(input))?;
        let (clean, report) =
            rendom_model::clean_heavy_refined(&heavy, triangles, resolution, height_m, &boxes)?;
        rendom_model::write(out_path, &clean)?;
        Ok((
            json!({
                "file": shown(out_path),
                "clean": report,
            }),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}
