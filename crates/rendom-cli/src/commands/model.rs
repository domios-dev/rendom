use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_model::Limit;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const INPUT: Arg = Arg {
    name: "<input>",
    value: "",
    required: true,
    unit: "path",
    default: "none (required)",
    about: "Static GLB input.",
};
const OUT: Arg = Arg {
    name: "--out",
    value: "PATH",
    required: true,
    unit: "path",
    default: "none (required)",
    about: "Output path.",
};
const SIZE: Arg = Arg {
    name: "--size",
    value: "N",
    required: false,
    unit: "pixels",
    default: "2048",
    about: "Square atlas size.",
};
const SHARP: Arg = Arg {
    name: "--sharp",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Accept intentionally sharp edges and suppress the bevel suggestion.",
};
pub(super) const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.round",
        failure: Failure::Engine,
        when: "A model round could not be saved or restored.",
    },
    ErrorDoc {
        code: "model.function",
        failure: Failure::Engine,
        when: "A Slang formula wrapper could not be written.",
    },
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The input surface or selected operation is unsupported.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A model picture could not be encoded.",
    },
    ErrorDoc {
        code: "model.size",
        failure: Failure::Refused,
        when: "The resulting GLB exceeds 4 GiB.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "light"],
        topic: "workshop",
        summary: "Reduce the triangles of a static model and measure sampled silhouette error.",
        usage: "rendom model light IN.glb (--triangles N | --error MM) --out OUT.glb [--preview WIRE.png] [--error-picture PNG] [--planar | --mixed] [--bevel MM|worn] [--auto] [--resume MODEL.json] [--sharp]",
        args: &[
            INPUT,
            SHARP,
            Arg {
                name: "--auto",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Accept both triangle and error limits, and report which one stopped the pass.",
            },
            Arg {
                name: "--resume",
                value: "JSON",
                required: false,
                unit: "path",
                default: "none",
                about: "Resume settings from a previous output's .model.json. Command options override saved limits.",
            },
            Arg {
                name: "--error-picture",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Draw three worst sides and report deviation, triangles and slivers by region.",
            },
            Arg {
                name: "--bevel",
                value: "WIDTH",
                required: false,
                unit: "millimetres or worn",
                default: "off",
                about: "Bevel convex razor edges after reduction, for example 4mm or worn.",
            },
            Arg {
                name: "--triangles",
                value: "N",
                required: false,
                unit: "triangles",
                default: "none",
                about: "Desired triangle count.",
            },
            Arg {
                name: "--error",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "none",
                about: "Meshopt simplification error limit.",
            },
            Arg {
                name: "--mixed",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Retriangulate fitted flat regions and simplify the mixed surface within --error.",
            },
            Arg {
                name: "--planar",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Rebuild closed rectilinear surfaces as merged rectangles, within --error.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Write a wire comparison, original on the left.",
            },
            OUT,
        ],
        example: Example {
            command: "rendom model light meshes/stone.glb --triangles 400 --out light.glb",
            needs_gpu: false,
            expect: "triangle counts and silhouette measurement",
        },
        errors: ERRORS,
        next: "rendom model check light.glb",
        needs_gpu: false,
        run: Action::Json(run_light),
    },
    Command {
        path: &["model", "check"],
        topic: "workshop",
        summary: "Inspect geometry, UV overlap and texel density.",
        usage: "rendom model check IN.glb [--size N] [--against HEAVY.glb [--preview WIRE.png]] [--quality-picture PNG] [--sharp]",
        args: &[
            INPUT,
            SHARP,
            Arg {
                name: "--quality-picture",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Three views: yellow stars and sliver fans, red faces below 15 degrees.",
            },
            SIZE,
            Arg {
                name: "--against",
                value: "GLB",
                required: false,
                unit: "path",
                default: "none",
                about: "Compare the silhouette to a reference model in the same coordinates.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Write reference and input side by side.",
            },
        ],
        example: Example {
            command: "rendom model check meshes/stone.glb",
            needs_gpu: false,
            expect: "mesh geometry and UV report",
        },
        errors: ERRORS,
        next: "rendom guide meshes",
        needs_gpu: false,
        run: Action::Json(run_check),
    },
    Command {
        path: &["model", "unwrap"],
        topic: "textures",
        summary: "Pack unique UV islands and write a layout picture.",
        usage: "rendom model unwrap IN.glb --out OUT.glb --layout LAYOUT.png [--size N] [--padding N] [--focus MINX,MINY,MINZ,MAXX,MAXY,MAXZ[:SCALE]] [--downweight-underside]",
        args: &[
            INPUT,
            OUT,
            SIZE,
            Arg {
                name: "--layout",
                value: "PNG",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "UV layout image.",
            },
            Arg {
                name: "--padding",
                value: "N",
                required: false,
                unit: "pixels",
                default: "8",
                about: "Island padding at packing resolution.",
            },
            Arg {
                name: "--focus",
                value: "BOX[:SCALE]",
                required: false,
                unit: "metres",
                default: "none",
                about: "Repeatable 3D box (6 numbers, optional :SCALE, default 2.0) given higher texel density.",
            },
            Arg {
                name: "--downweight-underside",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Give downward-facing underside/belly surfaces fewer texels to save atlas area for visible parts.",
            },
        ],
        example: Example {
            command: "rendom model unwrap meshes/stone.glb --out uv.glb --layout layout.png --size 256",
            needs_gpu: false,
            expect: "chart count and texel density",
        },
        errors: ERRORS,
        next: "rendom model check uv.glb",
        needs_gpu: false,
        run: Action::Json(run_unwrap),
    },
    Command {
        path: &["model", "maps"],
        topic: "textures",
        summary: "Bake colour, normal, height, AO and reference maps from a mesh or distance formula.",
        usage: "rendom model maps HEAVY.glb UV.glb [--size N] --out OUT.glb --maps DIR [--padding N] | rendom model maps UV.glb --function NAME=FILE --origin X,Y,Z --out OUT.glb --maps DIR [--colour-function NAME] [--pattern-function NAME] [--size N] [--padding N]",
        args: &[
            INPUT,
            OUT,
            SIZE,
            Arg {
                name: "--function",
                value: "NAME=FILE",
                required: false,
                unit: "Slang function and file",
                default: "none",
                about: "Bake directly from this signed distance function on the GPU.",
            },
            Arg {
                name: "--origin",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "none",
                about: "Translation from mesh to formula coordinates. Use data.at from a standalone bake form.",
            },
            Arg {
                name: "--colour-function",
                value: "NAME",
                required: false,
                unit: "Slang function",
                default: "none",
                about: "Optional float3 NAME(float3 place) in the same file, returning linear RGB.",
            },
            Arg {
                name: "--pattern-function",
                value: "NAME",
                required: false,
                unit: "Slang function",
                default: "none",
                about: "Optional float3 NAME(float3 place) in the same file, returning a pattern position.",
            },
            Arg {
                name: "--maps",
                value: "DIR",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Directory for the atlas PNGs and their map metadata.",
            },
            Arg {
                name: "--padding",
                value: "N",
                required: false,
                unit: "pixels",
                default: "8",
                about: "Extend texels into unused atlas gutters.",
            },
        ],
        example: Example {
            command: "rendom model maps meshes/stone.glb uv.glb --out baked.glb --maps maps --size 256",
            needs_gpu: false,
            expect: "texture transfer distance and atlas coverage",
        },
        errors: ERRORS,
        next: "rendom scene mesh show baked.glb",
        needs_gpu: false,
        run: Action::Json(run_maps),
    },
    Command {
        path: &["model", "views"],
        topic: "textures",
        summary: "Write three, six, or eight orthographic templates with depth, normal, outline and mask images.",
        usage: "rendom model views IN.glb --out DIR [--size N] [--cameras 3|6|8] [--box X0,Y0,Z0,X1,Y1,Z1]",
        args: &[
            INPUT,
            OUT,
            SIZE,
            Arg {
                name: "--cameras",
                value: "N",
                required: false,
                unit: "3, 6, or 8",
                default: "6",
                about: "Fixed orthographic camera set (3 head front/right/left, 6 cardinal, or 8 adding diagonals).",
            },
            Arg {
                name: "--box",
                value: "X0,Y0,Z0,X1,Y1,Z1",
                required: false,
                unit: "metres",
                default: "full mesh bounds",
                about: "Optional tight 3D sub-box in metres for close-up detail templates (e.g. head).",
            },
        ],
        example: Example {
            command: "rendom model views meshes/stone.glb --out views --size 256",
            needs_gpu: false,
            expect: "view labels and a views.json manifest",
        },
        errors: ERRORS,
        next: "rendom guide models",
        needs_gpu: false,
        run: Action::Json(run_views),
    },
    Command {
        path: &["model", "paint"],
        topic: "textures",
        summary: "Import a painted atlas or blend validated painted views into colour and PBR detail maps.",
        usage: "rendom model paint IN.glb (--atlas PAINT.png | --view NAME=PAINT.png ...) --out OUT.glb [--size N] [--padding N] [--maps DIR] [--normal-view NAME=PNG ...] [--roughness-view NAME=PNG ...] [--height-view NAME=PNG ...] [--min-iou F] [--warp] [--delight] [--displace-mm MM] [--raking-sheet PNG]",
        args: &[
            INPUT,
            OUT,
            SIZE,
            Arg {
                name: "--atlas",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Painted atlas matching the layout. Its size defines the output.",
            },
            Arg {
                name: "--view",
                value: "NAME=PNG",
                required: false,
                unit: "view and path",
                default: "none",
                about: "Painted orthographic view. Repeat for up to eight named views.",
            },
            Arg {
                name: "--detail-manifest",
                value: "views.json",
                required: false,
                unit: "path",
                default: "none",
                about: "Manifest from rendom model views --box for high-resolution close-up --detail-view images.",
            },
            Arg {
                name: "--detail-view",
                value: "NAME=PNG",
                required: false,
                unit: "view and path",
                default: "none",
                about: "High-resolution close-up painted view matching --detail-manifest (repeatable).",
            },
            Arg {
                name: "--normal-view",
                value: "NAME=PNG",
                required: false,
                unit: "view and path",
                default: "none",
                about: "Optional generated normal view (high-frequency detail only; broad form stays from mesh).",
            },
            Arg {
                name: "--roughness-view",
                value: "NAME=PNG",
                required: false,
                unit: "view and path",
                default: "none",
                about: "Optional grayscale roughness view.",
            },
            Arg {
                name: "--height-view",
                value: "NAME=PNG",
                required: false,
                unit: "view and path",
                default: "none",
                about: "Optional grayscale height view.",
            },
            Arg {
                name: "--maps",
                value: "DIR",
                required: false,
                unit: "path",
                default: "none",
                about: "Write full PBR maps (colour, high-frequency normal, roughness, height, geometry AO) into DIR.",
            },
            Arg {
                name: "--min-iou",
                value: "F",
                required: false,
                unit: "0..1",
                default: "0.97",
                about: "Minimum outline IoU required per view when --maps or --warp is used.",
            },
            Arg {
                name: "--warp",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Repair small outline shifts by affine + smooth SDF warping before projection.",
            },
            Arg {
                name: "--delight",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Fit and remove low-frequency directional lighting baked into painted views.",
            },
            Arg {
                name: "--displace-mm",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "0",
                about: "Push real geometry along vertex normals where projected height is strong.",
            },
            Arg {
                name: "--raking-sheet",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Write a 2x2 four-side raking-light check sheet beside the painted model.",
            },
            Arg {
                name: "--padding",
                value: "N",
                required: false,
                unit: "pixels",
                default: "8",
                about: "Extend painted texels into unused atlas gutters.",
            },
        ],
        example: Example {
            command: "rendom model paint uv.glb --view front=views/front.png --view right=views/right.png --out painted.glb --size 256",
            needs_gpu: false,
            expect: "coverage and hole-fill counts",
        },
        errors: ERRORS,
        next: "rendom scene mesh show painted.glb",
        needs_gpu: false,
        run: Action::Json(run_paint),
    },
    Command {
        path: &["model", "library"],
        topic: "workshop",
        summary: "Export the bundled Slang primitives for bevelled boards, stone and turned parts.",
        usage: "rendom model library --out FILE.slang",
        args: &[OUT],
        example: Example {
            command: "rendom model library --out model-forms.slang",
            needs_gpu: false,
            expect: "path to the exported Slang library",
        },
        errors: ERRORS,
        next: "rendom guide models",
        needs_gpu: false,
        run: Action::Json(run_library),
    },
    Command {
        path: &["model", "relax"],
        topic: "workshop",
        summary: "Relax triangle positions and improve diagonals on an unpainted surface.",
        usage: "rendom model relax IN.glb --against SOURCE.glb --error MM --out OUT.glb [--passes N]",
        args: &[
            INPUT,
            OUT,
            Arg {
                name: "--against",
                value: "GLB",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Source surface for projection and the final displacement check.",
            },
            Arg {
                name: "--error",
                value: "MM",
                required: true,
                unit: "millimetres",
                default: "none (required)",
                about: "Sampled displacement budget.",
            },
            Arg {
                name: "--passes",
                value: "N",
                required: false,
                unit: "iterations",
                default: "3",
                about: "Number of tangential smoothing passes.",
            },
        ],
        example: Example {
            command: "rendom model relax meshes/stone.glb --against meshes/stone.glb --error 12 --passes 1 --out relaxed.glb",
            needs_gpu: false,
            expect: "moved vertex and edge flip counts",
        },
        errors: ERRORS,
        next: "rendom model check relaxed.glb",
        needs_gpu: false,
        run: Action::Json(run_relax),
    },
    Command {
        path: &["model", "restore"],
        topic: "workshop",
        summary: "Write a saved earlier light model to another GLB.",
        usage: "rendom model restore MODEL.json ROUND --out OUT.glb",
        args: &[OUT],
        example: Example {
            command: "rendom model restore light.model.json 1 --out earlier.glb",
            needs_gpu: false,
            expect: "restored round and model path",
        },
        errors: ERRORS,
        next: "rendom model check earlier.glb",
        needs_gpu: false,
        run: Action::Json(run_restore),
    },
    Command {
        path: &["model", "separate"],
        topic: "workshop",
        summary: "Separate closed sheets that touch at coincident edges or vertices.",
        usage: "rendom model separate IN.glb --out OUT.glb [--shift MM]",
        args: &[
            INPUT,
            OUT,
            Arg {
                name: "--shift",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "0.05",
                about: "Maximum displacement when splitting a touching sheet.",
            },
        ],
        example: Example {
            command: "rendom model separate meshes/stone.glb --out separate.glb",
            needs_gpu: false,
            expect: "separation distance and number of corrected positions",
        },
        errors: ERRORS,
        next: "rendom model check separate.glb",
        needs_gpu: false,
        run: Action::Json(run_separate),
    },
    Command {
        path: &["model", "even"],
        topic: "workshop",
        summary: "Split, collapse, flip and slide a closed mesh onto its source surface.",
        usage: "rendom model even IN.glb --triangles N --error MM --out OUT.glb [--adaptive] [--passes N] [--feature-angle DEG] [--function NAME=FILE --origin X,Y,Z]",
        args: &[
            INPUT,
            OUT,
            Arg {
                name: "--triangles",
                value: "N",
                required: true,
                unit: "triangles",
                default: "none (required)",
                about: "Set nominal spacing by the surface area.",
            },
            Arg {
                name: "--error",
                value: "MM",
                required: true,
                unit: "millimetres",
                default: "none (required)",
                about: "Sampled displacement allowed against the original.",
            },
            Arg {
                name: "--adaptive",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Use shorter edges around higher curvature.",
            },
            Arg {
                name: "--passes",
                value: "N",
                required: false,
                unit: "iterations",
                default: "10",
                about: "Number of split, collapse, flip and slide passes.",
            },
            Arg {
                name: "--feature-angle",
                value: "DEG",
                required: false,
                unit: "degrees",
                default: "50",
                about: "Dihedral angle that marks a feature curve.",
            },
            Arg {
                name: "--function",
                value: "NAME=FILE",
                required: false,
                unit: "Slang function and file",
                default: "none",
                about: "Project directly to a signed distance function on the GPU.",
            },
            Arg {
                name: "--origin",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "none",
                about: "Translation from mesh to function coordinates.",
            },
        ],
        example: Example {
            command: "rendom model even meshes/stone.glb --triangles 400 --error 90 --out even.glb",
            needs_gpu: false,
            expect: "mesh spacing and counts of splits, collapses and flips",
        },
        errors: ERRORS,
        next: "rendom model check even.glb",
        needs_gpu: false,
        run: Action::Json(run_even),
    },
    Command {
        path: &["model", "regions"],
        topic: "workshop",
        summary: "Fit and label flat and curved regions and show their shared borders.",
        usage: "rendom model regions IN.glb --out REGIONS.png [--error MM]",
        args: &[
            INPUT,
            OUT,
            Arg {
                name: "--error",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "6",
                about: "Tolerance used to fit flat regions.",
            },
        ],
        example: Example {
            command: "rendom model regions meshes/stone.glb --out regions.png",
            needs_gpu: false,
            expect: "labeled region image, extents and shared border counts",
        },
        errors: ERRORS,
        next: "rendom model light meshes/stone.glb --mixed --error 6 --out light.glb",
        needs_gpu: false,
        run: Action::Json(run_regions),
    },
];

fn run(index: usize, rest: &[String], answer: impl FnOnce(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read_repeating(
        command,
        rest,
        if command.path == ["model", "paint"] {
            &[
                "--view",
                "--detail-view",
                "--normal-view",
                "--roughness-view",
                "--height-view",
            ]
        } else if command.path == ["model", "unwrap"] {
            &["--focus"]
        } else {
            &[]
        },
    ) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn output<'a>(words: &'a Words, extension: &str) -> Result<&'a Path, Error> {
    let path = Path::new(
        words
            .get("--out")
            .ok_or_else(|| words.wrong("give an output path with --out"))?,
    );
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_none_or(|s| !s.eq_ignore_ascii_case(extension))
    {
        return Err(words.wrong(format!("--out needs a .{extension} path")));
    }
    Ok(path)
}

fn run_light(rest: &[String]) -> Envelope {
    run(0, rest, |words| {
        let saved = words
            .get("--resume")
            .map(Path::new)
            .map(rendom_model::read_round)
            .transpose()?;
        let mut settings = saved
            .as_ref()
            .map_or_else(rendom_model::Settings::default, |round| {
                rendom_model::Settings {
                    triangles: round.settings.triangles,
                    error_mm: round.settings.error_mm,
                    method: round.settings.method.clone(),
                    bevel: round.settings.bevel.clone(),
                    automatic: round.settings.automatic,
                }
            });
        let input = match (words.plain.as_slice(), saved.as_ref()) {
            ([], Some(round)) => round.source.as_path(),
            ([path], _) => Path::new(path),
            _ => return Err(words.wrong("give one source model or --resume MODEL.json")),
        };
        let path = if words.has("--out") {
            output(words, "glb")?
        } else {
            &saved
                .as_ref()
                .ok_or_else(|| words.wrong("give an output path with --out"))?
                .output
        };
        let triangles = words.number("--triangles")?;
        let error = words.number("--error")?;
        settings.automatic |= words.has("--auto");
        if triangles.is_some() || error.is_some() {
            settings.triangles = triangles.or(settings.triangles.filter(|_| settings.automatic));
            settings.error_mm = error.or(settings.error_mm.filter(|_| settings.automatic));
        }
        let limit = match (settings.triangles, settings.error_mm) {
            (Some(n), None) => Limit::Triangles(n),
            (None, Some(mm)) => Limit::Millimetres(mm),
            (Some(triangles), Some(millimetres)) if settings.automatic => Limit::Both {
                triangles,
                millimetres,
            },
            (None, None) if words.has("--bevel") || settings.bevel.is_some() => {
                Limit::Triangles(usize::MAX)
            }
            _ => {
                return Err(
                    words.wrong("choose --triangles N or --error MM (use --auto to pass both)")
                );
            }
        };
        if std::fs::canonicalize(input)
            .is_ok_and(|src| std::fs::canonicalize(path).is_ok_and(|dst| src == dst))
        {
            return Err(words.wrong("choose a separate output GLB to preserve the heavy source"));
        }
        let heavy = rendom_model::read(input)?;
        let history = rendom_model::History::open(path)?;
        let preview = words.get("--preview").map(Path::new);
        let mut next = vec![format!("rendom model check {:?}", shown(path))];
        if words.has("--mixed") && words.has("--planar") {
            return Err(words.wrong("choose --mixed or --planar"));
        }
        if words.has("--mixed") {
            settings.method = "mixed".into();
        } else if words.has("--planar") {
            settings.method = "planar".into();
        } else if settings.method.is_empty() {
            settings.method = "meshopt".into();
        }
        let (light, report) = if settings.method == "mixed" {
            let Limit::Millimetres(mm) = limit else {
                return Err(words.wrong("--mixed needs --error MM"));
            };
            let (mesh, report) = rendom_model::mixed(&heavy, mm)?;
            (
                mesh,
                json!({"method": "mixed", "input_triangles": heavy.triangles.len(), "mixed": report}),
            )
        } else if settings.method == "planar" {
            let Limit::Millimetres(mm) = limit else {
                return Err(words.wrong("--planar needs --error MM"));
            };
            let (mesh, report) = rendom_model::planar(&heavy, mm)?;
            (
                mesh,
                json!({"method": "planar", "input_triangles": heavy.triangles.len(), "planar": report}),
            )
        } else {
            let (mesh, report, measured) = match limit {
                Limit::Both {
                    triangles,
                    millimetres,
                } => {
                    let (mesh, report, measured) =
                        rendom_model::auto_light(&heavy, triangles, millimetres)?;
                    (mesh, report, Some(measured))
                }
                _ => {
                    let (mesh, report) = rendom_model::light(&heavy, limit)?;
                    (mesh, report, None)
                }
            };
            if report
                .requested_triangles
                .is_some_and(|n| report.output_triangles > n)
            {
                next.push("The triangle budget was limited by protected creases, borders or topology. Try a higher budget; for a rectilinear closed mesh try --planar --error MM. For an open or touching distance form, rebake at a cell size that resolves walls and separates shells.".into());
            }
            if report.output_slivers > report.input_slivers {
                next.push("Sliver count rose. Inspect the wire, or try --planar on straight boards or masonry.".into());
            }
            let mut answer = json!(report);
            answer["method"] = json!("meshopt");
            if let Some(mm) = measured {
                answer["sampled_error_mm"] = json!(mm);
            }
            (mesh, answer)
        };
        let mut report = report;
        if let Some(width) = words.get("--bevel") {
            settings.bevel = Some(width.to_owned());
        }
        let light = if let Some(width) = settings.bevel.as_deref() {
            let option = if width == "worn" {
                rendom_model::Bevel::Worn
            } else {
                let mm = width
                    .strip_suffix("mm")
                    .unwrap_or(width)
                    .parse::<f32>()
                    .map_err(|_| words.wrong("--bevel takes a width such as 4mm, or worn"))?;
                rendom_model::Bevel::Millimetres(mm)
            };
            let (mesh, bevel) = rendom_model::bevel(&light, option)?;
            report["bevel"] = json!(bevel);
            mesh
        } else {
            light
        };
        let error = if let Some(picture) = words.get("--error-picture") {
            let path = Path::new(picture);
            Some(
                json!({"file": shown(path), "samples": rendom_model::error_picture(&heavy, &light, path)?}),
            )
        } else {
            None
        };
        let silhouette = rendom_model::compare(&heavy, &light, preview)?;
        let edges = rendom_model::hard_edges(&light);
        if !words.has("--sharp")
            && let Some(warning) = edges.warning()
        {
            next.push(warning);
        }
        if settings.automatic {
            report["stop"] = json!(match settings.triangles {
                Some(target) if light.triangles.len() <= target => "triangle count",
                _ if report["retained_for_topology"].as_bool() == Some(true) => "topology or error",
                _ if settings.error_mm.is_some() => "error or protected edges",
                _ => "protected edges",
            });
        }
        let mut data = json!({"file": shown(path), "preview": preview.map(shown), "reduction": report,
            "silhouette": silhouette, "hard_edges": edges, "error_picture": error, "round": history.number});
        let state = history.write(input, settings, &light, data.clone())?;
        data["settings"] = json!(shown(&state));
        Ok((data, next))
    })
}

fn run_check(rest: &[String]) -> Envelope {
    run(1, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let size = words.number("--size")?.unwrap_or(2048_u32);
        if size == 0 {
            return Err(words.wrong("--size must be positive"));
        }
        let model = rendom_model::read_any(Path::new(input))?;
        let report = rendom_model::check(&model, size);
        let mut next = Vec::new();
        if !report.closed || report.turned_faces > 0 {
            next.push("Inspect open, touching or reversed faces before reducing this mesh.".into());
        }
        if report.slivers > 0 {
            next.push(
                "Check narrow triangles in the wire view at the intended screen size.".into(),
            );
        }
        if report.uv_faces != report.triangles
            || report.uv_overlap_pairs != 0
            || report.uv_outside_faces != 0
        {
            next.push("Generate a unique UV atlas before baking textures.".into());
        }
        if !words.has("--sharp")
            && let Some(warning) = report.hard_edges.warning()
        {
            next.push(warning);
            next.push(format!(
                "rendom model light {input:?} --error 1 --bevel 4mm --out bevelled.glb"
            ));
        }
        if next.is_empty() {
            next.push("Inspect the model in a scene under the intended lighting.".into());
        }
        let mut data = json!(report);
        let rig_audit = rendom_model::check_rig(&model);
        if let Some(ref rig) = rig_audit {
            let (_, rig_cures) = rig.fault_messages_and_cures(input);
            next.extend(rig_cures);
            if rig.hanging_cloth_detected {
                next.push(
                    "Hanging coat/skirt detected: for film motion, simulate this cloth with `rendom scene cloth` (see `rendom guide wind`) instead of rigid leg skinning."
                        .into(),
                );
            }
            data["skeleton"] = json!(rig);
        }
        let picture = words.get("--quality-picture").map(Path::new);
        let quality = rendom_model::triangle_quality(&model, picture)?;
        let mut verdict = rendom_model::judge_model(&model, &report, &quality, words.has("--sharp"));
        if let Some(ref rig) = rig_audit
            && rig.has_faults()
        {
            verdict.accepted = false;
            let (rig_reasons, rig_cures) = rig.fault_messages_and_cures(input);
            verdict.reasons.extend(rig_reasons);
            verdict.cures.extend(rig_cures);
        }
        if let Some(reference) = words.get("--against") {
            let heavy = rendom_model::read(Path::new(reference))?;
            let sil = rendom_model::compare(
                &heavy,
                &model,
                words.get("--preview").map(Path::new),
            )?;
            let place_str = sil
                .worst_place_m
                .map(|p| format!(" at ({:.3}, {:.3}, {:.3})", p[0], p[1], p[2]))
                .unwrap_or_default();
            if sil.exposed_backface_pct > 0.5 {
                verdict.accepted = false;
                verdict.reasons.push(format!(
                    "exposed back-facing/turned surface vs source ({:.1}% in {} view{})",
                    sil.exposed_backface_pct, sil.worst_view, place_str
                ));
            }
            if sil.missing_pixels_pct > 2.0 {
                verdict.accepted = false;
                verdict.reasons.push(format!(
                    "missing silhouette / through-hole vs source ({:.1}% in {} view{})",
                    sil.missing_pixels_pct, sil.worst_view, place_str
                ));
            }
            if sil.depth_recess_pct > 2.5 {
                verdict.accepted = false;
                verdict.reasons.push(format!(
                    "surface recessed/collapsed behind source ({:.1}% in {} view{})",
                    sil.depth_recess_pct, sil.worst_view, place_str
                ));
            }
            if sil.silhouette_iou_min < 0.90 {
                verdict.accepted = false;
                verdict.reasons.push(format!(
                    "silhouette outline mismatch vs source (min IoU {:.3} in {} view)",
                    sil.silhouette_iou_min, sil.worst_view
                ));
            }
            data["silhouette"] = json!(sil);
            let opened = rendom_model::check_opened_edges(&heavy, &model);
            if opened.opened_count > 0 {
                let place = opened
                    .places_m
                    .first()
                    .map(|p| format!(" at ({:.3}, {:.3}, {:.3})", p[0], p[1], p[2]))
                    .unwrap_or_default();
                verdict.accepted = false;
                verdict.reasons.push(format!(
                    "opened {} boundary edges not in source (source {}, candidate {}){place}",
                    opened.opened_count, opened.source_open_edges, opened.candidate_open_edges
                ));
            }
            data["opened_edges"] = json!(opened);
        } else if words.has("--preview") {
            return Err(words.wrong("--preview needs --against HEAVY.glb"));
        }
        data["triangle_quality"] = json!(quality);
        data["verdict"] = json!({
            "accepted": verdict.accepted,
            "summary": verdict.summary(),
            "reasons": verdict.reasons,
            "cures": verdict.cures,
        });
        if !verdict.accepted {
            let mut framed = vec![verdict.summary()];
            for cure in &verdict.cures {
                framed.push(format!("Cure: {cure}"));
            }
            if verdict.cures.is_empty()
                && let Some(advice) = verdict.next
            {
                framed.push(advice);
            }
            framed.extend(next);
            next = framed;
        }
        if let Some(picture) = picture {
            data["quality_picture"] = json!(shown(picture));
        }
        Ok((data, next))
    })
}

fn run_unwrap(rest: &[String]) -> Envelope {
    run(2, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = output(words, "glb")?;
        let layout = Path::new(
            words
                .get("--layout")
                .ok_or_else(|| words.wrong("give a layout image path with --layout"))?,
        );
        let source = rendom_model::read(Path::new(input))?;
        let size = words.number("--size")?.unwrap_or(2048);
        let padding = words.number("--padding")?.unwrap_or(8);
        let mut focus = Vec::new();
        for (_, raw) in words.given().filter(|(f, _)| *f == "--focus") {
            let (box_str, scale) = match raw.rsplit_once(':') {
                Some((b, s)) => (
                    b,
                    s.parse::<f32>()
                        .map_err(|_| words.wrong("bad --focus scale number"))?,
                ),
                None => (raw, 2.0_f32),
            };
            let bounds_m = parse_box6(words, box_str)?;
            focus.push(rendom_model::FocusBox {
                bounds_m,
                weight: scale,
            });
        }
        let weights = rendom_model::UnwrapWeights {
            focus,
            downweight_underside: words.has("--downweight-underside"),
        };
        let (mesh, atlas) =
            rendom_model::unwrap_weighted(&source, size, padding, layout, &weights)?;
        rendom_model::write(path, &mesh)?;
        Ok((
            json!({"file": shown(path), "layout": shown(layout), "atlas": atlas}),
            vec![format!(
                "rendom model check {:?} --size {size}",
                shown(path)
            )],
        ))
    })
}

fn run_maps(rest: &[String]) -> Envelope {
    run(3, rest, |words| {
        let path = output(words, "glb")?;
        let folder = Path::new(
            words
                .get("--maps")
                .ok_or_else(|| words.wrong("give a directory for the atlas images with --maps"))?,
        );
        let size = words.number("--size")?.unwrap_or(2048_u32);
        let padding = words.number("--padding")?.unwrap_or(8_u32);
        if padding > size / 16 {
            return Err(words.wrong("--padding must be at most one sixteenth of --size"));
        }
        let (mesh, output_maps) = if words.has("--function") {
            let [light] = words.exactly("one light model with UVs for a formula bake")?;
            let mesh = rendom_model::read(Path::new(light))?;
            let (mesh, report) = super::model_formula::bake(words, &mesh, size, padding, folder)?;
            (mesh, json!({"source": "formula", "formula": report}))
        } else {
            if ["--origin", "--colour-function", "--pattern-function"]
                .iter()
                .any(|flag| words.has(flag))
            {
                return Err(words.wrong("formula options require --function NAME=FILE"));
            }
            let [heavy, light] = words.exactly("the heavy source and the light model with UVs")?;
            let source = rendom_model::read(Path::new(heavy))?;
            let target = rendom_model::read(Path::new(light))?;
            let (mesh, report) = rendom_model::maps(&source, &target, size, padding, folder)?;
            (mesh, json!({"source": "mesh", "bake": report}))
        };
        rendom_model::write(path, &mesh)?;
        let mut result = output_maps;
        result["file"] = json!(shown(path));
        result["maps"] = json!(shown(folder));
        Ok((
            result,
            vec![format!("rendom scene mesh show {:?}", shown(path))],
        ))
    })
}

fn parse_box6(words: &Words, raw: &str) -> Result<[[f32; 3]; 2], Error> {
    let vals: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("invalid --box {raw:?}; use X0,Y0,Z0,X1,Y1,Z1")))?;
    if vals.len() != 6 || vals.iter().any(|v| !v.is_finite()) {
        return Err(words.wrong(format!("invalid --box {raw:?}; use X0,Y0,Z0,X1,Y1,Z1")));
    }
    Ok([
        [vals[0].min(vals[3]), vals[1].min(vals[4]), vals[2].min(vals[5])],
        [vals[0].max(vals[3]), vals[1].max(vals[4]), vals[2].max(vals[5])],
    ])
}

fn run_views(rest: &[String]) -> Envelope {
    run(4, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give a directory with --out"))?,
        );
        let mesh = rendom_model::read(Path::new(input))?;
        let size = words.number("--size")?.unwrap_or(2048_u32);
        let cameras = words.number("--cameras")?.unwrap_or(6_usize);
        let crop_box = match words.get("--box") {
            Some(raw) => Some(parse_box6(words, raw)?),
            None => None,
        };
        let views = rendom_model::render_views_in_box(&mesh, size, cameras, crop_box, path)?;
        Ok((json!({"views": views, "manifest": shown(&path.join("views.json")), "size": size, "cameras": cameras, "box": crop_box}),
            vec!["Paint the views without cropping or moving their silhouettes, then run rendom model paint.".into()]))
    })
}

fn parse_named_views<'a>(
    words: &'a Words,
    flag: &str,
) -> Result<BTreeMap<String, &'a Path>, Error> {
    let mut views = BTreeMap::new();
    for (_, value) in words.given().filter(|(f, _)| *f == flag) {
        let (name, image) = value
            .split_once('=')
            .filter(|(a, b)| !a.is_empty() && !b.is_empty())
            .ok_or_else(|| words.wrong(format!("give views as {flag} NAME=FILE.png")))?;
        if views.insert(name.to_owned(), Path::new(image)).is_some() {
            return Err(words.wrong(format!("{flag} {name} was given twice")));
        }
    }
    Ok(views)
}

fn run_paint(rest: &[String]) -> Envelope {
    run(5, rest, |words| {
        let [input] = words.exactly("one UV-mapped input model")?;
        let path = output(words, "glb")?;
        let mesh = rendom_model::read(Path::new(input))?;
        let views = parse_named_views(words, "--view")?;
        let detail_raw = parse_named_views(words, "--detail-view")?;
        let normal_views = parse_named_views(words, "--normal-view")?;
        let rough_views = parse_named_views(words, "--roughness-view")?;
        let height_views = parse_named_views(words, "--height-view")?;
        let padding = words.number("--padding")?.unwrap_or(8);
        let full_maps_mode = words.has("--maps")
            || words.has("--warp")
            || words.has("--delight")
            || words.has("--min-iou")
            || words.has("--displace-mm")
            || !detail_raw.is_empty()
            || !normal_views.is_empty()
            || !rough_views.is_empty()
            || !height_views.is_empty();

        if let Some(atlas) = words.get("--atlas") {
            if !views.is_empty() || words.has("--size") || full_maps_mode {
                return Err(words.wrong(
                    "choose --atlas (its PNG gives the size) or --view switches",
                ));
            }
            let (painted, report) = rendom_model::paint_atlas(&mesh, Path::new(atlas), padding)?;
            rendom_model::write(path, &painted)?;
            return Ok((
                json!({"file": shown(path), "paint": report}),
                vec![format!("rendom scene mesh show {:?}", shown(path))],
            ));
        }
        if views.is_empty() {
            return Err(words.wrong(
                "choose --atlas (its PNG gives the size) or one or more --view switches",
            ));
        }

        if full_maps_mode {
            let maps_dir = words
                .get("--maps")
                .map(Path::new)
                .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")));
            let mut opts = rendom_model::ViewMapsOptions::default();
            opts.atlas_size = words.number("--size")?.unwrap_or(1024);
            opts.padding = padding;
            opts.min_iou = words.number("--min-iou")?.unwrap_or(0.97);
            opts.allow_warp = words.has("--warp");
            opts.delight = words.has("--delight");
            opts.displace_mm = words.number("--displace-mm")?.unwrap_or(0.0);
            let mut detail_inputs = Vec::new();
            if !detail_raw.is_empty() {
                let manifest_path = words.get("--detail-manifest").ok_or_else(|| {
                    words.wrong("--detail-view requires --detail-manifest DIR/views.json")
                })?;
                let manifest = rendom_model::read_views_manifest(Path::new(manifest_path))?;
                for (name, img_path) in &detail_raw {
                    let (centre_m, metres_per_pixel) = manifest.get(name).copied().ok_or_else(|| {
                        words.wrong(format!("detail view {name:?} not found in {manifest_path}"))
                    })?;
                    detail_inputs.push(rendom_model::DetailViewInput {
                        name: name.clone(),
                        path: img_path,
                        centre_m,
                        metres_per_pixel,
                    });
                }
            }
            let (painted, report) = rendom_model::project_views_to_maps_with_details(
                &mesh,
                &views,
                &detail_inputs,
                &normal_views,
                &rough_views,
                &height_views,
                maps_dir,
                &opts,
            )?;
            rendom_model::write(path, &painted)?;
            if let Some(raking) = words.get("--raking-sheet") {
                rendom_model::raking_light_sheet(&painted, "front_right", 512, Path::new(raking))?;
            }
            return Ok((
                json!({"file": shown(path), "maps": shown(maps_dir), "view_maps": report}),
                vec![format!("rendom model check {:?}", shown(path))],
            ));
        }

        let (painted, report) = rendom_model::paint_views(
            &mesh,
            &views,
            words.number("--size")?.unwrap_or(2048),
            padding,
        )?;
        rendom_model::write(path, &painted)?;
        Ok((
            json!({"file": shown(path), "paint": report}),
            vec![format!("rendom scene mesh show {:?}", shown(path))],
        ))
    })
}

fn run_library(rest: &[String]) -> Envelope {
    run(6, rest, |words| {
        words.exactly::<0>("options only")?;
        let path = output(words, "slang")?;
        rendom_model::write_library(path)?;
        Ok((
            json!({"file": shown(path)}),
            vec!["rendom guide models".into()],
        ))
    })
}

fn run_relax(rest: &[String]) -> Envelope {
    run(7, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = output(words, "glb")?;
        let reference = words
            .get("--against")
            .ok_or_else(|| words.wrong("give a source model with --against"))?;
        let error = words
            .number("--error")?
            .ok_or_else(|| words.wrong("give an error limit with --error MM"))?;
        let iterations = words.number("--passes")?.unwrap_or(3);
        let model = rendom_model::read_any(Path::new(input))?;
        let source = rendom_model::read(Path::new(reference))?;
        let (mesh, report) = rendom_model::relax(&model, &source, error, iterations)?;
        rendom_model::write(path, &mesh)?;
        Ok((
            json!({"file": shown(path), "relax": report}),
            vec![format!("rendom model check {:?}", shown(path))],
        ))
    })
}

fn run_restore(rest: &[String]) -> Envelope {
    run(8, rest, |words| {
        let [state, number] = words.exactly("a settings file and round number")?;
        let round = number
            .parse()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| words.wrong("give a positive round number"))?;
        let path = output(words, "glb")?;
        let source = rendom_model::restore(Path::new(state), round, path)?;
        Ok((
            json!({"file": shown(path), "from": shown(&source), "round": round}),
            vec![format!("rendom model check {:?}", shown(path))],
        ))
    })
}

fn run_separate(rest: &[String]) -> Envelope {
    run(9, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = output(words, "glb")?;
        let shift = words.number("--shift")?.unwrap_or(0.05);
        let source = rendom_model::read(Path::new(input))?;
        let (mesh, report) = rendom_model::separate(&source, shift)?;
        rendom_model::write(path, &mesh)?;
        Ok((
            json!({"file": shown(path), "separate": report}),
            vec![format!("rendom model check {:?}", shown(path))],
        ))
    })
}

fn run_even(rest: &[String]) -> Envelope {
    run(10, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = output(words, "glb")?;
        let triangles = words
            .number("--triangles")?
            .ok_or_else(|| words.wrong("give a target with --triangles N"))?;
        let error_mm = words
            .number("--error")?
            .ok_or_else(|| words.wrong("give the displacement budget with --error MM"))?;
        let options = rendom_model::EvenOptions {
            triangles,
            error_mm,
            passes: words.number("--passes")?.unwrap_or(10),
            feature_angle_degrees: words.number("--feature-angle")?.unwrap_or(50.0),
            adaptive: words.has("--adaptive"),
        };
        let source = rendom_model::read(Path::new(input))?;
        let formula = words.has("--function");
        let (mesh, report) = if formula {
            super::model_formula::even(words, &source, options)?
        } else {
            if words.has("--origin") {
                return Err(words.wrong("--origin needs --function"));
            }
            rendom_model::even(&source, options, None)?
        };
        rendom_model::write(path, &mesh)?;
        Ok((
            json!({"file": shown(path), "even": report, "formula_projection": formula}),
            vec![format!(
                "rendom model check {:?} --against {input:?}",
                shown(path)
            )],
        ))
    })
}

fn run_regions(rest: &[String]) -> Envelope {
    run(11, rest, |words| {
        let [input] = words.exactly("one input model")?;
        let path = output(words, "png")?;
        let error = words.number("--error")?.unwrap_or(6.0);
        let mesh = rendom_model::read(Path::new(input))?;
        let regions = rendom_model::regions(&mesh, error)?;
        rendom_model::region_picture(&mesh, &regions, path)?;
        Ok((
            json!({"file": shown(path), "regions": regions.regions, "borders": regions.borders.len(), "fit_mm": error}),
            vec![format!(
                "rendom model light {input:?} --mixed --error {error} --out light.glb"
            )],
        ))
    })
}
