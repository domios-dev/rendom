//! Rigging workshop CLI commands:
//! - `rendom model rig`
//! - `rendom model joints show|move|rename|mirror|delete`
//! - `rendom model weights show|smooth|limit|assign|mirror|transfer`
//! - `rendom model bend`

use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::math::Vec3;
use rendom_core::{Envelope, Error, Failure};
use rendom_mesh::SkinMode;
use rendom_model::{
    AssignSelection, BendPreset, ClothSelection, PoseOverride, RigKind, RigOptions, SmoothRegion,
    check_rig, joints_delete, joints_mirror, joints_move, joints_rename, joints_show, read_any,
    render_bend_sheet, render_weights_heatmap, rig_mesh, weights_assign, weights_cloth,
    weights_limit, weights_mirror, weights_skin, weights_smooth, weights_transfer,
    write_skinned_glb,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.rig",
        failure: Failure::Refused,
        when: "The rig input, joint name, bone source, or weight option is invalid.",
    },
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The input GLB has no triangles or is unsupported.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB or diagnostic PNG could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A bend sheet or weight heatmap PNG could not be encoded.",
    },
];

const IN_ARG: Arg = Arg {
    name: "<input>",
    value: "",
    required: true,
    unit: "path",
    default: "none (required)",
    about: "Input GLB model.",
};

const OUT_GLB: Arg = Arg {
    name: "--out",
    value: "PATH",
    required: true,
    unit: "path",
    default: "none (required)",
    about: "Output rigged GLB path.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "rig"],
        topic: "rig",
        summary: "Bind any mesh with geodesic weights, name joints, check faults, and render a bend sheet.",
        usage: "rendom model rig IN.glb (--as human|quadruped|bird|hand | --bones FILE.body.json|SRC.glb) [--auto-fit] [--passes N] [--no-rename] [--bend PLATE.png] [--no-sheet] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--as",
                value: "KIND",
                required: false,
                unit: "human|quadruped|bird|hand",
                default: "none",
                about: "One-command mode: uses any sibling draft skeleton if present, else fits the built-in template, binds, names, checks, and writes a bend sheet.",
            },
            Arg {
                name: "--bones",
                value: "PATH",
                required: false,
                unit: "path",
                default: "none",
                about: "Skeleton source: a *.body.json spec or an existing rigged GLB whose skeleton is reused with clean geodesic weights.",
            },
            Arg {
                name: "--auto-fit",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Scale and pull the skeleton into IN.glb's bounds and interior before binding.",
            },
            Arg {
                name: "--passes",
                value: "N",
                required: false,
                unit: "iterations",
                default: "8",
                about: "Geodesic edge-only Laplacian weight smoothing passes.",
            },
            Arg {
                name: "--no-rename",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Keep original bone names instead of canonicalizing for retargeting.",
            },
            Arg {
                name: "--bend",
                value: "PNG",
                required: false,
                unit: "path",
                default: "<out>_bend.png when --as is set",
                about: "Write a 6-panel rest, weight-zone, bend, and worst-tear sheet.",
            },
            Arg {
                name: "--no-sheet",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Skip automatic bend sheet generation when --as is set.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model rig meshes/stone.glb --as human --out rigged.glb --bend bend.png",
            needs_gpu: false,
            expect: "skeleton source, rig check counts, bend sheet tear ratio, and remaining todo items",
        },
        errors: ERRORS,
        next: "rendom model check rigged.glb",
        needs_gpu: false,
        run: Action::Json(run_rig),
    },
    Command {
        path: &["model", "joints", "show"],
        topic: "rig",
        summary: "List joint hierarchy, world positions, outside-body flags, and retarget readiness.",
        usage: "rendom model joints show IN.glb",
        args: &[IN_ARG],
        example: Example {
            command: "rendom model joints show actor.glb",
            needs_gpu: false,
            expect: "joint list with parents, positions, sides, and matched retarget chains",
        },
        errors: ERRORS,
        next: "rendom model bend actor.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_joints_show),
    },
    Command {
        path: &["model", "joints", "move"],
        topic: "rig",
        summary: "Move a joint in world metres while keeping the rest-pose skin untorn.",
        usage: "rendom model joints move IN.glb NAME (--at X,Y,Z | --by DX,DY,DZ) [--reskin] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "joint name",
                default: "none (required)",
                about: "Name of the joint to move.",
            },
            Arg {
                name: "--at",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "none",
                about: "New absolute world position in engine axes.",
            },
            Arg {
                name: "--by",
                value: "DX,DY,DZ",
                required: false,
                unit: "metres",
                default: "none",
                about: "Relative world offset in engine axes.",
            },
            Arg {
                name: "--reskin",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Recompute geodesic skin weights around the updated skeleton.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model joints move actor.glb torso --by 0,0,0.05 --out moved.glb",
            needs_gpu: false,
            expect: "old/new joint positions and max rest-pose tear near 0 mm",
        },
        errors: ERRORS,
        next: "rendom model bend moved.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_joints_move),
    },
    Command {
        path: &["model", "joints", "rename"],
        topic: "rig",
        summary: "Rename joints explicitly or canonically (including nameless chains) for retargeting.",
        usage: "rendom model joints rename IN.glb [--canonical] [--as human|quadruped|bird|hand] [--map OLD=NEW ...] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--canonical",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Auto-map Mixamo, Blender, body-spec, and nameless bone_* chains to canonical names.",
            },
            Arg {
                name: "--as",
                value: "KIND",
                required: false,
                unit: "human|quadruped|bird|hand",
                default: "auto",
                about: "Archetype hint for canonical naming.",
            },
            Arg {
                name: "--map",
                value: "OLD=NEW",
                required: false,
                unit: "pair",
                default: "none",
                about: "Explicit rename pair (repeatable).",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model joints rename actor.glb --canonical --out named.glb",
            needs_gpu: false,
            expect: "renamed joint pairs and matched retarget chains",
        },
        errors: ERRORS,
        next: "rendom model joints show named.glb",
        needs_gpu: false,
        run: Action::Json(run_joints_rename),
    },
    Command {
        path: &["model", "joints", "mirror"],
        topic: "rig",
        summary: "Mirror joint positions across X=0 from one side to the other without tearing the rest pose.",
        usage: "rendom model joints mirror IN.glb --from L|R --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--from",
                value: "SIDE",
                required: true,
                unit: "L or R",
                default: "none (required)",
                about: "Source side to mirror from (L = +X, R = -X).",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model joints mirror actor.glb --from L --out mirrored.glb",
            needs_gpu: false,
            expect: "mirrored pair count and 0 mm rest tear",
        },
        errors: ERRORS,
        next: "rendom model check mirrored.glb",
        needs_gpu: false,
        run: Action::Json(run_joints_mirror),
    },
    Command {
        path: &["model", "joints", "delete"],
        topic: "rig",
        summary: "Delete a joint, reparent its children in place, and merge its weights into its parent.",
        usage: "rendom model joints delete IN.glb NAME --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "joint name",
                default: "none (required)",
                about: "Joint to remove.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model joints delete actor.glb head --out trimmed.glb",
            needs_gpu: false,
            expect: "merged target joint, reparented child count, and remaining joints",
        },
        errors: ERRORS,
        next: "rendom model check trimmed.glb",
        needs_gpu: false,
        run: Action::Json(run_joints_delete),
    },
    Command {
        path: &["model", "weights", "show"],
        topic: "rig",
        summary: "Audit skin weights and optionally render a weight-zone or single-bone heatmap PNG.",
        usage: "rendom model weights show IN.glb [--out HEATMAP.png] [--bone NAME]",
        args: &[
            IN_ARG,
            Arg {
                name: "--out",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Optional 3-view weight zone or single-bone heatmap PNG.",
            },
            Arg {
                name: "--bone",
                value: "NAME",
                required: false,
                unit: "joint name",
                default: "all zones",
                about: "Focus the heatmap on one bone's 0..1 influence.",
            },
        ],
        example: Example {
            command: "rendom model weights show actor.glb --out weights.png",
            needs_gpu: false,
            expect: "weight audit counts (unweighted, sums, L/R bleed, far verts) and optional PNG path",
        },
        errors: ERRORS,
        next: "rendom model bend actor.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_show),
    },
    Command {
        path: &["model", "weights", "smooth"],
        topic: "rig",
        summary: "Smooth skin weights along connected mesh edges without leaking across air gaps.",
        usage: "rendom model weights smooth IN.glb [--passes N] [--region BONE|X0,Y0,Z0,X1,Y1,Z1] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--passes",
                value: "N",
                required: false,
                unit: "iterations",
                default: "6",
                about: "Number of geodesic Laplacian passes.",
            },
            Arg {
                name: "--region",
                value: "SPEC",
                required: false,
                unit: "bone name or X0,Y0,Z0,X1,Y1,Z1",
                default: "whole mesh",
                about: "Restrict smoothing to one bone's region or a 3D box in metres.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights smooth actor.glb --passes 4 --out smooth.glb",
            needs_gpu: false,
            expect: "affected corners and normalized weight audit",
        },
        errors: ERRORS,
        next: "rendom model bend smooth.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_smooth),
    },
    Command {
        path: &["model", "weights", "limit"],
        topic: "rig",
        summary: "Prune small weights, clamp influences per corner, fix unweighted corners, and normalize sums to 1.",
        usage: "rendom model weights limit IN.glb [--max N] [--drop F] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--max",
                value: "N",
                required: false,
                unit: "1..4",
                default: "4",
                about: "Maximum bone influences per corner.",
            },
            Arg {
                name: "--drop",
                value: "F",
                required: false,
                unit: "weight",
                default: "0.01",
                about: "Drop weights smaller than this threshold before renormalizing.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights limit actor.glb --max 4 --drop 0.01 --out limited.glb",
            needs_gpu: false,
            expect: "zero unweighted corners and max sum error near 0",
        },
        errors: ERRORS,
        next: "rendom model check limited.glb",
        needs_gpu: false,
        run: Action::Json(run_weights_limit),
    },
    Command {
        path: &["model", "weights", "assign"],
        topic: "rig",
        summary: "Reassign a box, part, or stray bone patch onto a target bone in one command.",
        usage: "rendom model weights assign IN.glb --bone NAME [--box X0,Y0,Z0,X1,Y1,Z1] [--part PART] [--from-bone OLD] [--blend F] [--smooth N] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--bone",
                value: "NAME",
                required: true,
                unit: "joint name",
                default: "none (required)",
                about: "Target bone receiving the reassigned weight.",
            },
            Arg {
                name: "--box",
                value: "X0,Y0,Z0,X1,Y1,Z1",
                required: false,
                unit: "metres",
                default: "none",
                about: "Axis-aligned 3D selection box in engine axes.",
            },
            Arg {
                name: "--part",
                value: "NAME",
                required: false,
                unit: "part name",
                default: "none",
                about: "Select all corners belonging to this named mesh part or material.",
            },
            Arg {
                name: "--from-bone",
                value: "NAME",
                required: false,
                unit: "joint name",
                default: "none",
                about: "Move only weight currently held by this bone onto --bone (preserves other smooth weights).",
            },
            Arg {
                name: "--blend",
                value: "F",
                required: false,
                unit: "0..1",
                default: "1.0",
                about: "Reassignment strength (1.0 replaces completely).",
            },
            Arg {
                name: "--smooth",
                value: "N",
                required: false,
                unit: "iterations",
                default: "2",
                about: "Boundary edge-only smoothing passes after reassignment.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights assign actor.glb --bone pelvis --box -0.2,-0.2,0.0,0.2,0.2,0.5 --out fixed.glb",
            needs_gpu: false,
            expect: "reassigned corner count and clean weight audit",
        },
        errors: ERRORS,
        next: "rendom model bend fixed.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_assign),
    },
    Command {
        path: &["model", "weights", "mirror"],
        topic: "rig",
        summary: "Mirror skin weights across X=0 from one side to the other and remove left-right bleed.",
        usage: "rendom model weights mirror IN.glb --from L|R --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--from",
                value: "SIDE",
                required: true,
                unit: "L or R",
                default: "none (required)",
                about: "Source side to mirror weights from (L = +X, R = -X).",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights mirror actor.glb --from L --out mirrored.glb",
            needs_gpu: false,
            expect: "zero left-right bleed corners and normalized weights",
        },
        errors: ERRORS,
        next: "rendom model check mirrored.glb",
        needs_gpu: false,
        run: Action::Json(run_weights_mirror),
    },
    Command {
        path: &["model", "weights", "transfer"],
        topic: "rig",
        summary: "Transfer skeleton, clips, and surface-interpolated skin weights from a near mesh to a target mesh.",
        usage: "rendom model weights transfer IN.glb --from SRC.glb [--smooth N] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--from",
                value: "GLB",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Rigged source GLB to transfer skeleton, clips, and weights from.",
            },
            Arg {
                name: "--smooth",
                value: "N",
                required: false,
                unit: "iterations",
                default: "2",
                about: "Post-transfer geodesic smoothing passes on IN.glb.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights transfer far.glb --from actor.glb --out far_rigged.glb",
            needs_gpu: false,
            expect: "transferred joint/clip counts and surface distance in mm",
        },
        errors: ERRORS,
        next: "rendom model bend far_rigged.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_transfer),
    },
    Command {
        path: &["model", "bend"],
        topic: "rig",
        summary: "Render a 6-panel rest, skeleton, weight-zone, posed-bend, and worst-tear close-up sheet for any rig.",
        usage: "rendom model bend IN.glb [--preset auto|human|quadruped|bird|hand] [--pose JOINT=AXIS,DEG ...] --out PLATE.png",
        args: &[
            IN_ARG,
            Arg {
                name: "--preset",
                value: "KIND",
                required: false,
                unit: "auto|human|quadruped|bird|hand",
                default: "auto",
                about: "Bend pose preset.",
            },
            Arg {
                name: "--pose",
                value: "SPEC",
                required: false,
                unit: "JOINT=X|Y|Z,DEG",
                default: "none",
                about: "Custom joint rotation for panel 3 (repeatable, e.g. elbow_L=X,65).",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Output 1440x960 bend sheet PNG.",
            },
        ],
        example: Example {
            command: "rendom model bend actor.glb --out bend.png",
            needs_gpu: false,
            expect: "bend sheet PNG path, worst stretch ratio, and worst tear location",
        },
        errors: ERRORS,
        next: "rendom model check actor.glb",
        needs_gpu: false,
        run: Action::Json(run_bend),
    },
    Command {
        path: &["model", "weights", "skin"],
        topic: "rig",
        summary: "Switch a rigged model between linear-blend (`linear`) and dual-quaternion (`dual`) skinning.",
        usage: "rendom model weights skin IN.glb linear|dual --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "<mode>",
                value: "",
                required: true,
                unit: "linear|dual",
                default: "none (required)",
                about: "Skinning formula stored in the model file (`linear` stays bit-for-bit LBS; `dual` uses rigid dual quaternions).",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights skin actor.glb dual --out dual.glb",
            needs_gpu: false,
            expect: "previous and new skinning mode written to the model file",
        },
        errors: ERRORS,
        next: "rendom model bend dual.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_skin),
    },
    Command {
        path: &["model", "weights", "cloth"],
        topic: "rig",
        summary: "Weight hanging cloth strictly to hips, spine, chest, and thighs (never arms/hands), cutting welded arm-to-coat seams if present.",
        usage: "rendom model weights cloth IN.glb [--part NAME] [--box X0,Y0,Z0,X1,Y1,Z1] [--passes N] [--cloth-bones] [--drape] --out OUT.glb",
        args: &[
            IN_ARG,
            Arg {
                name: "--part",
                value: "NAME",
                required: false,
                unit: "part name",
                default: "auto-detected hanging cloth",
                about: "Restrict cloth weighting to one named part or material.",
            },
            Arg {
                name: "--box",
                value: "X0,Y0,Z0,X1,Y1,Z1",
                required: false,
                unit: "metres",
                default: "auto-detected hanging cloth",
                about: "Restrict cloth weighting to vertices inside this 3D box.",
            },
            Arg {
                name: "--passes",
                value: "N",
                required: false,
                unit: "iterations",
                default: "8",
                about: "Edge-only geodesic smoothing passes across the cloth surface.",
            },
            Arg {
                name: "--cloth-bones",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Add hanging coat-skirt cloth chains parented to pelvis for `rendom scene cloth` simulation.",
            },
            Arg {
                name: "--drape",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Symmetrically relax wind-blown or flared hanging cloth into a natural vertical heavy-wool drape at rest.",
            },
            OUT_GLB,
        ],
        example: Example {
            command: "rendom model weights cloth actor.glb --out clean.glb",
            needs_gpu: false,
            expect: "weld-cut summary if arm touched coat, zero arm-cloth bleed, bend stretch under 3x, and film cloth-sim note",
        },
        errors: ERRORS,
        next: "rendom model bend clean.glb --out bend.png",
        needs_gpu: false,
        run: Action::Json(run_weights_cloth),
    },
];

fn run(index: usize, rest: &[String], repeat: &[&str], answer: impl FnOnce(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read_repeating(command, rest, repeat) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn parse_vec3(words: &Words, flag: &str, text: &str) -> Result<Vec3, Error> {
    let nums: Vec<f32> = text
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|_| words.wrong(format!("{flag} expects X,Y,Z numbers, got {text:?}")))?;
    let [x, y, z]: [f32; 3] = nums
        .try_into()
        .map_err(|_| words.wrong(format!("{flag} expects 3 comma-separated numbers")))?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(words.wrong(format!("{flag} values must be finite")));
    }
    Ok([x, y, z])
}

fn parse_box6(words: &Words, flag: &str, text: &str) -> Result<[f32; 6], Error> {
    let nums: Vec<f32> = text
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|_| words.wrong(format!("{flag} expects X0,Y0,Z0,X1,Y1,Z1 numbers")))?;
    let arr: [f32; 6] = nums
        .try_into()
        .map_err(|_| words.wrong(format!("{flag} expects 6 comma-separated numbers")))?;
    if arr.iter().any(|v| !v.is_finite()) {
        return Err(words.wrong(format!("{flag} values must be finite")));
    }
    Ok(arr)
}

fn parse_side(words: &Words, text: &str) -> Result<bool, Error> {
    match text.trim().to_ascii_uppercase().as_str() {
        "L" | "LEFT" => Ok(true),
        "R" | "RIGHT" => Ok(false),
        _ => Err(words.wrong("--from expects L or R")),
    }
}

fn run_rig(rest: &[String]) -> Envelope {
    run(0, rest, &[], |words| {
        let [input] = words.exactly("one input GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let kind = match words.get("--as") {
            Some(s) => Some(RigKind::parse(s).ok_or_else(|| {
                words.wrong(format!("unknown --as {s:?}; choose human, quadruped, bird, or hand"))
            })?),
            None => None,
        };
        let bones_source = words.get("--bones").map(PathBuf::from);
        let passes = words.number::<u32>("--passes")?.unwrap_or(8);
        let bend_sheet = if let Some(b) = words.get("--bend") {
            Some(PathBuf::from(b))
        } else if kind.is_some() && !words.has("--no-sheet") {
            let stem = out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("rig");
            Some(out_path.with_file_name(format!("{stem}_bend.png")))
        } else {
            None
        };

        let input_path = Path::new(input);
        let mesh = read_any(input_path)?;
        let opts = RigOptions {
            bones_source,
            kind,
            auto_fit: words.has("--auto-fit"),
            smooth_passes: passes,
            canonical_rename: !words.has("--no-rename"),
            bend_sheet: bend_sheet.clone(),
        };
        let (rigged, report) = rig_mesh(input_path, &mesh, &opts)?;
        write_skinned_glb(out_path, &rigged)?;

        let mut next = report.todo.clone();
        next.push(format!("rendom model check {:?}", shown(out_path)));
        let data = json!({
            "file": shown(out_path),
            "bend_sheet": bend_sheet.as_deref().map(shown),
            "rig": report,
        });
        Ok((data, next))
    })
}

fn run_joints_show(rest: &[String]) -> Envelope {
    run(1, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let mesh = read_any(Path::new(input))?;
        let report = joints_show(&mesh)?;
        let mut next = Vec::new();
        if report.nameless_count > 0 {
            next.push(format!(
                "rendom model joints rename {input:?} --canonical --out named.glb"
            ));
        }
        if report.outside_body_count > 0 {
            next.push(format!(
                "Move outside joints inside the body with `rendom model joints move {input:?} NAME --by DX,DY,DZ --out fixed.glb`"
            ));
        }
        next.push(format!("rendom model bend {input:?} --out bend.png"));
        Ok((json!({"file": input, "joints": report}), next))
    })
}

fn run_joints_move(rest: &[String]) -> Envelope {
    run(2, rest, &[], |words| {
        let [input, name] = words.exactly("an input GLB and a joint name")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let at = words.get("--at").map(|s| parse_vec3(words, "--at", s)).transpose()?;
        let by = words.get("--by").map(|s| parse_vec3(words, "--by", s)).transpose()?;
        if at.is_some() == by.is_some() {
            return Err(words.wrong("give exactly one of --at X,Y,Z or --by DX,DY,DZ"));
        }
        let mut mesh = read_any(Path::new(input))?;
        let report = joints_move(&mut mesh, name, at, by, words.has("--reskin"))?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "move": report}),
            vec![format!("rendom model bend {:?} --out bend.png", shown(out_path))],
        ))
    })
}

fn run_joints_rename(rest: &[String]) -> Envelope {
    run(3, rest, &["--map"], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let canonical = words.has("--canonical");
        let kind = match words.get("--as") {
            Some(s) => Some(RigKind::parse(s).ok_or_else(|| {
                words.wrong(format!("unknown --as {s:?}; choose human, quadruped, bird, or hand"))
            })?),
            None => None,
        };
        let mut explicit = Vec::new();
        for (_, val) in words.given().filter(|(f, _)| *f == "--map") {
            let (old, new_name) = val
                .split_once('=')
                .filter(|(a, b)| !a.is_empty() && !b.is_empty())
                .ok_or_else(|| words.wrong("--map expects OLD=NEW"))?;
            explicit.push((old.to_owned(), new_name.to_owned()));
        }
        if !canonical && explicit.is_empty() {
            return Err(words.wrong("pass --canonical or at least one --map OLD=NEW"));
        }
        let mut mesh = read_any(Path::new(input))?;
        let report = joints_rename(&mut mesh, &explicit, canonical, kind)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "rename": report}),
            vec![format!("rendom model joints show {:?}", shown(out_path))],
        ))
    })
}

fn run_joints_mirror(rest: &[String]) -> Envelope {
    run(4, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let from_str = words
            .get("--from")
            .ok_or_else(|| words.wrong("give --from L or --from R"))?;
        let from_left = parse_side(words, from_str)?;
        let mut mesh = read_any(Path::new(input))?;
        let report = joints_mirror(&mut mesh, from_left)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "mirror": report}),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_joints_delete(rest: &[String]) -> Envelope {
    run(5, rest, &[], |words| {
        let [input, name] = words.exactly("an input GLB and a joint name")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let mut mesh = read_any(Path::new(input))?;
        let report = joints_delete(&mut mesh, name)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "delete": report}),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_weights_show(rest: &[String]) -> Envelope {
    run(6, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let mesh = read_any(Path::new(input))?;
        let audit = check_rig(&mesh).ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "model.rig",
                "this model has no skeleton",
                "rig it first with `rendom model rig IN.glb --as human --out OUT.glb`",
            )
        })?;
        let out_png = words.get("--out").map(Path::new);
        let focus = words.get("--bone");
        if let Some(p) = out_png {
            render_weights_heatmap(&mesh, p, focus)?;
        }
        let mut next = Vec::new();
        if audit.far_assigned_corners > 0
            && let (Some(bone), Some(b)) = (&audit.worst_far_bone, audit.worst_far_box)
        {
            next.push(format!(
                "rendom model weights assign {input:?} --bone TARGET --from-bone {bone} --box {:.3},{:.3},{:.3},{:.3},{:.3},{:.3} --out fixed.glb",
                b[0], b[1], b[2], b[3], b[4], b[5]
            ));
        }
        next.push(format!("rendom model bend {input:?} --out bend.png"));
        Ok((
            json!({
                "file": out_png.map(shown).unwrap_or_else(|| input.to_owned()),
                "heatmap": out_png.map(shown),
                "bone": focus,
                "weights": audit,
            }),
            next,
        ))
    })
}

fn run_weights_smooth(rest: &[String]) -> Envelope {
    run(7, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let passes = words.number::<u32>("--passes")?.unwrap_or(6);
        let region = match words.get("--region") {
            None => SmoothRegion::All,
            Some(spec) => {
                if spec.split(',').count() == 6 {
                    SmoothRegion::Box(parse_box6(words, "--region", spec)?)
                } else {
                    SmoothRegion::Bone(spec.to_owned())
                }
            }
        };
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_smooth(&mut mesh, passes, region)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "smooth": report}),
            vec![format!("rendom model bend {:?} --out bend.png", shown(out_path))],
        ))
    })
}

fn run_weights_limit(rest: &[String]) -> Envelope {
    run(8, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let max_k = words.number::<usize>("--max")?.unwrap_or(4);
        let drop = words.number::<f32>("--drop")?.unwrap_or(0.01);
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_limit(&mut mesh, max_k, drop)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "limit": report}),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_weights_assign(rest: &[String]) -> Envelope {
    run(9, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let bone = words
            .get("--bone")
            .ok_or_else(|| words.wrong("give a target bone with --bone NAME"))?;
        let box_aabb = words
            .get("--box")
            .map(|s| parse_box6(words, "--box", s))
            .transpose()?;
        let part_name = words.get("--part").map(str::to_owned);
        let from_bone = words.get("--from-bone").map(str::to_owned);
        let blend = words.number::<f32>("--blend")?.unwrap_or(1.0);
        let smooth = words.number::<u32>("--smooth")?.unwrap_or(2);
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_assign(
            &mut mesh,
            bone,
            AssignSelection {
                box_aabb,
                part_name,
                from_bone,
            },
            blend,
            smooth,
        )?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "assign": report}),
            vec![format!("rendom model bend {:?} --out bend.png", shown(out_path))],
        ))
    })
}

fn run_weights_mirror(rest: &[String]) -> Envelope {
    run(10, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let from_str = words
            .get("--from")
            .ok_or_else(|| words.wrong("give --from L or --from R"))?;
        let from_left = parse_side(words, from_str)?;
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_mirror(&mut mesh, from_left)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "mirror": report}),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_weights_transfer(rest: &[String]) -> Envelope {
    run(11, rest, &[], |words| {
        let [input] = words.exactly("one target GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let from_path = words
            .get("--from")
            .ok_or_else(|| words.wrong("give a rigged source with --from SRC.glb"))?;
        let smooth = words.number::<u32>("--smooth")?.unwrap_or(2);
        let mut target = read_any(Path::new(input))?;
        let source = read_any(Path::new(from_path))?;
        let report = weights_transfer(&mut target, &source, smooth)?;
        write_skinned_glb(out_path, &target)?;
        Ok((
            json!({"file": shown(out_path), "transfer": report}),
            vec![format!("rendom model bend {:?} --out bend.png", shown(out_path))],
        ))
    })
}

fn parse_pose_override(words: &Words, spec: &str) -> Result<PoseOverride, Error> {
    let (joint, rhs) = spec
        .split_once('=')
        .ok_or_else(|| words.wrong("--pose expects JOINT=X|Y|Z,DEG (e.g. elbow_L=X,60)"))?;
    let (ax_str, deg_str) = rhs
        .split_once(',')
        .ok_or_else(|| words.wrong("--pose expects JOINT=X|Y|Z,DEG"))?;
    let axis = match ax_str.trim().to_ascii_uppercase().as_str() {
        "X" => [1.0, 0.0, 0.0],
        "Y" => [0.0, 1.0, 0.0],
        "Z" => [0.0, 0.0, 1.0],
        "-X" => [-1.0, 0.0, 0.0],
        "-Y" => [0.0, -1.0, 0.0],
        "-Z" => [0.0, 0.0, -1.0],
        _ => return Err(words.wrong(format!("--pose axis {ax_str:?} must be X, Y, or Z"))),
    };
    let degrees: f32 = deg_str
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("--pose angle {deg_str:?} must be a number in degrees")))?;
    Ok(PoseOverride {
        joint: joint.trim().to_owned(),
        axis,
        degrees,
    })
}

fn run_bend(rest: &[String]) -> Envelope {
    run(12, rest, &["--pose"], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output PNG with --out PLATE.png"))?,
        );
        let preset = match words.get("--preset") {
            Some(s) => BendPreset::parse(s).ok_or_else(|| {
                words.wrong(format!(
                    "unknown --preset {s:?}; choose auto, human, quadruped, bird, or hand"
                ))
            })?,
            None => BendPreset::Auto,
        };
        let mut custom = Vec::new();
        for (_, val) in words.given().filter(|(f, _)| *f == "--pose") {
            custom.push(parse_pose_override(words, val)?);
        }
        let mesh = read_any(Path::new(input))?;
        let report = render_bend_sheet(&mesh, preset, &custom, out_path)?;
        Ok((
            json!({"file": shown(out_path), "bend": report}),
            vec![format!("rendom model check {input:?}")],
        ))
    })
}

fn run_weights_skin(rest: &[String]) -> Envelope {
    run(13, rest, &[], |words| {
        let [input, mode_str] = words.exactly("an input GLB and a mode (linear or dual)")?;
        let mode = SkinMode::parse(mode_str).ok_or_else(|| {
            words.wrong(format!(
                "unknown skin mode {mode_str:?}; choose `linear` or `dual`"
            ))
        })?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_skin(&mut mesh, mode)?;
        write_skinned_glb(out_path, &mesh)?;
        Ok((
            json!({"file": shown(out_path), "skin": report}),
            vec![format!("rendom model check {:?}", shown(out_path))],
        ))
    })
}

fn run_weights_cloth(rest: &[String]) -> Envelope {
    run(14, rest, &[], |words| {
        let [input] = words.exactly("one rigged GLB")?;
        let out_path = Path::new(
            words
                .get("--out")
                .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
        );
        let part_name = words.get("--part").map(str::to_owned);
        let box_aabb = words
            .get("--box")
            .map(|s| parse_box6(words, "--box", s))
            .transpose()?;
        let passes = words.number::<u32>("--passes")?.unwrap_or(8);
        let cloth_bones = words.has("--cloth-bones");
        let drape = words.has("--drape");
        let mut mesh = read_any(Path::new(input))?;
        let report = weights_cloth(
            &mut mesh,
            ClothSelection {
                part_name,
                box_aabb,
                cloth_bones,
                drape,
            },
            passes,
        )?;
        write_skinned_glb(out_path, &mesh)?;
        let mut next = report.todo.clone();
        next.push(format!("rendom model bend {:?} --out bend.png", shown(out_path)));
        Ok((json!({"file": shown(out_path), "cloth": report}), next))
    })
}
