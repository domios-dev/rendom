//! General rule-driven growth command: `rendom model grow`.

use super::model::ERRORS;
use super::words::Words;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::{Envelope, Error};
use rendom_model::{
    GrowSpec, grow_skeleton, outline_similarity_4views, preset_spec, read_any,
    skin_skeleton_to_glb, write_bones_json,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "grow"],
    topic: "workshop",
    summary: "Grow any branching or creeping skeleton from composable rules (.grow.json or --like) to clay GLB and rendom.bones/1.",
    usage: "rendom model grow [--like NAME] [--spec FILE] [--seed N] [--steps N] [--max-nodes N] [--bones FILE] [--compare GLB] [--no-surface] --out OUT.glb",
    args: &[
        Arg {
            name: "--like",
            value: "NAME",
            required: false,
            unit: "preset",
            default: "spruce",
            about: "Data preset over the general core: spruce, birch, ivy, roots, coral, antlers, spiral, crystal.",
        },
        Arg {
            name: "--spec",
            value: "FILE",
            required: false,
            unit: "path",
            default: "none",
            about: "Custom .grow.json rule specification (overrides --like).",
        },
        Arg {
            name: "--seed",
            value: "N",
            required: false,
            unit: "integer",
            default: "1",
            about: "Deterministic seed for individual variation.",
        },
        Arg {
            name: "--steps",
            value: "N",
            required: false,
            unit: "integer",
            default: "from spec",
            about: "Override growth step count.",
        },
        Arg {
            name: "--max-nodes",
            value: "N",
            required: false,
            unit: "nodes",
            default: "from spec",
            about: "Maximum skeleton node budget (e.g. 50000).",
        },
        Arg {
            name: "--bones",
            value: "FILE",
            required: false,
            unit: "path",
            default: "none",
            about: "Write unified rendom.bones/1 skeleton JSON alongside the GLB.",
        },
        Arg {
            name: "--compare",
            value: "GLB",
            required: false,
            unit: "path",
            default: "none",
            about: "Check 4-view silhouette IoU against another individual (warns if > 0.85 too alike).",
        },
        Arg {
            name: "--no-surface",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Omit the dark-clay obstacle surface (stone or ruin) from the output GLB.",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Output .glb path carrying rendom.foliage/1 wind attributes.",
        },
    ],
    example: Example {
        command: "rendom model grow --like spruce --seed 1 --out spruce.glb",
        needs_gpu: false,
        expect: "grows spruce skeleton from composable rules and writes spruce.glb",
    },
    errors: ERRORS,
    next: "rendom scene mesh add grown spruce.glb on=ground --by NAME",
    needs_gpu: false,
    run: Action::Json(run_grow),
}];

fn run_grow(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), do_grow(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn do_grow(words: &Words) -> Answer {
    if !words.plain.is_empty() {
        return Err(words.wrong("unexpected positional argument; use --like NAME or --spec FILE --out OUT.glb"));
    }
    let out = PathBuf::from(words.get("--out").ok_or_else(|| words.wrong("give --out OUT.glb"))?);
    let seed = words.number::<u64>("--seed")?.unwrap_or(1);
    let mut spec: GrowSpec = if let Some(sp) = words.get("--spec") {
        let raw = std::fs::read_to_string(sp)
            .map_err(|e| words.wrong(format!("cannot read --spec \"{sp}\": {e}")))?;
        let mut s: GrowSpec = serde_json::from_str(&raw)
            .map_err(|e| words.wrong(format!("invalid .grow.json \"{sp}\": {e}")))?;
        if words.has("--seed") {
            s.seed = seed;
        }
        s
    } else {
        let like = words.get("--like").unwrap_or("spruce");
        preset_spec(like, seed).ok_or_else(|| {
            words.wrong(format!(
                "unknown --like \"{like}\"; expected spruce, birch, ivy, roots, coral, antlers, spiral, crystal"
            ))
        })?
    };

    if let Some(st) = words.number::<usize>("--steps")? {
        spec.steps = st;
    }
    if let Some(mn) = words.number::<usize>("--max-nodes")? {
        spec.max_nodes = mn;
    }

    let skel = grow_skeleton(&spec);
    let rep = skin_skeleton_to_glb(&skel, &spec, &out, !words.has("--no-surface"))?;
    if let Some(bp) = words.get("--bones") {
        write_bones_json(&skel, &spec, Path::new(bp))?;
    }

    let mut data = json!(rep);
    if let Some(cmp_path) = words.get("--compare") {
        let a = read_any(&out)?;
        let b = read_any(Path::new(cmp_path))?;
        let iou = outline_similarity_4views(&a, &b);
        data["outline_similarity_4views"] = json!(iou);
        if iou > 0.85 {
            data["similarity_warning"] = json!(format!(
                "4-view outline IoU is {iou:.2} (> 0.85): individuals look too alike"
            ));
        }
    }

    let out_s = out.to_string_lossy().replace('\\', "/");
    Ok((
        data,
        vec![format!("rendom scene mesh add {} {out_s} on=ground --by NAME", spec.name)],
    ))
}
