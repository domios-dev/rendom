//! One Front Door CLI commands: `rendom model new|show|change|finish|put`.

use super::model::ERRORS;
use super::words::Words;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::{Envelope, Error};
use rendom_model::{
    ChangeOptions, FinishOptions, NewOptions, PutOptions, model_change, model_finish, model_new,
    model_put, model_show,
};
use serde_json::{Value, json};
use std::path::PathBuf;

type Answer = Result<(Value, Vec<String>), Error>;

const NAME_ARG: Arg = Arg {
    name: "<name>",
    value: "",
    required: true,
    unit: "name",
    default: "none (required)",
    about: "Short model name (stored under models/<name>/).",
};
const DIR_ARG: Arg = Arg {
    name: "--dir",
    value: "PATH",
    required: false,
    unit: "path",
    default: "models",
    about: "Root folder holding model workspaces.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "new"],
        topic: "workshop",
        summary: "Start a model folder from a file or short brief using the validated form rule.",
        usage: "rendom model new <name> [--from FILE] [--kind auto|parts|mesh|body|plant|pictures] [--brief TEXT] [--tool NAME] [--licence TEXT] [--seed N] [--dir PATH]",
        args: &[
            NAME_ARG,
            Arg {
                name: "--from",
                value: "FILE",
                required: false,
                unit: "path",
                default: "none",
                about: "Input .parts.json, .body.json, .glb, .slang, or reference picture (.png/.jpg).",
            },
            Arg {
                name: "--kind",
                value: "WAY",
                required: false,
                unit: "way",
                default: "auto",
                about: "Starting way: auto, parts, mesh, body, plant, or pictures.",
            },
            Arg {
                name: "--brief",
                value: "TEXT",
                required: false,
                unit: "text",
                default: "none",
                about: "Plain description of the thing (for example \"wooden cart\", \"vase with relief\", \"a birch\").",
            },
            Arg {
                name: "--tool",
                value: "NAME",
                required: false,
                unit: "text",
                default: "rendom",
                about: "Tool recorded in model provenance.",
            },
            Arg {
                name: "--licence",
                value: "TEXT",
                required: false,
                unit: "text",
                default: "own",
                about: "Licence recorded beside the model for audit.",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "1",
                about: "Seed for procedural plants or variation.",
            },
            DIR_ARG,
        ],
        example: Example {
            command: "rendom model new stool --brief \"wooden stool\"",
            needs_gpu: false,
            expect: "creates models/stool/ and builds work/current.glb",
        },
        errors: ERRORS,
        next: "rendom model show <name>",
        needs_gpu: false,
        run: Action::Json(run_new),
    },
    Command {
        path: &["model", "show"],
        topic: "workshop",
        summary: "Draw one big near, far, wire, and fault-marked sheet and print the next best step.",
        usage: "rendom model show <name> [--out PNG] [--dir PATH]",
        args: &[
            NAME_ARG,
            Arg {
                name: "--out",
                value: "PNG",
                required: false,
                unit: "path",
                default: "models/<name>/work/show.png",
                about: "Output diagnostic contact sheet PNG.",
            },
            DIR_ARG,
        ],
        example: Example {
            command: "rendom model show stool",
            needs_gpu: false,
            expect: "writes models/stool/work/show.png and reports triangles, faults, and next step",
        },
        errors: ERRORS,
        next: "rendom model change <name> ... or rendom model finish <name>",
        needs_gpu: false,
        run: Action::Json(run_show),
    },
    Command {
        path: &["model", "change"],
        topic: "workshop",
        summary: "Edit a model incrementally, keeping untouched maps or paint, with instant undo and scene sync.",
        usage: "rendom model change <name> [EDIT...] [--from FILE] [--paint PNG] [--view NAME=PNG] [--sheet PNG] [--normal PNG] [--relief PNG] [--depth MM] [--region NAME] [--undo [N]] [--dir PATH]",
        args: &[
            NAME_ARG,
            Arg {
                name: "[EDIT...]",
                value: "",
                required: false,
                unit: "key=value",
                default: "none",
                about: "Edits such as scale=1.2, bevel=4mm, yaw=90, seed=3, or leg.height=0.5.",
            },
            Arg {
                name: "--from",
                value: "FILE",
                required: false,
                unit: "path",
                default: "none",
                about: "Replace source file (.parts.json, .body.json, or .glb).",
            },
            Arg {
                name: "--paint",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Paint atlas PNG without rebuilding geometry.",
            },
            Arg {
                name: "--view",
                value: "NAME=PNG",
                required: false,
                unit: "view=path",
                default: "none",
                about: "Painted orthographic view (repeatable, e.g. front=front.png).",
            },
            Arg {
                name: "--sheet",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Botanical #00FF00 sheet for plant models.",
            },
            Arg {
                name: "--normal",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Normal map matching --sheet for plant models.",
            },
            Arg {
                name: "--relief",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Height or normal PNG to carve onto the current mesh.",
            },
            Arg {
                name: "--depth",
                value: "MM",
                required: false,
                unit: "millimetres",
                default: "12",
                about: "Relief depth in millimetres when using --relief.",
            },
            Arg {
                name: "--region",
                value: "NAME",
                required: false,
                unit: "name",
                default: "all",
                about: "Limit part edits to parts whose name contains NAME.",
            },
            Arg {
                name: "--undo",
                value: "N",
                required: false,
                unit: "revision",
                default: "previous",
                about: "Restore a previous revision snapshot from history.",
            },
            DIR_ARG,
        ],
        example: Example {
            command: "rendom model change stool scale=1.1",
            needs_gpu: false,
            expect: "updates work/current.glb, saves next history revision, and syncs linked scenes",
        },
        errors: ERRORS,
        next: "rendom model show <name>",
        needs_gpu: false,
        run: Action::Json(run_change),
    },
    Command {
        path: &["model", "finish"],
        topic: "workshop",
        summary: "Run all remaining checks and maps to produce film-ready near and far GLBs.",
        usage: "rendom model finish <name> [--near N] [--far N] [--maps N] [--sharp] [--dir PATH]",
        args: &[
            NAME_ARG,
            Arg {
                name: "--near",
                value: "N",
                required: false,
                unit: "triangles",
                default: "12000",
                about: "Near LOD triangle ceiling.",
            },
            Arg {
                name: "--far",
                value: "N",
                required: false,
                unit: "triangles",
                default: "2000",
                about: "Far LOD triangle ceiling.",
            },
            Arg {
                name: "--maps",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square texture atlas size for unwrap and map transfer.",
            },
            Arg {
                name: "--sharp",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Accept intentionally sharp edges.",
            },
            DIR_ARG,
        ],
        example: Example {
            command: "rendom model finish stool --near 12000 --far 2000",
            needs_gpu: false,
            expect: "writes models/stool/out/stool-near.glb, stool-far.glb, and report.json",
        },
        errors: ERRORS,
        next: "rendom model put <name> --scene scene.json --on ground",
        needs_gpu: false,
        run: Action::Json(run_finish),
    },
    Command {
        path: &["model", "put"],
        topic: "workshop",
        summary: "Place or update a model in a scene so later changes follow automatically.",
        usage: "rendom model put <name> --scene FILE [--as OBJ] [--at X,Y,Z] [--on NAME] [--yaw DEG] [--height M] [--lod near|far] [--by NAME] [--dir PATH]",
        args: &[
            NAME_ARG,
            Arg {
                name: "--scene",
                value: "FILE",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Target scene JSON file to update and link.",
            },
            Arg {
                name: "--as",
                value: "OBJ",
                required: false,
                unit: "name",
                default: "<name>",
                about: "Object name inside the scene.",
            },
            Arg {
                name: "--at",
                value: "X,Y,Z",
                required: false,
                unit: "metres",
                default: "none",
                about: "Explicit world placement in metres.",
            },
            Arg {
                name: "--on",
                value: "NAME",
                required: false,
                unit: "name",
                default: "ground",
                about: "Supporting surface relation when --at is omitted.",
            },
            Arg {
                name: "--yaw",
                value: "DEG",
                required: false,
                unit: "degrees",
                default: "none",
                about: "Heading around +Z in degrees.",
            },
            Arg {
                name: "--height",
                value: "M",
                required: false,
                unit: "metres",
                default: "from model",
                about: "Optional target height in metres.",
            },
            Arg {
                name: "--lod",
                value: "LOD",
                required: false,
                unit: "near or far",
                default: "near",
                about: "Which finished LOD to sync into the scene.",
            },
            Arg {
                name: "--by",
                value: "NAME",
                required: false,
                unit: "name",
                default: "model",
                about: "Author name recorded with the placement.",
            },
            DIR_ARG,
        ],
        example: Example {
            command: "rendom model put stool --scene scene.json --on ground",
            needs_gpu: false,
            expect: "copies GLB into scene meshes/ and links scene.json for auto-sync",
        },
        errors: ERRORS,
        next: "rendom frame --scene scene.json --at 0f --out preview.png",
        needs_gpu: false,
        run: Action::Json(run_put),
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

fn parse_vec3(s: &str, words: &Words) -> Result<[f32; 3], Error> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("expected X,Y,Z metres, got \"{s}\"")))?;
    if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
        return Err(words.wrong(format!("expected X,Y,Z metres, got \"{s}\"")));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn run_new(rest: &[String]) -> Envelope {
    run(0, rest, &[], |words| {
        let [name] = words.exactly("one model name")?;
        let seed = words.number::<u64>("--seed")?.unwrap_or(1);
        let opts = NewOptions {
            name: (*name).to_owned(),
            root: PathBuf::from(words.get("--dir").unwrap_or("models")),
            from: words.get("--from").map(PathBuf::from),
            kind: words.get("--kind").unwrap_or("auto").to_owned(),
            brief: words.get("--brief").map(str::to_owned),
            tool: words.get("--tool").map(str::to_owned),
            licence: words.get("--licence").map(str::to_owned),
            seed,
        };
        let rep = model_new(&opts)?;
        let next = vec![rep.next.clone()];
        Ok((json!(rep), next))
    })
}

fn run_show(rest: &[String]) -> Envelope {
    run(1, rest, &[], |words| {
        let [name] = words.exactly("one model name")?;
        let root = PathBuf::from(words.get("--dir").unwrap_or("models"));
        let out = words.get("--out").map(PathBuf::from);
        let rep = model_show(&root, name, out.as_deref())?;
        let next = vec![rep.next.clone()];
        Ok((json!(rep), next))
    })
}

fn run_change(rest: &[String]) -> Envelope {
    // Allow `--undo` either with a revision number or as a bare switch!
    let mut normalized: Vec<String> = Vec::with_capacity(rest.len());
    let mut undo_rev: Option<Option<u32>> = None;
    let mut i = 0;
    while i < rest.len() {
        if rest[i] == "--undo" {
            if let Some(next_tok) = rest.get(i + 1)
                && let Ok(n) = next_tok.parse::<u32>()
            {
                undo_rev = Some(Some(n));
                i += 2;
                continue;
            }
            undo_rev = Some(None);
            i += 1;
            continue;
        }
        normalized.push(rest[i].clone());
        i += 1;
    }

    run(2, &normalized, &["--view"], |words| {
        let Some((name, edits)) = words.plain.split_first() else {
            return Err(words.wrong("give a model name"));
        };
        let mut paint_views = Vec::new();
        for (flag, val) in words.given() {
            if flag == "--view" {
                let (k, p) = val.split_once('=').ok_or_else(|| words.wrong("--view expects NAME=PNG"))?;
                paint_views.push((k.trim().to_owned(), PathBuf::from(p.trim())));
            }
        }
        let depth = words.number::<f32>("--depth")?.unwrap_or(12.0);
        let opts = ChangeOptions {
            name: name.clone(),
            root: PathBuf::from(words.get("--dir").unwrap_or("models")),
            edits: edits.to_vec(),
            from: words.get("--from").map(PathBuf::from),
            paint_atlas: words.get("--paint").map(PathBuf::from),
            paint_views,
            sheet: words.get("--sheet").map(PathBuf::from),
            normal_sheet: words.get("--normal").map(PathBuf::from),
            relief: words.get("--relief").map(PathBuf::from),
            relief_depth_mm: depth,
            region: words.get("--region").map(str::to_owned),
            undo: undo_rev,
        };
        let rep = model_change(&opts)?;
        let next = vec![rep.next.clone()];
        Ok((json!(rep), next))
    })
}

fn run_finish(rest: &[String]) -> Envelope {
    run(3, rest, &[], |words| {
        let [name] = words.exactly("one model name")?;
        let near = words.number::<usize>("--near")?.unwrap_or(12_000);
        let far = words.number::<usize>("--far")?.unwrap_or(2_000);
        let map_size = words.number::<u32>("--maps")?.unwrap_or(1024);
        let opts = FinishOptions {
            name: (*name).to_owned(),
            root: PathBuf::from(words.get("--dir").unwrap_or("models")),
            near_triangles: near,
            far_triangles: far,
            map_size,
            sharp: words.has("--sharp"),
        };
        let rep = model_finish(&opts)?;
        let next = vec![rep.next.clone()];
        Ok((json!(rep), next))
    })
}

fn run_put(rest: &[String]) -> Envelope {
    run(4, rest, &[], |words| {
        let [name] = words.exactly("one model name")?;
        let scene = PathBuf::from(
            words
                .get("--scene")
                .ok_or_else(|| words.wrong("give --scene FILE"))?,
        );
        let at = words.get("--at").map(|s| parse_vec3(s, words)).transpose()?;
        let yaw = words.number::<f32>("--yaw")?;
        let height = words.number::<f32>("--height")?;
        let opts = PutOptions {
            name: (*name).to_owned(),
            root: PathBuf::from(words.get("--dir").unwrap_or("models")),
            scene,
            object: words.get("--as").map(str::to_owned),
            at,
            on: words.get("--on").map(str::to_owned),
            yaw,
            height,
            lod: words.get("--lod").unwrap_or("near").to_owned(),
            by: words.get("--by").unwrap_or("model").to_owned(),
        };
        let rep = model_put(&opts)?;
        let next = vec![rep.next.clone()];
        Ok((json!(rep), next))
    })
}
