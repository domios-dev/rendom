//! Botanical-sheet plant and tree CLI commands: `rendom model plant` and `rendom model tree`.

use super::model::ERRORS;
use super::words::Words;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::{Envelope, Error};
use rendom_model::{PlantKind, PlantOptions, SHEET_PROMPT_TEMPLATE, build_plant};
use serde_json::{Value, json};
use std::path::PathBuf;

type Answer = Result<(Value, Vec<String>), Error>;

const PLANT_ARGS: &[Arg] = &[
    Arg {
        name: "--kind",
        value: "KIND",
        required: false,
        unit: "habit",
        default: "olive (tree) or fern (plant)",
        about: "Plant habit: olive, broadleaf, birch, spruce, fir, larch, pine, rowan, fern, grass, or shrub.",
    },
    Arg {
        name: "--species",
        value: "TEXT",
        required: false,
        unit: "text",
        default: "from --kind",
        about: "Species label recorded in rendom.foliage/1 metadata (also infers --kind if omitted).",
    },
    Arg {
        name: "--sheet",
        value: "FILE",
        required: false,
        unit: "path",
        default: "procedural fallback",
        about: "Flat-lit #00FF00 chroma-key botanical sheet (.png or .jpg). Exact prompt template (replace <SPECIES>): \"Generate a clean botanical reference texture sheet of <SPECIES> on a completely solid, flat, uniform pure chroma-key green background (#00FF00, RGB 0,255,0), with flat even shadowless overcast studio lighting, zero cast shadows, orthographic straight-on view, and generous pure #00FF00 space separating every item: Top row: 4 to 6 individual leaves or needle sprays (front and underside); Middle row: 2 distinct non-overlapping leafy twigs with woody stems; Bottom row: 1 large crisp straight-edged rectangular close-up swatch of furrowed <SPECIES> bark with no perspective and even shadowless light. Pure botanical macro photography style, sharp natural detail, no text, no labels, no borders, no shadows, pure #00FF00 background everywhere outside the specimens.\"",
    },
    Arg {
        name: "--normal",
        value: "FILE",
        required: false,
        unit: "path",
        default: "derived from sheet",
        about: "Optional normal map matching --sheet (DirectX X auto-flipped to OpenGL unless --normal-opengl).",
    },
    Arg {
        name: "--normal-opengl",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Keep --normal X channel as-is (already OpenGL tangent space).",
    },
    Arg {
        name: "--seed",
        value: "N",
        required: false,
        unit: "integer",
        default: "1",
        about: "Deterministic variation seed (different seeds make unique individuals).",
    },
    Arg {
        name: "--age",
        value: "F",
        required: false,
        unit: "0..1",
        default: "0.65",
        about: "Age from sapling (0) to ancient gnarled/flat-topped (1).",
    },
    Arg {
        name: "--height",
        value: "M",
        required: false,
        unit: "metres",
        default: "from kind and age",
        about: "Target plant or tree height in metres.",
    },
    Arg {
        name: "--lean",
        value: "DEG",
        required: false,
        unit: "degrees",
        default: "0",
        about: "Slope lean angle at root base (trunk curves phototropically upward).",
    },
    Arg {
        name: "--bare-trunk",
        value: "F",
        required: false,
        unit: "0..0.75",
        default: "0.28",
        about: "Lower trunk fraction stripped to broken bare stubs (higher for dense forest interiors).",
    },
    Arg {
        name: "--sag",
        value: "F",
        required: false,
        unit: "0..1",
        default: "0.35",
        about: "Branch age sag factor for conifers and weeping boughs.",
    },
    Arg {
        name: "--tip-up",
        value: "F",
        required: false,
        unit: "0..1",
        default: "0.45",
        about: "Upward J-hook tip sweep for spruce and fir branches.",
    },
    Arg {
        name: "--crown-flat",
        value: "F",
        required: false,
        unit: "0..1",
        default: "0.2",
        about: "Crown dome flattening for old stone pine and veteran trees.",
    },
    Arg {
        name: "--snow",
        value: "F",
        required: false,
        unit: "0..1",
        default: "0",
        about: "Snow load increasing bough droop.",
    },
    Arg {
        name: "--dead",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Build a barkless silvered dead snag with broken skeletal stubs and no foliage.",
    },
    Arg {
        name: "--fallen",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Tip the tree horizontally onto Z=0 as a fallen trunk.",
    },
    Arg {
        name: "--out",
        value: "PATH",
        required: true,
        unit: "path",
        default: "none (required)",
        about: "Output .glb path carrying rendom.foliage/1 wind attributes and branch metadata.",
    },
];

const USAGE_SUFFIX: &str = "[--kind KIND] [--species TEXT] [--sheet FILE] [--normal FILE] [--normal-opengl] [--seed N] [--age F] [--height M] [--lean DEG] [--bare-trunk F] [--sag F] [--tip-up F] [--crown-flat F] [--snow F] [--dead] [--fallen] --out OUT.glb";

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["model", "plant"],
        topic: "workshop",
        summary: "Build a tree, conifer, fern, grass, or shrub .glb from one #00FF00 botanical sheet with rendom.foliage/1 wind data.",
        usage: const_format_plant_usage(),
        args: PLANT_ARGS,
        example: Example {
            command: "rendom model plant --kind fern --seed 1 --out fern.glb",
            needs_gpu: false,
            expect: "writes fern.glb with rendom.foliage/1 wind attributes",
        },
        errors: ERRORS,
        next: "rendom scene mesh add plant fern.glb on=ground --by NAME",
        needs_gpu: false,
        run: Action::Json(run_plant),
    },
    Command {
        path: &["model", "tree"],
        topic: "workshop",
        summary: "Build a seeded broadleaf or conifer tree .glb from one #00FF00 botanical sheet with rendom.foliage/1 wind data.",
        usage: const_format_tree_usage(),
        args: PLANT_ARGS,
        example: Example {
            command: "rendom model tree --kind olive --seed 1 --out olive.glb",
            needs_gpu: false,
            expect: "writes olive.glb with rendom.foliage/1 wind attributes",
        },
        errors: ERRORS,
        next: "rendom scene mesh add tree olive.glb on=ground --by NAME",
        needs_gpu: false,
        run: Action::Json(run_tree),
    },
];

const fn const_format_plant_usage() -> &'static str {
    "rendom model plant [--kind KIND] [--species TEXT] [--sheet FILE] [--normal FILE] [--normal-opengl] [--seed N] [--age F] [--height M] [--lean DEG] [--bare-trunk F] [--sag F] [--tip-up F] [--crown-flat F] [--snow F] [--dead] [--fallen] --out OUT.glb"
}

const fn const_format_tree_usage() -> &'static str {
    "rendom model tree [--kind KIND] [--species TEXT] [--sheet FILE] [--normal FILE] [--normal-opengl] [--seed N] [--age F] [--height M] [--lean DEG] [--bare-trunk F] [--sag F] [--tip-up F] [--crown-flat F] [--snow F] [--dead] [--fallen] --out OUT.glb"
}

fn run(index: usize, rest: &[String], default_kind: PlantKind) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), do_plant(&words, default_kind)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn run_plant(rest: &[String]) -> Envelope {
    run(0, rest, PlantKind::Fern)
}

fn run_tree(rest: &[String]) -> Envelope {
    run(1, rest, PlantKind::Olive)
}

fn do_plant(words: &Words, default_kind: PlantKind) -> Answer {
    let _ = USAGE_SUFFIX;
    if !words.plain.is_empty() {
        return Err(words.wrong("unexpected positional argument; use --kind, --species, --sheet, --out"));
    }
    let out = PathBuf::from(
        words
            .get("--out")
            .ok_or_else(|| words.wrong("give --out OUT.glb"))?,
    );
    let species_raw = words.get("--species").map(str::to_owned);
    let kind = if let Some(k) = words.get("--kind") {
        PlantKind::parse(k).ok_or_else(|| {
            words.wrong(format!(
                "unknown --kind \"{k}\"; expected olive, broadleaf, birch, spruce, fir, larch, pine, rowan, fern, grass, shrub"
            ))
        })?
    } else if let Some(sp) = &species_raw {
        infer_kind_from_species(sp).unwrap_or(default_kind)
    } else {
        default_kind
    };
    let species = species_raw.unwrap_or_else(|| kind.as_str().to_owned());
    let seed = words.number::<u64>("--seed")?.unwrap_or(1);
    let height_m = words.number::<f32>("--height")?;

    let opts = PlantOptions {
        kind,
        species: species.clone(),
        sheet: words.get("--sheet").map(PathBuf::from),
        normal_sheet: words.get("--normal").map(PathBuf::from),
        normal_opengl: words.has("--normal-opengl"),
        seed,
        age: words.number::<f32>("--age")?.unwrap_or(0.65),
        height_m,
        lean_deg: words.number::<f32>("--lean")?.unwrap_or(0.0),
        lean_yaw_deg: 0.0,
        bare_trunk: words.number::<f32>("--bare-trunk")?.unwrap_or(0.28),
        sag: words.number::<f32>("--sag")?.unwrap_or(0.35),
        tip_up: words.number::<f32>("--tip-up")?.unwrap_or(0.45),
        crown_flat: words.number::<f32>("--crown-flat")?.unwrap_or(0.20),
        snow_load: words.number::<f32>("--snow")?.unwrap_or(0.0),
        dead: words.has("--dead"),
        fallen: words.has("--fallen"),
    };
    let rep = build_plant(&opts, &out)?;
    let mut data = json!(rep);
    if !rep.used_sheet {
        data["sheet_prompt"] = json!(SHEET_PROMPT_TEMPLATE.replace("<SPECIES>", &species));
    }
    let out_s = out.to_string_lossy().replace('\\', "/");
    Ok((
        data,
        vec![format!("rendom scene mesh add {} {out_s} on=ground --by NAME", kind.as_str())],
    ))
}

fn infer_kind_from_species(sp: &str) -> Option<PlantKind> {
    let low = sp.to_ascii_lowercase();
    for (kw, kind) in [
        ("birch", PlantKind::Birch),
        ("spruce", PlantKind::Spruce),
        ("fir", PlantKind::Fir),
        ("larch", PlantKind::Larch),
        ("pine", PlantKind::Pine),
        ("cedar", PlantKind::Pine),
        ("rowan", PlantKind::Rowan),
        ("fern", PlantKind::Fern),
        ("grass", PlantKind::Grass),
        ("shrub", PlantKind::Shrub),
        ("bush", PlantKind::Shrub),
        ("olive", PlantKind::Olive),
    ] {
        if low.contains(kw) {
            return Some(kind);
        }
    }
    None
}
