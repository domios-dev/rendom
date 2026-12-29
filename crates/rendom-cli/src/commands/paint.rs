//! `rendom paint` — brushes, cutout stamps, simulated watercolour washes, layers, recipes,
//! and semantic scene/model painting for agents and people.

use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_brush::hand::{
    Manner, ModelFocus, ModelStrokeConfig, SurfaceFlow, paint_model_strokes,
    write_model_before_after_90_png,
};
use rendom_brush::{
    BUILTIN_PACKS, BlendMode, BrushKind, ModelPaintDoc, ModelStrokeRecord, ModelSurface, PALETTE,
    PLACE_WORDS, PaintDocument, PaperKind, RECIPES, StampMode, StrokeOp, StrokeRecord, TileBlend,
    TileSpace, WashChargeSpec, cut_sheet, expand_recipe, generate_specimen_sheets, parse_colour,
    write_before_after_png, write_model_before_after_png, write_rgba_png,
};
use rendom_core::{Envelope, Error, Failure};
use rendom_scene::{Build, Scene};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

const TARGET: Arg = Arg {
    name: "<target>",
    value: "",
    required: true,
    unit: "path or object name",
    default: "none (required)",
    about: "Model .glb, 2D canvas .paint.json, or object name inside --scene.",
};

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "brush.unknown_colour",
        failure: Failure::Usage,
        when: "Colour name or hex value is unrecognized.",
    },
    ErrorDoc {
        code: "brush.unknown_place",
        failure: Failure::Usage,
        when: "A --where place word is unrecognized.",
    },
    ErrorDoc {
        code: "brush.unknown_stamp",
        failure: Failure::NotFound,
        when: "Stamp pack name or file path was not found.",
    },
    ErrorDoc {
        code: "brush.unknown_recipe",
        failure: Failure::Usage,
        when: "Weathering or painterly recipe name is unrecognized.",
    },
    ErrorDoc {
        code: "brush.doc_missing",
        failure: Failure::NotFound,
        when: "Paint document or model sidecar was not found.",
    },
    ErrorDoc {
        code: "brush.write",
        failure: Failure::Engine,
        when: "Output image, tile, or model could not be written.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["paint", "list"],
        topic: "paint",
        summary: "List built-in brushes, stamp packs, place words, recipes, and pigment colours.",
        usage: "rendom paint list [--kind brushes|stamps|places|recipes|colours]",
        args: &[Arg {
            name: "--kind",
            value: "KIND",
            required: false,
            unit: "category",
            default: "all",
            about: "Filter to one category: brushes, stamps, places, recipes, or colours.",
        }],
        example: Example {
            command: "rendom paint list --kind brushes",
            needs_gpu: false,
            expect: "lists all 11 built-in brushes with one-line descriptions",
        },
        errors: ERRORS,
        next: "rendom paint stroke <target> --where <place> --brush <name>",
        needs_gpu: false,
        run: Action::Json(run_list),
    },
    Command {
        path: &["paint", "stroke"],
        topic: "paint",
        summary: "Paint one stroke or scatter stamps onto a model, scene object, or 2D canvas with before/after preview.",
        usage: "rendom paint stroke <target> --where <place> [--brush NAME] [--stamp PACK] [--colour C] [--size S] [--amount 0..1] [--wild 0..1] [--wet 0..1] [--pressure P] [--layer L] [--blend M] [--name ID] [--seed N] [--by WHO] [--scene FILE] [--canvas WxH] [--paper KIND] [--bg COL] [--atlas N] [--out PATH] [--preview PNG]",
        args: &[
            TARGET,
            Arg {
                name: "--where",
                value: "PLACE",
                required: false,
                unit: "place expression",
                default: "all",
                about: "Semantic place (upper-edges, cracks, under-ledges, rain-runs, lit, ground, part:name, box:..., line:...) composable with + and ,.",
            },
            Arg {
                name: "--brush",
                value: "NAME",
                required: false,
                unit: "brush or stamp-name",
                default: "bristle",
                about: "Brush medium (bristle, dry, ink, gouache, oil, chalk, airbrush, smear, eraser, watercolour, lift) or <pack>-stamp.",
            },
            Arg {
                name: "--stamp",
                value: "PACK",
                required: false,
                unit: "pack or path",
                default: "none",
                about: "Stamp pack name (moss, crack, rust, scratch, leaf, mud, drop, stain) or PNG/folder path.",
            },
            Arg {
                name: "--colour",
                value: "COLOUR",
                required: false,
                unit: "name, #hex, or pick:x,y",
                default: "brush/stamp default",
                about: "Pigment name (ultramarine, burnt-sienna, moss, ...), #RRGGBB, or pick:x,y from the canvas.",
            },
            Arg {
                name: "--size",
                value: "SIZE",
                required: false,
                unit: "metres (0.04m) or fraction (0.08)",
                default: "0.06",
                about: "Brush/stamp size in metres on 3D models or fraction of canvas side on 2D canvases.",
            },
            Arg {
                name: "--amount",
                value: "0..1",
                required: false,
                unit: "ratio",
                default: "0.75",
                about: "Pigment opacity, density, or coverage strength.",
            },
            Arg {
                name: "--wild",
                value: "0..1",
                required: false,
                unit: "ratio",
                default: "0.40",
                about: "Organic jitter in hand drift, bristle splay, scale, turn, and tint.",
            },
            Arg {
                name: "--wet",
                value: "0..1",
                required: false,
                unit: "ratio",
                default: "0.45",
                about: "Wetness controlling colour pickup, watercolour flow, and dried roughness sheen.",
            },
            Arg {
                name: "--pressure",
                value: "0.1..1.5",
                required: false,
                unit: "ratio",
                default: "1.0",
                about: "Overall stroke pressure.",
            },
            Arg {
                name: "--layer",
                value: "NAME",
                required: false,
                unit: "layer name",
                default: "paint",
                about: "Target layer name (created if absent).",
            },
            Arg {
                name: "--blend",
                value: "MODE",
                required: false,
                unit: "blend mode",
                default: "over",
                about: "Layer blend mode: over, multiply, screen, overlay, darken, lighten, or glaze.",
            },
            Arg {
                name: "--name",
                value: "ID",
                required: false,
                unit: "stroke name",
                default: "auto-numbered",
                about: "Unique name for this stroke so it can be undone cleanly later.",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "1",
                about: "Deterministic seed; same seed produces the exact same pixels.",
            },
            Arg {
                name: "--by",
                value: "WHO",
                required: false,
                unit: "author name",
                default: "none",
                about: "Author label recorded in stroke history for audit or bulk undo.",
            },
            Arg {
                name: "--scene",
                value: "FILE",
                required: false,
                unit: "path",
                default: "scene.json if present",
                about: "Scene JSON used when <target> is an object name.",
            },
            Arg {
                name: "--canvas",
                value: "WxH",
                required: false,
                unit: "pixels",
                default: "1024x1024",
                about: "Canvas size when creating a new 2D .paint.json document.",
            },
            Arg {
                name: "--paper",
                value: "KIND",
                required: false,
                unit: "substrate",
                default: "cold-press",
                about: "Paper tooth: cold-press, hot-press, rough, canvas, or smooth.",
            },
            Arg {
                name: "--bg",
                value: "COLOUR",
                required: false,
                unit: "colour",
                default: "paper (#f4efe5)",
                about: "Background colour when creating a new 2D canvas.",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square UV atlas size when painting a 3D .glb model.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "updates target",
                about: "Output .glb or .png path (leaves input untouched when set).",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "<target>.before_after.png",
                about: "Path for the compact side-by-side before/after preview PNG.",
            },
        ],
        example: Example {
            command: "rendom paint stroke canvas.paint.json --canvas 256x256 --where \"line:0.1,0.5;0.9,0.5\" --brush gouache --colour vermilion --size 0.12 --seed 7",
            needs_gpu: false,
            expect: "paints one gouache stroke onto canvas.paint.json and returns canvas PNG + before/after preview",
        },
        errors: ERRORS,
        next: "inspect the before_after preview, then paint another stroke or rendom paint undo",
        needs_gpu: false,
        run: Action::Json(run_stroke),
    },
    Command {
        path: &["paint", "recipe"],
        topic: "paint",
        summary: "Apply a multi-stroke weathering or painterly recipe to a 3D model.",
        usage: "rendom paint recipe <target> <recipe> [--where PLACE] [--amount 0..1] [--seed N] [--by WHO] [--scene FILE] [--atlas N] [--out PATH] [--preview PNG]",
        args: &[
            TARGET,
            Arg {
                name: "<recipe>",
                value: "",
                required: true,
                unit: "recipe name",
                default: "none (required)",
                about: "Recipe name: old, dusty, wet, mossy, rusty, sunbleached, or hand-painted.",
            },
            Arg {
                name: "--where",
                value: "PLACE",
                required: false,
                unit: "place expression",
                default: "all",
                about: "Optional place filter intersected with the recipe's own semantic regions.",
            },
            Arg {
                name: "--amount",
                value: "0..1",
                required: false,
                unit: "ratio",
                default: "0.70",
                about: "Overall recipe intensity.",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "1",
                about: "Deterministic seed.",
            },
            Arg {
                name: "--by",
                value: "WHO",
                required: false,
                unit: "author name",
                default: "none",
                about: "Author label attached to every expanded stroke.",
            },
            Arg {
                name: "--scene",
                value: "FILE",
                required: false,
                unit: "path",
                default: "scene.json if present",
                about: "Scene JSON used when <target> is an object name.",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square UV atlas size for painting the model.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "updates target",
                about: "Output .glb path.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "<out>.before_after.png",
                about: "Path for the side-by-side before/after preview PNG.",
            },
        ],
        example: Example {
            command: "rendom paint recipe rock.glb mossy --amount 0.6 --seed 7",
            needs_gpu: false,
            expect: "lists all 7 recipes (old, dusty, wet, mossy, rusty, sunbleached, hand-painted)",
        },
        errors: ERRORS,
        next: "inspect the before/after preview or undo any single stroke by name",
        needs_gpu: false,
        run: Action::Json(run_recipe),
    },
    Command {
        path: &["paint", "apply"],
        topic: "paint",
        summary: "Execute a JSON painting script or replay a paint document at higher resolution.",
        usage: "rendom paint apply <target> [--from SCRIPT.json] [--size WxH] [--out PNG|GLB] [--preview PNG]",
        args: &[
            TARGET,
            Arg {
                name: "--from",
                value: "JSON",
                required: false,
                unit: "path",
                default: "target itself",
                about: "JSON painting script (rendom.paint.doc/1 or rendom.paint.model/1) to run.",
            },
            Arg {
                name: "--size",
                value: "WxH",
                required: false,
                unit: "pixels",
                default: "document size",
                about: "Replay resolution (e.g. 2048x1536 or 4096) for hi-res rendering of recorded strokes.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "<target>.png or <target>",
                about: "Output PNG (2D) or GLB (3D model) path.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Optional before/after preview PNG for model scripts.",
            },
        ],
        example: Example {
            command: "rendom paint apply canvas.paint.json --size 512x512 --out canvas.png",
            needs_gpu: false,
            expect: "replays every recorded stroke in canvas.paint.json deterministically at 512x512",
        },
        errors: ERRORS,
        next: "rendom paint export-tile <target> --out <tile_dir>",
        needs_gpu: false,
        run: Action::Json(run_apply),
    },
    Command {
        path: &["paint", "undo"],
        topic: "paint",
        summary: "Remove strokes by name, author, or count and replay cleanly to exact prior pixels.",
        usage: "rendom paint undo <target> [--name ID] [--by WHO] [--last N] [--out PATH] [--preview PNG]",
        args: &[
            TARGET,
            Arg {
                name: "--name",
                value: "ID",
                required: false,
                unit: "stroke name",
                default: "none",
                about: "Exact stroke name to remove.",
            },
            Arg {
                name: "--by",
                value: "WHO",
                required: false,
                unit: "author",
                default: "none",
                about: "Remove all strokes authored by this name.",
            },
            Arg {
                name: "--last",
                value: "N",
                required: false,
                unit: "count",
                default: "1 (when neither --name nor --by is set)",
                about: "Number of most recent strokes to remove.",
            },
            Arg {
                name: "--out",
                value: "PATH",
                required: false,
                unit: "path",
                default: "updates target",
                about: "Output .glb or .png path.",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "path",
                default: "none",
                about: "Optional before/after comparison PNG.",
            },
        ],
        example: Example {
            command: "rendom paint undo canvas.paint.json --last 1",
            needs_gpu: false,
            expect: "removes the last stroke and replays remaining strokes cleanly",
        },
        errors: ERRORS,
        next: "inspect output or paint a replacement stroke",
        needs_gpu: false,
        run: Action::Json(run_undo),
    },
    Command {
        path: &["paint", "layers"],
        topic: "paint",
        summary: "Inspect or adjust layer visibility, opacity, and blend modes on a paint document.",
        usage: "rendom paint layers <target> [--show NAME] [--hide NAME] [--opacity NAME=0..1] [--blend NAME=MODE] [--out PNG]",
        args: &[
            TARGET,
            Arg {
                name: "--show",
                value: "NAME",
                required: false,
                unit: "layer name",
                default: "none",
                about: "Make the named layer visible.",
            },
            Arg {
                name: "--hide",
                value: "NAME",
                required: false,
                unit: "layer name",
                default: "none",
                about: "Hide the named layer without deleting its strokes.",
            },
            Arg {
                name: "--opacity",
                value: "NAME=VAL",
                required: false,
                unit: "layer=0..1",
                default: "none",
                about: "Set opacity of a layer (e.g. glaze=0.6).",
            },
            Arg {
                name: "--blend",
                value: "NAME=MODE",
                required: false,
                unit: "layer=mode",
                default: "none",
                about: "Set blend mode of a layer (e.g. shadow=multiply).",
            },
            Arg {
                name: "--out",
                value: "PNG",
                required: false,
                unit: "path",
                default: "<target>.png",
                about: "Output composited PNG path.",
            },
        ],
        example: Example {
            command: "rendom paint layers canvas.paint.json",
            needs_gpu: false,
            expect: "lists every layer with visibility, opacity, blend mode, and stroke count",
        },
        errors: ERRORS,
        next: "rendom paint export-tile <target> --out <tile_dir>",
        needs_gpu: false,
        run: Action::Json(run_layers),
    },
    Command {
        path: &["paint", "cut-sheet"],
        topic: "paint",
        summary: "Slice a multi-stamp sheet PNG into individual clean de-fringed cutout stamps.",
        usage: "rendom paint cut-sheet <sheet.png> --out DIR [--prefix NAME] [--bg auto|white|black|alpha] [--min-px N] [--merge-gap N]",
        args: &[
            Arg {
                name: "<sheet.png>",
                value: "",
                required: true,
                unit: "path",
                default: "none (required)",
                about: "Source PNG containing multiple stamps.",
            },
            Arg {
                name: "--out",
                value: "DIR",
                required: true,
                unit: "directory",
                default: "none (required)",
                about: "Output folder receiving numbered cutout PNGs and pack.json.",
            },
            Arg {
                name: "--prefix",
                value: "NAME",
                required: false,
                unit: "filename stem",
                default: "stamp",
                about: "Filename prefix for extracted stamps.",
            },
            Arg {
                name: "--bg",
                value: "MODE",
                required: false,
                unit: "background",
                default: "auto",
                about: "Background removal mode: auto, white, black, or alpha.",
            },
            Arg {
                name: "--min-px",
                value: "N",
                required: false,
                unit: "pixels",
                default: "64",
                about: "Minimum foreground pixels to keep (discards tiny specks).",
            },
            Arg {
                name: "--merge-gap",
                value: "N",
                required: false,
                unit: "pixels",
                default: "4",
                about: "Dilate distance grouping satellite droplets with their main stamp.",
            },
        ],
        example: Example {
            command: "rendom paint cut-sheet leaves.png --out stamps/leaves --prefix leaf",
            needs_gpu: false,
            expect: "shows built-in stamp packs; cut-sheet turns any PNG sheet into a stamp folder",
        },
        errors: ERRORS,
        next: "rendom paint stroke <target> --stamp <dir> --where <place>",
        needs_gpu: false,
        run: Action::Json(run_cut_sheet),
    },
    Command {
        path: &["paint", "export-tile"],
        topic: "paint",
        summary: "Export a rendom.paint.tile/1 folder (colour, cover, roughness, 16-bit height) for shot paint.",
        usage: "rendom paint export-tile <target> --out DIR [--space screen|uv] [--thing NAME] [--blend over|multiply] [--atlas N]",
        args: &[
            TARGET,
            Arg {
                name: "--out",
                value: "DIR",
                required: true,
                unit: "directory",
                default: "none (required)",
                about: "Output tile directory containing tile.json and PNG channels.",
            },
            Arg {
                name: "--space",
                value: "SPACE",
                required: false,
                unit: "screen or uv",
                default: "screen (2D) or uv (model)",
                about: "Coordinate space stored in tile.json.",
            },
            Arg {
                name: "--thing",
                value: "NAME",
                required: false,
                unit: "object name",
                default: "none",
                about: "Optional target object name recorded for uv tiles.",
            },
            Arg {
                name: "--blend",
                value: "MODE",
                required: false,
                unit: "over or multiply",
                default: "over",
                about: "Tile compositing blend recorded in tile.json.",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Atlas resolution when exporting a painted 3D model tile.",
            },
        ],
        example: Example {
            command: "rendom paint export-tile canvas.paint.json --out out/tile",
            needs_gpu: false,
            expect: "writes tile.json, colour.png, cover.png, roughness.png, and 16-bit height.png",
        },
        errors: ERRORS,
        next: "hand out/tile to rendom shot paint put",
        needs_gpu: false,
        run: Action::Json(run_export_tile),
    },
    Command {
        path: &["paint", "sheet"],
        topic: "paint",
        summary: "Generate full-size specimen sheets of all brushes, stamps, and watercolour washes on white and dark grounds.",
        usage: "rendom paint sheet --out DIR [--size N] [--seed N]",
        args: &[
            Arg {
                name: "--out",
                value: "DIR",
                required: true,
                unit: "directory",
                default: "none (required)",
                about: "Directory receiving sheet_white.png, sheet_dark.png, and sheet_relief_normal.png.",
            },
            Arg {
                name: "--size",
                value: "N",
                required: false,
                unit: "pixels",
                default: "2048",
                about: "Sheet width in pixels (1024 to 4096).",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "2026",
                about: "Deterministic seed.",
            },
        ],
        example: Example {
            command: "rendom paint sheet --out out/sheet --size 1024",
            needs_gpu: false,
            expect: "writes sheet_white.png, sheet_dark.png, and sheet_relief_normal.png",
        },
        errors: ERRORS,
        next: "inspect sheet_white.png and sheet_dark.png at full size",
        needs_gpu: false,
        run: Action::Json(run_sheet),
    },
    Command {
        path: &["paint", "model"],
        topic: "paint",
        summary: "Plan and paint directional 3-scale brush strokes directly into a 3D model's surface maps.",
        usage: "rendom paint model MODEL.glb --out OUT.glb [--manner gouache|ink] [--strokes N] [--loose F] [--flow auto|contour|slope|vertical] [--focus X,Y,Z|part:NAME] [--part NAME] [--light X,Y,Z] [--warm C] [--mid C] [--cool C] [--atlas N] [--map-out PNG] [--mask-out PNG] [--preview PNG] [--seed N]",
        args: &[
            Arg {
                name: "<model>",
                value: "",
                required: true,
                unit: "GLB path",
                default: "none (required)",
                about: "Input static .glb model whose surface maps receive planned strokes.",
            },
            Arg {
                name: "--out",
                value: "GLB",
                required: true,
                unit: "GLB path",
                default: "none (required)",
                about: "Output .glb with painted colour, roughness, and relief normal maps.",
            },
            Arg {
                name: "--manner",
                value: "NAME",
                required: false,
                unit: "gouache | ink",
                default: "gouache",
                about: "Brush manner.",
            },
            Arg {
                name: "--strokes",
                value: "N",
                required: false,
                unit: "count",
                default: "220",
                about: "Target stroke count across big planes, middle form strokes, and fine accents.",
            },
            Arg {
                name: "--loose",
                value: "F",
                required: false,
                unit: "0..1",
                default: "0.40",
                about: "Looseness knob from exact (0) to bold and expressive (1).",
            },
            Arg {
                name: "--flow",
                value: "MODE",
                required: false,
                unit: "auto | contour | slope | vertical",
                default: "auto",
                about: "Surface stroke direction mode (auto follows curvature ridges and form contours; for land use paint_layer).",
            },
            Arg {
                name: "--focus",
                value: "TARGET",
                required: false,
                unit: "x,y,z or part:NAME",
                default: "upper sunlit crest",
                about: "Focus point in metres or named part concentrating finer strokes and accents.",
            },
            Arg {
                name: "--part",
                value: "NAME",
                required: false,
                unit: "material or part name",
                default: "all materials",
                about: "Optional material/part filter so only that part is painted.",
            },
            Arg {
                name: "--light",
                value: "X,Y,Z",
                required: false,
                unit: "direction vector",
                default: "-0.58,-0.52,0.62",
                about: "Key light direction separating warm sunlit, mid, and cool shadow tones.",
            },
            Arg {
                name: "--warm",
                value: "COLOUR",
                required: false,
                unit: "name or #RRGGBB",
                default: "derived from base",
                about: "Optional warm sunlit tone override.",
            },
            Arg {
                name: "--mid",
                value: "COLOUR",
                required: false,
                unit: "name or #RRGGBB",
                default: "derived from base",
                about: "Optional mid body tone override.",
            },
            Arg {
                name: "--cool",
                value: "COLOUR",
                required: false,
                unit: "name or #RRGGBB",
                default: "derived from base",
                about: "Optional cool shadow/crevice tone override.",
            },
            Arg {
                name: "--atlas",
                value: "N",
                required: false,
                unit: "pixels",
                default: "1024",
                about: "Square UV atlas resolution per painted material (512 to 2048).",
            },
            Arg {
                name: "--map-out",
                value: "PNG",
                required: false,
                unit: "PNG path",
                default: "none",
                about: "Optional standalone painted colour map PNG output.",
            },
            Arg {
                name: "--mask-out",
                value: "PNG",
                required: false,
                unit: "PNG path",
                default: "none",
                about: "Optional grayscale stroke coverage mask PNG (0 = quiet base, 255 = painted stroke).",
            },
            Arg {
                name: "--preview",
                value: "PNG",
                required: false,
                unit: "PNG path",
                default: "none",
                about: "Optional 2x2 before/after shaded preview PNG at 0 and 90 degrees.",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer",
                default: "901",
                about: "Deterministic seed.",
            },
        ],
        example: Example {
            command: "rendom paint model rock.glb --out rock_painted.glb --strokes 140 --atlas 512 --seed 7",
            needs_gpu: false,
            expect: "writes painted rock_painted.glb with 3-scale form-following strokes and JSON summary",
        },
        errors: ERRORS,
        next: "Inspect the 0 and 90 degree --preview PNG or drop the painted .glb into a scene.",
        needs_gpu: false,
        run: Action::Json(run_model),
    },
];

fn wrap(command: &str, result: Answer) -> Envelope {
    Envelope {
        command: command.to_owned(),
        result,
    }
}

fn run_list(rest: &[String]) -> Envelope {
    wrap("paint list", do_list(rest))
}

fn do_list(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[0], rest)?;
    let kind = words.get("--kind").unwrap_or("all").to_ascii_lowercase();
    let brushes: Vec<Value> = BrushKind::ALL
        .iter()
        .map(|b| json!({"name": b.name(), "summary": b.summary()}))
        .collect();
    let stamps: Vec<&str> = BUILTIN_PACKS.to_vec();
    let places: Vec<Value> = PLACE_WORDS
        .iter()
        .map(|(n, d)| json!({"place": n, "about": d}))
        .collect();
    let recipes: Vec<Value> = RECIPES
        .iter()
        .map(|(n, d)| json!({"name": n, "about": d}))
        .collect();
    let colours: Vec<Value> = PALETTE
        .iter()
        .map(|c| json!({"name": c.name, "hex": c.hex, "granulation": c.granulation, "staining": c.staining}))
        .collect();

    let data = match kind.as_str() {
        "brushes" | "brush" => json!({"brushes": brushes}),
        "stamps" | "stamp" => json!({"stamps": stamps}),
        "places" | "place" | "where" => json!({"places": places}),
        "recipes" | "recipe" => json!({"recipes": recipes}),
        "colours" | "colors" | "colour" | "color" => json!({"colours": colours}),
        "all" => json!({
            "brushes": brushes,
            "stamps": stamps,
            "places": places,
            "recipes": recipes,
            "colours": colours,
        }),
        _ => {
            return Err(words.wrong(format!(
                "unknown --kind '{kind}'; use brushes, stamps, places, recipes, colours, or all"
            )));
        }
    };
    Ok((data, vec!["rendom paint stroke <target> --where <place> --brush <name>".into()]))
}

fn run_stroke(rest: &[String]) -> Envelope {
    wrap("paint stroke", do_stroke(rest))
}

fn do_stroke(rest: &[String]) -> Answer {
    let t0 = std::time::Instant::now();
    let words = Words::read(&COMMANDS[1], rest)?;
    let [target_raw] = words.exactly::<1>("<target>")?;

    let where_expr = words.get("--where").unwrap_or("all");
    let brush_arg = words.get("--brush");
    let stamp_arg = words.get("--stamp");
    let colour_arg = words.get("--colour");
    let size_str = words.get("--size").unwrap_or("0.06");
    let amount: f32 = words.number("--amount")?.unwrap_or(0.75);
    let wild: f32 = words.number("--wild")?.unwrap_or(0.40);
    let wet: f32 = words.number("--wet")?.unwrap_or(0.45);
    let pressure: f32 = words.number("--pressure")?.unwrap_or(1.0);
    let layer = words.get("--layer").unwrap_or("paint");
    let blend = match words.get("--blend") {
        Some(b) => BlendMode::parse(b).ok_or_else(|| {
            words.wrong(format!("unknown blend mode '{b}'; use over, multiply, screen, overlay, darken, lighten, or glaze"))
        })?,
        None => BlendMode::Over,
    };
    let seed: u64 = words.number("--seed")?.unwrap_or(1);
    let by = words.get("--by").map(str::to_owned);
    let stroke_name_opt = words.get("--name").map(str::to_owned);

    // Resolve shorthand `--brush moss-stamp` or `--brush moss` cleanly into stamp mode!
    let (resolved_brush, resolved_stamp) = resolve_brush_or_stamp(brush_arg, stamp_arg, &words)?;

    // Determine whether target is a 3D model / scene object or a 2D canvas `.paint.json`.
    let target = resolve_target(target_raw, words.get("--scene"))?;

    match target {
        PaintTarget::Canvas2D(doc_path) => {
            let mut doc = if doc_path.is_file() {
                PaintDocument::read(&doc_path)?
            } else {
                let (w, h) = parse_wxh(words.get("--canvas").unwrap_or("1024x1024"), &words)?;
                let paper = PaperKind::parse(words.get("--paper").unwrap_or("cold-press"))
                    .ok_or_else(|| words.wrong("unknown --paper; use cold-press, hot-press, rough, canvas, or smooth"))?;
                let bg_srgb = match words.get("--bg") {
                    Some(b) => {
                        let lin = rendom_brush::parse_colour(b)?;
                        rendom_brush::linear3_to_srgb(lin)
                    }
                    None => [244, 239, 229],
                };
                PaintDocument::new(w, h, paper, seed ^ 0xCAFE, bg_srgb)
            };
            let before_rgba = doc.replay()?.to_srgb_rgba(0.8);
            doc.ensure_layer_meta(layer, words.get("--blend").map(|_| blend));

            let size_frac = size_str
                .trim()
                .trim_end_matches('m')
                .parse::<f32>()
                .map_err(|_| words.wrong(format!("bad --size '{size_str}'")))?;
            let pts = parse_2d_where(where_expr)?;
            let name = stroke_name_opt.unwrap_or_else(|| {
                let pfx = resolved_stamp
                    .as_deref()
                    .or_else(|| resolved_brush.map(|b| b.name()))
                    .unwrap_or("stroke");
                doc.next_stroke_name(pfx)
            });

            let op = if let Some(pack) = resolved_stamp {
                let mode = if where_expr.starts_with("box:") || where_expr == "all" {
                    StampMode::Scatter
                } else if pts.len() >= 2 {
                    StampMode::Along
                } else {
                    StampMode::Single
                };
                let stamp_pts = if mode == StampMode::Scatter {
                    parse_2d_box_points(where_expr)
                } else {
                    pts
                };
                StrokeOp::Stamp {
                    pack,
                    mode,
                    colour: colour_arg.map(str::to_owned),
                    size: size_frac,
                    amount,
                    wild,
                    spacing: 0.65,
                    angle_deg: 0.0,
                    points: stamp_pts,
                    count: 0,
                }
            } else {
                let bk = resolved_brush.unwrap_or(BrushKind::Bristle);
                let col = colour_arg.unwrap_or("prussian-blue").to_owned();
                if bk == BrushKind::Watercolour {
                    StrokeOp::Wash {
                        charges: vec![WashChargeSpec {
                            colour: col,
                            size: size_frac,
                            amount,
                            wet,
                            points: pts,
                            fill_polygon: where_expr.starts_with("poly:") || where_expr.starts_with("box:"),
                            is_bloom: false,
                        }],
                        steps: None,
                    }
                } else if bk == BrushKind::Lift {
                    StrokeOp::Lift {
                        size: size_frac,
                        amount,
                        staining: 0.40,
                        points: pts,
                    }
                } else {
                    StrokeOp::Brush {
                        brush: bk,
                        colour: col,
                        size: size_frac,
                        amount,
                        wild,
                        wet,
                        pressure,
                        points: pts,
                    }
                }
            };

            doc.strokes.push(StrokeRecord {
                name: name.clone(),
                layer: layer.to_owned(),
                by,
                seed,
                op,
            });
            doc.write(&doc_path)?;

            let after_canvas = doc.replay()?;
            let after_rgba = after_canvas.to_srgb_rgba(0.8);
            let out_png = words
                .get("--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| doc_path.with_extension("png"));
            rendom_brush::write_rgba_png(&out_png, doc.width, doc.height, &after_rgba)?;

            let preview_path = words
                .get("--preview")
                .map(PathBuf::from)
                .unwrap_or_else(|| with_suffix(&doc_path, ".before_after.png"));
            let prev_sz = write_before_after_png(&preview_path, doc.width, doc.height, &before_rgba, &after_rgba, 512)?;

            Ok((
                json!({
                    "kind": "canvas",
                    "document": shown(&doc_path),
                    "image": shown(&out_png),
                    "before_after": shown(&preview_path),
                    "preview_size": prev_sz,
                    "stroke": name,
                    "stroke_count": doc.strokes.len(),
                    "elapsed_ms": t0.elapsed().as_millis() as u64,
                }),
                vec![
                    format!("inspect {}", shown(&preview_path)),
                    format!("rendom paint undo {} --name {name}", shown(&doc_path)),
                ],
            ))
        }
        PaintTarget::Model3D { glb_path, object_name } => {
            let atlas_size: u32 = words.number("--atlas")?.unwrap_or(1024);
            let out_glb = words
                .get("--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| glb_path.clone());
            let sidecar = sidecar_path(&out_glb);

            // Load existing model paint doc or create one anchored to the original clean source GLB!
            let (mut doc, source_path) = if sidecar.is_file() {
                let d = ModelPaintDoc::read(&sidecar)?;
                let sp = PathBuf::from(&d.source_glb);
                (d, if sp.is_file() { sp } else { glb_path.clone() })
            } else {
                // Keep a clean untouched source reference if editing in place!
                let orig_src = if out_glb == glb_path {
                    let backup = with_suffix(&glb_path, ".original.glb");
                    if !backup.is_file() {
                        std::fs::copy(&glb_path, &backup).map_err(|e| {
                            Error::new(
                                Failure::Engine,
                                "brush.write",
                                format!("failed to snapshot original GLB {}: {e}", backup.display()),
                                "pass --out NEW.glb to leave the source file untouched",
                            )
                        })?;
                    }
                    backup
                } else {
                    glb_path.clone()
                };
                (ModelPaintDoc::new(&orig_src.display().to_string(), atlas_size), orig_src)
            };

            let mesh = rendom_model::read(&source_path)?;
            let surf = ModelSurface::analyze(&mesh, doc.atlas_size, 2026)?;
            let (_, before_mesh) = surf.apply_document(&doc)?;

            let size_m = parse_size_m(size_str, surf.diameter_m, &words)?;
            let name = stroke_name_opt.unwrap_or_else(|| {
                let pfx = resolved_stamp
                    .as_deref()
                    .or_else(|| resolved_brush.map(|b| b.name()))
                    .unwrap_or("stroke");
                doc.next_name(pfx)
            });

            doc.strokes.push(ModelStrokeRecord {
                name: name.clone(),
                layer: layer.to_owned(),
                by,
                where_expr: where_expr.to_owned(),
                brush: resolved_brush,
                stamp: resolved_stamp,
                colour: colour_arg.map(str::to_owned),
                size_m,
                amount,
                wild,
                wet,
                blend,
                seed,
                light_dir: None,
                follow_base_colour: false,
            });

            let (_, after_mesh) = surf.apply_document(&doc)?;
            rendom_model::write(&out_glb, &after_mesh)?;
            doc.write(&sidecar)?;

            let preview_path = words
                .get("--preview")
                .map(PathBuf::from)
                .unwrap_or_else(|| with_suffix(&out_glb, ".before_after.png"));
            let prev_sz = write_model_before_after_png(&preview_path, &before_mesh, &after_mesh, 512)?;

            Ok((
                json!({
                    "kind": "model",
                    "object": object_name,
                    "source": shown(&source_path),
                    "out": shown(&out_glb),
                    "history": shown(&sidecar),
                    "before_after": shown(&preview_path),
                    "preview_size": prev_sz,
                    "stroke": name,
                    "where": where_expr,
                    "stroke_count": doc.strokes.len(),
                    "elapsed_ms": t0.elapsed().as_millis() as u64,
                }),
                vec![
                    format!("inspect {}", shown(&preview_path)),
                    format!("rendom paint undo {} --name {name}", shown(&out_glb)),
                ],
            ))
        }
    }
}

fn run_recipe(rest: &[String]) -> Envelope {
    wrap("paint recipe", do_recipe(rest))
}

fn do_recipe(rest: &[String]) -> Answer {
    let t0 = std::time::Instant::now();
    let words = Words::read(&COMMANDS[2], rest)?;
    let [target_raw, recipe_name] = words.exactly::<2>("<target> <recipe>")?;

    let where_opt = words.get("--where");
    let amount: f32 = words.number("--amount")?.unwrap_or(0.70);
    let seed: u64 = words.number("--seed")?.unwrap_or(1);
    let by = words.get("--by");
    let atlas_size: u32 = words.number("--atlas")?.unwrap_or(1024);

    let PaintTarget::Model3D { glb_path, object_name } = resolve_target(target_raw, words.get("--scene"))? else {
        return Err(words.wrong("paint recipe expects a 3D .glb model or scene object name"));
    };
    let out_glb = words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| glb_path.clone());
    let sidecar = sidecar_path(&out_glb);

    let (mut doc, source_path) = if sidecar.is_file() {
        let d = ModelPaintDoc::read(&sidecar)?;
        let sp = PathBuf::from(&d.source_glb);
        (d, if sp.is_file() { sp } else { glb_path.clone() })
    } else {
        let orig_src = if out_glb == glb_path {
            let backup = with_suffix(&glb_path, ".original.glb");
            if !backup.is_file() {
                std::fs::copy(&glb_path, &backup).map_err(|e| {
                    Error::new(
                        Failure::Engine,
                        "brush.write",
                        format!("failed to snapshot original GLB: {e}"),
                        "pass --out NEW.glb",
                    )
                })?;
            }
            backup
        } else {
            glb_path.clone()
        };
        (ModelPaintDoc::new(&orig_src.display().to_string(), atlas_size), orig_src)
    };

    let mesh = rendom_model::read(&source_path)?;
    let surf = ModelSurface::analyze(&mesh, doc.atlas_size, 2026)?;
    let (_, before_mesh) = surf.apply_document(&doc)?;

    let added = expand_recipe(recipe_name, where_opt, amount, surf.diameter_m, seed, by)?;
    let added_names: Vec<String> = added.iter().map(|s| s.name.clone()).collect();
    doc.strokes.extend(added);

    let (_, after_mesh) = surf.apply_document(&doc)?;
    rendom_model::write(&out_glb, &after_mesh)?;
    doc.write(&sidecar)?;

    let preview_path = words
        .get("--preview")
        .map(PathBuf::from)
        .unwrap_or_else(|| with_suffix(&out_glb, ".before_after.png"));
    let prev_sz = write_model_before_after_png(&preview_path, &before_mesh, &after_mesh, 512)?;

    Ok((
        json!({
            "recipe": recipe_name,
            "object": object_name,
            "out": shown(&out_glb),
            "history": shown(&sidecar),
            "before_after": shown(&preview_path),
            "preview_size": prev_sz,
            "added_strokes": added_names,
            "stroke_count": doc.strokes.len(),
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }),
        vec![
            format!("inspect {}", shown(&preview_path)),
            format!("rendom paint undo {} --last {}", shown(&out_glb), added_names.len()),
        ],
    ))
}

fn run_apply(rest: &[String]) -> Envelope {
    wrap("paint apply", do_apply(rest))
}

fn do_apply(rest: &[String]) -> Answer {
    let t0 = std::time::Instant::now();
    let words = Words::read(&COMMANDS[3], rest)?;
    let [target_raw] = words.exactly::<1>("<target>")?;
    let script_path = PathBuf::from(words.get("--from").unwrap_or(target_raw));

    // Try 2D PaintDocument first, then 3D ModelPaintDoc.
    let raw_text = std::fs::read_to_string(&script_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "brush.doc_missing",
            format!("could not read {}: {e}", script_path.display()),
            "supply an existing .paint.json script",
        )
    })?;
    let val: Value = serde_json::from_str(&raw_text).map_err(|e| {
        Error::new(
            Failure::Usage,
            "brush.doc_invalid",
            format!("invalid JSON in {}: {e}", script_path.display()),
            "check JSON syntax",
        )
    })?;
    let schema = val["schema"].as_str().unwrap_or("");

    if schema == rendom_brush::MODEL_PAINT_SCHEMA {
        let mut doc: ModelPaintDoc = serde_json::from_value(val).map_err(|e| {
            Error::new(Failure::Usage, "brush.doc_invalid", e.to_string(), "check rendom.paint.model/1 fields")
        })?;
        if let Some(sz) = words.get("--size") {
            let (w, _) = parse_wxh(sz, &words)?;
            doc.atlas_size = w;
        }
        let source = if Path::new(target_raw).extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            PathBuf::from(target_raw)
        } else {
            PathBuf::from(&doc.source_glb)
        };
        let mesh = rendom_model::read(&source)?;
        let surf = ModelSurface::analyze(&mesh, doc.atlas_size, 2026)?;
        let (_, painted) = surf.apply_document(&doc)?;
        let out_glb = words
            .get("--out")
            .map(PathBuf::from)
            .unwrap_or_else(|| source.with_extension("painted.glb"));
        rendom_model::write(&out_glb, &painted)?;
        if let Some(prev) = words.get("--preview") {
            write_model_before_after_png(Path::new(prev), &mesh, &painted, 512)?;
        }
        return Ok((
            json!({
                "kind": "model",
                "script": shown(&script_path),
                "out": shown(&out_glb),
                "atlas_size": doc.atlas_size,
                "strokes": doc.strokes.len(),
                "elapsed_ms": t0.elapsed().as_millis() as u64,
            }),
            vec![format!("inspect {}", shown(&out_glb))],
        ));
    }

    let doc: PaintDocument = serde_json::from_value(val).map_err(|e| {
        Error::new(Failure::Usage, "brush.doc_invalid", e.to_string(), "check rendom.paint.doc/1 fields")
    })?;
    let (w, h) = match words.get("--size") {
        Some(s) => parse_wxh(s, &words)?,
        None => (doc.width, doc.height),
    };
    let canvas = doc.replay_at(w, h)?;
    let out_png = words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(target_raw).with_extension("png"));
    canvas.save_png(&out_png, 0.85)?;
    Ok((
        json!({
            "kind": "canvas",
            "script": shown(&script_path),
            "out": shown(&out_png),
            "size": [w, h],
            "strokes": doc.strokes.len(),
            "elapsed_ms": t0.elapsed().as_millis() as u64,
        }),
        vec![format!("inspect {}", shown(&out_png))],
    ))
}

fn run_undo(rest: &[String]) -> Envelope {
    wrap("paint undo", do_undo(rest))
}

fn do_undo(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[4], rest)?;
    let [target_raw] = words.exactly::<1>("<target>")?;
    let by_name = words.get("--name");
    let by_author = words.get("--by");
    let last_n: usize = words.number("--last")?.unwrap_or(1);

    let path = PathBuf::from(target_raw);
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
        let sidecar = sidecar_path(&path);
        let mut doc = ModelPaintDoc::read(&sidecar)?;
        let source = PathBuf::from(&doc.source_glb);
        let mesh = rendom_model::read(&source)?;
        let surf = ModelSurface::analyze(&mesh, doc.atlas_size, 2026)?;
        let (_, before_mesh) = surf.apply_document(&doc)?;

        let removed = if let Some(n) = by_name {
            doc.undo_by_name(n)
        } else if let Some(a) = by_author {
            doc.undo_by_author(a)
        } else {
            doc.undo_last(last_n)
        };
        let (_, after_mesh) = surf.apply_document(&doc)?;
        let out_glb = words.get("--out").map(PathBuf::from).unwrap_or(path);
        rendom_model::write(&out_glb, &after_mesh)?;
        doc.write(&sidecar)?;
        if let Some(prev) = words.get("--preview") {
            write_model_before_after_png(Path::new(prev), &before_mesh, &after_mesh, 512)?;
        }
        return Ok((
            json!({
                "kind": "model",
                "out": shown(&out_glb),
                "removed": removed,
                "remaining_strokes": doc.strokes.len(),
            }),
            vec![format!("rendom paint stroke {} --where <place> --brush <name>", shown(&out_glb))],
        ));
    }

    let mut doc = PaintDocument::read(&path)?;
    let before_rgba = doc.replay()?.to_srgb_rgba(0.8);
    let removed = if let Some(n) = by_name {
        doc.undo_by_name(n)
    } else if let Some(a) = by_author {
        doc.undo_by_author(a)
    } else {
        doc.undo_last(last_n)
    };
    doc.write(&path)?;
    let after_rgba = doc.replay()?.to_srgb_rgba(0.8);
    let out_png = words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| path.with_extension("png"));
    rendom_brush::write_rgba_png(&out_png, doc.width, doc.height, &after_rgba)?;
    if let Some(prev) = words.get("--preview") {
        write_before_after_png(Path::new(prev), doc.width, doc.height, &before_rgba, &after_rgba, 512)?;
    }
    Ok((
        json!({
            "kind": "canvas",
            "document": shown(&path),
            "image": shown(&out_png),
            "removed": removed,
            "remaining_strokes": doc.strokes.len(),
        }),
        vec![format!("inspect {}", shown(&out_png))],
    ))
}

fn run_layers(rest: &[String]) -> Envelope {
    wrap("paint layers", do_layers(rest))
}

fn do_layers(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[5], rest)?;
    let [target_raw] = words.exactly::<1>("<target>")?;
    let path = PathBuf::from(target_raw);
    let mut doc = PaintDocument::read(&path)?;
    let mut changed = false;

    if let Some(name) = words.get("--show") {
        let meta = doc.layers.iter_mut().find(|l| l.name == name).ok_or_else(|| {
            Error::new(Failure::NotFound, "brush.unknown_layer", format!("no layer '{name}'"), "run rendom paint layers to list names")
        })?;
        meta.visible = true;
        changed = true;
    }
    if let Some(name) = words.get("--hide") {
        let meta = doc.layers.iter_mut().find(|l| l.name == name).ok_or_else(|| {
            Error::new(Failure::NotFound, "brush.unknown_layer", format!("no layer '{name}'"), "run rendom paint layers to list names")
        })?;
        meta.visible = false;
        changed = true;
    }
    if let Some(spec) = words.get("--opacity") {
        let (name, val_s) = spec.split_once('=').ok_or_else(|| words.wrong("--opacity expects NAME=0..1"))?;
        let val: f32 = val_s.parse().map_err(|_| words.wrong("invalid opacity value"))?;
        let meta = doc.layers.iter_mut().find(|l| l.name == name).ok_or_else(|| {
            Error::new(Failure::NotFound, "brush.unknown_layer", format!("no layer '{name}'"), "check layer name")
        })?;
        meta.opacity = val.clamp(0.0, 1.0);
        changed = true;
    }
    if let Some(spec) = words.get("--blend") {
        let (name, mode_s) = spec.split_once('=').ok_or_else(|| words.wrong("--blend expects NAME=MODE"))?;
        let mode = BlendMode::parse(mode_s).ok_or_else(|| words.wrong(format!("unknown blend mode '{mode_s}'")))?;
        let meta = doc.layers.iter_mut().find(|l| l.name == name).ok_or_else(|| {
            Error::new(Failure::NotFound, "brush.unknown_layer", format!("no layer '{name}'"), "check layer name")
        })?;
        meta.blend = mode;
        changed = true;
    }
    if changed {
        doc.write(&path)?;
        let out_png = words
            .get("--out")
            .map(PathBuf::from)
            .unwrap_or_else(|| path.with_extension("png"));
        doc.replay()?.save_png(&out_png, 0.85)?;
    }

    let summary: Vec<Value> = doc
        .layers
        .iter()
        .map(|l| {
            let count = doc.strokes.iter().filter(|s| s.layer == l.name).count();
            json!({
                "name": l.name,
                "visible": l.visible,
                "opacity": l.opacity,
                "blend": l.blend.name(),
                "strokes": count,
            })
        })
        .collect();
    Ok((json!({"document": shown(&path), "layers": summary}), vec![]))
}

fn run_cut_sheet(rest: &[String]) -> Envelope {
    wrap("paint cut-sheet", do_cut_sheet(rest))
}

fn do_cut_sheet(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[6], rest)?;
    let [sheet_raw] = words.exactly::<1>("<sheet.png>")?;
    let out_dir = PathBuf::from(words.get("--out").ok_or_else(|| words.wrong("--out DIR is required"))?);
    let prefix = words.get("--prefix").unwrap_or("stamp");
    let bg = words.get("--bg").unwrap_or("auto");
    let min_px: usize = words.number("--min-px")?.unwrap_or(64);
    let merge_gap: u32 = words.number("--merge-gap")?.unwrap_or(4);

    let report = cut_sheet(Path::new(sheet_raw), &out_dir, prefix, bg, min_px, merge_gap)?;
    Ok((
        serde_json::to_value(&report).unwrap(),
        vec![format!("rendom paint stroke <target> --stamp {} --where <place>", shown(&out_dir))],
    ))
}

fn run_export_tile(rest: &[String]) -> Envelope {
    wrap("paint export-tile", do_export_tile(rest))
}

fn do_export_tile(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[7], rest)?;
    let [target_raw] = words.exactly::<1>("<target>")?;
    let out_dir = PathBuf::from(words.get("--out").ok_or_else(|| words.wrong("--out DIR is required"))?);
    let blend = match words.get("--blend").unwrap_or("over") {
        "multiply" => TileBlend::Multiply,
        "over" => TileBlend::Over,
        other => return Err(words.wrong(format!("unknown tile --blend '{other}'; use over or multiply"))),
    };
    let thing = words.get("--thing").map(str::to_owned);
    let path = PathBuf::from(target_raw);

    let (canvas, default_space) = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
        let sidecar = sidecar_path(&path);
        let doc = ModelPaintDoc::read(&sidecar)?;
        let source = PathBuf::from(&doc.source_glb);
        let mesh = rendom_model::read(&source)?;
        let atlas: u32 = words.number("--atlas")?.unwrap_or(doc.atlas_size);
        let surf = ModelSurface::analyze(&mesh, atlas, 2026)?;
        let (c, _) = surf.apply_document(&doc)?;
        (c, TileSpace::Uv)
    } else {
        let doc = PaintDocument::read(&path)?;
        (doc.replay()?, TileSpace::Screen)
    };

    let space = match words.get("--space") {
        Some("screen") => TileSpace::Screen,
        Some("uv") => TileSpace::Uv,
        Some("object") => TileSpace::Object,
        Some(other) => return Err(words.wrong(format!("unknown --space '{other}'; use screen or uv"))),
        None => default_space,
    };
    let manifest = canvas.export_tile(
        &out_dir,
        space,
        [canvas.width, canvas.height],
        [0, 0, canvas.width, canvas.height],
        blend,
        thing,
        None,
        None,
    )?;
    Ok((
        json!({
            "tile": shown(&out_dir.join("tile.json")),
            "manifest": manifest,
        }),
        vec![format!("rendom shot paint put {}", shown(&out_dir))],
    ))
}

fn run_sheet(rest: &[String]) -> Envelope {
    wrap("paint sheet", do_sheet(rest))
}

fn do_sheet(rest: &[String]) -> Answer {
    let words = Words::read(&COMMANDS[8], rest)?;
    let out_dir = PathBuf::from(words.get("--out").ok_or_else(|| words.wrong("--out DIR is required"))?);
    let size: u32 = words.number("--size")?.unwrap_or(2048);
    let seed: u64 = words.number("--seed")?.unwrap_or(2026);
    let report = generate_specimen_sheets(&out_dir, size, seed)?;
    Ok((
        serde_json::to_value(&report).unwrap(),
        vec![format!("inspect {}", shown(&out_dir.join("sheet_white.png")))],
    ))
}

// ---------------------------------------------------------------------------
// Target & argument parsing helpers
// ---------------------------------------------------------------------------

enum PaintTarget {
    Canvas2D(PathBuf),
    Model3D {
        glb_path: PathBuf,
        object_name: Option<String>,
    },
}

fn resolve_target(target_raw: &str, scene_opt: Option<&str>) -> Result<PaintTarget, Error> {
    let p = PathBuf::from(target_raw);
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
        return Ok(PaintTarget::Model3D {
            glb_path: p,
            object_name: None,
        });
    }
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        return Ok(PaintTarget::Canvas2D(p));
    }
    // Otherwise resolve as an object name inside `--scene` (or `scene.json` in cwd).
    let scene_path = PathBuf::from(scene_opt.unwrap_or("scene.json"));
    if scene_path.is_file() {
        let scene = Scene::load_file(&scene_path)?;
        if let Some(obj) = scene.objects.iter().find(|o| o.name.as_str() == target_raw) {
            if let Build::Mesh { file, .. } = &obj.build {
                let base = scene_path.parent().unwrap_or(Path::new("."));
                return Ok(PaintTarget::Model3D {
                    glb_path: base.join(file),
                    object_name: Some(target_raw.to_owned()),
                });
            }
            return Err(Error::new(
                Failure::Refused,
                "brush.not_mesh",
                format!("object '{target_raw}' is not a mesh; paint models or export a frame tile"),
                "use a .glb mesh object or paint a 2D .paint.json tile",
            ));
        }
        return Err(Error::new(
            Failure::NotFound,
            "brush.unknown_object",
            format!("no object named '{target_raw}' in {}", scene_path.display()),
            "check object names with rendom scene show or pass a .glb / .paint.json file",
        ));
    }
    // Fallback: treat bare name ending without extension as a new 2D canvas `<name>.paint.json` if not a scene object.
    Ok(PaintTarget::Canvas2D(PathBuf::from(format!("{target_raw}.paint.json"))))
}

fn resolve_brush_or_stamp(
    brush_arg: Option<&str>,
    stamp_arg: Option<&str>,
    words: &Words,
) -> Result<(Option<BrushKind>, Option<String>), Error> {
    if let Some(st) = stamp_arg {
        return Ok((None, Some(st.to_owned())));
    }
    let Some(b) = brush_arg else {
        return Ok((Some(BrushKind::Bristle), None));
    };
    let lower = b.trim().to_ascii_lowercase().replace('_', "-");
    if let Some(pack) = lower.strip_suffix("-stamp") {
        return Ok((None, Some(pack.to_owned())));
    }
    if BUILTIN_PACKS.contains(&lower.as_str()) {
        return Ok((None, Some(lower)));
    }
    if let Some(kind) = BrushKind::parse(&lower) {
        return Ok((Some(kind), None));
    }
    // If the caller passed a PNG path directly to --brush, treat as stamp tip!
    if Path::new(b).exists() {
        return Ok((None, Some(b.to_owned())));
    }
    Err(words.wrong(format!(
        "unknown --brush '{b}'; run rendom paint list --kind brushes or --kind stamps"
    )))
}

fn parse_wxh(spec: &str, words: &Words) -> Result<(u32, u32), Error> {
    if let Some((a, b)) = spec.split_once('x').or_else(|| spec.split_once('X')) {
        let w: u32 = a.trim().parse().map_err(|_| words.wrong(format!("bad width in '{spec}'")))?;
        let h: u32 = b.trim().parse().map_err(|_| words.wrong(format!("bad height in '{spec}'")))?;
        return Ok((w.clamp(64, 8192), h.clamp(64, 8192)));
    }
    let s: u32 = spec.trim().parse().map_err(|_| words.wrong(format!("bad size '{spec}'; use WxH or N")))?;
    let s = s.clamp(64, 8192);
    Ok((s, s))
}

fn parse_size_m(spec: &str, diameter_m: f32, words: &Words) -> Result<f32, Error> {
    let t = spec.trim();
    if let Some(m) = t.strip_suffix("mm") {
        let v: f32 = m.parse().map_err(|_| words.wrong(format!("bad --size '{t}'")))?;
        return Ok((v * 0.001).max(0.001));
    }
    if let Some(m) = t.strip_suffix('m') {
        let v: f32 = m.parse().map_err(|_| words.wrong(format!("bad --size '{t}'")))?;
        return Ok(v.max(0.001));
    }
    let frac: f32 = t.parse().map_err(|_| words.wrong(format!("bad --size '{t}'; use metres like 0.04m or fraction like 0.08")))?;
    Ok((frac * diameter_m).max(0.002))
}

fn parse_2d_where(expr: &str) -> Result<Vec<[f32; 2]>, Error> {
    let t = expr.trim();
    if let Some(rest) = t.strip_prefix("line:").or_else(|| t.strip_prefix("poly:")) {
        let mut pts = Vec::new();
        for tok in rest.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let (xs, ys) = tok.split_once(',').ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "brush.bad_line",
                    format!("expected x,y pair in '{tok}'"),
                    "use line:x0,y0;x1,y1;... with normalized coordinates 0..1",
                )
            })?;
            let x: f32 = xs.trim().parse().map_err(|_| Error::new(Failure::Usage, "brush.bad_line", format!("bad x '{xs}'"), "use 0..1"))?;
            let y: f32 = ys.trim().parse().map_err(|_| Error::new(Failure::Usage, "brush.bad_line", format!("bad y '{ys}'"), "use 0..1"))?;
            pts.push([x, y]);
        }
        if pts.is_empty() {
            return Err(Error::new(Failure::Usage, "brush.bad_line", "line has no points", "supply x0,y0;x1,y1"));
        }
        return Ok(pts);
    }
    if let Some(rest) = t.strip_prefix("box:") {
        let nums: Vec<f32> = rest
            .split([',', ':', ' '])
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        if nums.len() == 4 {
            let [x, y, w, h] = [nums[0], nums[1], nums[2], nums[3]];
            return Ok(vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]]);
        }
    }
    if let Some(rest) = t.strip_prefix("at:") {
        if let Some((xs, ys)) = rest.split_once(',') {
            if let (Ok(x), Ok(y)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>()) {
                return Ok(vec![[x, y]]);
            }
        }
    }
    // Default expressive sweep across canvas for `all`.
    Ok(vec![[0.12, 0.52], [0.50, 0.44], [0.88, 0.54]])
}

fn parse_2d_box_points(expr: &str) -> Vec<[f32; 2]> {
    if let Some(rest) = expr.trim().strip_prefix("box:") {
        let nums: Vec<f32> = rest
            .split([',', ':', ' '])
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect();
        if nums.len() == 4 {
            return vec![[nums[0], nums[1]], [nums[2], nums[3]]];
        }
    }
    vec![[0.05, 0.05], [0.90, 0.90]]
}

fn sidecar_path(glb: &Path) -> PathBuf {
    with_suffix(glb, ".paint.json")
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn run_model(rest: &[String]) -> Envelope {
    wrap("paint model", do_model(rest))
}

fn parse_vec3_csv(s: &str, flag: &str) -> Result<[f32; 3], Error> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|t| t.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("bad {flag} \"{s}\""),
                format!("pass {flag} x,y,z"),
            )
        })?;
    if vals.len() != 3 {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("{flag} needs 3 comma-separated numbers, got \"{s}\""),
            format!("pass {flag} x,y,z"),
        ));
    }
    Ok([vals[0], vals[1], vals[2]])
}

fn do_model(rest: &[String]) -> Answer {
    let cmd = COMMANDS
        .iter()
        .find(|c| c.path == ["paint", "model"])
        .expect("paint model registered");
    let words = Words::read(cmd, rest)?;
    let [model_str] = words.exactly::<1>("<model>")?;
    let out_str = words.get("--out").ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "cli.usage",
            "missing required --out OUT.glb",
            "pass --out <path.glb>",
        )
    })?;

    let mut cfg = ModelStrokeConfig::default();
    if let Some(m) = words.get("--manner") {
        cfg.manner = Manner::parse(m).ok_or_else(|| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown --manner \"{m}\""),
                "use gouache or ink",
            )
        })?;
    }
    if let Some(n) = words.number::<usize>("--strokes")? {
        cfg.strokes = n;
    }
    if let Some(f) = words.number::<f32>("--loose")? {
        cfg.loose = f;
    }
    if let Some(fl) = words.get("--flow") {
        cfg.flow = SurfaceFlow::parse(fl).ok_or_else(|| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown --flow \"{fl}\""),
                "use auto, contour, slope, or vertical",
            )
        })?;
    }
    if let Some(foc) = words.get("--focus") {
        if let Some(part) = foc.strip_prefix("part:") {
            cfg.focus = Some(ModelFocus::Part(part.trim().to_owned()));
        } else {
            cfg.focus = Some(ModelFocus::Point(parse_vec3_csv(foc, "--focus")?));
        }
    }
    cfg.part_filter = words.get("--part").map(str::to_owned);
    if let Some(l) = words.get("--light") {
        cfg.light_dir = parse_vec3_csv(l, "--light")?;
    }
    if let Some(c) = words.get("--warm") {
        cfg.tones[0] = Some(parse_colour(c)?);
    }
    if let Some(c) = words.get("--mid") {
        cfg.tones[1] = Some(parse_colour(c)?);
    }
    if let Some(c) = words.get("--cool") {
        cfg.tones[2] = Some(parse_colour(c)?);
    }
    if let Some(a) = words.number::<u32>("--atlas")? {
        cfg.atlas_size = a;
    }
    let map_out = words.get("--map-out").map(PathBuf::from);
    let mask_out = words.get("--mask-out").map(PathBuf::from);
    let preview_out = words.get("--preview").map(PathBuf::from);
    if let Some(s) = words.number::<u64>("--seed")? {
        cfg.seed = s;
    }

    let t0 = std::time::Instant::now();
    let in_path = PathBuf::from(model_str);
    let out_path = PathBuf::from(out_str);
    let before_mesh = rendom_model::read_any(&in_path)?;
    let res = paint_model_strokes(&before_mesh, &cfg)?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "brush.write",
                    format!("cannot create {}: {e}", shown(parent)),
                    "check output permissions",
                )
            })?;
        }
    }
    rendom_model::write(&out_path, &res.mesh)?;

    let mut written_maps = Vec::new();
    let mut written_masks = Vec::new();
    let multi = res.materials.len() > 1;
    let derive_mat_path = |base: &Path, mat: &str| -> PathBuf {
        if !multi {
            return base.to_path_buf();
        }
        let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("map");
        let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("png");
        let safe: String = mat
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        base.with_file_name(format!("{stem}_{safe}.{ext}"))
    };

    if let Some(ref mp) = map_out {
        for m in &res.materials {
            let p = derive_mat_path(mp, &m.material_name);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            write_rgba_png(&p, m.size, m.size, &m.colour_rgba)?;
            written_maps.push(shown(&p));
        }
    }
    if let Some(ref kp) = mask_out {
        for m in &res.materials {
            let p = derive_mat_path(kp, &m.material_name);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            write_rgba_png(&p, m.size, m.size, &m.mask_rgba)?;
            written_masks.push(shown(&p));
        }
    }
    let preview_shown = if let Some(ref pp) = preview_out {
        if let Some(parent) = pp.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let (pb, pa) = match &res.preview_pair {
            Some((b, a)) => (b, a),
            None => (&before_mesh, &res.mesh),
        };
        write_model_before_after_90_png(pp, pb, pa, 768)?;
        Some(shown(pp))
    } else {
        None
    };

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let mat_names: Vec<&str> = res.materials.iter().map(|m| m.material_name.as_str()).collect();
    let data = json!({
        "model": shown(&in_path),
        "out": shown(&out_path),
        "manner": cfg.manner.name(),
        "flow": cfg.flow.name(),
        "loose": cfg.loose,
        "seed": cfg.seed,
        "materials": mat_names,
        "strokes": res.total_strokes,
        "by_scale": res.by_scale,
        "coverage": res.coverage_fraction,
        "maps": written_maps,
        "masks": written_masks,
        "preview": preview_shown,
        "ms": elapsed_ms,
    });

    Ok((
        data,
        vec![format!(
            "Painted {} strokes onto {} ({:.0}% coverage, {} ms) -> {}",
            res.total_strokes,
            mat_names.join(", "),
            res.coverage_fraction * 100.0,
            elapsed_ms,
            shown(&out_path)
        )],
    ))
}
