//! `rendom table show|filter|set|convert|make|clean`: inspect, filter, edit (with one-revision undo via
//! `rendom-store`), and convert piece/point tables (`.rtab` and legacy `.json`).

use crate::commands::{shown, usage_error};
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Column, Digest, Envelope, Error, Failure, Kind, Name, Shape, Table};
use rendom_scene::{TABLE_BIN_SCHEMA, TABLE_EXT, TableFile, TableMaker};
use crate::commands::words::{complete, of_store};
use rendom_store::{MutateOptions, NoopHook, SceneStore, StoreError};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

mod apart;
mod makers;

pub(crate) use makers::exec_break;

const SHOW_USAGE: &str = "rendom table show (NAME | --object NAME | --file FILE) [--scene FILE] \
                          [--columns C1,C2] [--ids ID1,ID2] [--offset N] [--limit N] [--json]";
const FILTER_USAGE: &str = "rendom table filter (NAME | --object NAME | --file FILE) [--scene FILE] \
                            [--where EXPR]... [--columns C1,C2] [--offset N] [--limit N] \
                            [--count-only] [--json]";
const SET_USAGE: &str = "rendom table set (NAME | --object NAME) [--scene FILE] \
                         ( --where EXPR... | --ids ID1,ID2 | --rows I1,I2 | --all ) \
                         --set COL[.COMP][+|-|*]=VAL [--by NAME] [--expect-rev N] [--dry-run] [--json]";
const CONVERT_USAGE: &str = "rendom table convert (--dir DIR | --scene FILE | --file FILE) \
                             [--out PATH] [--dry-run] [--json]";

const MAKE_USAGE: &str = "rendom table make ([NAME]... | NAME --builtin KIND [KEY=VALUE]... [--land T | --fall T]) \
                          [--scene FILE] [--by NAME] [--expect-rev N] [--dry-run] [--json]";
const BREAK_USAGE: &str = "rendom table break NAME [KEY=VALUE]... [--at T] [--ids ID1,ID2] \
                           [--scene FILE] [--by NAME] [--expect-rev N] [--dry-run] [--json]";
const APART_USAGE: &str = "rendom table apart NAME --at T [--ids ID1,ID2] \
                           [--scene FILE] [--by NAME] [--expect-rev N] [--dry-run] [--json]";
const CLEAN_USAGE: &str = "rendom table clean [--scene FILE] [--yes] [--dry-run] [--json]";

const MAKE_ARGS: &[Arg] = &[
    Arg {
        name: "NAME",
        value: "",
        required: false,
        unit: "object name",
        default: "all objects",
        about: "Objects, copies or members whose table is made; several may follow each other.",
    },
    Arg {
        name: "--builtin",
        value: "KIND",
        required: false,
        unit: "wall, round_wall, window_frame, scatter or dust",
        default: "what the object says",
        about: "Gives the one object named a table that the engine makes, without a script. If there is no such object it is added, with the keys that follow as in scene add; with.KNOB=VALUE turns a knob. Knobs: rendom guide list tables wall. A scatter with with.on=THING lies on that thing instead of hanging in the air: rendom guide list tables lie.",
    },
    Arg {
        name: "--land",
        value: "T",
        required: false,
        unit: "a strike or seconds",
        default: "they stand from the beginning",
        about: "The stones of a wall fly in and stop dead at T (calls the same arrival motion as `rendom scene motion add NAME arrival land=T`; edit later with `scene motion set`).",
    },
    Arg {
        name: "--fall",
        value: "T",
        required: false,
        unit: "a strike or seconds",
        default: "they hang still",
        about: "Scattered things come down from this time on, and are not there before it. Say it again if the strike moves.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file; its folder holds the scripts and the tables.",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "writer name",
        default: "unnamed",
        about: "Writer name recorded in the revision log.",
    },
    Arg {
        name: "--expect-rev",
        value: "N",
        required: false,
        unit: "revision number",
        default: "none",
        about: "Refuse with scene.rev_conflict if the current revision differs.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Show what would be made and the programs that would be started; run nothing.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const APART_ARGS: &[Arg] = &[
    Arg {
        name: "NAME",
        value: "",
        required: true,
        unit: "object name",
        default: "none (required)",
        about: "An object of copies. They must stand upright and at rest at the moment.",
    },
    Arg {
        name: "--at",
        value: "T",
        required: true,
        unit: "a strike or seconds",
        default: "none (required)",
        about: "The first moment at which the pieces are there and the copy is not. Nothing is to be seen of it.",
    },
    Arg {
        name: "--ids",
        value: "ID1,ID2",
        required: false,
        unit: "comma-separated whole numbers",
        default: "all copies",
        about: "Only these copies; the others stay copies.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file updated as one revision with undo; the table is written beside it.",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "writer name",
        default: "unnamed",
        about: "Writer name recorded in the revision log.",
    },
    Arg {
        name: "--expect-rev",
        value: "N",
        required: false,
        unit: "revision number",
        default: "none",
        about: "Refuse with scene.rev_conflict if the current revision differs.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Cut and check, and say how many parts there would be; write nothing.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const APART_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "An unknown word, no NAME or no --at.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "No object of this name.",
    },
    ErrorDoc {
        code: "apart.no_copies",
        failure: Failure::Refused,
        when: "The object holds no copies, or none with these ids.",
    },
    ErrorDoc {
        code: "apart.leans",
        failure: Failure::Refused,
        when: "A copy leans, by its table or in the wind; its pieces are boxes and stand upright.",
    },
    ErrorDoc {
        code: "apart.moves",
        failure: Failure::Refused,
        when: "A copy still moves at that moment, or is not there yet.",
    },
    ErrorDoc {
        code: "apart.already",
        failure: Failure::Refused,
        when: "Copies of this object come apart already.",
    },
];

const BREAK_ARGS: &[Arg] = &[
    Arg {
        name: "NAME",
        value: "",
        required: true,
        unit: "object name",
        default: "none (required)",
        about: "A solid object or one of pieces. Each stone stays one piece until the blow reaches it; those out of reach stay whole.",
    },
    Arg {
        name: "KEY=VALUE",
        value: "",
        required: false,
        unit: "grain, grows, into, from, speed, along, reach and fine ones",
        default: "those of rendom guide list tables break",
        about: "How it is cut (grain, into) and how the parts fly (from, speed, along, reach, tumble). Ranges and meaning: rendom guide list tables break.",
    },
    Arg {
        name: "--at",
        value: "T",
        required: false,
        unit: "a strike or seconds",
        default: "it is cut at once and stands",
        about: "The moment of the blow: adds the motions shatter and fall. Turn it later with scene motion set NAME.fall.gravity 5, and lead the parts round things with scene motion add NAME follow.",
    },
    Arg {
        name: "--ids",
        value: "ID1,ID2",
        required: false,
        unit: "comma-separated whole numbers",
        default: "all pieces",
        about: "Break only these pieces of the object; the others stay whole, and stay where they are if the blow does not reach them.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file updated as one revision with undo; the table is written beside it.",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "writer name",
        default: "unnamed",
        about: "Writer name recorded in the revision log.",
    },
    Arg {
        name: "--expect-rev",
        value: "N",
        required: false,
        unit: "revision number",
        default: "none",
        about: "Refuse with scene.rev_conflict if the current revision differs.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Cut and check, and say how many parts there would be; write nothing.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const BREAK_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "An unknown word, or no NAME.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "No object of this name; a part, repeat or group cannot be broken.",
    },
    ErrorDoc {
        code: "knob.unknown",
        failure: Failure::Refused,
        when: "No knob is called so; the answer names the nearest.",
    },
    ErrorDoc {
        code: "knob.outside",
        failure: Failure::Refused,
        when: "A knob is outside its range.",
    },
    ErrorDoc {
        code: "fracture.too_many",
        failure: Failure::Refused,
        when: "The grain is so small that a piece falls into more than 4096 parts.",
    },
    ErrorDoc {
        code: "fracture.no_hit",
        failure: Failure::Refused,
        when: "The blow is so far away that no stone breaks.",
    },
    ErrorDoc {
        code: "fracture.already",
        failure: Failure::Refused,
        when: "The object was broken before; undo that, or name the pieces with --ids.",
    },
];

const CLEAN_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file; the folder tables beside it is looked through.",
    },
    Arg {
        name: "--yes",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Remove the files that are listed as old. Without it nothing is removed.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "on without --yes",
        about: "Only show; the same as leaving --yes out.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const MADE_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "An unknown word, or --scene is missing.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "No object of this name has a table with made_by, or no built-in table or knob is called so.",
    },
    ErrorDoc {
        code: "knob.outside",
        failure: Failure::Refused,
        when: "A knob of a built-in table is outside its range.",
    },
    ErrorDoc {
        code: "table.script",
        failure: Failure::Refused,
        when: "The script is not a file in the folder of the film.",
    },
    ErrorDoc {
        code: "table.maker_failed",
        failure: Failure::Engine,
        when: "The script ended with an error or gave no table; the scene stays as it was.",
    },
    ErrorDoc {
        code: "table.no_python",
        failure: Failure::Engine,
        when: "Python cannot be started; the variable RENDOM_PYTHON names another one.",
    },
    ErrorDoc {
        code: "table.stale",
        failure: Failure::Refused,
        when: "Script, parameters or size of an object have changed since its table was made.",
    },
    ErrorDoc {
        code: "table.clean",
        failure: Failure::Engine,
        when: "A file of the film cannot be read, so nobody knows what it speaks of; nothing is removed.",
    },
];

const SHOW_ARGS: &[Arg] = &[
    Arg {
        name: "[name]",
        value: "",
        required: false,
        unit: "object name",
        default: "none (same as --object NAME)",
        about: "Name of the pieces or points object in --scene (default scene.json).",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file containing the object.",
    },
    Arg {
        name: "--object",
        value: "NAME",
        required: false,
        unit: "object name",
        default: "none (or pass positional NAME)",
        about: "Name of the pieces or points object in --scene.",
    },
    Arg {
        name: "--file",
        value: "FILE",
        required: false,
        unit: "path",
        default: "none (alternative to --scene + --object)",
        about: "Direct path to a .rtab or .json table file.",
    },
    Arg {
        name: "--columns",
        value: "C1,C2",
        required: false,
        unit: "comma-separated column names",
        default: "all columns",
        about: "Subset of columns to include in the output.",
    },
    Arg {
        name: "--ids",
        value: "ID1,ID2",
        required: false,
        unit: "comma-separated whole numbers",
        default: "all rows",
        about: "Show only rows whose id matches one of these values.",
    },
    Arg {
        name: "--offset",
        value: "N",
        required: false,
        unit: "row index (>= 0)",
        default: "0",
        about: "Number of rows to skip before printing.",
    },
    Arg {
        name: "--limit",
        value: "N",
        required: false,
        unit: "row count (>= 0)",
        default: "20",
        about: "Maximum number of rows to return (0 returns summary only).",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const FILTER_ARGS: &[Arg] = &[
    Arg {
        name: "[name]",
        value: "",
        required: false,
        unit: "object name",
        default: "none (same as --object NAME)",
        about: "Name of the pieces or points object in --scene (default scene.json).",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file containing the object.",
    },
    Arg {
        name: "--object",
        value: "NAME",
        required: false,
        unit: "object name",
        default: "none (or pass positional NAME)",
        about: "Name of the pieces or points object in --scene.",
    },
    Arg {
        name: "--file",
        value: "FILE",
        required: false,
        unit: "path",
        default: "none (alternative to --scene + --object)",
        about: "Direct path to a .rtab or .json table file.",
    },
    Arg {
        name: "--where",
        value: "EXPR",
        required: false,
        unit: "col[.x|y|z|w|0..3] (==|!=|<|<=|>|>=) number",
        default: "match all rows (repeatable, AND-combined)",
        about: "Filter predicate on a column or vector component.",
    },
    Arg {
        name: "--columns",
        value: "C1,C2",
        required: false,
        unit: "comma-separated column names",
        default: "all columns",
        about: "Subset of columns to include in matching rows.",
    },
    Arg {
        name: "--offset",
        value: "N",
        required: false,
        unit: "row index (>= 0)",
        default: "0",
        about: "Number of matched rows to skip.",
    },
    Arg {
        name: "--limit",
        value: "N",
        required: false,
        unit: "row count (>= 0)",
        default: "20",
        about: "Maximum number of matched rows to return.",
    },
    Arg {
        name: "--count-only",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Return only the match count without row payloads.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const SET_ARGS: &[Arg] = &[
    Arg {
        name: "[name]",
        value: "",
        required: false,
        unit: "object name",
        default: "none (same as --object NAME)",
        about: "Name of the pieces or points object whose rows are changed.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "scene.json in this folder",
        about: "Scene JSON file updated as one revision with undo.",
    },
    Arg {
        name: "--object",
        value: "NAME",
        required: false,
        unit: "object name",
        default: "none (or pass positional NAME)",
        about: "Name of the pieces or points object whose rows are changed.",
    },
    Arg {
        name: "--where",
        value: "EXPR",
        required: false,
        unit: "col[.comp] op number",
        default: "none (repeatable; supply --where, --ids, --rows, or --all)",
        about: "Select rows matching all --where predicates.",
    },
    Arg {
        name: "--ids",
        value: "ID1,ID2",
        required: false,
        unit: "comma-separated whole numbers",
        default: "none",
        about: "Select rows by piece or point id.",
    },
    Arg {
        name: "--rows",
        value: "I1,I2",
        required: false,
        unit: "comma-separated 0-based row indices",
        default: "none",
        about: "Select rows by 0-based row index.",
    },
    Arg {
        name: "--all",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Apply --set assignments to every row in the table.",
    },
    Arg {
        name: "--set",
        value: "COL[.COMP][+|-|*]=VAL",
        required: true,
        unit: "assignment (repeatable)",
        default: "none (required)",
        about: "Set or adjust a column or component (e.g. rest_place.z+=0.25, full_size*=1.2 or colour=[0.8,0.8,0.9]).",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "writer name",
        default: "unnamed",
        about: "Writer name recorded in the revision log.",
    },
    Arg {
        name: "--expect-rev",
        value: "N",
        required: false,
        unit: "revision number",
        default: "none",
        about: "Refuse with scene.rev_conflict if the current revision differs.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Validate edits and preview changed rows without writing any file.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const CONVERT_ARGS: &[Arg] = &[
    Arg {
        name: "--dir",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "none (pass one of --dir, --scene, or --file)",
        about: "Film folder whose JSON tables (and scenes when --out is given) are converted to .rtab.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "path",
        default: "none",
        about: "Single scene JSON file whose external JSON tables are converted to .rtab.",
    },
    Arg {
        name: "--file",
        value: "FILE",
        required: false,
        unit: "path",
        default: "none",
        about: "Single external JSON table file to convert to .rtab.",
    },
    Arg {
        name: "--out",
        value: "PATH",
        required: false,
        unit: "output folder or file path",
        default: "new .rtab files beside existing tables (never touches old files)",
        about: "Destination folder (for --dir) or file (for --scene/--file); old files stay untouched.",
    },
    Arg {
        name: "--dry-run",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Compute digests and sizes without writing any file.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Accepted for consistency; always prints one JSON envelope on stdout.",
    },
];

const TABLE_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Missing required flags, invalid predicate/assignment syntax, or conflicting arguments.",
    },
    ErrorDoc {
        code: "scene.missing",
        failure: Failure::NotFound,
        when: "The --scene file does not exist.",
    },
    ErrorDoc {
        code: "scene.unknown_name",
        failure: Failure::NotFound,
        when: "The named --object does not exist in --scene or has no table.",
    },
    ErrorDoc {
        code: "table.missing",
        failure: Failure::NotFound,
        when: "The table file cannot be found on disk.",
    },
    ErrorDoc {
        code: "table.damaged",
        failure: Failure::Refused,
        when: "A binary .rtab file is shortened, corrupt, or fails its header/column SHA-256.",
    },
    ErrorDoc {
        code: "table.digest_mismatch",
        failure: Failure::Refused,
        when: "A referenced table file does not match the digest pinned in the scene.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["table", "make"],
        topic: "scene",
        summary: "Make the tables anew whose script, parameters or size have changed, as one revision.",
        usage: MAKE_USAGE,
        args: MAKE_ARGS,
        example: Example {
            command: "rendom table make --scene scene.json --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.dry_run=true, data.tables and data.commands.",
        },
        errors: MADE_ERRORS,
        next: "Look at the rows with rendom table show --file, or undo the revision: the old files stay.",
        needs_gpu: false,
        run: Action::Json(run_make),
    },
    Command {
        path: &["table", "break"],
        topic: "breaking",
        summary: "Cut a thing into parts that fit together exactly, and throw them with a blow.",
        usage: BREAK_USAGE,
        args: BREAK_ARGS,
        example: Example {
            command: "rendom table break still_box grain=0.3 speed=5 --at 1.0 --by anna --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.parts, data.largest and data.dry_run=true.",
        },
        errors: BREAK_ERRORS,
        next: "Draw a frame shortly after the blow, or lead the parts with rendom scene motion add NAME follow.",
        needs_gpu: false,
        run: Action::Json(makers::run_break),
    },
    Command {
        path: &["table", "apart"],
        topic: "breaking",
        summary: "Turn copies into flying pieces at T.",
        usage: APART_USAGE,
        args: APART_ARGS,
        example: Example {
            command: "rendom table apart towers --at 2.0 --ids 3 --by anna --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.copies, data.pieces, data.objects and data.dry_run=true.",
        },
        errors: APART_ERRORS,
        next: "Give the new object its motion: rendom scene motion add NAME_apart fall at=2.0.",
        needs_gpu: false,
        run: Action::Json(apart::run_apart),
    },
    Command {
        path: &["table", "clean"],
        topic: "scene",
        summary: "Show table files that nothing in the film speaks of; --yes removes them.",
        usage: CLEAN_USAGE,
        args: CLEAN_ARGS,
        example: Example {
            command: "rendom table clean --scene scene.json",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.removed=false, data.old and data.old_bytes.",
        },
        errors: MADE_ERRORS,
        next: "Repeat with --yes to remove what is listed under old.",
        needs_gpu: false,
        run: Action::Json(run_clean),
    },
    Command {
        path: &["table", "show"],
        topic: "scene",
        summary: "Show columns and rows of a table as text and JSON.",
        usage: SHOW_USAGE,
        args: SHOW_ARGS,
        example: Example {
            command: "rendom table show --scene scene.json --object wall --limit 4",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.rows_total, data.columns, data.rows, and data.text.",
        },
        errors: TABLE_ERRORS,
        next: "Filter rows with rendom table filter or edit rows with rendom table set.",
        needs_gpu: false,
        run: Action::Json(run_show),
    },
    Command {
        path: &["table", "filter"],
        topic: "scene",
        summary: "Filter rows of a piece or point table by column or component predicates.",
        usage: FILTER_USAGE,
        args: FILTER_ARGS,
        example: Example {
            command: "rendom table filter --scene scene.json --object wall --where \"id >= 2\"",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.matched, data.rows, and data.text.",
        },
        errors: TABLE_ERRORS,
        next: "Modify the matched rows as one revision with rendom table set.",
        needs_gpu: false,
        run: Action::Json(run_filter),
    },
    Command {
        path: &["table", "set"],
        topic: "scene",
        summary: "Change selected rows of an object's table as one revision with undo.",
        usage: SET_USAGE,
        args: SET_ARGS,
        example: Example {
            command: "rendom table set --scene scene.json --object wall --where \"id == 1\" --set \"rest_place.z+=0.1\" --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.dry_run=true, data.rows_changed, and preview text.",
        },
        errors: TABLE_ERRORS,
        next: "Inspect the changed rows with rendom table show or render a frame.",
        needs_gpu: false,
        run: Action::Json(run_set),
    },
    Command {
        path: &["table", "convert"],
        topic: "scene",
        summary: "Convert one JSON table, one scene, or a whole film folder to .rtab without touching old files.",
        usage: CONVERT_USAGE,
        args: CONVERT_ARGS,
        example: Example {
            command: "rendom table convert --scene scene.json --dry-run",
            needs_gpu: false,
            expect: "JSON envelope with ok=true, data.dry_run=true, data.converted_tables, and byte totals.",
        },
        errors: TABLE_ERRORS,
        next: "Load or render the converted scene with rendom frame or rendom render draft.",
        needs_gpu: false,
        run: Action::Json(run_convert),
    },
];

// ============================================================================
// Shared table loading, predicates, assignments, and text formatting
// ============================================================================

enum TableSource {
    File(PathBuf),
    SceneObject { scene: PathBuf, object: String },
}

struct LoadedSource {
    source_label: String,
    format: &'static str,
    object: Option<String>,
    maker: Option<TableMaker>,
    table: Table,
    is_points: bool,
    /// When loaded from an external table referenced by a scene, the relative path in the scene.
    external_rel: Option<String>,
    /// The shapes of its table file; they go on with the rows.
    shapes: Vec<Shape>,
    /// The shapes that the scene holds itself.
    scene_shapes: Vec<Shape>,
}

/// How many shapes a table has, where they stand and how large they are; null: all its pieces are boxes.
fn shapes_told(loaded: &LoadedSource) -> Value {
    let (all, place) = match loaded.shapes.is_empty() {
        true => (&loaded.scene_shapes, "scene"),
        false => (&loaded.shapes, "table file"),
    };
    if all.is_empty() {
        return Value::Null;
    }
    let faces: usize = all.iter().map(|shape| shape.faces.len()).sum();
    json!({"count": all.len(), "in": place, "faces": faces, "bytes": 48 * all.len() + 16 * faces})
}

/// `to_change`: refuse rows that the scene does not hold itself.
fn load_source(source: &TableSource, to_change: bool) -> Result<LoadedSource, Error> {
    match source {
        TableSource::File(path) => {
            let bytes = std::fs::read(path).map_err(|e| {
                let failure = if e.kind() == std::io::ErrorKind::NotFound {
                    Failure::NotFound
                } else {
                    Failure::Engine
                };
                Error::new(
                    failure,
                    "table.missing",
                    format!("cannot read table \"{}\": {e}", shown(path)),
                    "check the path to the table file",
                )
                .at(&shown(path), 1)
            })?;
            let format = if bytes.starts_with(rendom_scene::TABLE_MAGIC) {
                "rtab"
            } else {
                "json"
            };
            let tf = TableFile::read_bytes(&shown(path), &bytes)?;
            let is_points = tf.columns.is_points();
            Ok(LoadedSource {
                source_label: shown(path),
                format,
                object: None,
                maker: Some(tf.maker),
                table: tf.columns,
                is_points,
                external_rel: None,
                shapes: tf.shapes,
                scene_shapes: Vec::new(),
            })
        }
        TableSource::SceneObject { scene, object } => {
            let mut objects = load::builds(scene)?;
            let Some(at) = objects.iter().position(|o| o.name == *object) else {
                let known: Vec<&str> = objects.iter().map(|o| o.name.as_str()).collect();
                return Err(Error::new(
                    Failure::NotFound,
                    "scene.unknown_name",
                    format!("no object \"{object}\"; known: {}", known.join(", ")),
                    "pass an existing object name to --object",
                ));
            };
            let obj = objects.swap_remove(at);
            if to_change {
                load::may_change_rows(scene, &obj)?;
            }
            let external_rel = obj.file.clone();

            let (table, is_points) = match &obj.build {
                rendom_scene::Build::Pieces { table, .. }
                | rendom_scene::Build::Copies { table, .. } => (table.clone(), false),
                rendom_scene::Build::Points { table, .. } => (table.clone(), true),
                other => {
                    return Err(Error::new(
                        Failure::Refused,
                        "scene.unknown_name",
                        format!("object \"{object}\" has build {:?}, which holds no table", other),
                        "choose an object of pieces, points or copies",
                    ));
                }
            };

            let (source_label, format, maker, shapes) = if let Some(rel) = &external_rel {
                let folder = scene.parent().unwrap_or(Path::new("."));
                let full = folder.join(rel);
                let bytes = std::fs::read(&full).ok();
                let fmt = if bytes
                    .as_deref()
                    .is_some_and(|b| b.starts_with(rendom_scene::TABLE_MAGIC))
                {
                    "rtab"
                } else {
                    "json"
                };
                let mk = bytes
                    .as_deref()
                    .and_then(|b| TableFile::read_bytes(rel, b).ok())
                    .map(|tf| (tf.maker, tf.shapes));
                let (mk, shapes) = mk.unzip();
                (rel.clone(), fmt, mk, shapes.unwrap_or_default())
            } else {
                (shown(scene), "inline", None, Vec::new())
            };
            let scene_shapes = match &obj.build {
                rendom_scene::Build::Pieces { shapes: all, .. } if shapes.is_empty() => all.clone(),
                _ => Vec::new(),
            };

            Ok(LoadedSource {
                source_label,
                format,
                object: Some(object.clone()),
                maker,
                table,
                is_points,
                external_rel,
                shapes,
                scene_shapes,
            })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
struct Predicate {
    raw: String,
    column: String,
    component: Option<usize>,
    op: CmpOp,
    rhs_str: String,
}

fn parse_component(comp: &str, usage: &str) -> Result<usize, Error> {
    match comp {
        "x" | "r" | "0" => Ok(0),
        "y" | "g" | "1" => Ok(1),
        "z" | "b" | "2" => Ok(2),
        "w" | "a" | "3" => Ok(3),
        other => Err(usage_error(
            format!("unknown component \".{other}\" (use x/y/z/w, r/g/b/a, or 0..3)"),
            usage,
        )),
    }
}

fn parse_predicate(expr: &str, usage: &str) -> Result<Predicate, Error> {
    let trimmed = expr.trim();
    let ops = [
        ("==", CmpOp::Eq),
        ("!=", CmpOp::Ne),
        ("<=", CmpOp::Le),
        (">=", CmpOp::Ge),
        ("<", CmpOp::Lt),
        (">", CmpOp::Gt),
        ("=", CmpOp::Eq),
    ];
    for (sym, op) in ops {
        if let Some(pos) = trimmed.find(sym) {
            let lhs = trimmed[..pos].trim();
            let rhs = trimmed[pos + sym.len()..].trim();
            if lhs.is_empty() || rhs.is_empty() {
                return Err(usage_error(
                    format!("incomplete predicate \"{expr}\""),
                    usage,
                ));
            }
            let (column, component) = match lhs.split_once('.') {
                Some((c, comp)) => (c.to_owned(), Some(parse_component(comp, usage)?)),
                None => (lhs.to_owned(), None),
            };
            return Ok(Predicate {
                raw: expr.to_owned(),
                column,
                component,
                op,
                rhs_str: rhs.to_owned(),
            });
        }
    }
    Err(usage_error(
        format!("cannot parse --where \"{expr}\"; expected `col[.comp] (==|!=|<|<=|>|>=) value`"),
        usage,
    ))
}

fn eval_predicate_rows(table: &Table, pred: &Predicate, usage: &str) -> Result<Vec<bool>, Error> {
    let Some(col) = table.column(&pred.column) else {
        let known: Vec<&str> = table.columns.keys().map(Name::as_str).collect();
        return Err(usage_error(
            format!(
                "no column \"{}\" in table; known: {}",
                pred.column,
                known.join(", ")
            ),
            usage,
        ));
    };
    let rows = table.rows();
    let cmp_ord = |ord: std::cmp::Ordering| match pred.op {
        CmpOp::Eq => ord == std::cmp::Ordering::Equal,
        CmpOp::Ne => ord != std::cmp::Ordering::Equal,
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::Le => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::Ge => ord != std::cmp::Ordering::Less,
    };

    match col {
        Column::U32(v) => {
            if pred.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar u32 and has no component", pred.column),
                    usage,
                ));
            }
            let rhs: i128 = pred.rhs_str.parse().map_err(|_| {
                usage_error(
                    format!("predicate \"{}\": expected integer value", pred.raw),
                    usage,
                )
            })?;
            Ok(v.iter().map(|&x| cmp_ord(i128::from(x).cmp(&rhs))).collect())
        }
        Column::I32(v) => {
            if pred.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar i32 and has no component", pred.column),
                    usage,
                ));
            }
            let rhs: i128 = pred.rhs_str.parse().map_err(|_| {
                usage_error(
                    format!("predicate \"{}\": expected integer value", pred.raw),
                    usage,
                )
            })?;
            Ok(v.iter().map(|&x| cmp_ord(i128::from(x).cmp(&rhs))).collect())
        }
        Column::F32(v) => {
            if pred.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar f32 and has no component", pred.column),
                    usage,
                ));
            }
            let rhs: f64 = pred.rhs_str.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(
                || usage_error(format!("predicate \"{}\": expected finite number", pred.raw), usage),
            )?;
            Ok(v.iter()
                .map(|&x| cmp_ord(f64::from(x).total_cmp(&rhs)))
                .collect())
        }
        Column::Vec3(v) => {
            let comp = pred.component.ok_or_else(|| {
                usage_error(
                    format!(
                        "column \"{}\" is vec3; pick a component such as {}.z",
                        pred.column, pred.column
                    ),
                    usage,
                )
            })?;
            if comp >= 3 {
                return Err(usage_error(
                    format!("column \"{}\" is vec3 (only components 0..2 / x,y,z)", pred.column),
                    usage,
                ));
            }
            let rhs: f64 = pred.rhs_str.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(
                || usage_error(format!("predicate \"{}\": expected finite number", pred.raw), usage),
            )?;
            Ok(v.iter()
                .map(|x| cmp_ord(f64::from(x[comp]).total_cmp(&rhs)))
                .collect())
        }
        Column::Vec4(v) | Column::Turn(v) => {
            let comp = pred.component.ok_or_else(|| {
                usage_error(
                    format!(
                        "column \"{}\" has 4 components; pick a component such as {}.w",
                        pred.column, pred.column
                    ),
                    usage,
                )
            })?;
            let rhs: f64 = pred.rhs_str.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(
                || usage_error(format!("predicate \"{}\": expected finite number", pred.raw), usage),
            )?;
            let mut out = Vec::with_capacity(rows);
            for x in v {
                out.push(cmp_ord(f64::from(x[comp]).total_cmp(&rhs)));
            }
            Ok(out)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SetOp {
    Assign,
    Add,
    Sub,
    Mul,
}

#[derive(Debug, Clone)]
struct Assignment {
    raw: String,
    column: String,
    component: Option<usize>,
    op: SetOp,
    rhs: String,
}

fn parse_assignment(spec: &str, usage: &str) -> Result<Assignment, Error> {
    let trimmed = spec.trim();
    let (pos, op, sym_len) = if let Some(p) = trimmed.find("+=") {
        (p, SetOp::Add, 2)
    } else if let Some(p) = trimmed.find("-=") {
        (p, SetOp::Sub, 2)
    } else if let Some(p) = trimmed.find("*=") {
        (p, SetOp::Mul, 2)
    } else if let Some(p) = trimmed.find('=') {
        (p, SetOp::Assign, 1)
    } else {
        return Err(usage_error(
            format!("cannot parse --set \"{spec}\"; expected `col[.comp][+|-|*]=value`"),
            usage,
        ));
    };
    let lhs = trimmed[..pos].trim();
    let rhs = trimmed[pos + sym_len..].trim();
    if lhs.is_empty() || rhs.is_empty() {
        return Err(usage_error(
            format!("incomplete --set assignment \"{spec}\""),
            usage,
        ));
    }
    let (column, component) = match lhs.split_once('.') {
        Some((c, comp)) => (c.to_owned(), Some(parse_component(comp, usage)?)),
        None => (lhs.to_owned(), None),
    };
    Ok(Assignment {
        raw: spec.to_owned(),
        column,
        component,
        op,
        rhs: rhs.to_owned(),
    })
}

fn parse_f32_vec(raw: &str, expected: usize, usage: &str) -> Result<Vec<f32>, Error> {
    let inner = raw
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw.trim());
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != expected {
        return Err(usage_error(
            format!("expected {expected} numbers in \"{raw}\", got {}", parts.len()),
            usage,
        ));
    }
    let mut out = Vec::with_capacity(expected);
    for p in parts {
        let v: f32 = p.parse::<f32>().ok().filter(|x| x.is_finite()).ok_or_else(|| {
            usage_error(format!("invalid finite number \"{p}\" in \"{raw}\""), usage)
        })?;
        out.push(v);
    }
    Ok(out)
}

/// The factor of `*=` for a column of whole numbers, such as ticks; 1 for the other ways.
fn factor_of(assign: &Assignment, usage: &str) -> Result<f64, Error> {
    if assign.op != SetOp::Mul {
        return Ok(1.0);
    }
    let factor = assign.rhs.parse::<f64>().ok().filter(|factor| factor.is_finite());
    factor.ok_or_else(|| usage_error(format!("--set \"{}\": expected finite number", assign.raw), usage))
}

/// All numbers of a row. `full_size*=1.2` makes every one of them larger.
fn vector_of(assign: &Assignment, count: usize, usage: &str) -> Result<Vec<f32>, Error> {
    match assign.rhs.parse::<f32>() {
        Ok(factor) if assign.op == SetOp::Mul && factor.is_finite() => Ok(vec![factor; count]),
        _ => parse_f32_vec(&assign.rhs, count, usage),
    }
}

fn apply_assignment(
    table: &mut Table,
    indices: &[usize],
    assign: &Assignment,
    usage: &str,
) -> Result<(), Error> {
    let key = Name::new(&assign.column).map_err(|_| {
        usage_error(
            format!("invalid column name \"{}\"", assign.column),
            usage,
        )
    })?;
    let Some(col) = table.columns.get_mut(&key) else {
        let known: Vec<&str> = table.columns.keys().map(Name::as_str).collect();
        return Err(usage_error(
            format!(
                "no column \"{}\" in table; known: {}",
                assign.column,
                known.join(", ")
            ),
            usage,
        ));
    };

    match col {
        Column::U32(v) => {
            if assign.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar u32", assign.column),
                    usage,
                ));
            }
            let times = factor_of(assign, usage)?;
            let rhs: i64 = if assign.op == SetOp::Mul { Ok(0) } else { assign.rhs.parse() }.map_err(|_: std::num::ParseIntError| {
                usage_error(
                    format!("--set \"{}\": expected integer", assign.raw),
                    usage,
                )
            })?;
            for &i in indices {
                let next = match assign.op {
                    SetOp::Assign => rhs,
                    SetOp::Add => i64::from(v[i]) + rhs,
                    SetOp::Sub => i64::from(v[i]) - rhs,
                    SetOp::Mul => (f64::from(v[i]) * times).round() as i64,
                };
                v[i] = u32::try_from(next).map_err(|_| {
                    usage_error(
                        format!("--set \"{}\": result {next} out of u32 range on row {i}", assign.raw),
                        usage,
                    )
                })?;
            }
        }
        Column::I32(v) => {
            if assign.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar i32", assign.column),
                    usage,
                ));
            }
            let times = factor_of(assign, usage)?;
            let rhs: i64 = if assign.op == SetOp::Mul { Ok(0) } else { assign.rhs.parse() }.map_err(|_: std::num::ParseIntError| {
                usage_error(
                    format!("--set \"{}\": expected signed integer", assign.raw),
                    usage,
                )
            })?;
            for &i in indices {
                let next = match assign.op {
                    SetOp::Assign => rhs,
                    SetOp::Add => i64::from(v[i]) + rhs,
                    SetOp::Sub => i64::from(v[i]) - rhs,
                    SetOp::Mul => (f64::from(v[i]) * times).round() as i64,
                };
                v[i] = i32::try_from(next).map_err(|_| {
                    usage_error(
                        format!("--set \"{}\": result {next} out of i32 range on row {i}", assign.raw),
                        usage,
                    )
                })?;
            }
        }
        Column::F32(v) => {
            if assign.component.is_some() {
                return Err(usage_error(
                    format!("column \"{}\" is scalar f32", assign.column),
                    usage,
                ));
            }
            let rhs: f32 = assign
                .rhs
                .parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| {
                    usage_error(
                        format!("--set \"{}\": expected finite number", assign.raw),
                        usage,
                    )
                })?;
            for &i in indices {
                v[i] = match assign.op {
                    SetOp::Assign => rhs,
                    SetOp::Add => v[i] + rhs,
                    SetOp::Sub => v[i] - rhs,
                    SetOp::Mul => v[i] * rhs,
                };
            }
        }
        Column::Vec3(v) => {
            if let Some(comp) = assign.component {
                if comp >= 3 {
                    return Err(usage_error(
                        format!("column \"{}\" is vec3 (components 0..2)", assign.column),
                        usage,
                    ));
                }
                let rhs: f32 = assign
                    .rhs
                    .parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        usage_error(
                            format!("--set \"{}\": expected finite number", assign.raw),
                            usage,
                        )
                    })?;
                for &i in indices {
                    v[i][comp] = match assign.op {
                        SetOp::Assign => rhs,
                        SetOp::Add => v[i][comp] + rhs,
                        SetOp::Sub => v[i][comp] - rhs,
                        SetOp::Mul => v[i][comp] * rhs,
                    };
                }
            } else {
                let vec = vector_of(assign, 3, usage)?;
                for &i in indices {
                    for c in 0..3 {
                        v[i][c] = match assign.op {
                            SetOp::Assign => vec[c],
                            SetOp::Add => v[i][c] + vec[c],
                            SetOp::Sub => v[i][c] - vec[c],
                            SetOp::Mul => v[i][c] * vec[c],
                        };
                    }
                }
            }
        }
        Column::Vec4(v) | Column::Turn(v) => {
            if let Some(comp) = assign.component {
                let rhs: f32 = assign
                    .rhs
                    .parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        usage_error(
                            format!("--set \"{}\": expected finite number", assign.raw),
                            usage,
                        )
                    })?;
                for &i in indices {
                    v[i][comp] = match assign.op {
                        SetOp::Assign => rhs,
                        SetOp::Add => v[i][comp] + rhs,
                        SetOp::Sub => v[i][comp] - rhs,
                        SetOp::Mul => v[i][comp] * rhs,
                    };
                }
            } else {
                let vec = vector_of(assign, 4, usage)?;
                for &i in indices {
                    for c in 0..4 {
                        v[i][c] = match assign.op {
                            SetOp::Assign => vec[c],
                            SetOp::Add => v[i][c] + vec[c],
                            SetOp::Sub => v[i][c] - vec[c],
                            SetOp::Mul => v[i][c] * vec[c],
                        };
                    }
                }
            }
        }
    }
    Ok(())
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::U32 => "u32",
        Kind::I32 => "i32",
        Kind::F32 => "f32",
        Kind::Vec3 => "vec3",
        Kind::Vec4 => "vec4",
        Kind::Turn => "turn",
    }
}

fn select_columns(
    table: &Table,
    requested: Option<&str>,
    usage: &str,
) -> Result<Vec<String>, Error> {
    match requested {
        None => {
            // Put `id` first when present for readability, then remaining columns in sorted order.
            let mut cols: Vec<String> = Vec::with_capacity(table.columns.len());
            if table.column("id").is_some() {
                cols.push("id".to_owned());
            }
            for k in table.columns.keys() {
                if k.as_str() != "id" {
                    cols.push(k.as_str().to_owned());
                }
            }
            Ok(cols)
        }
        Some(spec) => {
            let mut cols = Vec::new();
            for raw in spec.split(',') {
                let name = raw.trim();
                if name.is_empty() {
                    continue;
                }
                if table.column(name).is_none() {
                    let known: Vec<&str> = table.columns.keys().map(Name::as_str).collect();
                    return Err(usage_error(
                        format!(
                            "no column \"{name}\" in table; known: {}",
                            known.join(", ")
                        ),
                        usage,
                    ));
                }
                cols.push(name.to_owned());
            }
            if cols.is_empty() {
                return Err(usage_error("--columns requires at least one column name", usage));
            }
            Ok(cols)
        }
    }
}

fn cell_json(col: &Column, row: usize) -> Value {
    match col {
        Column::U32(v) => json!(v[row]),
        Column::I32(v) => json!(v[row]),
        Column::F32(v) => json!(v[row]),
        Column::Vec3(v) => json!(v[row]),
        Column::Vec4(v) | Column::Turn(v) => json!(v[row]),
    }
}

fn fmt_f32(v: f32) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" || s.is_empty() {
        "0".to_owned()
    } else {
        s.to_owned()
    }
}

fn cell_text(col: &Column, row: usize) -> String {
    match col {
        Column::U32(v) => v[row].to_string(),
        Column::I32(v) => v[row].to_string(),
        Column::F32(v) => fmt_f32(v[row]),
        Column::Vec3(v) => format!(
            "[{}, {}, {}]",
            fmt_f32(v[row][0]),
            fmt_f32(v[row][1]),
            fmt_f32(v[row][2])
        ),
        Column::Vec4(v) | Column::Turn(v) => format!(
            "[{}, {}, {}, {}]",
            fmt_f32(v[row][0]),
            fmt_f32(v[row][1]),
            fmt_f32(v[row][2]),
            fmt_f32(v[row][3])
        ),
    }
}

fn format_rows(table: &Table, cols: &[String], row_indices: &[usize]) -> (Vec<Value>, String) {
    let mut json_rows = Vec::with_capacity(row_indices.len());
    let mut grid: Vec<Vec<String>> = Vec::with_capacity(row_indices.len() + 1);
    let mut header = Vec::with_capacity(cols.len() + 1);
    header.push("row".to_owned());
    header.extend(cols.iter().cloned());
    let mut widths: Vec<usize> = header.iter().map(String::len).collect();
    grid.push(header);

    for &idx in row_indices {
        let mut obj = serde_json::Map::new();
        obj.insert("row".to_owned(), json!(idx));
        let mut cells = Vec::with_capacity(cols.len() + 1);
        let rstr = idx.to_string();
        widths[0] = widths[0].max(rstr.len());
        cells.push(rstr);
        for (c_i, name) in cols.iter().enumerate() {
            let col = table.column(name).expect("validated column");
            obj.insert(name.clone(), cell_json(col, idx));
            let t = cell_text(col, idx);
            widths[c_i + 1] = widths[c_i + 1].max(t.len());
            cells.push(t);
        }
        json_rows.push(Value::Object(obj));
        grid.push(cells);
    }

    let mut text = String::new();
    for (r_i, line) in grid.iter().enumerate() {
        for (c_i, cell) in line.iter().enumerate() {
            if c_i > 0 {
                text.push_str("  ");
            }
            let w = widths[c_i];
            let _ = write!(text, "{cell:<w$}");
        }
        if r_i + 1 < grid.len() {
            text.push('\n');
        }
    }
    (json_rows, text)
}

fn parse_u32_list(raw: &str, flag: &str, usage: &str) -> Result<Vec<u32>, Error> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: u32 = p
            .parse()
            .map_err(|_| usage_error(format!("{flag}: invalid unsigned integer \"{p}\""), usage))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err(usage_error(format!("{flag} needs at least one number"), usage));
    }
    Ok(out)
}

fn parse_usize_list(raw: &str, flag: &str, usage: &str) -> Result<Vec<usize>, Error> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: usize = p
            .parse()
            .map_err(|_| usage_error(format!("{flag}: invalid row index \"{p}\""), usage))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err(usage_error(format!("{flag} needs at least one index"), usage));
    }
    Ok(out)
}

fn parse_source(
    scene: Option<String>,
    object: Option<String>,
    file: Option<String>,
    usage: &str,
) -> Result<TableSource, Error> {
    match (file, scene, object) {
        (Some(f), None, None) => Ok(TableSource::File(PathBuf::from(f))),
        (None, scene, Some(o)) => Ok(TableSource::SceneObject {
            scene: PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned())),
            object: o,
        }),
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => Err(usage_error(
            "pass either --file FILE or NAME / --object NAME (with optional --scene FILE), not both",
            usage,
        )),
        (None, Some(_), None) => Err(usage_error("--scene requires an object NAME or --object NAME", usage)),
        (None, None, None) => Err(usage_error(
            "pass an object NAME (like `rendom table show tower`) or --file FILE",
            usage,
        )),
    }
}

/// Strips a trailing `.<8 hex chars>` digest tag from a table file stem so repeated edits or
/// conversions do not accumulate multiple digests (`stone.aaa85951` -> `stone`).
fn base_table_stem(stem: &str) -> &str {
    if let Some((prefix, tag)) = stem.rsplit_once('.')
        && tag.len() == 8
        && tag.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return prefix;
    }
    stem
}

// ============================================================================
// Subcommand 1: `rendom table show`
// ============================================================================

fn run_show(rest: &[String]) -> Envelope {
    Envelope {
        command: "table show".into(),
        result: exec_show(rest),
    }
}

fn exec_show(words: &[String]) -> Result<(Value, Vec<String>), Error> {
    let mut scene = None;
    let mut object = None;
    let mut file = None;
    let mut columns = None;
    let mut ids = None;
    let mut offset_str = None;
    let mut limit_str = None;

    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        if word == "--json" {
            continue;
        }
        let slot = match word.as_str() {
            "--scene" => &mut scene,
            "--object" => &mut object,
            "--file" => &mut file,
            "--columns" => &mut columns,
            "--ids" => &mut ids,
            "--offset" => &mut offset_str,
            "--limit" => &mut limit_str,
            w if !w.starts_with('-') => {
                if object.replace(word.clone()).is_some() {
                    return Err(usage_error(format!("unexpected extra word \"{word}\""), SHOW_USAGE));
                }
                continue;
            }
            _ => return Err(usage_error(format!("unknown flag \"{word}\""), SHOW_USAGE)),
        };
        let value = iter
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| usage_error(format!("{word} requires a value"), SHOW_USAGE))?;
        if slot.replace(value.clone()).is_some() {
            return Err(usage_error(format!("{word} was given twice"), SHOW_USAGE));
        }
    }

    let source = parse_source(scene, object, file, SHOW_USAGE)?;
    let offset: usize = match offset_str {
        None => 0,
        Some(s) => s
            .parse()
            .map_err(|_| usage_error(format!("invalid --offset \"{s}\""), SHOW_USAGE))?,
    };
    let limit: usize = match limit_str {
        None => 20,
        Some(s) => s
            .parse()
            .map_err(|_| usage_error(format!("invalid --limit \"{s}\""), SHOW_USAGE))?,
    };

    let loaded = load_source(&source, false)?;
    let cols = select_columns(&loaded.table, columns.as_deref(), SHOW_USAGE)?;
    let total = loaded.table.rows();

    let matching: Vec<usize> = if let Some(id_spec) = ids.as_deref() {
        let wanted: BTreeSet<u32> = parse_u32_list(id_spec, "--ids", SHOW_USAGE)?
            .into_iter()
            .collect();
        let Some(col_ids) = loaded.table.u32s("id") else {
            return Err(usage_error("table has no \"id\" column", SHOW_USAGE));
        };
        col_ids
            .iter()
            .enumerate()
            .filter_map(|(i, id)| wanted.contains(id).then_some(i))
            .collect()
    } else {
        (0..total).collect()
    };

    let page: Vec<usize> = matching
        .into_iter()
        .skip(offset)
        .take(limit)
        .collect();
    let (rows_json, text) = format_rows(&loaded.table, &cols, &page);
    let col_meta: Vec<Value> = loaded
        .table
        .columns
        .iter()
        .map(|(n, c)| json!({"name": n.as_str(), "kind": kind_name(c.kind())}))
        .collect();

    let data = json!({
        "source": loaded.source_label,
        "format": loaded.format,
        "object": loaded.object,
        "maker": loaded.maker,
        "rows_total": total,
        "shapes": shapes_told(&loaded),
        "columns": col_meta,
        "offset": offset,
        "limit": limit,
        "shown": rows_json.len(),
        "rows": rows_json,
        "text": text,
    });
    Ok((data, Vec::new()))
}

// ============================================================================
// Subcommand 2: `rendom table filter`
// ============================================================================

fn run_filter(rest: &[String]) -> Envelope {
    Envelope {
        command: "table filter".into(),
        result: exec_filter(rest),
    }
}

fn exec_filter(words: &[String]) -> Result<(Value, Vec<String>), Error> {
    let mut scene = None;
    let mut object = None;
    let mut file = None;
    let mut columns = None;
    let mut offset_str = None;
    let mut limit_str = None;
    let mut count_only = false;
    let mut where_raw: Vec<String> = Vec::new();

    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        match word.as_str() {
            "--json" => continue,
            "--count-only" => {
                count_only = true;
                continue;
            }
            "--where" => {
                let value = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| usage_error("--where requires an expression", FILTER_USAGE))?;
                where_raw.push(value.clone());
                continue;
            }
            _ => {}
        }
        let slot = match word.as_str() {
            "--scene" => &mut scene,
            "--object" => &mut object,
            "--file" => &mut file,
            "--columns" => &mut columns,
            "--offset" => &mut offset_str,
            "--limit" => &mut limit_str,
            w if !w.starts_with('-') => {
                if object.replace(word.clone()).is_some() {
                    return Err(usage_error(format!("unexpected extra word \"{word}\""), FILTER_USAGE));
                }
                continue;
            }
            _ => return Err(usage_error(format!("unknown flag \"{word}\""), FILTER_USAGE)),
        };
        let value = iter
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| usage_error(format!("{word} requires a value"), FILTER_USAGE))?;
        if slot.replace(value.clone()).is_some() {
            return Err(usage_error(format!("{word} was given twice"), FILTER_USAGE));
        }
    }

    let source = parse_source(scene, object, file, FILTER_USAGE)?;
    let offset: usize = match offset_str {
        None => 0,
        Some(s) => s
            .parse()
            .map_err(|_| usage_error(format!("invalid --offset \"{s}\""), FILTER_USAGE))?,
    };
    let limit: usize = match limit_str {
        None => 20,
        Some(s) => s
            .parse()
            .map_err(|_| usage_error(format!("invalid --limit \"{s}\""), FILTER_USAGE))?,
    };

    let predicates: Vec<Predicate> = where_raw
        .iter()
        .map(|expr| parse_predicate(expr, FILTER_USAGE))
        .collect::<Result<_, _>>()?;

    let loaded = load_source(&source, false)?;
    let cols = select_columns(&loaded.table, columns.as_deref(), FILTER_USAGE)?;
    let total = loaded.table.rows();

    let mut mask = vec![true; total];
    for pred in &predicates {
        let m = eval_predicate_rows(&loaded.table, pred, FILTER_USAGE)?;
        for (a, b) in mask.iter_mut().zip(m) {
            *a &= b;
        }
    }
    let matched_indices: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    let matched_count = matched_indices.len();

    let (rows_json, text) = if count_only {
        (Vec::new(), format!("{matched_count} of {total} rows matched"))
    } else {
        let page: Vec<usize> = matched_indices
            .into_iter()
            .skip(offset)
            .take(limit)
            .collect();
        format_rows(&loaded.table, &cols, &page)
    };

    let data = json!({
        "source": loaded.source_label,
        "format": loaded.format,
        "object": loaded.object,
        "rows_total": total,
        "matched": matched_count,
        "shown": rows_json.len(),
        "offset": offset,
        "limit": limit,
        "predicates": where_raw,
        "rows": rows_json,
        "text": text,
    });
    Ok((data, Vec::new()))
}

// ============================================================================
// Subcommand 3: `rendom table set`
// ============================================================================

fn run_set(rest: &[String]) -> Envelope {
    Envelope {
        command: "table set".into(),
        result: exec_set(rest),
    }
}

fn exec_set(words: &[String]) -> Result<(Value, Vec<String>), Error> {
    let mut scene = None;
    let mut object = None;
    let mut ids_str = None;
    let mut rows_str = None;
    let mut by = None;
    let mut expect_rev_str = None;
    let mut all = false;
    let mut dry_run = false;
    let mut where_raw: Vec<String> = Vec::new();
    let mut set_raw: Vec<String> = Vec::new();

    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        match word.as_str() {
            "--json" => continue,
            "--all" => {
                all = true;
                continue;
            }
            "--dry-run" => {
                dry_run = true;
                continue;
            }
            "--where" => {
                let value = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| usage_error("--where requires an expression", SET_USAGE))?;
                where_raw.push(value.clone());
                continue;
            }
            "--set" => {
                let value = iter
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| usage_error("--set requires COL[.COMP][+|-|*]=VAL", SET_USAGE))?;
                set_raw.push(value.clone());
                continue;
            }
            _ => {}
        }
        let slot = match word.as_str() {
            "--scene" => &mut scene,
            "--object" => &mut object,
            "--ids" => &mut ids_str,
            "--rows" => &mut rows_str,
            "--by" => &mut by,
            "--expect-rev" => &mut expect_rev_str,
            w if !w.starts_with('-') => {
                if object.replace(word.clone()).is_some() {
                    return Err(usage_error(format!("unexpected extra word \"{word}\""), SET_USAGE));
                }
                continue;
            }
            _ => return Err(usage_error(format!("unknown flag \"{word}\""), SET_USAGE)),
        };
        let value = iter
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| usage_error(format!("{word} requires a value"), SET_USAGE))?;
        if slot.replace(value.clone()).is_some() {
            return Err(usage_error(format!("{word} was given twice"), SET_USAGE));
        }
    }

    let scene_path = PathBuf::from(scene.unwrap_or_else(|| "scene.json".to_owned()));
    let object_name = object.ok_or_else(|| usage_error("give an object NAME or --object NAME", SET_USAGE))?;
    if set_raw.is_empty() {
        return Err(usage_error("at least one --set assignment is required", SET_USAGE));
    }
    if !all && where_raw.is_empty() && ids_str.is_none() && rows_str.is_none() {
        return Err(usage_error(
            "select rows with --where, --ids, --rows, or --all",
            SET_USAGE,
        ));
    }
    let expect_rev = match expect_rev_str {
        None => None,
        Some(s) => Some(
            s.parse::<u64>()
                .map_err(|_| usage_error(format!("invalid --expect-rev \"{s}\""), SET_USAGE))?,
        ),
    };

    let predicates: Vec<Predicate> = where_raw
        .iter()
        .map(|expr| parse_predicate(expr, SET_USAGE))
        .collect::<Result<_, _>>()?;
    let assignments: Vec<Assignment> = set_raw
        .iter()
        .map(|spec| parse_assignment(spec, SET_USAGE))
        .collect::<Result<_, _>>()?;

    let mut loaded = load_source(&TableSource::SceneObject {
        scene: scene_path.clone(),
        object: object_name.clone(),
    }, true)?;
    let total = loaded.table.rows();

    // Compute selected row indices (intersection of all specified selectors).
    let mut mask = vec![true; total];
    for pred in &predicates {
        let m = eval_predicate_rows(&loaded.table, pred, SET_USAGE)?;
        for (a, b) in mask.iter_mut().zip(m) {
            *a &= b;
        }
    }
    if let Some(id_spec) = ids_str.as_deref() {
        let wanted: BTreeSet<u32> = parse_u32_list(id_spec, "--ids", SET_USAGE)?
            .into_iter()
            .collect();
        let Some(col_ids) = loaded.table.u32s("id") else {
            return Err(usage_error("table has no \"id\" column", SET_USAGE));
        };
        for (i, id) in col_ids.iter().enumerate() {
            mask[i] &= wanted.contains(id);
        }
    }
    if let Some(row_spec) = rows_str.as_deref() {
        let wanted_rows = parse_usize_list(row_spec, "--rows", SET_USAGE)?;
        for &r in &wanted_rows {
            if r >= total {
                return Err(usage_error(
                    format!("row index {r} is out of range (table has {total} rows)"),
                    SET_USAGE,
                ));
            }
        }
        let set: BTreeSet<usize> = wanted_rows.into_iter().collect();
        for (i, m) in mask.iter_mut().enumerate() {
            *m &= set.contains(&i);
        }
    }

    let selected: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();

    if selected.is_empty() {
        return Err(Error::new(
            Failure::NotFound,
            "table.no_match",
            format!("no rows matched in object \"{object_name}\""),
            "broaden --where/--ids/--rows or inspect rows with `rendom table show`",
        ));
    }

    for assign in &assignments {
        apply_assignment(&mut loaded.table, &selected, assign, SET_USAGE)?;
    }

    let validation = if loaded.is_points {
        loaded.table.check_points()
    } else if loaded.table.column("full_size").is_none() {
        // copies; how many models there are, the scene knows
        loaded.table.check_copies(usize::MAX)
    } else {
        loaded.table.check_pieces()
    };
    if let Some(err) = Error::all(validation) {
        return Err(err);
    }

    let changed_ids: Vec<u32> = loaded
        .table
        .u32s("id")
        .map(|ids| selected.iter().map(|&i| ids[i]).collect())
        .unwrap_or_default();

    let preview_cols = select_columns(&loaded.table, None, SET_USAGE)?;
    let preview_slice: Vec<usize> = selected.iter().copied().take(20).collect();
    let (preview_rows, text) = format_rows(&loaded.table, &preview_cols, &preview_slice);

    let mut store = SceneStore::open(&scene_path);
    if let Some(writer) = by.as_deref() {
        store = store.by(writer);
    }
    let opts = MutateOptions {
        dry_run,
        expect_rev,
    };

    let field_path = format!("{object_name}.build.table");
    let previous_file = loaded.external_rel.clone();

    let (new_file_rel, new_digest_hex, mutation) = if let Some(old_rel) = &loaded.external_rel {
        let maker = loaded.maker.unwrap_or_else(|| TableMaker {
            script: "rendom-table-set".to_owned(),
            parameters: BTreeMap::new(),
            digest: Digest::of(b"rendom-table-set"),
        });
        let tf = TableFile {
            schema: TABLE_BIN_SCHEMA.to_owned(),
            maker,
            columns: loaded.table.clone(),
            shapes: std::mem::take(&mut loaded.shapes),
        };
        let bytes = tf.to_rtab_bytes()?;
        let digest = Digest::of(&bytes);
        let digest_hex = digest.to_string();
        let short = &digest_hex[..8];

        let old_p = Path::new(old_rel);
        let stem = old_p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&object_name);
        let base = base_table_stem(stem);
        let new_name = format!("{base}.{short}.{TABLE_EXT}");
        let new_rel = match old_p.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(dir) => format!("{}/{new_name}", shown(dir)),
            None => new_name,
        };

        let folder = scene_path.parent().unwrap_or(Path::new("."));
        let new_disk_path = folder.join(&new_rel);
        let existed_before = new_disk_path.exists();
        if !dry_run && !existed_before {
            tf.write_rtab(&new_disk_path)?;
        }

        let new_ref = json!({
            "file": new_rel,
            "digest": digest_hex,
        });
        let res = store.set(&[(field_path.as_str(), new_ref)], &opts, &NoopHook);
        match res {
            Ok(mutation) => (Some(new_rel), Some(digest_hex), mutation),
            Err(err) => {
                if !dry_run && !existed_before {
                    let _ = std::fs::remove_file(&new_disk_path);
                }
                return Err(of_store(err));
            }
        }
    } else {
        let inline_val = serde_json::to_value(&loaded.table).map_err(|e| {
            Error::new(
                Failure::Engine,
                "table.encode",
                format!("cannot encode inline table: {e}"),
                "check table values",
            )
        })?;
        let mutation = store
            .set(&[(field_path.as_str(), inline_val)], &opts, &NoopHook)
            .map_err(of_store)?;
        (None, None, mutation)
    };

    let data = json!({
        "dry_run": dry_run,
        "scene": shown(&scene_path),
        "object": object_name,
        "rows_total": total,
        "rows_changed": selected.len(),
        "changed_ids": changed_ids,
        "revision": mutation.rev,
        "previous_file": previous_file,
        "file": new_file_rel,
        "digest": new_digest_hex,
        "rows": preview_rows,
        "text": text,
    });
    Ok((data, Vec::new()))
}

// ============================================================================
// Subcommand 4: `rendom table convert`
// ============================================================================

fn run_convert(rest: &[String]) -> Envelope {
    Envelope {
        command: "table convert".into(),
        result: exec_convert(rest),
    }
}

fn convert_one_table_file(
    src: &Path,
    dst_override: Option<&Path>,
    dst_dir: Option<&Path>,
    dry_run: bool,
) -> Result<Value, Error> {
    let raw_in = std::fs::read(src).map_err(|e| {
        let failure = if e.kind() == std::io::ErrorKind::NotFound {
            Failure::NotFound
        } else {
            Failure::Engine
        };
        Error::new(
            failure,
            "table.missing",
            format!("cannot read table \"{}\": {e}", shown(src)),
            "check the path to the table file",
        )
        .at(&shown(src), 1)
    })?;
    let tf = TableFile::read_bytes(&shown(src), &raw_in)?;
    let out_bytes = tf.to_rtab_bytes()?;
    let digest = Digest::of(&out_bytes);
    let digest_hex = digest.to_string();
    let short = &digest_hex[..8];

    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("table");
    let base = base_table_stem(stem);
    let out_path = if let Some(explicit) = dst_override {
        explicit.to_path_buf()
    } else {
        let dir = dst_dir
            .or_else(|| src.parent())
            .unwrap_or_else(|| Path::new("."));
        dir.join(format!("{base}.{short}.{TABLE_EXT}"))
    };

    if out_path == src {
        return Err(usage_error(
            format!(
                "refusing to overwrite source file \"{}\"; choose a different --out",
                shown(src)
            ),
            CONVERT_USAGE,
        ));
    }

    if !dry_run {
        tf.write_rtab(&out_path)?;
    }

    Ok(json!({
        "from": shown(src),
        "to": shown(&out_path),
        "rows": tf.columns.rows(),
        "bytes_before": raw_in.len(),
        "bytes_after": out_bytes.len(),
        "digest": digest_hex,
    }))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), Error> {
    std::fs::create_dir_all(dst).map_err(|e| {
        Error::new(
            Failure::Engine,
            "table.write",
            format!("cannot create folder \"{}\": {e}", shown(dst)),
            "check folder permissions",
        )
    })?;
    for entry in std::fs::read_dir(src).map_err(|e| {
        Error::new(
            Failure::Engine,
            "table.missing",
            format!("cannot read folder \"{}\": {e}", shown(src)),
            "check folder permissions",
        )
    })? {
        let entry = entry.map_err(|e| {
            Error::new(
                Failure::Engine,
                "table.missing",
                e.to_string(),
                "check folder permissions",
            )
        })?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if from.is_file() {
            std::fs::copy(&from, &to).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "table.write",
                    format!("cannot copy \"{}\" to \"{}\": {e}", shown(&from), shown(&to)),
                    "check disk space and permissions",
                )
            })?;
        }
    }
    Ok(())
}

fn convert_scene_entry(
    scene_src: &Path,
    scene_dst: Option<&Path>,
    tables_out_root: &Path,
    dry_run: bool,
    converted_cache: &mut BTreeMap<PathBuf, (String, String, usize, usize, usize)>,
) -> Result<(Vec<Value>, Option<String>), Error> {
    let text = std::fs::read_to_string(scene_src).map_err(|e| {
        let failure = if e.kind() == std::io::ErrorKind::NotFound {
            Failure::NotFound
        } else {
            Failure::Engine
        };
        Error::new(
            failure,
            "scene.missing",
            format!("cannot read scene \"{}\": {e}", shown(scene_src)),
            "check the path to the scene file",
        )
    })?;
    let mut val: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            e.to_string(),
            "fix the scene JSON file",
        )
        .at(&shown(scene_src), e.line() as u32)
    })?;

    // Validate the source scene (including digests and tables) before converting anything.
    load::builds(scene_src)?;

    let src_folder = scene_src.parent().unwrap_or(Path::new("."));
    let mut entries = Vec::new();

    if let Some(objects) = val.get_mut("objects").and_then(Value::as_array_mut) {
        for obj in objects {
            let Some(table_obj) = obj
                .get_mut("build")
                .and_then(|b| b.get_mut("table"))
                .and_then(Value::as_object_mut)
            else {
                continue;
            };
            let Some(rel) = table_obj
                .get("file")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };
            let src_table_path = src_folder.join(&rel);
            let (new_rel, digest_hex, rows, before_len, after_len) =
                if let Some(cached) = converted_cache.get(&src_table_path) {
                    cached.clone()
                } else {
                    let raw_in = std::fs::read(&src_table_path).map_err(|e| {
                        Error::new(
                            Failure::NotFound,
                            "table.missing",
                            format!("cannot read table \"{}\": {e}", shown(&src_table_path)),
                            "restore the missing table file",
                        )
                        .at(&rel, 1)
                    })?;
                    let tf = TableFile::read_bytes(&rel, &raw_in)?;
                    let out_bytes = tf.to_rtab_bytes()?;
                    let digest = Digest::of(&out_bytes);
                    let digest_hex = digest.to_string();
                    let short = &digest_hex[..8];
                    let rel_p = Path::new(&rel);
                    let stem = rel_p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("table");
                    let base = base_table_stem(stem);
                    let new_name = format!("{base}.{short}.{TABLE_EXT}");
                    let new_rel = match rel_p.parent().filter(|p| !p.as_os_str().is_empty()) {
                        Some(d) => format!("{}/{new_name}", shown(d)),
                        None => new_name,
                    };
                    let out_path = tables_out_root.join(&new_rel);
                    if !dry_run && out_path != src_table_path {
                        tf.write_rtab(&out_path)?;
                    }
                    let info = (
                        new_rel,
                        digest_hex,
                        tf.columns.rows(),
                        raw_in.len(),
                        out_bytes.len(),
                    );
                    converted_cache.insert(src_table_path.clone(), info.clone());
                    info
                };

            table_obj.insert("file".to_owned(), Value::String(new_rel.clone()));
            table_obj.insert("digest".to_owned(), Value::String(digest_hex.clone()));
            entries.push(json!({
                "from": rel,
                "to": new_rel,
                "rows": rows,
                "bytes_before": before_len,
                "bytes_after": after_len,
                "digest": digest_hex,
            }));
        }
    }

    let written_scene = if let Some(dst) = scene_dst {
        if dst == scene_src {
            return Err(usage_error(
                format!(
                    "refusing to overwrite source scene \"{}\"; pass a separate --out path",
                    shown(scene_src)
                ),
                CONVERT_USAGE,
            ));
        }
        if !dry_run {
            if let Some(parent) = dst.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    Error::new(
                        Failure::Engine,
                        "table.write",
                        format!("cannot create folder for \"{}\": {e}", shown(dst)),
                        "check folder permissions",
                    )
                })?;
            }
            let out_text = serde_json::to_string_pretty(&val).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "table.encode",
                    e.to_string(),
                    "check scene values",
                )
            })?;
            std::fs::write(dst, out_text).map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "table.write",
                    format!("cannot write \"{}\": {e}", shown(dst)),
                    "check disk space and permissions",
                )
            })?;
        }
        Some(shown(dst))
    } else {
        None
    };

    Ok((entries, written_scene))
}

fn exec_convert(words: &[String]) -> Result<(Value, Vec<String>), Error> {
    let mut dir = None;
    let mut scene = None;
    let mut file = None;
    let mut out = None;
    let mut dry_run = false;

    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        match word.as_str() {
            "--json" => continue,
            "--dry-run" => {
                dry_run = true;
                continue;
            }
            _ => {}
        }
        let slot = match word.as_str() {
            "--dir" => &mut dir,
            "--scene" => &mut scene,
            "--file" => &mut file,
            "--out" => &mut out,
            _ => return Err(usage_error(format!("unknown flag \"{word}\""), CONVERT_USAGE)),
        };
        let value = iter
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| usage_error(format!("{word} requires a value"), CONVERT_USAGE))?;
        if slot.replace(value.clone()).is_some() {
            return Err(usage_error(format!("{word} was given twice"), CONVERT_USAGE));
        }
    }

    let chosen = dir.is_some() as u8 + scene.is_some() as u8 + file.is_some() as u8;
    if chosen != 1 {
        return Err(usage_error(
            "pass exactly one of --dir DIR, --scene FILE, or --file FILE",
            CONVERT_USAGE,
        ));
    }

    if let Some(f) = file {
        let src = PathBuf::from(f);
        let dst = out.map(PathBuf::from);
        let entry = convert_one_table_file(&src, dst.as_deref(), None, dry_run)?;
        let before = entry["bytes_before"].as_u64().unwrap_or(0);
        let after = entry["bytes_after"].as_u64().unwrap_or(0);
        let data = json!({
            "dry_run": dry_run,
            "mode": "file",
            "converted_tables": [entry],
            "scenes": [],
            "bytes_before": before,
            "bytes_after": after,
        });
        return Ok((data, Vec::new()));
    }

    if let Some(s) = scene {
        let scene_src = PathBuf::from(s);
        let scene_dst = out.map(PathBuf::from);
        let tables_root = scene_dst
            .as_deref()
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| scene_src.parent())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        let mut cache = BTreeMap::new();
        let (tables, written_scene) = convert_scene_entry(
            &scene_src,
            scene_dst.as_deref(),
            &tables_root,
            dry_run,
            &mut cache,
        )?;
        let before: u64 = tables
            .iter()
            .filter_map(|e| e["bytes_before"].as_u64())
            .sum();
        let after: u64 = tables
            .iter()
            .filter_map(|e| e["bytes_after"].as_u64())
            .sum();
        let scenes = written_scene
            .map(|p| vec![json!({"from": shown(&scene_src), "to": p})])
            .unwrap_or_default();
        let data = json!({
            "dry_run": dry_run,
            "mode": "scene",
            "converted_tables": tables,
            "scenes": scenes,
            "bytes_before": before,
            "bytes_after": after,
        });
        return Ok((data, Vec::new()));
    }

    // Whole film folder conversion (`--dir DIR [--out OUT_DIR]`). Never modifies or deletes old files.
    let src_dir = PathBuf::from(dir.expect("checked above"));
    if !src_dir.is_dir() {
        return Err(Error::new(
            Failure::NotFound,
            "table.missing",
            format!("folder \"{}\" does not exist", shown(&src_dir)),
            "pass an existing film folder to --dir",
        ));
    }
    let out_dir = out.map(PathBuf::from);
    if let Some(od) = &out_dir
        && od == &src_dir
    {
        return Err(usage_error(
            "--out must be a different folder from --dir so old files stay untouched",
            CONVERT_USAGE,
        ));
    }

    let tables_root = out_dir.as_deref().unwrap_or(&src_dir);
    let mut scene_files: Vec<PathBuf> = std::fs::read_dir(&src_dir)
        .map_err(|e| {
            Error::new(
                Failure::Engine,
                "table.missing",
                format!("cannot list \"{}\": {e}", shown(&src_dir)),
                "check folder permissions",
            )
        })?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".scene.json") || n == "scene.json")
        })
        .collect();
    scene_files.sort();

    let mut cache = BTreeMap::new();
    let mut all_tables = Vec::new();
    let mut scenes_out = Vec::new();
    let mut seen_table_sources = BTreeSet::new();

    for scene_src in &scene_files {
        let scene_dst = out_dir
            .as_deref()
            .map(|od| od.join(scene_src.file_name().expect("scene file name")));
        let (entries, written_scene) = convert_scene_entry(
            scene_src,
            scene_dst.as_deref(),
            tables_root,
            dry_run,
            &mut cache,
        )?;
        for key in cache.keys() {
            seen_table_sources.insert(key.clone());
        }
        for e in entries {
            all_tables.push(e);
        }
        if let Some(to) = written_scene {
            scenes_out.push(json!({"from": shown(scene_src), "to": to}));
        }
    }

    // Also convert any unreferenced `.json` table files standing in `<dir>/tables/`.
    let tables_subdir = src_dir.join("tables");
    if tables_subdir.is_dir() {
        let mut extra_tables: Vec<PathBuf> = std::fs::read_dir(&tables_subdir)
            .map_err(|e| {
                Error::new(
                    Failure::Engine,
                    "table.missing",
                    format!("cannot list \"{}\": {e}", shown(&tables_subdir)),
                    "check folder permissions",
                )
            })?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                    && !seen_table_sources.contains(p)
            })
            .collect();
        extra_tables.sort();
        let dst_tables_dir = tables_root.join("tables");
        for tbl in &extra_tables {
            let entry = convert_one_table_file(tbl, None, Some(&dst_tables_dir), dry_run)?;
            all_tables.push(entry);
        }
    }

    // When writing a separate ready-to-render `--out` folder, also copy time.json and shaders/.
    if let Some(od) = &out_dir
        && !dry_run
    {
        for name in ["time.json", "clock.json"] {
            let src_f = src_dir.join(name);
            if src_f.is_file() {
                std::fs::create_dir_all(od).ok();
                std::fs::copy(&src_f, od.join(name)).map_err(|e| {
                    Error::new(
                        Failure::Engine,
                        "table.write",
                        format!("cannot copy \"{name}\": {e}"),
                        "check disk space and permissions",
                    )
                })?;
            }
        }
        let shaders_src = src_dir.join("shaders");
        if shaders_src.is_dir() {
            copy_dir_recursive(&shaders_src, &od.join("shaders"))?;
        }
    }

    let before: u64 = all_tables
        .iter()
        .filter_map(|e| e["bytes_before"].as_u64())
        .sum();
    let after: u64 = all_tables
        .iter()
        .filter_map(|e| e["bytes_after"].as_u64())
        .sum();

    let next = if out_dir.is_none() && !scene_files.is_empty() {
        vec![format!(
            "Pass --out DIR to also write updated scene files referencing the new .rtab tables."
        )]
    } else {
        Vec::new()
    };

    let data = json!({
        "dry_run": dry_run,
        "mode": "dir",
        "dir": shown(&src_dir),
        "out": out_dir.as_deref().map(shown),
        "converted_tables": all_tables,
        "scenes": scenes_out,
        "bytes_before": before,
        "bytes_after": after,
    });
    Ok((data, next))
}

// ============================================================================
// Subcommands 5 and 6: `rendom table make` and `rendom table clean`
// ============================================================================

/// The words of `make` and `clean`: switches, words with a value, and names.
struct Words {
    scene: PathBuf,
    values: BTreeMap<&'static str, String>,
    names: Vec<String>,
}

impl Words {
    fn read(
        rest: &[String],
        with_value: &[&'static str],
        switches: &[&'static str],
        usage: &'static str,
    ) -> Result<Self, Error> {
        let mut values = BTreeMap::new();
        let mut names = Vec::new();
        let mut words = rest.iter();
        while let Some(word) = words.next() {
            let known = |list: &[&'static str]| list.iter().copied().find(|known| known == word);
            let twice = if let Some(known) = known(with_value) {
                let value = words.next().filter(|value| !value.starts_with("--"));
                let value = value.ok_or_else(|| usage_error(format!("{word} needs a value"), usage))?;
                values.insert(known, value.clone())
            } else if let Some(known) = known(switches) {
                values.insert(known, String::new())
            } else if word.starts_with('-') {
                return Err(usage_error(format!("unknown word \"{word}\""), usage));
            } else {
                names.push(word.clone());
                None
            };
            if twice.is_some() {
                return Err(usage_error(format!("{word} was given twice"), usage));
            }
        }
        let scene = values
            .get("--scene")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("scene.json"));
        Ok(Self { scene, values, names })
    }

    fn has(&self, word: &str) -> bool {
        self.values.contains_key(word)
    }

    fn folder(&self) -> &Path {
        match self.scene.parent() {
            Some(folder) if !folder.as_os_str().is_empty() => folder,
            _ => Path::new("."),
        }
    }
}

fn expect_rev_of(words: &Words, usage: &'static str) -> Result<Option<u64>, Error> {
    let Some(rev) = words.values.get("--expect-rev") else {
        return Ok(None);
    };
    let wrong = |_| {
        usage_error(
            format!("--expect-rev {rev} is not a revision number"),
            usage,
        )
    };
    rev.parse().map(Some).map_err(wrong)
}

fn run_make(rest: &[String]) -> Envelope {
    Envelope {
        command: "table make".into(),
        result: exec_make(rest),
    }
}

fn exec_make(rest: &[String]) -> Result<(Value, Vec<String>), Error> {
    let with_value = ["--scene", "--by", "--expect-rev", "--builtin", "--land", "--fall"];
    let words = Words::read(rest, &with_value, &["--dry-run", "--json"], MAKE_USAGE)?;
    let expect_rev = expect_rev_of(&words, MAKE_USAGE)?;
    let mut store = SceneStore::open(&words.scene);
    if let Some(writer) = words.values.get("--by") {
        store = store.by(writer);
    }
    let (rev, scene) = store.load().map_err(of_store)?;
    if let Some(expected) = expect_rev.filter(|expected| *expected != rev) {
        return Err(of_store(StoreError::rev_conflict(expected, rev)));
    }
    if let Some(kind) = words.values.get("--builtin") {
        let by = words.values.get("--by").map(String::as_str);
        return make_builtin(rest, &words, kind, &store, expect_rev).map_err(|mut error| {
            error.next = complete(&error.next, words.scene.to_str(), None, by);
            error
        });
    }
    if let Some(flag) = ["--land", "--fall"].iter().find(|flag| words.has(flag)) {
        return Err(usage_error(format!("{flag} belongs to --builtin"), MAKE_USAGE));
    }
    let names: Vec<&str> = words.names.iter().map(String::as_str).collect();
    let label = shown(&words.scene);
    let mut expanded = scene.clone();
    load::unfold_presets(&mut expanded)?;
    let plan = rendom_parts::plan(&label, &expanded, words.folder(), &names)?;
    let python = std::env::var("RENDOM_PYTHON").unwrap_or_else(|_| "python".to_owned());

    let jobs = plan.jobs.iter().map(|job| {
        json!({"objects": job.objects, "script": job.maker.script,
               "parameters": job.maker.parameters, "code": job.why.code, "why": job.why.message})
    });
    let mut data = json!({
        "dry_run": words.has("--dry-run"),
        "scene": label,
        "revision": rev,
        "tables": jobs.collect::<Vec<_>>(),
        "commands": plan.commands(&python),
    });
    if words.has("--dry-run") || plan.jobs.is_empty() {
        let again = (!plan.jobs.is_empty()).then(|| "repeat without --dry-run".to_owned());
        return Ok((data, again.into_iter().collect()));
    }

    let made = plan.run(&python)?;
    let options = MutateOptions {
        dry_run: false,
        expect_rev,
    };
    // On the revision that was read: what others have changed meanwhile stays.
    let store = if rev > 0 { store.based_on(rev) } else { store };
    let done = store
        .set(&[("tables", made.scene["tables"].clone())], &options, &NoopHook)
        .map_err(of_store)?;
    data["revision"] = json!(done.rev);
    data["files"] = made.files.iter().map(|(file, objects)| json!({"file": file, "objects": objects})).collect();
    Ok((data, vec![format!("rendom table show --file {}", shown(&words.folder().join(&made.files[0].0)))]))
}

/// The motion of a built-in table, and what it needs of the object.
fn motion_of(kind: &str, words: &Words) -> Result<Option<Value>, Error> {
    let time = |flag: &str| {
        let text = words.values.get(flag)?;
        Some(text.parse::<f64>().map_or_else(|_| json!(text), |seconds| json!(seconds)))
    };
    match (kind, time("--land"), time("--fall")) {
        (_, None, None) => Ok(None),
        ("scatter", None, Some(at)) => Ok(Some(json!([
            {"name": "drop", "operator": "fall", "set": {"at": at, "gravity": 0.1, "drag": 0}},
            {"name": "drift", "operator": "noise", "inputs": ["drop"], "set": {"amount": 0.4, "swirl": 3, "period": 4}}
        ]))),
        ("wall" | "round_wall" | "window_frame", Some(land), None) => Ok(Some(json!([
            {"name": "fly", "operator": "arrival", "set": {"land": land, "flight": 0.8}}
        ]))),
        _ => Err(usage_error("--land is for walls, --fall for scatter", MAKE_USAGE)),
    }
}

/// The hits that raise the dust, and the simulation they come from: the one that is named, or the only one.
fn strikes_of(scene: &Value, folder: &Path, with: &serde_json::Map<String, Value>) -> Result<(rendom_parts::Hits, String), Error> {
    let known = rendom_parts::simulations(scene);
    let simulation = match (with.get(rendom_parts::ON_HITS), &known[..]) {
        (Some(Value::String(name)), _) if known.contains(name) => name.clone(),
        (None, [only]) => only.clone(),
        (None, []) => {
            return Err(Error::new(
                Failure::NotFound,
                "table.no_simulation",
                "nothing in this scene is simulated, so nothing strikes",
                "rendom scene motion add TARGET simulate at=STRIKE --by NAME",
            ));
        }
        (named, _) => {
            let named = named.map_or("with.on_hits is missing".to_owned(), |name| format!("no motion `simulate` is called {name}"));
            let next = format!("give with.on_hits= one of: {}", known.join(", "));
            return Err(Error::new(Failure::NotFound, "table.no_simulation", named, next));
        }
    };
    Ok((rendom_parts::look_at_hits(folder, &simulation, with)?, simulation))
}

/// `table make NAME --builtin KIND`: the object, its table and its motion, as one revision.
fn make_builtin(
    rest: &[String],
    words: &Words,
    kind: &str,
    store: &SceneStore,
    expect_rev: Option<u64>,
) -> Result<(Value, Vec<String>), Error> {
    let builtin = rendom_parts::Builtin::named(kind)?;
    let [name, pairs @ ..] = &words.names[..] else {
        return Err(usage_error("give the name of the object", MAKE_USAGE));
    };
    let (rev, scene) = store.load().map_err(of_store)?;
    let mut given = crate::commands::scene::keys_and_values(name, pairs)?;
    let mut knobs = given.remove("with").and_then(|with| with.as_object().cloned()).unwrap_or_default();
    if kind == "scatter" && knobs.contains_key("on") {
        if let Some(flag) = ["--land", "--fall"].iter().find(|flag| words.has(flag)) {
            return Err(usage_error(format!("{flag} is not for things that lie on another one"), MAKE_USAGE));
        }
        return makers::lay(rest, words, name, given, knobs, store, expect_rev);
    }
    let land_raw = match (kind, words.values.get("--land"), words.values.get("--fall")) {
        ("wall" | "round_wall" | "window_frame", Some(land), None) => Some(land.clone()),
        (_, None, _) => None,
        _ => return Err(usage_error("--land is for walls, --fall for scatter", MAKE_USAGE)),
    };
    let motion = if land_raw.is_some() {
        None
    } else {
        motion_of(kind, words)?
    };
    let time = Some(crate::commands::load_time(Some(&words.scene), None, MAKE_USAGE)).and_then(Result::ok).map(|loaded| loaded.time);
    if let Some(at) = words.values.get("--fall").filter(|_| !knobs.contains_key("birth")) {
        let strikes = time.as_ref().map(|time| time.strikes.clone()).unwrap_or_default();
        let at = crate::commands::moment(at, time.as_ref())?.resolve(&strikes)?;
        knobs.insert("birth".into(), json!((at.seconds() * 1e4).round() / 1e4));
    }

    let objects = scene["objects"].as_array();
    let there = objects.into_iter().flatten().find(|object| object["name"] == name.as_str());
    let old = there.map(|object| object["build"].clone()).unwrap_or_default();
    let grains = matches!(kind, "dust" | "puffs");
    let mut build = json!({"kind": if grains { "points" } else { "pieces" }});
    // The same kind again turns only the knobs that are given.
    if old.pointer("/table/made_by/builtin").is_some_and(|old| *old == builtin.name) {
        build = old.clone();
        let mut before = old.pointer("/table/made_by/with").and_then(Value::as_object).cloned().unwrap_or_default();
        before.extend(knobs);
        knobs = before;
    }
    let mut hits = None;
    if kind == "puffs" {
        let (found, simulation) = strikes_of(&scene, words.folder(), &knobs)?;
        knobs.insert(rendom_parts::ON_HITS.into(), json!(simulation));
        // the box follows the hits, unless the author gives another one
        given.entry("at").or_insert_with(|| json!(found.middle));
        given.entry("size").or_insert_with(|| json!(found.size));
        if build["operators"].as_array().is_none_or(|nodes| nodes.iter().all(|node| node["operator"] != "puff")) {
            let at = rendom_parts::begins(&scene, &simulation).cloned().unwrap_or_default();
            build["operators"] = json!([{"name": "puff", "operator": "puff", "set": {"at": at}}]);
        }
        hits = Some(json!({
            "simulation": simulation, "all": found.all, "raise_dust": found.counted,
            "from_strength": (found.from * 10.0).round() / 10.0, "unit": "N s",
        }));
    }
    build["table"] = json!({"made_by": {"builtin": builtin.name, "with": knobs}});
    if let Some(motion) = motion {
        build["operators"] = motion;
    }
    given.insert("build".into(), build);
    let mut ops: Vec<rendom_store::SceneOp> = Vec::new();
    if there.is_some() {
        let keys = given.into_iter().filter(|(key, _)| key != "name");
        ops.extend(keys.map(|(key, value)| rendom_store::SceneOp::Set { path: format!("{name}.{key}"), value }));
    } else {
        if grains && !given.contains_key("look") {
            // dust is seen only with a look of its kind
            given.insert("look".into(), json!(name));
            if scene["looks"].get(name.as_str()).is_none() {
                let look = json!({"preset": if kind == "puffs" { "stone_dust" } else { "floating_dust" }});
                ops.push(rendom_store::SceneOp::Set { path: format!("looks.{name}"), value: look });
            }
        }
        if kind == "scatter" || grains {
            for (key, value) in [("class", json!("free")), ("size_reason", json!("the air that they fill")), ("casts", json!(false))] {
                given.entry(key).or_insert(value);
            }
        }
        ops.push(rendom_store::SceneOp::Add { collection: "objects".into(), item: given.into() });
    }

    // First what the scene would be, then its table, then both together through the check.
    let seen = std::cell::RefCell::new(Value::Null);
    let look = rendom_store::FnHook::new(|_: &Value, after: &Value, _: &[rendom_store::FieldChange]| {
        seen.replace(after.clone());
        rendom_store::HookOutcome::default()
    });
    let op = format!("table make {}", rest.iter().filter(|word| *word != "--dry-run").cloned().collect::<Vec<_>>().join(" "));
    let dry = MutateOptions { dry_run: true, expect_rev };
    store.apply_observed(&ops, &op, &dry, &look, None).map_err(of_store)?;
    let after = match seen.into_inner() {
        Value::Null => scene.clone(),
        after => after,
    };
    let label = shown(&words.scene);
    let mut expanded = after.clone();
    load::unfold_presets(&mut expanded)?;
    let plan = rendom_parts::plan(&label, &expanded, words.folder(), &[name])?;
    let jobs = plan.jobs.iter().map(|job| json!({"objects": job.objects, "builtin": builtin.name, "parameters": job.maker.parameters}));
    let mut data = json!({
        "dry_run": words.has("--dry-run"), "scene": label, "revision": rev, "tables": jobs.collect::<Vec<_>>(),
    });
    if let Some(hits) = hits {
        data["hits"] = hits;
    }
    let mut after_with_tables = after.clone();
    let in_memory_tables = if !plan.jobs.is_empty() && !words.has("--dry-run") {
        let made = plan.run("")?;
        data["files"] = made.files.iter().map(|(file, objects)| json!({"file": file, "objects": objects})).collect();
        ops.push(rendom_store::SceneOp::Set { path: "tables".into(), value: made.scene["tables"].clone() });
        after_with_tables["tables"] = made.scene["tables"].clone();
        BTreeMap::new()
    } else if !plan.jobs.is_empty() {
        // Dry-run: build built-in tables strictly in memory so motion analysis can judge them
        // without writing any `.rtab` file to disk.
        plan.build_builtins_in_memory()?
    } else {
        BTreeMap::new()
    };

    // `--land T` calls the exact same arrival motion builder as `rendom scene motion add NAME arrival land=T`.
    if let Some(land) = land_raw.as_deref() {
        let (motion_report, _warns) = crate::commands::scene::motion::apply_arrival_for_table_make(
            &words.scene,
            &mut after_with_tables,
            name,
            land,
            0.8,
            time.as_ref(),
            &in_memory_tables,
        )?;
        if let Some(obj) = after_with_tables["objects"]
            .as_array()
            .and_then(|arr| arr.iter().find(|o| o["name"] == name.as_str()))
        {
            if let Some(op_add) = ops.iter_mut().find_map(|o| match o {
                rendom_store::SceneOp::Add { item, .. } => Some(item),
                _ => None,
            }) {
                if let Some(ops_val) = obj.pointer("/build/operators") {
                    op_add["build"]["operators"] = ops_val.clone();
                }
                if let Some(m_val) = obj.get("motion") {
                    op_add["motion"] = m_val.clone();
                }
            } else {
                if let Some(ops_val) = obj.pointer("/build/operators") {
                    ops.push(rendom_store::SceneOp::Set {
                        path: format!("{name}.build.operators"),
                        value: ops_val.clone(),
                    });
                }
                if let Some(m_val) = obj.get("motion") {
                    ops.push(rendom_store::SceneOp::Set {
                        path: format!("{name}.motion"),
                        value: m_val.clone(),
                    });
                }
            }
        }
        data["motion"] = motion_report;
    }

    let strikes = time.map(|time| time.strikes).unwrap_or_default();
    let own = MutateOptions { dry_run: words.has("--dry-run"), expect_rev: Some(rev) };
    let moved = crate::commands::scene::checked(store, &words.scene, &strikes, &ops, &op, &own)?;
    data["revision"] = json!(moved);
    let next = match words.has("--dry-run") {
        true => "repeat without --dry-run".to_owned(),
        false => format!("rendom probe {name} --scene {label}"),
    };
    Ok((data, vec![next]))
}

fn run_clean(rest: &[String]) -> Envelope {
    Envelope {
        command: "table clean".into(),
        result: exec_clean(rest),
    }
}

fn exec_clean(rest: &[String]) -> Result<(Value, Vec<String>), Error> {
    let words = Words::read(rest, &["--scene"], &["--yes", "--dry-run", "--json"], CLEAN_USAGE)?;
    if let Some(name) = words.names.first() {
        return Err(usage_error(format!("unknown word \"{name}\""), CLEAN_USAGE));
    }
    if words.has("--yes") && words.has("--dry-run") {
        return Err(usage_error("--yes and --dry-run exclude each other", CLEAN_USAGE));
    }
    if !words.scene.is_file() {
        return Err(Error::new(
            Failure::NotFound,
            "scene.missing",
            format!("there is no scene \"{}\"", shown(&words.scene)),
            "check the path to the scene file",
        ));
    }
    let found = rendom_parts::clean(words.folder(), words.has("--yes"))?;
    let list = |tables: &[rendom_parts::OldTable]| -> Vec<Value> {
        let line = |t: &rendom_parts::OldTable| match t.kept_by.is_empty() {
            true => json!({"file": t.file, "bytes": t.bytes}),
            false => json!({"file": t.file, "bytes": t.bytes, "kept_by": t.kept_by}),
        };
        tables.iter().map(line).collect()
    };
    let data = json!({
        "folder": shown(&words.folder().join("tables")),
        "removed": found.removed,
        "old_bytes": found.old_bytes(),
        "old": list(&found.old),
        "kept": list(&found.kept),
    });
    let next = (!found.removed && !found.old.is_empty())
        .then(|| format!("rendom table clean --scene {} --yes", shown(&words.scene)));
    Ok((data, next.into_iter().collect()))
}
