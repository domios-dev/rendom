//! `rendom scene ...`: a scene is read and changed by commands, by one or by several at once.

mod act;
pub(crate) mod sound;
mod script;
pub(super) use script::COMMANDS as SCRIPT_COMMANDS;
pub(super) use act::COMMANDS as ACT_COMMANDS;
mod change;
pub(crate) mod edges;
pub(crate) mod faster;
mod hold;
mod hook;
mod ik;
mod keys;
mod cloth;
mod wind;
mod letters;
mod mesh;
pub(crate) mod motion;
mod read;
mod retarget;
mod together;

pub use change::{TRIES, let_others_pass, checked, checked_or_idle, keys_and_values, logged, made_already, refused, told_already};
pub(crate) use hook::Check;
pub use read::short;

use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use serde_json::Value;

pub const BY: Arg = Arg {
    name: "--by",
    value: "NAME",
    required: true,
    unit: "your own short name, the same each time",
    default: "none (required)",
    about: "Who makes this change. Others see it in the log and in conflicts.",
};

pub const BASE_REV: Arg = Arg {
    name: "--base-rev",
    value: "N",
    required: false,
    unit: "revision",
    default: "the present one",
    about: "The revision you have read. What others changed since stays; the same field is a conflict.",
};

pub const EXPECT_REV: Arg = Arg {
    name: "--expect-rev",
    value: "N",
    required: false,
    unit: "revision",
    default: "any",
    about: "Refuse if anything at all has changed since this revision.",
};

pub const DRY_RUN: Arg = Arg {
    name: "--dry-run",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Say what would happen, and write nothing.",
};

const AGAIN: Arg = Arg {
    name: "--again",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Do it once more. Without it the same command given twice does nothing the second time.",
};

const CLI: ErrorDoc = ErrorDoc {
    code: "cli.usage",
    failure: Failure::Usage,
    when: "A word is missing, unknown or given twice.",
};

const NO_NAME: ErrorDoc = ErrorDoc {
    code: "cli.no_name",
    failure: Failure::Usage,
    when: "--by is missing: every change carries a name.",
};

const BROKEN: ErrorDoc = ErrorDoc {
    code: "cli.broken_json",
    failure: Failure::Usage,
    when: "A value begins as JSON and is not complete: the shell has cut it. The answer names the way without quoting.",
};

const NO_FILE: ErrorDoc = ErrorDoc {
    code: "scene.not_found",
    failure: Failure::NotFound,
    when: "There is no such scene file.",
};

const NO_SCENE: ErrorDoc = ErrorDoc {
    code: "scene.missing",
    failure: Failure::NotFound,
    when: "There is no such scene file.",
};

const BAD_JSON: ErrorDoc = ErrorDoc {
    code: "scene.invalid_json",
    failure: Failure::Refused,
    when: "The text is no JSON; the answer names the line, or the undo that brings the last good revision back.",
};

const EXISTS: ErrorDoc = ErrorDoc {
    code: "scene.exists",
    failure: Failure::Conflict,
    when: "There is another scene at this place already.",
};

const CONFLICT: ErrorDoc = ErrorDoc {
    code: "scene.conflict",
    failure: Failure::Conflict,
    when: "Somebody has changed the same field since your --base-rev; the answer has the field, both values and the name.",
};

const REV_CONFLICT: ErrorDoc = ErrorDoc {
    code: "scene.rev_conflict",
    failure: Failure::Conflict,
    when: "The scene is not at the revision of --expect-rev any more.",
};

const HELD: ErrorDoc = ErrorDoc {
    code: "scene.held",
    failure: Failure::Refused,
    when: "Somebody else holds what this would change or move.",
};

const LOCKED: ErrorDoc = ErrorDoc {
    code: "scene.locked",
    failure: Failure::Refused,
    when: "It is locked for everybody; the answer has the reason.",
};

const UNKNOWN_NAME: ErrorDoc = ErrorDoc {
    code: "scene.unknown_name",
    failure: Failure::NotFound,
    when: "Nothing has this name; the answer gives the nearest names.",
};

const UNKNOWN_KEY: ErrorDoc = ErrorDoc {
    code: "scene.unknown_key",
    failure: Failure::Refused,
    when: "A key that does not exist; the answer lists those that do.",
};

const UNKNOWN_STRIKE: ErrorDoc = ErrorDoc {
    code: "clock.unknown_strike",
    failure: Failure::NotFound,
    when: "The time file has no strike of this name.",
};

const PLACE_TWICE: ErrorDoc = ErrorDoc {
    code: "place.twice",
    failure: Failure::Refused,
    when: "Two keys fix one direction; take one away by setting it to null in the same call.",
};

const PLACE_HELD: ErrorDoc = ErrorDoc {
    code: "place.held",
    failure: Failure::Refused,
    when: "A relation without a number holds the place; the answer names the key.",
};

const OUTSIDE_CLASS: ErrorDoc = ErrorDoc {
    code: "size.outside_class",
    failure: Failure::Refused,
    when: "The real size does not fit the class.",
};

const FLOATING: ErrorDoc = ErrorDoc {
    code: "place.floating",
    failure: Failure::Refused,
    when: "A thing stands on nothing.",
};

const OVERLAP: ErrorDoc = ErrorDoc {
    code: "place.overlap",
    failure: Failure::Refused,
    when: "Two things go into each other.",
};

const MEMBER: ErrorDoc = ErrorDoc {
    code: "part.member",
    failure: Failure::Refused,
    when: "One copy or member cannot be changed alone; the answer names the three ways.",
};

const DUPLICATE: ErrorDoc = ErrorDoc {
    code: "scene.duplicate_name",
    failure: Failure::Conflict,
    when: "The name is taken.",
};

const MISSING_LETTER: ErrorDoc = ErrorDoc {
    code: "letters.missing_character",
    failure: Failure::Refused,
    when: "The font does not hold a letter; the answer names each one and its place in the text.",
};

const MESH_FILE: ErrorDoc = ErrorDoc {
    code: "mesh.file",
    failure: Failure::Refused,
    when: "The file is missing, damaged, no glTF, or needs an extension that nobody here reads (mesh.numbers: a place in it is no number).",
};

const MESH_PACKED: ErrorDoc = ErrorDoc {
    code: "mesh.packed",
    failure: Failure::Refused,
    when: "Its triangles are compressed (Draco, meshopt) or its pictures are neither PNG nor JPEG.",
};

const MESH_PICTURE: ErrorDoc = ErrorDoc {
    code: "mesh.picture",
    failure: Failure::Refused,
    when: "A picture of it is missing or cannot be read.",
};

const NO_FONT: ErrorDoc = ErrorDoc {
    code: "letters.font_not_found",
    failure: Failure::NotFound,
    when: "There is no such font: neither one we ship nor a file beside the scene.",
};

const IN_USE: ErrorDoc = ErrorDoc {
    code: "scene.in_use",
    failure: Failure::Refused,
    when: "Others stand on it or refer to it; the answer names them.",
};

const SHADER: ErrorDoc = ErrorDoc {
    code: "scene.shader_uses_name",
    failure: Failure::Refused,
    when: "Shader files use the old name; the answer lists them.",
};

const REPEAT: ErrorDoc = ErrorDoc {
    code: "repeat.invalid",
    failure: Failure::Refused,
    when: "The row or ring is not complete.",
};

const NOTHING: ErrorDoc = ErrorDoc {
    code: "split.nothing",
    failure: Failure::Refused,
    when: "It has no part and no repeat.",
};

const NO_SEED: ErrorDoc = ErrorDoc {
    code: "split.no_seed",
    failure: Failure::Refused,
    when: "The stones take their pattern from the name, and the picture would change.",
};

const SYNTAX: ErrorDoc = ErrorDoc {
    code: "scene.apply_syntax",
    failure: Failure::Usage,
    when: "A line cannot be read; the answer names it.",
};

const NO_REVISION: ErrorDoc = ErrorDoc {
    code: "scene.no_revision",
    failure: Failure::NotFound,
    when: "There is no such revision; the answer gives the last ones.",
};

const OTHERS: ErrorDoc = ErrorDoc {
    code: "scene.undo_others",
    failure: Failure::Conflict,
    when: "This would take back what others have done; the answer names them and the command that does it.",
};

const STALE: ErrorDoc = ErrorDoc {
    code: "table.stale",
    failure: Failure::Refused,
    when: "Stones are out of date; the answer names the command that makes them anew.",
};

const UNKNOWN_OPERATOR: ErrorDoc = ErrorDoc {
    code: "operator.unknown",
    failure: Failure::NotFound,
    when: "No built-in operator has this name; the answer gives the nearest ones.",
};

const UNKNOWN_KNOB: ErrorDoc = ErrorDoc {
    code: "knob.unknown",
    failure: Failure::Refused,
    when: "The operator has no key of this name; the answer gives the nearest right one.",
};

const OUTSIDE_KNOB: ErrorDoc = ErrorDoc {
    code: "knob.outside",
    failure: Failure::Refused,
    when: "A value lies outside its allowed range or choices.",
};

const OPERATOR_PARAM: ErrorDoc = ErrorDoc {
    code: "operator.parameter",
    failure: Failure::Refused,
    when: "A required moment such as land or at is missing.",
};

const NODE_TWICE: ErrorDoc = ErrorDoc {
    code: "operator.node_twice",
    failure: Failure::Conflict,
    when: "A motion node of this name already exists on the thing.",
};

const KEYS_INVALID: ErrorDoc = ErrorDoc {
    code: "keys.invalid",
    failure: Failure::Refused,
    when: "Key index, time span, or keyframe value is invalid.",
};

const IK_UNKNOWN_BONE: ErrorDoc = ErrorDoc {
    code: "ik.unknown_bone",
    failure: Failure::NotFound,
    when: "The skeleton has no bone of this name; the answer lists available and nearest bones.",
};

const IK_SHORT_CHAIN: ErrorDoc = ErrorDoc {
    code: "ik.short_chain",
    failure: Failure::Refused,
    when: "The bone lacks enough parent bones for two_bone (needs 2) or fabrik.",
};

const IK_NO_SKELETON: ErrorDoc = ErrorDoc {
    code: "ik.no_skeleton",
    failure: Failure::Refused,
    when: "The object is not a rigged mesh with a skeleton.",
};

const RETARGET_NO_SKELETON: ErrorDoc = ErrorDoc {
    code: "retarget.no_skeleton",
    failure: Failure::Refused,
    when: "Source or target mesh has no skeleton.",
};

const RETARGET_UNKNOWN_CLIP: ErrorDoc = ErrorDoc {
    code: "retarget.unknown_clip",
    failure: Failure::NotFound,
    when: "Clip missing from source skeleton.",
};

const RETARGET_UNKNOWN_BONE: ErrorDoc = ErrorDoc {
    code: "retarget.unknown_bone",
    failure: Failure::NotFound,
    when: "Named bone missing from skeleton.",
};

const RETARGET_INVALID: ErrorDoc = ErrorDoc {
    code: "retarget.invalid",
    failure: Failure::Refused,
    when: "Retarget map, override or .glb is invalid.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["scene", "check"],
        topic: "changing",
        summary: "Find every fault of size, place, look and camera (draws nothing unless --edges / --old-shape is given).",
        usage: "rendom scene check [--scene FILE] [--time FILE] [--edges] [--old-shape W:H] [--range A..B] [--every N] [--out FILE]",
        args: &[
            SCENE,
            TIME,
            Arg {
                name: "--edges",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Draw small quick frames and check newly exposed borders for empty void or cut set edges.",
            },
            Arg {
                name: "--old-shape",
                value: "W:H",
                required: false,
                unit: "aspect ratio (e.g. 9:16, 4:3, 16:9)",
                default: "9:16 for wide scenes, 16:9 for tall scenes",
                about: "Previous picture shape before opening the scene (implies --edges).",
            },
            Arg {
                name: "--range",
                value: "A..B",
                required: false,
                unit: "half-open A..B or inclusive A..=B",
                default: "full shot",
                about: "Frame range to sample with --edges.",
            },
            Arg {
                name: "--every",
                value: "N",
                required: false,
                unit: "positive integer stride",
                default: "1 for <= 48 frames, else ~36 samples",
                about: "Frame stride for --edges quick renders.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "out/scene_edges.png (when edge faults are found)",
                about: "Contact sheet PNG of the worst edge frames.",
            },
        ],
        example: Example {
            command: "rendom scene check",
            needs_gpu: false,
            expect: "data.failed = 0 and data.warnings; or one error for each fault, with file, line and next step.",
        },
        errors: &[
            NO_SCENE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            PLACE_TWICE,
            UNKNOWN_KEY,
            STALE,
        ],
        next: "Read the scene: rendom scene show.",
        needs_gpu: false,
        run: Action::Json(|rest| run("check", rest, read::check)),
    },
    Command {
        path: &["scene", "show"],
        topic: "changing",
        summary: "What is in the scene: where, how large, on what; with a name also its text.",
        usage: "rendom scene show [NAME] [--at T] [--full] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[name]",
                value: "",
                required: false,
                unit: "object, group, part, look, shot, or a copy (tower/3)",
                default: "the whole scene",
                about: "One thing, with the text you can change.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "start of the first shot",
                about: "The moment for the places on the screen.",
            },
            Arg {
                name: "--full",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Every member of parts and repeats on a line of its own.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene show still_box",
            needs_gpu: false,
            expect: "data.objects with at, size, real, on, screen; for one name also data.written.",
        },
        errors: &[
            UNKNOWN_NAME,
            NO_SCENE,
            UNKNOWN_STRIKE,
        ],
        next: "Change what you see: rendom scene set NAME.KEY VALUE.",
        needs_gpu: false,
        run: Action::Json(|rest| run("show", rest, read::show)),
    },
    Command {
        path: &["scene", "find"],
        topic: "changing",
        summary: "Names of things by class, group, look, neighbours, or seen by the camera.",
        usage: "rendom scene find [--class CLASS] [--group NAME] [--look NAME] [--near NAME --within METRES] [--in-frame --at T] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--class",
                value: "CLASS",
                required: false,
                unit: "size class",
                default: "any",
                about: "Only things of this class.",
            },
            Arg {
                name: "--group",
                value: "NAME",
                required: false,
                unit: "name",
                default: "any",
                about: "Only members of this group.",
            },
            Arg {
                name: "--look",
                value: "NAME",
                required: false,
                unit: "name under looks",
                default: "any",
                about: "Only things with this look.",
            },
            Arg {
                name: "--near",
                value: "NAME",
                required: false,
                unit: "name",
                default: "anywhere",
                about: "Only things close to this one; needs --within.",
            },
            Arg {
                name: "--within",
                value: "METRES",
                required: false,
                unit: "metres",
                default: "none",
                about: "How close, from surface to surface.",
            },
            Arg {
                name: "--in-frame",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Only things in the picture; needs --at.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "none",
                about: "The moment.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene find --class block",
            needs_gpu: false,
            expect: "data.names, and data.emptied_by if nothing is left.",
        },
        errors: &[
            UNKNOWN_NAME,
            NO_SCENE,
            CLI,
        ],
        next: "Look at one of them: rendom scene show NAME.",
        needs_gpu: false,
        run: Action::Json(|rest| run("find", rest, read::find)),
    },
    Command {
        path: &["scene", "new"],
        topic: "changing",
        summary: "Start a new scene from a file, JSON, or a default stage.",
        usage: "rendom scene new [FILE|JSON] [--name NAME] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[file]",
                value: "",
                required: false,
                unit: "path, or the scene itself as JSON",
                default: "none",
                about: "The text of the scene. If it is the scene file itself, it is taken over as it stands.",
            },
            Arg {
                name: "--name",
                value: "NAME",
                required: false,
                unit: "a-z, 0-9 and _",
                default: "none",
                about: "Instead of a text: a ground, a sun and one shot of 2 seconds.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene new --name castle --scene castle.json --by anna",
            needs_gpu: false,
            expect: "data.rev = 1 and data.check.",
        },
        errors: &[
            NO_NAME,
            EXISTS,
            UNKNOWN_KEY,
            OUTSIDE_CLASS,
            BAD_JSON,
        ],
        next: "Set the length of the film, then add things.",
        needs_gpu: false,
        run: Action::Json(|rest| run("new", rest, change::new)),
    },
    Command {
        path: &["scene", "set"],
        topic: "changing",
        summary: "Change values in one revision; null removes a key.",
        usage: "rendom scene set NAME.KEY VALUE [NAME.KEY VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name.key>",
                value: "",
                required: true,
                unit: "top-level key (speed) or dotted path (person.screen.x, main.with.roof, parts.tower.objects.wall.look, looks.stone.values.roughness)",
                default: "none (required)",
                about: "What to change: bare top-level keys (e.g. speed auto) or dotted paths; lists accept name or number.",
            },
            Arg {
                name: "<value>",
                value: "",
                required: true,
                unit: "JSON, or a word",
                default: "none (required)",
                about: "The new value.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene set still_box.look dark_floor still_box.yaw 30 --by anna --dry-run",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            BROKEN,
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            UNKNOWN_KEY,
            MEMBER,
        ],
        next: "Ask whether all is in the picture: rendom probe.",
        needs_gpu: false,
        run: Action::Json(|rest| run("set", rest, change::set)),
    },
    Command {
        path: &["scene", "add"],
        topic: "changing",
        summary: "Add an object, a group or a shot; the keys say which.",
        usage: "rendom scene add (NAME KEY=VALUE... | JSON...) --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<what>",
                value: "",
                required: true,
                unit: "a name and its keys, or things as JSON",
                default: "none (required)",
                about: "With members it is a group, with from and to a shot, else an object.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene add crate class=block size=[1,1,1] on=floor right_of=still_box gap=1 look=grey_stone --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            BROKEN,
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            DUPLICATE,
            UNKNOWN_KEY,
        ],
        next: "Look at it: rendom scene show NAME.",
        needs_gpu: false,
        run: Action::Json(|rest| run("add", rest, change::add)),
    },
    Command {
        path: &["scene", "rm"],
        topic: "changing",
        summary: "Remove objects, groups or shots.",
        usage: "rendom scene rm NAME [NAME...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "one or more names",
                default: "none (required)",
                about: "What to remove.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene rm ball --by anna --dry-run",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            IN_USE,
            MEMBER,
        ],
        next: "The way back: rendom scene undo.",
        needs_gpu: false,
        run: Action::Json(|rest| run("rm", rest, change::rm)),
    },
    Command {
        path: &["scene", "copy"],
        topic: "changing",
        summary: "Copy an object or group and place it.",
        usage: "rendom scene copy NAME NEW [--set] [KEY=VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The thing.",
            },
            Arg {
                name: "<new>",
                value: "",
                required: true,
                unit: "new name",
                default: "none (required)",
                about: "The name of the copy.",
            },
            Arg {
                name: "--set",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "May stand before the places, for reading.",
            },
            Arg {
                name: "[key=value]",
                value: "",
                required: false,
                unit: "right_of=main gap=3",
                default: "the place of the first one",
                about: "Where the copy stands.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene copy still_box second_box --set at=[3,0.6,0.7] --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            BROKEN,
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            DUPLICATE,
        ],
        next: "Look at it: rendom scene show NEW.",
        needs_gpu: false,
        run: Action::Json(|rest| run("copy", rest, change::copy)),
    },
    Command {
        path: &["scene", "move"],
        topic: "changing",
        summary: "Move by metres; relations stay, their gap or lift changes.",
        usage: "rendom scene move NAME X Y Z [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The thing.",
            },
            Arg {
                name: "<x y z>",
                value: "",
                required: true,
                unit: "metres to the right, to the back, up",
                default: "none (required)",
                about: "How far.",
            },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene move still_box 0.2 0 0 --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            PLACE_HELD,
            MEMBER,
        ],
        next: "If the place is held by a relation without a number, the answer names the key.",
        needs_gpu: false,
        run: Action::Json(|rest| run("move", rest, change::shift)),
    },
    Command {
        path: &["scene", "swap"],
        topic: "changing",
        summary: "Two objects change places, also in relations.",
        usage: "rendom scene swap A B [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<a>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "One.",
            },
            Arg {
                name: "<b>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The other.",
            },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene swap west east --scene towers.json --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            MEMBER,
        ],
        next: "See what moved: rendom probe.",
        needs_gpu: false,
        run: Action::Json(|rest| run("swap", rest, change::swap)),
    },
    Command {
        path: &["scene", "rename"],
        topic: "changing",
        summary: "Another name, wherever it is said; stones stay.",
        usage: "rendom scene rename OLD NEW [--confirm] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<old>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The present name.",
            },
            Arg {
                name: "<new>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The new one.",
            },
            Arg {
                name: "--confirm",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Go on although shader files use the old name.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene rename still_box pillar --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            DUPLICATE,
            SHADER,
            MEMBER,
        ],
        next: "Shader files that use the name are listed; change them.",
        needs_gpu: false,
        run: Action::Json(|rest| run("rename", rest, change::rename)),
    },
    Command {
        path: &["scene", "scale"],
        topic: "changing",
        summary: "Make a thing or group larger, evenly or along one axis.",
        usage: "rendom scene scale NAME FACTOR [--axis x|y|z] [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The thing.",
            },
            Arg {
                name: "<factor>",
                value: "",
                required: true,
                unit: "1.25 or 4/3",
                default: "none (required)",
                about: "One third larger is 4/3. Every metre written inside is multiplied once: sizes, the distances between members of a group, tables of pieces. Distances to things outside stay, and what stands keeps its foot.",
            },
            Arg {
                name: "--axis",
                value: "AXIS",
                required: false,
                unit: "x, y or z",
                default: "all three",
                about: "Only the width, the depth or the height of each thing: z makes a tower taller, not wider.",
            },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene scale main 1.1 --scene towers.json --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            MEMBER,
        ],
        next: "See what moved: rendom probe.",
        needs_gpu: false,
        run: Action::Json(|rest| run("scale", rest, change::scale)),
    },
    Command {
        path: &["scene", "repeat"],
        topic: "changing",
        summary: "Make a row or a ring of one thing.",
        usage: "rendom scene repeat NAME --count N (--along x|y|z --gap METRES | --around NAME --radius METRES) --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "name",
                default: "none (required)",
                about: "The thing.",
            },
            Arg {
                name: "--count",
                value: "N",
                required: true,
                unit: "1 to 1000",
                default: "none (required)",
                about: "How many in all.",
            },
            Arg {
                name: "--along",
                value: "AXIS",
                required: false,
                unit: "x, y or z",
                default: "none",
                about: "A row in this direction; z is a pile, each on the one before.",
            },
            Arg {
                name: "--gap",
                value: "METRES",
                required: false,
                unit: "metres",
                default: "none",
                about: "Between two of the row.",
            },
            Arg {
                name: "--around",
                value: "NAME",
                required: false,
                unit: "name",
                default: "none",
                about: "A ring around the middle of this thing.",
            },
            Arg {
                name: "--radius",
                value: "METRES",
                required: false,
                unit: "metres",
                default: "none",
                about: "Of the ring.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene repeat west --count 2 --along y --gap 3 --scene towers.json --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            REPEAT,
        ],
        next: "One copy has the name NAME/2; make it an own object with rendom scene split.",
        needs_gpu: false,
        run: Action::Json(|rest| run("repeat", rest, change::repeat)),
    },
    Command {
        path: &["scene", "split"],
        topic: "changing",
        summary: "Turn repeat copies or part members into separate objects.",
        usage: "rendom scene split NAME [--all] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "object with a part or a repeat",
                default: "none (required)",
                about: "The whole thing, not one copy.",
            },
            Arg {
                name: "--all",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Open a repeat and its part at once. Without it the copies still use the part.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene split main --scene towers.json --by anna",
            needs_gpu: false,
            expect: "data.new_names: main/roof becomes main_roof.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            NOTHING,
            DUPLICATE,
            NO_SEED,
        ],
        next: "Now each one can be changed alone: rendom scene set tower_3.look.",
        needs_gpu: false,
        run: Action::Json(|rest| run("split", rest, change::split)),
    },
    Command {
        path: &["scene", "apply"],
        topic: "changing",
        summary: "Run many scene commands as one revision; --dry-run --sheet compares before/after.",
        usage: "rendom scene apply FILE|-|LINE [LINE...] [--sheet] [--at T] [--quality NAME] [--samples N] [--out FILE] [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<file>",
                value: "",
                required: true,
                unit: "path; or - for the lines on stdin; or the lines themselves, each in quotes",
                default: "none (required)",
                about: "Lines such as: set main.size [12,12,40]. All verbs of rendom scene that change something.",
            },
            Arg {
                name: "--sheet",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Render a before-and-after comparison sheet (with --dry-run, writes no revision).",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "start of the first shot",
                about: "Moment for the --sheet preview.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "quality preset name",
                default: rendom_render::Quality::DEFAULT,
                about: "Render quality for --sheet.",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "count (>= 1)",
                default: "from --quality",
                about: "Override samples per pixel for --sheet.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "out/apply_preview.png",
                about: "Output PNG path for --sheet.",
            },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene apply \"set still_box.look dark_floor\" \"move still_box 0.1 0 0\" --by anna",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            PLACE_TWICE,
            OUTSIDE_CLASS,
            FLOATING,
            OVERLAP,
            SYNTAX,
            MEMBER,
        ],
        next: "A fault names its line, and nothing is written.",
        needs_gpu: false,
        run: Action::Json(|rest| run("apply", rest, change::apply)),
    },
    Command {
        path: &["scene", "hold"],
        topic: "together",
        summary: "Hold a scene target while editing, or bake a figure's hand hold on a prop.",
        usage: "rendom scene hold (NAME[.KEY] [--why TEXT] | ACTOR[.SIDE] PROP --from WHEN --to WHEN [--at SITE] [--dir X,Y,Z] [--grip fist|pinch|flat|pen] [--mode MODE] [--follow] [--carry] [--to-at X,Y,Z] [--lead S] [--release S] [--name NAME] | show [ACTOR] | rm ACTOR HOLD) [--by NAME] [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<args...>",
                value: "",
                required: true,
                unit: "NAME[.KEY] | ACTOR[.SIDE] PROP | show [ACTOR] | rm ACTOR HOLD",
                default: "none (required)",
                about: "One name locks a scene target; ACTOR[.SIDE] PROP bakes arm reach, body lean, finger contact, and prop keys.",
            },
            Arg {
                name: "--why",
                value: "TEXT",
                required: false,
                unit: "a few words",
                default: "being worked on",
                about: "Stands in every refusal (scene lock).",
            },
            Arg { name: "--at", value: "SITE", required: false, unit: "edge_left|edge_right|edge_top|top|handle|nearest|[x,y,z]", default: "auto", about: "Place on the prop to grasp (hand hold)." },
            Arg { name: "--dir", value: "X,Y,Z", required: false, unit: "prop-local direction", default: "auto", about: "Optional approach or palm direction override." },
            Arg { name: "--grip", value: "KIND", required: false, unit: "fist|pinch|flat|pen", default: "auto from shape", about: "Optional grip override (normally chosen from shape)." },
            Arg { name: "--from", value: "WHEN", required: false, unit: "12f, 0.5s, or strike", default: "none", about: "Moment the hand closes on the prop." },
            Arg { name: "--to", value: "WHEN", required: false, unit: "60f, 2.5s, or strike", default: "none", about: "Moment the hand releases or hands off." },
            Arg { name: "--mode", value: "MODE", required: false, unit: "carry|follow", default: "auto", about: "carry moves the prop via object.keys; follow tracks a fixed or moving prop." },
            Arg { name: "--follow", value: "", required: false, unit: "switch", default: "off", about: "Shorthand for --mode follow." },
            Arg { name: "--carry", value: "", required: false, unit: "switch", default: "off", about: "Shorthand for --mode carry." },
            Arg { name: "--to-at", value: "X,Y,Z", required: false, unit: "world metres", default: "follow body", about: "Optional destination to carry the prop to by --to." },
            Arg { name: "--lead", value: "S", required: false, unit: "seconds", default: "0.35", about: "Pre-reach arc duration before --from." },
            Arg { name: "--release", value: "S", required: false, unit: "seconds", default: "0.35", about: "Release return duration after --to." },
            Arg { name: "--name", value: "NAME", required: false, unit: "hold name", default: "auto", about: "Name for the baked IK constraint and clip layer." },
            Arg { name: "--by", value: "NAME", required: false, unit: "your own short name", default: "none", about: "Required for changes." },
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene hold still_box --by anna",
            needs_gpu: false,
            expect: "data.held lists all holds and locks (or data.chosen for a hand hold).",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            MEMBER,
            CONFLICT,
            REV_CONFLICT,
        ],
        next: "Release a lock with `rendom scene release`, or verify a hand hold with `rendom scene check`.",
        needs_gpu: false,
        run: Action::Json(|rest| run("hold", rest, hold_dispatch)),
    },
    Command {
        path: &["scene", "release"],
        topic: "together",
        summary: "End your own hold.",
        usage: "rendom scene release NAME[.KEY] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "NAME or NAME.KEY",
                default: "none (required)",
                about: "What you hold.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
        ],
        example: Example {
            command: "rendom scene release still_box --by anna",
            needs_gpu: false,
            expect: "data.held without it.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            HELD,
        ],
        next: "Others can change it now.",
        needs_gpu: false,
        run: Action::Json(|rest| run("release", rest, together::release)),
    },
    Command {
        path: &["scene", "lock"],
        topic: "together",
        summary: "Nobody changes this until unlocked, you included.",
        usage: "rendom scene lock NAME[.KEY] --why TEXT --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "NAME or NAME.KEY",
                default: "none (required)",
                about: "What to lock.",
            },
            Arg {
                name: "--why",
                value: "TEXT",
                required: true,
                unit: "a few words",
                default: "none (required)",
                about: "Stands in every refusal.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
        ],
        example: Example {
            command: "rendom scene lock still_box --why \"owner approved\" --by anna",
            needs_gpu: false,
            expect: "data.held lists all holds and locks.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            HELD,
            UNKNOWN_NAME,
            MEMBER,
        ],
        next: "Unlock it: rendom scene unlock NAME.",
        needs_gpu: false,
        run: Action::Json(|rest| run("lock", rest, together::lock)),
    },
    Command {
        path: &["scene", "unlock"],
        topic: "together",
        summary: "Take a lock away.",
        usage: "rendom scene unlock NAME[.KEY] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "NAME or NAME.KEY",
                default: "none (required)",
                about: "What is locked.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
        ],
        example: Example {
            command: "rendom scene unlock still_box --by anna",
            needs_gpu: false,
            expect: "data.held without it.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            HELD,
        ],
        next: "It can be changed again.",
        needs_gpu: false,
        run: Action::Json(|rest| run("unlock", rest, together::unlock)),
    },
    Command {
        path: &["scene", "log"],
        topic: "together",
        summary: "Who changed what: last revisions or all since one.",
        usage: "rendom scene log [--since N] [--scene FILE]",
        args: &[
            Arg {
                name: "--since",
                value: "N",
                required: false,
                unit: "revision",
                default: "the last 10",
                about: "Everything after this revision. Ask next time with data.rev, and you miss nothing.",
            },
            SCENE,
        ],
        example: Example {
            command: "rendom scene log --since 0",
            needs_gpu: false,
            expect: "data.revisions with rev, by, command and changes in words; data.rev for the next time.",
        },
        errors: &[
            NO_FILE,
            NO_REVISION,
        ],
        next: "Compare two of them: rendom scene diff A B.",
        needs_gpu: false,
        run: Action::Json(|rest| run("log", rest, together::log)),
    },
    Command {
        path: &["scene", "diff"],
        topic: "together",
        summary: "What differs between two revisions.",
        usage: "rendom scene diff [A] [B] [--scene FILE]",
        args: &[
            Arg {
                name: "[a]",
                value: "",
                required: false,
                unit: "revision",
                default: "the one before the present",
                about: "The earlier one.",
            },
            Arg {
                name: "[b]",
                value: "",
                required: false,
                unit: "revision",
                default: "the present one",
                about: "The later one.",
            },
            SCENE,
        ],
        example: Example {
            command: "rendom scene diff",
            needs_gpu: false,
            expect: "data.changed with from and to, and data.words.",
        },
        errors: &[
            NO_FILE,
            NO_REVISION,
        ],
        next: "Go back to one: rendom scene undo --to N.",
        needs_gpu: false,
        run: Action::Json(|rest| run("diff", rest, together::diff)),
    },
    Command {
        path: &["scene", "undo"],
        topic: "together",
        summary: "Back to an earlier revision, as a new one; repairs a broken file.",
        usage: "rendom scene undo [--to N] [--including NAMES] [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--to",
                value: "N",
                required: false,
                unit: "revision",
                default: "the one before",
                about: "The revision to go back to.",
            },
            Arg {
                name: "--including",
                value: "NAMES",
                required: false,
                unit: "anna,bob",
                default: "only your own changes",
                about: "Take back the changes of these others too.",
            },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene undo --to 1 --including ben --by anna --dry-run",
            needs_gpu: false,
            expect: "data.changed, data.moved with the reason, data.reached for copies of parts, data.check, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            NO_REVISION,
            OTHERS,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
        ],
        next: "Look at the scene: rendom scene show.",
        needs_gpu: false,
        run: Action::Json(|rest| run("undo", rest, together::undo)),
    },
    Command {
        path: &["scene", "letters", "add"],
        topic: "letters",
        summary: "Add solid words or a flat sign.",
        usage: "rendom scene letters add NAME text=\"...\" height=METRES [KEY=VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "a new name",
                default: "none (required)",
                about: "The object that is made of the words. It moves, is lit and is hidden like any other.",
            },
            Arg {
                name: "<key=value...>",
                value: "",
                required: true,
                unit: "text=\"AUTUMN\\nSKY\" height=0.6 depth=0.08 font=plain on=ground",
                default: "depth 0.14 of the height, bevel 0.01 of it, font plain, class free",
                about: "text and height (metres of a capital) are needed. depth in metres, 0 is a flat sign; bevel in metres; font is plain, written or a font file beside the scene; width in metres breaks lines; text_align is left, middle or right; weight, spacing and line_gap as in the crate. Every other key is one of `scene add`: at, on, front_of, yaw, look, seen.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene letters add title text=AUTUMN height=0.8 depth=0.1 on=floor --by anna",
            needs_gpu: false,
            expect: "data.letters with the file of the layer, its words and the font; data.changed and data.rev.",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            MISSING_LETTER,
            NO_FONT,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            FLOATING,
            OVERLAP,
            DUPLICATE,
            UNKNOWN_KEY,
        ],
        next: "Look at it: rendom frame. Its answer says when words are cut off or too weak.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "letters", "add"], rest, letters::add)),
    },
    Command {
        path: &["scene", "letters", "set"],
        topic: "letters",
        summary: "Change words, font or height; motion stays.",
        usage: "rendom scene letters set NAME [text=\"...\"] [KEY=VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "an object made of letters",
                default: "none (required)",
                about: "Its place, look, motion and tracks stay as they are.",
            },
            Arg {
                name: "<key=value...>",
                value: "",
                required: true,
                unit: "text=\"WINTER\" font=written height=0.5",
                default: "whatever is not named stays",
                about: "text, font, height, depth, bevel, width, text_align, weight, spacing, line_gap, as for `scene letters add`.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene letters set title text=WINTER --by anna",
            needs_gpu: false,
            expect: "data.letters with the new file, its words and the font; data.changed and data.rev.",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            MISSING_LETTER,
            NO_FONT,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
            OVERLAP,
        ],
        next: "Look at it: rendom frame.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "letters", "set"], rest, letters::set)),
    },
    Command {
        path: &["scene", "mesh", "add"],
        topic: "meshes",
        summary: "Add a .glb of triangles.",
        usage: "rendom scene mesh add NAME FILE [KEY=VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<name>",
                value: "",
                required: true,
                unit: "a new name",
                default: "none (required)",
                about: "The object. It moves, is lit, is copied and is hidden like any other.",
            },
            Arg {
                name: "<file>",
                value: "",
                required: true,
                unit: "meshes/oak.glb",
                default: "none (required)",
                about: "Its place, counted from the folder of the scene. One from elsewhere is copied into meshes/ there, with the files it names, never over another. Up and front are turned to those of the scene.",
            },
            Arg {
                name: "<key=value...>",
                value: "",
                required: false,
                unit: "height=9 on=ground look=bark",
                default: "as many metres as the file says, class free",
                about: "height, width or depth in metres, one of them; the other two follow. Every other key is one of `scene add`: at, on, front_of, yaw, look, seen.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene mesh add rock meshes/stone.glb height=0.6 on=floor at=[4,-3] --by anna",
            needs_gpu: false,
            expect: "data.mesh with the digest, the triangles, the parts and what is ignored; data.changed and data.rev.",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            MESH_FILE,
            MESH_PACKED,
            MESH_PICTURE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            UNKNOWN_NAME,
        ],
        next: "Look at it: rendom frame.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "mesh", "add"], rest, mesh::add)),
    },
    Command {
        path: &["scene", "mesh", "show"],
        topic: "meshes",
        summary: "What a .glb holds.",
        usage: "rendom scene mesh show FILE",
        args: &[Arg {
            name: "<file>",
            value: "",
            required: true,
            unit: "a path from where you are",
            default: "none (required)",
            about: "No scene is needed. Sizes are in the unit of the file, width, depth and height as in a scene.",
        }],
        example: Example {
            command: "rendom scene mesh show meshes/stone.glb",
            needs_gpu: false,
            expect: "data.digest, data.triangles, data.size, data.parts with their names, data.ignored.",
        },
        errors: &[CLI, MESH_FILE],
        next: "Add it: rendom scene mesh add NAME FILE height=METRES on=ground.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "mesh", "show"], rest, mesh::show)),
    },
    Command {
        path: &["scene", "cloth"],
        topic: "wind",
        summary: "Edit cloth chains and dress a coated/scarfed figure in one step.",
        usage: "rendom scene cloth (show OBJ | add OBJ NAME bones=ROOT,TIP kind=... | add OBJ --auto | set OBJ NAME KEY=VALUE... | setup OBJ KEY=VALUE... | dress OBJ [clip=CLIP] [pose=S] [direction=DEG] [wind=PRESET|M_S] [stream=M_S] [coat_width=RATIO] [lag=STEP] [max_bend=DEG] | rm OBJ NAME) [--by NAME] [--scene FILE]",
        args: &[
            Arg { name: "<args...>", value: "", required: true, unit: "VERB OBJECT [NAME] [KEY=VALUE...]", default: "none", about: "List bones from root to tip, e.g. bones=wool_0,wool_1. Choose kind=heavy_wool or kind=light_scarf. Use `dress OBJ` to auto-add chains and set clip/pose, wind direction, scarf stream/lag/max_bend, and coat_width in one call." },
            Arg { name: "--by", value: "NAME", required: false, unit: "your own short name", default: "none", about: "Required for changes." },
            Arg { name: "--auto", value: "", required: false, unit: "switch", default: "off", about: "Discover coat and scarf chains by bone name." },
            BASE_REV, EXPECT_REV, DRY_RUN, SCENE, TIME,
        ],
        example: Example { command: "rendom scene cloth show rig", needs_gpu: false, expect: "data.cloth, data.bones, and data.proposed." },
        errors: &[CLI, NO_FILE, UNKNOWN_NAME, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "rendom guide wind",
        needs_gpu: false,
        run: Action::Json(|rest| run("cloth", rest, cloth::run)),
    },
    Command {
        path: &["scene", "wind"],
        topic: "wind",
        summary: "Set wind keys.",
        usage: "rendom scene wind (show | set PRESET [KEY=VALUE...] | key at=SECONDS KEY=VALUE... | rm) [--by NAME] [--scene FILE]",
        args: &[
            Arg { name: "<args...>", value: "", required: true, unit: "VERB [PRESET] [KEY=VALUE...]", default: "none", about: "show | set PRESET [KEY=VALUE...] | key at=SECONDS KEY=VALUE... | rm" },
            Arg { name: "--by", value: "NAME", required: false, unit: "your own short name", default: "none", about: "Required for changes." },

            BASE_REV, EXPECT_REV, DRY_RUN, SCENE, TIME,
        ],
        example: Example { command: "rendom scene wind show", needs_gpu: false, expect: "data.wind and data.settings." },
        errors: &[CLI, NO_FILE, UNKNOWN_NAME, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "rendom guide wind",
        needs_gpu: false,
        run: Action::Json(|rest| run("wind", rest, wind::run)),
    },
    Command {
        path: &["scene", "ik"],
        topic: "meshes",
        summary: "Inspect bones or edit IK.",
        usage: "rendom scene ik (show OBJ | add OBJ NAME kind=... bone=... target=[x,y,z] ... | pin OBJ NAME at=T ... | rm OBJ NAME | link NAME a=OBJ:BONE b=OBJ:BONE [from=T] [to=T] ... | unlink NAME) [--by NAME] [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<verb>",
                value: "",
                required: true,
                unit: "show, add, pin, rm, link, or unlink",
                default: "none (required)",
                about: "show lists bones, IK and links; add defines two_bone|fabrik|look_at; pin sets spline keyframes; rm deletes one; link couples two rigs' hands with shoulder pull over a time range; unlink removes a link.",
            },
            Arg {
                name: "<args...>",
                value: "",
                required: true,
                unit: "OBJECT [NAME] [KEY=VALUE...]",
                default: "none (required)",
                about: "add takes kind=, bone=, target=[x,y,z], optional pole=, root=, space=world|local, weight=, max_angle=, aim_axis=. pin takes at=24f|1.5|strike, target=/weight=/pole=, ease=spline|smooth|line|in|out|hold.",
            },
            Arg {
                name: "--by",
                value: "NAME",
                required: false,
                unit: "your own short name",
                default: "none (required for add, pin, rm)",
                about: "Who makes this change. Not needed for show.",
            },
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene ik show rig",
            needs_gpu: false,
            expect: "data.bones and data.ik (or data.changed and data.rev for add, pin, rm).",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            IK_UNKNOWN_BONE,
            IK_SHORT_CHAIN,
            IK_NO_SKELETON,
            UNKNOWN_STRIKE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
        ],
        next: "Pin keyframes with `rendom scene ik pin OBJ NAME at=0f target=[0,0,0] --by NAME`, then draw with `rendom frame`.",
        needs_gpu: false,
        run: Action::Json(|rest| run("ik", rest, ik::run)),
    },
    Command {
        path: &["scene", "retarget"],
        topic: "meshes",
        summary: "Show, set or remove live retarget.",
        usage: "rendom scene retarget (show OBJ | set OBJ from=SRC.glb clip=CLIP [map=MAP.json] | rm OBJ) [--by NAME] [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<verb>",
                value: "",
                required: true,
                unit: "show, set, or rm",
                default: "none (required)",
                about: "show inspects live retarget config; set binds a source rig clip and optional map; rm clears live retarget.",
            },
            Arg {
                name: "<args...>",
                value: "",
                required: true,
                unit: "OBJECT [KEY=VALUE...]",
                default: "none (required)",
                about: "set takes from=SRC.glb, clip=CLIP, optional map=MAP.json.",
            },
            Arg {
                name: "--by",
                value: "NAME",
                required: false,
                unit: "your own short name",
                default: "none (required for set, rm)",
                about: "Who makes this change. Not needed for show.",
            },
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene retarget show rig",
            needs_gpu: false,
            expect: "data.retarget and data.bones (or data.changed and data.rev for set, rm).",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            MESH_FILE,
            RETARGET_NO_SKELETON,
            RETARGET_UNKNOWN_CLIP,
            RETARGET_UNKNOWN_BONE,
            RETARGET_INVALID,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
        ],
        next: "Draw with `rendom frame` or bake with `rendom retarget clip`.",
        needs_gpu: false,
        run: Action::Json(|rest| run("retarget", rest, retarget::run)),
    },
    Command {
        path: &["scene", "motion", "add"],
        topic: "motions",
        summary: "Add motion to a box, group, part, repeat or pieces.",
        usage: "rendom scene motion add TARGET OPERATOR [KEY=VALUE...] [--name NODE] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<target>",
                value: "",
                required: true,
                unit: "object, group, part user, repeat or piece table",
                default: "none (required)",
                about: "What moves.",
            },
            Arg {
                name: "<operator>",
                value: "",
                required: true,
                unit: "arrival, hang, strike, stop, fall, swap, grow, noise, drift or sway",
                default: "none (required)",
                about: "Which motion operator from `rendom guide list operators`.",
            },
            Arg {
                name: "[key=value...]",
                value: "",
                required: false,
                unit: "land=beat flight=0.8 from=[6,-4,12] spin=[1,0.5,-1] lift=1 spread=1",
                default: "operator defaults; multi-stone arrival auto-starts outside the picture if `from` is omitted",
                about: "Operator knobs and motion overlays (`from`, `spin`, `lift`, `spread`, `offset`, `speed`, `tumble`, `to`, `turn`, `pairs`); `from` is metres [right, away from the camera, up] from rest. On a new built-in wall, `rendom table make --builtin ... --land T` uses this same arrival motion.",
            },
            Arg {
                name: "--name",
                value: "NODE",
                required: false,
                unit: "node name",
                default: "fly for arrival, else the operator name",
                about: "Stable name of this motion node, used by `scene motion set` and `rm`.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion add still_box arrival land=1.0 flight=0.8 from=[6,-4,12] spin=[1,0.5,-1] --by anna --dry-run",
            needs_gpu: false,
            expect: "data.motion with first/last moving frame, start_screen, seen_by_camera, units, warnings, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            UNKNOWN_OPERATOR,
            UNKNOWN_KNOB,
            OUTSIDE_KNOB,
            OPERATOR_PARAM,
            NODE_TWICE,
            UNKNOWN_STRIKE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            MEMBER,
        ],
        next: "Draw a mid-flight frame or inspect with `rendom scene motion show TARGET`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "add"], rest, motion::add)),
    },
    Command {
        path: &["scene", "motion", "show"],
        topic: "motions",
        summary: "Show motion nodes, moving frames and visibility.",
        usage: "rendom scene motion show [TARGET] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[target]",
                value: "",
                required: false,
                unit: "object or group name",
                default: "every moving object",
                about: "What to inspect.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion show",
            needs_gpu: false,
            expect: "data.moving (or data.nodes and data.motion with frames, start_screen, seen_by_camera and warnings).",
        },
        errors: &[
            NO_SCENE,
            UNKNOWN_NAME,
            UNKNOWN_STRIKE,
        ],
        next: "Adjust a knob with `rendom scene motion set TARGET.NODE.KEY VALUE`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "show"], rest, motion::show)),
    },
    Command {
        path: &["scene", "motion", "set"],
        topic: "motions",
        summary: "Change knobs on a motion node.",
        usage: "rendom scene motion set TARGET.NODE.KEY VALUE [TARGET.NODE.KEY VALUE...] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<target.node.key>",
                value: "",
                required: true,
                unit: "path: lantern.fly.flight, lantern.fly.from, stones.fly.spread",
                default: "none (required)",
                about: "Which target, motion node and key to change.",
            },
            Arg {
                name: "<value>",
                value: "",
                required: true,
                unit: "number, [x,y,z], word, or moment",
                default: "none (required)",
                about: "The new value.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion set flying_box.fly.flight 0.5 --by anna --dry-run",
            needs_gpu: false,
            expect: "data.changed, data.motion with updated frames and visibility, and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            UNKNOWN_KNOB,
            OUTSIDE_KNOB,
            UNKNOWN_STRIKE,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            MEMBER,
        ],
        next: "Inspect with `rendom scene motion show TARGET` or draw a frame.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "set"], rest, motion::set)),
    },
    Command {
        path: &["scene", "motion", "rm"],
        topic: "motions",
        summary: "Remove motion from a target.",
        usage: "rendom scene motion rm TARGET [NODE] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<target>",
                value: "",
                required: true,
                unit: "object or group name",
                default: "none (required)",
                about: "What loses its motion.",
            },
            Arg {
                name: "[node]",
                value: "",
                required: false,
                unit: "motion node name",
                default: "all motion nodes on target",
                about: "Remove only this node and reconnect the remaining chain.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion rm flying_box --by anna --dry-run",
            needs_gpu: false,
            expect: "data.changed and data.rev.",
        },
        errors: &[
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
            MEMBER,
        ],
        next: "The way back: rendom scene undo.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "rm"], rest, motion::rm)),
    },
    faster::COMMAND,
    Command {
        path: &["scene", "motion", "keys"],
        topic: "keys",
        summary: "Set object keyframes in one line or from JSON.",
        usage: "rendom scene motion keys TARGET [SPEC] [--from FILE] [--replace] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<target>",
                value: "",
                required: true,
                unit: "object name",
                default: "none (required)",
                about: "Object to keyframe.",
            },
            Arg {
                name: "[spec]",
                value: "",
                required: false,
                unit: "\"T at=x,y,z [yaw=D] [pitch=D] [roll=D] [scale=S] [ease=E] [corner] ; ...\" or @file.json",
                default: "none (or use --from)",
                about: "Semicolon-separated keys. Times: 1.5s, 24f, f24, strike, or +0.5s. Values with leading + are relative to the previous key.",
            },
            Arg {
                name: "--from",
                value: "FILE",
                required: false,
                unit: "JSON file path",
                default: "none",
                about: "Load keys from a JSON array or {\"keys\": [...]} file.",
            },
            Arg {
                name: "--replace",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Replace existing keys instead of merging by time.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion keys still_box \"0s at=0.9,0.6,0.7 ; 1.2s at=+0.8,0,0 yaw=+40 ease=out ; box.hit at=1.7,0.6,0.7\" --by anna --dry-run",
            needs_gpu: false,
            expect: "data.keys with indexed keys, stretch distances, top speeds, warnings, and data.rev.",
        },
        errors: &[
            CLI,
            NO_NAME,
            NO_FILE,
            UNKNOWN_NAME,
            UNKNOWN_STRIKE,
            KEYS_INVALID,
            CONFLICT,
            REV_CONFLICT,
            HELD,
            LOCKED,
        ],
        next: "Check the path without a window: rendom scene motion strip TARGET.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "keys"], rest, keys::keys)),
    },
    Command {
        path: &["scene", "motion", "list"],
        topic: "keys",
        summary: "List object keys, stretch speeds and path warnings.",
        usage: "rendom scene motion list [TARGET] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "[target]",
                value: "",
                required: false,
                unit: "object name",
                default: "every keyed object",
                about: "Object whose keys to inspect.",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion list",
            needs_gpu: false,
            expect: "data.keyed (or data.keys, data.stretches, and data.warnings).",
        },
        errors: &[NO_SCENE, UNKNOWN_NAME, UNKNOWN_STRIKE],
        next: "Draw a contact strip with `rendom scene motion strip TARGET`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "list"], rest, keys::list)),
    },
    Command {
        path: &["scene", "motion", "move"],
        topic: "keys",
        summary: "Shift object keys in time.",
        usage: "rendom scene motion move TARGET SELECTOR TO_OR_DELTA [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg { name: "<target>", value: "", required: true, unit: "object name", default: "none", about: "Keyed object." },
            Arg { name: "<selector>", value: "", required: true, unit: "0, 1..2, 0,2, or all", default: "none", about: "0-based key indices to move." },
            Arg { name: "<to_or_delta>", value: "", required: true, unit: "+0.5s, -12f, 2.0s, 48f, or strike", default: "none", about: "Relative time shift or new time for first selected key." },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion move still_box 1 +0.25s --by anna --dry-run",
            needs_gpu: false,
            expect: "data.keys with updated frames, speeds and warnings.",
        },
        errors: &[CLI, NO_NAME, NO_FILE, UNKNOWN_NAME, UNKNOWN_STRIKE, KEYS_INVALID, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "Inspect with `rendom scene motion list TARGET`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "move"], rest, keys::move_keys)),
    },
    Command {
        path: &["scene", "motion", "stretch"],
        topic: "keys",
        summary: "Retime a key span A..B to C..D (or by a factor).",
        usage: "rendom scene motion stretch TARGET A..B [to] C..D [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg { name: "<target>", value: "", required: true, unit: "object name", default: "none", about: "Keyed object." },
            Arg { name: "<a..b>", value: "", required: true, unit: "0..2 or 0s..1.5s", default: "none", about: "Source key index range or time range." },
            Arg { name: "<c..d>", value: "", required: true, unit: "0s..2.5s or factor (1.5)", default: "none", about: "Target time span (optional literal `to` before it) or scale factor." },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion stretch still_box 0..1 to 0s..1.8s --by anna --dry-run",
            needs_gpu: false,
            expect: "data.keys with retimed frames, speeds and warnings.",
        },
        errors: &[CLI, NO_NAME, NO_FILE, UNKNOWN_NAME, UNKNOWN_STRIKE, KEYS_INVALID, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "Check the motion strip: rendom scene motion strip TARGET.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "stretch"], rest, keys::stretch)),
    },
    Command {
        path: &["scene", "motion", "copy"],
        topic: "keys",
        summary: "Copy keys to another object or time.",
        usage: "rendom scene motion copy TARGET SELECTOR --to DEST [--at T] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg { name: "<target>", value: "", required: true, unit: "object name", default: "none", about: "Source object." },
            Arg { name: "<selector>", value: "", required: true, unit: "0, 0..2, or all", default: "none", about: "Keys to copy." },
            Arg { name: "--to", value: "DEST", required: true, unit: "object name or time (2.5s, +1s)", default: "none", about: "Destination object or destination start time." },
            Arg { name: "--at", value: "T", required: false, unit: "moment (1.0s, 24f, strike)", default: "keep times", about: "Start time when copying to another object." },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion copy still_box 0 --to 2.0s --by anna --dry-run",
            needs_gpu: false,
            expect: "data.keys with copied keys and warnings.",
        },
        errors: &[CLI, NO_NAME, NO_FILE, UNKNOWN_NAME, UNKNOWN_STRIKE, KEYS_INVALID, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "Inspect with `rendom scene motion list TARGET`.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "copy"], rest, keys::copy)),
    },
    Command {
        path: &["scene", "motion", "delete"],
        topic: "keys",
        summary: "Delete object keyframes by index or range.",
        usage: "rendom scene motion delete TARGET SELECTOR [--again] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg { name: "<target>", value: "", required: true, unit: "object name", default: "none", about: "Keyed object." },
            Arg { name: "<selector>", value: "", required: true, unit: "1, 1..2, or all", default: "none", about: "0-based key indices to remove." },
            AGAIN,
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion delete still_box 1 --by anna --dry-run",
            needs_gpu: false,
            expect: "data.keys with remaining keys.",
        },
        errors: &[CLI, NO_NAME, NO_FILE, UNKNOWN_NAME, KEYS_INVALID, CONFLICT, REV_CONFLICT, HELD, LOCKED],
        next: "Undo if needed: rendom scene undo.",
        needs_gpu: false,
        run: Action::Json(|rest| run_path(&["scene", "motion", "delete"], rest, keys::delete)),
    },
    Command {
        path: &["scene", "motion", "strip"],
        topic: "keys",
        summary: "Draw a contact strip of keys and midpoints with the 3D path.",
        usage: "rendom scene motion strip TARGET [--quality NAME] [--samples N] [--columns N] [--out FILE] [--scene FILE] [--time FILE]",
        args: &[
            Arg { name: "<target>", value: "", required: true, unit: "object name", default: "none", about: "Keyed object to render." },
            Arg { name: "--quality", value: "NAME", required: false, unit: "quality preset", default: rendom_render::Quality::DEFAULT, about: "Render quality." },
            Arg { name: "--samples", value: "N", required: false, unit: "count (>= 1)", default: "from --quality", about: "Override samples per pixel." },
            Arg { name: "--columns", value: "N", required: false, unit: "count (>= 1)", default: "5", about: "Tiles per row." },
            Arg { name: "--out", value: "FILE", required: false, unit: "path (.png)", default: "out/keys_TARGET.png", about: "Output PNG path." },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom scene motion strip cube --out out/keys_cube.png",
            needs_gpu: true,
            expect: "data.file, data.tile_count, and data.keys with path summary and warnings.",
        },
        errors: &[CLI, NO_SCENE, UNKNOWN_NAME, KEYS_INVALID],
        next: "Inspect data.file, or jump to a key in a live window with `rendom play show --jump-key 1`.",
        needs_gpu: true,
        run: Action::Json(|rest| run_path(&["scene", "motion", "strip"], rest, keys::strip)),
    },
];

/// The command `scene <verb>`.
fn command(verb: &str) -> &'static Command {
    let found = COMMANDS
        .iter()
        .find(|command| command.path.len() == 2 && command.path[1] == verb);
    found.expect("every verb stands in the table")
}

fn command_path(path: &[&str]) -> &'static Command {
    COMMANDS
        .iter()
        .find(|command| command.path == path)
        .expect("every path stands in the table")
}

type Answer = Result<(Value, Vec<String>), Error>;

fn hold_dispatch(words: &Words) -> Answer {
    let is_hand_flag = words.get("--from").is_some()
        || words.get("--to").is_some()
        || words.get("--at").is_some()
        || words.get("--grip").is_some()
        || words.get("--mode").is_some()
        || words.get("--to-at").is_some()
        || words.has("--follow")
        || words.has("--carry");
    if !is_hand_flag && words.plain.len() == 1 && words.plain[0] != "show" {
        together::hold(words)
    } else {
        hold::run(words)
    }
}

fn run(
    verb: &str,
    rest: &[String],
    work: fn(&Words) -> Answer,
) -> Envelope {
    let command = command(verb);
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn run_path(
    path: &[&str],
    rest: &[String],
    work: fn(&Words) -> Answer,
) -> Envelope {
    let command = command_path(path);
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}
