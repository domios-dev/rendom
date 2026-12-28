//! `rendom compose find|choose|check|taste`: search diverse camera & light views, check
//! composition rules without a fake total beauty score, and learn readable taste from choices.

pub mod from_picture;
pub mod metrics;
pub mod overlay;
pub mod picture;
pub mod search;
pub mod taste;

use crate::commands::draw::{film_time, id_names_for_scene, resolve_frame};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::scene::{BASE_REV, BY, DRY_RUN, EXPECT_REV, checked_or_idle, logged};
use crate::commands::words::{Words, of_store};
use crate::commands::{of_output, parse_range, shown};
use crate::load::Laid;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use metrics::{AnalyzeInput, Thresholds, WishContext, analyze_frame, check_cut};
use overlay::render_diagnostic_overlay;
use rendom_core::{Envelope, Error, Failure, FilmTime, Name};
use rendom_gpu::{Device, DeviceOptions};
use rendom_output::read_png;
use rendom_render::{Cache, FileFormat, Quality};
use rendom_scene::state_at;
use rendom_sheet::canvas::image_to_srgb_rgb8_bytes;
use rendom_sheet::write_sheet_png;
use rendom_store::SceneOp;
use search::{
    ComposeSession, FindRequest, Mood, SearchMode, exact_aspect_size, extract_drawn_buffers,
    project_polyline, render_one_cached, run_find, session_path_for,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use taste::{ChoiceEntry, TasteProfile, append_choice, default_taste_path, load_choices};

type Answer = Result<(Value, Vec<String>), Error>;

const NO_SCENE: ErrorDoc = ErrorDoc {
    code: "scene.missing",
    failure: Failure::NotFound,
    when: "The --scene file does not exist.",
};

const UNKNOWN_NAME: ErrorDoc = ErrorDoc {
    code: "scene.unknown_name",
    failure: Failure::NotFound,
    when: "Named subject or shot does not exist in the scene.",
};

const CLI_USAGE: ErrorDoc = ErrorDoc {
    code: "cli.usage",
    failure: Failure::Usage,
    when: "Missing required flag, unknown word, or invalid value.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["compose", "find"],
        topic: "composition",
        summary: "Search camera, lens, height and light views; keep 9 to 12 different good views on one numbered sheet.",
        usage: "rendom compose find --subject NAME [--mood calm|threat|lonely|heroic|intimate|dramatic] [--shot NAME] [--at T | --range A..B] [--mode camera|arrange] [--move OBJ1,OBJ2] [--count N] [--seed N] [--light-search on|off] [--skyline X,Y,Z;...] [--leading-line X,Y,Z;...] [--focus X,Y,Z] [--quality NAME] [--samples N] [--taste FILE] [--out FILE] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--subject",
                value: "NAME",
                required: true,
                unit: "object or group name",
                default: "none (required)",
                about: "Main subject to frame and evaluate.",
            },
            Arg {
                name: "--mood",
                value: "NAME",
                required: false,
                unit: "calm|threat|lonely|heroic|intimate|dramatic",
                default: "any",
                about: "Bias framing, lens, height, and light toward a mood.",
            },
            Arg {
                name: "--shot",
                value: "NAME",
                required: false,
                unit: "shot name",
                default: "first shot in scene",
                about: "Shot whose camera is explored.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "first frame of the shot",
                about: "Moment to evaluate.",
            },
            Arg {
                name: "--range",
                value: "A..B",
                required: false,
                unit: "two moments",
                default: "none (still view)",
                about: "Search moving-camera start and end wishes without dead moments between them.",
            },
            Arg {
                name: "--mode",
                value: "NAME",
                required: false,
                unit: "camera|arrange",
                default: "camera",
                about: "camera varies camera and light; arrange keeps the camera fixed and moves set objects.",
            },
            Arg {
                name: "--move",
                value: "NAMES",
                required: false,
                unit: "comma-separated object names",
                default: "all non-stage objects (in arrange mode)",
                about: "Objects allowed to move in --mode arrange.",
            },
            Arg {
                name: "--count",
                value: "N",
                required: false,
                unit: "count (1..20)",
                default: "12",
                about: "Number of distinct views on the sheet (9 to 12 recommended).",
            },
            Arg {
                name: "--seed",
                value: "N",
                required: false,
                unit: "integer seed",
                default: "42",
                about: "Deterministic seed (same seed produces the same sheet).",
            },
            Arg {
                name: "--light-search",
                value: "STATE",
                required: false,
                unit: "on|off",
                default: "on",
                about: "Also vary key/rim/sky direction and time of day so value masses change.",
            },
            Arg {
                name: "--skyline",
                value: "PTS",
                required: false,
                unit: "x0,y0,z0;x1,y1,z1;...",
                default: "none",
                about: "Optional 3D ridge polyline to check skyline framing.",
            },
            Arg {
                name: "--leading-line",
                value: "PTS",
                required: false,
                unit: "x0,y0,z0;x1,y1,z1;...",
                default: "none",
                about: "Optional 3D foreground path polyline converging toward focus.",
            },
            Arg {
                name: "--focus",
                value: "X,Y,Z",
                required: false,
                unit: "world metres",
                default: "none",
                about: "Optional 3D focal anchor point for wide terrain scenes.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "fast|raw|clay|draft",
                default: "fast (falls back to draft if needed)",
                about: "Render path for candidate previews.",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "count (>= 1)",
                default: "2 search / 4 sheet",
                about: "Override samples per pixel.",
            },
            Arg {
                name: "--taste",
                value: "FILE",
                required: false,
                unit: "path (.jsonl)",
                default: "compose_taste.jsonl beside project (outside git)",
                about: "Taste file used to order views while keeping 2 to 3 outsiders.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "out/compose_sheet.png",
                about: "Output sheet PNG (writes companion .compose.json beside it).",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom compose find --subject pillar --mood heroic --scene scene.json --out out/views.png",
            needs_gpu: true,
            expect: "Numbered sheet PNG, .compose.json session, and data.views with wishes, light preset, and outsider flags.",
        },
        errors: &[
            CLI_USAGE,
            NO_SCENE,
            UNKNOWN_NAME,
            ErrorDoc {
                code: "compose.no_candidates",
                failure: Failure::Refused,
                when: "No valid camera candidates could be solved or rendered.",
            },
        ],
        next: "Pick a tile number N from the sheet: rendom compose choose N --from SHEET --by NAME.",
        needs_gpu: true,
        run: Action::Json(|rest| run(0, rest, cmd_find)),
    },
    Command {
        path: &["compose", "choose"],
        topic: "composition",
        summary: "Apply view N from a compose sheet into the scene as editable wishes and record the choice.",
        usage: "rendom compose choose <N> --from FILE [--shot NAME] [--apply-light on|off] [--taste FILE] [--note TEXT] --by NAME [--base-rev N] [--expect-rev N] [--dry-run] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "<n>",
                value: "",
                required: true,
                unit: "1-based tile number",
                default: "none (required)",
                about: "Tile number shown in the top-left corner of the compose sheet.",
            },
            Arg {
                name: "--from",
                value: "FILE",
                required: true,
                unit: "path (.png or .compose.json)",
                default: "none (required)",
                about: "Compose sheet PNG or .compose.json session produced by compose find.",
            },
            Arg {
                name: "--shot",
                value: "NAME",
                required: false,
                unit: "shot name",
                default: "shot recorded in session",
                about: "Override which shot receives the camera wishes.",
            },
            Arg {
                name: "--apply-light",
                value: "STATE",
                required: false,
                unit: "on|off",
                default: "on",
                about: "Also apply the chosen view's lighting direction/colour if it differed from scene.",
            },
            Arg {
                name: "--taste",
                value: "FILE",
                required: false,
                unit: "path (.jsonl)",
                default: "compose_taste.jsonl beside project (outside git)",
                about: "Taste log file to append this choice to.",
            },
            Arg {
                name: "--note",
                value: "TEXT",
                required: false,
                unit: "short reason",
                default: "none",
                about: "Optional short note stored with the choice.",
            },
            BY,
            BASE_REV,
            EXPECT_REV,
            DRY_RUN,
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom compose choose 4 --from out/views.png --by anna --dry-run",
            needs_gpu: false,
            expect: "Applies tile 4 wishes (and light if varied) into scene.json and returns updated taste summary.",
        },
        errors: &[
            CLI_USAGE,
            NO_SCENE,
            UNKNOWN_NAME,
            ErrorDoc {
                code: "compose.no_session",
                failure: Failure::NotFound,
                when: "The .compose.json session file was not found beside --from.",
            },
        ],
        next: "Verify wishes with `rendom camera solve` and draw the chosen view with `rendom frame --at ...`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(1, rest, cmd_choose)),
    },
    Command {
        path: &["compose", "check"],
        topic: "composition",
        summary: "Measure composition rules on a frame, time range, cut, or PNG; no single total mark.",
        usage: "rendom compose check [--at T | --range A..B | --cuts] [--subject NAME] [--image FILE] [--subject-box X0,Y0,X1,Y1] [--horizon-y Y] [--skyline X,Y,Z;...] [--leading-line X,Y,Z;...] [--focus X,Y,Z] [--quality NAME] [--samples N] [--overlay FILE] [--scene FILE] [--time FILE]",
        args: &[
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (20f), seconds (1.5), or strike",
                default: "first frame of first shot",
                about: "Moment to check.",
            },
            Arg {
                name: "--range",
                value: "A..B",
                required: false,
                unit: "two moments",
                default: "none",
                about: "Check sampled frames across a time range and report warnings by frame.",
            },
            Arg {
                name: "--cuts",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Check eye trace, angle change, and shot-size change across every cut between shots.",
            },
            Arg {
                name: "--subject",
                value: "NAME",
                required: false,
                unit: "object or group name",
                default: "wished subject or first person",
                about: "Subject to evaluate focus, silhouette, tangents, headroom, and light against.",
            },
            Arg {
                name: "--image",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none (renders scene)",
                about: "Check a standalone PNG image on CPU without loading a scene or GPU.",
            },
            Arg {
                name: "--subject-box",
                value: "BOX",
                required: false,
                unit: "x0,y0,x1,y1 in 0..100 points",
                default: "auto salient region (with --image)",
                about: "Explicit subject screen box when checking a standalone PNG image.",
            },
            Arg {
                name: "--horizon-y",
                value: "Y",
                required: false,
                unit: "screen points (0..100)",
                default: "from camera (or omitted with --image)",
                about: "Explicit horizon height in points when checking a standalone PNG image.",
            },
            Arg {
                name: "--skyline",
                value: "PTS",
                required: false,
                unit: "x0,y0,z0;x1,y1,z1;...",
                default: "none",
                about: "Optional 3D skyline polyline.",
            },
            Arg {
                name: "--leading-line",
                value: "PTS",
                required: false,
                unit: "x0,y0,z0;x1,y1,z1;...",
                default: "none",
                about: "Optional 3D leading path polyline.",
            },
            Arg {
                name: "--focus",
                value: "X,Y,Z",
                required: false,
                unit: "world metres",
                default: "none",
                about: "Optional 3D focal point.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "fast|raw|clay|draft",
                default: "fast (falls back to draft if needed)",
                about: "Render path for checking.",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "count (>= 1)",
                default: "4",
                about: "Override samples per pixel.",
            },
            Arg {
                name: "--overlay",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none",
                about: "Write diagnostic overlay PNG (3 greys, focus, lines, masses, warnings).",
            },
            SCENE,
            TIME,
        ],
        example: Example {
            command: "rendom compose check --scene scene.json --at 0f --overlay out/compose_check.png",
            needs_gpu: true,
            expect: "Per-rule warnings and info with exact values, screen places, advice, and repair commands (no total mark).",
        },
        errors: &[CLI_USAGE, NO_SCENE, UNKNOWN_NAME],
        next: "Run a suggested repair command or search fresh views with `rendom compose find --subject NAME`.",
        needs_gpu: true,
        run: Action::Json(|rest| run(2, rest, cmd_check)),
    },
    Command {
        path: &["compose", "taste"],
        topic: "composition",
        summary: "Show the readable taste profile learned from past compose choose selections.",
        usage: "rendom compose taste [--taste FILE] [--scene FILE]",
        args: &[
            Arg {
                name: "--taste",
                value: "FILE",
                required: false,
                unit: "path (.jsonl)",
                default: "compose_taste.jsonl beside project (outside git)",
                about: "Taste file to inspect.",
            },
            SCENE,
        ],
        example: Example {
            command: "rendom compose taste --scene scene.json",
            needs_gpu: false,
            expect: "JSON with choice count, readable preference sentences, and per-axis pairwise counts.",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.taste_io",
                failure: Failure::Engine,
                when: "The taste file cannot be read.",
            },
        ],
        next: "Use this taste automatically in `rendom compose find --subject NAME`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(3, rest, cmd_taste)),
    },
    Command {
        path: &["compose", "from"],
        topic: "composition",
        summary: "Extract camera wishes, 3D skyline, focus, leading path, calm/detail zones, and light from a value painting.",
        usage: "rendom compose from <PICTURE> [--extent M] [--peak-height M] [--vfov DEG] [--overlay FILE] [--out FILE]",
        args: &[
            Arg {
                name: "<picture>",
                value: "",
                required: true,
                unit: "path (.png)",
                default: "none (required)",
                about: "Reference value painting or still image to translate into 3D composition wishes.",
            },
            Arg {
                name: "--extent",
                value: "M",
                required: false,
                unit: "metres",
                default: "4000",
                about: "Horizontal landscape scale in metres for unprojecting skyline and path.",
            },
            Arg {
                name: "--peak-height",
                value: "M",
                required: false,
                unit: "metres",
                default: "900",
                about: "Maximum ridge elevation in metres.",
            },
            Arg {
                name: "--vfov",
                value: "DEG",
                required: false,
                unit: "degrees",
                default: "34",
                about: "Vertical camera field of view in degrees.",
            },
            Arg {
                name: "--overlay",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none",
                about: "Optional diagnostic overlay showing extracted skyline, focus, leading path, and 3-grey masses.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: false,
                unit: "path (.json)",
                default: "none (stdout only)",
                about: "Optional JSON file path to save the extracted wishes, skyline, and light spec.",
            },
        ],
        example: Example {
            command: "rendom compose from painting.png --extent 4000 --peak-height 900 --overlay out/from_painting.png",
            needs_gpu: false,
            expect: "JSON with camera_wishes, camera_plain, skyline_world/skyline_flag, focus_flag, leading_line_flag, compose_masks, light_key, and light_sky.",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.no_image",
                failure: Failure::NotFound,
                when: "The input PNG picture could not be read.",
            },
        ],
        next: "Feed skyline_flag, focus_flag and leading_line_flag to `rendom model land`, or apply camera_wishes and light_key to a scene.",
        needs_gpu: false,
        run: Action::Json(|rest| run(4, rest, cmd_from)),
    },
    Command {
        path: &["compose", "picture", "init"],
        topic: "composition",
        summary: "Initialize a scene-from-a-picture plan: propose numbered regions on planes.png, infer camera and initial depths.",
        usage: "rendom compose picture init <PICTURE> --out DIR [--vfov DEG] [--pitch DEG] [--horizon-y PTS] [--eye-z M] [--ref-height M --ref-span PTS [--ref-depth M]] [--depth-map FILE] [--scale M] [--regions N]",
        args: &[
            Arg {
                name: "<picture>",
                value: "",
                required: true,
                unit: "path (.png)",
                default: "none (required)",
                about: "Reference picture (landscape, street, room, cave, or crowd) to turn into a 3D scene.",
            },
            Arg {
                name: "--out",
                value: "DIR",
                required: true,
                unit: "directory path",
                default: "none (required)",
                about: "Plan directory where plan.json and numbered planes.png are written.",
            },
            Arg {
                name: "--vfov",
                value: "DEG",
                required: false,
                unit: "degrees (12..110)",
                default: "inferred from --ref-height/--ref-span or 42",
                about: "Vertical camera field of view in degrees.",
            },
            Arg {
                name: "--pitch",
                value: "DEG",
                required: false,
                unit: "degrees (-65..65)",
                default: "inferred from horizon_y",
                about: "Camera pitch angle in degrees.",
            },
            Arg {
                name: "--horizon-y",
                value: "PTS",
                required: false,
                unit: "screen points (0..100)",
                default: "estimated from sky/ground boundary",
                about: "Horizon line height on the picture (0 top, 100 bottom).",
            },
            Arg {
                name: "--eye-z",
                value: "M",
                required: false,
                unit: "metres",
                default: "1.7 (1.6 for small interior scale)",
                about: "Camera eye height above ground in metres for ground-contact depth estimates.",
            },
            Arg {
                name: "--ref-height",
                value: "M",
                required: false,
                unit: "metres",
                default: "none",
                about: "Known height of one recognizable object (e.g. 1.7 person, 2.0 door) to infer camera FOV.",
            },
            Arg {
                name: "--ref-span",
                value: "PTS",
                required: false,
                unit: "screen points (1..100)",
                default: "none",
                about: "Vertical height of that known object on the picture in 0..100 points.",
            },
            Arg {
                name: "--ref-depth",
                value: "M",
                required: false,
                unit: "metres",
                default: "25% of --scale",
                about: "Approximate distance to the known-height reference object.",
            },
            Arg {
                name: "--depth-map",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none",
                about: "Optional grayscale depth map PNG from an outside tool to seed per-plane depth guesses.",
            },
            Arg {
                name: "--scale",
                value: "M",
                required: false,
                unit: "metres",
                default: "100",
                about: "Overall scene depth scale (e.g. 12 room, 60 street, 300 landscape).",
            },
            Arg {
                name: "--regions",
                value: "N",
                required: false,
                unit: "count (5..12)",
                default: "9",
                about: "Number of proposed numbered regions drawn on planes.png.",
            },
        ],
        example: Example {
            command: "rendom compose picture init painting.png --out out/pic_plan --scale 100",
            needs_gpu: false,
            expect: "Writes plan.json and numbered planes.png at gate 0:planes with camera/depth guesses and runnable next_cmd.",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.picture_missing",
                failure: Failure::NotFound,
                when: "The input picture PNG does not exist or cannot be read.",
            },
        ],
        next: "Inspect planes.png, fix any plane with `compose picture plane DIR --name NAME --regions ...`, then unlock gate 1 with `--confirm`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(5, rest, cmd_picture_init)),
    },
    Command {
        path: &["compose", "picture", "plane"],
        topic: "composition",
        summary: "Name, merge numbered regions, draw polygons, set depth order, or confirm planes to unlock gate 1:clay.",
        usage: "rendom compose picture plane <DIR> [--name NAME] [--regions 4,7] [--add X0,Y0;X1,Y1;...] [--behind OTHER] [--kind broad|thin] [--depth M] [--ref-height M] [--remove NAME] [--confirm]",
        args: &[
            Arg {
                name: "<dir>",
                value: "",
                required: true,
                unit: "plan directory",
                default: "none (required)",
                about: "Plan directory created by `rendom compose picture init`.",
            },
            Arg {
                name: "--name",
                value: "NAME",
                required: false,
                unit: "plane name",
                default: "none",
                about: "Plane to create or update (e.g. near, main, arch, facade, sky).",
            },
            Arg {
                name: "--regions",
                value: "IDS",
                required: false,
                unit: "comma-separated region numbers from planes.png",
                default: "none",
                about: "Merge these numbered regions from planes.png into the plane mask.",
            },
            Arg {
                name: "--add",
                value: "POLY",
                required: false,
                unit: "x0,y0;x1,y1;x2,y2;... in 0..100 points",
                default: "none",
                about: "Add a manual polygon (in 0..100 screen points) to the plane mask.",
            },
            Arg {
                name: "--behind",
                value: "OTHER",
                required: false,
                unit: "existing plane name",
                default: "none",
                about: "Order this plane strictly behind OTHER and update its depth guess.",
            },
            Arg {
                name: "--kind",
                value: "KIND",
                required: false,
                unit: "broad|thin",
                default: "auto (thin for slender trees/poles, broad otherwise)",
                about: "broad checks IoU; thin checks symmetric outline distance in screen points.",
            },
            Arg {
                name: "--depth",
                value: "M",
                required: false,
                unit: "metres",
                default: "auto-estimated with reason",
                about: "Explicit depth in metres for this plane.",
            },
            Arg {
                name: "--ref-height",
                value: "M",
                required: false,
                unit: "metres",
                default: "none",
                about: "Estimate this plane's depth from a known real height (e.g. 1.7 person, 2.0 door).",
            },
            Arg {
                name: "--remove",
                value: "NAME",
                required: false,
                unit: "plane name",
                default: "none",
                about: "Remove an unneeded proposed plane.",
            },
            Arg {
                name: "--confirm",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Confirm planes have been visually inspected and unlock gate 1:clay.",
            },
        ],
        example: Example {
            command: "rendom compose picture plane out/pic_plan --name main --regions 3,5 --behind near --confirm",
            needs_gpu: false,
            expect: "Updates plan.json and planes.png, unlocks gate 1:clay, and prints runnable next_cmd.",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.no_plan",
                failure: Failure::NotFound,
                when: "plan.json does not exist in DIR.",
            },
        ],
        next: "Project each solid plane into 3D with `rendom compose picture project DIR --plane NAME --out FILE.json`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(6, rest, cmd_picture_plane)),
    },
    Command {
        path: &["compose", "picture", "project"],
        topic: "composition",
        summary: "Inverse-project a traced plane contour to world 3D polylines, bounds, and ready-to-paste build flags.",
        usage: "rendom compose picture project <DIR> --plane NAME [--depth M] --out FILE.json",
        args: &[
            Arg {
                name: "<dir>",
                value: "",
                required: true,
                unit: "plan directory",
                default: "none (required)",
                about: "Plan directory containing plan.json.",
            },
            Arg {
                name: "--plane",
                value: "NAME",
                required: true,
                unit: "plane name",
                default: "none (required)",
                about: "Name of the traced plane to project into 3D world space.",
            },
            Arg {
                name: "--depth",
                value: "M",
                required: false,
                unit: "metres",
                default: "plane's estimated depth_m from plan.json",
                about: "Optional depth override in metres.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: true,
                unit: "path (.json)",
                default: "none (required)",
                about: "Output JSON path for world skyline polyline, base polyline, bounds, and ready flags.",
            },
        ],
        example: Example {
            command: "rendom compose picture project out/pic_plan --plane main --out out/pic_plan/main.json",
            needs_gpu: false,
            expect: "Writes 3D skyline_world, bounds_world, and ready_flags (--skyline, --focus, scene add).",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.no_plan",
                failure: Failure::NotFound,
                when: "plan.json does not exist in DIR.",
            },
            ErrorDoc {
                code: "compose.unknown_plane",
                failure: Failure::NotFound,
                when: "Named plane does not exist in plan.json.",
            },
        ],
        next: "Build solid clay masses from the projected bounds/polylines, then run `rendom compose picture check DIR --scene scene.json`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(7, rest, cmd_picture_project)),
    },
    Command {
        path: &["compose", "picture", "check"],
        topic: "composition",
        summary: "Run the active picture gate (1:clay silhouette IoU/outline, 2:four_views 3D mass, 3:detail, 4:final).",
        usage: "rendom compose picture check <DIR> [--scene FILE] [--image FILE [--side-image FILE] [--reverse-image FILE]] [--shot NAME] [--at T] [--quality NAME] [--samples N] [--anyway REASON] [--time FILE]",
        args: &[
            Arg {
                name: "<dir>",
                value: "",
                required: true,
                unit: "plan directory",
                default: "none (required)",
                about: "Plan directory containing plan.json.",
            },
            Arg {
                name: "--scene",
                value: "FILE",
                required: false,
                unit: "path (.json)",
                default: "none (required unless --image is passed)",
                about: "Scene JSON to render and check against the active gate.",
            },
            Arg {
                name: "--image",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none (GPU renders --scene)",
                about: "Optional offline rendered PNG to evaluate on CPU without GPU.",
            },
            Arg {
                name: "--side-image",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none",
                about: "Optional offline side-view PNG when checking gate 2:four_views on CPU.",
            },
            Arg {
                name: "--reverse-image",
                value: "FILE",
                required: false,
                unit: "path (.png)",
                default: "none",
                about: "Optional offline reverse-view PNG when checking gate 2:four_views on CPU.",
            },
            Arg {
                name: "--shot",
                value: "NAME",
                required: false,
                unit: "shot name",
                default: "first shot",
                about: "Shot to evaluate.",
            },
            Arg {
                name: "--at",
                value: "T",
                required: false,
                unit: "frame (0f), seconds, or strike",
                default: "first frame of shot",
                about: "Moment to evaluate.",
            },
            Arg {
                name: "--quality",
                value: "NAME",
                required: false,
                unit: "fast|clay|raw|draft",
                default: "fast",
                about: "Render quality path.",
            },
            Arg {
                name: "--samples",
                value: "N",
                required: false,
                unit: "count (>= 1)",
                default: "2",
                about: "Samples per pixel.",
            },
            Arg {
                name: "--anyway",
                value: "REASON",
                required: false,
                unit: "non-empty text",
                default: "none",
                about: "Explicit expert override for a locked/failing gate; recorded permanently in plan.json.",
            },
            TIME,
        ],
        example: Example {
            command: "rendom compose picture check out/pic_plan --scene scene.json",
            needs_gpu: true,
            expect: "Returns verdict pass|not_yet, per-plane IoU or outline distance, plain-English faults, overlay.png or 4views.png, and runnable next_cmd.",
        },
        errors: &[CLI_USAGE, NO_SCENE],
        next: "Run the exact printed next_cmd until every gate passes.",
        needs_gpu: true,
        run: Action::Json(|rest| run(8, rest, cmd_picture_check)),
    },
    Command {
        path: &["compose", "picture", "status"],
        topic: "composition",
        summary: "Show the current scene-from-a-picture gate, missing items, and exact next command to type.",
        usage: "rendom compose picture status <DIR>",
        args: &[Arg {
            name: "<dir>",
            value: "",
            required: true,
            unit: "plan directory",
            default: "none (required)",
            about: "Plan directory containing plan.json.",
        }],
        example: Example {
            command: "rendom compose picture status out/pic_plan",
            needs_gpu: false,
            expect: "Prints current gate, planes with depth reasons, overrides, and one verbatim runnable next_cmd.",
        },
        errors: &[
            CLI_USAGE,
            ErrorDoc {
                code: "compose.no_plan",
                failure: Failure::NotFound,
                when: "plan.json does not exist in DIR.",
            },
        ],
        next: "Run the printed data.next_cmd.",
        needs_gpu: false,
        run: Action::Json(|rest| run(9, rest, cmd_picture_status)),
    },
];

fn run(index: usize, rest: &[String], work: fn(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn parse_polyline3(raw: Option<&str>, flag: &str, words: &Words) -> Result<Vec<[f32; 3]>, Error> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let mut pts = Vec::new();
    for item in raw.split(';').filter(|s| !s.trim().is_empty()) {
        let nums: Vec<f32> = item
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| words.wrong(format!("{flag}: expected x,y,z;... got \"{item}\"")))?;
        if nums.len() != 3 || !nums.iter().all(|v| v.is_finite()) {
            return Err(words.wrong(format!("{flag}: each point needs 3 finite numbers, got \"{item}\"")));
        }
        pts.push([nums[0], nums[1], nums[2]]);
    }
    Ok(pts)
}

fn parse_point3(raw: Option<&str>, flag: &str, words: &Words) -> Result<Option<[f64; 3]>, Error> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let nums: Vec<f64> = raw
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("{flag}: expected X,Y,Z got \"{raw}\"")))?;
    if nums.len() != 3 || !nums.iter().all(|v| v.is_finite()) {
        return Err(words.wrong(format!("{flag}: expected 3 finite numbers, got \"{raw}\"")));
    }
    Ok(Some([nums[0], nums[1], nums[2]]))
}

fn parse_on_off(raw: Option<&str>, default: bool, flag: &str, words: &Words) -> Result<bool, Error> {
    match raw {
        None => Ok(default),
        Some("on" | "true" | "1" | "yes") => Ok(true),
        Some("off" | "false" | "0" | "no") => Ok(false),
        Some(other) => Err(words.wrong(format!("{flag} must be on or off, got \"{other}\""))),
    }
}

fn first_frame_of_shot(scene: &rendom_scene::Scene, time: &FilmTime, shot_name: &str) -> Result<u32, Error> {
    let shot = scene
        .shots
        .iter()
        .find(|s| s.name.as_str() == shot_name)
        .or_else(|| scene.shots.first())
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "scene.no_shots",
                "scene has no shots",
                "add at least one shot to the scene",
            )
        })?;
    let tick = shot.from.resolve(&time.strikes)?;
    let frame = time.rate.tick_to_frame(tick).max(0) as u32;
    Ok(frame)
}

fn cmd_find(words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let subject = words
        .get("--subject")
        .ok_or_else(|| words.wrong("--subject NAME is required"))?;
    let mood = Mood::parse(words.get("--mood").unwrap_or("any"))?;
    let light_search = parse_on_off(words.get("--light-search"), true, "--light-search", words)?;
    let count: usize = words.number("--count")?.unwrap_or(12);
    if !(1..=20).contains(&count) {
        return Err(words.wrong("--count must be between 1 and 20"));
    }
    let seed: u64 = words.number("--seed")?.unwrap_or(42);
    let samples: Option<u32> = words.number("--samples")?;
    let mode_word = words.get("--mode").unwrap_or("camera");
    let mut mode = match mode_word {
        "camera" => SearchMode::Camera,
        "arrange" => SearchMode::Arrange,
        other => return Err(words.wrong(format!("--mode must be camera or arrange, got \"{other}\""))),
    };

    let scene_path = words.scene();
    let strikes = words.strikes()?;
    let laid = Laid::read(&scene_path, &strikes)?;
    let time = film_time(
        &scene_path,
        words.get("--time").map(Path::new),
        words.usage,
        &laid.solved.scene,
    )?;

    let shot_name = match words.get("--shot") {
        Some(s) => s.to_owned(),
        None => laid
            .solved
            .scene
            .shots
            .first()
            .map(|s| s.name.to_string())
            .ok_or_else(|| words.wrong("scene has no shots"))?,
    };

    let (frame, end_frame) = if let Some(range_str) = words.get("--range") {
        let (a, b) = parse_range(range_str, &time, words.usage)?;
        if mode == SearchMode::Camera {
            mode = SearchMode::Move;
        }
        (a, Some(b.saturating_sub(1).max(a)))
    } else if let Some(at_str) = words.get("--at") {
        (resolve_frame(at_str, &time)?, None)
    } else {
        (first_frame_of_shot(&laid.solved.scene, &time, &shot_name)?, None)
    };

    let move_objects: Vec<String> = words
        .get("--move")
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|w| !w.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let skyline_world = parse_polyline3(words.get("--skyline"), "--skyline", words)?;
    let leading_world = parse_polyline3(words.get("--leading-line"), "--leading-line", words)?;
    let focus_world = parse_point3(words.get("--focus"), "--focus", words)?;

    let taste_path = words
        .get("--taste")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_taste_path(&scene_path));
    let choices = load_choices(&taste_path).unwrap_or_default();
    let taste = TasteProfile::from_entries(&choices);

    let out_png = words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/compose_sheet.png"));

    let req = FindRequest {
        scene_path: &scene_path,
        laid: &laid,
        time: &time,
        shot_name: &shot_name,
        subject,
        frame,
        end_frame,
        mood,
        mode,
        count,
        seed,
        light_search,
        quality_override: words.get("--quality"),
        samples_override: samples,
        move_objects,
        skyline_world,
        leading_world,
        focus_world,
        taste: &taste,
        out_png: &out_png,
    };

    let (_session, data) = run_find(&req)?;
    let next = vec![format!(
        "rendom compose choose 1 --from {} --by NAME",
        shown(&out_png)
    )];
    Ok((data, next))
}

fn cmd_choose(words: &Words) -> Answer {
    let [num_str] = words.exactly::<1>("tile number N")?;
    let chosen_n: usize = num_str
        .parse()
        .ok()
        .ok_or_else(|| words.wrong(format!("tile number must be a non-negative integer, got \"{num_str}\"")))?;
    let from = words
        .get("--from")
        .ok_or_else(|| words.wrong("--from FILE is required"))?;
    let apply_light = parse_on_off(words.get("--apply-light"), true, "--apply-light", words)?;
    let session_path = session_path_for(Path::new(from));
    let raw = std::fs::read_to_string(&session_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "compose.no_session",
            format!("cannot read session {}: {e}", shown(&session_path)),
            "run `rendom compose find --subject NAME` first and pass its sheet PNG or .compose.json",
        )
    })?;
    let session: ComposeSession = serde_json::from_str(&raw).map_err(|e| {
        Error::new(
            Failure::Refused,
            "compose.bad_session",
            format!("invalid compose session {}: {e}", shown(&session_path)),
            "regenerate the sheet with `rendom compose find`",
        )
    })?;
    let Some(cand) = session.candidates.iter().find(|c| c.number == chosen_n) else {
        return Err(words.wrong(format!(
            "tile {chosen_n} is out of range (sheet has 1..={})",
            session.candidates.len()
        )));
    };

    let scene_path = words.scene();
    let strikes = words.strikes()?;
    let store = words.store(scene_path.clone())?;
    let (rev, written) = store.load().map_err(of_store)?;
    let options = words.options()?;
    if let Some(wanted) = options.expect_rev.filter(|w| *w != rev) {
        return Err(Error::new(
            Failure::Conflict,
            "scene.rev_conflict",
            format!("scene is at revision {rev}, not {wanted}"),
            "rendom scene show",
        ));
    }

    let shot_name = words.get("--shot").unwrap_or(&session.shot);
    let mut ops: Vec<SceneOp> = Vec::new();
    let mut wrote_wishes = false;

    // Only write `camera.want` wishes if doing so does not activate legacy `place.*`/`size.*`
    // failures on unrelated baked objects (which would block `rendom frame`).
    let wishes_compatible = |w: &search::SavedWishes| -> bool {
        let mut trial = written.clone();
        if let Some(shots) = trial.get_mut("shots").and_then(Value::as_array_mut)
            && let Some(sh) = shots.iter_mut().find(|s| s["name"].as_str() == Some(shot_name))
        {
            sh["camera"] = json!({
                "eye_z": w.eye_z,
                "vfov": w.vfov,
                "round": w.round,
                "focus": cand.camera.focus,
                "want": {
                    w.subject.as_str(): { "height": w.height, "x": w.x },
                    "horizon_y": w.horizon_y,
                }
            });
        }
        Laid::of(&trial, &scene_path, &strikes)
            .map(|l| {
                l.check()
                    .errors
                    .iter()
                    .all(|e| !e.code.starts_with("place.") && !e.code.starts_with("size."))
            })
            .unwrap_or(true)
    };

    match cand.mode {
        SearchMode::Arrange => {
            for p in &cand.placements {
                ops.push(SceneOp::Set {
                    path: format!("{}.at", p.name),
                    value: json!(p.at),
                });
                ops.push(SceneOp::Set {
                    path: format!("{}.yaw", p.name),
                    value: json!(p.yaw),
                });
            }
        }
        SearchMode::Camera => {
            let cam_val = if let Some(w) = cand.wishes.as_ref().filter(|w| wishes_compatible(w)) {
                wrote_wishes = true;
                json!({
                    "eye_z": w.eye_z,
                    "vfov": w.vfov,
                    "round": w.round,
                    "focus": cand.camera.focus,
                    "want": {
                        w.subject.as_str(): { "height": w.height, "x": w.x },
                        "horizon_y": w.horizon_y,
                    }
                })
            } else {
                let shot_obj = written["shots"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|s| s["name"].as_str() == Some(shot_name)));
                let was_array = shot_obj.is_some_and(|s| s["camera"].is_array());
                if was_array {
                    let from_v = shot_obj
                        .and_then(|s| s.get("from").cloned())
                        .unwrap_or_else(|| json!(0));
                    json!([{
                        "at": from_v,
                        "ease": "line",
                        "pos": cand.camera.pos,
                        "target": cand.camera.target,
                        "vfov": cand.camera.vfov,
                        "focus": cand.camera.focus,
                        "aperture": cand.camera.aperture,
                        "shift": cand.camera.shift,
                    }])
                } else {
                    json!({
                        "pos": cand.camera.pos,
                        "target": cand.camera.target,
                        "vfov": cand.camera.vfov,
                        "focus": cand.camera.focus,
                        "aperture": cand.camera.aperture,
                        "shift": cand.camera.shift,
                    })
                }
            };
            ops.push(SceneOp::Set {
                path: format!("{shot_name}.camera"),
                value: cam_val,
            });
        }
        SearchMode::Move => {
            let shot_obj = written["shots"]
                .as_array()
                .and_then(|arr| arr.iter().find(|s| s["name"].as_str() == Some(shot_name)));
            let from_v = shot_obj.and_then(|s| s.get("from").cloned()).unwrap_or_else(|| json!(0));
            let to_v = shot_obj.and_then(|s| s.get("to").cloned()).unwrap_or_else(|| json!(2));
            let allow_w = cand.wishes.as_ref().is_some_and(wishes_compatible);
            wrote_wishes = allow_w;
            let key0 = if allow_w
                && let Some(w) = &cand.wishes
            {
                json!({
                    "at": from_v, "ease": "smooth",
                    "eye_z": w.eye_z, "vfov": w.vfov, "round": w.round,
                    "want": { w.subject.as_str(): { "height": w.height, "x": w.x }, "horizon_y": w.horizon_y }
                })
            } else {
                json!({
                    "at": from_v, "ease": "smooth",
                    "pos": cand.camera.pos, "target": cand.camera.target, "vfov": cand.camera.vfov
                })
            };
            let end_cam = cand.end_camera.unwrap_or(cand.camera);
            let key1 = if allow_w
                && let Some(w) = &cand.end_wishes
            {
                json!({
                    "at": to_v, "ease": "smooth",
                    "eye_z": w.eye_z, "vfov": w.vfov, "round": w.round,
                    "want": { w.subject.as_str(): { "height": w.height, "x": w.x }, "horizon_y": w.horizon_y }
                })
            } else {
                json!({
                    "at": to_v, "ease": "smooth",
                    "pos": end_cam.pos, "target": end_cam.target, "vfov": end_cam.vfov
                })
            };
            ops.push(SceneOp::Set {
                path: format!("{shot_name}.camera"),
                value: json!([key0, key1]),
            });
        }
    }

    // Apply lighting preset if chosen view changed light and --apply-light is on
    if apply_light && cand.light.name != "scene"
        && let Some(looks) = written["looks"].as_object()
    {
        for (lname, lval) in looks {
            match lval["kind"].as_str() {
                Some("light.key") => {
                    ops.push(SceneOp::Set {
                        path: format!("looks.{lname}.values.direction"),
                        value: json!(cand.light.direction),
                    });
                    ops.push(SceneOp::Set {
                        path: format!("looks.{lname}.values.colour"),
                        value: json!(cand.light.colour),
                    });
                    let cur_s = lval["values"]["strength"]
                        .as_f64()
                        .or_else(|| lval["values"]["strength"].as_array().and_then(|a| a.first()).and_then(Value::as_f64))
                        .unwrap_or(2.0);
                    ops.push(SceneOp::Set {
                        path: format!("looks.{lname}.values.strength"),
                        value: json!(((cur_s * f64::from(cand.light.strength_scale)) * 100.0).round() / 100.0),
                    });
                }
                Some("light.sky") => {
                    let sky_bright = ["low", "high"]
                        .iter()
                        .filter_map(|k| lval["values"][*k].as_array())
                        .flatten()
                        .filter_map(Value::as_f64)
                        .fold(0.0f64, f64::max);
                    if sky_bright > 0.02
                        && let Some((low, high, glow)) = cand.light.sky_tint
                    {
                        ops.push(SceneOp::Set {
                            path: format!("looks.{lname}.values.low"),
                            value: json!(low),
                        });
                        ops.push(SceneOp::Set {
                            path: format!("looks.{lname}.values.high"),
                            value: json!(high),
                        });
                        ops.push(SceneOp::Set {
                            path: format!("looks.{lname}.values.glow"),
                            value: json!(glow),
                        });
                        ops.push(SceneOp::Set {
                            path: format!("looks.{lname}.values.glow_way"),
                            value: json!(cand.light.direction),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let dry_run = words.has("--dry-run");
    let op = logged("compose choose", words);
    let (new_rev, noop) = checked_or_idle(&store, &scene_path, &strikes, &ops, &op, &options)?;
    let new_rev = if dry_run { rev } else { new_rev };

    // Record choice in taste file (never in repo by default, skipped on --dry-run and when the
    // view was chosen already: the same words said twice are one choice)
    let taste_path = words
        .get("--taste")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_taste_path(&scene_path));
    if !dry_run && !noop {
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let alternatives = session
            .candidates
            .iter()
            .filter(|c| c.number != chosen_n)
            .map(|c| c.features.clone())
            .collect();
        let entry = ChoiceEntry {
            timestamp_s: now_s,
            scene: shown(&scene_path),
            subject: session.subject.clone(),
            mood: Some(session.mood.clone()),
            chosen_index: chosen_n,
            chosen: cand.features.clone(),
            alternatives,
            note: words.get("--note").map(str::to_owned),
        };
        append_choice(&taste_path, &entry)?;
    }

    let entries = load_choices(&taste_path).unwrap_or_default();
    let profile = TasteProfile::from_entries(&entries);

    let data = json!({
        "dry_run": dry_run,
        "noop": noop,
        "rev": new_rev,
        "chosen": chosen_n,
        "shot": shot_name,
        "wishes": cand.wishes,
        "wrote_wishes": wrote_wishes,
        "light": cand.light.name,
        "outsider": cand.is_outsider,
        "taste": profile.to_json(&taste_path),
    });
    let next = if dry_run {
        vec![words.again("compose choose", "--dry-run")]
    } else {
        vec![
            format!("rendom camera solve {shot_name}"),
            format!("rendom frame --at {}f", session.frame),
        ]
    };
    Ok((data, next))
}

fn cmd_check(words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let overlay_out = words.get("--overlay").map(PathBuf::from);

    // Mode A: standalone PNG image (CPU-only, no scene/GPU)
    if let Some(img_path) = words.get("--image") {
        let path = Path::new(img_path);
        let img = read_png(path).map_err(of_output)?;
        let (w, h, rgb8) = image_to_srgb_rgb8_bytes(&img)?;
        let rgb: Vec<f32> = rgb8.iter().map(|&b| f32::from(b) / 255.0).collect();
        let explicit_box: Option<[f64; 4]> = match words.get("--subject-box") {
            None => None,
            Some(raw) => {
                let nums: Vec<f64> = raw
                    .split(',')
                    .map(|p| p.trim().parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| words.wrong(format!("--subject-box expected x0,y0,x1,y1 got \"{raw}\"")))?;
                if nums.len() != 4 || !nums.iter().all(|v| v.is_finite()) {
                    return Err(words.wrong(format!("--subject-box needs 4 finite numbers, got \"{raw}\"")));
                }
                Some([nums[0], nums[1], nums[2], nums[3]])
            }
        };
        let explicit_hz: Option<f64> = words.number("--horizon-y")?;
        // Build synthetic subject mask when --subject-box is given so focus_light, headroom,
        // edge_kiss, and horizon_tangent evaluate the exact target region!
        let (ids, subject_ids) = if let Some(b) = explicit_box {
            let mut id_buf = vec![0u32; (w * h * 2) as usize];
            let x0 = ((b[0] / 100.0 * f64::from(w)).floor().max(0.0) as u32).min(w);
            let y0 = ((b[1] / 100.0 * f64::from(h)).floor().max(0.0) as u32).min(h);
            let x1 = ((b[2] / 100.0 * f64::from(w)).ceil().max(0.0) as u32).min(w);
            let y1 = ((b[3] / 100.0 * f64::from(h)).ceil().max(0.0) as u32).min(h);
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * w + x) as usize * 2;
                    id_buf[i] = 1;
                }
            }
            (Some(id_buf), BTreeSet::from([1u32]))
        } else {
            (None, BTreeSet::new())
        };
        let input = AnalyzeInput {
            width: w,
            height: h,
            rgb: rgb.clone(),
            ids,
            depth: None,
            id_to_name: BTreeMap::from([(1u32, words.get("--subject").unwrap_or("subject").to_owned())]),
            subject_ids,
            subject_name: words.get("--subject").map(str::to_owned),
            subject_world_boxes: Vec::new(),
            subject_facing_x: None,
            subject_is_person: explicit_box.is_some(),
            person_ids: BTreeSet::new(),
            stage_ids: BTreeSet::new(),
            camera: None,
            horizon_y: explicit_hz,
            wish_ctx: None,
            skyline_screen: Vec::new(),
            leading_line_screen: Vec::new(),
            focus_point: None,
            thresholds: Thresholds::default(),
        };
        let report = analyze_frame(&input);
        if let Some(ov_path) = &overlay_out {
            let ov_img = render_diagnostic_overlay(&rgb, w, h, &report)?;
            if let Some(p) = ov_path.parent() && !p.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(p);
            }
            write_sheet_png(&ov_img, ov_path)?;
        }
        let mut data = report.to_json();
        data["image"] = json!(shown(path));
        if let Some(ov_path) = overlay_out {
            data["overlay"] = json!(shown(&ov_path));
        }
        return Ok((data, Vec::new()));
    }

    let scene_path = words.scene();
    let folder = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let strikes = words.strikes()?;
    let laid = Laid::read(&scene_path, &strikes)?;
    let scene = &laid.solved.scene;
    let time = film_time(&scene_path, words.get("--time").map(Path::new), words.usage, scene)?;

    // Choose subject: explicit --subject, else first wished subject, else first person, else first non-stage
    let subject_name: Option<String> = words
        .get("--subject")
        .map(str::to_owned)
        .or_else(|| laid.solved.wanted_subjects.first().map(|n| n.to_string()))
        .or_else(|| scene.objects.iter().find(|o| o.class == "person").map(|o| laid.owner(o.name.as_str()).to_owned()))
        .or_else(|| scene.objects.iter().find(|o| o.class != "stage").map(|o| laid.owner(o.name.as_str()).to_owned()));

    let subject_ids: BTreeSet<u32> = subject_name
        .as_deref()
        .map(|sub| {
            scene
                .objects
                .iter()
                .filter(|o| {
                    o.name.as_str() == sub
                        || laid.owner(o.name.as_str()) == sub
                        || laid
                            .solved
                            .group_members
                            .get(&Name::new(sub).unwrap_or_else(|_| o.name.clone()))
                            .is_some_and(|m| m.contains(&o.name))
                })
                .map(|o| o.id().0)
                .collect()
        })
        .unwrap_or_default();
    let person_ids: BTreeSet<u32> = scene
        .objects
        .iter()
        .filter(|o| o.class == "person")
        .map(|o| o.id().0)
        .collect();
    let stage_ids: BTreeSet<u32> = scene
        .objects
        .iter()
        .filter(|o| o.class == "stage" || matches!(o.build, rendom_scene::Build::Plane))
        .map(|o| o.id().0)
        .collect();
    let subject_is_person = subject_ids.iter().any(|id| person_ids.contains(id));
    let subject_boxes = subject_name
        .as_deref()
        .map(|s| laid.boxes(s))
        .unwrap_or_default();
    let id_to_name = id_names_for_scene(scene, Some(&laid));
    let key_light_name = scene
        .looks
        .iter()
        .find(|(_, l)| l.kind.as_str() == "light.key")
        .map(|(n, _)| n.to_string());

    let skyline_world = parse_polyline3(words.get("--skyline"), "--skyline", words)?;
    let leading_world = parse_polyline3(words.get("--leading-line"), "--leading-line", words)?;
    let focus_world = parse_point3(words.get("--focus"), "--focus", words)?;

    let check_way = Quality::named(words.get("--quality").unwrap_or("fast"))?.way;
    let quality = Quality {
        size: exact_aspect_size(scene.frame, 640),
        samples: words.number("--samples")?.unwrap_or(4),
        half_size: BTreeSet::new(),
        denoise: false,
        file: FileFormat::Png16Small,
        way: check_way,
    };

    let gpu = Device::new(DeviceOptions::default()).map_err(rendom_render::error::of_card)?;
    let mut cache = Cache::new();

    let eval_at = |frame_i: u32, cache_ref: &mut Cache| -> Result<(rendom_core::Camera, Vec<f32>, u32, u32, metrics::FrameReport), Error> {
        let tick = time.rate.frame_to_tick(i64::from(frame_i));
        let state = state_at(scene, &time.strikes, tick)?;
        let drawn = render_one_cached(&gpu, cache_ref, scene, &time, folder, &quality, frame_i)?;
        let (w, h, rgb, ids, depth) = extract_drawn_buffers(&drawn)?;
        let asp = w as f32 / h.max(1) as f32;

        // Compute facing / motion direction in screen X
        let facing_x = subject_name.as_deref().and_then(|sub| {
            let obj = scene.objects.iter().find(|o| o.name.as_str() == sub || laid.owner(o.name.as_str()) == sub)?;
            let [right, _, _] = state.camera.axes();
            // Check motion over +4 frames first; otherwise use object's front (-Y rotated by yaw)
            let next_tick = time.rate.frame_to_tick(i64::from(frame_i) + 4);
            let dir_world = if let (Ok(s0), Ok(s1)) = (
                state.object(obj.name.as_str()).ok_or(()).and_then(|o| o.space().map_err(|_| ())),
                state_at(scene, &time.strikes, next_tick)
                    .map_err(|_| ())
                    .and_then(|st| st.object(obj.name.as_str()).ok_or(()).and_then(|o| o.space().map_err(|_| ()))),
            ) {
                let dx = s1.middle[0] - s0.middle[0];
                let dy = s1.middle[1] - s0.middle[1];
                if dx.hypot(dy) > 0.02 {
                    [dx, dy]
                } else {
                    let yr = obj.yaw.to_radians();
                    [yr.sin(), -yr.cos()]
                }
            } else {
                let yr = obj.yaw.to_radians();
                [yr.sin(), -yr.cos()]
            };
            let len = dir_world[0].hypot(dir_world[1]);
            if len < 1e-4 {
                return None;
            }
            Some(f64::from((dir_world[0] * right[0] + dir_world[1] * right[1]) / len))
        });

        // Build WishContext for exact repair commands
        let shot_written = laid.written["shots"]
            .as_array()
            .and_then(|arr| arr.iter().find(|s| s["name"].as_str() == Some(state.shot.as_str())));
        let uses_wishes = shot_written
            .map(|s| s["camera"].get("want").is_some())
            .unwrap_or(false);
        let wish_ctx = Some(WishContext {
            shot: state.shot.to_string(),
            key_suffix: String::new(),
            uses_wishes,
            subject_wish_name: subject_name.clone(),
            key_light_name: key_light_name.clone(),
        });

        let focus_pt = focus_world.and_then(|fp| {
            let ([sx, sy], _) = state.camera.screen([fp[0] as f32, fp[1] as f32, fp[2] as f32], asp)?;
            Some([f64::from(sx) * 100.0, f64::from(sy) * 100.0])
        });

        let input = AnalyzeInput {
            width: w,
            height: h,
            rgb: rgb.clone(),
            ids,
            depth,
            id_to_name: id_to_name.clone(),
            subject_ids: subject_ids.clone(),
            subject_name: subject_name.clone(),
            subject_world_boxes: subject_boxes.clone(),
            subject_facing_x: facing_x,
            subject_is_person,
            person_ids: person_ids.clone(),
            stage_ids: stage_ids.clone(),
            camera: Some(state.camera),
            horizon_y: None,
            wish_ctx,
            skyline_screen: project_polyline(&skyline_world, &state.camera, asp),
            leading_line_screen: project_polyline(&leading_world, &state.camera, asp),
            focus_point: focus_pt,
            thresholds: Thresholds::default(),
        };
        let report = analyze_frame(&input);
        Ok((state.camera, rgb, w, h, report))
    };

    // Mode B: cut continuity across shots
    if words.has("--cuts") {
        let mut cuts_json = Vec::new();
        for pair in scene.shots.windows(2) {
            let out_tick = pair[0].to.resolve(&time.strikes)?;
            let out_f = (time.rate.tick_to_frame(out_tick) - 1).max(0) as u32;
            let in_tick = pair[1].from.resolve(&time.strikes)?;
            let in_f = time.rate.tick_to_frame(in_tick).max(0) as u32;
            let (cam_a, _, _, _, rep_a) = eval_at(out_f, &mut cache)?;
            let (cam_b, _, _, _, rep_b) = eval_at(in_f, &mut cache)?;
            let findings = check_cut(&rep_a, &rep_b, &cam_a, &cam_b, pair[0].name.as_str(), pair[1].name.as_str());
            cuts_json.push(json!({
                "from_shot": pair[0].name,
                "to_shot": pair[1].name,
                "out_frame": out_f,
                "in_frame": in_f,
                "findings": findings,
            }));
        }
        return Ok((json!({ "cuts": cuts_json }), Vec::new()));
    }

    // Mode C: time range
    if let Some(range_str) = words.get("--range") {
        let (a, b) = parse_range(range_str, &time, words.usage)?;
        let span = b.saturating_sub(a).max(1);
        let step = (span / 8).max(1);
        let mut frames = Vec::new();
        let mut f = a;
        while f < b {
            frames.push(f);
            f += step;
        }
        if frames.last().copied() != Some(b - 1) {
            frames.push(b - 1);
        }
        let mut rows = Vec::new();
        let mut worst_warnings = 0usize;
        let mut worst_frame = frames[0];
        for &fi in &frames {
            let (_, _, _, _, rep) = eval_at(fi, &mut cache)?;
            if rep.warnings.len() >= worst_warnings {
                worst_warnings = rep.warnings.len();
                worst_frame = fi;
            }
            rows.push(json!({
                "frame": fi,
                "warning_count": rep.warnings.len(),
                "warnings": rep.warnings,
            }));
        }
        return Ok((
            json!({
                "range": range_str,
                "subject": subject_name,
                "checked_frames": frames.len(),
                "worst_frame": worst_frame,
                "frames": rows,
            }),
            vec![format!("rendom compose check --at {worst_frame}f --overlay out/compose_check.png")],
        ));
    }

    // Mode D: single frame
    let frame_i = match words.get("--at") {
        Some(at_str) => resolve_frame(at_str, &time)?,
        None => first_frame_of_shot(scene, &time, "")?,
    };
    let (_, rgb, w, h, report) = eval_at(frame_i, &mut cache)?;
    if let Some(ov_path) = &overlay_out {
        let ov_img = render_diagnostic_overlay(&rgb, w, h, &report)?;
        if let Some(p) = ov_path.parent() && !p.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(p);
        }
        write_sheet_png(&ov_img, ov_path)?;
    }
    let mut data = report.to_json();
    data["frame"] = json!(frame_i);
    if let Some(ov_path) = overlay_out {
        data["overlay"] = json!(shown(&ov_path));
    }
    let mut next: Vec<String> = report
        .warnings
        .iter()
        .filter_map(|w| w.command.clone())
        .collect();
    if next.is_empty()
        && let Some(sub) = &subject_name
    {
        next.push(format!("rendom compose find --subject {sub}"));
    }
    Ok((data, next))
}

fn cmd_taste(words: &Words) -> Answer {
    words.exactly::<0>("no positional words")?;
    let scene_path = words.scene();
    let taste_path = words
        .get("--taste")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_taste_path(&scene_path));
    let entries = load_choices(&taste_path)?;
    let profile = TasteProfile::from_entries(&entries);
    Ok((profile.to_json(&taste_path), Vec::new()))
}

fn cmd_from(words: &Words) -> Answer {
    let [pic] = words.exactly::<1>("picture PNG path")?;
    let extent_m: f64 = words.number("--extent")?.unwrap_or(4000.0);
    let peak_height_m: f64 = words.number("--peak-height")?.unwrap_or(900.0);
    let vfov_deg: f64 = words.number("--vfov")?.unwrap_or(34.0);
    if extent_m <= 0.0 || peak_height_m <= 0.0 || !(10.0..=120.0).contains(&vfov_deg) {
        return Err(words.wrong("--extent and --peak-height must be > 0, --vfov in 10..120"));
    }
    let overlay_out = words.get("--overlay").map(PathBuf::from);
    let extracted = from_picture::extract_from_picture(
        Path::new(pic),
        extent_m,
        peak_height_m,
        vfov_deg,
        overlay_out.as_deref(),
    )?;
    if let Some(out_json) = words.get("--out") {
        let p = Path::new(out_json);
        if let Some(parent) = p.parent() && !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
        let txt = serde_json::to_string_pretty(&extracted).expect("extracted serializes");
        std::fs::write(p, txt + "\n").map_err(|e| {
            Error::new(
                Failure::Engine,
                "compose.io",
                format!("cannot write {}: {e}", shown(p)),
                "check output path permissions",
            )
        })?;
    }
    let mut val = serde_json::to_value(&extracted).expect("extracted serializes");
    if let Some(ov) = overlay_out {
        val["overlay"] = json!(shown(&ov));
    }
    let next = vec![format!(
        "rendom model land {} {} {}",
        extracted.focus_flag, extracted.skyline_flag, extracted.leading_line_flag
    )];
    Ok((val, next))
}

fn cmd_picture_init(words: &Words) -> Answer {
    let [pic] = words.exactly::<1>("picture PNG path")?;
    let out_dir = words
        .get("--out")
        .ok_or_else(|| words.wrong("missing --out DIR"))?;
    let vfov: Option<f64> = words.number("--vfov")?;
    let pitch: Option<f64> = words.number("--pitch")?;
    let horizon_y: Option<f64> = words.number("--horizon-y")?;
    let eye_z: Option<f64> = words.number("--eye-z")?;
    let ref_height: Option<f64> = words.number("--ref-height")?;
    let ref_span: Option<f64> = words.number("--ref-span")?;
    let ref_depth: Option<f64> = words.number("--ref-depth")?;
    let scale_m: f64 = words.number("--scale")?.unwrap_or(100.0);
    let regions_k: usize = words.number("--regions")?.unwrap_or(9);
    if scale_m <= 0.0 {
        return Err(words.wrong("--scale must be > 0"));
    }
    picture::run_init(&picture::InitArgs {
        picture: Path::new(pic),
        out_dir: Path::new(out_dir),
        vfov,
        pitch,
        horizon_y,
        eye_z,
        ref_height,
        ref_span,
        ref_depth,
        depth_map: words.get("--depth-map").map(Path::new),
        scale_m,
        regions_k,
    })
}

fn cmd_picture_plane(words: &Words) -> Answer {
    let [dir] = words.exactly::<1>("plan directory")?;
    let regions: Option<Vec<u8>> = match words.get("--regions") {
        Some(raw) => {
            let mut ids = Vec::new();
            for s in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let id: u8 = s
                    .parse()
                    .map_err(|_| words.wrong(format!("bad region id \"{s}\" in --regions")))?;
                ids.push(id);
            }
            if ids.is_empty() {
                return Err(words.wrong("--regions needs at least one region number from planes.png"));
            }
            Some(ids)
        }
        None => None,
    };
    let add_polygon = match words.get("--add") {
        Some(raw) => Some(picture::parse_polygon_2d(raw)?),
        None => None,
    };
    let kind = match words.get("--kind") {
        Some("broad") => Some(picture::PlaneKind::Broad),
        Some("thin") => Some(picture::PlaneKind::Thin),
        Some(other) => return Err(words.wrong(format!("unknown --kind \"{other}\" (use broad or thin)"))),
        None => None,
    };
    let depth_m: Option<f64> = words.number("--depth")?;
    let ref_height_m: Option<f64> = words.number("--ref-height")?;
    picture::run_plane(&picture::PlaneEditArgs {
        dir: Path::new(dir),
        name: words.get("--name"),
        regions,
        add_polygon,
        behind: words.get("--behind"),
        kind,
        depth_m,
        ref_height_m,
        remove: words.get("--remove"),
        confirm: words.has("--confirm"),
    })
}

fn cmd_picture_project(words: &Words) -> Answer {
    let [dir] = words.exactly::<1>("plan directory")?;
    let plane = words
        .get("--plane")
        .ok_or_else(|| words.wrong("missing --plane NAME"))?;
    let out = words
        .get("--out")
        .ok_or_else(|| words.wrong("missing --out FILE.json"))?;
    let depth: Option<f64> = words.number("--depth")?;
    picture::run_project(Path::new(dir), plane, depth, Path::new(out))
}

fn cmd_picture_check(words: &Words) -> Answer {
    let [dir] = words.exactly::<1>("plan directory")?;
    let samples: Option<u32> = words.number("--samples")?;
    picture::run_check(&picture::CheckArgs {
        dir: Path::new(dir),
        scene_path: words.get("--scene").map(Path::new),
        image_path: words.get("--image").map(Path::new),
        side_image_path: words.get("--side-image").map(Path::new),
        reverse_image_path: words.get("--reverse-image").map(Path::new),
        time_path: words.get("--time").map(Path::new),
        shot: words.get("--shot"),
        at: words.get("--at"),
        quality: words.get("--quality"),
        samples,
        anyway: words.get("--anyway"),
        usage: words.usage,
    })
}

fn cmd_picture_status(words: &Words) -> Answer {
    let [dir] = words.exactly::<1>("plan directory")?;
    picture::run_status(Path::new(dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::compose::metrics::{FrameFeatures, Severity};

    fn make_synthetic(w: u32, h: u32, fill: impl Fn(u32, u32) -> ([f32; 3], u32, f32)) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let n = (w * h) as usize;
        let mut rgb = Vec::with_capacity(n * 3);
        let mut ids = Vec::with_capacity(n * 2);
        let mut depth = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                let (c, id, d) = fill(x, y);
                rgb.extend_from_slice(&c);
                ids.push(id);
                ids.push(0);
                depth.push(d);
            }
        }
        (rgb, ids, depth)
    }

    #[test]
    fn good_frame_has_zero_warnings() {
        let (w, h) = (160, 90);
        // Clean dramatic 3-value frame: bright sky top, dark ground bottom, well-lit subject at left third
        let (rgb, ids, depth) = make_synthetic(w, h, |x, y| {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            // Subject at x in [0.28..0.44], y in [0.24..0.78] (clean headroom, off horizon y=0.62)
            if (0.28..0.44).contains(&fx) && (0.24..0.78).contains(&fy) {
                let shade = 0.62 + 0.28 * ((fx - 0.28) / 0.16);
                ([shade, shade * 0.88, shade * 0.72], 10, 6.0)
            } else if fy < 0.62 {
                // Soft sky gradient
                ([0.16 + 0.10 * fy, 0.20 + 0.12 * fy, 0.30 + 0.14 * fy], 0, 0.0)
            } else {
                // Darker ground
                ([0.08, 0.09, 0.10], 2, 14.0)
            }
        });
        let input = AnalyzeInput {
            width: w,
            height: h,
            rgb,
            ids: Some(ids),
            depth: Some(depth),
            id_to_name: BTreeMap::from([(10, "hero".into()), (2, "ground".into())]),
            subject_ids: BTreeSet::from([10]),
            subject_name: Some("hero".into()),
            subject_world_boxes: Vec::new(),
            subject_facing_x: Some(1.0), // Looking right with abundant lead room
            subject_is_person: true,
            person_ids: BTreeSet::from([10]),
            stage_ids: BTreeSet::new(),
            camera: None,
            horizon_y: Some(62.0),
            wish_ctx: None,
            skyline_screen: Vec::new(),
            leading_line_screen: Vec::new(),
            focus_point: None,
            thresholds: Thresholds::default(),
        };
        let report = analyze_frame(&input);
        assert!(
            report.warnings.is_empty(),
            "expected clean frame to have 0 warnings, got: {:?}",
            report.warnings.iter().map(|w| (&w.rule, &w.advice)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn broken_frames_trigger_specific_warnings() {
        let (w, h) = (160, 90);

        // 1. Cut head + horizon through neck
        let (rgb, ids, depth) = make_synthetic(w, h, |x, y| {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            if (0.35..0.55).contains(&fx) && fy < 0.60 {
                ([0.75, 0.70, 0.65], 10, 5.0)
            } else if fy < 0.10 {
                ([0.2, 0.25, 0.35], 0, 0.0)
            } else {
                ([0.1, 0.1, 0.12], 2, 12.0)
            }
        });
        let rep = analyze_frame(&AnalyzeInput {
            width: w,
            height: h,
            rgb,
            ids: Some(ids),
            depth: Some(depth),
            id_to_name: BTreeMap::from([(10, "hero".into()), (2, "ground".into())]),
            subject_ids: BTreeSet::from([10]),
            subject_name: Some("hero".into()),
            subject_world_boxes: Vec::new(),
            subject_facing_x: None,
            subject_is_person: true,
            person_ids: BTreeSet::from([10]),
            stage_ids: BTreeSet::new(),
            camera: None,
            horizon_y: Some(10.0), // Slices right through neck (~9.6 pts)
            wish_ctx: None,
            skyline_screen: Vec::new(),
            leading_line_screen: Vec::new(),
            focus_point: None,
            thresholds: Thresholds::default(),
        });
        let rules: Vec<&str> = rep.warnings.iter().map(|w| w.rule.as_str()).collect();
        assert!(rules.contains(&"headroom_cut"), "expected headroom_cut, got {rules:?}");
        assert!(rules.contains(&"horizon_tangent"), "expected horizon_tangent, got {rules:?}");

        // 2. Focus darker AND flatter than surround
        let (rgb2, ids2, depth2) = make_synthetic(w, h, |x, y| {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            if (0.35..0.55).contains(&fx) && (0.30..0.70).contains(&fy) {
                ([0.18, 0.18, 0.18], 10, 5.0) // flat dark grey
            } else {
                // Bright high-contrast surround
                let c = if (x / 8 + y / 8) % 2 == 0 { 0.85 } else { 0.35 };
                ([c, c, c], 2, 12.0)
            }
        });
        let rep2 = analyze_frame(&AnalyzeInput {
            width: w,
            height: h,
            rgb: rgb2,
            ids: Some(ids2),
            depth: Some(depth2),
            id_to_name: BTreeMap::from([(10, "hero".into()), (2, "bg".into())]),
            subject_ids: BTreeSet::from([10]),
            subject_name: Some("hero".into()),
            subject_world_boxes: Vec::new(),
            subject_facing_x: None,
            subject_is_person: false,
            person_ids: BTreeSet::new(),
            stage_ids: BTreeSet::new(),
            camera: None,
            horizon_y: Some(80.0),
            wish_ctx: None,
            skyline_screen: Vec::new(),
            leading_line_screen: Vec::new(),
            focus_point: None,
            thresholds: Thresholds::default(),
        });
        assert!(
            rep2.warnings.iter().any(|w| w.rule == "focus_light"),
            "expected focus_light warning, got {:?}",
            rep2.warnings.iter().map(|w| &w.rule).collect::<Vec<_>>()
        );
    }

    #[test]
    fn taste_learning_orders_lower_camera_preference_and_reads_plainly() {
        let mut entries = Vec::new();
        for i in 0..8 {
            let low = FrameFeatures {
                eye_z_rel: 0.35,
                vfov: 32.0,
                subject_x: 34.0,
                light_side: 0.92,
                ..FrameFeatures::default()
            };
            let high = FrameFeatures {
                eye_z_rel: 1.65,
                vfov: 48.0,
                subject_x: 50.0,
                light_side: 0.15,
                ..FrameFeatures::default()
            };
            let (chosen, alt) = if i < 7 { (low, high) } else { (high, low) };
            entries.push(ChoiceEntry {
                timestamp_s: i as u64,
                scene: "test.json".into(),
                subject: "tower".into(),
                mood: None,
                chosen_index: 1,
                chosen,
                alternatives: vec![alt],
                note: None,
            });
        }
        let profile = TasteProfile::from_entries(&entries);
        assert_eq!(profile.choices, 8);
        let cam_axis = profile.axes.iter().find(|a| a.axis == "camera_height").unwrap();
        assert_eq!(cam_axis.pairs, 8);
        assert_eq!(cam_axis.low_wins, 7);
        assert!(cam_axis.weight < -0.5, "expected negative weight for lower camera, got {}", cam_axis.weight);
        assert!(
            cam_axis.summary.contains("lower camera") && cam_axis.summary.contains("7 times"),
            "unexpected summary: {}",
            cam_axis.summary
        );

        let pop = vec![
            FrameFeatures { eye_z_rel: 0.3, ..Default::default() },
            FrameFeatures { eye_z_rel: 1.8, ..Default::default() },
        ];
        assert!(profile.order_bonus(&pop[0], &pop) > profile.order_bonus(&pop[1], &pop));
    }

    #[test]
    fn cut_check_flags_jump_cut_and_accepts_clear_angle_change() {
        let base_report = |x: f64, h: f64| metrics::FrameReport {
            subject: Some("hero".into()),
            subject_box: Some([x - 10.0, 20.0, x + 10.0, 20.0 + h]),
            horizon_y: Some(50.0),
            warnings: Vec::new(),
            info: Vec::new(),
            features: FrameFeatures {
                subject_x: x,
                subject_y: 50.0,
                subject_height: h,
                ..Default::default()
            },
            overlay: metrics::OverlayData {
                three_greys: vec![0; 144],
                dark_share: 0.3,
                mid_share: 0.4,
                light_share: 0.3,
                subject_box: None,
                subject_mask: vec![false; 144],
                horizon_y: Some(50.0),
                fulcrum: [50.0, 50.0],
                lines: Vec::new(),
                rest_grid: Vec::new(),
                rest_grid_cols: 0,
                rest_grid_rows: 0,
                warnings: Vec::new(),
                skyline_screen: Vec::new(),
                leading_line_screen: Vec::new(),
            },
        };
        let cam_a = rendom_core::Camera {
            pos: [0.0, -5.0, 1.5],
            target: [0.0, 0.0, 1.5],
            vfov: 36.0,
            focus: 5.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        };
        let cam_jump = rendom_core::Camera {
            pos: [0.6, -4.9, 1.5], // ~7 degrees change, same size -> jump cut!
            ..cam_a
        };
        let cam_clean = rendom_core::Camera {
            pos: [3.5, -3.5, 1.5], // 45 degrees change -> clean cut!
            ..cam_a
        };
        let r_a = base_report(45.0, 42.0);
        let r_b = base_report(47.0, 44.0);
        let f_jump = check_cut(&r_a, &r_b, &cam_a, &cam_jump, "s1", "s2");
        assert_eq!(f_jump[0].level, Severity::Warning);
        let f_clean = check_cut(&r_a, &r_b, &cam_a, &cam_clean, "s1", "s2");
        assert_eq!(f_clean[0].level, Severity::Info);
    }

    #[test]
    fn from_picture_extracts_skyline_focus_path_and_light() {
        let dir = tempfile::tempdir().unwrap();
        let pic_path = dir.path().join("value_study.png");
        let ov_path = dir.path().join("value_study_ov.png");
        // Paint a crisp value study: bright warm sky on right, dark mountain peak at x=35%, calm lower valley
        let (w, h) = (320u32, 180u32);
        let mut canvas = rendom_sheet::Canvas::new(w, h, [20, 24, 30]).unwrap();
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / w as f64;
                let fy = y as f64 / h as f64;
                // Ridge peak at fx=0.35 (fy=0.22), descending to valley at fx=0.80 (fy=0.58)
                let peak = 0.56 - 0.34 * (-((fx - 0.35) / 0.16).powi(2)).exp();
                let col = if fy < peak {
                    // Sky brighter & warmer on the right
                    let r = (180.0 + 70.0 * fx).min(255.0) as u8;
                    let g = (165.0 + 50.0 * fx).min(255.0) as u8;
                    let b = (150.0 + 20.0 * (1.0 - fx)).min(255.0) as u8;
                    [r, g, b]
                } else if fy < 0.72 {
                    // Midground mountain shaded darker on left, sunlit on right
                    let shade = if fx > 0.36 { 110u8 } else { 42u8 };
                    [shade, shade, (shade as f32 * 0.92) as u8]
                } else {
                    // Quiet dark foreground plain
                    [26, 28, 32]
                };
                canvas.set_pixel(x as i32, y as i32, col);
            }
        }
        let img = canvas.into_image().unwrap();
        write_sheet_png(&img, &pic_path).unwrap();

        let ext = from_picture::extract_from_picture(&pic_path, 4000.0, 900.0, 34.0, Some(&ov_path)).unwrap();
        assert!(ov_path.is_file(), "overlay PNG should be written");
        assert_eq!(ext.skyline_world.len(), 15);
        assert!(ext.focus_screen[0] > 20.0 && ext.focus_screen[0] < 55.0, "focus_x should track peak near 35, got {}", ext.focus_screen[0]);
        assert!(ext.horizon_y > 35.0 && ext.horizon_y < 70.0, "horizon_y should sit near 56, got {}", ext.horizon_y);
        assert!(ext.skyline_flag.starts_with("--skyline "));
        assert!(ext.focus_flag.starts_with("--focus "));
        assert!(ext.leading_line_flag.starts_with("--leading-line "));
        // Light should come from the brighter right side (positive X)
        let dir_x = ext.light_key["values"]["direction"][0].as_f64().unwrap();
        assert!(dir_x > 0.0, "expected sun from brighter right side (+X), got {dir_x}");
    }

    #[test]
    fn same_seed_produces_identical_camera_proposals() {
        let dir = tempfile::tempdir().unwrap();
        let scene_path = dir.path().join("scene.json");
        let doc = json!({
            "schema": "rendom.scene/1",
            "name": "det_test",
            "frame": [16, 9],
            "seed": 1,
            "looks": {
                "matte": { "kind": "material.plain", "values": { "colour": [0.4, 0.38, 0.35], "roughness": 0.7 } },
                "sun": { "kind": "light.key", "values": { "direction": [0.6, -0.5, 0.5], "colour": [1.0, 0.9, 0.8], "strength": 2.0 } }
            },
            "objects": [
                { "name": "floor", "class": "stage", "build": { "kind": "plane" }, "at": [0, 0, -0.2], "size": [10, 10, 0.4], "look": "matte" },
                { "name": "hero", "class": "free", "on": "floor", "at": [0, 0], "size": [0.8, 0.8, 1.0], "look": "matte" }
            ],
            "shots": [
                { "name": "s1", "from": 0, "to": 2, "camera": { "pos": [0, -4, 1.2], "target": [0, 0, 0.5], "vfov": 35 } }
            ]
        });
        std::fs::write(&scene_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        let laid = Laid::read(&scene_path, &rendom_core::Strikes::default()).unwrap();
        let boxes = laid.boxes("hero");
        let base_cam = laid.solved.scene.shots[0].camera[0].camera;
        let a = search::generate_camera_proposals(
            &laid.solved.scene, "hero", &boxes, &base_cam, 16.0 / 9.0, Mood::Dramatic, 5, 42, None
        );
        let b = search::generate_camera_proposals(
            &laid.solved.scene, "hero", &boxes, &base_cam, 16.0 / 9.0, Mood::Dramatic, 5, 42, None
        );
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        for (pa, pb) in a.iter().zip(b.iter()) {
            assert_eq!(pa.camera.pos, pb.camera.pos);
            assert_eq!(pa.camera.target, pb.camera.target);
            assert_eq!(pa.camera.vfov, pb.camera.vfov);
            assert_eq!(pa.light_idx, pb.light_idx);
        }
    }
}
