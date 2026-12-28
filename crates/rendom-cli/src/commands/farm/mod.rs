//! `rendom farm`: warm multi-machine rendering and testing over a shared folder or S3 store.
//!
//! Peers stay warm across consecutive blocks, stream finished frames in the background,
//! guard active users and other GPU workloads, and report one `rendom.farm.status/1` JSON format.

pub(crate) mod bundle;
pub(crate) mod client;
pub(crate) mod guard;
pub(crate) mod node;
pub(crate) mod store;
pub(crate) mod types;
pub(crate) mod warm;

use crate::commands::usage_error;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use serde_json::{Value, json};
use std::path::PathBuf;

const STORE_ARGS: &[Arg] = &[
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const FARM_ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "Unknown or missing argument, or invalid flag value.",
    },
    ErrorDoc {
        code: "farm.no_config",
        failure: Failure::NotFound,
        when: "The --config file does not exist or cannot be read.",
    },
    ErrorDoc {
        code: "farm.bad_store",
        failure: Failure::Usage,
        when: "Unknown store kind or missing S3 endpoint/credentials.",
    },
    ErrorDoc {
        code: "farm.no_peers",
        failure: Failure::NotFound,
        when: "No connected peer node is available in the store.",
    },
    ErrorDoc {
        code: "farm.missing_asset",
        failure: Failure::NotFound,
        when: "A file referenced by the scene is missing locally.",
    },
    ErrorDoc {
        code: "farm.unsafe_path",
        failure: Failure::Refused,
        when: "An asset or output path escapes the scene or work folder.",
    },
    ErrorDoc {
        code: "farm.exe_not_allowed",
        failure: Failure::Refused,
        when: "Program digest is not approved in the peer's local allowlist.",
    },
    ErrorDoc {
        code: "farm.digest_mismatch",
        failure: Failure::Engine,
        when: "A transferred file failed size or SHA-256 verification.",
    },
    ErrorDoc {
        code: "farm.job_not_found",
        failure: Failure::NotFound,
        when: "No queued job matches the given job ID.",
    },
    ErrorDoc {
        code: "farm.timeout",
        failure: Failure::Engine,
        when: "Waiting for a remote job exceeded --wait seconds.",
    },
];

const NODE_ARGS: &[Arg] = &[
    Arg {
        name: "--name",
        value: "NAME",
        required: true,
        unit: "node name (1..24 chars, e.g. a, b, c)",
        default: "none (required)",
        about: "Unique name of this peer machine in the farm store.",
    },
    Arg {
        name: "--dir",
        value: "DIR",
        required: true,
        unit: "directory path",
        default: "none (required)",
        about: "Single local folder holding cache, work, shader cache, and allowlist.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--max-gb",
        value: "GB",
        required: false,
        unit: "gigabytes (<= 29)",
        default: "15",
        about: "Disk budget for the local farm folder.",
    },
    Arg {
        name: "--idle-hours",
        value: "H",
        required: false,
        unit: "hours",
        default: "12",
        about: "Exit automatically after this many idle hours.",
    },
    Arg {
        name: "--user-idle",
        value: "S",
        required: false,
        unit: "seconds",
        default: "120",
        about: "Seconds of user inactivity required before starting a job.",
    },
    Arg {
        name: "--allow-exe",
        value: "SHA256",
        required: false,
        unit: "64-hex digest (repeatable)",
        default: "current binary digest",
        about: "Approve an extra program digest in the local allowlist.",
    },
    Arg {
        name: "--allow-tools",
        value: "SHA256",
        required: false,
        unit: "64-hex digest (repeatable)",
        default: "none",
        about: "Approve a tools bundle digest in the local allowlist.",
    },
    Arg {
        name: "--tools-dir",
        value: "DIR",
        required: false,
        unit: "directory path inside --dir",
        default: "none",
        about: "Local tools directory inside --dir exposed as RENDOM_TOOLS.",
    },
    Arg {
        name: "--once",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Publish state, run at most one waiting slip, and exit cleanly.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope on exit.",
    },
];

const ALLOW_ARGS: &[Arg] = &[
    Arg {
        name: "<action>",
        value: "",
        required: false,
        unit: "list, add, or remove",
        default: "list",
        about: "Action on the peer's local digest allowlist.",
    },
    Arg {
        name: "--dir",
        value: "DIR",
        required: true,
        unit: "directory path",
        default: "none (required)",
        about: "Peer farm folder holding allowed.json.",
    },
    Arg {
        name: "--kind",
        value: "KIND",
        required: false,
        unit: "exe or tools",
        default: "exe",
        about: "Whether to manage program or tools digests.",
    },
    Arg {
        name: "--exe",
        value: "FILE",
        required: false,
        unit: "file path",
        default: "current binary when adding without --sha",
        about: "Compute SHA-256 of this binary and approve it.",
    },
    Arg {
        name: "--sha",
        value: "HEX",
        required: false,
        unit: "64-hex SHA-256",
        default: "none",
        about: "Explicit SHA-256 digest to add or remove.",
    },
    Arg {
        name: "--label",
        value: "TEXT",
        required: false,
        unit: "short label",
        default: "file name",
        about: "Human note stored beside the approved digest.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const RUN_ARGS: &[Arg] = &[
    Arg {
        name: "--on",
        value: "PEER",
        required: false,
        unit: "peer name, any, or local",
        default: "any",
        about: "Target peer machine (e.g. a, b), any free peer, or local.",
    },
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "scene JSON path",
        default: "none",
        about: "Scene file whose full dependency tree is bundled and staged.",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "time or clock JSON path",
        default: "clock.json or time.json beside --scene",
        about: "Explicit time file to bundle with the scene.",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "none",
        about: "Local output directory for verified result files.",
    },
    Arg {
        name: "--exe",
        value: "FILE",
        required: false,
        unit: "binary path",
        default: "current rendom binary",
        about: "Program binary staged by SHA-256 once.",
    },
    Arg {
        name: "--wait",
        value: "S",
        required: false,
        unit: "seconds",
        default: "900",
        about: "Maximum seconds to wait for completion.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "owner or worker name",
        default: "owner",
        about: "Submitter shown in the job board.",
    },
    Arg {
        name: "--what",
        value: "LABEL",
        required: false,
        unit: "short label",
        default: "scene file name",
        about: "Short human label shown in the job board.",
    },
    Arg {
        name: "--priority",
        value: "N",
        required: false,
        unit: "integer (higher first)",
        default: "0",
        about: "Queue priority.",
    },
    Arg {
        name: "--",
        value: "CMD...",
        required: true,
        unit: "rendom subcommand and arguments",
        default: "none (required)",
        about: "Subcommand to run on the peer (e.g. -- frame --at 0f --quality fast).",
    },
];

const SPLIT_ARGS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: true,
        unit: "scene JSON path",
        default: "none (required)",
        about: "Scene JSON file to render across connected machines.",
    },
    Arg {
        name: "--time",
        value: "FILE",
        required: false,
        unit: "time or clock JSON path",
        default: "clock.json or time.json beside --scene",
        about: "Explicit film time or clock file.",
    },
    Arg {
        name: "--quality",
        value: "NAME",
        required: false,
        unit: "quality preset name",
        default: "fast",
        about: "Quality preset to render.",
    },
    Arg {
        name: "--range",
        value: "A..B",
        required: false,
        unit: "frame range (e.g. 0f..240f)",
        default: "full film (0f..end)",
        about: "Frame range to split across warm machines.",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "out/farm",
        about: "Local output folder for verified frames.",
    },
    Arg {
        name: "--samples",
        value: "N",
        required: false,
        unit: "count (>= 1)",
        default: "from --quality",
        about: "Optional samples-per-pixel override.",
    },
    Arg {
        name: "--memory",
        value: "WHAT",
        required: false,
        unit: "on or off",
        default: "on",
        about: "Reuse static-camera light memory across frames.",
    },
    Arg {
        name: "--pace",
        value: "PACE",
        required: false,
        unit: "full or polite",
        default: "full",
        about: "Local pacing: full speed or polite yield between blocks.",
    },
    Arg {
        name: "--on",
        value: "PEERS",
        required: false,
        unit: "comma-separated peer names (e.g. a,b)",
        default: "all connected peers",
        about: "Restrict remote work to these peers.",
    },
    Arg {
        name: "--block",
        value: "N",
        required: false,
        unit: "frames per block (0 = auto)",
        default: "0 (auto from measured speed)",
        about: "Override dynamic block size.",
    },
    Arg {
        name: "--no-local",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Draw only on remote peers, leaving the local card untouched.",
    },
    Arg {
        name: "--force-remote",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Engage remote peers even when the measured break-even favors local.",
    },
    Arg {
        name: "--wait",
        value: "S",
        required: false,
        unit: "seconds",
        default: "3600",
        about: "Overall timeout for the split render.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--by",
        value: "NAME",
        required: false,
        unit: "owner or worker name",
        default: "owner",
        about: "Submitter shown in the job board.",
    },
    Arg {
        name: "--what",
        value: "LABEL",
        required: false,
        unit: "short label",
        default: "scene file name",
        about: "Short human label shown in the job board.",
    },
    Arg {
        name: "--priority",
        value: "N",
        required: false,
        unit: "integer",
        default: "0",
        about: "Queue priority.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const WATCH_ARGS: &[Arg] = &[
    Arg {
        name: "<job_id>",
        value: "",
        required: true,
        unit: "job ID",
        default: "none (required)",
        about: "Job ID returned by `rendom farm start`.",
    },
    Arg {
        name: "--out",
        value: "DIR",
        required: false,
        unit: "directory path",
        default: "none",
        about: "Download and verify output files into this folder.",
    },
    Arg {
        name: "--wait",
        value: "S",
        required: false,
        unit: "seconds",
        default: "900",
        about: "Maximum seconds to wait for completion.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const STOP_ARGS: &[Arg] = &[
    Arg {
        name: "[<job_id>]",
        value: "",
        required: false,
        unit: "job ID",
        default: "none (required unless --all)",
        about: "Job ID to cancel and remove from queues.",
    },
    Arg {
        name: "--all",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "Shut down all peer nodes cleanly.",
    },
    Arg {
        name: "--keep-folders",
        value: "",
        required: false,
        unit: "switch",
        default: "off",
        about: "With --all, leave peer farm folders on disk.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const FIRST_ARGS: &[Arg] = &[
    Arg {
        name: "<job_id>",
        value: "",
        required: true,
        unit: "job ID",
        default: "none (required)",
        about: "Queued job ID to move to the front of the queue.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

const CLEAN_ARGS: &[Arg] = &[
    Arg {
        name: "--max-age",
        value: "S",
        required: false,
        unit: "seconds",
        default: "3600",
        about: "Remove finished outputs and stale jobs older than this.",
    },
    Arg {
        name: "--store",
        value: "PATH",
        required: false,
        unit: "folder path or s3://bucket/prefix",
        default: "RENDOM_FARM_STORE or ./farm_store",
        about: "Shared folder (default) or S3-compatible store URI.",
    },
    Arg {
        name: "--config",
        value: "FILE",
        required: false,
        unit: "JSON file path",
        default: "RENDOM_FARM_CONFIG or none",
        about: "External JSON transport config outside the repository.",
    },
    Arg {
        name: "--json",
        value: "",
        required: false,
        unit: "switch",
        default: "always on",
        about: "Always prints one JSON envelope.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["farm", "status"],
        topic: "rendering",
        summary: "Show connected farm machines, cards, and active jobs in one JSON schema.",
        usage: "rendom farm status [--store PATH] [--config FILE] [--json]",
        args: STORE_ARGS,
        example: Example {
            command: "rendom farm status --store farm_store",
            needs_gpu: false,
            expect: "Returns data.schema rendom.farm.status/1 with machines and jobs arrays.",
        },
        errors: FARM_ERRORS,
        next: "Start a peer with `rendom farm node`, or split a range with `rendom farm split`.",
        needs_gpu: false,
        run: Action::Json(handle_status),
    },
    Command {
        path: &["farm", "node"],
        topic: "rendering",
        summary: "Run a warm guarded peer worker in one local folder.",
        usage: "rendom farm node --name NAME --dir DIR [--store PATH] [--config FILE] [--max-gb GB] [--idle-hours H] [--once]",
        args: NODE_ARGS,
        example: Example {
            command: "rendom farm node --name a --dir farm_dir --store farm_store --once",
            needs_gpu: false,
            expect: "Publishes peer heartbeat, runs at most one waiting slip, and exits cleanly.",
        },
        errors: FARM_ERRORS,
        next: "Check connected peers from another machine with `rendom farm status`.",
        needs_gpu: false,
        run: Action::Json(handle_node),
    },
    Command {
        path: &["farm", "allow"],
        topic: "rendering",
        summary: "Show, add, or remove approved program or tools SHA-256 digests on a peer.",
        usage: "rendom farm allow [list|add|remove] --dir DIR [--kind exe|tools] [--exe FILE] [--sha HEX] [--label TEXT]",
        args: ALLOW_ARGS,
        example: Example {
            command: "rendom farm allow list --dir farm_dir",
            needs_gpu: false,
            expect: "Returns approved program and tools digests stored in allowed.json.",
        },
        errors: FARM_ERRORS,
        next: "Start the peer node with `rendom farm node --name a --dir DIR`.",
        needs_gpu: false,
        run: Action::Json(handle_allow),
    },
    Command {
        path: &["farm", "start"],
        topic: "rendering",
        summary: "Bundle a scene, submit one remote job slip, and return its job ID at once.",
        usage: "rendom farm start [--on PEER] [--scene FILE] [--store PATH] [--config FILE] -- <cmd...>",
        args: RUN_ARGS,
        example: Example {
            command: "rendom farm start --on a --store farm_store --scene scene.json -- frame --at 0f --quality fast",
            needs_gpu: false,
            expect: "Stages scene assets once and returns data.job_id and data.peer.",
        },
        errors: FARM_ERRORS,
        next: "Wait and fetch checked files with `rendom farm watch <job_id> --out DIR`.",
        needs_gpu: false,
        run: Action::Json(handle_start),
    },
    Command {
        path: &["farm", "watch"],
        topic: "rendering",
        summary: "Wait for a submitted farm job and download SHA-256 verified outputs.",
        usage: "rendom farm watch <job_id> [--out DIR] [--wait S] [--store PATH] [--config FILE]",
        args: WATCH_ARGS,
        example: Example {
            command: "rendom farm watch job_1 --store farm_store --wait 5",
            needs_gpu: false,
            expect: "Returns completion status, timings, and verified output paths.",
        },
        errors: FARM_ERRORS,
        next: "Inspect the rendered pictures or clean old files with `rendom farm clean`.",
        needs_gpu: false,
        run: Action::Json(handle_watch),
    },
    Command {
        path: &["farm", "run"],
        topic: "rendering",
        summary: "Send one render or test to a peer (or local) and bring checked files back.",
        usage: "rendom farm run [--on PEER|any|local] [--scene FILE] [--out DIR] [--wait S] -- <cmd...>",
        args: RUN_ARGS,
        example: Example {
            command: "rendom farm run --on local --store farm_store --scene scene.json --out out/farm_run -- frame --at 0f --quality fast",
            needs_gpu: true,
            expect: "Runs the job, verifies outputs, and returns wall time and output paths.",
        },
        errors: FARM_ERRORS,
        next: "Split a longer range across warm peers with `rendom farm split`.",
        needs_gpu: true,
        run: Action::Json(handle_run),
    },
    Command {
        path: &["farm", "split"],
        topic: "rendering",
        summary: "Split a film range dynamically across warm local and peer GPUs when measured speed pays.",
        usage: "rendom farm split --scene FILE [--quality NAME] [--range A..B] [--out DIR] [--pace full|polite] [--store PATH]",
        args: SPLIT_ARGS,
        example: Example {
            command: "rendom farm split --store farm_store --scene scene.json --quality fast --range 0f..4f --out out/farm_split",
            needs_gpu: true,
            expect: "Draws frames using measured-speed break-even and reports per-machine counts and timings.",
        },
        errors: FARM_ERRORS,
        next: "Export a checked video clip with `rendom export clip`.",
        needs_gpu: true,
        run: Action::Json(handle_split),
    },
    Command {
        path: &["farm", "stop"],
        topic: "rendering",
        summary: "Cancel a running or queued farm job, or shut down all peer nodes.",
        usage: "rendom farm stop [<job_id> | --all [--keep-folders]] [--store PATH] [--config FILE]",
        args: STOP_ARGS,
        example: Example {
            command: "rendom farm stop --all --store farm_store",
            needs_gpu: false,
            expect: "Cancels the job or posts a clean shutdown notice for peer nodes.",
        },
        errors: FARM_ERRORS,
        next: "Verify peer state with `rendom farm status`.",
        needs_gpu: false,
        run: Action::Json(handle_stop),
    },
    Command {
        path: &["farm", "first"],
        topic: "rendering",
        summary: "Move a queued farm job to the front of the queue.",
        usage: "rendom farm first <job_id> [--store PATH] [--config FILE]",
        args: FIRST_ARGS,
        example: Example {
            command: "rendom farm first job_1 --store farm_store",
            needs_gpu: false,
            expect: "Raises the queued job's priority above all waiting slips.",
        },
        errors: FARM_ERRORS,
        next: "Watch the job with `rendom farm watch <job_id>`.",
        needs_gpu: false,
        run: Action::Json(handle_first),
    },
    Command {
        path: &["farm", "clean"],
        topic: "rendering",
        summary: "Remove finished outputs and stale slips from the farm store.",
        usage: "rendom farm clean [--max-age S] [--store PATH] [--config FILE]",
        args: CLEAN_ARGS,
        example: Example {
            command: "rendom farm clean --store farm_store",
            needs_gpu: false,
            expect: "Deletes expired store entries and reports how many objects were removed.",
        },
        errors: FARM_ERRORS,
        next: "Check store status with `rendom farm status`.",
        needs_gpu: false,
        run: Action::Json(handle_clean),
    },
];

fn env_wrap(cmd: &str, res: Result<(Value, Vec<String>), Error>) -> Envelope {
    Envelope {
        command: cmd.into(),
        result: res,
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str, usage: &str) -> Result<&'a str, Error> {
    if *i + 1 >= args.len() {
        return Err(usage_error(format!("{flag} requires a value"), usage));
    }
    *i += 1;
    Ok(&args[*i])
}

fn handle_status(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm status [--store PATH] [--config FILE] [--json]";
    env_wrap("farm status", (|| {
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut write_file = true;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--no-status-file" => write_file = false,
                "--json" => {}
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_status(store.as_ref(), write_file)?;
        Ok((data, vec!["rendom farm split --scene scene.json --quality fast".into()]))
    })())
}

fn handle_node(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm node --name NAME --dir DIR [--store PATH] [--config FILE] [--max-gb GB] [--idle-hours H] [--once]";
    env_wrap("farm node", (|| {
        let mut name = None;
        let mut dir = None;
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut max_gb = 15.0f64;
        let mut idle_hours = 12.0f64;
        let mut user_idle_min = 120.0f64;
        let mut ignore_user_idle = false;
        let mut allow_exes = Vec::new();
        let mut allow_tools = Vec::new();
        let mut tools_dir = None;
        let mut once = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--name" => name = Some(next_val(args, &mut i, "--name", USAGE)?.to_owned()),
                "--dir" => dir = Some(PathBuf::from(next_val(args, &mut i, "--dir", USAGE)?)),
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--max-gb" => {
                    max_gb = next_val(args, &mut i, "--max-gb", USAGE)?
                        .parse::<f64>()
                        .map_err(|_| usage_error("invalid --max-gb number", USAGE))?;
                }
                "--idle-hours" => {
                    idle_hours = next_val(args, &mut i, "--idle-hours", USAGE)?
                        .parse::<f64>()
                        .map_err(|_| usage_error("invalid --idle-hours number", USAGE))?;
                }
                "--user-idle" => {
                    user_idle_min = next_val(args, &mut i, "--user-idle", USAGE)?
                        .parse::<f64>()
                        .map_err(|_| usage_error("invalid --user-idle number", USAGE))?;
                }
                "--ignore-user-idle" => ignore_user_idle = true,
                "--allow-exe" => allow_exes.push(next_val(args, &mut i, "--allow-exe", USAGE)?.to_owned()),
                "--allow-tools" => allow_tools.push(next_val(args, &mut i, "--allow-tools", USAGE)?.to_owned()),
                "--tools-dir" => tools_dir = Some(PathBuf::from(next_val(args, &mut i, "--tools-dir", USAGE)?)),
                "--once" => once = true,
                "--json" => {}
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let name = name.ok_or_else(|| usage_error("missing required --name NAME", USAGE))?;
        let root = dir.ok_or_else(|| usage_error("missing required --dir DIR", USAGE))?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let opts = node::NodeOptions {
            name: name.clone(),
            root: root.clone(),
            max_gb,
            idle_hours,
            user_idle_min,
            ignore_user_idle,
            allow_exes,
            allow_tools,
            tools_dir,
            once,
        };
        node::run_node(opts, store)?;
        Ok((
            json!({"name": name, "dir": crate::commands::shown(&root), "once": once, "stopped": true}),
            vec!["rendom farm status".into()],
        ))
    })())
}

fn handle_allow(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm allow [list|add|remove] --dir DIR [--kind exe|tools] [--exe FILE] [--sha HEX] [--label TEXT]";
    env_wrap("farm allow", (|| {
        let mut action = "list".to_owned();
        let mut dir = None;
        let mut kind = "exe".to_owned();
        let mut exe = None;
        let mut sha = None;
        let mut label = None;
        let mut i = 0;
        if let Some(first) = args.first()
            && !first.starts_with('-')
        {
            action = first.clone();
            i = 1;
        }
        while i < args.len() {
            match args[i].as_str() {
                "--dir" => dir = Some(PathBuf::from(next_val(args, &mut i, "--dir", USAGE)?)),
                "--kind" => kind = next_val(args, &mut i, "--kind", USAGE)?.to_owned(),
                "--exe" => exe = Some(PathBuf::from(next_val(args, &mut i, "--exe", USAGE)?)),
                "--sha" => sha = Some(next_val(args, &mut i, "--sha", USAGE)?.to_owned()),
                "--label" => label = Some(next_val(args, &mut i, "--label", USAGE)?.to_owned()),
                "--json" => {}
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let dir = dir.ok_or_else(|| usage_error("missing required --dir DIR", USAGE))?;
        let data = client::cmd_allow(
            &action,
            &dir,
            &kind,
            exe.as_deref(),
            sha.as_deref(),
            label.as_deref(),
        )?;
        Ok((data, vec!["rendom farm node --name a --dir DIR".into()]))
    })())
}

fn parse_single_opts(args: &[String], usage: &str) -> Result<(Option<String>, Option<PathBuf>, client::SingleJobOptions), Error> {
    let mut store_arg = None;
    let mut cfg_arg = None;
    let mut opts = client::SingleJobOptions {
        on: "any".into(),
        exe: None,
        scene: None,
        time: None,
        out_dir: None,
        wait_s: 900,
        timeout_s: 900,
        by: "owner".into(),
        what: String::new(),
        priority: 0,
        cmd_args: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--" {
            opts.cmd_args = args[i + 1..].to_vec();
            break;
        }
        match args[i].as_str() {
            "--on" => opts.on = next_val(args, &mut i, "--on", usage)?.to_owned(),
            "--exe" => opts.exe = Some(PathBuf::from(next_val(args, &mut i, "--exe", usage)?)),
            "--scene" => opts.scene = Some(PathBuf::from(next_val(args, &mut i, "--scene", usage)?)),
            "--time" => opts.time = Some(PathBuf::from(next_val(args, &mut i, "--time", usage)?)),
            "--out" => opts.out_dir = Some(PathBuf::from(next_val(args, &mut i, "--out", usage)?)),
            "--wait" => {
                opts.wait_s = next_val(args, &mut i, "--wait", usage)?
                    .parse::<u64>()
                    .map_err(|_| usage_error("invalid --wait seconds", usage))?;
            }
            "--timeout" => {
                opts.timeout_s = next_val(args, &mut i, "--timeout", usage)?
                    .parse::<u64>()
                    .map_err(|_| usage_error("invalid --timeout seconds", usage))?;
            }
            "--store" => store_arg = Some(next_val(args, &mut i, "--store", usage)?.to_owned()),
            "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", usage)?)),
            "--by" => opts.by = next_val(args, &mut i, "--by", usage)?.to_owned(),
            "--what" => opts.what = next_val(args, &mut i, "--what", usage)?.to_owned(),
            "--priority" => {
                opts.priority = next_val(args, &mut i, "--priority", usage)?
                    .parse::<i32>()
                    .map_err(|_| usage_error("invalid --priority integer", usage))?;
            }
            "--json" => {}
            other => return Err(usage_error(format!("unknown argument \"{other}\""), usage)),
        }
        i += 1;
    }
    Ok((store_arg, cfg_arg, opts))
}

fn handle_start(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm start [--on PEER] [--scene FILE] [--store PATH] [--config FILE] -- <cmd...>";
    env_wrap("farm start", (|| {
        let (store_arg, cfg_arg, opts) = parse_single_opts(args, USAGE)?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_start(&store, &opts)?;
        let jid = data["job_id"].as_str().unwrap_or("job").to_owned();
        Ok((data, vec![format!("rendom farm watch {jid} --out out/farm")]))
    })())
}

fn handle_watch(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm watch <job_id> [--out DIR] [--wait S] [--store PATH] [--config FILE]";
    env_wrap("farm watch", (|| {
        let mut job_id = None;
        let mut out_dir = None;
        let mut wait_s = 900u64;
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--out" => out_dir = Some(PathBuf::from(next_val(args, &mut i, "--out", USAGE)?)),
                "--wait" => {
                    wait_s = next_val(args, &mut i, "--wait", USAGE)?
                        .parse::<u64>()
                        .map_err(|_| usage_error("invalid --wait seconds", USAGE))?;
                }
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--json" => {}
                other if !other.starts_with('-') && job_id.is_none() => job_id = Some(other.to_owned()),
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let job_id = job_id.ok_or_else(|| usage_error("missing required <job_id>", USAGE))?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_watch(&store, &job_id, out_dir.as_deref(), wait_s)?;
        Ok((data, vec!["rendom farm status".into()]))
    })())
}

fn handle_run(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm run [--on PEER|any|local] [--scene FILE] [--out DIR] [--wait S] -- <cmd...>";
    env_wrap("farm run", (|| {
        let (store_arg, cfg_arg, opts) = parse_single_opts(args, USAGE)?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_run(&store, &opts)?;
        Ok((data, vec!["rendom farm status".into()]))
    })())
}

fn handle_split(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm split --scene FILE [--quality NAME] [--range A..B] [--out DIR] [--pace full|polite] [--store PATH]";
    env_wrap("farm split", (|| {
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut scene = None;
        let mut time = None;
        let mut quality = "fast".to_owned();
        let mut range = None;
        let mut out_dir = PathBuf::from("out/farm");
        let mut samples = None;
        let mut memory = true;
        let mut pace = "full".to_owned();
        let mut peers_filter = Vec::new();
        let mut block_size = 0usize;
        let mut no_local = false;
        let mut force_remote = false;
        let mut wait_s = 3600u64;
        let mut by = "owner".to_owned();
        let mut what = String::new();
        let mut priority = 0i32;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--scene" => scene = Some(PathBuf::from(next_val(args, &mut i, "--scene", USAGE)?)),
                "--time" => time = Some(PathBuf::from(next_val(args, &mut i, "--time", USAGE)?)),
                "--quality" => quality = next_val(args, &mut i, "--quality", USAGE)?.to_owned(),
                "--range" => range = Some(next_val(args, &mut i, "--range", USAGE)?.to_owned()),
                "--out" => out_dir = PathBuf::from(next_val(args, &mut i, "--out", USAGE)?),
                "--samples" => {
                    samples = Some(
                        next_val(args, &mut i, "--samples", USAGE)?
                            .parse::<u32>()
                            .map_err(|_| usage_error("invalid --samples count", USAGE))?,
                    );
                }
                "--memory" => {
                    let v = next_val(args, &mut i, "--memory", USAGE)?;
                    memory = match v {
                        "on" => true,
                        "off" => false,
                        _ => return Err(usage_error("--memory must be on or off", USAGE)),
                    };
                }
                "--pace" => {
                    let v = next_val(args, &mut i, "--pace", USAGE)?;
                    if !matches!(v, "full" | "polite") {
                        return Err(usage_error("--pace must be full or polite", USAGE));
                    }
                    pace = v.to_owned();
                }
                "--on" => {
                    for p in next_val(args, &mut i, "--on", USAGE)?.split(',') {
                        let t = p.trim();
                        if !t.is_empty() {
                            peers_filter.push(t.to_owned());
                        }
                    }
                }
                "--block" => {
                    block_size = next_val(args, &mut i, "--block", USAGE)?
                        .parse::<usize>()
                        .map_err(|_| usage_error("invalid --block integer", USAGE))?;
                }
                "--no-local" => no_local = true,
                "--force-remote" => force_remote = true,
                "--wait" => {
                    wait_s = next_val(args, &mut i, "--wait", USAGE)?
                        .parse::<u64>()
                        .map_err(|_| usage_error("invalid --wait seconds", USAGE))?;
                }
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--by" => by = next_val(args, &mut i, "--by", USAGE)?.to_owned(),
                "--what" => what = next_val(args, &mut i, "--what", USAGE)?.to_owned(),
                "--priority" => {
                    priority = next_val(args, &mut i, "--priority", USAGE)?
                        .parse::<i32>()
                        .map_err(|_| usage_error("invalid --priority integer", USAGE))?;
                }
                "--json" => {}
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let scene = scene.ok_or_else(|| usage_error("missing required --scene FILE", USAGE))?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let opts = client::SplitOptions {
            scene,
            time,
            quality,
            range,
            out_dir,
            samples,
            memory,
            pace,
            peers_filter,
            block_size,
            no_local,
            force_remote,
            wait_s,
            by,
            what,
            priority,
        };
        let data = client::cmd_split(&store, &opts)?;
        Ok((data, vec!["rendom export clip --from out/farm --out clip.mp4".into()]))
    })())
}

fn handle_stop(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm stop [<job_id> | --all [--keep-folders]] [--store PATH] [--config FILE]";
    env_wrap("farm stop", (|| {
        let mut job_id = None;
        let mut all = false;
        let mut keep_folders = false;
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--all" => all = true,
                "--keep-folders" => keep_folders = true,
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--json" => {}
                other if !other.starts_with('-') && job_id.is_none() => job_id = Some(other.to_owned()),
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_stop(store.as_ref(), job_id.as_deref(), all, keep_folders)?;
        Ok((data, vec!["rendom farm status".into()]))
    })())
}

fn handle_first(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm first <job_id> [--store PATH] [--config FILE]";
    env_wrap("farm first", (|| {
        let mut job_id = None;
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--json" => {}
                other if !other.starts_with('-') && job_id.is_none() => job_id = Some(other.to_owned()),
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let job_id = job_id.ok_or_else(|| usage_error("missing required <job_id>", USAGE))?;
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_first(store.as_ref(), &job_id)?;
        Ok((data, vec!["rendom farm status".into()]))
    })())
}

fn handle_clean(args: &[String]) -> Envelope {
    const USAGE: &str = "rendom farm clean [--max-age S] [--store PATH] [--config FILE]";
    env_wrap("farm clean", (|| {
        let mut max_age = 3600.0f64;
        let mut store_arg = None;
        let mut cfg_arg = None;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--max-age" => {
                    max_age = next_val(args, &mut i, "--max-age", USAGE)?
                        .parse::<f64>()
                        .map_err(|_| usage_error("invalid --max-age seconds", USAGE))?;
                }
                "--store" => store_arg = Some(next_val(args, &mut i, "--store", USAGE)?.to_owned()),
                "--config" => cfg_arg = Some(PathBuf::from(next_val(args, &mut i, "--config", USAGE)?)),
                "--json" => {}
                other => return Err(usage_error(format!("unknown argument \"{other}\""), USAGE)),
            }
            i += 1;
        }
        let store = client::open_configured_store(store_arg.as_deref(), cfg_arg.as_deref())?;
        let data = client::cmd_clean(store.as_ref(), max_age)?;
        Ok((data, vec!["rendom farm status".into()]))
    })())
}
