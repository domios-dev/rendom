use crate::commands::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;

#[path = "frame_cache/disk.rs"]
pub(super) mod disk;
#[path = "frame_cache/raster.rs"]
pub(super) mod raster;
#[path = "frame_cache/settings.rs"]
pub(super) mod settings;

const FILTERS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "scene path",
        default: "all scenes",
        about: "Include only entries for this scene file.",
    },
    Arg {
        name: "--older",
        value: "DAYS",
        required: false,
        unit: "days since written",
        default: "any age",
        about: "Include only entries at least this old.",
    },
];

const LIMITS: &[Arg] = &[
    Arg {
        name: "--path",
        value: "DIR",
        required: false,
        unit: "absolute path",
        default: "current",
        about: "Use this directory for playback disk cache files on the next launch.",
    },
    Arg {
        name: "--disk",
        value: "GB",
        required: false,
        unit: "decimal gigabytes",
        default: "current",
        about: "Set the disk limit for new writes. Zero disables writes.",
    },
    Arg {
        name: "--memory",
        value: "GB",
        required: false,
        unit: "decimal gigabytes",
        default: "current",
        about: "Set the memory limit for the next window. Zero disables this level.",
    },
];

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "A flag or value is invalid.",
    },
    ErrorDoc {
        code: "cache.io",
        failure: Failure::Engine,
        when: "The cache or settings could not be accessed.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["cache", "show"],
        topic: "play",
        summary: "Show playback frames and previews kept on disk.",
        usage: "rendom cache show [--scene FILE] [--older DAYS]",
        args: FILTERS,
        example: Example {
            command: "rendom cache show",
            needs_gpu: false,
            expect: "Disk path, counts, bytes and limit.",
        },
        errors: ERRORS,
        next: "Use rendom play state for the running window's levels.",
        needs_gpu: false,
        run: Action::Json(show),
    },
    Command {
        path: &["cache", "clear"],
        topic: "play",
        summary: "Clear finished playback frames and previews from disk.",
        usage: "rendom cache clear [--scene FILE] [--older DAYS]",
        args: FILTERS,
        example: Example {
            command: "rendom cache clear --older 14",
            needs_gpu: false,
            expect: "Counts and bytes removed.",
        },
        errors: ERRORS,
        next: "Use rendom cache show to see what remains.",
        needs_gpu: false,
        run: Action::Json(clear),
    },
    Command {
        path: &["cache", "limit"],
        topic: "play",
        summary: "Read or set playback cache limits and path.",
        usage: "rendom cache limit [--disk GB] [--memory GB] [--path DIR]",
        args: LIMITS,
        example: Example {
            command: "rendom cache limit",
            needs_gpu: false,
            expect: "Effective disk and memory limits.",
        },
        errors: ERRORS,
        next: "Open rendom play to apply the settings.",
        needs_gpu: false,
        run: Action::Json(limit),
    },
];

fn show(rest: &[String]) -> Envelope {
    run(&COMMANDS[0], rest, |words| filter(words, false))
}

fn clear(rest: &[String]) -> Envelope {
    run(&COMMANDS[1], rest, |words| filter(words, true))
}

fn limit(rest: &[String]) -> Envelope {
    run(&COMMANDS[2], rest, |words| {
        let path = words.get("--path").map(PathBuf::from);
        if path.as_ref().is_some_and(|path| !path.is_absolute()) {
            return Err(words.wrong("--path needs an absolute directory"));
        }
        let disk = gigabytes(words, "--disk")?;
        let memory = gigabytes(words, "--memory")?;
        let mut settings = settings::Settings::read().map_err(of_io)?;
        if path.is_some() || disk.is_some() || memory.is_some() {
            settings.path = path.or(settings.path);
            settings.disk_bytes = disk.or(settings.disk_bytes);
            settings.memory_bytes = memory.or(settings.memory_bytes);
            settings.write().map_err(of_io)?;
        }
        let disk = settings.disk();
        Ok(json!({
            "path": disk.root, "disk_limit_bytes": disk.limit,
            "memory_limit_bytes": settings.memory_limit(), "settings": settings::Settings::file(),
        }))
    })
}

fn gigabytes(words: &Words, flag: &str) -> Result<Option<u64>, Error> {
    words
        .number::<u64>(flag)?
        .map(|gb| {
            gb.checked_mul(1_000_000_000)
                .ok_or_else(|| words.wrong(format!("{flag} is too large")))
        })
        .transpose()
}

fn filter(words: &Words, clear: bool) -> Result<Value, Error> {
    let scene = words
        .get("--scene")
        .map(|path| settings::scene_id(std::path::Path::new(path)).map_err(of_io))
        .transpose()?;
    let older = words
        .number::<u64>("--older")?
        .map(|days| {
            days.checked_mul(86_400)
                .map(Duration::from_secs)
                .ok_or_else(|| words.wrong("--older is too large"))
        })
        .transpose()?;
    settings::Settings::read()
        .map_err(of_io)?
        .disk()
        .show(scene, older, clear)
        .map_err(of_io)
}

fn run(
    command: &Command,
    rest: &[String],
    operation: impl FnOnce(&Words) -> Result<Value, Error>,
) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| {
            words.exactly::<0>("no positional arguments")?;
            operation(&words).map(|value| (value, vec![]))
        }),
    }
}

pub(super) fn of_io(error: std::io::Error) -> Error {
    Error::new(
        Failure::Engine,
        "cache.io",
        error.to_string(),
        "check the cache directory and try again",
    )
}

#[path = "frame_cache/writer.rs"]
pub(super) mod writer;
