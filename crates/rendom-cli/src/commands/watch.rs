//! `rendom watch`: draws a still again after each save.
//!
//! It takes the words of `rendom frame` and goes the same way for each picture, so a picture is the one that
//! `rendom frame` would write. Only the start is paid once: the program, the card and its shaders stay.

use crate::commands::shown;
use crate::still::{self, Asked};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_gpu::Device;
use rendom_render::Quality;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// Between two looks at the files.
const PAUSE: Duration = Duration::from_millis(15);
/// An editor may write a file in several steps. A mistake counts only if nothing more is written for so long.
const SETTLE: Duration = Duration::from_millis(120);

pub const COMMANDS: &[Command] = &[Command {
    path: &["watch"],
    topic: "looking",
    summary: "Draw the still again after each save.",
    usage: "rendom watch --at TIME [--pictures N] [any argument of rendom frame]",
    args: &[
        Arg {
            name: "--at",
            value: "TIME",
            required: true,
            unit: "frame (20f), seconds (1.5), or strike (box.hit+0.2)",
            default: "none (required)",
            about: "Moment to draw; several as in rendom frame.",
        },
        Arg {
            name: "--pictures",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "no end",
            about: "End after so many answers, mistakes among them. Without it stop the program with Ctrl+C.",
        },
        Arg {
            name: "--scene",
            value: "FILE",
            required: false,
            unit: "path",
            default: "scene.json in this folder",
            about: "Scene JSON file. It is followed, with its clock and all files it names: tables, models, shaders, pictures.",
        },
        Arg {
            name: "--time",
            value: "FILE",
            required: false,
            unit: "path",
            default: "clock.json beside --scene, else time.json there",
            about: "Times of the film.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: Quality::CLAY,
            about: "As in rendom frame, but first shapes alone: a moved thing is seen at once.",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "from --quality",
            about: "Fewer samples answer sooner, with more grain.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.png)",
            default: "out/f_NNNNN.png",
            about: "The picture, written over each time: a viewer that follows the file shows the newest one.",
        },
        Arg {
            name: "--linear",
            value: "FILE",
            required: false,
            unit: "path (.exr)",
            default: "none (off)",
            about: "As in rendom frame.",
        },
    ],
    example: Example {
        command: "rendom watch --at 0f --pictures 1 --out out/watch.png",
        needs_gpu: true,
        expect: "One JSON line for each picture, like that of rendom frame, with data.picture (its number), data.saved (files that changed) and data.since_save_ms.",
    },
    errors: &[
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "A word is unknown or --at is missing. All other mistakes are one line, and the next save is drawn.",
        },
    ],
    next: "Keep the picture open in a viewer and save the scene; make the final still with rendom frame.",
    needs_gpu: true,
    run: Action::Json(run),
}];

fn envelope(result: Result<(Value, Vec<String>), Error>) -> Envelope {
    Envelope { command: "watch".into(), result }
}

/// The words of `rendom frame`, and how many answers are wanted.
fn read(words: &[String]) -> Result<(Asked, Option<u32>), Error> {
    let mut rest = words.to_vec();
    let mut wanted = None;
    if let Some(at) = rest.iter().position(|word| word == "--pictures") {
        let number = rest.get(at + 1).and_then(|n| n.parse().ok()).filter(|n| *n >= 1);
        let number: u32 = number.ok_or_else(|| {
            Error::new(Failure::Usage, "cli.usage", "--pictures needs a number from 1 on", COMMANDS[0].usage)
        })?;
        wanted = Some(number);
        rest.drain(at..at + 2);
    }
    if !rest.iter().any(|word| word == "--quality") {
        rest.extend(["--quality".into(), Quality::CLAY.into()]);
    }
    let asked = Asked::read(&rest).map_err(|mut error| {
        error.next = COMMANDS[0].usage.into();
        error
    })?;
    Ok((asked, wanted))
}

type Stamp = Option<(SystemTime, u64)>;

/// Time and size of each of these files, `None` if it is not there. A folder is listed once: that is many times quicker
/// than to ask for each file.
fn stamps(paths: impl IntoIterator<Item = PathBuf>) -> BTreeMap<PathBuf, Stamp> {
    let mut folders: BTreeMap<PathBuf, BTreeMap<OsString, PathBuf>> = BTreeMap::new();
    let mut all = BTreeMap::new();
    for path in paths {
        if let (Some(folder), Some(name)) = (path.parent(), path.file_name()) {
            // Windows takes both spellings for one file
            folders.entry(folder.to_owned()).or_default().insert(name.to_ascii_lowercase(), path.clone());
        }
        all.insert(path, None);
    }
    for (folder, names) in folders {
        let folder = if folder.as_os_str().is_empty() { PathBuf::from(".") } else { folder };
        for file in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            let Some(path) = names.get(&file.file_name().to_ascii_lowercase()) else { continue };
            let about = file.metadata().ok();
            all.insert(path.clone(), about.and_then(|about| Some((about.modified().ok()?, about.len()))));
        }
    }
    all
}

/// The files that a film is made of.
struct Files(BTreeMap<PathBuf, Stamp>);

impl Files {
    /// As they are now. `shaders` are those of the last good picture.
    fn now(asked: &Asked, shaders: &[PathBuf]) -> Self {
        let mut all: BTreeSet<PathBuf> = shaders.iter().cloned().collect();
        all.extend(asked.time.clone());
        for scene in &asked.scenes {
            let folder = scene.parent().unwrap_or(Path::new("."));
            all.insert(scene.clone());
            all.extend(["clock.json", "time.json"].map(|name| folder.join(name)));
            // a scene in the middle of a mistake names nothing, but it is followed itself
            let text = std::fs::read_to_string(scene).unwrap_or_default();
            if let Ok(value) = serde_json::from_str(text.trim_start_matches('\u{feff}')) {
                named(&value, folder, &mut all);
            }
        }
        // what a shader includes most often lies beside it; so a new file mends a picture that failed
        let slang = |path: &PathBuf| path.extension().is_some_and(|ending| ending == "slang");
        let folders: BTreeSet<PathBuf> = all.iter().filter(|path| slang(path)).filter_map(|path| Some(path.parent()?.to_owned())).collect();
        for folder in folders {
            let beside = std::fs::read_dir(folder).into_iter().flatten().flatten();
            all.extend(beside.map(|file| file.path()).filter(slang));
        }
        Self(stamps(all))
    }

    /// Those that have changed since, as they are now.
    fn changed(&self) -> Vec<(PathBuf, Stamp)> {
        let now = stamps(self.0.keys().cloned());
        now.into_iter().filter(|(path, own)| self.0.get(path) != Some(own)).collect()
    }
}

/// Every text in the scene that is the name of a file beside it.
fn named(value: &Value, folder: &Path, all: &mut BTreeSet<PathBuf>) {
    match value {
        Value::String(name) if name.contains('.') && name.len() < 260 => {
            let path = folder.join(name);
            if path.is_file() {
                all.insert(path);
            }
        }
        Value::Array(list) => list.iter().for_each(|value| named(value, folder, all)),
        Value::Object(map) => map.values().for_each(|value| named(value, folder, all)),
        _ => {}
    }
}

fn run(words: &[String]) -> Envelope {
    let (asked, wanted) = match read(words) {
        Ok(read) => read,
        Err(error) => return envelope(Err(error)),
    };
    let mut gpu: Option<Device> = None;
    let mut shaders = Vec::new();
    // what was saved for this picture, and when
    let mut saved: (Vec<String>, Option<SystemTime>) = Default::default();
    let mut number = 0;
    loop {
        // before anything is read: what is saved while it draws belongs to the next picture
        let files = Files::now(&asked, &shaders);
        let mut open = || match &gpu {
            Some(gpu) => Ok(gpu.clone()),
            None => {
                let own = still::open_card()?;
                gpu = Some(own.clone());
                Ok(own)
            }
        };
        let mut own = Vec::new();
        let answer = still::draw_on(&asked, &mut open, &mut own);
        if answer.is_ok() {
            shaders = own;
        } else {
            let begun = Instant::now();
            while begun.elapsed() < SETTLE && files.changed().is_empty() {
                std::thread::sleep(PAUSE);
            }
        }
        // half a file is no mistake
        if answer.is_ok() || files.changed().is_empty() {
            number += 1;
            let answer = answer.map(|mut data| {
                data["picture"] = json!(number);
                data["saved"] = json!(saved.0);
                let since = saved.1.and_then(|at| at.elapsed().ok());
                data["since_save_ms"] = json!(since.map(|since| since.as_secs_f64() * 1e3));
                (data, Vec::new())
            });
            let lost = answer.as_ref().is_err_and(|error| error.code == "gpu.device_lost");
            let answer = envelope(answer);
            if lost || Some(number) == wanted {
                return answer;
            }
            let mut out = std::io::stdout().lock();
            if writeln!(out, "{}", answer.to_json()).and_then(|()| out.flush()).is_err() {
                // nobody reads any more
                return answer;
            }
        }
        let changed = loop {
            let changed = files.changed();
            if !changed.is_empty() {
                break changed;
            }
            std::thread::sleep(PAUSE);
        };
        let newest = changed.iter().filter_map(|(_, own)| Some(own.as_ref()?.0)).max();
        saved = (changed.iter().map(|(path, _)| shown(path)).collect(), newest);
    }
}
