//! `rendom watch`: draws a still again after each save.
//!
//! It takes the words of `rendom frame` and goes the same way for each picture, so a picture is the one that
//! `rendom frame` would write. Only the start is paid once: the program, the card and its shaders stay.

use crate::commands::shown;
use crate::still::{self, Asked, Kept};
use crate::table::{Action, Arg, Command, Example, FRAME_ERRORS};
use rendom_core::{Envelope, Error, Failure};
use rendom_render::Quality;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// Between two looks at the files.
pub(crate) const PAUSE: Duration = Duration::from_millis(15);
/// An editor may write a file in several steps. A mistake counts only if nothing more is written for so long.
pub(crate) const SETTLE: Duration = Duration::from_millis(120);

pub const COMMANDS: &[Command] = &[Command {
    path: &["watch"],
    topic: "looking",
    summary: "Redraw a still after each save.",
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
            about: "Stop after N answers (errors count as answers; next save retries). Otherwise Ctrl+C stops it.",
        },
        Arg {
            name: "--scene",
            value: "FILE",
            required: false,
            unit: "path",
            default: "scene.json in this folder",
            about: "Scene JSON watched with its clock, tables, models, shaders, and pictures.",
        },
        Arg {
            name: "--time",
            value: "FILE",
            required: false,
            unit: "path",
            default: "clock.json beside --scene, else time.json there",
            about: "Film time file.",
        },
        Arg {
            name: "--quality",
            value: "NAME",
            required: false,
            unit: "quality preset name",
            default: Quality::CLAY,
            about: "Quality preset (shapes first for instant feedback).",
        },
        Arg {
            name: "--samples",
            value: "N",
            required: false,
            unit: "count (>= 1)",
            default: "from --quality",
            about: "Override samples per pixel.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.png)",
            default: "out/f_NNNNN.png",
            about: "Output image, overwritten on each save.",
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
        expect: "One JSON line per picture like rendom frame, plus data.picture, data.saved, and data.since_save_ms.",
    },
    // a mistake is one line, and the next save is drawn; only wrong words end the program
    errors: FRAME_ERRORS,
    next: "Keep data.file open while editing; draw the clean still with rendom frame.",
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

pub(crate) type Stamp = Option<(SystemTime, u64)>;

/// The files that a film is made of, by their folders: a folder is listed once, and that is many times quicker than to
/// ask for each file. Names are kept in small letters, for Windows takes both spellings for one file.
pub(crate) struct Files {
    folders: HashMap<PathBuf, HashMap<OsString, (PathBuf, Stamp)>>,
    shading: BTreeSet<PathBuf>,
}

/// Time and size of what lies in a folder.
fn list(folder: &Path) -> impl Iterator<Item = (OsString, Stamp)> {
    let folder = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
    std::fs::read_dir(folder).into_iter().flatten().flatten().map(|file| {
        let about = file.metadata().ok();
        (file.file_name(), about.and_then(|about| Some((about.modified().ok()?, about.len()))))
    })
}

impl Files {
    /// As they are now. `shaders` are those of the last good picture.
    pub(crate) fn now(asked: &Asked, shaders: &[PathBuf]) -> Self {
        Self::from_paths(&asked.scenes, asked.time.as_deref(), shaders)
    }

    /// Watches one scene, its optional explicit time file, and its shaders.
    pub(crate) fn for_film(scene: &Path, time: Option<&Path>, shaders: &[PathBuf]) -> Self {
        Self::from_paths(std::slice::from_ref(&scene.to_path_buf()), time, shaders)
    }

    fn from_paths(scenes: &[PathBuf], time: Option<&Path>, shaders: &[PathBuf]) -> Self {
        let mut all: BTreeSet<PathBuf> = shaders.iter().cloned().collect();
        if let Some(time) = time {
            all.insert(time.to_path_buf());
        }
        for scene in scenes {
            let folder = scene.parent().unwrap_or(Path::new("."));
            all.insert(scene.clone());
            all.extend(["clock.json", "time.json"].map(|name| folder.join(name)));
            // a scene in the middle of a mistake names nothing, but it is followed itself
            let text = std::fs::read_to_string(scene).unwrap_or_default();
            if let Ok(value) = serde_json::from_str(text.trim_start_matches('\u{feff}')) {
                named(&value, folder, &mut all);
                for script in value["scripts"].as_array().into_iter().flatten() {
                    let file = script.as_str().or_else(|| script["file"].as_str());
                    if let Some(file) = file.filter(|file| rendom_scene::path_fault(file).is_none()) {
                        all.insert(folder.join(file));
                    }
                }
            }
        }
        let mut folders: HashMap<PathBuf, HashMap<OsString, (PathBuf, Stamp)>> = HashMap::new();
        let mut shading = BTreeSet::new();
        for path in all {
            let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else { continue };
            let folder = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
            if is_slang(name) {
                shading.insert(folder.to_owned());
            }
            let name = name.to_ascii_lowercase();
            folders.entry(folder.to_owned()).or_default().insert(name, (path, None));
        }
        for (folder, own) in &mut folders {
            // what a shader includes most often lies beside it; so a new file mends a picture that failed
            let shading = shading.contains(folder);
            for (name, stamp) in list(folder) {
                let small = name.to_ascii_lowercase();
                match own.get_mut(&small) {
                    Some(file) => file.1 = stamp,
                    None if shading && is_slang(&name) => {
                        own.insert(small, (folder.join(name), stamp));
                    }
                    None => {}
                }
            }
        }
        Self { folders, shading }
    }

    /// Adds source and include paths without consuming changes the watcher has already observed.
    pub(crate) fn follow_paths(&mut self, paths: &[PathBuf]) {
        let added = Self::from_paths(&[], None, paths);
        self.shading.extend(added.shading);
        for (folder, paths) in added.folders {
            let existing = self.folders.entry(folder).or_default();
            for (name, value) in paths {
                existing.entry(name).or_insert(value);
            }
        }
    }

    /// Those that have changed since, as they are now.
    pub(crate) fn changed(&self) -> Vec<(PathBuf, Stamp)> {
        let mut changed = Vec::new();
        for (folder, own) in &self.folders {
            let mut there = 0;
            for (name, stamp) in list(folder) {
                let Some((path, old)) = own.get(&name.to_ascii_lowercase()) else {
                    if self.shading.contains(folder) && is_slang(&name) {
                        changed.push((folder.join(name), stamp));
                    }
                    continue;
                };
                there += usize::from(old.is_some());
                if *old != stamp {
                    changed.push((path.clone(), stamp));
                }
            }
            if there < own.values().filter(|(_, old)| old.is_some()).count() {
                // rare: a file is gone
                let left: HashSet<OsString> = list(folder).map(|(name, _)| name.to_ascii_lowercase()).collect();
                let gone = own.iter().filter(|(name, (_, old))| old.is_some() && !left.contains(*name));
                changed.extend(gone.map(|(_, (path, _))| (path.clone(), None)));
            }
        }
        changed.sort();
        changed
    }
}

fn is_slang(name: &OsStr) -> bool {
    Path::new(name).extension().is_some_and(|ending| ending == "slang")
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
    rendom_scene::keep_tables();
    let mut kept = Kept::default();
    // what was saved for this picture, and when
    let mut saved: (Vec<String>, Option<SystemTime>) = Default::default();
    let mut number = 0;
    loop {
        // before anything is read: what is saved while it draws belongs to the next picture
        let files = Files::now(&asked, &kept.shaders);
        let answer = still::draw_on(&asked, &mut kept);
        if answer.is_err() {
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
