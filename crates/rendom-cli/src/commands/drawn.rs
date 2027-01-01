//! Which drawn frames still show the film as it is now. No card is opened and no file is written.
//!
//! The identity of a frame needs the shader files that were compiled. Compiling asks for the card, so `rendom render`
//! writes their names into `job.json`; their content is read anew here. Another set of files would need another scene
//! or another content of one of them, and both are in the identity.

use super::{format_extension, frame_file_path, of_job, read_job_manifest, shown};
use rendom_core::{Digest, Error, FilmTime};
use rendom_jobs::{FrameRecord, OutputCheck, recorded_frames};
use rendom_render::{ENGINE, FileFormat, FrameInputs, Pictures, Quality, Way, shaders::files_now};
use rendom_scene::{Film, Scene};
use rendom_sim::Bake;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::ops::Range;
use std::path::Path;

const TRACING_ID: &str = "simple, instances, rebuild, query";

/// The identities of these frames, as the queue keeps them.
pub fn identities(
    scene: &Scene,
    time: &FilmTime,
    shaders: &[(String, Digest)],
    caches: &[Bake],
    pictures: &Pictures,
    quality: &Quality,
    frames: Range<u32>,
) -> Result<Vec<Digest>, Error> {
    let film = Film { scene, time, folder: Path::new("."), rows: None };
    film_identities(film, shaders, caches, pictures, quality, frames)
}

pub fn film_identities(
    film: Film<'_>,
    shaders: &[(String, Digest)],
    caches: &[Bake],
    pictures: &Pictures,
    quality: &Quality,
    frames: Range<u32>,
) -> Result<Vec<Digest>, Error> {
    let inputs = FrameInputs {
        frame: 0,
        scene: film.scene,
        time: film.time,
        shaders,
        quality,
        caches,
        pictures,
        engine: ENGINE,
        tracing: TRACING_ID,
    };
    inputs.identities_with_rows(film.rows, frames)
}

/// What the queue keeps of a frame: its identity, and behind it the engine that drew it. The engine is in the identity
/// as well; written out, it tells why a frame is out of date.
pub fn kept(identity: &Digest) -> Vec<u8> {
    [&identity.0[..], ENGINE.as_bytes()].concat()
}

/// Frames that another version of the engine has drawn.
#[derive(Default)]
pub struct OtherEngine {
    pub frames: Vec<u32>,
    /// The versions, as far as they are known: older programs did not write theirs.
    pub versions: BTreeSet<String>,
}

impl OtherEngine {
    /// Those among `frames` whose record names another engine.
    pub fn among(frames: &[u32], records: &HashMap<u32, FrameRecord>) -> Self {
        let mut found = Self::default();
        for frame in frames {
            let Some(record) = records.get(frame) else { continue };
            let engine = record.identity.get(size_of::<Digest>()..).unwrap_or_default();
            if engine != ENGINE.as_bytes() {
                found.frames.push(*frame);
                if let Ok(name) = std::str::from_utf8(engine)
                    && !name.is_empty()
                {
                    found.versions.insert(name.to_owned());
                }
            }
        }
        found.frames.sort_unstable();
        found
    }

    /// Says how many and what to do; empty when there are none.
    pub fn words(&self) -> String {
        if self.frames.is_empty() {
            return String::new();
        }
        let versions: Vec<&str> = self.versions.iter().map(String::as_str).collect();
        let theirs = match versions[..] {
            [] => "an earlier one".to_owned(),
            _ => versions.join(", "),
        };
        format!(
            "{} of the frames out of date were drawn by another version of the engine ({theirs}; this program is {ENGINE}). \
             This program draws them anew. To finish the film as it was begun, render with the program that began it; \
             `rendom doctor` names the version of a program",
            self.frames.len(),
        )
    }

    pub fn json(&self) -> Value {
        json!({
            "count": self.frames.len(),
            "ranges": ranges(&self.frames),
            "versions": self.versions,
            "this_program": ENGINE,
        })
    }
}

/// The frames of a range, sorted by what a render would do with them, as the queue does it.
#[derive(Default)]
pub struct Drawn {
    pub up_to_date: Vec<u32>,
    pub out_of_date: Vec<u32>,
    pub missing: Vec<u32>,
    /// Those of `out_of_date` that another engine drew.
    pub other_engine: OtherEngine,
}

impl Drawn {
    pub fn look(
        scene: &Scene,
        scene_file: &Path,
        time: &FilmTime,
        quality: &Quality,
        frames: Range<u32>,
        out_dir: &Path,
        job_dir: &Path,
    ) -> Result<Self, Error> {
        let mut drawn = Self::default();
        let records = recorded_frames(job_dir).map_err(of_job)?;
        let manifest = read_job_manifest(job_dir).unwrap_or_default();
        let names = manifest["shaders"].as_array();
        // Without the names an older program has drawn all of them.
        let own = match names {
            _ if records.is_empty() => Vec::new(),
            None => Vec::new(),
            Some(names) => {
                let names = names.iter().filter_map(Value::as_str).map(str::to_owned);
                let folder = scene_file.parent().unwrap_or(Path::new("."));
                let shaders = files_now(folder, names);
                // Without a bake that belongs to the scene no frame of it is good.
                let baked = match quality.way {
                    Way::Full | Way::Fast => rendom_sim::open(scene, time, folder),
                    // it shows what lies there
                    Way::Clay | Way::Raw => rendom_sim::open_as_it_is(scene, time, folder),
                };
                match baked {
                    // a missing picture is told by whoever draws; until then no frame that shows it is good
                    Ok(baked) => match Pictures::open(scene, folder) {
                        Ok(pictures) => identities(scene, time, &shaders, baked.bakes(), &pictures, quality, frames.clone())?,
                        Err(_) => Vec::new(),
                    },
                    Err(error) if error.code.starts_with("cache.") => Vec::new(),
                    Err(error) => return Err(error),
                }
            }
        };
        for (i, frame) in frames.enumerate() {
            let list = match records.get(&frame) {
                None => &mut drawn.missing,
                Some(record) if own.get(i).is_none_or(|own| kept(own) != record.identity) => &mut drawn.out_of_date,
                Some(_) => match verify_existing_frame(out_dir, frame, quality.file) {
                    OutputCheck::Valid => &mut drawn.up_to_date,
                    OutputCheck::Missing(_) => &mut drawn.missing,
                },
            };
            list.push(frame);
        }
        drawn.other_engine = OtherEngine::among(&drawn.out_of_date, &records);
        Ok(drawn)
    }

    /// Frames that a render would draw.
    pub fn to_draw(&self) -> usize {
        self.out_of_date.len() + self.missing.len()
    }

    /// `192 frames up to date, 96 out of date (0f..96f), 0 missing`, and what another engine has drawn.
    pub fn words(&self) -> String {
        let of = |list: &[u32]| match list {
            [] => String::new(),
            list => format!(" ({})", in_words(list)),
        };
        let mut words = format!(
            "{} frames up to date, {} out of date{}, {} missing{}",
            self.up_to_date.len(),
            self.out_of_date.len(),
            of(&self.out_of_date),
            self.missing.len(),
            of(&self.missing),
        );
        if !self.other_engine.frames.is_empty() {
            words += &format!(". {}", self.other_engine.words());
        }
        words
    }

    pub fn json(&self) -> Value {
        let one = |list: &[u32]| json!({"count": list.len(), "ranges": ranges(list)});
        json!({
            "up_to_date": one(&self.up_to_date),
            "out_of_date": one(&self.out_of_date),
            "missing": one(&self.missing),
            "by_another_engine": self.other_engine.json(),
        })
    }
}

/// Frame numbers, in order, as ranges that `--range` takes: `0f..96f`, without the last one.
pub fn ranges(frames: &[u32]) -> Vec<String> {
    let mut all: Vec<Range<u32>> = Vec::new();
    for &frame in frames {
        match all.last_mut() {
            Some(last) if last.end == frame => last.end += 1,
            _ => all.push(frame..frame + 1),
        }
    }
    all.into_iter().map(|one| format!("{}f..{}f", one.start, one.end)).collect()
}

/// The first few ranges of a sentence.
pub fn in_words(frames: &[u32]) -> String {
    const SHOWN: usize = 6;
    let all = ranges(frames);
    match all.len() {
        0..=SHOWN => all.join(", "),
        count => format!("{} and {} more ranges", all[..SHOWN].join(", "), count - SHOWN),
    }
}

/// Checks that a previously recorded frame file is present, non-empty, and starts with valid
/// PNG or OpenEXR magic bytes.
pub fn verify_existing_frame(out_dir: &Path, frame: u32, format: FileFormat) -> OutputCheck {
    let path = frame_file_path(out_dir, frame, format);
    let Ok(meta) = std::fs::metadata(&path) else {
        return OutputCheck::Missing(format!("{} is missing on disk", shown(&path)));
    };
    if !meta.is_file() || meta.len() < 8 {
        return OutputCheck::Missing(format!("{} is empty or not a regular file", shown(&path)));
    }
    let Ok(mut f) = std::fs::File::open(&path) else {
        return OutputCheck::Missing(format!("{} cannot be opened", shown(&path)));
    };
    let mut magic = [0u8; 8];
    if f.read_exact(&mut magic).is_err() {
        return OutputCheck::Missing(format!("{} is truncated", shown(&path)));
    }
    let magic_ok = match format {
        FileFormat::Png8Fast | FileFormat::Png16Small => {
            magic == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        }
        FileFormat::Exr => magic[..4] == [0x76, 0x2F, 0x31, 0x01],
    };
    if !magic_ok {
        return OutputCheck::Missing(format!(
            "{} does not have a valid {} header",
            shown(&path),
            format_extension(format)
        ));
    }
    OutputCheck::Valid
}
