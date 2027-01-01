//! Immutable shot files with a manifest published last.

use crate::Play;
use crate::order::refused;
use crate::rows::{MAX_BYTES, ShotGrid, too_large};
use rendom_core::{Digest, Error, FilmTime, Name, Strikes};
use rendom_scene::{Draft, Performance, Performed, Snapshot};
use rendom_solid::Solid;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const PERFORMER: u32 = 1;
const FORMAT: &str = "rendom.performance/1";
const MANIFEST: &str = "performance.json";
static WRITE: Mutex<()> = Mutex::new(());

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sealed<T> {
    digest: Digest,
    data: T,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    performer: u32,
    source: Digest,
    made: Strikes,
    omitted: Vec<Name>,
    shots: BTreeMap<Name, Part>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    key: Digest,
    digest: Digest,
    length: usize,
}

impl Part {
    fn file(&self) -> String {
        format!("shot.{}.json", self.digest)
    }
}

/// The local performance folder for one scene file in its own directory.
pub fn home(scene: &Path) -> PathBuf {
    let name = scene.file_name().unwrap_or_default().to_string_lossy();
    let folder = scene.parent().unwrap_or_else(|| Path::new("."));
    folder
        .join(".rendom")
        .join("performance")
        .join(Digest::of(name.as_bytes()).to_string())
}

#[derive(Debug, Default)]
pub struct Stored {
    /// Shot row grids actually sampled.
    pub performed: usize,
    /// Shot row files reused.
    pub reused: usize,
    /// Names omitted by the solid query during route planning.
    pub omitted: Vec<Name>,
}

/// Reads a current performance if one exists, otherwise performs without publishing files.
pub fn preview(draft: Draft, solid: &Solid, folder: &Path) -> Result<Snapshot, Error> {
    let kept = folder.join("kept");
    if kept.join(MANIFEST).exists() {
        return open_kept(draft, &kept).map(|(snapshot, _)| snapshot);
    }
    if let Ok(saved) = manifest(folder)
        && saved.schema == FORMAT
        && saved.performer == PERFORMER
        && saved.source == draft.id().digest
        && let Ok(shots) = read_all(folder, &saved)
        && let Ok(snapshot) = draft.clone().finish(
            Performance {
                of: draft.id(),
                shots,
            },
            saved.made,
        )
    {
        return Ok(snapshot);
    }
    crate::perform(draft, solid)
}

/// Reuses checked shot data when possible. A kept performance must agree with the inputs.
pub fn perform_cached(
    draft: Draft,
    solid: &Solid,
    folder: &Path,
) -> Result<(Snapshot, Stored), Error> {
    let kept = folder.join("kept");
    if kept.join(MANIFEST).exists() {
        return open_kept(draft, &kept);
    }
    let previous = manifest(folder)
        .ok()
        .filter(|old| old.schema == FORMAT && old.performer == PERFORMER);
    if let Some(old) = &previous
        && old.source == draft.id().digest
        && let Ok(rows) = read_all(folder, old)
        && let Ok(snapshot) = draft.clone().finish(
            Performance {
                of: draft.id(),
                shots: rows,
            },
            old.made.clone(),
        )
    {
        return Ok((
            snapshot,
            Stored {
                performed: 0,
                reused: old.shots.len(),
                omitted: old.omitted.clone(),
            },
        ));
    }

    crate::require_authored(&draft)?;
    let play = Play::new(draft, solid)?;
    let grids = play.validate()?;
    let mut total = 0usize;
    let mut shots = BTreeMap::new();
    let mut manifest = Manifest {
        schema: FORMAT.into(),
        performer: PERFORMER,
        source: play.draft.id().digest,
        made: play.made.clone(),
        omitted: play.left_out.iter().cloned().collect(),
        shots: BTreeMap::new(),
    };
    let mut report = Stored {
        omitted: manifest.omitted.clone(),
        ..Default::default()
    };
    let _write = WRITE.lock().expect("performance writer lock");
    for grid in grids {
        let key = shot_key(&play, &grid)?;
        let old = previous
            .as_ref()
            .and_then(|previous| previous.shots.get(&grid.name));
        let cached = old.filter(|part| part.key == key).and_then(|part| {
            (part.length <= MAX_BYTES.saturating_sub(total))
                .then(|| read_part(folder, part).ok())
                .flatten()
        });
        let (window, part) = if let (Some(window), Some(part)) = (cached, old) {
            report.reused += 1;
            (
                window,
                Part {
                    key,
                    digest: part.digest,
                    length: part.length,
                },
            )
        } else {
            let window = play.window(&grid)?;
            let bytes = serial(&window)?;
            too_large(total.saturating_add(bytes.len()), &play.actions)?;
            let part = Part {
                key,
                digest: Digest::of(&bytes),
                length: bytes.len(),
            };
            rendom_cache::put(&folder.join(part.file()), &bytes)?;
            report.performed += 1;
            (window, part)
        };
        total += part.length;
        shots.insert(grid.name.clone(), Arc::new(window));
        manifest.shots.insert(grid.name, part);
    }
    let id = play.draft.id();
    let snapshot = play
        .draft
        .finish(Performance { of: id, shots }, play.made)?;
    put_manifest(folder, &manifest)?;
    Ok((snapshot, report))
}

fn shot_key(play: &Play<'_>, grid: &ShotGrid) -> Result<Digest, Error> {
    let actions: Vec<_> = play
        .actions
        .values()
        .flatten()
        .filter(|act| act.starts < grid.end)
        .map(|act| (&act.act, act.starts, act.ends, &act.movement))
        .collect();
    let channels: Vec<_> = play
        .channels
        .iter()
        .map(|(name, shots)| (name, &shots[&grid.name]))
        .collect();
    let identity = (
        PERFORMER, &grid.name, grid.first, grid.end, actions, channels,
    );
    Ok(Digest::of(&serial(&identity)?))
}

/// Writes a pinned performance or a frozen farm performance to the chosen folder.
/// The scene and source clock must still be sent through the ordinary asset bundle.
pub fn freeze(snapshot: &Snapshot, clock: &FilmTime, folder: &Path) -> Result<Vec<PathBuf>, Error> {
    let film = snapshot.film();
    let made = Strikes(
        film.time
            .strikes
            .0
            .iter()
            .filter(|(name, _)| !clock.strikes.0.contains_key(*name))
            .map(|(name, tick)| (name.clone(), *tick))
            .collect(),
    );
    let mut manifest = Manifest {
        schema: FORMAT.into(),
        performer: PERFORMER,
        source: snapshot.id().digest,
        made,
        omitted: Vec::new(),
        shots: BTreeMap::new(),
    };
    let _write = WRITE.lock().expect("performance writer lock");
    let mut files = Vec::new();
    let mut total = 0usize;
    if let Some(rows) = film.rows {
        for (name, window) in &rows.shots {
            let bytes = serial(window.as_ref())?;
            total = total.saturating_add(bytes.len());
            too_large(total, &BTreeMap::new())?;
            let digest = Digest::of(&bytes);
            let part = Part {
                key: digest,
                digest,
                length: bytes.len(),
            };
            let path = folder.join(part.file());
            rendom_cache::put(&path, &bytes)?;
            files.push(path);
            manifest.shots.insert(name.clone(), part);
        }
    }
    put_manifest(folder, &manifest)?;
    files.push(folder.join(MANIFEST));
    Ok(files)
}

/// Opens a farm snapshot. Farm workers always use this path for performance data.
pub fn open_frozen(draft: Draft, folder: &Path) -> Result<Snapshot, Error> {
    let fault = |message| {
        refused(
            "perform.wrong_snapshot",
            message,
            "freeze and send a new snapshot from the source scene",
        )
    };
    if !folder.join(MANIFEST).is_file() {
        return Err(refused(
            "perform.no_snapshot",
            format!("no frozen performance at {}", folder.display()),
            "submit the scene with its frozen snapshot",
        ));
    }
    let saved = manifest(folder).map_err(|error| fault(error.to_string()))?;
    if saved.schema != FORMAT || saved.performer != PERFORMER || saved.source != draft.id().digest {
        return Err(fault(
            "the frozen snapshot differs from the scene, clock or performer version".into(),
        ));
    }
    let shots = read_all(folder, &saved).map_err(fault)?;
    let of = draft.id();
    draft
        .finish(Performance { of, shots }, saved.made)
        .map_err(|error| fault(error.to_string()))
}

fn open_kept(draft: Draft, folder: &Path) -> Result<(Snapshot, Stored), Error> {
    let saved = manifest(folder).map_err(|why| stale(folder, why))?;
    if saved.schema != FORMAT || saved.source != draft.id().digest {
        return Err(stale(folder, "its version or scene inputs differ"));
    }
    let rows = read_all(folder, &saved).map_err(|why| stale(folder, why))?;
    let report = Stored {
        performed: 0,
        reused: rows.len(),
        omitted: saved.omitted,
    };
    let of = draft.id();
    let snapshot = draft
        .finish(Performance { of, shots: rows }, saved.made)
        .map_err(|why| stale(folder, why))?;
    Ok((snapshot, report))
}

fn stale(folder: &Path, why: impl std::fmt::Display) -> Error {
    refused(
        "perform.kept_stale",
        format!("{}: {why}", folder.join(MANIFEST).display()),
        "remove the kept performance or run rendom act keep again for the current inputs",
    )
}

fn serial(value: &impl Serialize) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|why| {
        refused(
            "perform.bad_rows",
            why.to_string(),
            "check that every performance value is finite",
        )
    })
}

fn put_manifest(folder: &Path, manifest: &Manifest) -> Result<(), Error> {
    let sealed = Sealed {
        digest: Digest::of(&serial(manifest)?),
        data: manifest,
    };
    rendom_cache::put(&folder.join(MANIFEST), &serial(&sealed)?)
}

fn manifest(folder: &Path) -> Result<Manifest, String> {
    let bytes = read_bounded(&folder.join(MANIFEST), MAX_BYTES)?;
    let sealed: Sealed<Manifest> =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if Digest::of(&serial(&sealed.data).map_err(|error| error.to_string())?) != sealed.digest {
        return Err("the manifest digest differs from its contents".into());
    }
    Ok(sealed.data)
}

fn read_all(folder: &Path, manifest: &Manifest) -> Result<BTreeMap<Name, Arc<Performed>>, String> {
    let total = manifest
        .shots
        .values()
        .fold(0usize, |total, part| total.saturating_add(part.length));
    if total > MAX_BYTES {
        return Err(format!(
            "stored performance declares {total} bytes, above the {MAX_BYTES} byte limit"
        ));
    }
    manifest
        .shots
        .iter()
        .map(|(name, part)| Ok((name.clone(), Arc::new(read_part(folder, part)?))))
        .collect()
}

fn read_part(folder: &Path, part: &Part) -> Result<Performed, String> {
    let path = folder.join(part.file());
    let bytes = read_bounded(&path, part.length)?;
    if bytes.len() != part.length || Digest::of(&bytes) != part.digest {
        return Err(format!("{} is damaged", path.display()));
    }
    serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()))
}

fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let error = |why: std::io::Error| format!("{}: {why}", path.display());
    let file = std::fs::File::open(path).map_err(error)?;
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(error)?;
    if bytes.len() > limit {
        return Err(format!("{} exceeds its {limit} byte limit", path.display()));
    }
    Ok(bytes)
}
