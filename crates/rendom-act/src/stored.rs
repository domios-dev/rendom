//! Immutable shot files with a manifest published last.

use crate::Play;
use crate::order::refused;
use crate::rows::{MAX_BYTES, ShotGrid, too_large};
use rendom_core::{Digest, Error, FilmTime, Name, Strikes};
use rendom_scene::{Draft, Performance, PerformanceNotes, Performed, SceneId, Snapshot};
use rendom_solid::Solid;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

fn performer() -> Digest {
    static ID: OnceLock<Digest> = OnceLock::new();
    *ID.get_or_init(|| {
        macro_rules! source {
            ($path:literal) => {
                ($path, include_bytes!($path).as_slice())
            };
        }
        Digest::of_parts([
            source!("lib.rs"),
            source!("feet.rs"),
            source!("order.rs"),
            source!("play.rs"),
            source!("rows.rs"),
            source!("stored.rs"),
            source!("walk.rs"),
            source!("../../rendom-scene/src/performance.rs"),
            source!("../../rendom-scene/src/rows.rs"),
            source!("../../rendom-scene/src/state.rs"),
            source!("../../rendom-scene/src/writers.rs"),
            source!("../../rendom-solid/src/lib.rs"),
            source!("../../rendom-solid/src/mesh.rs"),
            source!("../../rendom-solid/src/sweep.rs"),
            source!("../../rendom-solid/src/route.rs"),
            source!("../../rendom-mesh/src/skin.rs"),
            source!("../../rendom-mesh/src/retarget.rs"),
            source!("../../rendom-mesh/src/retarget/gait.rs"),
            source!("../../rendom-motion/src/operator.rs"),
            source!("../../rendom-core/src/time.rs"),
            source!("../../rendom-core/src/math.rs"),
            source!("../../../Cargo.lock"),
        ])
    })
}
const FORMAT: &str = "rendom.performance/1";
const MANIFEST: &str = "performance.json";
const LOCK: &str = ".lock";

fn writer(folder: &Path) -> Result<File, Error> {
    let fault = |error| {
        rendom_core::Error::new(
            rendom_core::Failure::Engine,
            "perform.cache_io",
            format!("{}: {error}", folder.display()),
            "check access to the performance folder",
        )
    };
    fs::create_dir_all(folder).map_err(fault)?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(folder.join(LOCK))
        .map_err(fault)?;
    file.lock().map_err(fault)?;
    Ok(file)
}

fn reader(folder: &Path) -> Result<Option<File>, String> {
    let file = match File::open(folder.join(LOCK)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    file.lock_shared().map_err(|error| error.to_string())?;
    Ok(Some(file))
}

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
    performer: Digest,
    source: Digest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    authored: Option<Digest>,
    made: Strikes,
    notes: PerformanceNotes,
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
    pub held: Vec<Name>,
    pub route_warnings: Vec<String>,
}

/// Reads a current performance if one exists, otherwise performs without publishing files.
pub fn preview(draft: Draft, solid: &Solid, folder: &Path) -> Result<Snapshot, Error> {
    preview_with(draft, solid, folder, |play| crate::require_authored(&play.draft))
}

/// Previews a script-directed draft without writing a cache.
pub fn preview_with(
    draft: Draft,
    solid: &Solid,
    folder: &Path,
    direct: impl FnOnce(&mut Play<'_>) -> Result<(), Error>,
) -> Result<Snapshot, Error> {
    let kept = folder.join("kept");
    if kept.join(MANIFEST).exists() {
        return open_kept(draft, &kept).map(|(snapshot, _)| snapshot);
    }
    let _read = reader(folder).ok();
    if let Ok(saved) = manifest(folder)
        && saved.schema == FORMAT
        && saved.performer == performer()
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
        return Ok(snapshot.with_performance_notes(saved.notes));
    }
    let mut play = Play::new(draft, solid)?;
    direct(&mut play)?;
    play.finish()
}

/// Reuses checked shot data when possible. A kept performance must agree with the inputs.
pub fn perform_cached(
    draft: Draft,
    solid: &Solid,
    folder: &Path,
) -> Result<(Snapshot, Stored), Error> {
    perform_cached_with(draft, solid, folder, |play| crate::require_authored(&play.draft))
}

/// Directs a draft on a cache miss, after its authored acts and before making the shot rows.
pub fn perform_cached_with(
    draft: Draft,
    solid: &Solid,
    folder: &Path,
    direct: impl FnOnce(&mut Play<'_>) -> Result<(), Error>,
) -> Result<(Snapshot, Stored), Error> {
    let kept = folder.join("kept");
    if kept.join(MANIFEST).exists() {
        return open_kept(draft, &kept);
    }
    let _write = writer(folder)?;
    clean_legacy_bundles(folder);
    let previous = manifest(folder)
        .ok()
        .filter(|old| old.schema == FORMAT && old.performer == performer());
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
            snapshot.with_performance_notes(old.notes.clone()),
            Stored {
                performed: 0,
                reused: old.shots.len(),
                omitted: old.notes.omitted.clone(),
                held: old.notes.held.clone(),
                route_warnings: old.notes.route_warnings.clone(),
            },
        ));
    }

    let mut play = Play::new(draft, solid)?;
    direct(&mut play)?;
    play.warn_later_routes()?;
    let grids = play.validate()?;
    let mut total = 0usize;
    let mut shots = BTreeMap::new();
    let mut manifest = Manifest {
        schema: FORMAT.into(),
        performer: performer(),
        source: play.draft.id().digest,
        authored: None,
        made: play.made.clone(),
        notes: play.notes(),
        shots: BTreeMap::new(),
    };
    let mut report = Stored {
        omitted: manifest.notes.omitted.clone(),
        held: manifest.notes.held.clone(),
        route_warnings: manifest.notes.route_warnings.clone(),
        ..Default::default()
    };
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
    clear_shots(folder, &manifest);
    Ok((snapshot.with_performance_notes(manifest.notes), report))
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
    let rest = play
        .actions
        .iter()
        .filter_map(|(name, acts)| {
            let act = acts
                .iter()
                .find(|act| act.starts < grid.end && act.writer == rendom_scene::Layer::Base)?;
            Some((name, act.entry))
        })
        .collect::<Vec<_>>();
    let mut gaze = Vec::new();
    for act in play.actions.values().flatten() {
        if let crate::play::Movement::Gaze {
            target: rendom_scene::Goal::Thing(name),
            ..
        } = &act.movement
            && act.starts < grid.end
            && act.ends > grid.first
        {
            let goal = rendom_scene::Goal::Thing(name.clone());
            let targets = grid
                .ticks()
                .map(|tick| play.gaze_target(&goal, tick))
                .collect::<Result<Vec<_>, _>>()?;
            gaze.push((&act.act.name, Digest::of(&serial(&targets)?)));
        }
    }
    let identity = (
        performer(),
        &grid.name,
        grid.first,
        grid.end,
        actions,
        channels,
        rest,
        gaze,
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
        performer: performer(),
        source: snapshot.id().digest,
        authored: (!film.scene.scripts.is_empty()).then(|| SceneId::of(0, film.scene, clock).digest),
        made,
        notes: snapshot.performance_notes().clone(),
        shots: BTreeMap::new(),
    };
    let _write = writer(folder)?;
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
    clear_shots(folder, &manifest);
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
    if saved.schema != FORMAT || saved.performer != performer()
        || saved.authored.unwrap_or(saved.source) != draft.id().digest
    {
        return Err(fault(
            "the frozen snapshot differs from the scene, clock or performer version".into(),
        ));
    }
    let shots = read_all(folder, &saved).map_err(fault)?;
    let draft = draft.with_input_digest(saved.source);
    let of = draft.id();
    draft
        .finish(Performance { of, shots }, saved.made)
        .map(|snapshot| snapshot.with_performance_notes(saved.notes))
        .map_err(|error| fault(error.to_string()))
}

fn open_kept(draft: Draft, folder: &Path) -> Result<(Snapshot, Stored), Error> {
    let _read = reader(folder).map_err(|why| stale(folder, why))?;
    let saved = manifest(folder).map_err(|why| stale(folder, why))?;
    if saved.schema != FORMAT || saved.performer != performer() || saved.source != draft.id().digest
    {
        return Err(stale(folder, "its version or scene inputs differ"));
    }
    let rows = read_all(folder, &saved).map_err(|why| stale(folder, why))?;
    let report = Stored {
        performed: 0,
        reused: rows.len(),
        omitted: saved.notes.omitted.clone(),
        held: saved.notes.held.clone(),
        route_warnings: saved.notes.route_warnings.clone(),
    };
    let of = draft.id();
    let snapshot = draft
        .finish(Performance { of, shots: rows }, saved.made)
        .map_err(|why| stale(folder, why))?;
    Ok((snapshot.with_performance_notes(saved.notes), report))
}

fn stale(folder: &Path, why: impl std::fmt::Display) -> Error {
    refused(
        "perform.kept_stale",
        format!("{}: {why}", folder.join(MANIFEST).display()),
        "remove the kept performance or run rendom act keep again for the current inputs",
    )
}

pub(crate) fn encoded_size(value: &impl Serialize) -> Result<usize, Error> {
    struct Size(usize);
    impl Write for Size {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(data.len());
            Ok(data.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut size = Size(0);
    serde_json::to_writer(&mut size, value).map_err(|why| {
        refused(
            "perform.bad_rows",
            why.to_string(),
            "check that every performance value is finite",
        )
    })?;
    Ok(size.0)
}

fn is_shot(name: &str) -> bool {
    name.strip_prefix("shot.")
        .and_then(|name| name.strip_suffix(".json"))
        .is_some_and(|digest| {
            digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
}

/// A writer holds the folder lock while it changes the manifest and discards unreferenced rows.
fn clear_shots(folder: &Path, manifest: &Manifest) {
    let named: std::collections::BTreeSet<_> = manifest.shots.values().map(Part::file).collect();
    if let Ok(entries) = fs::read_dir(folder) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && is_shot(name)
                && !named.contains(name)
                && entry.file_type().is_ok_and(|kind| kind.is_file())
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Old versions retained their staged farm bundles. Current bundles use a temporary directory.
/// Give existing uploaders a grace period and touch only files in the old generated naming scheme.
fn clean_legacy_bundles(folder: &Path) {
    let farm = folder.join("farm");
    if !fs::symlink_metadata(&farm).is_ok_and(|info| info.file_type().is_dir()) {
        return;
    }
    let (Ok(parent), Ok(real_farm)) = (folder.canonicalize(), farm.canonicalize()) else { return };
    if real_farm.parent() != Some(parent.as_path()) { return; }
    let Ok(entries) = fs::read_dir(&real_farm) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !is_shot(&format!("shot.{}.json", name.to_string_lossy()))
            || !entry.file_type().is_ok_and(|kind| kind.is_dir())
        {
            continue;
        }
        let Ok(path) = entry.path().canonicalize() else { continue };
        if path.parent() != Some(real_farm.as_path()) { continue; }
        if !fs::metadata(path.join(MANIFEST))
            .and_then(|info| info.modified())
            .ok()
            .and_then(|then| then.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(3600))
        {
            continue;
        }
        if let Ok(parts) = fs::read_dir(&path) {
            for part in parts.flatten() {
                let name = part.file_name();
                if (name == MANIFEST || is_shot(&name.to_string_lossy()))
                    && part.file_type().is_ok_and(|kind| kind.is_file())
                {
                    let _ = fs::remove_file(part.path());
                }
            }
        }
        let _ = fs::remove_dir(path);
    }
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
