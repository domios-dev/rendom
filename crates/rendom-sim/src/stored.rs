//! What a bake leaves on the disk, and whether it belongs to a scene.
//!
//! ```text
//! baked/crash/bake.json                      the manifest; written last, so without it nothing counts
//! baked/crash/tower_wall.000.5f1c0b7a.bake   one object, one second: a cache of `rendom-cache`
//! baked/crash/000.5f1c0b7a.state             all pieces at the end of that second; written last of it
//! baked/crash/005.77aa01f2.world             the engine at the end of the newest second, to go on from
//! baked/crash/tower_wall.hits.1c09be77.rtab  where, when and how hard its stones hit: a table for dust and sparks
//! baked/crash/tower_wall.000.5f1c0b7a.hits   the same of one second, to go on from
//! baked/crash/field.91ab23cd.grid            the distance field they fell on
//! baked/crash/field.json                     what it was sampled from
//! ```
//!
//! The part of a name before its ending is the digest of all that the second was made from.

use crate::plan::{Plan, Simulation, simulations, words};
use crate::STRETCH;
use rendom_cache::Reader;
use rendom_core::math::Vec3;
use rendom_core::{Column, Digest, Error, Failure, FilmTime, Name, Strikes, Tick};
use rendom_motion::{Places, Stored};
use rendom_scene::{Scene, state_at};
use rendom_shader::{engine_path, read_file};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The schema of a manifest.
pub const SCHEMA: &str = "rendom.bake/1";
/// The folder beside the scene that holds all bakes.
pub const FOLDER: &str = "baked";
/// The name of the record of the distance field, for whoever bakes on.
pub const FIELD: &str = "field.json";
/// The name of a manifest.
pub const MANIFEST: &str = "bake.json";
/// So many moments stay in memory: all samples of a frame are asked by more than one.
const KEPT: usize = 34;

/// The distance field a simulation was made with, and what it was sampled from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// The shader files with their content.
    pub files: Vec<(String, Digest)>,
    /// The box that was sampled.
    pub space: [Vec3; 2],
    /// The size of the stones it was made for.
    pub stone: f32,
    /// The moment and the tracks, if the function asks for them.
    pub moment: Option<(Tick, BTreeMap<Name, f32>)>,
    /// Digest of the grid.
    pub grid: Digest,
}

/// One stored second of one object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    /// The object.
    pub object: Name,
    /// The file, beside the manifest.
    pub file: String,
    /// What the cache calls itself.
    pub identity: Digest,
}

/// The table of hits of one object: `tick` counts from the moment the simulation begins, so it holds for a moved strike
/// too; `place` in metres in the world, `strength` in newton seconds, `speed` at which the two met in metres a second,
/// `stone` is the `id` of the piece. At most one hit of a stone for each stored frame, the hardest, in the order of time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hits {
    /// The object.
    pub object: Name,
    /// The file, beside the manifest.
    pub file: String,
    /// Digest of the file.
    pub digest: Digest,
    /// How many.
    pub rows: usize,
}

/// A whole bake. It holds nothing that differs from one run to the next, such as times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// [`SCHEMA`].
    pub schema: String,
    /// The simulation.
    pub name: Name,
    /// Digest of the words of the scene it was made from: [`words`].
    pub words: Digest,
    /// Digest of the values they led to: [`Plan::source`].
    pub source: Digest,
    /// What `seconds` was, in ticks.
    pub asked: Tick,
    /// How long it is.
    pub length: Tick,
    /// Whether everything rested at the end.
    pub rests: bool,
    /// Pieces that still moved at the end.
    #[serde(default)]
    pub moving: usize,
    /// Pieces that fell out of the scene, below everything.
    pub lost: usize,
    /// Number of pieces.
    pub pieces: usize,
    /// The distance field, if the film has one.
    pub field: Option<Field>,
    /// The digest of each second.
    pub stretches: Vec<Digest>,
    /// The files.
    pub parts: Vec<Part>,
    /// What hit what. No frame reads it.
    #[serde(default)]
    pub hits: Vec<Hits>,
}

fn refused(code: &str, message: String) -> Error {
    Error::new(Failure::Refused, code, message, "rendom bake --scene scene.json")
}

/// The folder of a simulation.
pub fn home(folder: &Path, name: &Name) -> PathBuf {
    // the stroke of a member of a part is no letter of a file name
    folder.join(FOLDER).join(name.as_str().replace('/', "~"))
}

impl Manifest {
    /// Reads a manifest. `None` if there is none.
    pub fn read(home: &Path) -> Result<Option<Self>, Error> {
        let path = home.join(MANIFEST);
        let text = match std::fs::read(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(refused("cache.damaged", format!("{} cannot be read: {error}", shown(&path))));
            }
        };
        let manifest: Self = serde_json::from_slice(&text)
            .map_err(|error| refused("cache.damaged", format!("{}: {error}", shown(&path))))?;
        match manifest.schema == SCHEMA {
            true => Ok(Some(manifest)),
            false => Err(refused("cache.schema", format!("{} is not \"{SCHEMA}\"", shown(&path)))),
        }
    }

    /// The manifest as it is written.
    pub fn bytes(&self) -> Vec<u8> {
        let mut text = serde_json::to_vec_pretty(self).expect("plain data can always be written");
        text.push(b'\n');
        text
    }
}

fn shown(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// The content of a shader file now. Names of the film begin with `film/`.
fn now(folder: &Path, name: &str) -> Option<Digest> {
    let path = match name.strip_prefix("film/") {
        Some(rest) => folder.join(rest),
        None => engine_path(name).unwrap_or_else(|| PathBuf::from(name)),
    };
    let bytes = read_file(std::path::absolute(&path).unwrap_or(path))?;
    Some(Digest::of(&bytes))
}

/// Does a film's distance function ask for the time, a frame or a track? It gets them by one argument,
/// so a file that names this argument anywhere but in a declaration may.
fn asks_for_the_moment(folder: &Path, files: &[(String, Digest)]) -> bool {
    let own = files.iter().filter_map(|(name, _)| name.strip_prefix("film/"));
    own.filter_map(|name| read_file(folder.join(name))).any(|bytes| {
        let text = String::from_utf8_lossy(&bytes).replace("FilmMoment moment", "");
        ["moment", "VALUE_", "filmValue", "FilmMoment"].iter().any(|word| text.contains(word))
    })
}

impl Field {
    /// The record of a field that has just been sampled.
    pub fn new(
        scene: &Scene,
        time: &FilmTime,
        folder: &Path,
        plan: &Plan,
        files: Vec<(String, Digest)>,
        grid: Digest,
    ) -> Result<Self, Error> {
        let moment = match asks_for_the_moment(folder, &files) {
            true => Some((plan.fall.at, values(scene, &time.strikes, plan.fall.at)?)),
            false => None,
        };
        Ok(Self {
            files,
            space: plan.field.expect("a field has a box"),
            stone: plan.stone(),
            moment,
            grid,
        })
    }

    /// Would sampling it now give the same?
    pub fn holds(&self, scene: &Scene, time: &FilmTime, folder: &Path, plan: &Plan) -> bool {
        let files = self.files.iter().all(|(name, digest)| now(folder, name) == Some(*digest));
        let main = scene.film.distance.as_ref().map(|file| format!("film/{file}"));
        let named = main.is_some_and(|main| self.files.iter().any(|(name, _)| *name == main));
        let moment = self.moment.as_ref().is_none_or(|(tick, tracks)| {
            let at = plan.fall.at;
            *tick == at && values(scene, &time.strikes, at).is_ok_and(|now| now == *tracks)
        });
        files && named && moment && plan.field == Some(self.space) && plan.stone() == self.stone
    }
}

fn values(scene: &Scene, strikes: &Strikes, tick: Tick) -> Result<BTreeMap<Name, f32>, Error> {
    // the objects are not asked, and one of them may be simulated by now
    let film = Scene {
        objects: Vec::new(),
        groups: Vec::new(),
        acts: Vec::new(),
        scripts: Vec::new(),
        ..scene.clone()
    };
    Ok(state_at(&film, strikes, tick)?.values)
}

/// Whether a manifest belongs to the scene as it is now.
pub fn belongs(
    manifest: &Manifest,
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    simulation: &Simulation,
) -> Result<bool, Error> {
    let same_words = manifest.words == words(scene, &time.strikes, simulation);
    if same_words && manifest.field.is_none() {
        return Ok(true);
    }
    let plan = Plan::new(scene, &time.strikes, simulation)?;
    let field = match (&manifest.field, plan.field) {
        (None, None) => None,
        (Some(field), Some(_)) if field.holds(scene, time, folder, &plan) => Some(field.grid),
        _ => return Ok(false),
    };
    Ok(same_words || manifest.asked == simulation.fall.seconds && manifest.source == plan.source(field))
}

/// The stored places of one object.
#[derive(Debug)]
struct Track {
    at: Tick,
    length: Tick,
    inner: Mutex<Inner>,
}

#[derive(Debug)]
struct Inner {
    seconds: Vec<Reader<File>>,
    kept: Vec<(Tick, Arc<Places>)>,
}

impl Stored for Track {
    fn places(&self, tick: Tick) -> Result<Arc<Places>, Error> {
        let gone = Tick((tick.0 - self.at.0).clamp(0, self.length.0));
        let mut inner = self.inner.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some((_, places)) = inner.kept.iter().find(|(own, _)| *own == gone) {
            return Ok(places.clone());
        }
        let second = ((gone.0 / STRETCH) as usize).min(inner.seconds.len() - 1);
        let table = inner.seconds[second].at(gone)?;
        let mut columns = table.columns;
        let mut take = |name: &str| columns.remove(&Name::new(name).expect("a valid name"));
        let (Some(Column::Vec3(place)), Some(Column::Turn(turn))) = (take("place"), take("turn")) else {
            return Err(refused("cache.damaged", "a stored second has no places or turns".into()));
        };
        let places = Arc::new(Places { place, turn });
        if inner.kept.len() == KEPT {
            inner.kept.remove(0);
        }
        inner.kept.push((gone, places.clone()));
        Ok(places)
    }
}

/// What a frame has to know of a stored result to say whether it uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bake {
    /// It changes with every stored byte.
    pub digest: Digest,
    /// The last tick of the script: no moment up to here reads the store.
    pub at: Tick,
    /// From here on everything lies still.
    pub end: Tick,
    /// The objects whose places it holds.
    pub objects: Vec<Name>,
}

/// The stored results that belong to a scene. Without a simulation it is empty.
#[derive(Clone, Default)]
pub struct Baked {
    tracks: BTreeMap<Name, Arc<dyn Stored>>,
    bakes: Vec<Bake>,
    still: BTreeMap<Name, Tick>,
    notes: Vec<String>,
}

impl Baked {
    /// The places of an object, if it is simulated.
    pub fn of(&self, object: &Name) -> Option<Arc<dyn Stored>> {
        self.tracks.get(object).cloned()
    }

    /// One for each simulation. For the identity of a frame.
    pub fn bakes(&self) -> &[Bake] {
        &self.bakes
    }
}

/// Opens every bake a scene needs. **The one place that says whether a stored result belongs to a
/// scene.** A missing, damaged or outdated one is refused, and nothing is calculated here.
pub fn open(scene: &Scene, time: &FilmTime, folder: &Path) -> Result<Baked, Error> {
    let mut baked = Baked::default();
    for simulation in simulations(scene, &time.strikes)? {
        let (manifest, own) = stored(scene, time, folder, &simulation)?;
        if !own {
            return Err(outdated(&simulation.name));
        }
        baked.take(&manifest, &simulation, folder)?;
    }
    Ok(baked)
}

/// The same for somebody who builds a scene and waits for nothing: an outdated bake is taken as it is, and where there is
/// none the pieces stand as they are when their fall begins. [`Baked::notes`] says so.
pub fn open_as_it_is(scene: &Scene, time: &FilmTime, folder: &Path) -> Result<Baked, Error> {
    let mut baked = Baked::default();
    for simulation in simulations(scene, &time.strikes)? {
        let name = &simulation.name;
        let taken = stored(scene, time, folder, &simulation).and_then(|(manifest, own)| {
            baked.take(&manifest, &simulation, folder)?;
            Ok(own)
        });
        match taken {
            Ok(true) => {}
            Ok(false) => baked.notes.push(format!(
                "the bake of \"{name}\" is out of date and is shown as it is; `rendom bake` makes it new"
            )),
            Err(error) if error.code.starts_with("cache.") => {
                let still = simulation.objects.iter().map(|object| (object.name.clone(), simulation.fall.at));
                baked.still.extend(still);
                baked.notes.push(format!(
                    "\"{name}\" has no bake that fits its pieces, so they stand as at the start of their fall; `rendom bake` makes it"
                ));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(baked)
}

/// The bake of a simulation as it lies there, and whether it belongs to the scene as it is now.
fn stored(scene: &Scene, time: &FilmTime, folder: &Path, simulation: &Simulation) -> Result<(Manifest, bool), Error> {
    let name = &simulation.name;
    let home = home(folder, name);
    let manifest = Manifest::read(&home)?.ok_or_else(|| {
        refused(
            "cache.missing",
            format!("\"{name}\" is simulated, and it has not been baked: {} is not there", shown(&home.join(MANIFEST))),
        )
    })?;
    let own = belongs(&manifest, scene, time, folder, simulation)?;
    Ok((manifest, own))
}

fn outdated(name: &Name) -> Error {
    refused(
        "cache.outdated",
        format!("the bake of \"{name}\" was made from other values: a piece, what is in its way, or a knob has changed"),
    )
}

impl Baked {
    /// Adds a bake with all its objects, or nothing of it.
    fn take(&mut self, manifest: &Manifest, simulation: &Simulation, folder: &Path) -> Result<(), Error> {
        let name = &simulation.name;
        let home = home(folder, name);
        let mut tracks: Vec<(Name, Arc<dyn Stored>)> = Vec::new();
        for object in &simulation.objects {
            let parts = manifest.parts.iter().filter(|part| part.object == object.name);
            let seconds = parts
                .zip(&manifest.stretches)
                .map(|(part, source)| second(&home, part, *source))
                .collect::<Result<Vec<_>, _>>()?;
            if seconds.is_empty() || seconds.len() != manifest.stretches.len() {
                return Err(refused(
                    "cache.damaged",
                    format!("the bake of \"{name}\" lacks seconds of \"{}\"", object.name),
                ));
            }
            let rows = object.pieces().map_or(0, |(table, _)| table.rows());
            if seconds.iter().any(|second| second.header().rows != rows as u64) {
                return Err(outdated(name));
            }
            let track = Track {
                at: simulation.fall.at,
                length: manifest.length,
                inner: Mutex::new(Inner {
                    seconds,
                    kept: Vec::new(),
                }),
            };
            tracks.push((object.name.clone(), Arc::new(track)));
        }
        self.tracks.extend(tracks);
        let parts = serde_json::to_vec(&manifest.parts).expect("plain data can always be written");
        self.bakes.push(Bake {
            digest: Digest::of(&parts),
            at: simulation.fall.at,
            end: simulation.fall.at + manifest.length,
            objects: simulation.objects.iter().map(|object| object.name.clone()).collect(),
        });
        Ok(())
    }

    /// The tick at which the pieces of an object stand still because nobody has baked their fall ([`open_as_it_is`]).
    pub fn still(&self, object: &Name) -> Option<Tick> {
        self.still.get(object).copied()
    }

    /// What [`open_as_it_is`] has to say, one line for each simulation that is not as the scene wants it.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }
}

/// Opens one stored second and compares it with the manifest.
pub(crate) fn second(home: &Path, part: &Part, source: Digest) -> Result<Reader<File>, Error> {
    let path = home.join(&part.file);
    let named = |mut error: Error| {
        error.message = format!("{}: {}", shown(&path), error.message);
        error.next = "rendom bake --scene scene.json".into();
        error
    };
    let file = File::open(&path).map_err(|error| refused("cache.damaged", format!("{}: {error}", shown(&path))))?;
    let reader = Reader::open(file, source).map_err(named)?;
    match reader.identity() == part.identity {
        true => Ok(reader),
        false => Err(refused("cache.damaged", format!("{} is not the file the manifest names", shown(&path)))),
    }
}
