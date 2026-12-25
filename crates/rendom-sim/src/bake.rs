//! Calculates what is missing, second by second, and stores it.

use crate::grid::{Distances, Grid};
use crate::plan::{Plan, Simulation, simulations, words};
use crate::solver::{Hit, State, World};
use crate::stored::{FIELD, Field, Hits, MANIFEST, Manifest, Part, SCHEMA, belongs, home, second};
use crate::{LONGEST, SOLVER, STEP, STRETCH};
use rendom_cache::{About, Reader, Writer, put};
use rendom_core::{Column, Digest, Error, FilmTime, Name, Table, Tick};
use rendom_scene::{Scene, TABLE_BIN_SCHEMA, TableFile, TableMaker};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What a bake costs, said before it begins.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Said {
    /// The simulation.
    pub name: Name,
    /// Its objects.
    pub objects: Vec<Name>,
    /// Number of pieces.
    pub pieces: usize,
    /// Things that stand in the way, without the distance field.
    pub obstacles: usize,
    /// Whether the film's distance field is in the way.
    pub field: bool,
    /// Seconds of film at most.
    pub seconds: f64,
    /// Seconds of work at most, about.
    pub work_seconds: f64,
    /// Bytes on the disk at most, about.
    pub bytes: u64,
    /// The stored result belongs to the scene already, so nothing is to be done.
    pub up_to_date: bool,
}

/// What a bake did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outcome {
    /// The simulation.
    pub name: Name,
    /// Nothing had changed, so nothing was done.
    pub up_to_date: bool,
    /// Number of pieces.
    pub pieces: usize,
    /// Seconds of film.
    pub seconds: f64,
    /// Stretches of one second that were calculated.
    pub calculated: usize,
    /// Stretches that were there already.
    pub kept: usize,
    /// Everything rests at the end.
    pub rests: bool,
    /// Pieces that still moved when it ended: they stand still from then on, as if held.
    pub moving: usize,
    /// Pieces that fell below everything.
    pub lost: usize,
    /// The tables of hits, one for each object, for dust and sparks.
    pub hits: Vec<Hits>,
    /// Bytes on the disk.
    pub bytes: u64,
    /// Seconds of work.
    pub work_seconds: f64,
}

/// Halves older than this belong to nobody.
const OLD: Duration = Duration::from_secs(600);
/// Work for one piece and one second of film, in seconds. Measured with 10,000 stones falling into a heap.
const WORK: f64 = 1.5e-4;
/// So many times that, as long as mortar has to be broken.
const IN_MORTAR: f64 = 2.0;
const MAKER: &str = SOLVER;

/// What the bake of a simulation would cost, and whether it is needed. Nothing is written and no card is asked.
pub fn estimate(scene: &Scene, time: &FilmTime, folder: &Path) -> Result<Vec<Said>, Error> {
    let all = simulations(scene, &time.strikes)?;
    let said = all.iter().map(|simulation| {
        let plan = Plan::new(scene, &time.strikes, simulation)?;
        let there = current(scene, time, folder, simulation)?;
        Ok(say(simulation, &plan, there.is_some()))
    });
    said.collect()
}

fn say(simulation: &Simulation, plan: &Plan, up_to_date: bool) -> Said {
    let asked = simulation.fall.seconds.0;
    let ticks = if asked > 0 { asked } else { LONGEST };
    let (pieces, seconds) = (plan.starts.len(), Tick(ticks).seconds());
    Said {
        name: simulation.name.clone(),
        objects: plan.objects.iter().map(|(name, _)| name.clone()).collect(),
        pieces,
        obstacles: plan.obstacles.len(),
        field: plan.field.is_some(),
        seconds,
        work_seconds: 0.5
            + WORK
                * if simulation.fall.mortar > 0.0 {
                    IN_MORTAR
                } else {
                    1.0
                }
                * pieces as f64
                * seconds,
        bytes: (28 * (ticks / STEP) as u64 + 84 * seconds.ceil() as u64) * pieces as u64,
        up_to_date,
    }
}

/// The manifest, if it belongs to the scene and all its files are there.
fn current(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    simulation: &Simulation,
) -> Result<Option<Manifest>, Error> {
    let home = home(folder, &simulation.name);
    // a damaged one is made anew
    let Ok(Some(manifest)) = Manifest::read(&home) else {
        return Ok(None);
    };
    if !belongs(&manifest, scene, time, folder, simulation)? {
        return Ok(None);
    }
    let own = |part: &Part| {
        let n = manifest
            .parts
            .iter()
            .filter(|other| other.object == part.object);
        let n = n.take_while(|other| other.file != part.file).count();
        manifest
            .stretches
            .get(n)
            .is_some_and(|source| whole(&home, part, *source))
    };
    let hits = |hits: &Hits| {
        std::fs::read(home.join(&hits.file)).is_ok_and(|bytes| Digest::of(&bytes) == hits.digest)
    };
    let good = manifest.parts.iter().all(own) && manifest.hits.iter().all(hits);
    Ok(good.then_some(manifest))
}

/// Is a stored second there, with every frame in it good?
fn whole(home: &Path, part: &Part, source: Digest) -> bool {
    second(home, part, source).is_ok_and(|mut reader| read_through(&mut reader))
}

fn read_through(reader: &mut Reader<std::fs::File>) -> bool {
    let count = reader.header().frames.len();
    reader.fixed().is_ok() && (0..count).all(|frame| reader.stored(frame).is_ok())
}

/// Bakes the simulations of a scene, or the one named `only`. What is there already and still belongs
/// to the scene is kept.
///
/// `field` gives the distance function of the film at a moment; it is asked at most once for each
/// simulation, and only when the film has one that must be sampled anew. `tell` hears what is going on.
pub fn bake<'d>(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    only: Option<&Name>,
    field: &mut dyn FnMut(Tick) -> Result<Box<dyn Distances + 'd>, Error>,
    tell: &mut dyn FnMut(String),
) -> Result<Vec<Outcome>, Error> {
    let all = simulations(scene, &time.strikes)?;
    let wanted = all
        .iter()
        .filter(|one| only.is_none_or(|only| one.name == *only));
    wanted
        .map(|simulation| one(scene, time, folder, simulation, field, tell))
        .collect()
}

fn one<'d>(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    simulation: &Simulation,
    field: &mut dyn FnMut(Tick) -> Result<Box<dyn Distances + 'd>, Error>,
    tell: &mut dyn FnMut(String),
) -> Result<Outcome, Error> {
    let start = Instant::now();
    let name = &simulation.name;
    let home = home(folder, name);
    if let Some(manifest) = current(scene, time, folder, simulation)? {
        tell(format!("{name}: up to date, nothing to do"));
        return Ok(outcome(&home, &manifest, 0, start, true));
    }
    let plan = Plan::new(scene, &time.strikes, simulation)?;
    let said = say(simulation, &plan, false);
    tell(format!(
        "{name}: {} pieces for {}{} s of film; about {:.0} s of work and {} MB at most",
        said.pieces,
        if simulation.fall.seconds.0 > 0 {
            ""
        } else {
            "at most "
        },
        said.seconds,
        said.work_seconds,
        said.bytes / 1_000_000,
    ));
    let (field, grid) = match plan.field {
        None => (None, None),
        Some(_) => {
            let (field, grid) = ground(scene, time, folder, &plan, &home, field)?;
            (Some(field), Some(Arc::new(grid)))
        }
    };
    let source = plan.source(field.as_ref().map(|field| field.grid));
    let mut manifest = Manifest {
        schema: SCHEMA.into(),
        name: name.clone(),
        words: words(scene, &time.strikes, simulation),
        source,
        asked: simulation.fall.seconds,
        length: Tick(0),
        rests: false,
        moving: 0,
        lost: 0,
        pieces: plan.starts.len(),
        field,
        stretches: Vec::new(),
        parts: Vec::new(),
        hits: Vec::new(),
    };
    let stretches: Vec<(Digest, Tick, i64)> = ends(simulation.fall.seconds)
        .enumerate()
        .scan(source, |before, (n, end)| {
            let first = n as i64 * STRETCH;
            *before = stretch(*before, end - first);
            Some((*before, Tick(first), end - first))
        })
        .collect();
    let mut state = State::begin(&plan);
    let mut done = 0;
    for (own, _, ticks) in &stretches {
        let Some((parts, after)) = stored_second(&home, &plan, done, *own) else {
            break;
        };
        state = after;
        manifest.add(parts, *own, *ticks);
        done += 1;
        if state.rests() {
            break;
        }
    }
    let mut calculated = 0;
    if done < stretches.len() && !(done > 0 && state.rests()) {
        let saved = done
            .checked_sub(1)
            .and_then(|last| load_world(&home, last, stretches[last].0, grid.as_ref()));
        let mut world = match saved {
            Some(world) => world,
            None => {
                // Nothing to go on from. The seconds that are there are calculated once more, to the same bytes.
                (done, state) = (0, State::begin(&plan));
                (manifest.parts, manifest.stretches, manifest.length) =
                    (Vec::new(), Vec::new(), Tick(0));
                World::new(&plan, grid.as_ref())?
            }
        };
        let threads = World::threads()?;
        for (n, (own, first, ticks)) in stretches.iter().enumerate().skip(done) {
            let parts = threads.install(|| {
                calculate(
                    &home, &plan, &mut world, &mut state, n, *own, *first, *ticks,
                )
            })?;
            manifest.add(parts, *own, *ticks);
            calculated += 1;
            tell(format!(
                "{name}: second {} of at most {:.0}",
                n + 1,
                said.seconds.ceil()
            ));
            if state.rests() {
                break;
            }
        }
    }
    manifest.rests = state.rests();
    manifest.moving = state.moving();
    manifest.lost = state.lost(&plan);
    manifest.hits = join_hits(&home, &plan, &manifest)?;
    put(&home.join(MANIFEST), &manifest.bytes())?;
    clean(&home, &manifest);
    if manifest.lost > 0 {
        tell(format!(
            "{name}: {} pieces fell out of the scene: nothing was under them",
            manifest.lost
        ));
    }
    Ok(outcome(&home, &manifest, calculated, start, false))
}

fn about(object: Name, source: Digest, first: Tick) -> About {
    About {
        object,
        source,
        maker: MAKER.into(),
        first,
        step: Tick(STEP),
    }
}

fn outcome(
    home: &Path,
    manifest: &Manifest,
    calculated: usize,
    start: Instant,
    up_to_date: bool,
) -> Outcome {
    let files = std::fs::read_dir(home).into_iter().flatten().flatten();
    let bytes = files
        .filter_map(|file| file.metadata().ok())
        .map(|data| data.len())
        .sum();
    Outcome {
        name: manifest.name.clone(),
        up_to_date,
        pieces: manifest.pieces,
        seconds: manifest.length.seconds(),
        calculated,
        kept: manifest.stretches.len() - calculated,
        rests: manifest.rests,
        moving: manifest.moving,
        lost: manifest.lost,
        hits: manifest.hits.clone(),
        bytes,
        work_seconds: start.elapsed().as_secs_f64(),
    }
}

/// The distance field: the stored one if it still holds, else a new one.
fn ground<'d>(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    plan: &Plan,
    home: &Path,
    ask: &mut dyn FnMut(Tick) -> Result<Box<dyn Distances + 'd>, Error>,
) -> Result<(Field, Grid), Error> {
    let file = |digest: Digest| home.join(format!("field.{}.grid", short(digest)));
    // It has a record of its own, so that whoever goes on after an interruption needs no card.
    let record = home.join(FIELD);
    let old = std::fs::read(&record)
        .ok()
        .and_then(|text| serde_json::from_slice::<Field>(&text).ok());
    if let Some(field) = old.filter(|field| field.holds(scene, time, folder, plan))
        && let Some(grid) = Grid::read(&file(field.grid), field.grid)
    {
        return Ok((field, grid));
    }
    let mut distances = ask(plan.fall.at)?;
    let grid = Grid::sample(
        &mut *distances,
        plan.field.expect("the film has a field"),
        plan.stone(),
    )?;
    let (bytes, digest) = grid.bytes();
    if Grid::read(&file(digest), digest).is_none() {
        put(&file(digest), &bytes)?;
    }
    let field = Field::new(scene, time, folder, plan, distances.files(), digest)?;
    put(
        &record,
        &serde_json::to_vec_pretty(&field).expect("plain data can always be written"),
    )?;
    Ok((field, grid))
}

fn file_name(object: &Name, n: usize, source: Digest) -> String {
    format!(
        "{}.{n:03}.{}.bake",
        object.as_str().replace('/', "~"),
        short(source)
    )
}

fn hits_name(object: &Name, n: usize, source: Digest) -> String {
    format!(
        "{}.{n:03}.{}.hits",
        object.as_str().replace('/', "~"),
        short(source)
    )
}

/// Hits as a table that `rendom table` and the makers of tables read. `tick` counts from the beginning.
fn hits_file(plan: &Plan, hits: Table, source: Digest) -> TableFile {
    let burst = [("burst", plan.fall.burst), ("mortar", plan.fall.mortar)];
    TableFile {
        schema: TABLE_BIN_SCHEMA.into(),
        maker: TableMaker {
            script: "rendom bake".into(),
            parameters: burst
                .map(|(name, value)| (name.to_owned(), f64::from(value).into()))
                .into(),
            digest: source,
        },
        columns: hits,
    }
}

/// The hits of one object out of those of all.
fn hits_of(plan: &Plan, rows: &std::ops::Range<usize>, hits: &[(i64, Hit)]) -> Table {
    let own: Vec<&(i64, Hit)> = hits
        .iter()
        .filter(|(_, hit)| rows.contains(&(hit.stone as usize)))
        .collect();
    Table::default()
        .with(
            "tick",
            Column::I32(own.iter().map(|(tick, _)| *tick as i32).collect()),
        )
        .with(
            "place",
            Column::Vec3(own.iter().map(|(_, hit)| hit.place).collect()),
        )
        .with(
            "strength",
            Column::F32(own.iter().map(|(_, hit)| hit.strength).collect()),
        )
        .with(
            "speed",
            Column::F32(own.iter().map(|(_, hit)| hit.speed).collect()),
        )
        .with(
            "stone",
            Column::U32(
                own.iter()
                    .map(|(_, hit)| plan.ids[hit.stone as usize])
                    .collect(),
            ),
        )
}

/// One table for each object out of those of the seconds.
fn join_hits(home: &Path, plan: &Plan, manifest: &Manifest) -> Result<Vec<Hits>, Error> {
    let all = plan.objects.iter().map(|(object, _)| {
        let mut joined = hits_of(plan, &(0..0), &[]);
        for (n, source) in manifest.stretches.iter().enumerate() {
            let one = TableFile::read_file(home.join(hits_name(object, n, *source)))?.columns;
            for (name, column) in &mut joined.columns {
                append(column, &one.columns[name]);
            }
        }
        let rows = joined.i32s("tick").map_or(0, <[i32]>::len);
        let bytes = hits_file(plan, joined, manifest.source).to_rtab_bytes()?;
        let digest = Digest::of(&bytes);
        let file = format!(
            "{}.hits.{}.rtab",
            object.as_str().replace('/', "~"),
            short(digest)
        );
        put(&home.join(&file), &bytes)?;
        Ok(Hits {
            object: object.clone(),
            file,
            digest,
            rows,
        })
    });
    all.collect()
}

fn append(to: &mut Column, more: &Column) {
    match (to, more) {
        (Column::I32(to), Column::I32(more)) => to.extend(more),
        (Column::U32(to), Column::U32(more)) => to.extend(more),
        (Column::F32(to), Column::F32(more)) => to.extend(more),
        (Column::Vec3(to), Column::Vec3(more)) => to.extend(more),
        _ => unreachable!("tables of hits have the same columns"),
    }
}

fn state_name(n: usize, source: Digest) -> String {
    format!("{n:03}.{}.state", short(source))
}

fn world_name(n: usize, source: Digest) -> String {
    format!("{n:03}.{}.world", short(source))
}

/// A second that was calculated before, with the state at its end. Everything in it is read once.
fn stored_second(home: &Path, plan: &Plan, n: usize, source: Digest) -> Option<(Vec<Part>, State)> {
    let open = |path: &Path| Reader::open(std::fs::File::open(path).ok()?, source).ok();
    let state = State::from_table(&open(&home.join(state_name(n, source)))?.stored(0).ok()?)?;
    let hits = |(object, _): &(Name, usize)| {
        TableFile::read_file(home.join(hits_name(object, n, source))).is_ok()
    };
    if !plan.objects.iter().all(hits) {
        return None;
    }
    let parts = plan.objects.iter().map(|(object, _)| {
        let file = file_name(object, n, source);
        let mut reader = open(&home.join(&file))?;
        read_through(&mut reader).then(|| Part {
            object: object.clone(),
            file,
            identity: reader.identity(),
        })
    });
    let parts: Vec<Part> = parts.collect::<Option<_>>()?;
    (state.place.len() == plan.starts.len()).then_some((parts, state))
}

/// The engine as it was at the end of a second. In the file its digest stands before it.
fn load_world(home: &Path, n: usize, source: Digest, grid: Option<&Arc<Grid>>) -> Option<World> {
    let bytes = std::fs::read(home.join(world_name(n, source))).ok()?;
    let (digest, world) = bytes.split_at_checked(32)?;
    (Digest::of(world).0 == digest).then(|| World::load(world, grid))?
}

/// Calculates one second and stores it. Its `state` is written last: with it the second counts as done.
#[allow(clippy::too_many_arguments)]
fn calculate(
    home: &Path,
    plan: &Plan,
    world: &mut World,
    state: &mut State,
    n: usize,
    source: Digest,
    first: Tick,
    ticks: i64,
) -> Result<Vec<Part>, Error> {
    let all = plan.starts.len();
    let last = plan
        .objects
        .iter()
        .skip(1)
        .map(|(_, first)| *first)
        .chain([all]);
    let rows: Vec<std::ops::Range<usize>> = plan
        .objects
        .iter()
        .zip(last)
        .map(|((_, first), last)| *first..last)
        .collect();
    let mut writers = Vec::new();
    for ((object, _), rows) in plan.objects.iter().zip(&rows) {
        let ids = Table::default().with("id", Column::U32(plan.ids[rows.clone()].to_vec()));
        writers.push(Writer::new(about(object.clone(), source, first), &ids)?);
    }
    let before = state.shown.clone();
    let mut hits: Vec<(i64, Hit)> = Vec::new();
    for frame in 0..=ticks / STEP {
        // both ends of a second are stored, so that a moment needs one file only
        if frame > 0 {
            let end = first.0 + frame * STEP;
            let mut new: Vec<(i64, Hit)> = world
                .advance(state)
                .into_iter()
                .map(|hit| (end - hit.ago, hit))
                .collect();
            new.sort_by_key(|(tick, hit)| (*tick, hit.stone));
            hits.extend(new);
        }
        for (writer, rows) in writers.iter_mut().zip(&rows) {
            let (place, turn) = (&state.shown.0[rows.clone()], &state.shown.1[rows.clone()]);
            let table = Table::default()
                .with("place", Column::Vec3(place.to_vec()))
                .with("turn", Column::Turn(turn.to_vec()));
            writer.frame(&table)?;
        }
    }
    let written = plan
        .objects
        .iter()
        .zip(&writers)
        .map(|((object, _), writer)| {
            let file = file_name(object, n, source);
            let identity = writer.write(&home.join(&file))?;
            Ok(Part {
                object: object.clone(),
                file,
                identity,
            })
        });
    let parts = written.collect::<Result<_, Error>>()?;
    for ((object, _), rows) in plan.objects.iter().zip(&rows) {
        let table = hits_file(plan, hits_of(plan, rows, &hits), source);
        put(
            &home.join(hits_name(object, n, source)),
            &table.to_rtab_bytes()?,
        )?;
    }
    state.note_still(&before, world);
    // what comes loose no more needs nothing to go on from
    if !state.rests() {
        let saved = world.save()?;
        put(
            &home.join(world_name(n, source)),
            &[&Digest::of(&saved).0[..], &saved].concat(),
        )?;
    }
    let rows = Table::default().with("id", Column::U32((0..plan.ids.len() as u32).collect()));
    let mut writer = Writer::new(about(object_of(plan), source, Tick(first.0 + ticks)), &rows)?;
    writer.frame(&state.table())?;
    writer.write(&home.join(state_name(n, source)))?;
    // only the newest is kept: it is large
    for file in std::fs::read_dir(home).into_iter().flatten().flatten() {
        let name = file.file_name().to_string_lossy().into_owned();
        if name.ends_with(".world") && name != world_name(n, source) {
            let _ = std::fs::remove_file(file.path());
        }
    }
    Ok(parts)
}

/// Any object of the plan, as the name of a file that belongs to all.
fn object_of(plan: &Plan) -> Name {
    plan.objects[0].0.clone()
}

/// Takes away what no longer belongs to the bake. Only files with our own endings are touched.
fn clean(home: &Path, manifest: &Manifest) {
    let mut good: BTreeSet<String> = manifest
        .parts
        .iter()
        .map(|part| part.file.clone())
        .collect();
    good.extend(manifest.hits.iter().map(|hits| hits.file.clone()));
    for (n, own) in manifest.stretches.iter().enumerate() {
        good.extend(
            manifest
                .hits
                .iter()
                .map(|hits| hits_name(&hits.object, n, *own)),
        );
    }
    let states = manifest.stretches.iter().enumerate();
    good.extend(states.map(|(n, own)| state_name(n, *own)));
    if let (false, Some(last)) = (manifest.rests, manifest.stretches.last()) {
        good.insert(world_name(manifest.stretches.len() - 1, *last));
    }
    good.extend(
        manifest
            .field
            .iter()
            .map(|field| format!("field.{}.grid", short(field.grid))),
    );
    for file in std::fs::read_dir(home).into_iter().flatten().flatten() {
        let name = file.file_name().to_string_lossy().into_owned();
        let ours = [".bake", ".state", ".world", ".grid", ".hits", ".rtab"]
            .iter()
            .any(|end| name.ends_with(end));
        let age = file
            .metadata()
            .ok()
            .and_then(|data| data.modified().ok()?.elapsed().ok());
        let half =
            name.starts_with('.') && name.ends_with(".half") && age.is_some_and(|age| age > OLD);
        if half || ours && !good.contains(&name) {
            // one that another program reads right now goes next time
            let _ = std::fs::remove_file(file.path());
        }
    }
}

/// The digest of a stretch that follows `before` and ends `ticks` after its beginning.
fn stretch(before: Digest, ticks: i64) -> Digest {
    Digest::of_parts([
        ("before", before.0.as_slice()),
        ("ticks", &ticks.to_le_bytes()),
        ("step", &STEP.to_le_bytes()),
    ])
}

/// The first letters of a digest, for the name of a file.
fn short(digest: Digest) -> String {
    digest.to_string()[..8].to_owned()
}

/// The ends of the seconds of a simulation, from its beginning. `asked` is `seconds`, 0 for "until all rests".
fn ends(asked: Tick) -> impl Iterator<Item = i64> {
    let whole = (asked.0 + STEP - 1) / STEP * STEP;
    let end = if asked.0 <= 0 { LONGEST } else { whole };
    (1..)
        .map(move |n| (n * STRETCH).min(end))
        .scan(0, move |last, now| {
            let more = *last < end;
            *last = now;
            more.then_some(now)
        })
}

impl Manifest {
    fn add(&mut self, parts: Vec<Part>, source: Digest, ticks: i64) {
        self.parts.extend(parts);
        self.stretches.push(source);
        self.length = Tick(self.length.0 + ticks);
    }
}
