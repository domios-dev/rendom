//! A small pile, baked in a folder of its own.

use rendom_core::math::{Vec3, sub};
use rendom_core::{Digest, Error, FilmTime, Tick};
use rendom_motion::pieces_at;
use rendom_motion::simulate::before;
use rendom_scene::Scene;
use rendom_sim::{Baked, Distances, Outcome, STRETCH, bake, open, simulations};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// A hill: a ball of 3 m whose top looks 1 m out of the flat ground.
fn hill(p: &Vec3) -> f32 {
    let ball = (p[0] * p[0] + p[1] * p[1] + (p[2] + 2.0).powi(2)).sqrt() - 3.0;
    ball.min(p[2])
}

struct Hill;

impl Distances for Hill {
    fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        Ok(places.iter().map(hill).collect())
    }
    fn files(&self) -> Vec<(String, Digest)> {
        vec![("film/hill.slang".into(), Digest::of(FIELD))]
    }
}

const FIELD: &[u8] =
    b"FieldPoint film_distance(float3 place, FilmMoment moment) { return hill(place); }";
const AT: i64 = 48_000;

/// Stones in the air over the hill, `n` by `n` by `n`.
fn film(n: usize) -> Value {
    film_with_gaps(n, 0.5)
}

fn film_with_gaps(n: usize, gap: f32) -> Value {
    let count = n * n * n;
    let place = |i: usize| {
        let at = |k: usize| (k as f32 - 0.5 * n as f32) * gap;
        [
            at(i % n) + 0.03 * (i % 7) as f32,
            at(i / n % n),
            gap * (i / n / n) as f32,
        ]
    };
    json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
        "film": {"distance": "hill.slang"},
        "objects": [
            {"name": "ground", "class": "ground", "size": [20, 20, 6], "at": [0, 0, -1.5], "look": "stone", "build": {"kind": "field"}},
            {"name": "stones", "class": "wall", "size": [4, 4, 4], "at": [0, 0, 2], "look": "stone",
                "build": {"kind": "pieces", "table": {
                    "id": {"u32": (1..=count).collect::<Vec<_>>()},
                    "rest_place": {"vec3": (0..count).map(place).collect::<Vec<_>>()},
                    "full_size": {"vec3": (0..count).map(|i| [0.3 + 0.02 * (i % 5) as f32, 0.4, 0.25]).collect::<Vec<_>>()},
                    "hang_offset": {"vec3": vec![[0.0, 0.0, 1.0]; count]}},
                "operators": [
                    {"name": "wait", "operator": "hang", "set": {"at": 0, "rise": 0.5, "sway": [0.1, 0.2, 0.1], "period": 1.5}},
                    {"name": "crash", "operator": "simulate", "inputs": ["wait"], "set": {"at": "break", "seconds": 4}}]}}],
        "looks": {"stone": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"strength": 1}}},
        "shots": [{"name": "s", "from": 0, "to": 9,
            "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 40}]}]})
}

fn time(at: i64) -> FilmTime {
    let time = json!({"rate": [24, 1], "end": 432_000, "strikes": {"break": at}});
    FilmTime::read("time.json", &time.to_string()).unwrap()
}

struct Stage {
    folder: tempfile::TempDir,
    film: Value,
    at: i64,
}

impl Stage {
    fn new(film: Value) -> Self {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("hill.slang"), FIELD).unwrap();
        Self {
            folder,
            film,
            at: AT,
        }
    }
    fn scene(&self) -> Scene {
        Scene::read("scene.json", &self.film.to_string()).unwrap()
    }
    fn bake(&self) -> Outcome {
        let mut ask = |_| Ok(Box::new(Hill) as Box<dyn Distances>);
        let done = bake(
            &self.scene(),
            &time(self.at),
            self.folder.path(),
            None,
            &mut ask,
            &mut |_| {},
        );
        done.unwrap().remove(0)
    }
    fn open(&self) -> Result<Baked, Error> {
        open(&self.scene(), &time(self.at), self.folder.path())
    }
    fn home(&self) -> std::path::PathBuf {
        self.folder.path().join("baked/crash")
    }
    fn files(&self) -> BTreeMap<String, Digest> {
        files(&self.home())
    }
    fn places(&self, baked: &Baked, ticks: i64) -> std::sync::Arc<rendom_motion::Places> {
        let stones = "stones".to_owned().try_into().unwrap();
        baked
            .of(&stones)
            .unwrap()
            .places(Tick(self.at + ticks))
            .unwrap()
    }
    fn set(&mut self, place: &str, value: Value) {
        *self
            .film
            .pointer_mut(place)
            .unwrap_or_else(|| panic!("no {place}")) = value;
    }
}

fn files(home: &Path) -> BTreeMap<String, Digest> {
    let all = std::fs::read_dir(home).unwrap().map(|file| file.unwrap());
    all.map(|file| {
        let name = file.file_name().into_string().unwrap();
        (name, Digest::of(&std::fs::read(file.path()).unwrap()))
    })
    .collect()
}

fn far(a: Vec3, b: Vec3) -> f32 {
    sub(a, b).iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
fn two_bakes_give_the_same_files_and_a_third_does_nothing() {
    let (one, two) = (Stage::new(film(5)), Stage::new(film(5)));
    let first = one.bake();
    assert_eq!(
        (first.calculated, first.kept, first.up_to_date),
        (4, 0, false)
    );
    two.bake();
    assert_eq!(one.files(), two.files());
    let again = one.bake();
    assert_eq!(
        (again.calculated, again.kept, again.up_to_date),
        (0, 4, true)
    );
    assert_eq!(one.files(), two.files());
}

#[test]
fn an_interrupted_bake_does_not_count_and_goes_on_to_the_same_end() {
    let (whole, mut broken) = (Stage::new(film(5)), Stage::new(film(5)));
    whole.bake();
    // two good seconds, then the program was killed in the third: no manifest, and half a file
    broken.set("/objects/1/build/operators/1/set/seconds", json!(2));
    broken.bake();
    broken.film = film(5);
    let half = broken.home().join(".stones.002.half");
    let killed = || {
        std::fs::remove_file(broken.home().join("bake.json")).unwrap();
        std::fs::write(&half, b"half").unwrap();
        assert_eq!(broken.open().err().unwrap().code, "cache.missing");
    };
    killed();
    let done = broken.bake();
    assert_eq!((done.calculated, done.kept), (2, 2));
    std::fs::remove_file(&half).unwrap();
    assert_eq!(whole.files(), broken.files());
    // without anything to go on from it begins again, and ends the same
    killed();
    let world = whole
        .files()
        .into_keys()
        .find(|name| name.ends_with(".world"));
    if let Some(world) = world {
        std::fs::remove_file(broken.home().join(world)).unwrap();
    }
    let last = whole
        .files()
        .into_keys()
        .find(|name| name.starts_with("003.") && name.ends_with(".state"));
    std::fs::remove_file(broken.home().join(last.unwrap())).unwrap();
    assert_eq!(broken.bake().calculated, 4);
    std::fs::remove_file(&half).unwrap();
    assert_eq!(whole.files(), broken.files());
}

#[test]
fn camera_light_look_and_a_moved_strike_keep_the_bake_and_what_it_is_made_of_does_not() {
    let mut stage = Stage::new(film(3));
    stage.bake();
    let made = stage.files();
    let plain = stage.film.clone();
    for (place, value) in [
        ("/shots/0/camera/0/pos/0", json!(3.0)),
        ("/looks/sun/values/strength", json!(2.0)),
        (
            "/looks/stone",
            json!({"kind": "material.honey", "values": {"snow": 0.5}}),
        ),
        ("/name", json!("other")),
    ] {
        stage.set(place, value);
        assert!(stage.open().is_ok(), "{place}");
        assert!(stage.bake().up_to_date, "{place}");
        stage.film = plain.clone();
    }
    // the whole script moves with its strike, so the stones come loose in the same way
    stage.set(
        "/objects/1/build/operators/0/set",
        json!({"at": "break-1", "rise": 0.5, "sway": [0.1, 0.2, 0.1], "period": 1.5}),
    );
    assert!(stage.open().is_ok());
    stage.at = AT + 24_000;
    assert!(stage.open().is_ok());
    (stage.film, stage.at) = (plain.clone(), AT);
    assert_eq!(stage.files(), made);
    for (place, value) in [
        ("/objects/1/build/table/rest_place/vec3/4/2", json!(0.01)),
        ("/objects/1/build/table/full_size/vec3/4/2", json!(0.26)),
        ("/objects/1/build/operators/1/set/seconds", json!(5)),
        ("/objects/1/build/operators/1/set/at", json!("break+0.1")),
        ("/objects/0/size/2", json!(6.5)),
        ("/objects/1/at/2", json!(2.1)),
    ] {
        stage.set(place, value);
        assert_eq!(
            stage.open().err().unwrap().code,
            "cache.outdated",
            "{place}"
        );
        stage.film = plain.clone();
    }
    // the ground itself
    std::fs::write(stage.folder.path().join("hill.slang"), b"another hill").unwrap();
    assert_eq!(stage.open().err().unwrap().code, "cache.outdated");
}

#[test]
fn a_longer_bake_keeps_its_beginning() {
    let mut stage = Stage::new(film(3));
    stage.set("/objects/1/build/operators/1/set/seconds", json!(2));
    assert_eq!(stage.bake().calculated, 2);
    let begin = stage.files();
    stage.set("/objects/1/build/operators/1/set/seconds", json!(3));
    let done = stage.bake();
    assert_eq!((done.calculated, done.kept), (1, 2));
    let longer = stage.files();
    let same = begin.iter().filter(|(name, _)| {
        *name != "bake.json" && !name.ends_with(".world") && !name.ends_with(".rtab")
    });
    same.for_each(|(name, digest)| assert_eq!(longer.get(name), Some(digest), "{name}"));
}

#[test]
fn a_damaged_file_is_refused_and_baked_again() {
    let stage = Stage::new(film(3));
    stage.bake();
    let good = stage.files();
    let name = good
        .keys()
        .find(|name| name.starts_with("stones.001"))
        .unwrap();
    let path = stage.home().join(name);
    let bytes = std::fs::read(&path).unwrap();
    // in a frame: found when it is read; in the header: when it is opened
    for at in [bytes.len() - 5, 60] {
        let mut wrong = bytes.clone();
        wrong[at] ^= 4;
        std::fs::write(&path, wrong).unwrap();
        let error = match stage.open() {
            Err(error) => error,
            Ok(baked) => {
                let stones = "stones".to_owned().try_into().unwrap();
                let end = Tick(AT + 2 * STRETCH - 1);
                baked.of(&stones).unwrap().places(end).unwrap_err()
            }
        };
        assert_eq!(error.code, "cache.damaged");
        assert!(error.next.contains("bake"), "{}", error.next);
        assert!(!stage.bake().up_to_date);
        assert_eq!(stage.files(), good);
    }
}

#[test]
fn from_script_to_simulation_there_is_no_jump_in_place_or_speed() {
    let stage = Stage::new(film_with_gaps(4, 1.2));
    stage.bake();
    let baked = stage.open().unwrap();
    let scene = stage.scene();
    let stones = scene.object("stones").unwrap();
    let (table, graph) = stones.pieces().unwrap();
    let script = |ticks: i64| {
        pieces_at(
            &table,
            stones.id(),
            &before(graph),
            &time(AT).strikes,
            Tick(AT + ticks),
        )
        .unwrap()
    };
    let (last, earlier, first) = (script(0), script(-1_000), stage.places(&baked, 0));
    let next = stage.places(&baked, 1_000);
    let step = 1.0 / 48.0;
    for (row, now) in last.iter().enumerate() {
        assert_eq!(first.place[row], now.place);
        assert_eq!(first.turn[row], now.turn);
        let was: Vec3 = std::array::from_fn(|i| (now.place[i] - earlier[row].place[i]) / step);
        let is: Vec3 = std::array::from_fn(|i| (next.place[row][i] - now.place[i]) / step);
        // both are means over a 48th of a second: half a step of falling each, and the sway bends a little
        let pull = [0.0, 0.0, -9.81 * step];
        let jump = far(is, std::array::from_fn(|i| was[i] + pull[i]));
        assert!(jump < 0.12, "piece {row}: {was:?} then {is:?}");
    }
    // and the speed is there at all
    let moves = |row: usize| far(last[row].place, earlier[row].place) / step;
    assert!((0..last.len()).any(|row| moves(row) > 0.3));
}

#[test]
fn a_pile_lies_on_its_ground_and_does_not_tremble() {
    let mut stage = Stage::new(film(6));
    stage.set("/objects/1/build/operators/1/set/seconds", json!(0));
    let done = stage.bake();
    assert_eq!(done.lost, 0);
    assert!(done.rests, "{done:?}");
    let baked = stage.open().unwrap();
    let end = Tick::from_seconds(done.seconds).0;
    let (last, near) = (
        stage.places(&baked, end),
        stage.places(&baked, end - 12_000),
    );
    let scene = stage.scene();
    let (table, _) = scene.object("stones").unwrap().pieces().unwrap();
    let sizes = table.vec3s("full_size").unwrap();
    let mut deepest = 0.0_f32;
    for row in 0..sizes.len() {
        assert!(
            far(last.place[row], near.place[row]) < 0.001,
            "piece {row} still moves"
        );
        for corner in 0..8 {
            let own = std::array::from_fn(|i| {
                (if corner >> i & 1 == 1 { 0.5 } else { -0.5 }) * sizes[row][i]
            });
            let place = rendom_core::math::add(
                last.place[row],
                rendom_core::math::rotate(last.turn[row], own),
            );
            deepest = deepest.min(hill(&place));
        }
    }
    assert!(deepest > -0.02, "a corner is {deepest} m in the ground");
    // after the end it stays as it is
    assert_eq!(
        stage.places(&baked, end),
        stage.places(&baked, end + 90_000)
    );
}

#[test]
fn any_moment_is_the_same_in_any_order() {
    let stage = Stage::new(film(4));
    stage.bake();
    let ask = |ticks: &[i64]| {
        let baked = stage.open().unwrap();
        ticks
            .iter()
            .map(|t| (*t, stage.places(&baked, *t)))
            .collect::<BTreeMap<_, _>>()
    };
    let forward: Vec<i64> = (0..190).map(|n| n * 1_010).collect();
    let mixed: Vec<i64> = (0..190).map(|n| n * 77 % 190 * 1_010).collect();
    assert_eq!(ask(&forward), ask(&mixed));
}

#[test]
fn objects_with_one_name_fall_together_and_must_agree() {
    let mut stage = Stage::new(film(3));
    let mut other = stage.film["objects"][1].clone();
    other["name"] = json!("panes");
    other["at"] = json!([0, 0, 5]);
    stage.film["objects"].as_array_mut().unwrap().push(other);
    let scene = stage.scene();
    assert_eq!(
        simulations(&scene, &time(AT).strikes).unwrap()[0]
            .objects
            .len(),
        2
    );
    assert_eq!(stage.bake().pieces, 54);
    stage.set("/objects/2/build/operators/1/set/seconds", json!(1));
    assert_eq!(stage.open().err().unwrap().code, "bake.knobs_differ");
}

/// If this fails because the solver or its settings were changed on purpose: raise `SOLVER`, or old
/// bakes count as good that would be calculated otherwise now, and write the new number here.
#[test]
fn the_solver_still_gives_what_its_name_says() {
    let stage = Stage::new(film(4));
    stage.bake();
    let end = stage.places(&stage.open().unwrap(), 4 * STRETCH);
    let bytes = [bytes(&end.place), bytes(&end.turn)].concat();
    assert_eq!(
        (rendom_sim::SOLVER, Digest::of(&bytes).to_string().as_str()),
        ("rendom-sim 3, rapier 0.36.1", GOLD)
    );
}

fn bytes<const N: usize>(list: &[[f32; N]]) -> Vec<u8> {
    list.iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

const GOLD: &str = "e6d557a3fbff48ecd2edb0df6bbf441550a964dcbca227dbd16ffa18bf70f2da";

/// A tower of loose bricks, 16 around and 40 high, on flat ground, that breaks at 1 s.
fn tower(mortar: f32, burst: f32, from: f32, seconds: f32) -> Value {
    let (around, courses) = (16, 40);
    let count = around * courses;
    let angle = |i: usize| {
        ((i % around) as f32 + 0.5 * (i / around % 2) as f32) * std::f32::consts::TAU
            / around as f32
    };
    let place = |i: usize| {
        [
            2.0 * angle(i).cos(),
            2.0 * angle(i).sin(),
            0.15 + 0.3 * (i / around) as f32,
        ]
    };
    let turn = |i: usize| [0.0, 0.0, (0.5 * angle(i)).sin(), (0.5 * angle(i)).cos()];
    let mut film = film(1);
    film["film"] = json!({});
    film["objects"][0]["build"] = json!({"kind": "plane"});
    (film["objects"][0]["size"], film["objects"][0]["at"]) =
        (json!([40, 40, 0.2]), json!([0, 0, -0.1]));
    film["objects"][1]["at"] = json!([0, 0, 0]);
    film["objects"][1]["build"] = json!({"kind": "pieces", "table": {
        "id": {"u32": (1..=count).collect::<Vec<_>>()},
        "rest_place": {"vec3": (0..count).map(place).collect::<Vec<_>>()},
        "rest_turn": {"turn": (0..count).map(turn).collect::<Vec<_>>()},
        "full_size": {"vec3": vec![[0.4, 0.68, 0.299]; count]}},
        "operators": [{"name": "crash", "operator": "simulate",
            "set": {"at": "break", "seconds": seconds, "mortar": mortar, "burst": burst, "from": from}}]});
    film
}

/// How far the pieces have come from their places at rest, on the mean and at most.
fn moved(stage: &Stage, seconds: f64) -> (Vec3, f32) {
    let baked = stage.open().unwrap();
    let (first, last) = (
        stage.places(&baked, 0),
        stage.places(&baked, Tick::from_seconds(seconds).0),
    );
    let ways: Vec<Vec3> = first
        .place
        .iter()
        .zip(&last.place)
        .map(|(a, b)| sub(*b, *a))
        .collect();
    let mean =
        std::array::from_fn(|i| ways.iter().map(|way| way[i]).sum::<f32>() / ways.len() as f32);
    (
        mean,
        ways.iter()
            .map(|way| far(*way, [0.0; 3]))
            .fold(0.0, f32::max),
    )
}

#[test]
fn a_tower_in_mortar_stands_untouched_and_falls_to_the_side_of_the_blow() {
    let stage = Stage::new(tower(0.7, 0.0, 0.0, 2.0));
    stage.bake();
    let (_, most) = moved(&stage, 2.0);
    assert!(most < 0.01, "nobody touched it, and a stone moved {most} m");
    // the height of the blown one shows that it is down, its mean way to which side
    for (from, side) in [
        (0.0_f32, [1.0, 0.0]),
        (90.0, [0.0, 1.0]),
        (180.0, [-1.0, 0.0]),
        (270.0, [0.0, -1.0]),
    ] {
        let stage = Stage::new(tower(0.4, 20.0, from, 4.0));
        stage.bake();
        let (mean, _) = moved(&stage, 4.0);
        let along = mean[0] * side[0] + mean[1] * side[1];
        let across = (mean[0] * side[1] - mean[1] * side[0]).abs();
        println!(
            "from {from}: {along:.2} m to its side, {across:.2} m across, {:.2} m down",
            -mean[2]
        );
        assert!(
            mean[2] < -3.0 && along > 0.5 && across < along,
            "from {from}: {mean:?}"
        );
    }
}

/// Two stones that lay on or beside each other and still do, to a millimetre.
fn pairs_that_hold(stage: &Stage, seconds: f64) -> usize {
    let baked = stage.open().unwrap();
    let (first, last) = (
        stage.places(&baked, 0),
        stage.places(&baked, Tick::from_seconds(seconds).0),
    );
    let count = first.place.len();
    let pairs = (0..count).flat_map(|a| (a + 1..count).map(move |b| (a, b)));
    let near = pairs.filter(|(a, b)| far(first.place[*a], first.place[*b]) < 0.9);
    near.filter(|(a, b)| {
        (far(first.place[*a], first.place[*b]) - far(last.place[*a], last.place[*b])).abs() < 0.001
    })
    .count()
}

#[test]
fn the_harder_the_mortar_the_more_stones_stay_together() {
    let held = [0.0, 0.5, 1.0].map(|mortar| {
        let stage = Stage::new(tower(mortar, 14.0, 0.0, 4.0));
        stage.bake();
        pairs_that_hold(&stage, 4.0)
    });
    println!("pairs that hold with mortar 0, 0.5, 1: {held:?}");
    assert!(3 * held[0] < held[1] && held[1] < held[2], "{held:?}");
}

/// The lumps, what their bonds feel and which are broken are part of what a bake goes on from.
#[test]
fn a_tower_in_mortar_gives_the_same_files_twice_and_when_it_was_interrupted() {
    let [whole, broken] = [0, 1].map(|_| Stage::new(tower(0.6, 14.0, 0.0, 3.0)));
    whole.bake();
    broken.bake();
    assert_eq!(whole.files(), broken.files());
    // as if it had been stopped in its third second
    std::fs::remove_file(broken.home().join("bake.json")).unwrap();
    let mut short = Stage::new(tower(0.6, 14.0, 0.0, 2.0));
    short.bake();
    std::fs::remove_file(short.home().join("bake.json")).unwrap();
    short.film = whole.film.clone();
    let done = short.bake();
    assert_eq!((done.calculated, done.kept), (1, 2));
    assert_eq!(whole.files(), short.files());
}

#[test]
fn a_hit_stands_in_the_table_with_its_time_place_speed_and_strength() {
    let mut film = tower(0.0, 0.0, 0.0, 2.0);
    // one brick, 2 m above the ground
    film["objects"][1]["build"]["table"] = json!({"id": {"u32": [7]}, "rest_place": {"vec3": [[1.0, 2.0, 2.15]]},
        "full_size": {"vec3": [[0.5, 0.4, 0.3]]}});
    let stage = Stage::new(film);
    let done = stage.bake();
    let hits = &done.hits[0];
    let table = rendom_scene::TableFile::read_file(stage.home().join(&hits.file))
        .unwrap()
        .columns;
    let first = (
        table.i32s("tick").unwrap()[0],
        table.f32s("speed").unwrap()[0],
        table.f32s("strength").unwrap()[0],
    );
    let (time, speed) = ((2.0_f32 * 2.0 / 9.81).sqrt(), (2.0_f32 * 2.0 * 9.81).sqrt());
    assert!(
        (first.0 as f32 / 48_000.0 - time).abs() < 0.03,
        "{first:?} for {time} s"
    );
    assert!((first.1 - speed).abs() < 0.2, "{first:?} for {speed} m/s");
    // 120 kg stopped, and thrown back a little
    assert!(
        first.2 > 0.5 * 120.0 * speed && first.2 < 1.3 * 120.0 * speed,
        "{first:?}"
    );
    assert_eq!(table.u32s("stone").unwrap()[0], 7);
    assert!(far(table.vec3s("place").unwrap()[0], [1.0, 2.0, 0.0]) < 0.4);
    assert_eq!(table.i32s("tick").unwrap().len(), hits.rows);
}

#[test]
fn an_operator_that_only_writes_heat_may_stand_beside_a_simulation() {
    let with = |reads: Value, writes: Value| {
        let mut film = tower(0.0, 0.0, 0.0, 1.0);
        film["film"] = json!({"operators": [{"name": "cool", "about": "cools", "file": "cool.slang",
            "reads": reads, "writes": writes, "parameters": {"at": "time"}}]});
        film["objects"][1]["build"]["operators"] = json!([
            {"name": "rest", "operator": "stop", "set": {"at": 0}},
            {"name": "cooling", "operator": "cool", "inputs": ["rest"], "set": {"at": 0}},
            {"name": "crash", "operator": "simulate", "inputs": ["cooling"], "set": {"at": "break", "seconds": 1}}]);
        Stage::new(film)
    };
    let mut ask = |_| Ok(Box::new(Hill) as Box<dyn Distances>);
    let mut code = |stage: &Stage| {
        let done = bake(
            &stage.scene(),
            &time(AT),
            stage.folder.path(),
            None,
            &mut ask,
            &mut |_| {},
        );
        done.map(|_| ()).map_err(|error| error.code)
    };
    let heat = json!([{"name": "heat", "kind": "f32"}]);
    let mut stage = with(json!([]), heat.clone());
    assert_eq!(code(&stage), Ok(()));
    // how it cools changes nothing of where the stones are
    stage.set("/objects/1/build/operators/1/set/at", json!(0.5));
    assert!(stage.bake().up_to_date && stage.open().is_ok());
    let place = json!([{"name": "place", "kind": "vec3"}]);
    assert_eq!(
        code(&with(place.clone(), heat)),
        Err("bake.value_reads_place".into())
    );
    assert_eq!(
        code(&with(json!([]), place)),
        Err("bake.film_operator".into())
    );
}
