//! Operators and the film's own distance field: the same ball as a shape with a plain version and as a Slang file.

use rendom_core::math::{dot, sub};
use rendom_core::{Column, FilmTime, PieceNow, Table, Tick, random};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Runner};
use rendom_motion::field::Field;
use rendom_motion::pieces_at;
use rendom_motion::scatter::{Amount, Distance, Scatter, on_field};
use rendom_render::parts::{Moment, Pieces, World};
use rendom_render::field::Field as FilmField;
use rendom_render::shaders::Shaders;
use rendom_render::{Film, Parts};
use rendom_scene::{Build, Scene, state_at};
use serde_json::json;
use std::sync::{LazyLock, Mutex};

static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

/// A ball whose radius hangs on a track, so that the operators need the values of the film as well.
const BALL: &str = "import film;\nimport names;\nFieldPoint film_distance(float3 place, FilmMoment moment)\n{\n    \
                    float3 own = place - float3(1, 0, 0);\n    return { length(own) - filmValue(VALUE_WIDE), OBJECT_BALL, own };\n}\n";

fn thrown(rows: u32) -> Table {
    let unit = |id: u32, n: u32| 2.0 * random::unit(random::of_element(id, 100 + n)) - 1.0;
    let places = (0..rows).map(|i| {
        [
            3.0 * unit(i, 0) - 7.0,
            3.0 * unit(i, 1),
            3.0 * unit(i, 2) + 1.0,
        ]
    });
    let speeds = (0..rows).map(|i| [6.0 + unit(i, 3), 2.0 * unit(i, 4), 2.0 * unit(i, 5)]);
    let sizes = (0..rows).map(|i| [0.3 + 0.2 * unit(i, 6), 0.3, 0.3 + 0.2 * unit(i, 7)]);
    Table::default()
        .with("id", Column::U32((0..rows).collect()))
        .with("rest_place", Column::Vec3(places.collect()))
        .with("full_size", Column::Vec3(sizes.collect()))
        .with("fall_speed", Column::Vec3(speeds.collect()))
        .with("fall_after", Column::I32(vec![0; rows as usize]))
        .with("tumble", Column::Vec3(vec![[0.0, 3.0, 0.0]; rows as usize]))
}

fn scene(shape: &str) -> Scene {
    let node = |name: &str, operator: &str, inputs: &[&str], set: serde_json::Value| json!({"name": name, "operator": operator, "inputs": inputs, "set": set});
    let film = json!({"schema": "rendom.scene/1", "name": "t", "frame": [1, 1], "seed": 3, "film": {"distance": "ball.slang"},
        "objects": [
            {"name": "ball", "class": "free", "size": [4, 4, 4], "at": [1, 0, 0], "look": "grey", "build": {"kind": "field"}},
            {"name": "stones", "class": "free", "size": [9, 9, 9], "at": [0, 0, 0], "look": "grey", "build": {"kind": "pieces", "table": thrown(4_000),
             "operators": [
                node("fall", "fall", &[], json!({"at": 0, "gravity": 1.5, "floor": -9})),
                node("lead", "follow", &["fall"], json!({"at": 0, "shape": shape, "middle": [1, 0, 0], "size": [4, 4, 4], "lasts": 1})),
                node("draw", "attract", &["lead"], json!({"at": 1, "to": shape, "middle": [1, 0, 0], "size": [4, 4, 4], "takes": 0.4, "gap": 0.1})),
                node("out", "follow", &["draw"], json!({"at": 0, "way": "clear", "shape": shape, "middle": [1, 0, 0], "size": [4, 4, 4]}))]}}],
        "looks": {"grey": {"kind": "material.plain"}},
        "tracks": {"wide": [{"at": 0, "value": 2}]},
        "shots": [{"name": "s", "from": 0, "to": 3, "camera": [{"at": 0, "pos": [0, -20, 0], "target": [0, 0, 0], "vfov": 30}]}]});
    Scene::read("scene.json", &film.to_string()).unwrap()
}

#[test]
fn stones_meet_the_field_of_the_film_as_they_meet_the_same_plain_shape() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("ball.slang"), BALL).unwrap();
    let time = json!({"rate": [24, 1], "end": 144000, "strikes": {}}).to_string();
    let time = FilmTime::read("time.json", &time).unwrap();
    let (asks, plain) = (scene("film"), scene("ball"));
    let film = Film {
        scene: &asks,
        time: &time,
        folder: folder.path(),
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let mut shaders = Shaders::new(&gpu, film.folder);
    let world = World::new(&shaders, &asks).unwrap();
    let parts = Parts::simple(&mut shaders, &world, film).unwrap();
    let mut runner = Runner::new(&gpu);
    let Build::Pieces {
        table, operators, ..
    } = &plain.objects[1].build
    else {
        panic!("stones")
    };
    let free = rendom_motion::Graph {
        nodes: operators.nodes[..1].to_vec(),
    };
    let (mut worst, mut met) = (0.0_f32, 0);
    // the last moment first: none hangs on another
    for tick in [100_000, 12_000, 48_000, 60_000, 30_000, 0] {
        let state = state_at(&asks, &time.strikes, Tick(tick)).unwrap();
        let mut passes = Graph::new("move");
        let now = passes.temp_buffer("now", 48 * u64::from(world.rows));
        passes.fill(now, 0);
        let joined = Pieces {
            rest: passes.buffer(&world.rest),
            now,
            rows: world.rows,
            values: &[],
        };
        let moment = Moment {
            film,
            state: &state,
            tick: tick as i32,
            frame: 0,
            sample: 0,
            size: [9, 9],
        };
        parts
            .movers
            .iter()
            .for_each(|mover| mover.record(&mut passes, joined, &moment).unwrap());
        let back = passes.read_back(now);
        let card: Vec<PieceNow> = runner.run(passes).unwrap().values(back).unwrap();
        let of = |graph| {
            pieces_at(
                table,
                plain.objects[1].id(),
                graph,
                &time.strikes,
                Tick(tick),
            )
            .unwrap()
        };
        for ((card, plain), flies) in card.iter().zip(of(operators)).zip(of(&free)) {
            let off = sub(card.place, plain.place);
            worst = worst.max(dot(off, off).sqrt());
            met += usize::from(plain.place != flies.place);
            let reach = 0.5 * dot(card.size, card.size).sqrt();
            assert!(
                Field::Ball([1.0, 0.0, 0.0], 2.0).at(card.place).1 - reach > -1e-4,
                "through the surface: {card:?}"
            );
        }
    }
    println!("at most {:.3} mm apart, {met} times led", worst * 1e3);
    // the way out is measured here with four questions to the field, not known as for the plain ball
    assert!(worst < 5e-3 && met > 4_000, "{worst} {met}");
}

#[test]
fn points_are_strewn_on_the_field_of_the_film() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("ball.slang"), BALL).unwrap();
    let time = json!({"rate": [24, 1], "end": 144000, "strikes": {}}).to_string();
    let time = FilmTime::read("time.json", &time).unwrap();
    let scene = scene("film");
    let film = Film { scene: &scene, time: &time, folder: folder.path() };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let mut probe = FilmField::new(&gpu, film, Tick(0)).unwrap();
    let mut ball = Field::Ball([1.0, 0.0, 0.0], 2.0);
    let how = Scatter {
        amount: Amount::Count(2_000),
        ..Scatter::default()
    };
    let points = on_field(&mut probe, [-1.1, -2.1, -2.1], [3.1, 2.1, 2.1], &how).unwrap();
    let places = points.vec3s("rest_place").unwrap();
    let off = ball
        .distances(places)
        .unwrap()
        .into_iter()
        .map(f32::abs)
        .fold(0.0, f32::max);
    println!(
        "{} points at most {off:.1e} m from the surface",
        places.len()
    );
    // a tenth of a per cent of 4 m would be 4 mm
    assert!(places.len() == 2_000 && off < 1e-5);
}
