//! Pictures and timings of the geometry, with a plain light of their own.
//!
//! `cargo run --release -p rendom-geometry --example stills -- four --out out/geometry`
use rendom_core::math::{Turn, Vec3, add, cross, normalize, scale, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::time::sample_tick;
use rendom_core::{Column, FilmTime, Name, ObjectId, Strikes, Table, Tick, When};
use rendom_geometry::*;
use rendom_gpu::{Buffer, Device, DeviceOptions, Format, ImageDesc, Kernel};
use rendom_graph::{BufferId, Graph, Kernels, Report, Runner};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_motion::card::{Film, Joined, Mover};
use rendom_motion::{Motion, Node, Value};
use rendom_output::{PngWriteOptions, write_png};
use rendom_scene::{Build, Scene, state_at};
use rendom_shader::{Compiler, ShaderSource};
use rendom_shading::params::ParamSet;
use rendom_shading::{Look, Stone};
use std::error::Error;
use std::path::{Path, PathBuf};

const HELP: &str = "stills SCENE [options]
  SCENE
    first     tests/fixtures/first, the scene all crates share
    twin      one box as piece (left) and as field (right), parallel rays
    four      shadows and reflections between pieces and field, all four ways
    tower     films/tower: 3,141 stones, core and rock, seen by the camera of its table (frame 112)
    many      towers of flying stones around a rock
  --boxes N       stones of 'many' (3000)
  --samples N     time samples for each frame (16)
  --frame N       first frame (first: 20, many: 48)
  --frames N      frames to draw, one after the other; the last one is written (1)
  --step N        ticks from one frame to the next (2000)
  --pile          'many': 90 of 100 stones lie from the start, one in 500 lands in every frame
  --sharp         plain boxes, without the relief of slate
  --bounces N     reflections (first, twin, four: 2, many: 1)
  --size WxH      (1080x1920)
  --field FILE    another distance field for 'tower' (films/tower/shaders/field.slang)
  --near          look at the stones from close by
  --layers        also write depth, normals, motion, ids and a mask as pictures
  --validate      with the validation layer
  --out DIR       write PNG files here
  --name TEXT     name of the files (that of the scene)
  --json          one JSON object at the end";

type Any<T> = Result<T, Box<dyn Error>>;

struct Args {
    scene: String,
    boxes: usize,
    samples: u32,
    frame: Option<i64>,
    frames: u32,
    step: i64,
    pile: bool,
    sharp: bool,
    bounces: Option<u32>,
    size: [u32; 2],
    near: bool,
    field: Option<PathBuf>,
    layers: bool,
    validate: bool,
    out: Option<PathBuf>,
    name: Option<String>,
    json: bool,
}

fn args() -> Any<Args> {
    let mut words = std::env::args().skip(1);
    let scene = words.next().unwrap_or("--help".into());
    if scene.starts_with('-') {
        println!("{HELP}");
        std::process::exit(if scene == "--help" { 0 } else { 2 });
    }
    let mut a = Args {
        scene,
        boxes: 3000,
        samples: 16,
        frame: None,
        frames: 1,
        step: 2000,
        pile: false,
        sharp: false,
        bounces: None,
        size: [1080, 1920],
        near: false,
        field: None,
        layers: false,
        validate: false,
        out: None,
        name: None,
        json: false,
    };
    while let Some(word) = words.next() {
        let mut next = || words.next().ok_or(format!("{word} needs a value"));
        match word.as_str() {
            "--boxes" => a.boxes = next()?.parse()?,
            "--samples" => a.samples = next()?.parse()?,
            "--frame" => a.frame = Some(next()?.parse()?),
            "--frames" => a.frames = next()?.parse()?,
            "--step" => a.step = next()?.parse()?,
            "--bounces" => a.bounces = Some(next()?.parse()?),
            "--size" => {
                let text = next()?;
                let (w, h) = text.split_once('x').ok_or("--size is WxH")?;
                a.size = [w.parse()?, h.parse()?];
            }
            "--out" => a.out = Some(next()?.into()),
            "--name" => a.name = Some(next()?),
            "--pile" => a.pile = true,
            "--sharp" => a.sharp = true,
            "--near" => a.near = true,
            "--field" => a.field = Some(next()?.into()),
            "--layers" => a.layers = true,
            "--validate" => a.validate = true,
            "--json" => a.json = true,
            other => return Err(format!("unknown word {other}\n{HELP}").into()),
        }
    }
    if a.samples == 0 || a.frames == 0 || a.boxes == 0 || a.size.contains(&0) {
        return Err("samples, frames, boxes and size must be above 0".into());
    }
    Ok(a)
}

/// The same fields as in stage.slang.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Paint {
    object: u32,
    mirror: f32,
    check: f32,
    tint: f32,
    colour: Vec3,
    unused2: f32,
}

fn paint(object: ObjectId, colour: Vec3, check: f32, mirror: f32) -> Paint {
    Paint {
        object: object.0,
        mirror,
        check,
        tint: 0.5,
        colour,
        unused2: 0.0,
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct StageParams {
    eye: Vec3,
    parallel: u32,
    right: Vec3,
    sample: u32,
    middle: Vec3,
    samples: u32,
    up: Vec3,
    frame: u32,
    sun: Vec3,
    paints: u32,
    size: [u32; 2],
    last: u32,
    first: u32,
}

struct Object {
    id: ObjectId,
    table: Table,
    graph: rendom_motion::Graph,
    stone: Option<Stone>,
}

type CameraAt = Box<dyn Fn(Tick) -> Any<rendom_core::Camera>>;

/// What is to be drawn.
struct Stage {
    objects: Vec<Object>,
    planes: Vec<Plane>,
    field: Option<Field>,
    /// One for each object of the field.
    field_boxes: Vec<[Vec3; 2]>,
    strikes: Strikes,
    camera: CameraAt,
    /// Metres from the middle to the upper edge, for parallel rays.
    parallel: Option<f32>,
    sun: Vec3,
    paints: Vec<Paint>,
    shutter: i64,
    frame: i64,
    bounces: u32,
}

fn shader(name: &str) -> String {
    format!(
        "{}/examples/shaders/{name}.slang",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn fixed(pos: Vec3, target: Vec3, vfov: f32) -> CameraAt {
    Box::new(move |_| {
        Ok(rendom_core::Camera {
            pos,
            target,
            vfov,
            focus: 1.0,
            aperture: 0.0,
            shift: [0.0; 2],
        })
    })
}

fn stones(id: u32, list: &[(Vec3, Vec3, Turn)], cut: Option<Stone>) -> Object {
    Object {
        id: ObjectId(id),
        table: Table::default()
            .with("id", Column::U32((1..=list.len() as u32).collect()))
            .with(
                "rest_place",
                Column::Vec3(list.iter().map(|s| s.0).collect()),
            )
            .with(
                "full_size",
                Column::Vec3(list.iter().map(|s| s.1).collect()),
            )
            .with(
                "rest_turn",
                Column::Turn(list.iter().map(|s| s.2).collect()),
            ),
        graph: rendom_motion::Graph::default(),
        stone: cut,
    }
}

fn yaw(radians: f32) -> Turn {
    turn_around([0.0, 0.0, 1.0], radians)
}

fn floor(id: u32) -> Plane {
    Plane::new(
        ObjectId(id),
        [0.0, 0.0, -0.1],
        yaw(0.0),
        [400.0, 400.0, 0.2],
    )
}

fn first(a: &Args, cut: Option<Stone>) -> Any<Stage> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/first");
    let text = std::fs::read_to_string(folder.join("scene.json"))?;
    let scene = Scene::read("scene.json", &text)?;
    let time: FilmTime = serde_json::from_str(&std::fs::read_to_string(folder.join("time.json"))?)?;
    let (mut objects, mut planes, mut paints) = (vec![], vec![], vec![]);
    let mut field_boxes = vec![];
    for object in &scene.objects {
        let grey = |mirror| paint(object.id(), [0.32, 0.34, 0.38], 0.25, mirror);
        match &object.build {
            Build::Plane => {
                planes.push(Plane::new(
                    object.id(),
                    object.at,
                    object.turn(),
                    object.size,
                ));
                paints.push(paint(object.id(), [0.07, 0.07, 0.08], 0.0, 0.25));
            }
            Build::Field => {
                let half = object.size.map(|x| 0.5 * x + 0.01);
                field_boxes.push([sub(object.at, half), add(object.at, half)]);
                paints.push(grey(0.0));
            }
            _ => {
                if let Some((table, graph)) = object.pieces() {
                    objects.push(Object {
                        id: object.id(),
                        table,
                        graph: graph.clone(),
                        stone: cut,
                    });
                }
                paints.push(grey(0.0));
            }
        }
    }
    let field = scene
        .film
        .distance
        .as_ref()
        .map(|f| Field::new(folder.join(f)));
    let strikes = time.strikes.clone();
    let camera: CameraAt = {
        let strikes = strikes.clone();
        Box::new(move |tick| Ok(state_at(&scene, &strikes, tick)?.camera))
    };
    Ok(Stage {
        objects,
        planes,
        field,
        field_boxes,
        strikes,
        camera,
        parallel: None,
        sun: normalize([-0.5, -0.6, 0.62]),
        paints,
        shutter: 1000,
        frame: a.frame.unwrap_or(20),
        bounces: 2,
    })
}

fn twin() -> Stage {
    let target = [0.0, 0.0, 0.45];
    let way = normalize([0.0, 1.0, -0.62]);
    Stage {
        objects: vec![stones(
            1,
            &[([-1.0, 0.0, 0.45], [0.8, 0.6, 0.9], yaw(0.6))],
            None,
        )],
        planes: vec![floor(5)],
        field: Some(Field::new(shader("twin"))),
        field_boxes: vec![[[0.3, -0.8, -0.01], [1.7, 0.8, 1.0]]],
        strikes: Strikes::default(),
        camera: fixed(sub(target, scale(way, 9.0)), target, 30.0),
        // 2 m from one box to the other are then exactly 500 pixels of 1920
        parallel: Some(3.84),
        // steep, so that the shadow of the left box does not reach the right one
        sun: normalize([-0.55, -0.35, 1.0]),
        paints: vec![
            Paint {
                tint: 0.0,
                ..paint(ObjectId(1), [0.45, 0.42, 0.38], 0.0, 0.0)
            },
            paint(ObjectId(78), [0.45, 0.42, 0.38], 0.0, 0.0),
            paint(ObjectId(5), [0.3, 0.3, 0.32], 0.0, 0.0),
        ],
        shutter: 0,
        frame: 0,
        bounces: 0,
    }
}

fn four(cut: Option<Stone>) -> Stage {
    let mut wall = Vec::new();
    for course in 0..5 {
        for i in 0..5 {
            let x = -1.9 + 0.62 * i as f32 + 0.3 * (course % 2) as f32;
            wall.push((
                [x, 2.3, 0.16 + 0.31 * course as f32],
                [0.6, 0.35, 0.3],
                yaw(0.0),
            ));
        }
    }
    let loose = [
        ([-1.55, -0.95, 0.9], [0.34, 0.3, 1.8], yaw(0.3)),
        ([0.95, -0.7, 0.25], [0.7, 0.45, 0.5], yaw(-0.35)),
        (
            [0.85, -0.65, 0.72],
            [0.5, 0.4, 0.42],
            turn_around(normalize([0.2, 0.1, 1.0]), 0.5),
        ),
        (
            [-0.2, -0.2, 3.1],
            [0.6, 0.4, 0.35],
            turn_around(normalize([1.0, 0.6, 0.3]), 0.9),
        ),
    ];
    // a polished slab that stands behind the matt ball and shows it
    let slab = [([0.95, 1.35, 0.76], [1.7, 0.12, 1.5], yaw(-0.42))];
    Stage {
        objects: vec![
            stones(1, &wall, cut),
            stones(2, &loose, cut),
            stones(3, &slab, cut),
        ],
        planes: vec![floor(5)],
        field: Some(Field::new(shader("four"))),
        field_boxes: vec![
            [[-1.66, -0.51, -0.01], [-0.04, 1.11, 1.61]],
            [[-0.01, 0.14, 1.59], [1.51, 1.66, 3.11]],
        ],
        strikes: Strikes::default(),
        camera: fixed([0.1, -8.0, 2.2], [0.0, 0.4, 1.55], 34.0),
        parallel: None,
        sun: normalize([-0.62, -0.75, 0.62]),
        paints: vec![
            paint(ObjectId(1), [0.42, 0.33, 0.24], 0.0, 0.0),
            paint(ObjectId(2), [0.24, 0.31, 0.42], 0.0, 0.0),
            paint(ObjectId(3), [0.05, 0.06, 0.07], 0.0, 0.75),
            paint(ObjectId(81), [0.5, 0.46, 0.4], 0.0, 0.0),
            paint(ObjectId(82), [0.05, 0.05, 0.05], 0.0, 0.85),
            paint(ObjectId(5), [0.16, 0.16, 0.17], 0.0, 0.0),
        ],
        shutter: 0,
        frame: 0,
        bounces: 2,
    }
}

/// Round towers of 3,000 stones on and around a rock, built stone by stone from far away.
fn many(a: &Args, cut: Option<Stone>) -> Stage {
    let towers = a.boxes.div_ceil(3000);
    let mut rows: Vec<(i32, usize)> = Vec::with_capacity(a.boxes);
    let roll = |i: usize, n: u32| unit(of_element(i as u32, n));
    let open = a.frame.unwrap_or(48) * 2000;
    for i in 0..a.boxes {
        let course = (i % 3000) / 30;
        // all stones of a course arrive within 0.7 s, the courses 40 ms apart
        let mut arrive = (48_000.0 * (0.04 * course as f64 + 0.7 * f64::from(roll(i, 90)))) as i32;
        if a.pile {
            // nine of ten lie, the others go on landing, one in 500 of all in each frame
            let coming = i % 10 == 9;
            arrive = if coming {
                open as i32 + (of_element(i as u32, 90) % 100_000) as i32 + 1
            } else {
                -100_000 + (i % 1000) as i32
            };
        }
        rows.push((arrive, i));
    }
    rows.sort_unstable();
    let (mut place, mut size, mut turn, mut start, mut spin) =
        (vec![], vec![], vec![], vec![], vec![]);
    for (_, i) in &rows {
        let (i, tower, course) = (*i, i / 3000, (i % 3000) / 30);
        let around = tower as f32 * 2.39996;
        let out = 1.75 * (tower as f32 * 1.35).sqrt();
        let radius = 1.5 - 0.175 * (tower % 3) as f32;
        let angle = ((i % 30) as f32 + 0.5 * (course % 2) as f32) * std::f32::consts::TAU / 30.0;
        let foot = if towers == 1 { 0.6 } else { 1.6 - 0.09 * out };
        let at = [
            out * around.cos() + radius * angle.cos(),
            0.8 * out * around.sin() + radius * angle.sin(),
            foot + 0.16 * course as f32,
        ];
        place.push(at);
        // across the wall, along the wall, high
        size.push([
            0.26 + 0.06 * roll(i, 91),
            radius * 0.2 * (0.9 + 0.1 * roll(i, 92)),
            0.156,
        ]);
        turn.push(yaw(angle + 0.06 * (roll(i, 93) - 0.5)));
        let (way, far) = (std::f32::consts::TAU * roll(i, 94), 5.0 + 9.0 * roll(i, 95));
        start.push(add(
            at,
            [
                far * way.cos(),
                0.9 * far * way.sin(),
                7.0 * roll(i, 96) - 1.0,
            ],
        ));
        spin.push([0, 1, 2].map(|n| 8.0 * (roll(i, 97 + n) - 0.5)));
    }
    let name = |text: &str| Name::new(text).expect("a name");
    let table = Table::default()
        .with(
            "id",
            Column::U32(rows.iter().map(|r| r.1 as u32 + 1).collect()),
        )
        .with("arrive", Column::I32(rows.iter().map(|r| r.0).collect()))
        .with("rest_place", Column::Vec3(place))
        .with("full_size", Column::Vec3(size))
        .with("rest_turn", Column::Turn(turn))
        .with("start_place", Column::Vec3(start))
        .with("spin", Column::Vec3(spin))
        .with("lift", Column::F32(vec![0.6; a.boxes]));
    let graph = rendom_motion::Graph {
        nodes: vec![Node {
            name: name("fly"),
            operator: name("arrival"),
            inputs: vec![],
            set: [
                (name("land"), Value::Time(When::tick(Tick(0)))),
                (name("flight"), Value::Number(1.2)),
                (name("power"), Value::Number(2.0)),
            ]
            .into(),
        }],
    };
    let camera = match (a.near, towers) {
        (true, _) => fixed([1.6, -7.5, 8.6], [0.2, 0.0, 8.0], 34.0),
        (_, 1) => fixed([5.0, -31.0, 7.5], [0.0, 0.0, 8.2], 34.0),
        _ => fixed([9.0, -52.0, 16.0], [0.0, 0.0, 6.5], 34.0),
    };
    Stage {
        objects: vec![Object {
            id: ObjectId(1),
            table,
            graph,
            stone: cut,
        }],
        planes: vec![floor(5)],
        field: Some(Field::new(shader("rock"))),
        field_boxes: vec![[[-15.0, -12.5, -8.0], [15.0, 12.5, 5.2]]],
        strikes: Strikes::default(),
        camera,
        parallel: None,
        sun: normalize([-0.55, -0.62, 0.55]),
        paints: vec![
            paint(ObjectId(1), [0.42, 0.36, 0.29], 0.0, 0.0),
            paint(ObjectId(77), [0.16, 0.17, 0.19], 0.0, 0.0),
            paint(ObjectId(5), [0.02, 0.03, 0.04], 0.0, 0.6),
        ],
        shutter: 1000,
        frame: a.frame.unwrap_or(48),
        bounces: 1,
    }
}

/// The proof tower from its tables.
fn tower(a: &Args, cut: Option<Stone>) -> Any<Stage> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../films/tower");
    // the numbers of a table by the names of its columns; words become NaN
    let table = |name: &str| -> Any<Vec<std::collections::HashMap<String, f64>>> {
        let text = std::fs::read_to_string(folder.join(name))?;
        let mut lines = text.lines();
        let names: Vec<&str> = lines.next().ok_or("an empty table")?.split(',').collect();
        let row = |line: &str| {
            let values = line.split(',').map(|v| v.parse().unwrap_or(f64::NAN));
            names.iter().map(|n| n.to_string()).zip(values).collect()
        };
        Ok(lines.map(row).collect())
    };
    let name = |text: &str| Name::new(text).expect("a name");
    let mut rows = table("stones.csv")?;
    rows.sort_by(|a, b| {
        a["arrive_s"]
            .total_cmp(&b["arrive_s"])
            .then(a["id"].total_cmp(&b["id"]))
    });
    let vec3 =
        |names: [&str; 3]| Column::Vec3(rows.iter().map(|r| names.map(|n| r[n] as f32)).collect());
    let words = |name: &str| Column::U32(rows.iter().map(|r| r[name] as u32).collect());
    let turn = |r: &std::collections::HashMap<String, f64>| {
        let t = ["rot_x", "rot_y", "rot_z", "rot_w"].map(|n| r[n]);
        let length = t.iter().map(|x| x * x).sum::<f64>().sqrt();
        t.map(|x| (x / length) as f32)
    };
    let stones = Table::default()
        .with("id", words("id"))
        .with("seed", words("seed"))
        .with("rest_place", vec3(["rest_x", "rest_y", "rest_z"]))
        .with("rest_turn", Column::Turn(rows.iter().map(turn).collect()))
        .with("full_size", vec3(["size_x", "size_y", "size_z"]))
        .with("anchor_place", vec3(["anchor_x", "anchor_y", "anchor_z"]))
        .with("start_place", vec3(["start_x", "start_y", "start_z"]))
        .with("spin", vec3(["spin_x", "spin_y", "spin_z"]))
        .with(
            "lift",
            Column::F32(rows.iter().map(|r| r["arc_lift_m"] as f32).collect()),
        )
        .with(
            "arrive",
            Column::I32(
                rows.iter()
                    .map(|r| (r["arrive_s"] * 48_000.0).round() as i32)
                    .collect(),
            ),
        );
    let views: Vec<rendom_core::Camera> = table("camera.csv")?
        .iter()
        .map(|r| rendom_core::Camera {
            pos: ["pos_x", "pos_y", "pos_z"].map(|n| r[n] as f32),
            target: ["target_x", "target_y", "target_z"].map(|n| r[n] as f32),
            vfov: r["vfov_deg"] as f32,
            focus: 1.0,
            aperture: 0.0,
            shift: [0.0; 2],
        })
        .collect();
    let near = a.near;
    let camera: CameraAt = Box::new(move |tick| {
        let at = (tick.0 as f64 / 2000.0).clamp(0.0, (views.len() - 1) as f64);
        let (one, two) = (
            views[at as usize],
            views[(at as usize + 1).min(views.len() - 1)],
        );
        let part = at.fract() as f32;
        let mix = |a, b| rendom_core::math::mix(a, b, part);
        let mut camera = one;
        camera.pos = mix(one.pos, two.pos);
        camera.target = mix(one.target, two.target);
        if near {
            // beside the wall, 9 m away
            camera.pos = [16.5, -10.0, 8.0];
            camera.target = [14.3, -1.0, 7.0];
        }
        Ok(camera)
    });
    let id = |text: &str| name(text).object_id();
    let fly = Node {
        name: name("fly"),
        operator: name("arrival"),
        inputs: vec![],
        set: [
            (name("land"), Value::Time(When::tick(Tick(0)))),
            (name("flight"), Value::Number(0.62)),
            (name("power"), Value::Number(2.2)),
        ]
        .into(),
    };
    Ok(Stage {
        objects: vec![Object {
            id: ObjectId(1),
            table: stones,
            graph: rendom_motion::Graph { nodes: vec![fly] },
            stone: cut,
        }],
        planes: vec![Plane::new(
            ObjectId(5),
            [0.0, 0.0, -13.1],
            yaw(0.0),
            [2000.0, 2000.0, 0.2],
        )],
        field: Some(Field::new(match &a.field {
            Some(file) => file.clone(),
            None => folder.join("shaders/field.slang"),
        })),
        // the boxes of rock and tower_core in films/tower/tower.scene.json
        field_boxes: vec![
            [[-2.46, -12.46, -22.01], [30.46, 20.46, 0.01]],
            [[8.93, -1.07, -0.01], [19.07, 9.07, 50.77]],
        ],
        strikes: Strikes::default(),
        camera,
        parallel: None,
        sun: normalize([-0.55, -0.62, 0.5]),
        paints: vec![
            paint(ObjectId(1), [0.32, 0.36, 0.42], 0.0, 0.0),
            paint(id("rock"), [0.16, 0.17, 0.19], 0.0, 0.0),
            paint(id("tower_core"), [0.05, 0.05, 0.05], 0.0, 0.0),
            paint(ObjectId(5), [0.02, 0.03, 0.04], 0.0, 0.6),
        ],
        shutter: 1000,
        frame: a.frame.unwrap_or(112),
        bounces: 1,
    })
}

/// Median and 95th percentile.
fn spread(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_by(f64::total_cmp);
    [0.5, 0.95].map(|p| values[((values.len() - 1) as f64 * p).round() as usize])
}

struct Player<'a> {
    stage: &'a Stage,
    args: &'a Args,
    gpu: Device,
    kernels: Kernels,
    geometry: Geometry,
    movers: Vec<(Mover, Kernel)>,
    motions: Vec<Motion<'a>>,
    ours: [Kernel; 3],
    paints: Buffer,
    places: [Buffer; 2],
    runner: Runner,
}

/// What one frame has given.
struct Drawn {
    pixels: Option<Vec<[f32; 4]>>,
    layers: Option<Vec<(&'static str, Vec<[f32; 3]>)>>,
    report: Report,
    counts: Counts,
    landed: usize,
}

impl<'a> Player<'a> {
    fn new(gpu: &Device, stage: &'a Stage, args: &'a Args) -> Any<Self> {
        let rest = stage
            .objects
            .iter()
            .map(|o| o.table.pieces(o.id))
            .collect::<Result<Vec<_>, _>>()?;
        let pieces = rest.iter().zip(&stage.objects);
        let world = World {
            pieces: pieces
                .map(|(rest, o)| Pieces {
                    rest,
                    stone: o.stone,
                })
                .collect(),
            planes: stage.planes.clone(),
            field: stage.field.clone(),
            ..World::default()
        };
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let geometry = Geometry::new(gpu, &mut kernels, &world)?;
        let mut movers = vec![];
        for o in &stage.objects {
            let mover = Mover::new(gpu, &o.table, &o.graph, &Film::default())?;
            let id = kernels.add(mover.source().clone())?;
            movers.push((mover, kernels.get(id).clone()));
        }
        let motions = stage.objects.iter();
        let motions = motions.map(|o| Motion::new(&o.table, &o.graph, &stage.strikes));
        let mut ours = vec![];
        for name in ["camera", "ask", "light"] {
            let source = ShaderSource::file(shader(name))
                .include_dir(rendom_core::SLANG_FOLDER)
                .include_dir(SLANG_FOLDER);
            let id = kernels.add(source)?;
            ours.push(kernels.get(id).clone());
        }
        let empty = vec![0u32; 12 * geometry.rows().max(1) as usize];
        Ok(Self {
            stage,
            args,
            motions: motions.collect::<Result<_, _>>()?,
            movers,
            ours: ours.try_into().map_err(|_| "three kernels")?,
            paints: gpu.upload("paints", &stage.paints)?,
            places: [
                gpu.upload("places", &empty)?,
                gpu.upload("places next", &empty)?,
            ],
            runner: Runner::new(gpu),
            gpu: gpu.clone(),
            kernels,
            geometry,
        })
    }

    fn landed(&self, open: Tick, close: Tick) -> Vec<usize> {
        self.motions.iter().map(|m| m.landed(open, close)).collect()
    }

    /// Lets the pieces that have not landed go to where they are at a tick.
    fn go(&self, g: &mut Graph, to: &Buffer, landed: &[usize], tick: Tick) -> Any<BufferId> {
        let now = g.buffer(to);
        let rest = g.buffer(self.geometry.rest());
        for (i, (mover, kernel)) in self.movers.iter().enumerate() {
            let joined = Joined {
                rest,
                now,
                rows: self.geometry.rows(),
                first: self.geometry.first_row(i).unwrap_or(0),
                values: &[],
            };
            let rows = landed[i] as u32..mover.rows();
            mover.pass(g, kernel, &joined, &self.stage.strikes, tick, rows)?;
        }
        Ok(now)
    }

    fn draw(&mut self, n: u32, keep: bool) -> Any<Drawn> {
        let (stage, a) = (self.stage, self.args);
        let open = Tick(stage.frame * 2000 + i64::from(n) * a.step);
        let next_open = Tick(open.0 + a.step);
        let landed = self.landed(open, Tick(open.0 + stage.shutter));
        let mut g = Graph::new(format!("frame {n}"));
        let mut now = self.geometry.frame(&mut g, &landed)?;
        let [w, h] = a.size;
        let pixels = u64::from(w) * u64::from(h);
        let sum = g.temp_image("sum", ImageDesc::new(w, h, Format::Rgba32Float));
        let share = g.temp_buffer("share", 4 * pixels);
        let paints = g.buffer(&self.paints);
        let mut layers = None;
        for sample in 0..a.samples {
            let tick = sample_tick(open, Tick(stage.shutter), sample);
            let camera = (stage.camera)(tick)?;
            let places = self.go(&mut g, &self.places[0], &landed, tick)?;
            let moment = Moment {
                tick,
                frame: n,
                field: &stage.field_boxes,
                pixel: stage.parallel.map_or(camera.pixel_size(1.0, h), |_| 0.0),
                values: None,
            };
            now.sample(&mut g, Some(places), moment)?;
            let [mut right, middle, mut up] = camera.frame(w as f32 / h as f32);
            if let Some(half) = stage.parallel {
                right = scale(normalize(right), half * w as f32 / h as f32);
                up = scale(cross(normalize(right), normalize(middle)), half);
            }
            let rays = g.temp_buffer("rays", RAY_BYTES * pixels);
            let weights = g.temp_buffer("weights", 12 * pixels);
            let bounces = a.bounces.unwrap_or(stage.bounces);
            for bounce in 0..=bounces {
                let params = StageParams {
                    eye: camera.pos,
                    parallel: u32::from(stage.parallel.is_some()),
                    right,
                    sample,
                    middle,
                    samples: a.samples,
                    up,
                    frame: n,
                    sun: stage.sun,
                    paints: stage.paints.len() as u32,
                    size: a.size,
                    last: u32::from(bounce == bounces),
                    first: u32::from(bounce == 0),
                };
                let threads = [w, h, 1];
                if bounce == 0 {
                    g.pass("camera", &self.ours[0])
                        .constants("params", &params)
                        .write("rays", rays)
                        .write("weights", weights)
                        .threads(threads);
                }
                let hits = g.temp_buffer("hits", HIT_BYTES * pixels);
                now.trace(&mut g, rays, hits, a.size);
                if a.layers && keep && bounce == 0 {
                    if sample == 0 {
                        let standing = self.landed(open, next_open);
                        let places = self.go(&mut g, &self.places[1], &standing, next_open)?;
                        let next = Next {
                            places,
                            standing: &standing,
                        };
                        let next_camera = (stage.camera)(next_open)?;
                        let view = View {
                            camera,
                            next_camera,
                            next_tick: next_open,
                            size: a.size,
                        };
                        let l = now.layers(&mut g, rays, hits, Some(next), &view)?;
                        layers =
                            Some([l.depth, l.normals, l.motion, l.ids].map(|b| g.read_back(b)));
                    }
                    let first = stage.objects.last().map(|o| o.id.0);
                    let wanted = Wanted {
                        objects: first.into_iter().collect(),
                        groups: 0,
                    };
                    now.mask(&mut g, &wanted, hits, share, a.size, sample, a.samples);
                }
                let questions = g.temp_buffer("questions", RAY_BYTES * pixels);
                g.pass("ask", &self.ours[1])
                    .constants("params", &params)
                    .read("hits", hits)
                    .read("rays", rays)
                    .write("questions", questions)
                    .threads(threads);
                let free = g.temp_buffer("free", 4 * pixels);
                now.shadow(&mut g, questions, free, w * h);
                let light = g
                    .pass("light", &self.ours[2])
                    .constants("params", &params)
                    .read("paints", paints)
                    .read("hits", hits)
                    .read("free", free)
                    .update("rays", rays)
                    .update("weights", weights);
                if sample == 0 && bounce == 0 {
                    light.write("sum", sum)
                } else {
                    light.update("sum", sum)
                }
                .threads(threads);
            }
        }
        let picture = g.read_back(sum);
        let share = layers.map(|_| g.read_back(share));
        now.end(&mut g);
        let done = self.runner.run(g)?;
        let counts = self.geometry.finish(&done, now)?;
        let layers = layers.map(|[depth, normals, motion, ids]| -> Any<Vec<_>> {
            let grey = |v: f32| [v; 3];
            let depth = done.values::<f32>(depth)?;
            let far = depth.iter().copied().fold(0.0, f32::max).max(1e-3);
            let near = depth
                .iter()
                .copied()
                .filter(|d| *d > 0.0)
                .fold(far, f32::min);
            let motion = done.values::<[f32; 2]>(motion)?;
            let ids = done.values::<[u32; 2]>(ids)?;
            let show = |d: &f32| grey(if *d > 0.0 { near / d } else { 0.0 });
            let colour = |id: &[u32; 2]| match id {
                [0, 0] => [0.0; 3],
                [object, piece] => {
                    [0, 1, 2].map(|n| 0.1 + 0.9 * unit(of_element(object ^ (piece * 77), n)))
                }
            };
            Ok(vec![
                ("depth", depth.iter().map(show).collect()),
                (
                    "normals",
                    done.values::<Vec3>(normals)?
                        .iter()
                        .map(|n| n.map(|x| 0.5 + 0.5 * x))
                        .collect(),
                ),
                (
                    "motion",
                    motion
                        .iter()
                        .map(|m| [0.5 + m[0] / 200.0, 0.5 + m[1] / 200.0, 0.5])
                        .collect(),
                ),
                ("ids", ids.iter().map(colour).collect()),
                (
                    "mask",
                    done.values::<f32>(share.expect("asked"))?
                        .into_iter()
                        .map(grey)
                        .collect(),
                ),
            ])
        });
        Ok(Drawn {
            pixels: if keep {
                Some(done.values(picture)?)
            } else {
                None
            },
            layers: layers.transpose()?,
            report: done.report,
            counts,
            landed: landed.iter().sum(),
        })
    }
}

fn write(
    path: &Path,
    size: [u32; 2],
    pixels: impl Iterator<Item = [f32; 3]>,
    light: bool,
) -> Any<()> {
    let bytes = pixels.flatten().map(|x| {
        let x = x.clamp(0.0, 1.0);
        ((if light { x.powf(1.0 / 2.2) } else { x }) * 255.0 + 0.5) as u8
    });
    let size = Extent2D::new(size[0], size[1])?;
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, bytes.collect())?;
    write_png(path, &image, PngWriteOptions::default())?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

fn run(a: &Args) -> Any<()> {
    let cut = (!a.sharp).then(|| Look::defaults().slate);
    let stage = match a.scene.as_str() {
        "first" => first(a, cut)?,
        "twin" => twin(),
        "four" => four(cut),
        "many" => many(a, cut),
        "tower" => tower(a, cut)?,
        other => return Err(format!("no scene {other}\n{HELP}").into()),
    };
    let gpu = Device::new(DeviceOptions {
        validation: a.validate,
        ..Default::default()
    })?;
    let mut player = Player::new(&gpu, &stage, a)?;
    // when many frames are measured, the first tenth of them only warms up
    let warm = if a.frames >= 20 { a.frames / 10 } else { 0 };
    let mut drawn = vec![];
    for n in 0..a.frames {
        drawn.push(player.draw(n, n + 1 == a.frames)?);
    }
    let last = drawn.last().expect("one frame at least");
    if let (Some(folder), Some(pixels)) = (&a.out, &last.pixels) {
        std::fs::create_dir_all(folder)?;
        let name = a.name.as_ref().unwrap_or(&a.scene);
        let colour = pixels.iter().map(|p| [0, 1, 2].map(|c| p[c] / p[3]));
        write(&folder.join(format!("{name}.png")), a.size, colour, true)?;
        for (layer, pixels) in last.layers.iter().flatten() {
            let path = folder.join(format!("{name}.{layer}.png"));
            write(&path, a.size, pixels.iter().copied(), false)?;
        }
    }
    let kept = &drawn[warm as usize..];
    let samples = f64::from(a.samples);
    let mut passes = serde_json::Map::new();
    for name in [
        "move",
        "place",
        "build",
        "trace",
        "shadow",
        "place landed",
        "build landed",
    ] {
        let ms = kept.iter().map(|d| {
            let pass = d.report.passes.iter().find(|p| p.name == name);
            // the landed pieces are built once for a frame, all others for each sample
            pass.map_or(0.0, |p| {
                p.ms / if name.ends_with("landed") {
                    1.0
                } else {
                    samples
                }
            })
        });
        let [median, high] = spread(ms.collect());
        passes.insert(name.into(), serde_json::json!([median, high]));
    }
    let builds = |d: &&Drawn| d.report.passes.iter().any(|p| p.name == "build landed");
    let (memory, _) = player.gpu.memory_use();
    let answer = serde_json::json!({
        "scene": a.scene, "size": a.size, "samples": a.samples, "frames": kept.len(),
        "pieces": player.geometry.rows(), "landed": [kept[0].landed, last.landed],
        "frames_that_built_landed": kept.iter().filter(builds).count(),
        "ms_per_sample_or_landed_build": passes,
        "gpu_ms": spread(kept.iter().map(|d| d.report.gpu_ms).collect()),
        "wall_ms": spread(kept.iter().map(|d| d.report.wall_ms).collect()),
        "counts": last.counts, "ran_out_share": last.counts.ran_out_share(),
        "most_ran_out_share": kept.iter().map(|d| d.counts.ran_out_share()).fold(0.0, f64::max),
        "structure_mb": player.geometry.structure_bytes() as f64 / 1e6,
        "memory_mb": memory as f64 / 1e6,
        "driver": player.gpu.info().driver,
    });
    if a.json {
        println!("{answer}");
    } else {
        println!("{answer:#}");
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match args().and_then(|a| run(&a)) {
        Ok(()) => 0.into(),
        Err(e) => {
            eprintln!("{e}");
            1.into()
        }
    }
}
