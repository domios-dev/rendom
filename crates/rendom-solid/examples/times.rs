//! Run with `cargo run -p rendom-solid --release --example times -- DIR`.
//! DIR receives a generated glTF and its buffer for the million-triangle check.
//! Use `--first SCENE` to time one scene load, tree preparation and first question.
use rendom_core::{Error, FilmTime, FrameRate, Strikes, Tick};
use rendom_scene::{Scene, Snapshot};
use rendom_solid::{Capsule, Solid, What};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const REPEATS: usize = 20;
const GRID: u32 = 1_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("give a directory for the generated mesh")?;
    if path == "--first" {
        return first(Path::new(&args.next().ok_or("give a scene file")?));
    }
    let path = Path::new(&path);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut scene = Scene::load_file(fixtures.join("scene.json"))?;
    let door = scene.object("door").unwrap().clone();
    let turning = scene.object("turning").unwrap().clone();
    scene.objects = (0..GRID)
        .map(|row| {
            let moving = row < 100;
            let mut object = if moving {
                turning.clone()
            } else {
                door.clone()
            };
            object.name = rendom_core::Name::new(&format!("mesh_{row}")).unwrap();
            let dx = (row % 40) as f32 * 8.0;
            let dy = (row / 40) as f32 * 8.0;
            object.at = [dx, dy, 1.5];
            for key in &mut object.keys {
                key.pos = Some(key.pos.map_or(object.at, |p| [p[0] + dx, p[1] + dy, p[2]]));
            }
            object
        })
        .collect();
    let timed = snapshot(scene.clone(), &fixtures)?;
    let film = timed.film();
    let solid = Solid::prepare(&timed)?;
    let states = (0..=REPEATS)
        .map(|step| film.state_at(Tick((step as i64) * 2_000)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut at = Vec::new();
    let mut ray = Vec::new();
    let mut sweep = Vec::new();
    let body = Capsule {
        radius: 0.3,
        height: 1.8,
    };
    for (run, state) in states.iter().enumerate() {
        let timer = Instant::now();
        let here = black_box(solid.at(black_box(film), black_box(state))?);
        let at_us = timer.elapsed().as_secs_f64() * 1e6;
        let timer = Instant::now();
        for row in 0..GRID {
            let x = (row % 40) as f32 * 8.0 + 1.0;
            let y = (row / 40) as f32 * 8.0;
            black_box(here.between(
                black_box([x, y - 3.0, 1.0]),
                [x, y + 3.0, 1.0],
                What::Walls,
            )?);
        }
        let ray_us = timer.elapsed().as_secs_f64() * 1e6 / f64::from(GRID);
        let timer = Instant::now();
        for row in 0..GRID {
            let x = (row % 40) as f32 * 8.0 + 1.0;
            let y = (row / 40) as f32 * 8.0;
            black_box(here.sweep(
                body,
                black_box([x, y - 0.33, 0.3]),
                [x, y - 0.28, 0.3],
                What::Walls,
            )?);
        }
        let sweep_us = timer.elapsed().as_secs_f64() * 1e6 / f64::from(GRID);
        if run > 0 {
            at.push(at_us);
            ray.push(ray_us);
            sweep.push(sweep_us);
        }
    }
    print("at (us)", at);
    print("ray (us)", ray);
    print("sweep 5 cm (us)", sweep);

    let file = million_triangles(path)?;
    let bytes = rendom_mesh::Bytes::read(&path.join(file))?;
    let digest = rendom_mesh::digest(&bytes);
    let mut object = door;
    let rendom_scene::Build::Mesh {
        file: name,
        digest: hash,
        ..
    } = &mut object.build
    else {
        unreachable!()
    };
    *name = file.into();
    *hash = digest;
    scene.objects = vec![object];
    let million = snapshot(scene, path)?;
    black_box(Solid::prepare(&million)?);
    let mut preparation = Vec::new();
    for _ in 0..REPEATS {
        let timer = Instant::now();
        let solid = black_box(Solid::prepare(black_box(&million))?);
        preparation.push(timer.elapsed().as_secs_f64() * 1000.0);
        drop(solid);
    }
    print(
        "prepare 1M triangles, including glTF load (ms)",
        preparation,
    );
    Ok(())
}

fn first(file: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let folder = file
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let start = Instant::now();
    let scene = Scene::load_file(file)?;
    let time_file = folder.join("time.json");
    let snapshot = if time_file.exists() {
        let time = FilmTime::read("time.json", &std::fs::read_to_string(time_file)?)?;
        Snapshot::unperformed(scene, time, folder, 0)?
    } else {
        snapshot(scene, folder)?
    };
    let loaded = start.elapsed();
    let solid = Solid::prepare(&snapshot)?;
    let prepared = start.elapsed();
    let film = snapshot.film();
    let first = film
        .scene
        .shots
        .first()
        .ok_or("the scene has no shot")?
        .from
        .resolve(&film.time.strikes)?;
    let state = film.state_at(first)?;
    let here = solid.at(film, &state)?;
    let evaluated = start.elapsed();
    let from = film
        .scene
        .object("vase")
        .map_or(state.camera.target, |object| object.at);
    let answer = black_box(here.below([from[0], from[1], from[2] + 20.0], 100.0, What::Ground)?);
    let answered = start.elapsed();
    println!(
        "{} objects; left out {:?}; first answer {:?}",
        film.scene.objects.len(),
        solid.left_out(),
        answer
    );
    let ms = |time: std::time::Duration| time.as_secs_f64() * 1_000.0;
    println!(
        "first question (ms): load {:.3}, prepare {:.3}, frame and at {:.3}, ray {:.3}, total {:.3}",
        ms(loaded),
        ms(prepared - loaded),
        ms(evaluated - prepared),
        ms(answered - evaluated),
        ms(answered)
    );
    Ok(())
}

fn snapshot(scene: Scene, folder: &Path) -> Result<Snapshot, Error> {
    let strikes = Strikes::default();
    let end = scene.shots.iter().try_fold(Tick(0), |end, shot| {
        shot.to.resolve(&strikes).map(|tick| end.max(tick))
    })?;
    let time = FilmTime {
        rate: FrameRate::new(24, 1)?,
        end,
        strikes,
    };
    Snapshot::unperformed(scene, time, folder, 0)
}

fn print(label: &str, mut values: Vec<f64>) {
    values.sort_by(f64::total_cmp);
    let median = (values[REPEATS / 2 - 1] + values[REPEATS / 2]) * 0.5;
    let p95 = values[(REPEATS * 95).div_ceil(100) - 1];
    println!("{label}: median {median:.3}, p95 {p95:.3}");
}

fn million_triangles(folder: &Path) -> std::io::Result<&'static str> {
    const WIDE: u32 = 1000;
    const HIGH: u32 = 500;
    let vertices = (WIDE + 1) * (HIGH + 1);
    let positions = vertices * 12;
    let indices = WIDE * HIGH * 6;
    let length = 2 * positions + indices * 4;
    let mut buffer = Vec::with_capacity(length as usize);
    for y in 0..=HIGH {
        for x in 0..=WIDE {
            for axis in [x as f32, 0.0, -(y as f32)] {
                buffer.extend(axis.to_le_bytes());
            }
        }
    }
    for _ in 0..vertices {
        for axis in [0.0_f32, 1.0, 0.0] {
            buffer.extend(axis.to_le_bytes());
        }
    }
    for y in 0..HIGH {
        for x in 0..WIDE {
            let a = y * (WIDE + 1) + x;
            let b = a + WIDE + 1;
            for index in [a, a + 1, b, b, a + 1, b + 1] {
                buffer.extend(index.to_le_bytes());
            }
        }
    }
    std::fs::create_dir_all(folder)?;
    std::fs::write(folder.join("grid.bin"), buffer)?;
    std::fs::write(
        folder.join("grid.gltf"),
        format!(
            r#"{{
        "asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
        "nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2}}]}}],
        "buffers":[{{"uri":"grid.bin","byteLength":{length}}}],
        "bufferViews":[
          {{"buffer":0,"byteOffset":0,"byteLength":{positions}}},
          {{"buffer":0,"byteOffset":{positions},"byteLength":{positions}}},
          {{"buffer":0,"byteOffset":{},"byteLength":{}}}
        ],"accessors":[
          {{"bufferView":0,"componentType":5126,"type":"VEC3","count":{vertices},"min":[0,0,-{HIGH}],"max":[{WIDE},0,0]}},
          {{"bufferView":1,"componentType":5126,"type":"VEC3","count":{vertices}}},
          {{"bufferView":2,"componentType":5125,"type":"SCALAR","count":{indices}}}
        ]}}"#,
            2 * positions,
            4 * indices
        ),
    )?;
    Ok("grid.gltf")
}
