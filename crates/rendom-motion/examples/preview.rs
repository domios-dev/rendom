//! The proof tower goes through all motions: it is assembled loosely in the air, hangs and waits,
//! is struck together, some stones swap places, and it falls. Then the strike ten times slower.
//!
//! `cargo run --release -p rendom-motion --features gpu --example preview -- out/motion`
use rendom_core::math::{Vec3, add, scale};
use rendom_core::{Camera, Column, FrameRate, Name, Strikes, Table, Tick, random, time};
use rendom_gpu::{Device, DeviceOptions, Format, ImageDesc, Memory};
use rendom_graph::{Graph as Frame, Kernels, Runner};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_motion::card::{Film, Joined, Mover};
use rendom_motion::{Graph, motions::with_swaps};
use rendom_output::{VideoConfig, encode_png_sequence_to_video, write_png};
use rendom_shader::{Compiler, ShaderSource};
use std::path::{Path, PathBuf};

const SIZE: [u32; 2] = [720, 1280];
const SAMPLES: u32 = 16;
const FLOOR: f32 = 0.0;

const MOTION: &str = r#"[
 {"name": "fly", "operator": "arrival", "set": {"land": "whole", "flight": 0.62, "power": 2.2}},
 {"name": "wait", "operator": "hang", "inputs": ["fly"], "set": {"at": -9, "rise": 0, "sway": [0.12, 0.12, 0.25], "period": 2.6}},
 {"name": "home", "operator": "strike", "inputs": ["wait"], "set": {"land": "hit", "flight": 0.45, "power": 2.2}},
 {"name": "change", "operator": "swap", "inputs": ["home"], "set": {"land": "changed", "flight": 1.0, "power": 2.2, "side": 3}},
 {"name": "down", "operator": "fall", "inputs": ["change"], "set": {"at": "breaks", "gravity": 9.81, "drag": 0.25, "floor": 0}}]"#;

fn strikes() -> Strikes {
    let at = |(name, seconds)| (Name::new(name).unwrap(), Tick::from_seconds(seconds));
    let list = [
        ("whole", 4.0),
        ("hit", 5.75),
        ("changed", 7.75),
        ("breaks", 8.5),
    ];
    Strikes(list.map(at).into())
}

/// The stones of `tests/fixtures/tower/stones.csv`, with what the other motions need.
fn stones() -> Result<Table, Box<dyn std::error::Error>> {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tower/stones.csv");
    let text = std::fs::read_to_string(file)?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or_default().split(',').collect();
    let mut rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
    let at = |name: &str| head.iter().position(|h| *h == name).expect(name);
    let number = |row: &[&str], name: &str| row[at(name)].parse::<f64>().expect(name);
    rows.sort_by(|a, b| {
        let key = |row: &[&str]| (number(row, "arrive_s"), number(row, "id"));
        key(a).partial_cmp(&key(b)).expect("numbers")
    });
    let all = |name: &str| -> Vec<f32> { rows.iter().map(|r| number(r, name) as f32).collect() };
    let vec3 = |names: [&str; 3]| -> Vec<Vec3> {
        let [x, y, z] = names.map(all);
        (0..x.len()).map(|i| [x[i], y[i], z[i]]).collect()
    };
    let whole = |name: &str| -> Vec<u32> { rows.iter().map(|r| number(r, name) as u32).collect() };
    let [x, y, z, w] = ["rot_x", "rot_y", "rot_z", "rot_w"].map(all);
    let rest = vec3(["rest_x", "rest_y", "rest_z"]);
    let ids = whole("id");
    let dice = |i: usize, n: u32| random::unit(random::of_element(ids[i], 40 + n)) - 0.5;
    let out = |i: usize| -> Vec3 {
        let [x, y] = [rest[i][0] - 14.0, rest[i][1] - 4.0];
        let far = x.hypot(y).max(0.5);
        [x / far, y / far, 0.0]
    };
    let count = rest.len();
    let each = |one: &dyn Fn(usize) -> Vec3| Column::Vec3((0..count).map(one).collect());
    // Every eighth stone of the wall changes with one far above it.
    let wall: Vec<u32> = (0..count)
        .filter(|i| rest[*i][2] < 33.0 && ids[*i] % 8 == 3)
        .map(|i| ids[i])
        .collect();
    let half = wall.len() / 2;
    let pairs: Vec<[u32; 2]> = (0..half).map(|i| [wall[i], wall[i + half]]).collect();
    let swaps = |id: u32| pairs.iter().flatten().any(|other| *other == id);
    let table = Table::default()
        .with("seed", Column::U32(whole("seed")))
        .with(
            "rest_turn",
            Column::Turn((0..count).map(|i| [x[i], y[i], z[i], w[i]]).collect()),
        )
        .with(
            "full_size",
            Column::Vec3(vec3(["size_x", "size_y", "size_z"])),
        )
        .with(
            "start_place",
            Column::Vec3(vec3(["start_x", "start_y", "start_z"])),
        )
        .with("spin", Column::Vec3(vec3(["spin_x", "spin_y", "spin_z"])))
        .with("lift", Column::F32(all("arc_lift_m")))
        .with(
            "arrive",
            Column::I32(
                rows.iter()
                    .map(|r| Tick::from_seconds(number(r, "arrive_s") - 4.0).0 as i32)
                    .collect(),
            ),
        )
        .with(
            "hang_offset",
            each(&|i| {
                let up = 3.0 + 0.16 * rest[i][2] + dice(i, 0);
                add(scale(out(i), 2.0 + 1.5 * dice(i, 1)), [0.0, 0.0, up])
            }),
        )
        // The foot gives way first, the rest follows from below.
        .with(
            "fall_after",
            Column::I32(
                (0..count)
                    .map(|i| {
                        (48_000.0 * (0.012 * rest[i][2].max(0.0) + 0.12 * (dice(i, 2) + 0.5)))
                            as i32
                    })
                    .collect(),
            ),
        )
        .with(
            "fall_speed",
            each(&|i| {
                let push = 2.6 + 3.5 * dice(i, 3);
                let aside = [
                    2.5 * dice(i, 4) + 0.03 * rest[i][2],
                    2.5 * dice(i, 5),
                    1.5 * dice(i, 6),
                ];
                add(scale(out(i), push), aside)
            }),
        )
        .with("tumble", each(&|i| [0, 1, 2].map(|n| 5.0 * dice(i, 7 + n))))
        .with(
            "colour",
            each(&|i| {
                if swaps(ids[i]) {
                    [0.62, 0.36, 0.13]
                } else {
                    [0.17, 0.21, 0.28]
                }
            }),
        )
        .with("rest_place", Column::Vec3(rest.clone()))
        .with("id", Column::U32(ids.clone()));
    Ok(with_swaps(table, &pairs)?)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Look {
    from: Vec3,
    sample: u32,
    right: Vec3,
    samples: u32,
    middle: Vec3,
    floor: f32,
    up: Vec3,
    frame: u32,
    size: [u32; 2],
    unused: [u32; 2],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(std::env::args().nth(1).unwrap_or("out/motion".into()));
    // Film seconds from, to, and how many times slower.
    let parts = [(0.0, 12.5, 1), (5.45, 5.85, 10)];
    let rate = FrameRate::new(24, 1)?;
    let table = stones()?;
    let object = Name::new("tower")?.object_id();
    let graph: Graph = serde_json::from_str(MOTION)?;
    let gpu = Device::new(DeviceOptions::default())?;
    let compiler = Compiler::new().include_dir(rendom_core::SLANG_FOLDER);
    let mut kernels = Kernels::new(&gpu, compiler);
    let mover = Mover::new(&gpu, &table, &graph, &Film::default())?;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/shaders");
    let go = kernels.add(mover.source().clone())?;
    let place = kernels.add(ShaderSource::file(folder.join("instances.slang")))?;
    let look = kernels.add(ShaderSource::file(folder.join("look.slang")))?;
    let rows = mover.rows();
    let rest = gpu.upload("rest", &table.pieces(object)?)?;
    let now = gpu.buffer("now", 48 * u64::from(rows), Memory::Device)?;
    let shapes = rendom_gpu::ShapeTable::from_shapes(vec![gpu.unit_box()?]);
    let shape_ref = shapes.reference(0);
    let shape_table = gpu.upload_shapes(shapes)?;
    let accel = gpu.scene_accel("stones", rows, &shape_table)?;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::NoUninit)]
    struct InstanceParams {
        shape: rendom_gpu::ShapeRef,
        count: u32,
        pad: u32,
    }
    let params = InstanceParams {
        shape: shape_ref,
        count: rows,
        pad: 0,
    };
    let mut runner = Runner::new(&gpu);
    std::fs::create_dir_all(&out)?;
    let [width, height] = SIZE;
    let mut number = 0;
    for (from, to, slower) in parts {
        let first = Tick::from_seconds(from);
        let frames = ((to - from) * 24.0 * f64::from(slower)).round() as i64;
        for frame in 0..frames {
            let step = |frame| Tick(first.0 + rate.frame_to_tick(frame).0 / i64::from(slower));
            let (open, next) = (step(frame), step(frame + 1));
            let shutter = Tick((next - open).0 / 2);
            let camera = Camera {
                pos: [14.0 + 22.0, 4.0 - 104.0, 13.0],
                target: [14.0, 4.0, 25.5],
                vfov: 37.0,
                focus: 100.0,
                aperture: 0.0,
                shift: [0.0; 2],
            };
            let [right, middle, up] = camera.frame(width as f32 / height as f32);
            let mut g = Frame::new(format!("frame {number}"));
            let sum = g.temp_image("sum", ImageDesc::new(width, height, Format::Rgba32Float));
            let instances = g.temp_instances("instances", rows);
            let to = Joined {
                rest: g.buffer(&rest),
                now: g.buffer(&now),
                rows,
                first: 0,
                values: &[],
            };
            let scene = g.accel(&accel);
            let shape_table = g.buffer(shape_table.buffer());
            for sample in 0..SAMPLES {
                let tick = time::sample_tick(open, shutter, sample);
                mover.pass(&mut g, kernels.get(go), &to, &strikes(), tick, 0..rows)?;
                g.pass("instances", kernels.get(place))
                    .constants("params", &params)
                    .read("shape_table", shape_table)
                    .read("rest", to.rest)
                    .read("now", to.now)
                    .write("instances", instances)
                    .threads([rows, 1, 1]);
                g.build_scene("build", scene, instances, rows);
                let params = Look {
                    from: camera.pos,
                    sample,
                    right,
                    samples: SAMPLES,
                    middle,
                    floor: FLOOR,
                    up,
                    frame: number,
                    size: SIZE,
                    unused: [0; 2],
                };
                let pass = g
                    .pass("look", kernels.get(look))
                    .constants("params", &params)
                    .read("scene", scene)
                    .read("rest", to.rest);
                if sample == 0 {
                    pass.write("sum", sum)
                } else {
                    pass.update("sum", sum)
                }
                .threads([width, height, 1]);
            }
            let back = g.read_back(sum);
            let done = runner.run(g)?;
            let bytes: Vec<u8> = done
                .values::<[f32; 4]>(back)?
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .map(|x| {
                    let x = x / (1.0 + 0.35 * x);
                    let x = if x < 0.003_130_8 {
                        12.92 * x
                    } else {
                        1.055 * x.powf(1.0 / 2.4) - 0.055
                    };
                    (x * 255.0).round().clamp(0.0, 255.0) as u8
                })
                .collect();
            let size = Extent2D::new(width, height)?;
            let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, bytes)?;
            write_png(
                &out.join(format!("f_{number:05}.png")),
                &image,
                Default::default(),
            )?;
            number += 1;
        }
    }
    let film = out.join("motion.mp4");
    let config = VideoConfig::h264_bt709(width, height, rate.parts());
    encode_png_sequence_to_video(&out.join("f_%05d.png"), 0, &film, config)?;
    println!("{} stones, {number} frames, {}", rows, film.display());
    Ok(())
}
