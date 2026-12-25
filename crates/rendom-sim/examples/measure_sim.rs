//! How long a pile takes, how large it gets, and how still it lies.
//!
//! `cargo run --release -p rendom-sim --features solver --example measure_sim -- <stones> <seconds, 0: until rest> [grip]`
//! Stones fall in a loose block onto a hill with a ring around it, given as a distance field.

use rendom_core::math::{Vec3, add, rotate, sub};
use rendom_core::{Column, Digest, Error, FilmTime, Name, Table, Tick, random};
use rendom_scene::{Build, Scene};
use rendom_sim::{Distances, bake, open};
use serde_json::json;
use std::time::Instant;

fn ground(p: Vec3, wide: f32) -> f32 {
    let [x, y, z] = p;
    let ball = ((x - 0.5).powi(2) + (y - 0.3).powi(2) + (z + 1.0).powi(2)).sqrt() - 3.0;
    let ring = ((x * x + y * y).sqrt() - wide).hypot(z) - 1.0;
    z.min(ball).min(ring)
}

struct Ground(f32);
impl Distances for Ground {
    fn at(&mut self, places: &[Vec3]) -> Result<Vec<f32>, Error> {
        Ok(places.iter().map(|p| ground(*p, self.0)).collect())
    }
    fn files(&self) -> Vec<(String, Digest)> {
        vec![("film/ground.slang".into(), Digest::of(b"ground"))]
    }
}

fn long(v: Vec3) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn main() {
    let words: Vec<f64> = std::env::args()
        .skip(1)
        .map(|w| w.parse().unwrap())
        .collect();
    let (count, seconds) = (words[0] as usize, words[1]);
    let grip = words.get(2).copied().unwrap_or(0.6);
    let side = ((count as f32 / 40.0).sqrt().ceil() as usize).max(4);
    let wide = (0.45 * side as f32).max(9.0);
    let dice = |n: usize, k: u32| random::unit(random::of_element(n as u32, k));
    let place = |n: usize| {
        let at = |k: usize, d| (k as f32 - 0.5 * side as f32) * 0.6 + 0.1 * dice(n, d);
        [
            at(n % side, 1),
            at(n / side % side, 2),
            3.5 + 0.6 * (n / side / side) as f32,
        ]
    };
    let size = |n: usize| {
        [
            0.2 + 0.3 * dice(n, 3),
            0.2 + 0.3 * dice(n, 4),
            0.2 + 0.2 * dice(n, 5),
        ]
    };
    let sizes: Vec<Vec3> = (0..count).map(size).collect();
    let table = Table::default()
        .with("id", Column::U32((1..=count as u32).collect()))
        .with("rest_place", Column::Vec3((0..count).map(place).collect()))
        .with("full_size", Column::Vec3(sizes.clone()));
    let box_side = 2.0 * wide + 60.0;
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3, "film": {"distance": "ground.slang"},
        "objects": [{"name": "ground", "class": "ground", "size": [box_side, box_side, 6], "at": [0, 0, 0], "look": "stone", "build": {"kind": "field"}},
            {"name": "stones", "class": "wall", "size": [4, 4, 4], "at": [0, 0, 0], "look": "stone", "build": {"kind": "pieces",
                "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}, "full_size": {"vec3": [[1, 1, 1]]}},
                "operators": [{"name": "crash", "operator": "simulate", "set": {"at": 0, "seconds": seconds, "grip": grip}}]}}],
        "looks": {"stone": {"kind": "material.slate"}},
        "shots": [{"name": "s", "from": 0, "to": 60, "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 40}]}]});
    let mut scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    if let Build::Pieces { table: own, .. } = &mut scene.objects[1].build {
        *own = table;
    }
    let time = json!({"rate": [24, 1], "end": 2_880_000, "strikes": {}});
    let time = FilmTime::read("time.json", &time.to_string()).unwrap();
    let folder = std::env::temp_dir().join(format!("rendom-measure-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("ground.slang"), "ground").unwrap();
    let mut field = |_| Ok(Box::new(Ground(wide)) as Box<dyn Distances>);
    let mut last = Instant::now();
    let mut tell = |text: String| {
        eprintln!("{:6.2} s  {text}", last.elapsed().as_secs_f64());
        last = Instant::now();
    };
    let done = bake(&scene, &time, &folder, None, &mut field, &mut tell)
        .unwrap()
        .remove(0);
    println!("{}", serde_json::to_string(&done).unwrap());

    let baked = open(&scene, &time, &folder).unwrap();
    let stones = baked.of(&Name::new("stones").unwrap()).unwrap();
    let start = Instant::now();
    let mut asked = 0;
    for tick in (0..Tick::from_seconds(done.seconds).0).step_by(9_876) {
        stones.places(Tick(tick)).unwrap();
        asked += 1;
    }
    println!(
        "reading one moment alone: {:.2} ms",
        start.elapsed().as_secs_f64() * 1e3 / f64::from(asked)
    );
    let mut before = stones.places(Tick(0)).unwrap();
    for second in 1..=done.seconds as i64 {
        let now = stones.places(Tick(second * 48_000)).unwrap();
        let mut ways: Vec<f32> = (0..count)
            .map(|n| {
                let corner = |p: &rendom_motion::Places| {
                    add(p.place[n], rotate(p.turn[n], sizes[n].map(|x| 0.5 * x)))
                };
                long(sub(corner(&now), corner(&before)))
            })
            .collect();
        ways.sort_by(f32::total_cmp);
        let moving = ways.iter().filter(|way| **way > 0.001).count();
        println!(
            "second {second}: {moving} moved more than 1 mm; median {:.3}, 99 of 100 {:.3}, most {:.1} mm",
            ways[count / 2] * 1e3,
            ways[count * 99 / 100] * 1e3,
            ways[count - 1] * 1e3
        );
        before = now;
    }
    let mut deep: Vec<f32> = (0..count)
        .map(|n| {
            let corner = |c: usize| {
                std::array::from_fn(|i| if c >> i & 1 == 1 { 0.5 } else { -0.5 } * sizes[n][i])
            };
            let places = (0..8).map(|c| add(before.place[n], rotate(before.turn[n], corner(c))));
            places
                .map(|p| -ground(p, wide))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    deep.sort_by(f32::total_cmp);
    let sunk = deep.iter().filter(|d| **d > 0.01).count();
    println!(
        "in the ground: deepest corner {:.1} mm, {sunk} deeper than 10 mm; sha {}",
        deep[count - 1] * 1e3,
        Digest::of(bytemuck::cast_slice(&before.place))
    );
    let mut overlaps = overlaps(&before, &sizes);
    overlaps.sort_by(f32::total_cmp);
    let of = |share: f64| overlaps[((overlaps.len() - 1) as f64 * share) as usize] * 1e3;
    println!(
        "stone in stone, {} pairs: median {:.1}, 99 of 100 {:.1}, most {:.1} mm",
        overlaps.len(),
        of(0.5),
        of(0.99),
        of(1.0)
    );
    std::fs::remove_dir_all(&folder).unwrap();
}

/// How deep stones that touch stand in each other.
fn overlaps(places: &rendom_motion::Places, sizes: &[Vec3]) -> Vec<f32> {
    use rapier3d::parry::{query::contact, shape::Cuboid};
    use rapier3d::prelude::{Pose, Rotation, Vector};
    let cell = |p: &Vec3| p.map(|x| (x / 0.75).floor() as i32);
    let mut cells = std::collections::HashMap::<[i32; 3], Vec<usize>>::new();
    for (n, place) in places.place.iter().enumerate() {
        cells.entry(cell(place)).or_default().push(n);
    }
    let solid = |n: usize| {
        let ([x, y, z], [i, j, k, w]) = (places.place[n], places.turn[n]);
        let half = sizes[n].map(|s| 0.5 * s);
        (
            Pose::from_parts(Vector::new(x, y, z), Rotation::from_xyzw(i, j, k, w)),
            Cuboid::new(Vector::new(half[0], half[1], half[2])),
        )
    };
    let mut found = vec![0.0];
    for (n, place) in places.place.iter().enumerate() {
        let [x, y, z] = cell(place);
        let (pose, own) = solid(n);
        for near in 0..27 {
            let at = [x + near % 3 - 1, y + near / 3 % 3 - 1, z + near / 9 - 1];
            for other in cells
                .get(&at)
                .into_iter()
                .flatten()
                .filter(|other| **other > n)
            {
                let (there, solid) = solid(*other);
                if let Ok(Some(met)) = contact(&pose, &own, &there, &solid, 0.0) {
                    found.push(-met.dist);
                }
            }
        }
    }
    found
}
