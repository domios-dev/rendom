//! Parts fill their block, no more and no less, and carry its pattern on.

mod common;

use common::*;
use rendom_core::math::{Vec3, add, rotate, rotate_back, sub};
use rendom_core::shape::Shape;
use rendom_core::{Column, PieceRest, Table};
use rendom_motion::fracture::{Broken, Burst, Fracture, Way, fracture, with_burst};

fn blocks(rows: usize) -> Table {
    let mut dice = Dice(31);
    let places = (0..rows).map(|_| dice.vec3(-60.0, 60.0)).collect();
    let sizes = (0..rows).map(|_| dice.vec3(0.4, 2.0)).collect();
    let turn = |i: usize| rendom_core::math::turn_around(rendom_core::math::normalize([1.0, 2.0, i as f32]), i as f32);
    Table::default()
        .with("id", Column::U32((0..rows as u32).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("rest_turn", Column::Turn((0..rows).map(turn).collect()))
        .with("full_size", Column::Vec3(sizes))
        .with("start_place", Column::Vec3(vec![[0.0, 0.0, 9.0]; rows]))
}

/// A wedge: a body that is no box.
fn wedge() -> Shape {
    Shape::from_faces(vec![
        [0.0, 0.0, -1.0, 0.5],
        [0.0, -1.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.5],
        [1.0, 0.0, 1.0, 0.5],
        [-1.0, 0.0, 1.0, 0.5],
    ])
}

const WAYS: [Way; 2] = [Way::Blocks, Way::Bodies];

fn broken(table: &Table, shapes: &[Shape], way: Way) -> Broken {
    let how = Fracture {
        way,
        grain: 0.4,
        ..Fracture::default()
    };
    fracture(table, shapes, object(), &how, &|_| true).unwrap()
}

/// The faces of a part around its middle, as the card stretches them, and its volume.
fn bodies(broken: &Broken) -> Vec<(Vec<[f32; 4]>, f64)> {
    let of = broken.table.u32s("shape").unwrap();
    let sizes = broken.table.vec3s("full_size").unwrap();
    of.iter()
        .zip(sizes)
        .map(|(n, size)| {
            let body = broken.shapes[*n as usize - 1].body().unwrap();
            let [low, high] = body.bounds;
            let stretch: Vec3 = std::array::from_fn(|i| size[i] / (high[i] - low[i]));
            // both have the middle of the box at zero
            assert!((0..3).all(|i| (low[i] + high[i]).abs() < 1e-5), "{low:?} {high:?}");
            let faces = body.faces.iter().map(|[x, y, z, d]| {
                [x / stretch[0], y / stretch[1], z / stretch[2], *d]
            });
            let volume = f64::from(body.volume) * stretch.iter().map(|x| f64::from(*x)).product::<f64>();
            (faces.collect(), volume)
        })
        .collect()
}

fn holds(faces: &[[f32; 4]], p: Vec3, room: f32) -> bool {
    let inside = |[x, y, z, d]: &[f32; 4]| {
        x * p[0] + y * p[1] + z * p[2] <= d + room * (x * x + y * y + z * z).sqrt()
    };
    faces.iter().all(inside)
}

#[test]
fn parts_fill_their_block_and_none_lies_in_another() {
    let table = blocks(40);
    let shaped = table.clone().with("shape", Column::U32(vec![1; 40]));
    for (what, table, shapes, share) in [
        ("box", &table, vec![], 1.0),
        ("wedge", &shaped, vec![wedge()], wedge().body().unwrap().volume / wedge().size().iter().product::<f32>()),
    ] {
        let still = table.pieces(object()).unwrap();
        for way in WAYS {
            let broken = broken(table, &shapes, way);
            let parts = broken.table.pieces(object()).unwrap();
            let bodies = bodies(&broken);
            let of = broken.table.u32s("block").unwrap();
            let (mut whole, mut sum) = (0.0, 0.0);
            let (mut asked, mut wrong) = (0, 0);
            let mut dice = Dice(8);
            for block in &still {
                let own: Vec<usize> = (0..of.len()).filter(|i| of[*i] == block.id).collect();
                whole += block.full_size.iter().map(|x| f64::from(*x)).product::<f64>() * f64::from(share);
                sum += own.iter().map(|i| bodies[*i].1).sum::<f64>();
                for _ in 0..2_000 {
                    let spot: Vec3 = std::array::from_fn(|i| block.full_size[i] * dice.between(-0.5, 0.5));
                    if what == "wedge" {
                        let at: Vec3 = std::array::from_fn(|i| spot[i] / block.full_size[i]);
                        let body = wedge().body().unwrap();
                        let [low, high] = body.bounds;
                        let at = std::array::from_fn(|i| 0.5 * (low[i] + high[i]) + at[i] * (high[i] - low[i]));
                        if !holds(&body.faces, at, 0.0) {
                            continue;
                        }
                    }
                    let world = add(block.rest_place, rotate(block.rest_turn, spot));
                    let count = |room: f32| {
                        let inside = own.iter().filter(|i| {
                            let part = &parts[**i];
                            holds(&bodies[**i].0, rotate_back(part.rest_turn, sub(world, part.rest_place)), room)
                        });
                        inside.count()
                    };
                    asked += 1;
                    // within twenty thousandths of a millimetre of a cut nobody can say on which side it is
                    wrong += usize::from(count(2e-5) == 0 || count(-2e-5) > 1);
                }
            }
            let off = (sum / whole - 1.0).abs();
            println!("{what} {way:?}: {} parts, volume off by {off:.1e}, {wrong} of {asked} places in none or two", parts.len());
            assert!(parts.len() > 200, "it breaks");
            assert!(off < 1e-3 && wrong == 0, "{what} {way:?}");
        }
    }
}

#[test]
fn the_pattern_runs_on_through_the_cut() {
    let table = blocks(30);
    let still = table.pieces(object()).unwrap();
    for way in WAYS {
        let broken = broken(&table, &[], way);
        for part in broken.table.pieces(object()).unwrap() {
            let block = still.iter().min_by(|a, b| {
                let far = |r: &PieceRest| sub(r.rest_place, part.rest_place).map(|x| x * x).iter().sum::<f32>();
                far(a).total_cmp(&far(b))
            });
            let block = block.unwrap();
            assert_eq!((part.seed, part.pattern_offset, part.colour), (block.seed, block.pattern_offset, block.colour));
            // the middle of the part shows the same place of the stone, whoever is asked
            let [own, whole] = [&part, block].map(|r| r.pattern_point(&r.resting(0), part.rest_place));
            let off = sub(own, whole).map(f32::abs);
            assert!(off.iter().all(|x| *x < 2.5e-4), "{off:?}");
        }
    }
}

#[test]
fn the_same_values_give_the_same_table_and_whoever_is_not_asked_stays() {
    let table = blocks(60);
    for way in WAYS {
        let how = Fracture { way, ..Fracture::default() };
        let some = |id: u32| id % 3 == 0;
        let once = fracture(&table, &[], object(), &how, &some).unwrap();
        assert_eq!(once, fracture(&table, &[], object(), &how, &some).unwrap());
        let other = Fracture { seed: 2, ..how };
        assert_ne!(once, fracture(&table, &[], object(), &other, &some).unwrap());
        let (before, after) = (table.pieces(object()).unwrap(), once.table.pieces(object()).unwrap());
        let of = once.table.u32s("block").unwrap();
        for block in before.iter().filter(|block| !some(block.id)) {
            let own: Vec<usize> = (0..of.len()).filter(|i| of[*i] == block.id).collect();
            assert_eq!(own.len(), 1);
            let same = PieceRest { id: block.id, ..after[own[0]] };
            assert_eq!(same, *block);
            assert_eq!(once.table.u32s("shape").unwrap()[own[0]], 0);
        }
    }
}

#[test]
fn a_blow_throws_the_near_ones_first_and_fastest() {
    let table = broken(&blocks(20), &[], Way::Bodies).table;
    let blow = Burst { from: [0.0; 3], speed: 8.0, along: [0.0; 3], reach: 10.0, runs: 100.0, tumble: 5.0, seed: 1 };
    let table = with_burst(table, &blow).unwrap();
    let far = |v: &Vec3| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let places = table.vec3s("rest_place").unwrap();
    let speeds = table.vec3s("fall_speed").unwrap();
    let after = table.i32s("fall_after").unwrap();
    for i in 0..places.len() {
        for j in 0..places.len() {
            let (a, b) = (far(&places[i]), far(&places[j]));
            assert!(a > b || after[i] <= after[j]);
            assert!(a * 3.0 > b || far(&speeds[i]) > far(&speeds[j]));
        }
    }
}

#[test]
fn too_much_is_refused() {
    let table = blocks(3);
    for (how, code) in [
        (Fracture { grain: 0.0, ..Fracture::default() }, "fracture.value"),
        (Fracture { grain: 0.01, ..Fracture::default() }, "fracture.too_many"),
        (Fracture { grain: 0.01, way: Way::Blocks, ..Fracture::default() }, "fracture.too_many"),
    ] {
        let error = fracture(&table, &[], object(), &how, &|_| true).unwrap_err();
        assert_eq!(error.code, code);
        assert!(!error.next.is_empty());
    }
}
