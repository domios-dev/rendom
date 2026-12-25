//! Parts fill their block, no more and no less, and carry its pattern on.

mod common;

use common::*;
use rendom_core::math::{Vec3, add, rotate, rotate_back, sub};
use rendom_core::shape::Shape;
use rendom_core::{Column, PieceRest, Table, Tick};
use rendom_motion::fracture::{Blow, Broken, Burst, Fracture, Way, fracture, with_burst};
use rendom_motion::{Motion, pieces_at};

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

/// The sum of the pyramids from the zero to each face, its corners taken in order. `Body::volume` is not asked: where two
/// corners nearly touch it can be off by a tenth of a per cent.
fn volume(body: &rendom_core::shape::Body) -> f64 {
    let wide = |v: Vec3| v.map(f64::from);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut sum = 0.0;
    for [x, y, z, d] in &body.faces {
        let out = wide([*x, *y, *z]);
        let on = |p: &[f64; 3]| (dot(out, *p) - f64::from(*d)).abs() < 2e-5;
        let mut ring: Vec<[f64; 3]> = body.corners.iter().map(|p| wide(*p)).filter(on).collect();
        let middle = [0, 1, 2].map(|i| ring.iter().map(|p| p[i]).sum::<f64>() / ring.len() as f64);
        let from = |p: &[f64; 3]| [0, 1, 2].map(|i| p[i] - middle[i]);
        let first = from(&ring[0]);
        let second = cross(out, first);
        let turn = |p: &[f64; 3]| dot(from(p), second).atan2(dot(from(p), first));
        ring.sort_by(|p, q| turn(p).total_cmp(&turn(q)));
        for i in 0..ring.len() {
            sum += dot(middle, cross(ring[i], ring[(i + 1) % ring.len()])) / 6.0;
        }
    }
    sum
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
            let volume = volume(&body) * stretch.iter().map(|x| f64::from(*x)).product::<f64>();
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
            assert!(off < 1e-6 && wrong == 0, "{what} {way:?}");
        }
    }
}

/// A look carves relief into the outside of a stone, never into a face that the break has made.
#[test]
fn a_part_knows_which_of_its_faces_are_fresh() {
    let (table, shapes) = (blocks(40), [wedge()]);
    for (list, way) in [(&[][..], WAYS[0]), (&[][..], WAYS[1]), (&shapes[..], WAYS[0]), (&shapes[..], WAYS[1])] {
        let table = match list {
            [] => table.clone(),
            _ => table.clone().with("shape", Column::U32(vec![1; 40])),
        };
        let once = broken(&table, list, way);
        // once more, the parts of the parts: what was fresh stays fresh
        let again = Fracture { way, grain: 0.09, ..Fracture::default() };
        let twice = fracture(&once.table, &once.shapes, object(), &again, &|_| true).unwrap();
        for made in [&once, &twice] {
            let area = |own: &dyn Fn(u32, usize) -> bool| -> f64 {
                let numbers = made.table.u32s("shape").unwrap();
                let sizes = made.table.vec3s("full_size").unwrap();
                let one = |(n, size): (&u32, &Vec3)| {
                    let body = made.shapes[*n as usize - 1].body().unwrap();
                    (0..body.faces.len()).filter(|face| own(body.cut_faces, *face)).map(|face| area_of(&body, face, size)).sum::<f64>()
                };
                numbers.iter().zip(sizes).map(one).sum()
            };
            let outside = area(&|fresh, face| fresh >> face & 1 == 0);
            let fresh = area(&|fresh, face| fresh >> face & 1 == 1);
            let whole: f64 = match list {
                [] => table.vec3s("full_size").unwrap().iter().map(|[x, y, z]| f64::from(2.0 * (x * y + y * z + z * x))).sum(),
                _ => {
                    let body = shapes[0].body().unwrap();
                    let all = |size: &Vec3| (0..body.faces.len()).map(|face| area_of(&body, face, size)).sum::<f64>();
                    table.vec3s("full_size").unwrap().iter().map(all).sum()
                }
            };
            println!("{way:?}: outside {outside:.4} m2 of {whole:.4}, fresh {fresh:.4}");
            assert!((outside / whole - 1.0).abs() < 1e-4 && fresh > 0.2 * whole);
        }
    }
}

/// Area of a face of a body that stands in a box of this size.
fn area_of(body: &rendom_core::shape::Body, face: usize, size: &Vec3) -> f64 {
    let [low, high] = body.bounds;
    let [x, y, z, d] = body.faces[face];
    let on = body.corners.iter().filter(|p| (x * p[0] + y * p[1] + z * p[2] - d).abs() < 1e-5 * (high[0] - low[0] + high[1] - low[1]));
    let mut on: Vec<[f64; 3]> = on.map(|p| std::array::from_fn(|i| f64::from(p[i] * size[i] / (high[i] - low[i])))).collect();
    let middle: [f64; 3] = std::array::from_fn(|i| on.iter().map(|p| p[i]).sum::<f64>() / on.len() as f64);
    let minus = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // round the middle: the longest two sides give the plane, the angle the order
    let first = minus(on[0], middle);
    let out = on.iter().map(|p| cross(first, minus(*p, middle))).max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b))).unwrap();
    let second = cross(out, first);
    let angle = |p: &[f64; 3]| {
        let to = minus(*p, middle);
        (dot(to, second) / dot(second, second).sqrt()).atan2(dot(to, first) / dot(first, first).sqrt())
    };
    on.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    let pairs = (0..on.len()).map(|i| cross(minus(on[i], middle), minus(on[(i + 1) % on.len()], middle)));
    pairs.map(|v| 0.5 * dot(v, v).sqrt()).sum()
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
            assert_eq!(
                (
                    once.table.u32s("shape").unwrap()[own[0]],
                    once.table.u32s("part").unwrap()[own[0]]
                ),
                (0, 0)
            );
        }
    }
}

/// A roof slate: a grain in it is as wide as asked, and as thick as the slate.
#[test]
fn a_thin_plate_breaks_into_as_many_parts_as_its_face_has_grains() {
    let slate = blocks(1).with("full_size", Column::Vec3(vec![[2.0, 0.04, 1.0]]));
    let how = Fracture { grain: 0.25, ..Fracture::default() };
    let parts = fracture(&slate, &[], object(), &how, &|_| true).unwrap().table.rows();
    assert!((24..=40).contains(&parts), "{parts} instead of 32");
}

#[test]
fn a_blow_throws_the_near_ones_first_and_fastest() {
    let table = broken(&blocks(20), &[], Way::Bodies).table;
    let from = table.vec3s("rest_place").unwrap()[0];
    let blow = Burst { from, speed: 8.0, along: [0.0; 3], reach: 2.0, runs: 100.0, tumble: 5.0, seed: 1 };
    let table = with_burst(table, &blow).unwrap();
    let far = |v: &Vec3| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let places = table.vec3s("rest_place").unwrap();
    let speeds = table.vec3s("fall_speed").unwrap();
    let after = table.i32s("fall_after").unwrap();
    // what is left of the speed; each one's own chance makes at most 2.9 times of it, so beyond that the near one is faster
    let near = |far: f32| 1.0 / (1.0 + (far / blow.reach).powi(2));
    let mut faster = 0;
    for i in 0..places.len() {
        for j in 0..places.len() {
            let [a, b] = [i, j].map(|n| far(&sub(places[n], blow.from)));
            assert!(a > b || after[i] <= after[j]);
            if near(a) > 3.0 * near(b) {
                assert!(far(&speeds[i]) > far(&speeds[j]), "{a} {b}");
                faster += 1;
            }
        }
    }
    assert!(faster > 100, "{faster}");
}

/// The wall of the task: 25 stones and a blow in the middle.
#[test]
fn a_stone_is_one_piece_until_it_is_struck_and_then_its_parts() {
    let table = Table::default()
        .with("id", Column::U32((0..25).collect()))
        .with(
            "rest_place",
            Column::Vec3(
                (0..25)
                    .map(|i| [(i % 5) as f32 - 2.0, 0.0, (i / 5) as f32 - 2.0])
                    .collect(),
            ),
        )
        .with("full_size", Column::Vec3(vec![[1.0, 0.5, 1.0]; 25]));
    let blow = Blow {
        from: [0.0, -0.5, 0.0],
        reach: 0.7,
        grows: 4.0,
    };
    let how = Fracture {
        grain: 0.12,
        blow: Some(blow),
        keeps_whole: true,
        ..Fracture::default()
    };
    let broken = fracture(&table, &[], object(), &how, &|_| true)
        .unwrap()
        .table;
    let burst = Burst {
        from: blow.from,
        speed: 5.0,
        along: [0.0; 3],
        reach: blow.reach,
        runs: 5.0,
        tumble: 3.0,
        seed: 1,
    };
    let broken = with_burst(broken, &burst).unwrap();
    let graph = graph(
        r#"[{"name": "a", "operator": "shatter", "set": {"at": 1}}, {"name": "b", "operator": "fall", "inputs": ["a"], "set": {"at": 1, "floor": -9}}]"#,
    );
    let (of, parts) = (broken.u32s("block").unwrap(), broken.u32s("part").unwrap());
    let strikes = strikes();
    let motion = Motion::new(&broken, &graph, &strikes).unwrap();
    let mut struck_before = 0;
    for tick in (47_000..70_000).step_by(500) {
        let now = pieces_at(&broken, object(), &graph, &strikes, Tick(tick)).unwrap();
        let mut struck = 0;
        for block in 0..25 {
            let there = |whole: bool| {
                (0..of.len())
                    .filter(|i| of[*i] == block && (parts[*i] == 0) == whole)
                    .filter(|i| now[*i].size[0] > 0.0)
                    .count()
            };
            let all = of
                .iter()
                .zip(parts)
                .filter(|(b, p)| **b == block && **p != 0)
                .count();
            // one or the other, and never something in between
            assert!(
                (there(true), there(false)) == (1, 0) || (there(true), there(false)) == (0, all),
                "{tick} {block}"
            );
            struck += usize::from(there(true) == 0);
        }
        assert!(struck >= struck_before);
        struck_before = struck;
        if tick < 48_000 {
            assert_eq!(
                (struck, motion.landed(Tick(tick), Tick(tick))),
                (0, 25),
                "all whole stones rest, at the top of the table"
            );
            assert!(now[..25].iter().all(|now| now.at_rest == 1));
        }
    }
    assert!((5..25).contains(&struck_before), "{struck_before}");
    // small at the blow, large at its edge
    let size = |i: &usize| {
        broken.vec3s("full_size").unwrap()[*i]
            .iter()
            .product::<f32>()
    };
    let mut rows: Vec<usize> = (0..of.len()).filter(|i| parts[*i] != 0).collect();
    let far = |i: &usize| {
        sub(broken.vec3s("rest_place").unwrap()[*i], blow.from)
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
    };
    rows.sort_by(|a, b| far(a).total_cmp(&far(b)));
    let mean = |rows: &[usize]| rows.iter().map(size).sum::<f32>() / rows.len() as f32;
    let (near, last) = (
        mean(&rows[..rows.len() / 4]),
        mean(&rows[rows.len() * 3 / 4..]),
    );
    println!(
        "{} parts of {struck_before} stones; far ones are {:.1} times as large as near ones",
        rows.len(),
        last / near
    );
    assert!(last > 4.0 * near);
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

/// The word `into` says how the parts look, not how large they are: both ways are fine at the blow and coarse far away.
#[test]
fn blocks_grow_outwards_like_bodies() {
    let slab = blocks(1).with("full_size", Column::Vec3(vec![[4.0, 0.4, 4.0]]));
    let slab = slab.with("rest_place", Column::Vec3(vec![[0.0; 3]])).with("rest_turn", Column::Turn(vec![[0.0, 0.0, 0.0, 1.0]]));
    let blow = Blow { from: [-2.0, -1.0, -2.0], reach: 1.5, grows: 4.0 };
    let counts = WAYS.map(|way| {
        let how = Fracture { way, grain: 0.12, blow: Some(blow), ..Fracture::default() };
        let made = fracture(&slab, &[], object(), &how, &|_| true).unwrap().table;
        let mean = |near: bool| {
            let rows = made.vec3s("rest_place").unwrap().iter().zip(made.vec3s("full_size").unwrap());
            let some: Vec<f32> = rows
                .filter(|(p, _)| if near { p[0] + p[2] < -3.2 } else { p[0] + p[2] > 0.0 })
                .map(|(_, s)| s.iter().product::<f32>().cbrt())
                .collect();
            some.iter().sum::<f32>() / some.len() as f32
        };
        println!("{way:?}: {} parts, {:.3} m near, {:.3} m far", made.rows(), mean(true), mean(false));
        assert!(mean(false) > 1.8 * mean(true));
        made.rows() as f32
    });
    let more = counts[0] / counts[1];
    assert!((0.4..2.5).contains(&more), "{counts:?}");
}

/// Bevels, chips and relief of the outside come from the whole stone, so each part says which one it was and where in it
/// it lay; a part of a part names the first stone.
#[test]
fn a_part_remembers_its_whole_stone() {
    let (table, shapes) = (blocks(20), [wedge()]);
    for (list, way) in [(&[][..], WAYS[0]), (&[][..], WAYS[1]), (&shapes[..], WAYS[0]), (&shapes[..], WAYS[1])] {
        let number = list.len() as u32;
        let table = if number == 0 { table.clone() } else { table.clone().with("shape", Column::U32(vec![1; 20])) };
        let once = broken(&table, list, way);
        let again = Fracture { way, grain: 0.15, ..Fracture::default() };
        let twice = fracture(&once.table, &once.shapes, object(), &again, &|_| true).unwrap();
        let stones = table.pieces(object()).unwrap();
        for made in [&once, &twice] {
            let numbers = made.table.u32s("shape").unwrap();
            let parts = made.table.pieces(object()).unwrap();
            for (part, n) in parts.iter().zip(numbers) {
                let whole = made.shapes[*n as usize - 1].of.unwrap();
                // the seed is that of the stone, through both breaks
                let stone = stones.iter().find(|stone| stone.seed == part.seed).unwrap();
                assert_eq!((whole.shape, whole.size), (number, stone.full_size));
                let there = rotate(stone.rest_turn, whole.place);
                let off = sub(sub(part.rest_place, stone.rest_place), there).map(f32::abs);
                assert!(off.iter().all(|x| *x < 2e-5), "{off:?}");
            }
        }
    }
}
