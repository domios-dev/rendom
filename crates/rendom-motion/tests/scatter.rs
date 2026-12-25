//! Points lie on the surface, evenly, and the same seed gives the same ones.

mod common;

use common::*;
use rendom_core::math::{Vec3, dot, rotate, sub};
use rendom_core::shape::Shape;
use rendom_core::{Column, Table};
use rendom_motion::field::Field;
use rendom_motion::scatter::{Amount, Distance, Plain, Scatter, on_field, on_pieces};

fn far(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

/// A ring that lies flat, 2 m wide and 0.6 m thick, with a ball beside it.
fn ring(p: Vec3) -> f32 {
    let round = (p[0] * p[0] + p[1] * p[1]).sqrt() - 1.0;
    let ring = (round * round + p[2] * p[2]).sqrt() - 0.3;
    ring.min(far(sub(p, [2.4, 0.0, 0.0])) - 0.5)
}

/// For each point the way to its nearest neighbour, from the smallest on.
fn ways(table: &Table) -> Vec<f32> {
    let places = table.vec3s("rest_place").unwrap();
    let mut all: Vec<f32> = (0..places.len())
        .map(|i| {
            let others = places.iter().enumerate().filter(|(j, _)| *j != i);
            others.map(|(_, p)| far(sub(*p, places[i]))).fold(f32::MAX, f32::min)
        })
        .collect();
    all.sort_by(f32::total_cmp);
    all
}

fn spread_evenly(what: &str, table: &Table, area: f32) {
    let ways = ways(table);
    // as far apart as so many points can all be
    let most = (2.0 / 3.0_f32.sqrt() * area / ways.len() as f32).sqrt();
    let [least, middle, last] = [0, ways.len() / 2, ways.len() - 1].map(|i| ways[i] / most);
    println!("{what}: nearest neighbours at {least:.2}, {middle:.2} and {last:.2} of the largest possible distance");
    // chance alone gives 0.0, 0.44 and 1.5
    assert!(least > 0.5 && middle > 0.65 && last < 1.3, "{what}");
}

#[test]
fn points_lie_on_the_surface_and_evenly() {
    let how = Scatter { amount: Amount::Count(3_000), ..Scatter::default() };
    let pi = std::f32::consts::PI;
    let fields: [(&str, &mut dyn Distance, Vec3, Vec3, f32); 3] = [
        ("ball", &mut Field::Ball([10.0, 0.0, 0.0], 2.0), [7.0, -3.0, -3.0], [13.0, 3.0, 3.0], 16.0 * pi),
        ("box", &mut Field::Box([0.0; 3], [4.0, 3.0, 2.0]), [-3.0; 3], [3.0; 3], 52.0),
        ("ring and ball", &mut Plain(ring), [-1.5, -1.5, -1.0], [3.0, 1.5, 1.0], 4.0 * pi * pi * 0.3 + pi),
    ];
    for (what, field, low, high, area) in fields {
        let table = on_field(field, low, high, &how).unwrap();
        assert_eq!(table.rows(), 3_000);
        let places = table.vec3s("rest_place").unwrap();
        let off = field.distances(places).unwrap().into_iter().map(f32::abs).fold(0.0, f32::max);
        let size = far(sub(high, low));
        println!("{what}: at most {off:.1e} m from the surface, that is {:.5} % of the size", 100.0 * off / size);
        assert!(off < 1e-5 * size, "a hundredth of what is asked");
        spread_evenly(what, &table, area);
        // Z of a point is the way out
        for (place, turn) in places.iter().zip(table.turns("rest_turn").unwrap()) {
            let out = rotate(*turn, [0.0, 0.0, 1.0]);
            let above: Vec3 = std::array::from_fn(|i| place[i] + 0.01 * out[i]);
            let there = field.distances(&[above]).unwrap()[0];
            assert!(there > 0.005, "{what}: {place:?} {out:?} {there}");
        }
    }
}

/// Two stones on each other, the upper one set back: things lie on the step if there is room for half of them.
#[test]
fn nothing_lies_on_a_ledge_that_is_too_narrow() {
    let on_the_step = |deep: f32| {
        let table = Table::default()
            .with("id", Column::U32(vec![0, 1]))
            .with("rest_place", Column::Vec3(vec![[0.0, 0.0, 0.5], [0.0, deep, 1.5]]))
            .with("full_size", Column::Vec3(vec![[4.0, 1.0, 1.0]; 2]));
        let still = table.pieces(object()).unwrap();
        let how = Scatter { amount: Amount::Dense(300.0), radius: 0.1, up: 0.9, ..Scatter::default() };
        let points = on_pieces(&still, (&[], &[]), &[], &how).unwrap();
        points.vec3s("rest_place").unwrap().iter().filter(|place| place[2] < 1.5).count()
    };
    assert_eq!(on_the_step(0.04), 0);
    assert!(on_the_step(0.3) > 150, "{}", on_the_step(0.3));
}

#[test]
fn a_ball_has_a_flat_top_to_the_eye() {
    let how = Scatter { amount: Amount::Dense(200.0), up: 1.0, ..Scatter::default() };
    let table = on_field(&mut Field::Ball([0.0; 3], 2.0), [-2.5; 3], [2.5; 3], &how).unwrap();
    // a cap of 8 degrees is a quarter of a square metre
    assert!((35..=65).contains(&table.rows()), "{}", table.rows());
    assert!(table.vec3s("rest_place").unwrap().iter().all(|place| place[2] > 1.97));
}

#[test]
fn the_same_seed_gives_the_same_points_and_another_seed_others() {
    let field = Field::Ball([0.0; 3], 1.0);
    let how = Scatter { amount: Amount::Dense(40.0), uneven: 0.5, ..Scatter::default() };
    let make = |how: &Scatter| on_field(&mut field.clone(), [-2.0; 3], [2.0; 3], how).unwrap();
    let once = make(&how);
    // 40 for each of 12.57 square metres
    assert!((480..525).contains(&once.rows()), "{}", once.rows());
    assert_eq!(once, make(&how));
    assert_ne!(once, make(&Scatter { seed: 2, ..how }));
    let top = make(&Scatter { up: 0.5, ..how });
    // the cap that looks up by 60 degrees at most is a quarter of a ball
    assert!((110..140).contains(&top.rows()), "{}", top.rows());
    assert!(top.vec3s("rest_place").unwrap().iter().all(|p| p[2] > 0.49));
}

#[test]
fn points_on_pieces_lie_on_their_skin_and_never_under_another_piece() {
    // two blocks with one on top of them, and a wedge beside
    let table = Table::default()
        .with("id", Column::U32(vec![0, 1, 2, 3]))
        .with("rest_place", Column::Vec3(vec![[0.0, 0.0, 0.5], [2.0, 0.0, 0.5], [1.0, 0.0, 1.5], [5.0, 0.0, 0.5]]))
        .with("full_size", Column::Vec3(vec![[2.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 1.0, 1.0]]))
        .with("shape", Column::U32(vec![0, 0, 0, 1]));
    let wedge = Shape::from_faces(vec![
        [0.0, 0.0, -1.0, 0.5], [0.0, -1.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.5], [1.0, 0.0, 1.0, 0.5], [-1.0, 0.0, 1.0, 0.5],
    ]);
    let still = table.pieces(object()).unwrap();
    let shapes = (table.u32s("shape").unwrap(), &[wedge][..]);
    let how = Scatter { amount: Amount::Count(2_000), ..Scatter::default() };
    let points = on_pieces(&still, shapes, &[], &how).unwrap();
    // three blocks of 10 square metres less the faces that touch, twice each; the wedge
    let area = 30.0 - 2.0 * (1.0 + 2.0) + 2.0 + 2.0 + 2.0 * 2.0_f32.sqrt();
    spread_evenly("pieces", &points, area);
    let mut under = 0;
    for p in points.vec3s("rest_place").unwrap() {
        if p[0] < 4.0 {
            let blocks = still[..3].iter().map(|b| Field::Box(b.rest_place, b.full_size).at(*p).1);
            let deep = blocks.fold(f32::MAX, f32::min);
            assert!(deep.abs() < 1e-5, "{p:?} {deep}");
            // the seams between blocks: the plane x = 1 below, and the plane z = 1 under the upper block
            under += usize::from((p[0] - 1.0).abs() < 1e-5 && p[2] < 0.98 || (p[2] - 1.0).abs() < 1e-5 && p[0] > 0.02 && p[0] < 1.98);
        } else {
            let on = [p[2], 0.5 - p[1].abs(), (1.0 - (p[0] - 5.0).abs() - p[2]) / 2.0_f32.sqrt()];
            assert!(on.iter().all(|x| *x > -1e-5) && on.iter().any(|x| x.abs() < 1e-5), "{p:?} {on:?}");
        }
    }
    assert_eq!(under, 0);
}

/// A table over a floor: under the open sky nothing lies below it, and never anything in its legs.
#[test]
fn nothing_lies_in_another_thing_or_under_a_roof() {
    let piece = |id: u32, place, size| {
        let table = Table::default()
            .with("id", Column::U32(vec![id]))
            .with("rest_place", Column::Vec3(vec![place]))
            .with("full_size", Column::Vec3(vec![size]));
        table.pieces(object()).unwrap()[0]
    };
    let floor = [piece(0, [0.0, 0.0, -0.5], [6.0, 6.0, 1.0])];
    let others = [
        piece(1, [0.0, 0.0, 2.0], [2.0, 2.0, 0.2]),
        piece(2, [0.0, 0.0, 1.0], [0.4, 0.4, 2.0]),
    ];
    let within = |p: &Vec3, half: f32| p[0].abs() < half && p[1].abs() < half;
    for (open, area) in [(false, 36.0 - 0.16), (true, 36.0 - 4.0)] {
        let how = Scatter {
            amount: Amount::Dense(30.0),
            up: 0.5,
            open,
            ..Scatter::default()
        };
        let points = on_pieces(&floor, (&[], &[]), &others, &how).unwrap();
        let places = points.vec3s("rest_place").unwrap();
        assert!(
            (places.len() as f32 / (30.0 * area) - 1.0).abs() < 0.03,
            "{} on {area}",
            places.len()
        );
        assert!(
            places
                .iter()
                .all(|p| p[2].abs() < 1e-5 && !within(p, 0.199))
        );
        assert_eq!(places.iter().any(|p| within(p, 0.99)), !open);
    }
}

#[test]
fn what_cannot_be_is_refused() {
    let ball = Field::Ball([0.0; 3], 1.0);
    let how = Scatter::default();
    let code = |low, high, how: &Scatter| on_field(&mut ball.clone(), low, high, how).unwrap_err().code;
    assert_eq!(code([5.0; 3], [6.0; 3], &how), "scatter.no_surface");
    assert_eq!(code([1.0; 3], [0.0; 3], &how), "scatter.no_space");
    assert_eq!(code([-2.0; 3], [2.0; 3], &Scatter { amount: Amount::Count(0), ..how }), "scatter.count");
    assert_eq!(code([-2.0; 3], [2.0; 3], &Scatter { radius: 0.0, ..how }), "scatter.value");
    let nothing = on_field(&mut Plain(|_| f32::NAN), [-2.0; 3], [2.0; 3], &how).unwrap_err();
    assert_eq!(nothing.code, "scatter.no_distance");
}
