//! Follow and attract: nobody goes through a surface, everybody arrives, and no earlier frame is asked.

mod common;

use common::*;
use rendom_core::math::{Vec3, add, dot, rotate, sub};
use rendom_core::{Column, Name, PieceNow, Table, Tick};
use rendom_motion::field::Field;
use rendom_motion::{Graph, pieces_at};

const BALL: Field = Field::Ball([1.0, 0.0, 0.0], 2.0);
const BOX: Field = Field::Box([1.0, 0.0, 0.0], [4.0, 3.0, 2.0]);
const FLOOR: Field = Field::Floor(-1.0);
const SHAPES: [(&str, Field); 3] = [
    (r#""shape": "ball", "middle": [1, 0, 0], "size": [4, 4, 4]"#, BALL),
    (r#""shape": "box", "middle": [1, 0, 0], "size": [4, 3, 2]"#, BOX),
    (r#""shape": "floor", "middle": [1, 0, -1]"#, FLOOR),
];

fn far(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

/// Stones to the left of the shapes, thrown to the right, some up and some down, all of them turning.
fn thrown(rows: usize) -> Table {
    let mut dice = Dice(9);
    let mut places = Vec::new();
    let mut speeds = Vec::new();
    for _ in 0..rows {
        let [x, y, z] = dice.vec3(-3.0, 3.0);
        places.push([x - 7.0, y, z + 3.0]);
        let [x, y, z] = dice.vec3(-2.0, 2.0);
        speeds.push([x + 6.0, y, z]);
    }
    let sizes = (0..rows).map(|_| dice.vec3(0.05, 0.4)).collect();
    let tumble = (0..rows).map(|_| dice.vec3(-6.0, 6.0)).collect();
    Table::default()
        .with("id", Column::U32((0..rows as u32).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("full_size", Column::Vec3(sizes))
        .with("fall_speed", Column::Vec3(speeds))
        .with("tumble", Column::Vec3(tumble))
        .with("fall_after", Column::I32(vec![0; rows]))
}

/// A fall, and a node after it if there is one.
fn then(node: &str) -> Graph {
    let node = if node.is_empty() { String::new() } else { format!(", {node}") };
    graph(&format!(
        r#"[{{"name": "fall", "operator": "fall", "set": {{"at": 0, "gravity": 1.5, "floor": -9, "drag": 0}}}}{node}]"#
    ))
}

fn follow(way: &str, set: &str) -> Graph {
    then(&format!(
        r#"{{"name": "follow", "operator": "follow", "inputs": ["fall"], "set": {{"at": 0, "way": "{way}", {set}}}}}"#
    ))
}

fn at(table: &Table, graph: &Graph, tick: i64) -> Vec<PieceNow> {
    pieces_at(table, object(), graph, &strikes(), Tick(tick)).unwrap()
}

/// The deepest corner under the surface, in metres.
fn depth(table: &Table, now: &[PieceNow], field: &Field) -> f32 {
    let rest = table.pieces(object()).unwrap();
    let mut deepest = f32::MIN;
    for (rest, now) in rest.iter().zip(now) {
        for corner in 0..8 {
            let spot = [0, 1, 2].map(|axis| if corner >> axis & 1 == 1 { 1.0 } else { -1.0 });
            deepest = deepest.max(-field.at(rest.spot(now, spot)).1);
        }
    }
    deepest
}

#[test]
fn ten_thousand_stones_go_through_nothing_at_fifty_moments() {
    let table = thrown(10_000);
    for (set, field) in &SHAPES {
        for way in ["slide", "stop", "keep", "clear"] {
            let graph = follow(way, set);
            let mut deepest = f32::MIN;
            let mut met = 0;
            for moment in 0..50 {
                let now = at(&table, &graph, moment * 2_500);
                deepest = deepest.max(depth(&table, &now, field));
                let free = at(&table, &then("").without_last(), moment * 2_500);
                met += now.iter().zip(&free).filter(|(a, b)| a.place != b.place).count();
            }
            println!("{way} {set}: deepest corner {deepest:.6} m, {met} times led aside");
            assert!(deepest < 1e-4, "{way} {set}: {deepest}");
            assert!(met > 10_000, "the test meets the surface");
        }
    }
}

/// The fall alone, to compare.
trait WithoutLast {
    fn without_last(self) -> Graph;
}
impl WithoutLast for Graph {
    fn without_last(mut self) -> Graph {
        self.nodes.truncate(1);
        self
    }
}

/// Who slides goes no faster than in free flight, but for the little by which he is led out of the surface; that shows
/// where the surface turns quickly, at the edges of a box.
#[test]
fn who_slides_never_jumps() {
    let table = thrown(1_000);
    for (set, _) in &SHAPES {
        let graph = follow("slide", set);
        let alone = follow("slide", set).without_last();
        let step = 100;
        let (mut before, mut free) = (at(&table, &graph, 0), at(&table, &alone, 0));
        let mut worst = 0.0_f32;
        for moment in 1..900 {
            let now = at(&table, &graph, moment * step);
            let flies = at(&table, &alone, moment * step);
            for row in 0..now.len() {
                let moved = far(sub(now[row].place, before[row].place));
                worst = worst.max(moved / far(sub(flies[row].place, free[row].place)));
            }
            (before, free) = (now, flies);
        }
        println!("{set}: at most {worst:.3} times as fast as in free flight");
        assert!(worst < 1.6, "{set}: {worst}");
    }
}

/// The time samples of one frame lie much closer than the steps of the story. Whoever is led all through a shutter moves
/// from sample to sample by almost the same way, also over the border between two steps, slow or fast, with short and with
/// long steps. Otherwise the blur would be uneven.
#[test]
fn a_blurred_stone_is_smeared_evenly() {
    // 62 ticks: a sixteenth of half a frame
    const SAMPLE: i64 = 62;
    for (lasts, slow) in [(2.0, 1.0), (20.0, 1.0), (2.0, 0.05), (20.0, 0.05)] {
        let table = thrown(3_000);
        let speeds = table.vec3s("fall_speed").unwrap().iter().map(|v| v.map(|x| x * slow)).collect();
        // the slow ones begin near the ball
        let near = |p: &Vec3| [p[0] * 0.05 - 0.85, p[1] * 0.3, (p[2] - 3.0) * 0.3];
        let places: Vec<Vec3> = table.vec3s("rest_place").unwrap().iter().map(near).collect();
        let table = if slow < 1.0 { table.with("rest_place", Column::Vec3(places)) } else { table };
        let table = table.with("fall_speed", Column::Vec3(speeds));
        let mut graph = follow("slide", &format!(r#""lasts": {lasts}, {}"#, SHAPES[0].0));
        let gravity = if slow < 1.0 { 0.1 } else { 1.5 };
        graph.nodes[0].set.insert(Name::new("gravity").unwrap(), rendom_motion::operator::Value::Number(gravity));
        let border = (lasts * 200.0) as i64;
        let (mut worst, mut uneven, mut seen) = (0.0_f32, 0.0_f32, 0);
        for n in [1, 2, 5, 9, 14, 20, 33, 47, 70, 100] {
            // the border lies in the middle of these nine samples
            let ticks = (0..9).map(|i| n * border + (i - 4) * SAMPLE).filter(|tick| *tick > 0);
            let all: Vec<_> = ticks.map(|tick| at(&table, &graph, tick)).collect();
            for row in (0..table.rows()).filter(|_| all.len() == 9) {
                let touches = |now: &PieceNow| (BALL.at(now.place).1 - 0.5 * far(now.size)).abs() < 1e-4;
                if !all.iter().all(|now| touches(&now[row])) {
                    continue;
                }
                seen += 1;
                let steps: Vec<Vec3> = all.windows(2).map(|two| sub(two[1][row].place, two[0][row].place)).collect();
                let mean = far(sub(all[8][row].place, all[0][row].place)) / 8.0;
                for two in steps.windows(2) {
                    let off = far(sub(two[1], two[0]));
                    worst = worst.max(off);
                    // each place is good to 0.02 mm, so three of them may differ by some of it: a fiftieth of a pixel
                    uneven = uneven.max((off - 1e-4).max(0.0) / mean);
                }
            }
        }
        println!("lasts {lasts}, speed x{slow}: {seen} times seen, steps differ by at most {:.3} mm, {:.1} % of a step", worst * 1e3, uneven * 100.0);
        assert!(seen > 100 && uneven < 0.05, "{lasts} {slow}: {seen} {uneven}");
    }
}

/// Twenty seconds are the coarsest that somebody would ask. A plate thinner than the stones, met at up to 25 m/s.
#[test]
fn long_stories_do_not_let_fast_stones_through_a_thin_plate() {
    let table = thrown(4_000);
    let speeds = table.vec3s("fall_speed").unwrap().iter().map(|v| v.map(|x| x * 3.0)).collect();
    let sizes = vec![[0.1, 0.1, 0.1]; 4_000];
    let table = table.with("fall_speed", Column::Vec3(speeds)).with("full_size", Column::Vec3(sizes));
    let plate = r#""shape": "box", "middle": [1, 0, 0], "size": [0.1, 200, 200]"#;
    for lasts in [2, 8, 20] {
        for way in ["slide", "stop"] {
            let graph = follow(way, &format!(r#""lasts": {lasts}, {plate}"#));
            let through: usize = [20_000, 48_000, 96_000]
                .map(|tick| at(&table, &graph, tick).iter().filter(|now| now.place[0] > 1.0).count())
                .iter()
                .sum();
            assert_eq!(through, 0, "{way}, lasts {lasts}");
        }
    }
    // and all of them would be there without it
    let free = at(&table, &then("").without_last(), 96_000);
    assert!(free.iter().filter(|now| now.place[0] > 1.0).count() > 3_900);
}

#[test]
fn two_stories_in_each_other_are_refused() {
    let mut graph = follow("slide", SHAPES[0].0);
    let mut second = graph.nodes[1].clone();
    second.inputs = vec![second.name.clone()];
    second.name = Name::new("again").unwrap();
    graph.nodes.push(second);
    let error = pieces_at(&thrown(5), object(), &graph, &strikes(), Tick(9)).unwrap_err();
    assert_eq!(error.code, "operator.follow_twice", "{error}");
}

#[test]
fn a_moment_asked_alone_is_the_one_asked_in_order() {
    let table = thrown(500);
    let attract = r#"{"name": "a", "operator": "attract", "inputs": ["fall"], "set": {"at": 0.5, "to": "ball", "spread": 0.5}}"#;
    for graph in [follow("slide", SHAPES[0].0), then(attract)] {
        let in_order: Vec<_> = (0..40).map(|n| at(&table, &graph, n * 2_000)).collect();
        for n in [39, 3, 17, 0] {
            assert_eq!(at(&table, &graph, n * 2_000), in_order[n as usize]);
        }
    }
}

#[test]
fn a_piece_far_from_the_surface_rests_bit_for_bit() {
    let table = thrown(300);
    let graph = graph(r#"[{"name": "f", "operator": "follow", "set": {"at": 0, "middle": [900, 0, 0]}}]"#);
    assert!(at(&table, &graph, 77_000).iter().all(|now| now.at_rest == 1));
}

#[test]
fn everybody_arrives_where_attract_sends_him() {
    let rows = 400;
    let own: Vec<Vec3> = (0..rows).map(|i| [i as f32 * 0.1, 3.0, 1.0]).collect();
    let table = thrown(rows).with("attract_place", Column::Vec3(own.clone()));
    let after = |set: &str| {
        let node = format!(
            r#"{{"name": "a", "operator": "attract", "inputs": ["fall"], "set": {{"at": 0.2, "takes": 0.5, "spread": 0.3, {set}}}}}"#
        );
        // at + spread + takes is second 1
        at(&table, &then(&node), 48_000)
    };
    let all = |set: &str, good: &dyn Fn(usize, &PieceNow) -> bool| {
        let now = after(set);
        assert!(now.iter().enumerate().all(|(row, now)| good(row, now)), "{set}");
    };
    all(r#""middle": [1, 2, 3]"#, &|_, now| now.place == [1.0, 2.0, 3.0]);
    all(r#""to": "own""#, &|row, now| now.place == own[row]);
    all(r#""to": "line", "middle": [1, 0, 0], "size": [0, 0, 6]"#, &|_, now| {
        now.place[0] == 1.0 && now.place[1] == 0.0 && now.place[2].abs() <= 3.0
    });
    all(r#""to": "ball", "middle": [1, 0, 0], "size": [4, 4, 4], "gap": 0.1"#, &|_, now| {
        let reach = 0.5 * far(now.size);
        (BALL.at(now.place).1 - reach - 0.1).abs() < 1e-4
    });
    let free = at(&table, &then("").without_last(), 48_000);
    all(r#""middle": [1, 2, 3], "pull": 0.5"#, &|row, now| {
        let half = add(free[row].place, [1.0, 2.0, 3.0]).map(|x| 0.5 * x);
        far(sub(now.place, half)) < 1e-4
    });
    all(r#""middle": [500, 0, 0], "far": 100"#, &|row, now| now.place == free[row].place);
}

#[test]
fn the_shapes_tell_the_true_distance() {
    let mut dice = Dice(4);
    for field in [BALL, BOX, FLOOR] {
        for _ in 0..5_000 {
            let place = dice.vec3(-5.0, 5.0);
            let (out, there) = field.at(place);
            assert!((far(out) - 1.0).abs() < 1e-5);
            // along the way out the distance grows as fast as the place moves
            let next = add(place, rotate([0.0, 0.0, 0.0, 1.0], out.map(|x| x * 0.01)));
            assert!((field.at(next).1 - there - 0.01).abs() < 1e-4, "{field:?} {place:?}");
        }
    }
}
