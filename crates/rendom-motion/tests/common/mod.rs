//! Tables and graphs that several tests use.
#![allow(dead_code)]

use rendom_core::math::{Vec3, normalize, turn_around};
use rendom_core::{Column, Name, ObjectId, Strikes, Table, Tick, random};
use rendom_motion::Graph;
use rendom_motion::motions::with_swaps;

pub const HIT: i64 = 480_000;

pub fn object() -> ObjectId {
    Name::new("tower").unwrap().object_id()
}

pub fn strikes() -> Strikes {
    let at = |name: &str, tick| (Name::new(name).unwrap(), Tick(tick));
    Strikes([at("tower.hit", HIT), at("tower.end", HIT + 96_000)].into())
}

/// Random numbers for a test, one row after the other.
pub struct Dice(pub u32);

impl Dice {
    pub fn unit(&mut self) -> f32 {
        self.0 += 1;
        random::unit(random::of_element(self.0, 77))
    }
    pub fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
    pub fn vec3(&mut self, low: f32, high: f32) -> Vec3 {
        std::array::from_fn(|_| self.between(low, high))
    }
}

/// Random pieces with the columns of every operator. A third swaps places.
pub fn pieces(rows: usize) -> Table {
    let mut dice = Dice(rows as u32);
    let mut vec3 = |low, high| Column::Vec3((0..rows).map(|_| dice.vec3(low, high)).collect());
    let table = Table::default()
        .with("rest_place", vec3(-140.0, 140.0))
        .with("start_place", vec3(-140.0, 140.0))
        .with("full_size", vec3(0.2, 3.0))
        .with("anchor_place", vec3(-0.5, 0.5))
        .with("pattern_offset", vec3(0.0, 64.0))
        .with("spin", vec3(-4.0, 4.0))
        .with("hang_offset", vec3(-12.0, 12.0))
        .with("fall_speed", vec3(-15.0, 15.0))
        .with("tumble", vec3(-5.0, 5.0));
    let mut turn = || Column::Turn((0..rows).map(|_| turn(&mut dice)).collect());
    let table = table.with("rest_turn", turn()).with("anchor_turn", turn());
    let mut arrive: Vec<i32> = (0..rows)
        .map(|_| dice.between(-300_000.0, 0.0) as i32)
        .collect();
    arrive.sort();
    let after = (0..rows)
        .map(|_| dice.between(0.0, 24_000.0) as i32)
        .collect();
    let lift = (0..rows).map(|_| dice.between(0.0, 9.0)).collect();
    let breaks = (0..rows)
        .map(|_| dice.between(0.0, 24_000.0) as i32)
        .collect();
    let table = table
        .with("fall_after", Column::I32(after))
        .with("lift", Column::F32(lift))
        .with("break_after", Column::I32(breaks))
        .with(
            "part",
            Column::U32((0..rows as u32).map(|i| i % 3).collect()),
        )
        .with(
            "id",
            Column::U32((0..rows as u32).map(|i| i * 7 + 1).collect()),
        )
        .with("arrive", Column::I32(arrive));
    let pairs: Vec<[u32; 2]> = (0..rows as u32 / 6)
        .map(|i| [i * 7 + 1, (rows as u32 - 1 - i) * 7 + 1])
        .collect();
    with_swaps(table, &pairs).unwrap()
}

fn turn(dice: &mut Dice) -> [f32; 4] {
    turn_around(normalize(dice.vec3(-1.0, 1.0)), dice.between(0.0, 6.0))
}

pub fn graph(text: &str) -> Graph {
    serde_json::from_str(text).unwrap()
}

const ARRIVAL: &str = r#"{"name": "fly", "operator": "arrival", "set": {"land": "tower.hit-2", "flight": 0.62, "power": 2.2}}"#;

/// Each motion by itself after an arrival, and all of them in a row.
pub fn graphs() -> Vec<(&'static str, Graph)> {
    let after = |rest: &str| graph(&format!("[{ARRIVAL}, {rest}]"));
    vec![
        ("nothing", Graph::default()),
        ("arrival", graph(&format!("[{ARRIVAL}]"))),
        (
            "hang and strike",
            after(
                r#"{"name": "wait", "operator": "hang", "inputs": ["fly"], "set": {"at": 0, "rise": 0, "sway": [0.2, 0.1, 0.4], "period": 3}},
               {"name": "home", "operator": "strike", "inputs": ["wait"], "set": {"land": "tower.hit", "flight": 0.4, "power": 3}}"#,
            ),
        ),
        (
            "fall",
            after(
                r#"{"name": "down", "operator": "fall", "inputs": ["fly"], "set": {"at": "tower.hit", "gravity": 9.81, "drag": 1.6, "floor": -150}}"#,
            ),
        ),
        (
            "swap",
            after(
                r#"{"name": "change", "operator": "swap", "inputs": ["fly"], "set": {"land": "tower.end", "flight": 1, "power": 2, "side": 4}}"#,
            ),
        ),
        (
            "grow",
            after(
                r#"{"name": "in", "operator": "grow", "inputs": ["fly"], "set": {"land": "tower.hit+1", "flight": 5, "power": 1, "axis": "y"}}"#,
            ),
        ),
        (
            "noise and stop",
            after(
                r#"{"name": "push", "operator": "noise", "inputs": ["fly"], "set": {"amount": 2, "swirl": 9, "period": 1.5, "which": 4}},
               {"name": "still", "operator": "stop", "inputs": ["push"], "set": {"at": "tower.end"}}"#,
            ),
        ),
        (
            "noise",
            graph(
                r#"[{"name": "push", "operator": "noise", "set": {"amount": 2, "swirl": 9, "period": 1.5, "which": 4}}]"#,
            ),
        ),
        (
            "slide along a ball",
            after(
                r#"{"name": "now", "operator": "follow", "inputs": ["fly"], "set": {"at": 0, "lasts": 12, "shape": "ball", "middle": [10, -20, 5], "size": [90, 0, 0]}}"#,
            ),
        ),
        (
            "slide along a box",
            after(
                r#"{"name": "now", "operator": "follow", "inputs": ["fly"], "set": {"at": 0, "lasts": 12, "shape": "box", "middle": [10, -20, 5], "size": [90, 60, 120], "gap": 0.2}}"#,
            ),
        ),
        (
            "stop at a floor",
            after(
                r#"{"name": "now", "operator": "follow", "inputs": ["fly"], "set": {"at": 0, "lasts": 12, "way": "stop", "shape": "floor", "middle": [0, 0, -30]}}"#,
            ),
        ),
        (
            "keep to a ball",
            after(
                r#"{"name": "now", "operator": "follow", "inputs": ["fly"], "set": {"at": 0, "lasts": 12, "way": "keep", "shape": "ball", "middle": [10, -20, 5], "size": [90, 0, 0], "gap": -0.1}}"#,
            ),
        ),
        (
            "clear of a box",
            after(
                r#"{"name": "now", "operator": "follow", "inputs": ["fly"], "set": {"at": 0, "lasts": 12, "way": "clear", "shape": "box", "middle": [10, -20, 5], "size": [90, 60, 120]}}"#,
            ),
        ),
        (
            "attract to a point",
            after(
                r#"{"name": "now", "operator": "attract", "inputs": ["fly"], "set": {"at": "tower.hit", "middle": [10, -20, 5], "pull": 0.7, "far": 200, "spread": 2}}"#,
            ),
        ),
        (
            "attract to a line",
            after(
                r#"{"name": "now", "operator": "attract", "inputs": ["fly"], "set": {"at": "tower.hit", "to": "line", "size": [40, -90, 10], "takes": 3}}"#,
            ),
        ),
        (
            "attract home",
            after(
                r#"{"name": "now", "operator": "attract", "inputs": ["fly"], "set": {"at": "tower.hit-1", "to": "own", "takes": 4, "spread": 1}}"#,
            ),
        ),
        (
            "attract to a box",
            after(
                r#"{"name": "now", "operator": "attract", "inputs": ["fly"], "set": {"at": "tower.hit", "to": "box", "size": [40, 90, 10], "power": 0.5}}"#,
            ),
        ),
        (
            "shatter",
            after(
                r#"{"name": "now", "operator": "shatter", "inputs": ["fly"], "set": {"at": "tower.hit"}}"#,
            ),
        ),
        (
            "everything",
            after(
                r#"{"name": "wait", "operator": "hang", "inputs": ["fly"], "set": {"at": 0, "rise": 1, "sway": [0.2, 0.1, 0.4], "period": 3}},
               {"name": "home", "operator": "strike", "inputs": ["wait"], "set": {"land": "tower.hit", "flight": 0.4, "power": 3}},
               {"name": "change", "operator": "swap", "inputs": ["home"], "set": {"land": "tower.hit+1", "flight": 0.8, "power": 2, "side": 2}},
               {"name": "down", "operator": "fall", "inputs": ["change"], "set": {"at": "tower.end", "gravity": 9.81, "drag": 0, "floor": -150}},
               {"name": "again", "operator": "arrival", "inputs": ["down"], "set": {"land": "tower.end+12", "flight": 0.62, "power": 2.2}}"#,
            ),
        ),
    ]
}

/// Random ticks from before the first take-off to after the last landing.
pub fn ticks(count: usize) -> Vec<Tick> {
    let mut dice = Dice(5);
    (0..count)
        .map(|_| Tick(dice.between(-20_000.0, 1_300_000.0) as i64))
        .collect()
}
