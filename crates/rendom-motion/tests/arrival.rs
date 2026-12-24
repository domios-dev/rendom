//! The arrival: exact at rest, on the curve before it, and the same in any order.

use rendom_core::math::{Vec3, sub};
use rendom_core::{Column, Kind, Name, Strikes, Table, Tick};
use rendom_motion::arrival;
use rendom_motion::operator::{Graph, Port};
use rendom_motion::{landed_rows, pieces_at};

fn table() -> Table {
    Table::default()
        .with("id", Column::U32(vec![4, 9, 2]))
        .with(
            "rest_place",
            Column::Vec3(vec![[14.1, 4.3, 1.7], [15.3, 4.9, 20.3], [14.0, 4.0, 47.1]]),
        )
        .with("rest_turn", Column::Turn(vec![[0.0, 0.0, 0.6, 0.8]; 3]))
        .with("full_size", Column::Vec3(vec![[0.4, 0.8, 0.4]; 3]))
        .with("start_place", Column::Vec3(vec![[70.0, -1.0, -18.0]; 3]))
        .with("spin", Column::Vec3(vec![[2.3, -3.4, 0.1]; 3]))
        .with("lift", Column::F32(vec![5.0; 3]))
        .with("arrive", Column::I32(vec![-96_000, -50_000, 0]))
}

fn graph() -> Graph {
    serde_json::from_str(
        r#"[{"name": "fly", "operator": "arrival", "set": {"land": "tower.hit", "flight": 0.62, "power": 2.2}}]"#,
    )
    .unwrap()
}

fn strikes(tick: i64) -> Strikes {
    Strikes([(Name::new("tower.hit").unwrap(), Tick(tick))].into())
}

fn at(tick: i64) -> Vec<rendom_core::PieceNow> {
    let object = Name::new("tower").unwrap().object_id();
    pieces_at(&table(), object, &graph(), &strikes(192_000), Tick(tick)).unwrap()
}

#[test]
fn a_landed_piece_is_exactly_at_rest() {
    let rest = table()
        .pieces(Name::new("tower").unwrap().object_id())
        .unwrap();
    for (row, land) in [96_000, 142_000, 192_000].into_iter().enumerate() {
        let before = at(land - 1)[row];
        assert_eq!(before.at_rest, 0);
        assert_ne!(before.place, rest[row].rest_place);
        for tick in [land, land + 1, land + 1_000_000] {
            assert_eq!(at(tick)[row], rest[row].resting(row as u32));
        }
        // Dead stop: in the last tick it still moves at more than 100 m/s.
        let step = sub(rest[row].rest_place, before.place);
        assert!(step.iter().map(|x| x * x).sum::<f32>().sqrt() * 48_000.0 > 100.0);
    }
}

#[test]
fn before_landing_the_place_follows_the_curve() {
    // Half of the 29,760 ticks of flight are gone: progress 0.5 ^ 2.2.
    let now = at(192_000 - 14_880)[2];
    let way = 0.5_f64.powf(2.2);
    let expected: Vec3 = [
        (70.0 + (14.0 - 70.0) * way) as f32,
        (-1.0 + 5.0 * way) as f32,
        (-18.0 + 65.1 * way + 5.0 * (std::f64::consts::PI * way).sin()) as f32,
    ];
    assert!(
        sub(now.place, expected).iter().all(|d| d.abs() < 2.5e-4),
        "{now:?} {expected:?}"
    );
    assert_eq!(at(0)[2].place, [70.0, -1.0, -18.0]);
}

#[test]
fn any_order_gives_the_same() {
    let ticks: Vec<i64> = (0..100).map(|i| i * 2_111).collect();
    let in_order: Vec<_> = ticks.iter().map(|t| at(*t)).collect();
    for k in 0..100 {
        let i = k * 37 % 100;
        assert_eq!(at(ticks[i]), in_order[i]);
    }
}

#[test]
fn a_moved_strike_moves_the_landing() {
    let object = Name::new("tower").unwrap().object_id();
    let later = pieces_at(
        &table(),
        object,
        &graph(),
        &strikes(198_000),
        Tick(198_000 - 14_880),
    )
    .unwrap();
    assert_eq!(later, at(192_000 - 14_880));
}

#[test]
fn the_landed_are_the_first_so_many() {
    for (tick, count) in [
        (0, 0),
        (95_999, 0),
        (96_000, 1),
        (142_000, 2),
        (191_999, 2),
        (192_000, 3),
    ] {
        assert_eq!(
            landed_rows(&table(), &graph(), &strikes(192_000), Tick(tick)).unwrap(),
            count
        );
        assert_eq!(
            at(tick).iter().filter(|now| now.at_rest == 1).count(),
            count
        );
    }
    let born = table().with("birth", Column::I32(vec![0, 0, 100]));
    let count = |tick| landed_rows(&born, &Graph::default(), &strikes(0), Tick(tick)).unwrap();
    assert_eq!((count(99), count(100)), (2, 3));
}

#[test]
fn no_operator_may_write_a_static_attribute() {
    assert!(arrival::operator().check().is_empty());
    for (name, kind) in [
        ("anchor_place", Kind::Vec3),
        ("anchor_turn", Kind::Turn),
        ("pattern_offset", Kind::Vec3),
        ("full_size", Kind::Vec3),
    ] {
        let mut bad = arrival::operator();
        bad.writes.push(Port {
            name: Name::new(name).unwrap(),
            kind,
        });
        let codes: Vec<_> = bad.check().into_iter().map(|e| e.code).collect();
        assert_eq!(codes, ["operator.writes_static"], "{name}");
        assert_eq!(
            graph().check(&[bad], &table())[0].code,
            "operator.writes_static"
        );
    }
}

#[test]
fn a_graph_is_text_and_its_mistakes_are_all_named() {
    let text = serde_json::to_string(&graph()).unwrap();
    assert_eq!(serde_json::from_str::<Graph>(&text).unwrap(), graph());
    assert!(graph().check(&[arrival::operator()], &table()).is_empty());
    let bad: Graph = serde_json::from_str(
        r#"[{"name": "a", "operator": "arrival", "inputs": ["b"], "set": {"land": "x", "flight": 1.0, "speed": 2.0}},
            {"name": "a", "operator": "swirl"}]"#,
    )
    .unwrap();
    let mut table = table();
    table.columns.remove(&Name::new("lift").unwrap());
    let codes: Vec<_> = bad
        .check(&[arrival::operator()], &table)
        .into_iter()
        .map(|e| e.code)
        .collect();
    assert_eq!(
        codes,
        [
            "operator.input",
            "operator.parameter",
            "operator.unknown_parameter",
            "operator.missing_attribute",
            "operator.node_twice",
            "operator.unknown"
        ]
    );
}

#[test]
fn finished_parameters_are_public_and_refuse_nonsense() {
    let with = |set: &str| {
        let text = format!(r#"[{{"name": "fly", "operator": "arrival", "set": {set}}}]"#);
        let graph: Graph = serde_json::from_str(&text).unwrap();
        arrival::Arrival::of(&graph.nodes[0], &strikes(192_000))
    };
    assert_eq!(
        with(r#"{"land": "tower.hit-1", "flight": 0.62, "power": 2.2}"#).unwrap(),
        arrival::Arrival {
            land: 144_000,
            flight: 29_760,
            power: 2.2
        }
    );
    for bad in [
        r#"{"land": 1, "flight": 0, "power": 2.2}"#,
        r#"{"land": 1, "flight": 0.000001, "power": 2.2}"#,
        r#"{"land": 1, "flight": 0.62, "power": -1}"#,
        r#"{"flight": 0.62, "power": 2.2}"#,
    ] {
        assert_eq!(with(bad).unwrap_err().code, "operator.parameter", "{bad}");
    }
}
