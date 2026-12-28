//! Every motion on the processor: any moment by itself, exact at rest, nothing static touched.

mod common;

use common::*;
use rendom_core::attribute::{PIECE_STATIC, POINT_STATIC};
use rendom_core::math::{Vec3, sub};
use rendom_core::{Column, Kind, PieceNow, Table, Tick};
use rendom_motion::evaluate::engine_operators;
use rendom_motion::motions::with_swaps;
use rendom_motion::{Graph, Motion, Operator, landed_rows, pieces_at, points_at};

fn at(table: &Table, graph: &Graph, tick: i64) -> Vec<PieceNow> {
    pieces_at(table, object(), graph, &strikes(), Tick(tick)).unwrap()
}

fn length(v: Vec3) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
fn a_hundred_random_times_in_any_order_are_the_same() {
    let table = pieces(60);
    let mut in_order = ticks(100);
    let any_order = in_order.clone();
    in_order.sort();
    for (name, graph) in graphs() {
        let run = |ticks: &[Tick]| -> Vec<_> {
            ticks
                .iter()
                .map(|t| (*t, at(&table, &graph, t.0)))
                .collect()
        };
        let (ordered, mut random) = (run(&in_order), run(&any_order));
        random.sort_by_key(|(tick, _)| *tick);
        assert!(ordered == random, "{name}");
        // It is a motion: the test would also pass if nothing moved.
        let moved = ordered.windows(2).any(|w| w[0].1 != w[1].1);
        assert_eq!(moved, name != "nothing", "{name}");
    }
}

/// The nodes that end at rest, and when each row does.
#[test]
fn the_last_tick_before_arrival_moves_and_the_first_at_arrival_is_exact() {
    let table = pieces(200);
    let rest = table.pieces(object()).unwrap();
    let arrive = table.i32s("arrive").unwrap();
    let graphs = graphs();
    let graph = |wanted: &str| &graphs.iter().find(|(name, _)| *name == wanted).unwrap().1;
    let own: Vec<i64> = arrive
        .iter()
        .map(|a| HIT - 96_000 + i64::from(*a))
        .collect();
    let end = HIT + 96_000;
    for (name, lands) in [
        ("arrival", own),
        ("hang and strike", vec![HIT; 200]),
        ("noise and stop", vec![end; 200]),
        (
            "everything",
            arrive
                .iter()
                .map(|a| end + 576_000 + i64::from(*a))
                .collect(),
        ),
    ] {
        for (row, land) in lands.into_iter().enumerate() {
            let before = at(&table, graph(name), land - 1)[row];
            assert_ne!(before.place, rest[row].rest_place, "{name}");
            assert_eq!(before.at_rest, 0, "{name}");
            let there = at(&table, graph(name), land)[row];
            let still = rest[row].resting(row as u32);
            assert_eq!(
                bytemuck::bytes_of(&there),
                bytemuck::bytes_of(&still),
                "{name}"
            );
        }
    }
}

#[test]
fn a_strike_takes_the_piece_from_where_it_hangs_and_speeds_up() {
    let table = pieces(50);
    let (_, graph) = &graphs()[2];
    let place = |tick| at(&table, graph, tick)[3].place;
    let start = HIT - 19_200;
    // No jump at the take-off, and faster and faster until the dead stop.
    let step = |tick| length(sub(place(tick + 1), place(tick)));
    assert!(step(start) < 1e-3, "{}", step(start));
    let speeds: Vec<f32> = [0.25, 0.5, 0.75, 0.99]
        .map(|share| {
            let tick = start + (19_200.0 * share) as i64;
            length(sub(place(tick + 100), place(tick)))
        })
        .into();
    assert!(speeds.is_sorted(), "{speeds:?}");
    assert_eq!(place(HIT), place(HIT + 1));
    // It waits near its own place in the air.
    let hangs = sub(place(HIT - 30_000), table.vec3s("rest_place").unwrap()[3]);
    let off = sub(hangs, table.vec3s("hang_offset").unwrap()[3]);
    assert!(length(off) < 0.5 && length(off) > 0.0, "{off:?}");
}

/// The fall against small steps of the same forces: slow, but nobody can doubt it.
#[test]
fn a_fall_is_the_sum_of_its_forces() {
    let table = pieces(40);
    let rest = table.pieces(object()).unwrap();
    let (_, graph) = &graphs()[3];
    let (speeds, after) = (
        table.vec3s("fall_speed").unwrap(),
        table.i32s("fall_after").unwrap(),
    );
    let mut landed = 0;
    for row in 0..40 {
        let floor = -150.0 + 0.5 * rest[row].full_size.iter().copied().fold(f32::MAX, f32::min);
        let mut place = rest[row].rest_place.map(f64::from);
        if place[2] < f64::from(floor) {
            continue;
        }
        let mut speed = speeds[row].map(f64::from);
        let start = HIT + i64::from(after[row]);
        assert_eq!(at(&table, graph, start)[row].at_rest, 1);
        let dt = 1.0 / 48_000.0;
        let drag = f64::exp(-1.6 * dt);
        for tick in 1..=384_000_i64 {
            let middle = [speed[0], speed[1], speed[2] - 9.81 * dt / 2.0];
            for i in 0..3 {
                place[i] += middle[i] * dt;
            }
            speed = [speed[0] * drag, speed[1] * drag, speed[2] - 9.81 * dt];
            let down = place[2] <= f64::from(floor);
            if tick % 40_000 == 0 || down {
                let now = at(&table, graph, start + tick)[row];
                let off = sub(now.place, place.map(|x| x as f32));
                assert!(length(off) < 3e-3, "row {row}, tick {tick}: {off:?}");
                let q: f32 = now.turn.iter().map(|x| x * x).sum();
                assert!((q - 1.0).abs() < 1e-5);
            }
            if down {
                landed += 1;
                let now = |later| at(&table, graph, start + tick + later)[row];
                assert_eq!(now(2), now(500_000), "it lies still");
                assert_eq!(now(2).place[2], floor);
                break;
            }
        }
    }
    assert!(landed > 5, "{landed}");
}

#[test]
fn pieces_that_swap_take_each_others_place_and_keep_their_pattern() {
    let table = Table::default()
        .with("id", Column::U32(vec![5, 6, 7]))
        .with(
            "rest_place",
            Column::Vec3(vec![[0.0; 3], [6.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        )
        .with(
            "full_size",
            Column::Vec3(vec![[1.0; 3], [2.0, 1.0, 1.0], [1.0; 3]]),
        )
        .with(
            "rest_turn",
            Column::Turn(vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.6, 0.8],
                [0.0, 0.0, 0.0, 1.0],
            ]),
        );
    let table = with_swaps(table, &[[6, 5]]).unwrap();
    let swap = graph(
        r#"[{"name": "change", "operator": "swap", "set": {"land": 2, "flight": 1, "power": 2, "side": 1.5}}]"#,
    );
    let rest = table.pieces(object()).unwrap();
    assert!(at(&table, &swap, 48_000).iter().all(|now| now.at_rest == 1));
    let there = at(&table, &swap, 96_000);
    assert_eq!(
        (there[0].place, there[0].turn),
        (rest[1].rest_place, rest[1].rest_turn)
    );
    assert_eq!(
        (there[1].place, there[1].turn),
        (rest[0].rest_place, rest[0].rest_turn)
    );
    assert_eq!(there[2], rest[2].resting(2));
    // Each keeps its own size, and a spot on it shows the same stone as before.
    for row in 0..2 {
        assert_eq!(there[row].size, rest[row].full_size);
        for tick in [60_000, 80_000, 96_000] {
            let (first, now) = (rest[row].resting(0), at(&table, &swap, tick)[row]);
            let spot = [0.3, -1.0, 0.7];
            let before = rest[row].pattern_point(&first, rest[row].spot(&first, spot));
            let after = rest[row].pattern_point(&now, rest[row].spot(&now, spot));
            assert!(length(sub(before, after)) < 1e-5);
        }
    }
    // They pass around each other: never closer than the two evasions together at half way.
    let nearest = (48_000..96_000)
        .step_by(200)
        .map(|tick| {
            let now = at(&table, &swap, tick);
            length(sub(now[0].place, now[1].place))
        })
        .fold(f32::MAX, f32::min);
    assert!((nearest - 3.0).abs() < 0.05, "{nearest}");

    let code = |pairs: &[[u32; 2]]| with_swaps(table.clone(), pairs).unwrap_err().code;
    assert_eq!(code(&[[5, 99]]), "operator.unknown_piece");
    assert_eq!(code(&[[5, 6], [6, 7]]), "operator.swap_twice");
    assert_eq!(code(&[[5, 5]]), "operator.swap_twice");
}

#[test]
fn growing_moves_one_face_only_and_ends_at_the_full_size() {
    let mut table = pieces(300);
    // One anchor on the back face, as a stone that comes out of the wall.
    let sizes = table.vec3s("full_size").unwrap().to_vec();
    let anchors = sizes
        .iter()
        .map(|size| [0.1, 0.5 * size[1], -0.2])
        .collect();
    table = table.with("anchor_place", Column::Vec3(anchors));
    let grow = graph(
        r#"[{"name": "in", "operator": "grow", "set": {"land": "tower.hit", "flight": 5, "power": 1, "axis": "y"}}]"#,
    );
    let rest = table.pieces(object()).unwrap();
    let arrive = table.i32s("arrive").unwrap();
    for (row, rest) in rest.iter().enumerate() {
        let land = HIT + i64::from(arrive[row]);
        let full = rest.resting(row as u32);
        let own = |now: &PieceNow, spot| {
            rendom_core::math::rotate_back(now.turn, sub(rest.spot(now, spot), now.place))
        };
        let mut last = 0.0;
        for tick in [land - 200_000, land - 90_000, land - 1] {
            let now = at(&table, &grow, tick)[row];
            assert_eq!((now.place, now.turn), (full.place, full.turn));
            assert_eq!([now.size[0], now.size[2]], [full.size[0], full.size[2]]);
            assert!(now.size[1] > last && now.size[1] < full.size[1]);
            last = now.size[1];
            let half = full.size.map(|x| 0.5 * x);
            for x in [-1.0_f32, 1.0] {
                for z in [-1.0_f32, 1.0] {
                    // The back face and all sides lie in the planes of the full piece.
                    let back = own(&now, [x, 1.0, z]);
                    let should = [x * half[0], half[1], z * half[2]];
                    assert!(length(sub(back, should)) < 6e-5, "{back:?} {should:?}");
                    let front = own(&now, [x, -1.0, z]);
                    assert!((front[0] - should[0]).abs() < 6e-5);
                    assert!((front[2] - should[2]).abs() < 6e-5);
                    assert!((front[1] - (half[1] - now.size[1])).abs() < 6e-5);
                }
            }
        }
        assert_eq!(at(&table, &grow, land)[row], full);
        assert_eq!(at(&table, &grow, land - 240_000)[row].size[1], 0.0);
    }
}

#[test]
fn landed_rows_are_right_for_every_motion_also_with_a_later_fall() {
    let table = pieces(400);
    let births = (0..400).map(|i| if i == 390 { 500_000 } else { 0 });
    let late = table.clone().with("birth", Column::I32(births.collect()));
    let some = |name: &str, graph: &Graph| -> usize {
        let mut some = 0;
        // These touch only the pieces that meet something, and which ones that will be nobody knows beforehand. So they may
        // count too few, never too many: the light memory would keep what moves.
        let meets = graph.nodes.iter().any(|node| matches!(node.operator.as_str(), "follow" | "attract"));
        let right = |counted: usize, resting: usize| if meets { counted <= resting } else { counted == resting };
        for table in [&table, &late] {
            let motion = Motion::new(table, graph, &strikes()).unwrap();
            for tick in ticks(150) {
                let resting = |tick: i64| {
                    let now = at(table, graph, tick);
                    now.iter().take_while(|now| now.at_rest == 1).count()
                };
                let landed = motion.landed(tick, tick);
                assert!(right(landed, resting(tick.0)), "{name} {tick:?}: {landed} {}", resting(tick.0));
                // Over a shutter: exactly those that rest at both ends and never move between.
                let close = tick.0 + 1_000;
                let both = resting(tick.0).min(resting(close));
                let counted = motion.landed(tick, Tick(close));
                assert!(right(counted, both), "{name} {tick:?}: {counted} {both}");
                some += usize::from(landed > 0 && landed < 400);
                // To the end of the film: a later fall counts now already.
                let ever = landed_rows(table, graph, &strikes(), tick).unwrap();
                assert!(ever <= landed);
                if matches!(name, "fall") {
                    assert_eq!(ever, 0);
                }
            }
        }
        some
    };
    let graphs = graphs();
    let some: usize = std::thread::scope(|scope| {
        let some = &some;
        let one = |(name, graph)| scope.spawn(move || some(name, graph));
        let all: Vec<_> = graphs
            .iter()
            .map(|(name, graph)| one((*name, graph)))
            .collect();
        all.into_iter().map(|one| one.join().unwrap()).sum()
    });
    assert!(some > 100, "{some}");
}

#[test]
fn a_moving_piece_is_never_among_the_landed() {
    let few = |arrive: Vec<i32>| {
        let rows = arrive.len();
        pieces(rows).with("arrive", Column::I32(arrive))
    };
    // Row 1 flies until 200,000. Half the search would have jumped over it.
    let unsorted = few(vec![0, 200_000, -100_000, -100_000]);
    for text in [
        r#"[{"name": "fly", "operator": "arrival", "set": {"land": 0, "flight": 1}}]"#,
        r#"[{"name": "in", "operator": "grow", "set": {"land": 0, "flight": 1}}]"#,
    ] {
        let error = Motion::new(&unsorted, &graph(text), &strikes())
            .err()
            .unwrap();
        assert_eq!(error.code, "attribute.order", "{text}");
        let error = landed_rows(&unsorted, &graph(text), &strikes(), Tick(50_000)).unwrap_err();
        assert_eq!(error.code, "attribute.order", "{text}");
    }
    // A swap at any time: who stays is landed for ever, who flies is not.
    for (land, flight) in [
        (0.5, 1.0),
        (0.0, 600.0),
        (-40_000.0, 600.0),
        (40_000.0, 1.0),
    ] {
        let swap = graph(&format!(
            r#"[{{"name": "s", "operator": "swap", "set": {{"land": {land}, "flight": {flight}}}}}]"#
        ));
        let table = few(vec![0; 6]);
        let ids = table.u32s("id").unwrap().to_vec();
        let nobody = with_swaps(table.clone(), &[]).unwrap();
        let last = with_swaps(table, &[[ids[4], ids[5]]]).unwrap();
        for tick in [
            i64::from(i32::MIN),
            -100_000,
            0,
            23_000,
            i64::from(i32::MAX),
        ] {
            let landed = |table: &Table| landed_rows(table, &swap, &strikes(), Tick(tick)).unwrap();
            assert_eq!(landed(&nobody), 6, "{land} {flight} {tick}");
            assert_eq!(landed(&last), 4, "{land} {flight} {tick}");
        }
    }
}

#[test]
fn the_size_tells_pieces_from_points_and_names_stay_apart_in_the_shader() {
    // A film's own attribute may be called as one of points.
    let table = pieces(4).with("rest_radius", Column::F32(vec![0.5; 4]));
    let grow = graph(r#"[{"name": "in", "operator": "grow", "set": {"land": 1}}]"#);
    assert_eq!(grow.check(&engine_operators(), &table), []);
    assert_eq!(at(&table, &grow, 48_000)[0].at_rest, 1);

    let port = |name: &str| format!(r#"{{"name": "{name}", "kind": "f32"}}"#);
    let operator = |name: &str, reads: &[&str], parameters: &str| -> Operator {
        let reads: Vec<_> = reads.iter().map(|name| port(name)).collect();
        serde_json::from_str(&format!(
            r#"{{"name": "{name}", "about": "", "file": "a.slang", "reads": [{}],
                "writes": [{{"name": "place", "kind": "vec3"}}], "parameters": {{{parameters}}}}}"#,
            reads.join(", ")
        ))
        .unwrap()
    };
    let twice = |operator: &Operator| {
        let errors = operator.check();
        errors
            .iter()
            .any(|error| error.code == "operator.name_twice")
    };
    // A dot becomes an underscore in shaders.
    assert!(twice(&operator("a", &["a.b"], r#""a_b": "number""#)));
    assert!(twice(&operator("a", &["a.b", "a_b"], "")));
    assert!(!twice(&operator("a", &["a.b"], r#""a_c": "number""#)));
    // The same between two operators of one film: their names, types and attributes.
    let table = pieces(4)
        .with("rest_radius", Column::F32(vec![0.5; 4]))
        .with("wear.top", Column::F32(vec![0.0; 4]))
        .with("wear_top", Column::F32(vec![0.0; 4]));
    let codes = |a: &Operator, b: &Operator| -> Vec<String> {
        let row = format!(
            r#"[{{"name": "a", "operator": "{}"}}, {{"name": "b", "operator": "{}", "inputs": ["a"]}}]"#,
            a.name, b.name
        );
        let errors = graph(&row).check(&[a.clone(), b.clone()], &table);
        errors.into_iter().map(|error| error.code).collect()
    };
    let none = operator("push", &[], "");
    assert_eq!(
        codes(&none, &operator("pull", &["rest_radius"], "")),
        [""; 0]
    );
    for (a, b) in [("tower.sway", "tower_sway"), ("a.bc", "a_bc")] {
        let codes = codes(&operator(a, &[], ""), &operator(b, &[], ""));
        assert_eq!(codes, ["operator.twice"], "{a} {b}");
    }
    let (a, b) = (
        operator("push", &["wear.top"], ""),
        operator("pull", &["wear_top"], ""),
    );
    assert_eq!(codes(&a, &b), ["operator.name_twice"]);
}

#[test]
fn anchor_offset_and_full_size_stay_bit_for_bit() {
    let table = pieces(500);
    let before = table.pieces(object()).unwrap();
    let copy = table.clone();
    for (name, graph) in graphs() {
        for tick in ticks(20) {
            let now = at(&table, &graph, tick.0);
            // What the hit takes its pattern from is the row of the record at rest.
            assert!(
                now.iter()
                    .enumerate()
                    .all(|(row, now)| now.row as usize == row)
            );
        }
        assert!(table == copy, "{name}");
    }
    let after = table.pieces(object()).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&before),
        bytemuck::cast_slice::<_, u8>(&after)
    );
    // And no operator could: none declares to write one.
    let fixed = |name: &str| {
        PIECE_STATIC
            .iter()
            .chain(POINT_STATIC)
            .any(|(n, _)| *n == name)
    };
    for operator in engine_operators() {
        assert!(operator.check().is_empty(), "{:?}", operator.check());
        assert!(
            operator
                .writes
                .iter()
                .all(|port| !fixed(port.name.as_str()))
        );
    }
}

#[test]
fn neighbours_in_the_noise_move_alike_and_points_can_too() {
    let noise = |amount: f32| {
        graph(&format!(
            r#"[{{"name": "push", "operator": "noise", "set": {{"amount": {amount}, "swirl": 5, "period": 2, "which": 1}}}}]"#
        ))
    };
    let rows = 400;
    let places: Vec<Vec3> = (0..rows)
        .map(|i| [i as f32 * 0.1 - 20.0, 3.0, -7.0])
        .collect();
    let points = Table::default()
        .with("id", Column::U32((0..rows).collect()))
        .with("rest_place", Column::Vec3(places.clone()))
        .with("rest_radius", Column::F32(vec![0.01; rows as usize]));
    let push = |tick| -> Vec<Vec3> {
        let now = points_at(&points, object(), &noise(1.0), &strikes(), Tick(tick)).unwrap();
        assert!(now.iter().all(|point| point.radius == 0.01));
        now.iter()
            .zip(&places)
            .map(|(now, rest)| sub(now.place, *rest))
            .collect()
    };
    let pushes = push(1_000);
    let most = pushes.iter().map(|p| length(*p)).fold(0.0, f32::max);
    assert!(
        most > 0.3 && pushes.iter().flatten().all(|x| x.abs() <= 1.0),
        "{most}"
    );
    for pair in pushes.windows(2) {
        assert!(
            length(sub(pair[1], pair[0])) < 0.15,
            "a jump between neighbours"
        );
    }
    // No jump in time either, also over a whole period and before the start of the film.
    for tick in [-96_000, 0, 96_000, 192_000] {
        for (a, b) in push(tick - 1).iter().zip(push(tick)) {
            assert!(length(sub(*a, b)) < 1e-3);
        }
    }
    let codes: Vec<_> = graphs()[1].1.check(&engine_operators(), &points);
    assert!(
        codes
            .iter()
            .any(|error| error.code == "operator.wrong_element")
    );
}

#[test]
fn mistakes_in_a_graph_are_named() {
    let table = pieces(6);
    let codes = |text: &str| -> Vec<String> {
        let errors = graph(text).check(&engine_operators(), &table);
        errors.into_iter().map(|error| error.code).collect()
    };
    for (graph, code) in [
        // Two motions, but nobody said that the second follows the first.
        (
            r#"[{"name": "a", "operator": "stop", "set": {"at": 1}}, {"name": "b", "operator": "stop", "set": {"at": 2}}]"#,
            "operator.unused",
        ),
        (
            r#"[{"name": "a", "operator": "stop", "set": {"at": 1}}, {"name": "b", "operator": "stop", "set": {"at": 1}},
             {"name": "c", "operator": "stop", "inputs": ["a", "b"], "set": {"at": 2}}]"#,
            "operator.inputs",
        ),
        (
            r#"[{"name": "a", "operator": "strike", "set": {"land": 1, "flight": 0, "power": 2}}]"#,
            "operator.parameter",
        ),
        (
            r#"[{"name": "a", "operator": "strike", "set": {"land": 1, "flight": -1, "power": 2}}]"#,
            "operator.parameter",
        ),
        (
            r#"[{"name": "a", "operator": "strike", "set": {"land": 1, "flight": 1, "power": 1e60}}]"#,
            "operator.parameter",
        ),
        (
            r#"[{"name": "a", "operator": "grow", "set": {"land": 1, "flight": 1, "power": 1, "axis": "w"}}]"#,
            "operator.parameter",
        ),
        (
            r#"[{"name": "a", "operator": "fall", "set": {"at": 1, "gravity": 0, "drag": 0, "floor": 0}}]"#,
            "operator.parameter",
        ),
        (
            r#"[{"name": "a", "operator": "noise", "set": {"amount": 1, "swirl": 0, "period": 1, "which": 0}}]"#,
            "operator.parameter",
        ),
    ] {
        assert!(
            codes(graph).contains(&code.to_owned()),
            "{graph}: {:?}",
            codes(graph)
        );
    }
    // A film cannot take the name of an engine's operator, nor give one field two values.
    let mut own = engine_operators().remove(3);
    let mut all = engine_operators();
    all.push(own.clone());
    let twice = Graph::default().check(&all, &table);
    assert_eq!(twice[0].code, "operator.twice");
    let mut stroke = own.clone();
    stroke.name = rendom_core::Name::new("tower/sway").unwrap();
    assert!(stroke.check().iter().any(|e| e.code == "operator.name"));
    own.reads[0].name = rendom_core::Name::new("at").unwrap();
    assert!(own.check().iter().any(|e| e.code == "operator.name_twice"));
    // The same mistakes are errors, not crashes, for those who skip the check.
    let bare = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![[0.0; 3]]))
        .with("full_size", Column::Vec3(vec![[1.0; 3]]));
    for (name, graph) in graphs().iter().skip(1).filter(|(name, _)| *name != "noise") {
        let error = landed_rows(&bare, graph, &strikes(), Tick(0)).unwrap_err();
        assert_eq!(error.code, "operator.missing_attribute", "{name}");
    }
}

#[test]
fn every_parameter_of_the_engine_has_a_knob_and_a_missing_one_takes_its_default() {
    let table = pieces(30);
    let operators = engine_operators();
    for operator in &operators {
        assert_eq!(operator.check(), [], "{}", operator.name);
        let mut knobs: Vec<_> = operator.knobs.iter().map(|knob| &*knob.name).collect();
        knobs.sort();
        let parameters: Vec<_> = operator.parameters.keys().map(|n| n.as_str()).collect();
        assert_eq!(knobs, parameters, "{}", operator.name);
        // Only a moment of the film has no default: none fits all films.
        for knob in &operator.knobs {
            let time = operator.is_time(&knob.name.to_string().try_into().unwrap());
            assert_eq!(knob.default.is_none(), time, "{}", knob.name);
        }
        // With nothing but its moment it moves as with all defaults written out.
        let node = |set: String| {
            graph(&format!(
                r#"[{{"name": "a", "operator": "{}", "set": {{{set}}}}}]"#,
                operator.name
            ))
        };
        let value = |knob: &rendom_core::Knob| match &knob.default {
            None => "\"tower.hit\"".to_owned(),
            Some(value) => serde_json::to_string(value).unwrap(),
        };
        let set = |all: bool| {
            let knobs = operator.knobs.iter();
            let knobs = knobs.filter(|knob| all || knob.default.is_none());
            let set: Vec<_> = knobs
                .map(|knob| format!("\"{}\": {}", knob.name, value(knob)))
                .collect();
            set.join(", ")
        };
        let (short, long) = (node(set(false)), node(set(true)));
        if ["drift", "puff"].contains(&operator.name.as_str()) {
            // made for points only
            let points = struck(air(50, [1.0, 2.0, 3.0]));
            assert_eq!(short.check(&operators, &points), []);
            let at = |graph| points_at(&points, object(), graph, &strikes(), Tick(HIT)).unwrap();
            assert_eq!(at(&short), at(&long));
            continue;
        }
        if operator.name.as_str() == "sway" {
            // it leans copies and moves nothing else: tests/card.rs
            let leaning = table.clone().with("lean", Column::Vec3(vec![[0.0; 3]; table.rows()]));
            assert_eq!(long.check(&operators, &leaning), []);
            continue;
        }
        assert_eq!(short.check(&operators, &table), [], "{}", operator.name);
        for tick in [HIT - 9_000, HIT + 9_000] {
            // after its moment a simulation needs its store: tests/simulate.rs
            if operator.name.as_str() == "simulate" && tick > HIT {
                continue;
            }
            assert_eq!(at(&table, &short, tick), at(&table, &long, tick));
        }
    }
    let wrong = |text: &str| {
        let errors = graph(text).check(&operators, &table);
        assert_eq!(errors.len(), 1, "{errors:?}");
        errors.into_iter().next().unwrap()
    };
    let error = wrong(r#"[{"name": "in", "operator": "grow", "set": {"land": 1, "axis": 1}}]"#);
    assert_eq!(
        error.message,
        "node \"in\": \"axis\" is 1, allowed is x, y or z"
    );
    let error =
        wrong(r#"[{"name": "home", "operator": "strike", "set": {"land": 1, "flight": 900}}]"#);
    assert!(
        error.message.contains("allowed is 0.02 to 600 s"),
        "{error}"
    );
    assert!(error.next.contains("left out it is 0.4"), "{}", error.next);
    let error =
        wrong(r#"[{"name": "home", "operator": "strike", "set": {"land": 1, "fligt": 1}}]"#);
    assert!(
        error.message.contains("it has: flight, land, power"),
        "{error}"
    );
}

#[test]
fn a_film_may_declare_knobs_for_its_own_operator() {
    let table = pieces(3);
    let declare = |knobs: &str| -> Operator {
        serde_json::from_str(&format!(
            r#"{{"name": "gust", "about": "pushes", "file": "gust.slang",
               "reads": [{{"name": "place", "kind": "vec3"}}], "writes": [{{"name": "place", "kind": "vec3"}}],
               "parameters": {{"push": "number", "way": "number"}}, "knobs": [{knobs}]}}"#
        ))
        .unwrap()
    };
    let push = r#"{"name": "push", "unit": "m", "range": [0, 2], "default": 0.5, "see": "how far it leans"}"#;
    let way = r#"{"name": "way", "range": ["left", "right"], "default": "left", "see": "where it leans to"}"#;
    let codes = |operator: &Operator, set: &str| -> Vec<String> {
        let node = format!(r#"[{{"name": "a", "operator": "gust", "set": {set}}}]"#);
        let errors = graph(&node).check(std::slice::from_ref(operator), &table);
        errors.into_iter().map(|error| error.code).collect()
    };
    let both = declare(&format!("{push}, {way}"));
    assert!(codes(&both, "{}").is_empty());
    assert!(codes(&both, r#"{"way": "right", "push": 2}"#).is_empty());
    assert_eq!(
        codes(&both, r#"{"way": "up", "push": 3}"#),
        ["operator.parameter"; 2]
    );
    // Without a knob a value must be given, as before.
    let one = declare(push);
    assert_eq!(codes(&one, "{}"), ["operator.parameter"]);
    assert!(codes(&one, r#"{"way": 7}"#).is_empty());
    for wrong in [
        push.replace("0.5", "5"),
        push.replace("push", "pull"),
        push.replace("0.5", "[1, 1, 1]"),
        format!("{push}, {push}"),
    ] {
        assert!(!declare(&wrong).check().is_empty(), "{wrong}");
    }
}

#[test]
fn operators_and_graphs_survive_text_and_back() {
    for operator in engine_operators() {
        let text = serde_json::to_string_pretty(&operator).unwrap();
        let back: Operator = serde_json::from_str(&text).unwrap();
        assert_eq!(back, operator);
        assert_eq!(serde_json::to_string_pretty(&back).unwrap(), text);
    }
    for (name, graph) in graphs() {
        let text = serde_json::to_string_pretty(&graph).unwrap();
        let back: Graph = serde_json::from_str(&text).unwrap();
        assert_eq!(back, graph, "{name}");
        assert_eq!(serde_json::to_string_pretty(&back).unwrap(), text);
    }
    // These names stand in the scenes of films. Never change one.
    let names: Vec<String> = engine_operators()
        .iter()
        .map(|o| o.name.to_string())
        .collect();
    assert_eq!(
        names,
        [
            "arrival", "hang", "strike", "stop", "fall", "swap", "grow", "noise",
            "follow", "attract", "shatter", "simulate", "drift", "puff", "sway", "slide"
        ]
    );
    assert_eq!(serde_json::to_string(&Kind::Turn).unwrap(), "\"turn\"");
}

/// Points spread by chance over a box of 20 m around `middle`.
fn air(rows: u32, middle: Vec3) -> Table {
    let mut dice = Dice(3);
    let mut place = |_| rendom_core::math::add(middle, dice.vec3(-10.0, 10.0));
    let places = (0..rows).map(&mut place).collect();
    Table::default()
        .with("id", Column::U32((0..rows).collect()))
        .with("rest_place", Column::Vec3(places))
        .with("air_place", Column::Vec3(vec![middle; rows as usize]))
        .with("rest_radius", Column::F32(vec![0.01; rows as usize]))
}

#[test]
fn wind_keeps_points_in_their_air_and_nobody_sees_them_turn_up() {
    let middle = [4.0, -30.0, 12.0];
    let points = air(500, middle);
    let wind = graph(
        r#"[{"name": "wind", "operator": "drift", "set": {"wind": [3, -1, -5], "air": [20, 20, 20], "edge": 2}}]"#,
    );
    let at = |tick| points_at(&points, object(), &wind, &strikes(), Tick(tick)).unwrap();
    // the longest step of a point in 1/24 s, and a little for rounding
    let step = 35.0_f32.sqrt() / 24.0 + 1e-3;
    let mut jumps = 0;
    for frame in 0..240 {
        let (now, next) = (at(frame * 2_000), at(frame * 2_000 + 2_000));
        for (now, next) in now.iter().zip(&next) {
            let off = sub(now.place, middle);
            assert!(off.iter().all(|x| x.abs() <= 10.0 + 1e-4), "{off:?}");
            assert!((0.0..=0.01).contains(&now.radius));
            let way = sub(next.place, now.place);
            if way.iter().map(|x| x * x).sum::<f32>().sqrt() > step {
                // back at the other side: hardly there before and after
                jumps += 1;
                assert!(now.radius.max(next.radius) < 0.01 * step / 2.0 + 1e-6);
            }
        }
    }
    assert!(jumps > 100, "{jumps}");
}

/// The same points, each raised by a strike: one every 1/50 s, thrown to all sides.
fn struck(points: Table) -> Table {
    let rows = points.rows() as i32;
    let mut dice = Dice(8);
    points
        .with("born", Column::I32((0..rows).map(|row| 960 * row).collect()))
        .with("throw", Column::Vec3((0..rows).map(|_| dice.vec3(-3.0, 3.0)).collect()))
        .with("lasts", Column::F32((0..rows).map(|_| 0.5 + dice.unit()).collect()))
}

#[test]
fn dust_rises_with_its_strike_and_is_gone_after_its_life() {
    let points = struck(air(200, [0.0; 3]));
    let puffs = graph(r#"[{"name": "puff", "operator": "puff", "set": {"at": "tower.hit", "life": 2, "sink": 0}}]"#);
    let rest = points.points(object()).unwrap();
    let at = |tick: i64| points_at(&points, object(), &puffs, &strikes(), Tick(HIT + tick)).unwrap();
    let born = points.i32s("born").unwrap();
    let lasts = points.f32s("lasts").unwrap();
    for tick in [-1, 0, 960, 48_000, 150_000, 400_000] {
        for (row, now) in at(tick).iter().enumerate() {
            let age = tick - i64::from(born[row]);
            let there = age > 0 && age < (96_000.0 * lasts[row]) as i64;
            assert_eq!(now.radius > 0.0, there, "row {row}, {age} ticks old");
            // before and after it does not depend on the time, to the bit
            assert!(there || now.place == rest[row].rest_place);
        }
    }
    // it is never thrown farther than its throw, its curl and the wind
    let far = |now: &rendom_core::PointNow, row: usize| {
        let way = sub(now.place, rest[row].rest_place);
        way.iter().map(|x| x * x).sum::<f32>().sqrt()
    };
    assert!(at(96_000).iter().enumerate().all(|(row, now)| far(now, row) < 3.0 * 3.0_f32.sqrt() + 0.5 * 2.6 + 0.8));
    let motion = rendom_motion::Motion::new(&points, &puffs, &strikes()).unwrap();
    assert_eq!(motion.hidden(), Some(HIT));
    // who writes a radius after it may bring the points back, so nobody can tell
    let grown = graph(r#"[{"name": "puff", "operator": "puff", "set": {"at": "tower.hit"}}, {"name": "wind", "operator": "drift", "inputs": ["puff"], "set": {}}]"#);
    assert_eq!(rendom_motion::Motion::new(&points, &grown, &strikes()).unwrap().hidden(), None);
}
