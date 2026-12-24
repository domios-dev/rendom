//! Patterns never stretch or swim: the pattern point in metres from the anchor.

use rendom_core::math::{UPRIGHT, Vec3, add, dot, rotate, scale, sub, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Column, Name, PieceNow, PieceRest, Table};

/// Metres, for places up to 250 m from the zero of the world (`docs/ARCHITECTURE.md`).
const TOLERANCE: f32 = 2.5e-4;

fn near(a: Vec3, b: Vec3) -> bool {
    let d = sub(a, b);
    dot(d, d).sqrt() <= TOLERANCE
}

fn block(size: Vec3) -> PieceRest {
    let table = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![[14.0, 4.0, 30.0]]))
        .with("full_size", Column::Vec3(vec![size]));
    table
        .pieces(Name::new("wall").unwrap().object_id())
        .unwrap()[0]
}

fn random(i: u32, dimension: u32) -> f32 {
    2.0 * unit(of_element(i, dimension)) - 1.0
}

/// Any place and turn within 200 m.
fn flying(rest: &PieceRest, i: u32) -> PieceNow {
    let axis = [random(i, 0), random(i, 1), random(i, 2) + 1.5];
    let axis = scale(axis, 1.0 / dot(axis, axis).sqrt());
    PieceNow {
        place: [
            200.0 * random(i, 3),
            100.0 * random(i, 4),
            50.0 * random(i, 5),
        ],
        turn: turn_around(axis, 3.0 * random(i, 6)),
        ..rest.resting(0)
    }
}

#[test]
fn a_spot_keeps_its_pattern_point_in_flight() {
    for (i, size) in [[0.8, 0.4, 0.4], [3.0, 0.4, 0.2], [0.2, 0.2, 1.4]]
        .into_iter()
        .enumerate()
    {
        let rest = block(size);
        let still = rest.resting(0);
        for k in 0..1000 {
            let k = k + 10_000 * i as u32;
            let spot = [random(k, 7), random(k, 8), random(k, 9)];
            let now = flying(&rest, k);
            let at_rest = rest.pattern_point(&still, rest.spot(&still, spot));
            // True metres from the anchor, which is the middle of the foot.
            let expected = [
                spot[0] * size[0] / 2.0,
                spot[1] * size[1] / 2.0,
                (spot[2] + 1.0) * size[2] / 2.0,
            ];
            assert!(near(at_rest, expected), "{at_rest:?} {expected:?}");
            assert!(near(
                rest.pattern_point(&now, rest.spot(&now, spot)),
                expected
            ));
        }
    }
}

#[test]
fn a_growing_block_moves_its_face_through_the_stone() {
    let rest = block([0.8, 0.4, 2.0]);
    for height in [0.01, 0.2, 1.0, 1.9, 2.0] {
        let now = PieceNow {
            size: [0.8, 0.4, height],
            ..flying(&rest, 5)
        };
        // A point 20 cm above the anchor shows the same stone at any height of the block.
        let anchor = add(now.place, rotate(now.turn, rest.anchor_place));
        let world = add(anchor, rotate(now.turn, [0.3, -0.2, 0.2]));
        assert!(near(rest.pattern_point(&now, world), [0.3, -0.2, 0.2]));
        // The foot stands still, the top is at its true distance from the anchor.
        assert!(near(rest.spot(&now, [0.0, 0.0, -1.0]), anchor));
        let top = rest.pattern_point(&now, rest.spot(&now, [0.5, 1.0, 1.0]));
        assert!(near(top, [0.2, 0.2, height]), "{top:?}");
    }
}

#[test]
fn a_broken_piece_continues_the_stone_of_its_block() {
    let whole = block([2.0, 1.0, 1.0]);
    // The right half, with axes of its own: turned a quarter around Z.
    let quarter = turn_around([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2);
    let back = turn_around([0.0, 0.0, 1.0], -std::f32::consts::FRAC_PI_2);
    let to_middle = [0.5, 0.0, 0.0];
    let half = PieceRest {
        rest_place: add(whole.rest_place, to_middle),
        rest_turn: quarter,
        full_size: [1.0, 1.0, 1.0],
        anchor_place: rotate(back, sub(whole.anchor_place, to_middle)),
        anchor_turn: back,
        ..whole
    };
    let world = add(whole.rest_place, [0.7, 0.3, -0.1]);
    let expected = whole.pattern_point(&whole.resting(0), world);
    assert!(near(expected, [0.7, 0.3, 0.4]));
    assert!(near(half.pattern_point(&half.resting(0), world), expected));
    assert_eq!(half.pattern_offset, whole.pattern_offset);
    assert_eq!(whole.anchor_turn, UPRIGHT);
}
