//! Copy to points: the copies are the pieces, only elsewhere.

mod common;

use common::*;
use rendom_core::math::{add, rotate, sub};
use rendom_core::{Column, Table, Tick};
use rendom_motion::{copy_to_points, pieces_at};

/// Points with a turn, an arrival and a value of the film.
fn points(rows: u32) -> Table {
    let mut dice = Dice(rows + 9);
    let vec3 = (0..rows).map(|_| dice.vec3(-90.0, 90.0)).collect();
    let arrive = (0..rows).map(|_| dice.between(-90_000.0, 0.0) as i32);
    let arrive = Column::I32(arrive.collect());
    let half = std::f32::consts::FRAC_1_SQRT_2;
    Table::default()
        .with("id", Column::U32((0..rows).collect()))
        .with("rest_place", Column::Vec3(vec3))
        .with("rest_radius", Column::F32(vec![0.1; rows as usize]))
        .with(
            "rest_turn",
            Column::Turn(vec![[0.0, 0.0, half, half]; rows as usize]),
        )
        .with("arrive", arrive)
        .with("wet", Column::F32((0..rows).map(|i| i as f32).collect()))
}

#[test]
fn copies_keep_anchor_offset_and_size_bit_for_bit_and_everything_else_moves_along() {
    let (three, spots) = (pieces(3), points(200));
    let all = copy_to_points(&three, &spots).unwrap();
    assert_eq!(all.rows(), 600);
    let (from, to) = (
        three.pieces(object()).unwrap(),
        all.pieces(object()).unwrap(),
    );
    let top = 1 + from.iter().map(|piece| piece.id).max().unwrap();
    let wet = all.f32s("wet").unwrap();
    for (row, copy) in to.iter().enumerate() {
        let (point, piece) = (copy.id / top, copy.id % top);
        let one = from.iter().position(|from| from.id == piece).unwrap();
        for (a, b) in [
            (copy.anchor_place, from[one].anchor_place),
            (copy.pattern_offset, from[one].pattern_offset),
            (copy.full_size, from[one].full_size),
        ] {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
        assert_eq!(
            copy.anchor_turn.map(f32::to_bits),
            from[one].anchor_turn.map(f32::to_bits)
        );
        let spot = spots.vec3s("rest_place").unwrap()[point as usize];
        let turn = spots.turns("rest_turn").unwrap()[point as usize];
        assert_eq!(
            copy.rest_place,
            add(spot, rotate(turn, from[one].rest_place))
        );
        assert_eq!(wet[row], point as f32);
    }
    // The copies fly as their models do, each to its own point.
    let (_, graph) = &graphs()[1];
    let tick = Tick(HIT - 100_000 - 90_000);
    let now = pieces_at(&all, object(), graph, &strikes(), tick).unwrap();
    assert!(now.iter().any(|now| now.at_rest == 1) && now.iter().any(|now| now.at_rest == 0));
    // Everything stays the same when it is done again, and when points are added.
    assert!(copy_to_points(&three, &spots).unwrap() == all);
    let more = copy_to_points(&three, &points(201)).unwrap();
    assert!(
        all.u32s("id")
            .unwrap()
            .iter()
            .all(|id| more.u32s("id").unwrap().contains(id))
    );
}

#[test]
fn a_single_piece_takes_the_defaults_of_the_model_and_own_offsets_when_the_points_bring_them() {
    let one = Table::default()
        .with("id", Column::U32(vec![0]))
        .with("rest_place", Column::Vec3(vec![[0.0, 0.0, 0.5]]))
        .with("full_size", Column::Vec3(vec![[1.0; 3]]));
    let spots = points(20);
    let copies = copy_to_points(&one, &spots)
        .unwrap()
        .pieces(object())
        .unwrap();
    assert!(
        copies
            .windows(2)
            .all(|w| w[0].pattern_offset == w[1].pattern_offset)
    );
    assert!(copies.windows(2).all(|w| w[0].seed != w[1].seed));
    let offsets: Vec<_> = (0..20).map(|i| [i as f32, 0.0, 0.0]).collect();
    let spots = spots.with("pattern_offset", Column::Vec3(offsets));
    let copies = copy_to_points(&one, &spots)
        .unwrap()
        .pieces(object())
        .unwrap();
    assert!(
        copies
            .iter()
            .all(|copy| copy.pattern_offset[0] == copy.id as f32)
    );
    let foot = |copy: &rendom_core::PieceRest| sub(copy.rest_place, [0.0, 0.0, 0.5]);
    let place = |id: u32| spots.vec3s("rest_place").unwrap()[id as usize];
    assert!(
        copies
            .iter()
            .all(|copy| (foot(copy)[2] - place(copy.id)[2]).abs() < 1e-5)
    );
}

#[test]
fn too_many_ids_and_wrong_tables_are_refused() {
    let far = points(2).with("id", Column::U32(vec![0, u32::MAX]));
    let error = copy_to_points(&pieces(3), &far).unwrap_err();
    assert_eq!(error.code, "operator.too_many_ids");
    let late = points(2).with("arrive", Column::I32(vec![i32::MIN, 0]));
    let error = copy_to_points(&pieces(3), &late).unwrap_err();
    assert_eq!(error.code, "clock.outside");
    let error = copy_to_points(&points(2), &pieces(3)).unwrap_err();
    assert_eq!(error.code, "attribute.missing");
}
