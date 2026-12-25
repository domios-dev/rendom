//! Copy to points: a few pieces, set down again at every point.
//!
//! It creates elements, so it runs once before the film and writes a new table; a graph cannot
//! hold it. The copies then move like any others.

use rendom_core::attribute::{Column, Kind, PIECE_STATIC, POINT_STATIC, Table};
use rendom_core::math::{Turn, UPRIGHT, Vec3, add, rotate};
use rendom_core::{Error, Failure, Name, ObjectId, random};
use std::collections::BTreeMap;

use crate::motions::turn_after;

/// Sets a copy of all `pieces` at every one of the `points`: the zero of the pieces' space comes
/// to the point, turned by the point's column `rest_turn` if it has one.
///
/// - **id** is the point's id times the count of ids in `pieces`, plus the piece's. So it stays
///   the same when points are added. **seed** comes from both seeds.
/// - Places (`rest_place`, `start_place`, `swap_place`) and turns move along, directions
///   (`hang_offset`, `fall_speed`) are turned.
/// - Anchor, pattern offset and full size are those of the piece, bit for bit. So all copies
///   show the same stone; a column `pattern_offset` of the points gives each its own.
/// - `arrive` of point and piece are added, and the rows sorted by it.
/// - Any other column comes from the points if they have it, or else from the pieces.
pub fn copy_to_points(pieces: &Table, points: &Table) -> Result<Table, Error> {
    let faults = pieces.check_pieces().into_iter();
    if let Some(error) = Error::all(faults.chain(points.check_points()).collect()) {
        return Err(error);
    }
    let none = Vec::new();
    let ids = |table: &Table| table.u32s("id").unwrap_or(&none).to_vec();
    let (piece_ids, point_ids) = (ids(pieces), ids(points));
    let count = piece_ids.iter().max().map_or(1, |id| u64::from(*id) + 1);
    let new_id = |point: usize, piece: usize| {
        u64::from(point_ids[point]) * count + u64::from(piece_ids[piece])
    };
    let highest = point_ids
        .iter()
        .max()
        .map_or(0, |id| (u64::from(*id) + 1) * count);
    if highest > 1 << 32 {
        return Err(Error::new(
            Failure::Refused,
            "operator.too_many_ids",
            format!("the ids of the copies would go up to {highest}"),
            "number points and pieces from 0 without gaps",
        ));
    }

    // Defaults that depend on the piece are written out, or the copies would get others.
    let object = ObjectId::NONE;
    let still = pieces.pieces(object)?;
    let spots = points.points(object)?;
    let turns = points.turns("rest_turn");
    let turn = |point: usize| turns.map_or(UPRIGHT, |turns| turns[point]);
    let arrive = |point: usize, piece: usize| {
        let get = |table: &Table, row: usize| table.i32s("arrive").map_or(0, |a| a[row]);
        get(points, point) + get(pieces, piece)
    };

    let ends = |table: &Table| -> [i64; 2] {
        let arrive = table.i32s("arrive").unwrap_or_default();
        [arrive.iter().min(), arrive.iter().max()].map(|end| end.map_or(0, |tick| (*tick).into()))
    };
    let (a, b) = (ends(points), ends(pieces));
    if (0..2).any(|i| i32::try_from(a[i] + b[i]).is_err()) {
        return Err(Error::new(
            Failure::Refused,
            "clock.outside",
            "\"arrive\" of a point and of a piece together are more than twelve hours",
            "give the points or the pieces earlier arrivals",
        ));
    }

    let mut rows: Vec<(usize, usize)> = (0..spots.len())
        .flat_map(|point| (0..still.len()).map(move |piece| (point, piece)))
        .collect();
    rows.sort_by_key(|(point, piece)| (arrive(*point, *piece), new_id(*point, *piece)));

    let vec3 = |one: &dyn Fn(usize, usize) -> Vec3| {
        Column::Vec3(
            rows.iter()
                .map(|(point, piece)| one(*point, *piece))
                .collect(),
        )
    };
    let turned = |one: &dyn Fn(usize) -> Turn| {
        let one = |(point, piece): &(usize, usize)| turn_after(turn(*point), one(*piece));
        Column::Turn(rows.iter().map(one).collect())
    };
    let set = |point: usize, place: Vec3| add(spots[point].rest_place, rotate(turn(point), place));
    let number = |one: &dyn Fn(usize, usize) -> u32| {
        Column::U32(
            rows.iter()
                .map(|(point, piece)| one(*point, *piece))
                .collect(),
        )
    };

    let mut table = Table::default()
        .with("id", number(&|point, piece| new_id(point, piece) as u32))
        .with(
            "seed",
            number(&|point, piece| random::of_element(spots[point].seed, still[piece].seed)),
        )
        .with(
            "rest_place",
            vec3(&|point, piece| set(point, still[piece].rest_place)),
        )
        .with("rest_turn", turned(&|piece| still[piece].rest_turn))
        .with(
            "pattern_offset",
            vec3(&|_, piece| still[piece].pattern_offset),
        );
    for (name, column) in &pieces.columns {
        let made = match (name.as_str(), column) {
            ("id" | "seed" | "rest_place" | "rest_turn" | "pattern_offset" | "arrive", _) => {
                continue;
            }
            ("start_place" | "swap_place", Column::Vec3(v)) => {
                vec3(&|point, piece| set(point, v[piece]))
            }
            ("swap_turn", Column::Turn(v)) => turned(&|piece| v[piece]),
            ("hang_offset" | "fall_speed", Column::Vec3(v)) => {
                vec3(&|point, piece| rotate(turn(point), v[piece]))
            }
            _ => picked(column, rows.iter().map(|(_, piece)| *piece)),
        };
        table.columns.insert(name.clone(), made);
    }
    let engine: BTreeMap<&str, Kind> = PIECE_STATIC.iter().chain(POINT_STATIC).copied().collect();
    for (name, column) in &points.columns {
        let own = matches!(
            name.as_str(),
            "pattern_offset" | "colour" | "group" | "birth"
        );
        if own || !engine.contains_key(name.as_str()) {
            let made = picked(column, rows.iter().map(|(point, _)| *point));
            table.columns.insert(name.clone(), made);
        }
    }
    if pieces.i32s("arrive").is_some() || points.i32s("arrive").is_some() {
        let all = rows.iter().map(|(point, piece)| arrive(*point, *piece));
        let name = Name::new("arrive").expect("a valid name");
        table.columns.insert(name, Column::I32(all.collect()));
    }
    Error::all(table.check_pieces()).map_or(Ok(table), Err)
}

/// The values of these rows.
pub(crate) fn picked(column: &Column, rows: impl Iterator<Item = usize>) -> Column {
    match column {
        Column::U32(v) => Column::U32(rows.map(|row| v[row]).collect()),
        Column::I32(v) => Column::I32(rows.map(|row| v[row]).collect()),
        Column::F32(v) => Column::F32(rows.map(|row| v[row]).collect()),
        Column::Vec3(v) => Column::Vec3(rows.map(|row| v[row]).collect()),
        Column::Vec4(v) => Column::Vec4(rows.map(|row| v[row]).collect()),
        Column::Turn(v) => Column::Turn(rows.map(|row| v[row]).collect()),
    }
}
