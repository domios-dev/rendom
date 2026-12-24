//! Object-space to world-space placement of piece and point tables.
//!
//! Rule of names (`docs/ARCHITECTURE.md`, section 4):
//! - Every `vec3` column whose name ends in `_place` (except `anchor_place`) is a place in the
//!   object's own unturned space and follows `at` and `yaw`.
//! - Every `turn` column whose name ends in `_turn` (except `anchor_turn`) is a turn in the
//!   object's own unturned space and follows `yaw`.
//! - `anchor_place`, `anchor_turn` and `pattern_offset` belong to the piece itself; `lift` stays
//!   upright along +Z.

use crate::scene::Object;
use rendom_core::math::{Turn, Vec3, add, rotate};
use rendom_core::{Column, Table};

/// Quaternion composition: `a` after `b`.
pub(crate) fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// Transforms every object-space `*_place` and `*_turn` column of `source` into world space by
/// applying `object.yaw` and `object.at`.
pub(crate) fn place_table_in_world(object: &Object, source: &Table, with_turns: bool) -> Table {
    let obj_turn = object.turn();
    let has_yaw = object.yaw != 0.0;
    let has_shift = object.at != [0.0, 0.0, 0.0];
    let mut table = source.clone();

    if has_yaw || has_shift {
        for (name, column) in &source.columns {
            let key = name.as_str();
            if key == "anchor_place" || key == "anchor_turn" {
                continue;
            }
            match column {
                Column::Vec3(places) if key.ends_with("_place") => {
                    let moved: Vec<Vec3> = places
                        .iter()
                        .map(|&p| {
                            let rotated = if has_yaw { rotate(obj_turn, p) } else { p };
                            add(object.at, rotated)
                        })
                        .collect();
                    table = table.with(key, Column::Vec3(moved));
                }
                Column::Turn(turns) if with_turns && has_yaw && key.ends_with("_turn") => {
                    let turned: Vec<Turn> =
                        turns.iter().map(|&q| turn_after(obj_turn, q)).collect();
                    table = table.with(key, Column::Turn(turned));
                }
                _ => {}
            }
        }
    }

    if with_turns && has_yaw && source.column("rest_turn").is_none() && source.rows() > 0 {
        table = table.with("rest_turn", Column::Turn(vec![obj_turn; source.rows()]));
    }

    table
}
