//! The place of each field in memory, in Rust and in Slang.

use rendom_core::{Hit, PieceNow, PieceRest, PointNow, PointRest, Ray};
use std::mem::offset_of;

const SLANG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/slang");

/// Name, first byte and Slang type of each field of a struct in a Slang file. All fields are
/// 4 byte words without gaps, so the place follows from the order.
fn slang(file: &str, name: &str) -> (Vec<(String, usize)>, usize) {
    let path = format!("{}/{file}", SLANG);
    let text = std::fs::read_to_string(path).unwrap();
    let body = text.split(&format!("struct {name}\n")).nth(1);
    let body = body
        .or_else(|| text.split(&format!("struct {name}\r\n")).nth(1))
        .unwrap();
    let mut fields = Vec::new();
    let mut at = 0;
    for line in body.split('}').next().unwrap().lines() {
        let Some(line) = line.trim().strip_prefix("public ") else {
            continue;
        };
        let (kind, field) = line.split(';').next().unwrap().split_once(' ').unwrap();
        let words = match kind {
            "uint" | "int" | "float" => 1,
            "float3" => 3,
            "float4" => 4,
            other => panic!("{other}"),
        };
        assert!(
            at % 16 + words * 4 <= 16,
            "{name}.{field} crosses a border of 16 bytes"
        );
        fields.push((field.to_owned(), at));
        at += words * 4;
    }
    (fields, at)
}

/// What a film function gets and gives exists in Slang only. Its places are part of the contract.
#[test]
fn film_functions_know_the_light() {
    let field = |(name, at): (&str, usize)| (name.to_owned(), at);
    let light = [("way", 0), ("index", 12), ("colour", 16)].map(field);
    assert_eq!(slang("film.slang", "Light"), (light.to_vec(), 28));
    let text = std::fs::read_to_string(format!("{}/film.slang", SLANG));
    let signature = text.unwrap().replace("//", "");
    let signature: Vec<&str> = signature.split_whitespace().collect();
    let wanted = "float3 film_light(Hit hit, Surface surface, float3 view, float lit, \
                  Light light, FilmMoment moment);";
    assert!(signature.join(" ").contains(wanted));
}

/// Compares a Rust record with stored places and with the Slang file.
macro_rules! check {
    ($file:literal, $type:ident, $size:literal, $($field:ident $at:literal),+) => {
        let stored = vec![$((stringify!($field).to_owned(), $at)),+];
        let rust = vec![$((stringify!($field).to_owned(), offset_of!($type, $field))),+];
        assert_eq!(rust, stored, "{} in Rust", stringify!($type));
        assert_eq!(size_of::<$type>(), $size);
        assert_eq!(slang($file, stringify!($type)), (stored, $size), "{} in Slang", stringify!($type));
    };
}

#[test]
fn pieces_and_points() {
    check!("piece.slang", PieceRest, 112, rest_place 0, id 12, rest_turn 16, full_size 32, object 44,
        anchor_place 48, seed 60, anchor_turn 64, pattern_offset 80, group 92, colour 96, birth 108);
    check!("piece.slang", PieceNow, 48, place 0, row 12, turn 16, size 32, at_rest 44);
    check!("piece.slang", PointRest, 48, rest_place 0, id 12, colour 16, radius 28, object 32, seed 36,
        group 40, birth 44);
    check!("piece.slang", PointNow, 16, place 0, radius 12);
}

#[test]
fn a_hit_has_no_uv() {
    check!("hit.slang", Ray, 32, from 0, farthest 12, way 16, travelled 28);
    // The list is complete: the size leaves no room for another field.
    check!("hit.slang", Hit, 96, place 0, distance 12, normal 16, object 28, pattern_point 32, piece 44,
        pattern_offset 48, seed 60, colour 64, row 76, turn 80);
}
