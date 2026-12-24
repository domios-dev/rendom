//! The stone of a look, so that relief and material have the same values.

use rendom_core::{Error, Failure, Name};
use rendom_shading::params::ParamSet;
use rendom_shading::{Look, Stone, Value};
use std::collections::BTreeMap;

/// The stone whose relief the pieces of an object carry, from kind and values of its look in the
/// scene. `None` for all materials that are no stone: their pieces are plain boxes.
pub fn stone_of(kind: &str, values: &BTreeMap<Name, Vec<f32>>) -> Result<Option<Stone>, Error> {
    let stone: (&str, fn(Look) -> Stone) = match kind {
        "material.slate" => ("slate", |look| look.slate),
        "material.honey" => ("honey", |look| look.honey),
        "material.rock" => ("rock", |look| look.rock),
        _ => return Ok(None),
    };
    let mut look = Look::defaults();
    for (name, numbers) in values {
        let value = match numbers[..] {
            [x] => Value::Number(x),
            [r, g, b] => Value::Colour([r, g, b]),
            _ => {
                return Err(Error::new(
                    Failure::Refused,
                    "geometry.stone_value",
                    format!("\"{name}\" of {kind} has {} numbers", numbers.len()),
                    "give one number, or three for a colour",
                ));
            }
        };
        look.set(&format!("{}.{name}", stone.0), value)?;
    }
    Ok(Some(stone.1(look)))
}

#[test]
fn a_look_gives_its_stone() {
    let name = |text: &str| Name::new(text).unwrap();
    let values = [(name("chip_depth"), vec![0.05])].into();
    let stone = stone_of("material.honey", &values).unwrap().unwrap();
    assert_eq!(stone.chip_depth, 0.05);
    assert_eq!(stone.bevel, Look::defaults().honey.bevel);
    assert!(stone_of("material.plain", &values).unwrap().is_none());
    let wrong = [(name("chip_deep"), vec![0.05])].into();
    assert_eq!(
        stone_of("material.slate", &wrong).unwrap_err().code,
        "param.unknown_name"
    );
}
