//! The stones a mason needs, by name and few knobs: `{"stone": "corbel", "round": 0.8}` in the list `shapes` of an
//! object. Each becomes a plain [`Shape`] before the scene is read, so nothing behind this knows of stones.
//!
//! All look the same way: the front to -Y, as the front of an object, the width along X, the foot down. A stone has no
//! size of its own. The piece that names it has one, and stretches the stone onto it; so one ring stone serves a
//! whole course.

use crate::measure::number;
use crate::{Entry, refused, unknown};
use rendom_core::{Error, Knob, Setting, Shape};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// A stone that the engine knows by name.
pub struct Mason {
    pub name: &'static str,
    /// What one sees.
    pub about: &'static str,
    knobs: fn() -> Vec<Knob>,
    make: fn(&dyn Fn(&str) -> f64) -> Vec<Plane>,
}

/// Outward direction and distance from the middle, in a box from -0.5 to 0.5.
type Plane = [f64; 4];

/// All of them.
pub const STONES: [Mason; 5] = [
    Mason {
        name: "wedge",
        about: "Narrower at the top than at the foot: a buttress, the cap of a wall",
        knobs: || tapered("the top is against the foot", 0.6),
        make: |get| tapered_planes(get("narrow"), get("lean")),
    },
    Mason {
        name: "ring",
        about: "A stone of a round wall: narrower at the back, so that the joints close",
        knobs: || vec![narrow("the back is against the front", 0.85)],
        make: |get| {
            let (mut planes, back) = (cube(), 0.5 * get("narrow"));
            for side in [-1.0, 1.0] {
                planes[usize::from(side > 0.0)] =
                    through([side * 0.5, -0.5], [side * back, 0.5], [0, 1]);
            }
            planes
        },
    },
    Mason {
        name: "voussoir",
        about: "A stone of an arch: narrower below, towards the opening",
        knobs: || tapered("the lower side is against the upper", 0.75),
        make: |get| {
            let up = tapered_planes(get("narrow"), get("lean"));
            up.into_iter().map(|[x, y, z, d]| [x, y, -z, d]).collect()
        },
    },
    Mason {
        name: "corbel",
        about: "Carries what stands out of a wall: flat on top, rounded below, its back in the wall",
        knobs: || {
            vec![
                Knob::number(
                    "lip",
                    "share",
                    [0.05, 0.9],
                    0.3,
                    "how much of the height stays upright in front",
                ),
                Knob::number(
                    "round",
                    "share",
                    [0.0, 1.0],
                    1.0,
                    "0 is a straight slant below, 1 a full round",
                ),
                Knob::number(
                    "foot",
                    "share",
                    [0.05, 0.95],
                    0.3,
                    "how deep the stone still is at its foot",
                ),
            ]
        },
        make: corbel,
    },
    Mason {
        name: "slate",
        about: "A thin plate for a roof, its foot cut at a slant, thinner towards the head",
        knobs: || {
            vec![
                Knob::number(
                    "slant",
                    "share",
                    [-0.5, 0.5],
                    0.08,
                    "how much higher the foot is on the right than on the left",
                ),
                Knob::number(
                    "corners",
                    "share",
                    [0.0, 0.45],
                    0.0,
                    "how much of the width is cut off each lower corner",
                ),
                Knob::number(
                    "thin",
                    "share",
                    [0.1, 1.0],
                    0.5,
                    "how thick the head is against the foot",
                ),
            ]
        },
        make: slate,
    },
];

/// Every stone takes these too. Left out, they are those of the material.
pub const EDGES: [(&str, &str); 3] = [
    ("bevel", "m, how wide the edges are taken off"),
    ("chip_depth", "m, how deep corners and edges are broken"),
    ("chip_share", "share, how many edges and corners are broken"),
];

fn narrow(what: &str, usual: f32) -> Knob {
    let see = format!("how wide {what}; 1 is a box");
    Knob {
        see: Cow::Owned(see),
        ..Knob::number("narrow", "share", [0.05, 1.0], usual, "")
    }
}

fn tapered(what: &str, usual: f32) -> Vec<Knob> {
    let lean = "which side slants: 0 both alike, -1 only the left, 1 only the right";
    vec![
        narrow(what, usual),
        Knob::number("lean", "", [-1.0, 1.0], 0.0, lean),
    ]
}

/// The box from -0.5 to 0.5.
fn cube() -> Vec<Plane> {
    let mut planes = vec![[0.0, 0.0, 0.0, 0.5]; 6];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane[i / 2] = if i % 2 == 0 { -1.0 } else { 1.0 };
    }
    planes
}

/// The plane through two places in the plane of two axes, that has the middle behind it.
fn through(a: [f64; 2], b: [f64; 2], axes: [usize; 2]) -> Plane {
    let mut n = [b[1] - a[1], a[0] - b[0]];
    let mut d = n[0] * a[0] + n[1] * a[1];
    if d < 0.0 {
        (n, d) = ([-n[0], -n[1]], -d);
    }
    let mut plane = [0.0, 0.0, 0.0, d];
    (plane[axes[0]], plane[axes[1]]) = (n[0], n[1]);
    plane
}

/// A box whose sides to the left and right close in towards the top.
fn tapered_planes(narrow: f64, lean: f64) -> Vec<Plane> {
    let mut planes = cube();
    for (side, share) in [(-1.0, 0.5 * (1.0 - lean)), (1.0, 0.5 * (1.0 + lean))] {
        let end = side * (0.5 - (1.0 - narrow) * share);
        // narrower than half and all on one side: the slant then passes the middle
        let mut plane = through([side * 0.5, -0.5], [end, 0.5], [0, 2]);
        if plane[0] * side < 0.0 {
            plane = plane.map(|x| -x);
        }
        planes[usize::from(side > 0.0)] = plane;
    }
    planes
}

fn corbel(get: &dyn Fn(&str) -> f64) -> Vec<Plane> {
    const FACES: usize = 9;
    let (lip, foot, power) = (get("lip"), get("foot"), 1.0 + get("round"));
    // from the lower end of the lip to the front of the foot, round the corner that is taken away
    let at = |i: usize| {
        let (s, c) = (i as f64 / FACES as f64 * std::f64::consts::FRAC_PI_2).sin_cos();
        let (s, c) = (s.powf(2.0 / power), c.powf(2.0 / power));
        [0.5 - foot - (1.0 - foot) * c, 0.5 - lip - (1.0 - lip) * s]
    };
    let mut planes = cube();
    if get("round") == 0.0 {
        planes.push(through(at(0), at(FACES), [1, 2]));
    } else {
        planes.extend((0..FACES).map(|i| through(at(i), at(i + 1), [1, 2])));
    }
    for plane in &mut planes[6..] {
        // the slant looks down and to the front, also when it passes above the middle
        if plane[2] > 0.0 {
            *plane = plane.map(|x| -x);
        }
    }
    planes
}

fn slate(get: &dyn Fn(&str) -> f64) -> Vec<Plane> {
    let (slant, corners, thin) = (get("slant"), get("corners"), get("thin"));
    let mut planes = cube();
    // the front leans back towards the head; the back lies flat
    planes[2] = through([-0.5, -0.5], [0.5 - thin, 0.5], [1, 2]);
    if planes[2][1] > 0.0 {
        planes[2] = planes[2].map(|x| -x);
    }
    let foot = |x: f64| -0.5 + slant.abs() * (0.5 + x * slant.signum());
    if slant != 0.0 {
        planes[4] = through([-0.5, foot(-0.5)], [0.5, foot(0.5)], [0, 2]);
        if planes[4][2] > 0.0 {
            planes[4] = planes[4].map(|x| -x);
        }
    }
    if corners > 0.0 {
        for side in [-1.0, 1.0] {
            let x = side * (0.5 - corners);
            planes.push(through(
                [x, foot(x)],
                [side * 0.5, foot(side * 0.5) + corners],
                [0, 2],
            ));
        }
    }
    planes
}

impl Mason {
    pub fn named(name: &str) -> Result<&'static Self, Error> {
        STONES.iter().find(|one| one.name == name).ok_or_else(|| {
            unknown(
                "stone",
                name,
                STONES.iter().map(|one| one.name),
                "rendom guide list stones",
            )
        })
    }

    pub fn knobs(&self) -> Vec<Knob> {
        (self.knobs)()
    }

    /// The stone with these knobs; the others take their default.
    pub fn shape(&self, with: &BTreeMap<String, f64>) -> Result<Shape, Error> {
        let with: Map<String, Value> = with.iter().map(|(k, v)| (k.clone(), number(*v))).collect();
        self.read(&with)
    }

    fn read(&self, with: &Map<String, Value>) -> Result<Shape, Error> {
        let next = || format!("rendom guide list stones {}", self.name);
        let mut errors = Vec::new();
        let mut settings: BTreeMap<String, f64> = BTreeMap::new();
        let knobs = self.knobs();
        for name in with
            .keys()
            .filter(|name| !knobs.iter().any(|knob| knob.name == **name))
        {
            errors.push(unknown(
                "knob",
                name,
                knobs.iter().map(|knob| knob.name.as_ref()),
                next(),
            ));
        }
        for knob in &knobs {
            let given = with
                .get(knob.name.as_ref())
                .map(|value| match value.as_f64() {
                    Some(value) => Setting::Number(value as f32),
                    None => Setting::Word(Cow::Owned(value.to_string())),
                });
            match knob.setting(given) {
                Ok(Setting::Number(value)) => {
                    drop(settings.insert(knob.name.to_string(), f64::from(value)))
                }
                Ok(_) => unreachable!("every knob here is a number"),
                Err(error) => errors.push(error),
            }
        }
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let planes = (self.make)(&|knob| settings[knob]);
        let faces: Vec<[f32; 4]> = planes.into_iter().map(|p| p.map(|x| x as f32)).collect();
        let shape = Shape::from_faces(faces);
        shape.body()?;
        Ok(shape)
    }
}

/// Writes plain faces for every `{"stone": ...}` in the lists `shapes` of these objects. True: there was one.
pub(crate) fn unfold_in(object: &mut Entry) -> Result<bool, Error> {
    let shapes = object
        .get_mut("build")
        .and_then(|build| build.get_mut("shapes"))
        .and_then(Value::as_array_mut);
    let mut changed = false;
    let mut errors = Vec::new();
    for (i, shape) in shapes.into_iter().flatten().enumerate() {
        let Some(asked) = shape
            .as_object()
            .filter(|shape| shape.contains_key("stone"))
        else {
            continue;
        };
        changed = true;
        match plain(asked) {
            Ok(plain) => *shape = plain,
            Err(mut error) => {
                let name = asked
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                error.message = format!("shape {} {name}: {}", i + 1, error.message);
                errors.push(error);
            }
        }
    }
    Error::all(errors).map_or(Ok(changed), Err)
}

fn plain(asked: &Entry) -> Result<Value, Error> {
    let Some(name) = asked["stone"].as_str() else {
        let next = "write {\"stone\": \"corbel\"}; rendom guide list stones shows all";
        return Err(refused("shape.stone", "\"stone\" is not a name", next));
    };
    let stone = Mason::named(name)?;
    let mut with = asked.clone();
    let mut own = Map::new();
    with.remove("stone");
    for key in EDGES.iter().map(|(key, _)| *key).chain(["name"]) {
        own.extend(with.remove(key).map(|value| (key.to_owned(), value)));
    }
    own.entry("name").or_insert(name.into());
    let faces = stone.read(&with)?.faces;
    own.insert(
        "faces".into(),
        serde_json::to_value(faces).expect("numbers"),
    );
    Ok(own.into())
}

/// The same for a scene that is plain but for its stones. A scene with parts gets this from [`crate::unfold`].
pub fn unfold_stones(scene: &mut Value) -> Result<bool, Error> {
    let mut changed = false;
    let mut errors = Vec::new();
    for object in scene
        .get_mut("objects")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let Some(object) = object.as_object_mut() else {
            continue;
        };
        let name = crate::name_of(object).to_owned();
        match unfold_in(object) {
            Ok(did) => changed |= did,
            Err(error) => errors.extend(crate::unfold::flat(Error {
                message: format!("{name}: {}", error.message),
                ..error
            })),
        }
    }
    Error::all(errors).map_or(Ok(changed), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Every stone at the ends of all its knobs is a body that fills its box: a piece gets the size it asks for.
    #[test]
    fn every_stone_is_convex_and_fills_its_box() {
        for stone in &STONES {
            let knobs = stone.knobs();
            assert!(
                knobs.iter().all(|knob| knob.check().is_empty()),
                "{}",
                stone.name
            );
            for ends in 0..3usize.pow(knobs.len() as u32) {
                let mut with = BTreeMap::new();
                for (i, knob) in knobs.iter().enumerate() {
                    let rendom_core::Range::Numbers([low, high]) = knob.range else {
                        unreachable!()
                    };
                    let way = ends / 3usize.pow(i as u32) % 3;
                    with.insert(
                        knob.name.to_string(),
                        f64::from([low, 0.5 * (low + high), high][way]),
                    );
                }
                let shape = stone
                    .shape(&with)
                    .unwrap_or_else(|e| panic!("{} {with:?}: {e}", stone.name));
                // a slate loses its lowest corner, and the piece stretches what is left; all others fill the box
                let loses = if stone.name == "slate" { 0.35 } else { 1e-4 };
                for (size, middle) in shape.size().iter().zip(shape.middle()) {
                    assert!(
                        (size - 1.0).abs() < loses && middle.abs() < loses,
                        "{} {with:?}: {:?}",
                        stone.name,
                        shape.size()
                    );
                }
            }
        }
    }

    #[test]
    fn stones_in_a_scene_become_faces() {
        let mut scene = json!({"objects": [{"name": "eaves", "build": {"kind": "pieces", "shapes": [
            {"stone": "corbel", "round": 0.5, "bevel": 0.02}, {"name": "left", "stone": "wedge", "lean": -1}]}}]});
        assert!(unfold_stones(&mut scene).unwrap());
        let shapes = scene["objects"][0]["build"]["shapes"].clone();
        let shapes: Vec<Shape> = serde_json::from_value(shapes).unwrap();
        assert_eq!(
            (shapes[0].name.as_str(), shapes[0].bevel),
            ("corbel", Some(0.02))
        );
        assert_eq!(
            (shapes[1].name.as_str(), shapes[1].faces.len()),
            ("left", 6)
        );
        assert!(!unfold_stones(&mut scene).unwrap());
        for (wrong, code, says) in [
            (
                json!({"stone": "corbell"}),
                "scene.unknown_name",
                "nearest: corbel",
            ),
            (
                json!({"stone": "corbel", "rond": 1}),
                "scene.unknown_name",
                "nearest: round",
            ),
            (
                json!({"stone": "corbel", "round": 3}),
                "knob.outside",
                "allowed is 0 to 1",
            ),
            (json!({"stone": 3}), "shape.stone", "eaves: shape 1"),
        ] {
            scene["objects"][0]["build"]["shapes"] = json!([wrong]);
            let error = unfold_stones(&mut scene).unwrap_err();
            assert_eq!(error.code, code);
            assert!(error.message.contains(says), "{}", error.message);
        }
    }
}
