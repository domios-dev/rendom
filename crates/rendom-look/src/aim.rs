//! Lights that name what they light, or what they stand behind, and find place and direction by themselves.
//!
//! `"lights": "tower"` puts a lamp on the camera's side of the thing, `"behind": "tower"` beyond it. `aside` and `above`
//! turn it from there. The camera is that of the first key of the shot: so a light stands still while the camera moves,
//! and finds its place anew when the thing, the camera or the shot is another one in the scene. A performed thing uses its box at this moment.

use crate::kinds::Block;
use rendom_core::math::{Vec3, add, dot, normalize, rotate, scale, sub};
use rendom_core::{Error, Failure, Name};
use rendom_scene::{FrameState, Look, Object, Scene};
use serde::Serialize;
use std::collections::BTreeMap;

/// Lamps stand this many times the thing's own reach away from its middle.
const LAMP: f32 = 2.6;
const SMALL_LAMP: f32 = 1.4;
/// A cone is this much wider than the thing.
const ROOM: f32 = 1.12;

/// The kinds that may name a thing: (kind, may light it, may stand behind it).
const KINDS: [(&str, bool, bool); 5] = [
    ("light.key", true, true),
    ("light.rim", true, true),
    ("light.spot", true, true),
    ("light.small", true, true),
    ("light.moon", false, true),
];

/// The objects behind a name: one, or all of a group and of the groups in it.
fn members<'a>(scene: &'a Scene, name: &Name) -> Vec<&'a Object> {
    let mut found = Vec::new();
    let mut open = vec![name];
    let mut seen: Vec<&Name> = Vec::new();
    while let Some(name) = open.pop() {
        if seen.contains(&name) {
            continue;
        }
        seen.push(name);
        found.extend(scene.objects.iter().filter(|o| o.name == *name));
        for group in scene.groups.iter().filter(|g| g.name == *name) {
            open.extend(&group.members);
        }
    }
    found
}

/// The two ends of the box around a thing.
fn around(scene: &Scene, state: &FrameState, name: &Name) -> Option<[Vec3; 2]> {
    let mut ends: Option<[Vec3; 2]> = None;
    for object in members(scene, name) {
        let corners = if scene.can_perform_base(object) {
            let at = state.object(object.name.as_str())?.space().ok()?;
            if at.size.contains(&0.0) {
                continue;
            }
            at.corners()
        } else {
            let turn = object.turn();
            std::array::from_fn(|corner| {
                let own = [0, 1, 2].map(|i| (((corner >> i) & 1) as f32 - 0.5) * object.size[i]);
                add(object.at, rotate(turn, own))
            })
        };
        for p in corners {
            let [low, high] = ends.get_or_insert([p, p]);
            for i in 0..3 {
                low[i] = low[i].min(p[i]);
                high[i] = high[i].max(p[i]);
            }
        }
    }
    ends
}

/// Turns a way by `aside` degrees to the right of who looks along it, and by `above` degrees up.
fn turned(way: Vec3, aside: f32, above: f32) -> Vec3 {
    let level = (way[0] * way[0] + way[1] * way[1]).sqrt();
    let right = way[0].atan2(way[1]) + aside.to_radians();
    let up = (way[2].atan2(level) + above.to_radians()).clamp(-1.55, 1.55);
    [right.sin() * up.cos(), right.cos() * up.cos(), up.sin()]
}

/// Where a light stands that names a thing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Aimed {
    /// The way to a light far away; for a lamp its place.
    pub from: Vec3,
    /// The middle of the thing.
    pub middle: Vec3,
    /// The cone of a spot in degrees, wide enough for the whole thing.
    pub angle: f32,
    /// What the strength of a small lamp is multiplied with, so that it is meant for the thing.
    pub stronger: f32,
}

/// All lights of a frame that name a thing, with the place they have found; the only way by which box, group and first
/// camera key reach a light. The passes take their lights from here, and so does the identity of a frame.
pub fn aimed(scene: &Scene, state: &FrameState) -> Result<BTreeMap<Name, Aimed>, Error> {
    let names = |look: &Look| look.lights.is_some() || look.behind.is_some();
    let mut all = BTreeMap::new();
    for (name, look) in scene.looks.iter().filter(|l| names(l.1)) {
        let block = crate::kinds::block(name, look, &state.values)?;
        if let Some(aimed) = find(scene, state, look, &block) {
            all.insert(name.clone(), aimed);
        }
    }
    Ok(all)
}

fn find(scene: &Scene, state: &FrameState, look: &Look, block: &Block) -> Option<Aimed> {
    let name = look.behind.as_ref().or(look.lights.as_ref())?;
    let shot = scene.shots.iter().find(|s| s.name == state.shot)?;
    let eye = shot.camera.first()?.camera.pos;
    let [low, high] = around(scene, state, name)?;
    let middle = scale(add(low, high), 0.5);
    let reach = 0.5 * dot(sub(high, low), sub(high, low)).sqrt().max(1e-3);
    let sight = sub(middle, eye);
    if dot(sight, sight) < 1e-9 {
        return None;
    }
    let sight = normalize(sight);
    let own = &block.own;
    let kind = look.kind.as_str();
    let (aside, above) = match kind {
        "light.key" => (own.key.aside, own.key.above),
        "light.rim" => (own.rim.aside, own.rim.above),
        "light.spot" => (own.spot.aside, own.spot.above),
        "light.small" => (own.small.aside, own.small.above),
        _ => (own.moon.aside, own.moon.above),
    };
    // from the thing to the light. Beyond it: on along the camera's sight. Before it: back from there, but level, so
    // that `above` is the height of the lamp however the camera looks
    let way = if look.behind.is_some() {
        turned(sight, aside, above)
    } else {
        turned([-sight[0], -sight[1], 0.0], -aside, above)
    };
    let far = match kind {
        "light.spot" => LAMP * reach,
        _ => SMALL_LAMP * reach,
    };
    let lamp = matches!(kind, "light.spot" | "light.small");
    Some(Aimed {
        from: if lamp {
            add(middle, scale(way, far))
        } else {
            way
        },
        middle,
        angle: (2.0 * (ROOM / LAMP).asin().to_degrees()).min(170.0),
        stronger: far * far,
    })
}

/// Sets place and direction of a light to what [`aimed`] has found.
pub(crate) fn place(kind: &str, aimed: &Aimed, block: &mut Block) {
    let own = &mut block.own;
    match kind {
        "light.key" => own.key.direction = aimed.from,
        "light.rim" => own.rim.direction = aimed.from,
        "light.moon" => own.moon.way = aimed.from,
        "light.spot" => {
            own.spot.place = aimed.from;
            own.spot.target = aimed.middle;
            own.spot.angle = aimed.angle;
        }
        _ => {
            own.small.place = aimed.from;
            own.small.strength *= aimed.stronger;
        }
    }
}

/// The way to the key light at one moment. `None`: the film has none, or it is off.
pub fn key_way(scene: &Scene, state: &FrameState) -> Result<Option<Vec3>, Error> {
    let Some((name, look)) = scene.looks.iter().find(|look| look.1.kind.as_str() == "light.key") else {
        return Ok(None);
    };
    let mut block = crate::kinds::block(name, look, &state.values)?;
    if let Some(aimed) = aimed(scene, state)?.get(name) {
        place("light.key", aimed, &mut block);
    }
    let key = block.own.key;
    Ok((key.strength > 0.0).then(|| normalize(key.direction)))
}

/// Names that are not there, and kinds that name nothing.
pub(crate) fn check(scene: &Scene, name: &Name, look: &Look) -> Vec<Error> {
    let mut errors = Vec::new();
    let kind = KINDS.iter().find(|k| k.0 == look.kind.as_str());
    let words = [
        ("lights", &look.lights, kind.is_some_and(|k| k.1)),
        ("behind", &look.behind, kind.is_some_and(|k| k.2)),
    ];
    for (word, thing, may) in words {
        let Some(thing) = thing else { continue };
        if !may {
            errors.push(Error::new(
                Failure::Refused,
                "look.wrong_form",
                format!("look \"{name}\": a {} has no \"{word}\"", look.kind),
                "\"lights\" goes with light.key, light.rim, light.spot and light.small; \"behind\" also with light.moon",
            ));
        } else if members(scene, thing).is_empty() {
            let objects = scene.objects.iter().map(|o| &o.name);
            let mut known: Vec<&str> = objects
                .chain(scene.groups.iter().map(|g| &g.name))
                .map(|n| n.as_str())
                .collect();
            known.sort_by_key(|k| (crate::kinds::edit_distance(k, thing.as_str()), *k));
            errors.push(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!(
                    "look \"{name}\": \"{word}\" names \"{thing}\", which is no object and no group"
                ),
                format!("nearest names: {}", known[..known.len().min(4)].join(", ")),
            ));
        }
    }
    if look.lights.is_some() && look.behind.is_some() {
        errors.push(Error::new(
            Failure::Refused,
            "look.wrong_form",
            format!("look \"{name}\" has \"lights\" and \"behind\""),
            "keep one of them: a light stands before its thing or behind it",
        ));
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn scene(tower: [f32; 3], camera: [f32; 3]) -> Scene {
        serde_json::from_value(json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "objects": [{"name": "wall", "class": "wall", "size": [4, 4, 10], "at": [tower[0], tower[1], tower[2] + 5.0], "look": "stone"},
                {"name": "roof", "class": "wall", "size": [4, 4, 2], "at": [tower[0], tower[1], tower[2] + 11.0], "look": "stone"}],
            "groups": [{"name": "tower", "members": ["wall", "roof"]}],
            "looks": {"stone": {"kind": "material.plain"}},
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [
                {"at": 0, "pos": camera, "target": [0, 0, 0], "vfov": 30}, {"at": 1, "pos": [50, 50, 50], "target": [0, 0, 0], "vfov": 30}]}]}))
        .unwrap()
    }

    fn found(scene: &Scene, look: serde_json::Value) -> Block {
        let look: Look = serde_json::from_value(look).unwrap();
        let name = Name::new("l").unwrap();
        assert!(check(scene, &name, &look).is_empty());
        let mut block = crate::kinds::block(&name, &look, &Default::default()).unwrap();
        let state = rendom_scene::state_at(scene, &Default::default(), rendom_core::Tick(0)).unwrap();
        let aimed = find(scene, &state, &look, &block).unwrap();
        place(look.kind.as_str(), &aimed, &mut block);
        block
    }

    fn near(a: Vec3, b: Vec3) {
        assert!(
            (0..3).all(|i| (a[i] - b[i]).abs() < 1e-3),
            "{a:?} instead of {b:?}"
        );
    }

    /// Wherever thing and camera stand: the moon behind it lies on the camera's sight, and the lamp points to it.
    #[test]
    fn a_light_finds_its_thing_wherever_it_and_the_camera_are() {
        for (tower, camera) in [
            ([0.0, 0.0, 0.0], [0.0, -40.0, 6.0]),
            ([7.0, 3.0, 2.0], [-20.0, -30.0, 1.0]),
            ([-50.0, 8.0, 0.0], [10.0, 90.0, 30.0]),
        ] {
            let s = scene(tower, camera);
            let middle = [tower[0], tower[1], tower[2] + 6.0];
            let sight = normalize(sub(middle, camera));
            let behind = |kind: &str| found(&s, json!({"kind": kind, "behind": "tower"}));
            near(behind("light.moon").own.moon.way, sight);
            near(
                behind("light.key").own.key.direction,
                turned(sight, 0.0, 0.0),
            );
            let spot = found(&s, json!({"kind": "light.spot", "lights": "tower"}))
                .own
                .spot;
            near(spot.target, middle);
            // it stands on the camera's side, above, and its cone holds the whole thing
            let to = sub(spot.place, middle);
            assert!(dot(to, sight) < 0.0 && to[2] > 0.0, "{to:?}");
            let half = 0.5 * (4.0f32 * 4.0 + 4.0 * 4.0 + 12.0 * 12.0).sqrt();
            let edge = (half / dot(to, to).sqrt()).asin().to_degrees();
            assert!(0.5 * spot.angle >= edge, "{} for {edge}", spot.angle);
        }
    }

    /// What the identity of a frame needs: a moved thing, group member or first camera key gives other lights in every
    /// frame of the shot, and nothing else does.
    #[test]
    fn a_moved_thing_moves_its_light_in_every_frame() {
        let film = |change: &dyn Fn(&mut Scene)| {
            let mut s = scene([3.0, 2.0, 0.0], [0.0, -40.0, 6.0]);
            let look = json!({"kind": "light.moon", "behind": "tower"});
            s.looks.insert(
                Name::new("moon").unwrap(),
                serde_json::from_value(look).unwrap(),
            );
            change(&mut s);
            let at = |tick| {
                rendom_scene::state_at(&s, &Default::default(), rendom_core::Tick(tick)).unwrap()
            };
            [0, 20_000, 47_000].map(|tick| aimed(&s, &at(tick)).unwrap())
        };
        let before = film(&|_| {});
        assert_eq!(before[0].len(), 1);
        assert_eq!(
            before[0], before[2],
            "it stands still while the camera moves"
        );
        let moved: [&dyn Fn(&mut Scene); 4] = [
            &|s| s.objects[1].at[0] += 1.0,
            &|s| s.objects[1].size[2] += 1.0,
            &|s| s.groups[0].members.truncate(1),
            &|s| s.shots[0].camera[0].camera.pos[2] += 1.0,
        ];
        for (i, change) in moved.iter().enumerate() {
            let after = film(change);
            assert!((0..3).all(|k| after[k] != before[k]), "change {i}");
        }
        assert_eq!(film(&|s| s.shots[0].camera[1].camera.pos[0] += 5.0), before);
    }

    #[test]
    fn aside_is_right_and_above_is_up() {
        let s = scene([0.0; 3], [0.0, -40.0, 6.0]);
        let look =
            json!({"kind": "light.moon", "behind": "tower", "values": {"aside": 30, "above": 10}});
        let way = found(&s, look).own.moon.way;
        near(way, [0.4924, 0.8529, 0.1736]);
        // seen from the camera, a lamp aside to the right stands at the right as well
        let look =
            json!({"kind": "light.spot", "lights": "tower", "values": {"aside": 40, "above": 0}});
        let place = found(&s, look).own.spot.place;
        assert!(place[0] > 0.0 && place[1] < 0.0, "{place:?}");
    }

    #[test]
    fn a_wrong_name_is_refused_with_the_right_one() {
        let s = scene([0.0; 3], [0.0, -40.0, 6.0]);
        let name = Name::new("l").unwrap();
        let wrong = |look| check(&s, &name, &serde_json::from_value(look).unwrap());
        let errors = wrong(json!({"kind": "light.moon", "behind": "towr"}));
        assert_eq!(errors[0].code, "scene.unknown_name");
        assert!(errors[0].next.contains("tower"), "{}", errors[0].next);
        assert_eq!(
            wrong(json!({"kind": "light.moon", "lights": "tower"}))[0].code,
            "look.wrong_form"
        );
        assert_eq!(
            wrong(json!({"kind": "material.plain", "behind": "tower"}))[0].code,
            "look.wrong_form"
        );
        assert_eq!(
            wrong(json!({"kind": "light.key", "lights": "wall", "behind": "wall"})).len(),
            1
        );
    }
}
