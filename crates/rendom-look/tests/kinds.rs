//! The kinds of looks and their values. No card.

use rendom_look::{KINDS, Look, table};
use rendom_scene::Scene;
use serde_json::{Value, json};

/// A scene with one plane made of `stone`, and these looks and tracks.
fn check(looks: Value, tracks: Value) -> Vec<(String, String)> {
    let mut all = json!({"stone": {"kind": "material.slate"}});
    all.as_object_mut()
        .unwrap()
        .extend(looks.as_object().unwrap().clone());
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
        "objects": [{"name": "o", "class": "wall", "size": [1, 1, 1], "at": [0, 0, 0], "look": "stone", "build": {"kind": "plane"}}],
        "looks": all, "tracks": tracks, "shots": []});
    let scene: Scene = serde_json::from_value(scene).unwrap();
    let errors = Look::check(&scene);
    errors
        .into_iter()
        .map(|e| (e.code, format!("{} | {}", e.message, e.next)))
        .collect()
}

fn one(looks: Value, tracks: Value, code: &str, words: &[&str]) {
    let errors = check(looks, tracks);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].0, code);
    for word in words {
        assert!(
            errors[0].1.contains(word),
            "{word} is not in: {}",
            errors[0].1
        );
    }
}

#[test]
fn every_kind_is_good_with_no_values() {
    for kind in KINDS.map(|k| k.name) {
        let film = kind == "material.film";
        let look = if film {
            json!({"kind": kind, "surface": "a.slang"})
        } else if kind == "material.screen" {
            json!({"kind": kind, "picture": {"source": "a.png"}})
        } else {
            json!({"kind": kind})
        };
        assert_eq!(check(json!({"it": look}), json!({})), [], "{kind}");
    }
}

#[test]
fn mistakes_are_refused_by_name() {
    let look = |kind: &str, values: Value| json!({"it": {"kind": kind, "values": values}});
    let none = json!({});
    one(
        look("light.kye", json!({})),
        none.clone(),
        "look.unknown_kind",
        &["it", "light.kye", "light.key"],
    );
    one(
        look("light.key", json!({"strenght": [1]})),
        none.clone(),
        "look.unknown_value",
        &["it", "strenght", "strength"],
    );
    // a value of another kind is as unknown as a wrong word
    one(
        look("light.key", json!({"dense": [1]})),
        none.clone(),
        "look.unknown_value",
        &["dense"],
    );
    one(
        look("light.key", json!({"strength": [1, 2]})),
        none.clone(),
        "look.wrong_form",
        &["2 numbers"],
    );
    one(
        look("light.key", json!({"strength": [-1]})),
        none.clone(),
        "look.outside_range",
        &["-1"],
    );
    one(
        look("air.fog", json!({"height": [0]})),
        none.clone(),
        "look.outside_range",
        &["0.01"],
    );
    one(
        json!({"a": {"kind": "light.key"}, "b": {"kind": "light.key"}}),
        none.clone(),
        "look.twice",
        &["a", "b"],
    );
    one(
        json!({"it": {"kind": "material.film"}}),
        none.clone(),
        "look.surface",
        &["it"],
    );
    one(
        json!({"it": {"kind": "material.slate", "surface": "x.slang"}}),
        none.clone(),
        "look.surface",
        &["it"],
    );
    one(
        json!({"stone": {"kind": "air.fog"}}),
        none,
        "look.no_material",
        &["o", "stone"],
    );
}

#[test]
fn all_mistakes_are_named_at_once() {
    let looks = json!({"a": {"kind": "light.key", "values": {"x": [1], "size": [-4]}}, "b": {"kind": "nothing"}});
    let scene = check(looks, json!({}));
    // the first carries the second of the same look
    assert_eq!(scene.len(), 2, "{scene:?}");
}

#[test]
fn tracks_move_values_and_are_checked() {
    let fog = json!({"mist": {"kind": "air.fog"}});
    let track = |name: &str, value: f32| json!({name: [{"at": 0, "value": 0.5}, {"at": 1, "value": value}]});
    assert_eq!(check(fog.clone(), track("mist.dense", 0.2)), []);
    // a track of the film's own shaders is nobody's business here
    assert_eq!(check(fog.clone(), track("window_light", 0.2)), []);
    one(
        fog.clone(),
        track("mist.dens", 0.2),
        "look.unknown_value",
        &["mist", "dens", "dense"],
    );
    one(
        fog.clone(),
        track("mist.dense", -0.2),
        "look.outside_range",
        &["mist", "-0.2"],
    );
    one(
        fog,
        track("mist.colour", 0.2),
        "look.wrong_form",
        &["colour"],
    );
}

#[test]
fn the_table_shows_every_value_of_every_kind() {
    let text = table();
    for kind in KINDS {
        let part = text.split(&format!("## `{}`", kind.name)).nth(1).unwrap();
        let part = part.split("\n## ").next().unwrap();
        // the values to turn first are there, at most seven, and stand at the top
        assert!(kind.first.len() <= 7);
        let bold: Vec<&str> = part
            .split("| **`")
            .skip(1)
            .map(|l| l.split('`').next().unwrap())
            .collect();
        assert_eq!(bold, kind.first, "{}", kind.name);
    }
    for value in [
        "`draw_wide`",
        "`patch_size`",
        "`cast`",
        "`dots`",
        "`bloom_wide`",
        "`hew_size`",
        "`ripple_height`",
    ] {
        assert!(text.contains(value), "{value}");
    }
}

/// This crate never traces: no file of it names the field or a ray structure.
#[test]
fn looks_never_trace() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let words = [
        "film_distance",
        "film_field",
        "RayQuery",
        "RaytracingAccelerationStructure",
        "accel",
        "rendom_geometry",
        "rendom-geometry",
    ];
    for part in ["src", "slang", "slang/styles"] {
        for file in std::fs::read_dir(folder.join(part)).unwrap() {
            let path = file.unwrap().path();
            if path.is_dir() {
                assert!(
                    path.ends_with("slang/styles"),
                    "{} is not looked at",
                    path.display()
                );
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for word in words {
                assert!(!text.contains(word), "{} names {word}", path.display());
            }
        }
    }
}
