//! The one word with which a scene says how its light is calculated: `"speed": "auto"` or `"exact"`.
//!
//! `auto` turns on the methods that are quicker and nearer to the truth at once, `exact` turns off all that change the
//! picture. A scene without the word gets what its finish says, and nothing else. This is the only place that reads the
//! word; it asks the scene, never a clock, so a frame is the same on every machine.

use crate::kinds::Sampling;
use crate::look::{finish_values, is_timeless_scene};
use rendom_core::{Name, Strikes};
use rendom_scene::{FrameState, Scene, Speed};
use std::path::Path;

/// What `auto` turns on. The others of [`CHANGING`] make noise stand still or calm mirrors; nobody has judged them yet.
pub const AUTO: [&str; 4] = ["focus", "soften", "calm_water", "half_air"];
/// Every value of the finish that chooses a quicker method and changes the picture. `exact` turns them off.
pub const CHANGING: [&str; 6] = ["focus", "soften", "calm_water", "half_air", "still", "bake"];

fn value<'a>(sampling: &'a mut Sampling, name: &str) -> &'a mut f32 {
    match name {
        "focus" => &mut sampling.focus,
        "soften" => &mut sampling.soften,
        "calm_water" => &mut sampling.calm_water,
        "half_air" => &mut sampling.half_air,
        "still" => &mut sampling.still,
        "bake" => &mut sampling.bake,
        _ => unreachable!("only the names above are asked for"),
    }
}

/// Does the finish of the scene name this value, or does a track move it?
pub(crate) fn named(scene: &Scene, value: &str) -> bool {
    let finish = scene
        .looks
        .iter()
        .filter(|l| l.1.kind.as_str() == "picture.finish");
    finish.into_iter().any(|(name, look)| {
        let track = format!("{name}.{value}");
        look.values.keys().any(|k| k.as_str() == value)
            || scene.tracks.keys().any(|t: &Name| t.as_str() == track)
    })
}

/// Gives the sampling of a scene the word's values. What the scene names itself wins over `auto`, not over `exact`.
pub(crate) fn settle(scene: &Scene, sampling: &mut Sampling) {
    match scene.speed {
        None => {}
        Some(Speed::Auto) => {
            for name in AUTO.iter().filter(|name| !named(scene, name)) {
                // 2: the dots, and the grain in streaks as well
                *value(sampling, name) = if *name == "calm_water" { 2.0 } else { 1.0 };
            }
        }
        Some(Speed::Exact) => CHANGING
            .iter()
            .for_each(|name| *value(sampling, name) = 0.0),
    }
}

/// Values that the finish names and `exact` turns off all the same.
pub fn overruled(scene: &Scene) -> Vec<&'static str> {
    let exact = scene.speed == Some(Speed::Exact);
    CHANGING
        .into_iter()
        .filter(|name| exact && named(scene, name))
        .collect()
}

/// Values of `auto` that do nothing in this film: its last pass counts the things in each pixel, so all pixels must be
/// drawn alike.
pub fn idle(scene: &Scene) -> &'static [&'static str] {
    if scene.film.picture.is_some() {
        &AUTO[..2]
    } else {
        &[]
    }
}

/// If `focus` is off (by a style or by kept light) for this scene and state, returns a human-readable reason.
/// When `assume_auto` is true, also reports what would disable `focus` under `speed auto`.
pub fn focus_off(
    scene: &Scene,
    strikes: &Strikes,
    folder: &Path,
    state: &FrameState,
    assume_auto: bool,
) -> Option<&'static str> {
    let sampling = finish_values(scene, state).ok()?.1;
    let wanted = sampling.focus > 0.0 || (assume_auto && scene.speed != Some(Speed::Exact) && !named(scene, "focus"));
    if !wanted {
        return None;
    }
    if scene.film.picture.is_some() {
        return Some("focus is off: the style of this film (film.picture) needs all pixels drawn alike");
    }
    if sampling.still >= 0.5 && is_timeless_scene(scene, folder) && rendom_scene::camera_rests(scene, strikes, state) {
        return Some("focus is off: light is kept between frames (still is on, the camera rests, and no shader asks for the time)");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn scene(speed: Option<&str>, values: Value, tracks: Value) -> Scene {
        let mut scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1, "objects": [],
            "looks": {"end": {"kind": "picture.finish", "values": values}}, "tracks": tracks, "shots": []});
        if let Some(word) = speed {
            scene["speed"] = json!(word);
        }
        serde_json::from_value(scene).unwrap()
    }

    fn settled(scene: &Scene) -> [f32; 6] {
        let look = &scene.looks[&Name::new("end").unwrap()];
        let block = crate::kinds::block(&Name::new("end").unwrap(), look, &Default::default());
        let mut sampling = block.unwrap().own.finish;
        settle(scene, &mut sampling);
        CHANGING.map(|name| *value(&mut sampling, name))
    }

    #[test]
    fn a_scene_without_the_word_keeps_what_it_says() {
        assert_eq!(settled(&scene(None, json!({}), json!({}))), [0.0; 6]);
        let named = json!({"soften": 0.5, "bake": 1});
        assert_eq!(
            settled(&scene(None, named, json!({}))),
            [0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn auto_fills_in_and_exact_overrules() {
        let own = json!({"focus": 0, "still": 1});
        assert_eq!(
            settled(&scene(Some("auto"), json!({}), json!({}))),
            [1.0, 1.0, 2.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            settled(&scene(Some("auto"), own.clone(), json!({}))),
            [0.0, 1.0, 2.0, 1.0, 1.0, 0.0]
        );
        let track = json!({"end.soften": [{"at": 0, "value": 0.2}]});
        assert_eq!(
            settled(&scene(Some("auto"), json!({}), track))[1],
            0.0,
            "a track gives it, not the word"
        );
        let exact = scene(Some("exact"), own, json!({}));
        assert_eq!(settled(&exact), [0.0; 6]);
        assert_eq!(overruled(&exact), ["focus", "still"]);
        assert!(overruled(&scene(Some("auto"), json!({"focus": 0}), json!({}))).is_empty());
    }

    #[test]
    fn focus_off_names_style_and_kept_light() {
        let strikes = Strikes::default();
        let folder = Path::new(".");
        let make = |extra: Value| -> (Scene, FrameState) {
            let mut v = json!({
                "schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1, "objects": [],
                "looks": {"end": {"kind": "picture.finish", "values": {"focus": 1}}},
                "tracks": {},
                "shots": [{"name": "s", "from": 0, "to": 2, "camera": [
                    {"at": 0, "pos": [0, -5, 1], "target": [0, 0, 1], "vfov": 40}
                ]}]
            });
            for (k, val) in extra.as_object().unwrap() {
                v[k] = val.clone();
            }
            let s: Scene = serde_json::from_value(v).unwrap();
            let st = rendom_scene::state_at(&s, &strikes, rendom_core::Tick(0)).unwrap();
            (s, st)
        };
        // Normal scene with focus=1, still=0: active (None)
        let (s, st) = make(json!({}));
        assert_eq!(focus_off(&s, &strikes, folder, &st, false), None);

        // Style (film.picture): off and says style
        let (s, st) = make(json!({"film": {"picture": "wash"}}));
        let why = focus_off(&s, &strikes, folder, &st, false).expect("style disables focus");
        assert!(why.contains("style") && why.contains("film.picture"), "{why}");

        // Kept light (still=1, resting camera, timeless): off and says kept light / still
        let (s, st) = make(json!({"looks": {"end": {"kind": "picture.finish", "values": {"focus": 1, "still": 1}}}}));
        let why = focus_off(&s, &strikes, folder, &st, false).expect("kept light disables focus");
        assert!(why.contains("kept") && why.contains("still"), "{why}");

        // With film.distance present, timeless is false so focus stays on even when still=1
        let (s, st) = make(json!({
            "film": {"distance": "field.slang"},
            "looks": {"end": {"kind": "picture.finish", "values": {"focus": 1, "still": 1}}}
        }));
        assert_eq!(focus_off(&s, &strikes, folder, &st, false), None);

        // Moving camera disables repeats so focus stays on even when still=1
        let (s, st) = make(json!({
            "looks": {"end": {"kind": "picture.finish", "values": {"focus": 1, "still": 1}}},
            "shots": [{"name": "s", "from": 0, "to": 2, "camera": [
                {"at": 0, "pos": [0, -5, 1], "target": [0, 0, 1], "vfov": 40},
                {"at": 2, "pos": [1, -5, 1], "target": [0, 0, 1], "vfov": 40}
            ]}]
        }));
        assert_eq!(focus_off(&s, &strikes, folder, &st, false), None);

        // Without focus requested (and assume_auto=false): None
        let (s, st) = make(json!({"looks": {"end": {"kind": "picture.finish", "values": {"still": 1}}}}));
        assert_eq!(focus_off(&s, &strikes, folder, &st, false), None);
        assert!(focus_off(&s, &strikes, folder, &st, true).is_some());
    }
}
