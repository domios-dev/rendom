//! The state at a time, on the shared fixture.

use rendom_core::math::{dot, sub};
use rendom_core::{FilmTime, Name, Tick};
use rendom_scene::{Build, FrameState, Scene, Seen, state_at};

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

fn text(file: &str) -> String {
    std::fs::read_to_string(format!("{FOLDER}/{file}")).unwrap()
}

fn fixture() -> (Scene, FilmTime) {
    let scene = Scene::read("scene.json", &text("scene.json")).unwrap();
    (scene, serde_json::from_str(&text("time.json")).unwrap())
}

fn at(tick: i64) -> FrameState {
    let (scene, time) = fixture();
    state_at(&scene, &time.strikes, Tick(tick)).unwrap()
}

#[test]
fn asked_alone_in_order_and_at_random_the_state_is_the_same() {
    let (scene, time) = fixture();
    let ask = |frame| state_at(&scene, &time.strikes, time.rate.frame_to_tick(frame)).unwrap();
    let in_order: Vec<_> = (0..120).map(ask).collect();
    for k in 0..120 {
        let frame = k * 77 % 120;
        assert_eq!(ask(frame), in_order[frame as usize]);
    }
    assert_eq!(at(48_000), in_order[24]);
    assert_ne!(in_order[23], in_order[24]);
}

#[test]
fn the_shift_of_the_lens_moves_with_the_camera() {
    let (mut scene, time) = fixture();
    scene.shots[0].camera[1].camera.shift = [0.0, 0.5];
    let middle = Tick(time.strikes.0[&Name::new("cut").unwrap()].0 / 2);
    let state = state_at(&scene, &time.strikes, middle).unwrap();
    assert_eq!(state.camera.shift, [0.0, 0.25]);
}

#[test]
fn a_mistake_in_a_scene_points_to_the_section_with_the_form() {
    let error = Scene::read("scene.json", "{").unwrap_err();
    let document = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/ARCHITECTURE.md");
    let document = std::fs::read_to_string(document).unwrap();
    let number = error.next.split("section ").nth(1).unwrap();
    let number = number.split(',').next().unwrap();
    let section = document.split(&format!("\n## {number}. ")).nth(1).unwrap();
    let section = section.split("\n## ").next().unwrap();
    assert!(section.contains("```json"), "{}", error.next);
}

#[test]
fn every_named_object_has_a_box() {
    let (scene, _) = fixture();
    let state = at(48_000);
    assert_eq!(state.objects.len(), scene.objects.len());
    for object in &scene.objects {
        let there = state.object(object.name.as_str()).unwrap();
        assert_eq!(there.id, object.id());
        // From the strike on everything is where the scene says.
        let space = there.space().unwrap();
        assert_eq!((space.middle, space.size), (object.at, object.size));
    }
    let flying = at(47_000).object("flying_box").unwrap().space().unwrap();
    assert_ne!(flying.middle, [0.9, 0.6, 1.65]);
    let flying_start = at(0).object("flying_box").unwrap().space();
    let flying_start = flying_start.unwrap().middle;
    let delta = sub(flying_start, [2.5, -1.5, 5.0]);
    assert!(dot(delta, delta).sqrt() < 1e-5, "{flying_start:?}");

    let [low, high] = state.bounds(["wall"]).unwrap().unwrap();
    assert!(dot(sub(low, [-1.2, -1.0, 0.0]), [1.0; 3]).abs() < 1e-6);
    assert!(dot(sub(high, [0.4, -0.6, 0.8]), [1.0; 3]).abs() < 1e-6);
    assert_eq!(state.bounds(["nobody"]), Ok(None));
}

/// The fixture with another motion for the flying box, and an operator "sink" of the film.
fn with_motion(operators: &str) -> Scene {
    let text = text("scene.json").replace(
        "\"field.slang\"}",
        "\"field.slang\", \"operators\": [{\"name\": \"sink\", \"about\": \"down\", \"file\": \"sink.slang\", \
          \"reads\": [{\"name\": \"place\", \"kind\": \"vec3\"}], \"writes\": [{\"name\": \"place\", \"kind\": \"vec3\"}], \
          \"parameters\": {}}]}",
    );
    let start = text.find("\"operators\": [{\"name\": \"fly\"").unwrap();
    let end = start + text[start..].find("}}]").unwrap() + 3;
    let own = format!("\"operators\": [{operators}]");
    Scene::read("scene.json", &[&text[..start], &own, &text[end..]].concat()).unwrap()
}

#[test]
fn a_solid_that_the_film_moves_is_answered_and_only_its_place_is_unknown() {
    let (_, time) = fixture();
    let scene = with_motion(
        r#"{"name": "down", "operator": "sink"},
           {"name": "still", "operator": "stop", "inputs": ["down"], "set": {"at": "box.hit"}}"#,
    );
    let at = |tick| state_at(&scene, &time.strikes, Tick(tick)).unwrap();
    let before = at(47_999);
    let unknown = before.object("flying_box").unwrap().space().unwrap_err();
    assert_eq!(unknown.code, "operator.no_cpu_version");
    for word in ["flying_box", "sink", "known only on the card"] {
        assert!(unknown.message.contains(word), "{unknown}");
    }
    assert!(before.object("still_box").unwrap().space().is_ok());
    assert!(before.bounds(["still_box"]).unwrap().is_some());
    assert_eq!(before.bounds(["still_box", "flying_box"]), Err(unknown));
    // From the stop on the processor knows it, too.
    let box_ = scene.object("flying_box").unwrap();
    let space = at(48_000).object("flying_box").unwrap().space().unwrap();
    assert_eq!((space.middle, space.turn), (box_.at, box_.turn()));
    assert_eq!(space.size, box_.size);
}

#[test]
fn what_has_no_height_yet_is_not_there() {
    let (_, time) = fixture();
    let scene = with_motion(
        r#"{"name": "in", "operator": "grow", "set": {"land": "box.hit", "flight": 0.5, "power": 1, "axis": "z"}}"#,
    );
    let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
    let size = state.object("flying_box").unwrap().space().unwrap().size;
    assert_eq!(size, [0.8, 0.6, 0.0]);
    assert_eq!(state.bounds(["flying_box"]), Ok(None));
}

#[test]
fn camera_tracks_and_cuts() {
    assert_eq!(at(75_250).camera.pos, [0.25, -8.75, 2.2]);
    let light = |tick| *at(tick).values.values().next().unwrap();
    assert_eq!((light(47_999), light(48_000)), (0.0, 1.0));
    let (before, after) = (at(150_499), at(150_500));
    assert_eq!((before.shot.as_str(), after.shot.as_str()), ("near", "far"));
    assert_eq!(
        (before.shot_end, after.camera.pos),
        (Tick(150_500), [5.0, -14.0, 4.0])
    );
    let (scene, time) = fixture();
    let outside = state_at(&scene, &time.strikes, Tick(240_000)).unwrap_err();
    assert_eq!(outside.code, "clock.outside");
}

#[test]
fn a_solid_is_one_piece_and_a_wall_is_many() {
    let (scene, _) = fixture();
    let rows = |name: &str| {
        scene
            .object(name)
            .unwrap()
            .pieces()
            .map(|(table, _)| table.rows())
    };
    assert_eq!(
        (rows("still_box"), rows("wall"), rows("ball")),
        (Some(1), Some(4), None)
    );
    assert_eq!(scene.object("floor").unwrap().build, Build::Plane);
    // The fixture's shader names the ball by its number.
    let ball = format!("BALL = {:#010x}u", scene.object("ball").unwrap().id().0);
    assert!(text("field.slang").contains(&ball), "{ball}");
}

#[test]
fn size_class_and_scale_are_carried_and_not_judged() {
    let wrong = text("scene.json").replace(
        "\"class\": \"wall\", \"size\": [1.6, 0.4, 0.8]",
        "\"class\": \"person\", \"size_reason\": \"test\", \"size\": [1.6, 0.4, 800]",
    );
    let scene = Scene::read("scene.json", &wrong).unwrap();
    let wall = scene.object("wall").unwrap();
    assert_eq!(
        (wall.class.as_str(), wall.size_reason.as_deref()),
        ("person", Some("test"))
    );
    assert_eq!((wall.size[2], scene.groups[0].scale), (800.0, Some(1.0)));
}

#[test]
fn mistakes_are_named_with_their_line_and_all_at_once() {
    let broken = text("scene.json").replace("\"look\": \"dark_floor\"", "\"lok\": \"dark_floor\"");
    let error = Scene::read("scene.json", &broken).unwrap_err();
    assert_eq!(
        (error.code.as_str(), error.place.unwrap().line),
        ("scene.unknown_key", 4)
    );

    let several = text("scene.json")
        .replace("\"name\": \"ball\"", "\"name\": \"floor\"")
        .replace("\"look\": \"dark_floor\"", "\"look\": \"gold\"")
        .replace("\"operator\": \"arrival\"", "\"operator\": \"swirl\"")
        .replace("\"distance\": \"field.slang\"", "");
    let error = Scene::read("scene.json", &several).unwrap_err();
    let mut codes = vec![error.code];
    codes.extend(error.more.into_iter().map(|e| e.code));
    assert_eq!(
        codes,
        [
            "scene.duplicate_name",
            "scene.unknown_name",
            "scene.no_field",
            "operator.unknown",
            "operator.unknown"
        ]
    );
}

#[test]
fn a_scene_survives_being_written() {
    let (scene, _) = fixture();
    let again = Scene::read("again", &serde_json::to_string(&scene).unwrap()).unwrap();
    assert_eq!(again, scene);
}

#[test]
fn the_example_of_the_document_is_an_object() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/ARCHITECTURE.md");
    let document = std::fs::read_to_string(path).unwrap();
    let example = document
        .split("```json")
        .nth(1)
        .unwrap()
        .split("```")
        .next()
        .unwrap();
    let (mut scene, _) = fixture();
    let look = scene.looks.values().next().unwrap().clone();
    scene.looks.insert(Name::new("slate_wall").unwrap(), look);
    scene.objects.push(serde_json::from_str(example).unwrap());
    assert_eq!(scene.check(), []);
}

#[test]
fn a_path_means_the_same_file_on_every_system() {
    let good = text("scene.json");
    let operator = r#""field.slang", "operators": [{"name": "sink", "about": "down", "file": "a\\b.slang",
        "reads": [], "writes": [{"name": "place", "kind": "vec3"}], "parameters": {}}]}"#;
    let wrong = good
        .replace("\"field.slang\"}", operator)
        .replace(
            "\"distance\": \"field.slang\"",
            "\"distance\": \"C:/film/field.slang\"",
        )
        .replace("\"grey_stone.slang\"", "\"../grey_stone.slang\"");
    let error = Scene::read("scene.json", &wrong).unwrap_err();
    let all: Vec<_> = std::iter::once(&error).chain(&error.more).collect();
    assert_eq!(all.len(), 3, "{all:?}");
    assert!(
        all.iter()
            .all(|e| e.code == "scene.path" && e.place.is_some())
    );

    // Windows would open these files, other systems would not.
    let folder = std::env::temp_dir().join(format!("rendom-spelling-{}", std::process::id()));
    std::fs::create_dir_all(folder.join("shaders")).unwrap();
    std::fs::write(folder.join("shaders/field.slang"), "").unwrap();
    let load = |path: &str| {
        let text = good.replace("\"field.slang\"", &format!("\"{path}\""));
        std::fs::write(folder.join("scene.json"), text).unwrap();
        Scene::load_file(folder.join("scene.json"))
    };
    let right = load("shaders/field.slang").map(|_| ());
    let other = load("Shaders/Field.slang").unwrap_err();
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(right, Ok(()));
    assert_eq!((other.code.as_str(), other.more.len()), ("scene.path", 0));
    assert!(other.next.contains("shaders/field.slang"), "{}", other.next);
}

#[test]
fn an_object_may_be_for_the_camera_or_for_mirrors_only() {
    let word = |from: &str, seen: &str| {
        let changed =
            text("scene.json").replacen(from, &format!("{from}, \"seen\": \"{seen}\""), 1);
        Scene::read("scene.json", &changed)
    };
    let box_name = "\"name\": \"still_box\"";
    for (seen, meant) in [
        ("direct", Seen::Direct),
        ("mirror", Seen::Mirror),
        ("both", Seen::Both),
    ] {
        let scene = word(box_name, seen).unwrap();
        assert_eq!(scene.object("still_box").unwrap().seen, meant);
        let written = serde_json::to_string(&scene).unwrap();
        // the usual case is not written, so old scenes keep their identity
        assert_eq!(written.contains("\"seen\""), meant != Seen::Both);
        assert_eq!(Scene::read("again", &written).unwrap(), scene);
    }
    let field = word("\"name\": \"ball\"", "mirror").unwrap_err();
    assert_eq!(
        (field.code.as_str(), field.place.is_some()),
        ("scene.seen", true)
    );
    assert!(word("\"name\": \"ball\"", "both").is_ok());
    assert_eq!(
        word(box_name, "never").unwrap_err().code,
        "scene.invalid_value"
    );
}
