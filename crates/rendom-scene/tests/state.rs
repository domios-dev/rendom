//! The state at a time, on the shared fixture.

use rendom_core::math::{dot, sub};
use rendom_core::{Error, FilmTime, Name, Strikes, Tick};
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

/// `casts` is written only when it is false, so old scenes keep their identity, and a field cannot have it.
#[test]
fn light_may_pass_by_an_object() {
    let word = |from: &str, casts: bool| {
        let new = format!("{from}, \"casts\": {casts}");
        Scene::read("scene.json", &text("scene.json").replacen(from, &new, 1))
    };
    let box_name = "\"name\": \"still_box\"";
    for casts in [true, false] {
        let scene = word(box_name, casts).unwrap();
        assert_eq!(scene.object("still_box").unwrap().casts, casts);
        let written = serde_json::to_string(&scene).unwrap();
        assert_eq!(written.contains("\"casts\""), !casts);
        assert_eq!(Scene::read("again", &written).unwrap(), scene);
    }
    let field = word("\"name\": \"ball\"", false).unwrap_err();
    assert_eq!((field.code.as_str(), field.place.is_some()), ("scene.casts", true));
}

#[test]
fn keys_whose_strikes_have_changed_places_are_an_error_and_no_value() {
    let read = |tracks: &str, camera: &str| {
        let text = text("scene.json")
            .replace(r#"[{"at": 0, "value": 0, "ease": "hold"}, {"at": "box.hit", "value": 1}]"#, tracks)
            .replace(r#"{"at": "cut", "pos": [0.5"#, &format!(r#"{{"at": {camera}, "pos": [0.5"#));
        Scene::read("scene.json", &text).unwrap()
    };
    let strikes = |a, b| {
        let (_, time) = fixture();
        let mut strikes = time.strikes;
        strikes.0.insert(Name::new("s.a").unwrap(), Tick(a));
        strikes.0.insert(Name::new("s.b").unwrap(), Tick(b));
        strikes
    };
    let keys = r#"[{"at": "s.a", "value": 10}, {"at": "s.b", "value": 20}]"#;
    let good = r#"[{"at": 0, "value": 10}]"#;
    let track = read(keys, "\"cut\"");
    let value = |strikes: &Strikes| state_at(&track, strikes, Tick(75_000)).map(|state| state.values);
    let middle = value(&strikes(50_000, 100_000)).unwrap();
    assert_eq!(middle.values().next(), Some(&15.0));
    // The voice was spoken anew: now s.b comes first, or both at once.
    for (a, b) in [(100_000, 50_000), (60_000, 60_000)] {
        let error = value(&strikes(a, b)).unwrap_err();
        assert_eq!(error.code, "scene.key_order");
        assert!(error.message.contains("window_light"), "{error}");
        let camera = read(good, "\"s.b-3\"");
        let error = state_at(&camera, &strikes(0, 100_000), Tick(0)).unwrap_err();
        assert_eq!(error.code, "scene.key_order");
        assert!(error.message.contains("near"), "{error}");
    }
}

#[test]
fn a_camera_that_passes_its_target_between_two_keys_is_an_error() {
    let (mut scene, time) = fixture();
    // Both keys are good. Half way the camera stands in its target.
    scene.shots[0].camera[0].camera.pos = [0.0, -9.0, 1.2];
    scene.shots[0].camera[1].camera.pos = [0.0, 9.0, 1.2];
    assert_eq!(scene.check(), []);
    let cut = time.strikes.0[&Name::new("cut").unwrap()].0;
    assert!(state_at(&scene, &time.strikes, Tick(0)).is_ok());
    let error = state_at(&scene, &time.strikes, Tick(cut / 2)).unwrap_err();
    assert_eq!(error.code, "scene.bad_camera");
}

#[test]
fn everything_invalid_is_found_in_one_run() {
    let (mut scene, _) = fixture();
    let name = |text: &str| Name::new(text).unwrap();
    let mut dust: rendom_scene::Object = serde_json::from_str(
        r#"{"name": "dust", "class": "dust", "size": [1, 1, 1], "at": [0, 0, 0], "look": "grey_stone",
            "build": {"kind": "points", "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]},
             "rest_radius": {"f32": [-0.1]}}}}"#,
    )
    .unwrap();
    scene.objects.push(dust.clone());
    dust.name = name("smoke");
    if let Build::Points { table, .. } = &mut dust.build {
        *table = std::mem::take(table).with("rest_radius", rendom_core::Column::F32(vec![0.0]));
    }
    scene.objects.push(dust);
    let wall = scene.objects.iter_mut().find(|o| o.name.as_str() == "wall");
    let Build::Pieces { table, .. } = &mut wall.unwrap().build else {
        unreachable!()
    };
    let turns = vec![[1.0, 0.0, 0.0, 1.0]; 4];
    *table = std::mem::take(table).with("rest_turn", rendom_core::Column::Turn(turns));
    scene.objects[0].size = [0.0, 1.0, 1.0];
    scene.objects[1].size = [1.0, -1.0, 1.0];
    scene.objects[2].size = [1.0, 1.0, f32::NAN];
    let ring = |own: &str, member: &str| rendom_scene::Group {
        name: name(own),
        members: vec![name(member)],
        scale: None,
    };
    scene.groups.extend([ring("a", "b"), ring("b", "a"), ring("c", "c")]);
    scene.tracks.values_mut().next().unwrap().keys.clear();
    scene.shots[0].shutter = -0.5;
    scene.shots[1].shutter = 1.5;
    let key = scene.shots[0].camera[0].clone();
    type Change = fn(&mut rendom_core::Camera);
    let changes: [Change; 7] = [
        |camera| camera.pos = camera.target,
        |camera| camera.pos = [camera.target[0], camera.target[1], 9.0],
        |camera| camera.vfov = 0.0,
        |camera| camera.vfov = 180.0,
        |camera| camera.vfov = f32::NAN,
        |camera| camera.focus = 0.0,
        |camera| camera.aperture = -1.0,
    ];
    let cameras = changes.map(|change| {
        let mut key = key.clone();
        change(&mut key.camera);
        key
    });
    scene.shots[0].camera = cameras.to_vec();
    let mut found = std::collections::BTreeMap::new();
    for error in scene.check() {
        assert!(!error.next.is_empty());
        *found.entry(error.code).or_insert(0) += 1;
    }
    let found: Vec<(&str, i32)> = found.iter().map(|(code, n)| (code.as_str(), *n)).collect();
    assert_eq!(
        found,
        [
            ("attribute.no_size", 2),
            ("attribute.no_turn", 1),
            // The solid with the size that is no number, as a table of one piece.
            ("attribute.not_a_number", 1),
            ("scene.bad_camera", 7),
            ("scene.bad_shutter", 2),
            ("scene.bad_size", 3),
            ("scene.group_cycle", 3),
            ("scene.no_keys", 1),
        ]
    );
}

#[test]
fn a_mark_in_front_of_scene_or_table_does_no_harm() {
    let marked = |text: &str| format!("\u{feff}{text}");
    let (scene, _) = fixture();
    assert_eq!(Scene::read("scene.json", &marked(&text("scene.json"))).unwrap(), scene);
    // Lines are counted as before.
    let broken = marked(&text("scene.json").replace("\"class\": \"stage\"", "\"klass\": 1"));
    let place = Scene::read("scene.json", &broken).unwrap_err().place;
    assert_eq!(place.unwrap().line, 4);

    let table = r#"{"schema": "rendom.table/1", "maker": {"script": "a.py", "digest": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        "columns": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}, "full_size": {"vec3": [[1, 1, 1]]}}}"#;
    let mut value: serde_json::Value = serde_json::from_str(&text("scene.json")).unwrap();
    value["objects"][4]["build"] = serde_json::json!({"kind": "pieces", "table": {"file": "wall.json"}});
    let load = |table: String| -> Result<Scene, Error> {
        Scene::load("scene.json", &value.to_string(), |_| Ok(table.clone()))
    };
    assert_eq!(load(marked(table)).unwrap(), load(table.into()).unwrap());
}

#[test]
fn update_state_at_matches_state_at_across_ticks() {
    let (scene, time) = fixture();
    let mut cached = state_at(&scene, &time.strikes, Tick(0)).unwrap();
    for tick in [0, 2_000, 24_000, 48_000, 120_000, 150_499, 150_500, 200_000] {
        let t = Tick(tick);
        rendom_scene::update_state_at(&scene, &time.strikes, t, &mut cached).unwrap();
        let fresh = state_at(&scene, &time.strikes, t).unwrap();
        assert_eq!(cached, fresh, "mismatch at tick {tick}");
    }
}

#[test]
fn a_named_wake_tracks_the_moving_box_and_stops_with_it() {
    let (scene, time) = fixture();
    let mut scene = serde_json::to_value(scene).unwrap();
    scene["objects"][0] = serde_json::json!({
        "name":"climber", "class":"stage",
        "at":[0,0,4], "size":[2,2,2], "build":{
            "kind":"solid",
            "extra":{"start_place":{"vec3":[[0,0,-3]]}, "spin":{"vec3":[[0,0,0]]},
                "lift":{"f32":[0]}, "arrive":{"i32":[0]}},
            "operators":[{"name":"rise", "operator":"arrival", "set":{"land":2,"flight":1,"power":1}}]
        }
    });
    scene["wind"] = serde_json::json!({"sources":[{"kind":"wake", "of":"climber"}]});
    let scene = serde_json::from_value::<Scene>(scene).unwrap();
    let field = rendom_scene::wind_field(&scene, &time.strikes).unwrap().unwrap();
    let sample = |at| field.wake_samples(at).next().unwrap();
    let moving = sample(1.50);
    assert!((moving.position_radius[2] - 1.84).abs() < 0.001);
    assert!(moving.axis_height[2] > 0.99);
    assert!((moving.speeds[0] - 3.0).abs() < 0.01);
    assert!(field.velocity([0.0, 0.0, 1.0], 1.5)[2] > 0.25);
    let at_wall = field.velocity([1.0, 0.0, 1.0], 1.5);
    assert!(at_wall[0] < -0.15 && at_wall[2] > 2.0, "{at_wall:?}");
    assert_eq!(sample(0.5).speeds[0], 0.0);
    assert_eq!(sample(2.5).speeds[0], 0.0);

    let mut with_sills = serde_json::to_value(&scene).unwrap();
    let mut sill = with_sills["objects"][0].clone();
    sill["name"] = "lower_sill".into();
    sill["size"] = serde_json::json!([2.4, 0.5, 0.14]);
    with_sills["objects"].as_array_mut().unwrap().push(sill.clone());
    sill["name"] = "upper_sill".into();
    sill["at"] = serde_json::json!([0.24, 0.6, 7.2]);
    with_sills["objects"].as_array_mut().unwrap().push(sill);
    with_sills["wind"]["sources"][0]["of"] = serde_json::json!(["lower_sill","upper_sill"]);
    let with_sills = serde_json::from_value::<Scene>(with_sills).unwrap();
    let sills = rendom_scene::wind_field(&with_sills, &time.strikes).unwrap().unwrap();
    let wake: Vec<_> = sills.wake_samples(2.05).collect();
    assert_eq!(wake.len(), 2);
    assert!(wake.iter().all(|edge| edge.speeds[3] == 3.0 && edge.speeds[2] > 0.5));
    assert!((wake[1].position_radius[2] - wake[0].position_radius[2] - 3.2).abs() < 1e-5);
    assert!(sills.wake_samples(2.55).all(|edge| edge.speeds[2] < 0.0));

    let mut broken = scene;
    broken.objects.remove(0);
    assert_eq!(rendom_scene::wind_field(&broken, &time.strikes).err().unwrap().code, "wind.wake");
}
