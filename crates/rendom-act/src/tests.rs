use super::order::Order;
use rendom_core::{FilmTime, Name, Tick};
use rendom_scene::{Draft, Scene, SceneId, act_strikes};
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn authored() -> Value {
    let mut scene: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
    scene["objects"] = json!([
        {"name":"box","class":"block","size":[0.4,0.4,0.4],"at":[0,0,0.2],"look":"dark_floor"},
        {"name":"lamp","class":"block","size":[0.2,0.2,0.4],"at":[3,0,0.2],"look":"dark_floor"},
        {"name":"stone","class":"block","size":[0.5,0.5,0.4],"at":[1.5,0,0.2],"look":"dark_floor"}
    ]);
    scene.as_object_mut().unwrap().remove("groups");
    scene["acts"] = json!([
        {"name":"to_lamp","who":"box","do":"walk_to","from":0,"to":"lamp",
            "by":[[1,0.7,0.2],[1.9,0.7,0.2]],"stop":0.9}
    ]);
    scene["shots"][0]["camera"][1]["at"] = json!("to_lamp.ends");
    scene["tracks"]["window_light"][1]["at"] = json!("to_lamp.ends");
    scene
}

pub(crate) fn draft(value: &Value) -> Draft {
    let time: FilmTime =
        serde_json::from_str(include_str!("../../../tests/fixtures/first/time.json")).unwrap();
    draft_with_clock(value, time)
}

fn draft_with_clock(value: &Value, time: FilmTime) -> Draft {
    let text = serde_json::to_string_pretty(value).unwrap();
    let scene = Scene::read("scene.json", &text).unwrap();
    Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new("."))
        .unwrap()
        .with_source("scene.json".into(), &text)
}

#[test]
fn camera_and_track_wait_for_the_walk_and_a_destination_can_use_its_start() {
    let mut value = authored();
    let scene = draft(&value);
    let mut strikes = scene.time().strikes.clone();
    let mut order = Order::new(&scene).unwrap();
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name.as_str(), "to_lamp");
    let [starts, ends] = act_strikes(&act.name);
    strikes.0.extend([(starts, Tick(0)), (ends, Tick(96_000))]);
    assert!(order.next(&scene, &strikes).unwrap().is_none());

    value["objects"][1]["keys"] = json!([{"at":"to_lamp.starts","pos":[4,0,0.2]}]);
    let scene = perform_scene(&value).unwrap();
    assert!(scene.performance_notes().held.is_empty());
}

#[test]
fn two_walkers_can_plan_past_doors_that_wait_for_either_walker() {
    let mut raw = authored();
    for (name, y, strike) in [
        ("arrival_door", 10.0, "to_lamp.ends"),
        ("other_arrival_door", 11.0, "z_walk.ends"),
        ("start_door", 12.0, "to_lamp.starts"),
        ("other_start_door", 13.0, "z_walk.starts"),
    ] {
        raw["objects"].as_array_mut().unwrap().push(json!({
            "name":name,"class":"block","size":[0.2,0.2,0.5],"at":[1, y, 0.25],"look":"dark_floor",
            "keys":[{"at":strike,"pos":[2, y, 0.25]}]
        }));
    }
    raw["objects"].as_array_mut().unwrap().push(json!({
        "name":"other","class":"block","size":[0.4,0.4,0.4],"at":[0,-5,0.2],"look":"dark_floor"
    }));
    raw["acts"].as_array_mut().unwrap().push(Value::Null);
    for from in [json!(0), json!(0.5), json!("to_lamp.ends")] {
        raw["acts"][1] = json!({
            "name":"z_walk","who":"other","do":"walk_to","from":from,"to":[2,-5,0.2]
        });
        let a = perform_scene(&raw).unwrap();
        let held = &a.performance_notes().held;
        for name in ["arrival_door", "other_arrival_door", "other_start_door"] {
            assert!(held.iter().any(|item| item.as_str() == name), "{name}");
        }
        assert!(!held.iter().any(|item| item.as_str() == "start_door"));
        raw["acts"].as_array_mut().unwrap().reverse();
        let b = perform_scene(&raw).unwrap();
        assert_eq!(shot_bytes(&a), shot_bytes(&b));
        raw["acts"].as_array_mut().unwrap().reverse();
    }
}

#[test]
fn an_unresolved_goal_requires_an_exact_or_held_previous_key() {
    for field in ["to", "by"] {
        let mut raw = authored();
        raw["acts"][0]["from"] = json!(0.4);
        if field == "by" {
            raw["acts"][0]["by"] = json!([[1, 0.7, 0.2], [1.9, 0.7, 0.2], "lamp"]);
            raw["acts"][0]["to"] = json!([4, 1, 0.2]);
            raw["objects"][1]["hidden"] = json!(true);
        }
        raw["objects"][1]["keys"] = json!([
            {"at":0,"pos":[3,0,0.2]},
            {"at":"to_lamp.ends","pos":[3,2,0.2]}
        ]);
        let error = perform_scene(&raw).unwrap_err();
        assert_eq!(error.code, "act.circle");
        assert!(error.message.contains("lamp"));
        raw["objects"][1]["keys"][0]["ease"] = json!("hold");
        perform_scene(&raw).unwrap();
        raw["objects"][1]["keys"][0]["ease"] = json!("line");
        raw["objects"][1]["keys"][0]["at"] = json!(0.4);
        perform_scene(&raw).unwrap();
    }
}

#[test]
fn stand_and_walk_at_the_same_tick_refuse_before_planning_the_path() {
    let mut raw = authored();
    raw["acts"][0]["pace"] = json!(0);
    raw["acts"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"stance","who":"box","do":"stand","from":0}));
    for _ in 0..2 {
        let error = perform_scene(&raw).unwrap_err();
        assert_eq!(error.code, "perform.two_writers");
        assert!(error.message.contains("stance"));
        raw["acts"].as_array_mut().unwrap().reverse();
    }
}

#[test]
#[ignore = "release CPU planning measurement"]
fn planning_four_hundred_walks() {
    let mut raw = authored();
    raw["shots"][0]["camera"][1]["at"] = json!(4);
    raw["tracks"]["window_light"][1]["at"] = json!(4);
    raw["acts"] = json!(
        (0..400)
            .map(|row| json!({
                "name":format!("walk_{row:04}"), "who":format!("body_{row:04}"),
                "do":"walk_to", "from":(row % 12) as f32 * 0.25, "to":[1,row*3,0.2]
            }))
            .collect::<Vec<_>>()
    );
    for count in [400, 1000] {
        raw["objects"] = json!(
            (0..count)
                .map(|row| json!({
                    "name":format!("body_{row:04}"),"class":"block","size":[0.4,0.4,0.4],
                    "at":[0,row*3,0.2],"look":"dark_floor"
                }))
                .collect::<Vec<_>>()
        );
        let draft = draft(&raw);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let start = std::time::Instant::now();
        let play = crate::Play::new(draft, &solid).unwrap();
        let elapsed = start.elapsed();
        assert_eq!(play.actions.len(), 400);
        eprintln!("400 walks among {count} bodies, planning: {elapsed:?}");
    }
}

#[test]
fn an_act_can_wait_for_a_key_that_waits_for_another_act() {
    let mut value = authored();
    value["objects"][1]["keys"] = json!([{"at":"move_stone.ends","pos":[4,0,0.2]}]);
    value["acts"].as_array_mut().unwrap().push(json!({
        "name":"move_stone","who":"stone","from":0,"do":"stand"
    }));
    let scene = draft(&value);
    let mut strikes = scene.time().strikes.clone();
    let mut order = Order::new(&scene).unwrap();
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name, Name::new("move_stone").unwrap());
    strikes
        .0
        .extend(act_strikes(&act.name).map(|name| (name, Tick(0))));
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name.as_str(), "to_lamp");
}

#[test]
fn a_rigid_walk_passes_the_stone_and_keeps_a_nine_decimetre_gap() {
    use rendom_core::math::sub;
    let mut value = authored();
    let mut prior = Tick(0);
    for lamp_x in [3.0, 3.5] {
        value["objects"][1]["at"][0] = json!(lamp_x);
        let draft = draft(&value);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let snapshot = crate::perform(draft, &solid).unwrap();
        let end = snapshot.strike("to_lamp.ends").unwrap();
        assert!(end > prior);
        assert_eq!(snapshot.events("to_lamp.ends").unwrap()[0].tick, end);
        prior = end;
        let film = snapshot.film();
        let state = film.state_at(end).unwrap();
        let place = state.object("box").unwrap().space().unwrap().middle;
        let lamp = state.object("lamp").unwrap().space().unwrap().middle;
        assert!((crate::walk::length(sub(place, lamp)) - 0.9).abs() < 0.02);
        assert_eq!(state.values[&Name::new("window_light").unwrap()], 1.0);
        let camera_end = film.scene.shots[0].camera[1]
            .at
            .resolve(&film.time.strikes)
            .unwrap();
        assert_eq!(camera_end, end);
        solid.at(film, &state).unwrap();
    }
}

#[test]
fn an_answer_is_not_rewritten_and_a_second_base_writer_is_refused() {
    let source = |line| rendom_core::Place {
        file: "script.luau".into(),
        line,
    };
    let value = authored();
    let draft = draft(&value);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let mut play = crate::Play::new(draft, &solid).unwrap();
    let who = Name::new("lamp").unwrap();
    play.place_of_at(&who, Tick(48_000), &source(2)).unwrap();
    let new_act = |who: &str| {
        serde_json::from_value(json!({
            "name":"jump","who":who,"from":0.5,"do":"stand","at":[5,0,0.2]
        }))
        .unwrap()
    };
    let fault = play.act(new_act("lamp"), &source(5)).unwrap_err();
    assert_eq!(fault.code, "perform.too_late");
    assert_eq!(fault.place.unwrap().line, 5);
    assert_eq!(fault.more[0].place.as_ref().unwrap().line, 2);
    let fault = play.act(new_act("box"), &source(7)).unwrap_err();
    assert_eq!(fault.code, "perform.two_writers");
    assert_eq!(fault.more[0].place.as_ref().unwrap().line, 7);
    assert_eq!(
        play.place_of(&who, Tick(48_000)).unwrap().middle,
        [3.0, 0.0, 0.2]
    );
}

#[test]
fn shot_files_survive_later_edits_and_frozen_files_are_checked() {
    let home = tempfile::tempdir().unwrap();
    let mut value = authored();
    value["acts"].as_array_mut().unwrap().push(json!({
        "name":"rests","who":"box","do":"stand","from":4,"at":[2,0.8,0.2]
    }));
    let perform_at = |value: &Value| {
        let draft = draft(value);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        crate::perform_cached(draft, &solid, home.path()).unwrap()
    };
    let (a, report) = perform_at(&value);
    assert_eq!((report.performed, report.reused), (2, 0));
    value["acts"][1]["at"][0] = json!(2.5);
    let (b, report) = perform_at(&value);
    assert_eq!((report.performed, report.reused), (1, 1));
    let near = Name::new("near").unwrap();
    assert_eq!(
        a.film().rows.unwrap().shots[&near].history_digest(),
        b.film().rows.unwrap().shots[&near].history_digest()
    );
    let pose = |snapshot: &rendom_scene::Snapshot| {
        let film = snapshot.film();
        film.pose_at(film.scene.object("box").unwrap(), Tick(200_000))
            .unwrap()
    };
    assert_ne!(pose(&a), pose(&b));
    let frozen = home.path().join("frozen");
    assert_eq!(
        crate::open_frozen(draft(&value), &frozen).unwrap_err().code,
        "perform.no_snapshot"
    );
    let source = draft(&value);
    let files = crate::freeze(&b, source.time(), &frozen).unwrap();
    assert_eq!(
        pose(&crate::open_frozen(source.clone(), &frozen).unwrap()),
        pose(&b)
    );
    value["acts"][1]["at"][0] = json!(2.6);
    assert_eq!(
        crate::open_frozen(draft(&value), &frozen).unwrap_err().code,
        "perform.wrong_snapshot"
    );
    let file = &files[0];
    let mut bytes = std::fs::read(file).unwrap();
    std::fs::write(file, &bytes[..bytes.len() - 3]).unwrap();
    assert_eq!(
        crate::open_frozen(source.clone(), &frozen)
            .unwrap_err()
            .code,
        "perform.wrong_snapshot"
    );
    bytes[10] ^= 1;
    std::fs::write(file, bytes).unwrap();
    assert_eq!(
        crate::open_frozen(source, &frozen).unwrap_err().code,
        "perform.wrong_snapshot"
    );

    let kept = home.path().join("kept");
    let source = draft(&authored());
    crate::freeze(&a, source.time(), &kept).unwrap();
    let newer = draft(&value);
    let solid = rendom_solid::Solid::prepare_draft(&newer).unwrap();
    assert_eq!(
        crate::perform_cached(newer, &solid, home.path())
            .unwrap_err()
            .code,
        "perform.kept_stale"
    );
}

#[test]
fn a_large_film_is_refused_before_sampling_its_channels() {
    let mut value = authored();
    value["shots"].as_array_mut().unwrap().truncate(1);
    value["shots"][0]["to"] = json!(44_000);
    let mut time = draft(&authored()).time().clone();
    time.end = Tick::from_seconds(44_000.0);
    let bodies: Vec<_> = (0..3)
        .map(|index| {
            json!({"name":format!("box_{index}"),"class":"block","size":[0.4,0.4,0.4],
            "look":"dark_floor","at":[0,index as f32 * 2.0,0.2]})
        })
        .collect();
    let acts: Vec<_> = (0..3).map(|index| {
        json!({"name":format!("stay_{index}"),"who":format!("box_{index}"),"from":0,"do":"stand"})
    }).collect();
    value["objects"] = json!(bodies);
    value["acts"] = json!(acts);
    value["tracks"] = json!({});
    value["shots"][0]["camera"][1]["at"] = json!(44_000);
    let draft = draft_with_clock(&value, time);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let play = crate::Play::new(draft, &solid).unwrap();
    assert_eq!(play.finish().unwrap_err().code, "perform.too_large");
}

#[test]
#[ignore = "CPU performance measurement; run explicitly in an optimized build"]
fn one_minute_ten_bodies_twenty_channels() {
    let mut value = authored();
    let time = FilmTime {
        end: Tick(60 * 48_000),
        ..draft(&authored()).time().clone()
    };
    value["shots"].as_array_mut().unwrap().truncate(1);
    value["shots"][0]["to"] = json!(60);
    value["shots"][0]["camera"][1]["at"] = json!(60);
    value["tracks"] = json!({});
    let mut bodies = Vec::new();
    let mut acts = Vec::new();
    for index in 0..10 {
        let actor = format!("box_{index}");
        let y = index as f32 * 2.0;
        bodies.push(json!({"name":actor,"class":"block","size":[0.4,0.4,0.4],
            "look":"dark_floor","at":[0,y,0.2]}));
        acts.push(
            json!({"name":format!("glide_{index}"),"who":actor,"from":0,"do":"walk_to",
            "to":[65,y,0.2]}),
        );
    }
    value["objects"] = json!(bodies);
    value["acts"] = json!(acts);
    let draft = draft_with_clock(&value, time);
    let start = std::time::Instant::now();
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let mut play = crate::Play::new(draft, &solid).unwrap();
    let planned = start.elapsed();
    for channel in 0..20 {
        play.channel(
            Name::new(&format!("light_{channel}.strength")).unwrap(),
            false,
            |tick| Ok(tick.seconds() as f32 * channel as f32),
        )
        .unwrap();
    }
    let sampled = start.elapsed();
    let film = play.finish().unwrap();
    let finished = start.elapsed();
    println!(
        "planning {planned:?}; channels {:?}; body rows and finish {:?}; total {finished:?}",
        sampled - planned,
        finished - sampled
    );
    assert_eq!(film.film().rows.unwrap().shots.len(), 1);
}

#[test]
fn a_base_act_and_gaze_can_share_a_tick() {
    let mut value = authored();
    value["objects"][0]["hidden"] = json!(true);
    value["objects"][0]["build"] = json!({
        "kind":"mesh","file":"actor.glb","digest":rendom_core::Digest::of(b"hidden fixture"),
        "ik":[{"name":"gaze","kind":"look_at","bone":"head","target":[0,0,1]}]
    });
    value["acts"] = json!([
        {"name":"look","who":"box","do":"look_at","from":0.5,"lasts":2,"at":[1,2,3]},
        {"name":"stand","who":"box","do":"stand","from":1,"at":[0.5,0,0.2]}
    ]);
    value["shots"][0]["camera"][1]["at"] = json!(2.5);
    value["tracks"]["window_light"][1]["at"] = json!(2.5);
    let draft = draft(&value);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let object = film.scene.object("box").unwrap();
    let pose = film.pose_at(object, Tick(48_000)).unwrap();
    assert_eq!(pose.base.unwrap().place, [0.5, 0.0, 0.2]);
    assert_eq!(pose.goals[0].weight, 1.0);
}

fn three_orders(mut go: impl FnMut([usize; 3])) {
    for indices in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        go(indices);
    }
}

fn with_order(value: &Value, acts: &[Value; 3], order: [usize; 3]) -> Value {
    let mut scene = value.clone();
    scene["acts"] = json!(order.map(|index| &acts[index]));
    scene
}

fn perform_scene(value: &Value) -> Result<rendom_scene::Snapshot, rendom_core::Error> {
    let draft = draft(value);
    let solid = rendom_solid::Solid::prepare_draft(&draft)?;
    crate::perform(draft, &solid)
}

fn shot_bytes(snapshot: &rendom_scene::Snapshot) -> Vec<u8> {
    let film = snapshot.film();
    let rows = film.rows.unwrap();
    let shots: std::collections::BTreeMap<_, _> = rows
        .shots
        .iter()
        .map(|(name, shot)| (name, shot.as_ref()))
        .collect();
    serde_json::to_vec(&(
        snapshot.id(),
        &film.time.strikes,
        shots,
        snapshot.performance_notes(),
    ))
    .unwrap()
}

#[test]
fn destination_and_door_read_their_known_pose_and_relays_are_order_independent() {
    let mut raw = authored();
    raw["objects"][1]["keys"] = json!([{"at":0,"pos":[3,0,0.2]},
        {"at":"to_lamp.ends","pos":[4.5,0,0.2]}]);
    raw["objects"].as_array_mut().unwrap().push(json!({
        "name":"door","class":"block","size":[0.2,0.2,0.5],"at":[4.8,0,0.25],"look":"dark_floor",
        "keys":[{"at":"to_lamp.ends","pos":[4.8,1,0.25]}]
    }));
    let door = perform_scene(&raw).unwrap();
    assert!(
        door.performance_notes()
            .held
            .iter()
            .any(|name| name.as_str() == "door")
    );
    assert!(
        door.performance_notes()
            .held
            .iter()
            .any(|name| name.as_str() == "lamp")
    );

    raw["objects"][1].as_object_mut().unwrap().remove("keys");
    raw["objects"].as_array_mut().unwrap().pop();
    let acts = [
        raw["acts"][0].clone(),
        json!({"name":"lamp_walk","who":"lamp","do":"walk_to","from":"to_lamp.ends","to":[4.5,0,0.2],"pace":3}),
        json!({"name":"stone_walk","who":"stone","do":"walk_to","from":"lamp_walk.ends","to":[1.5,-1,0.2],"pace":3}),
    ];
    let mut expected = None;
    three_orders(|order| {
        let film = perform_scene(&with_order(&raw, &acts, order)).unwrap();
        assert_eq!(
            film.strike("to_lamp.ends").unwrap(),
            film.strike("lamp_walk.starts").unwrap()
        );
        assert_eq!(
            film.strike("lamp_walk.ends").unwrap(),
            film.strike("stone_walk.starts").unwrap()
        );
        let bytes = shot_bytes(&film);
        assert_eq!(expected.get_or_insert_with(|| bytes.clone()), &bytes);
    });
}

#[test]
fn route_reads_order_stands_first_and_warn_about_later_blockers() {
    let mut raw = authored();
    raw["objects"][2]["at"] = json!([1.5, -2, 0.2]);
    raw["acts"][0] =
        json!({"name":"to_lamp","who":"box","do":"walk_to","from":0,"to":"lamp","stop":0.9});
    let mut acts = [
        raw["acts"][0].clone(),
        json!({"name":"place_stone","who":"stone","do":"stand","from":0,"at":[1.5,0,0.2]}),
        json!({"name":"lamp_faces","who":"lamp","do":"stand","from":0}),
    ];
    three_orders(|order| {
        let film = perform_scene(&with_order(&raw, &acts, order)).unwrap();
        let arrives = film.strike("to_lamp.ends").unwrap();
        let state = film.film().state_at(Tick(arrives.0 / 2)).unwrap();
        let position = state.object("box").unwrap().pose.base.unwrap().place;
        assert!(position[1].abs() > 0.3, "{position:?}");
    });
    acts[0]["by"] = json!([[1.5, 0, 0.2]]);
    three_orders(|order| {
        let fault = perform_scene(&with_order(&raw, &acts, order)).unwrap_err();
        assert_eq!(fault.code, "act.blocked");
        assert!(fault.message.contains("stone"));
    });
    acts[1]["from"] = json!(0.5);
    let mut expected = None;
    three_orders(|order| {
        let film = perform_scene(&with_order(&raw, &acts, order)).unwrap();
        assert!(
            film.performance_notes()
                .route_warnings
                .iter()
                .any(|name| name.contains("stone"))
        );
        let bytes = shot_bytes(&film);
        assert_eq!(expected.get_or_insert_with(|| bytes.clone()), &bytes);
    });
    let draft = draft(&raw);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let mut play = crate::Play::new(draft, &solid).unwrap();
    let stand = serde_json::from_value(
        json!({"name":"place_stone","who":"stone","do":"stand","from":0,"at":[1.5,0,0.2]}),
    )
    .unwrap();
    let place = rendom_core::Place {
        file: "script".into(),
        line: 12,
    };
    assert_eq!(
        play.act(stand, &place).unwrap_err().code,
        "perform.too_late"
    );
}

#[test]
fn gaze_waits_for_other_look_starts_and_follows_the_moving_target() {
    let mut raw = authored();
    raw["objects"][2]["hidden"] = json!(true);
    raw["objects"][2]["build"] = json!({
        "kind":"mesh","file":"actor.glb","digest":rendom_core::Digest::of(b"hidden fixture"),
        "ik":[{"name":"gaze","kind":"look_at","bone":"head","target":[0,0,1]}]
    });
    let acts = [
        raw["acts"][0].clone(),
        json!({"name":"look_first","who":"stone","do":"look_at","from":0,"at":"box"}),
        json!({"name":"look_second","who":"stone","do":"look_at","from":"to_lamp.ends","at":"lamp","lasts":0.5}),
    ];
    let mut expected = None;
    three_orders(|order| {
        let snapshot = perform_scene(&with_order(&raw, &acts, order)).unwrap();
        assert_eq!(
            snapshot.strike("look_first.ends").unwrap(),
            snapshot.strike("look_second.starts").unwrap()
        );
        let film = snapshot.film();
        let observer = film.scene.object("stone").unwrap();
        let target = film.scene.object("box").unwrap();
        for tick in [Tick(8_000), Tick(24_000)] {
            let pose = film.pose_at(observer, tick).unwrap();
            assert_eq!(
                pose.goals[0].target,
                film.pose_at(target, tick).unwrap().base.unwrap().place
            );
        }
        let bytes = shot_bytes(&snapshot);
        assert_eq!(expected.get_or_insert_with(|| bytes.clone()), &bytes);
    });
}

#[test]
fn stands_jump_at_the_exact_tick_on_and_off_the_row_grid() {
    use rendom_core::time::sample_tick;
    let mut raw = authored();
    raw["shots"][0]["camera"][1]["at"] = json!(2.9);
    raw["tracks"]["window_light"][1]["at"] = json!(2.9);
    raw["acts"] = json!([
        {"name":"one","who":"box","do":"stand","from":1.003125,"at":[5,0,0.2]},
        {"name":"two","who":"box","do":"stand","from":2,"at":[9,0,0.2]},
        {"name":"three","who":"box","do":"stand","from":2.003125,"at":[12,0,0.2]}
    ]);
    let snapshot = perform_scene(&raw).unwrap();
    let film = snapshot.film();
    let object = film.scene.object("box").unwrap();
    let read = |tick| film.pose_at(object, tick).unwrap().base.unwrap().place[0];
    for (time, before, after) in [(48_150, 0.0, 5.0), (96_000, 5.0, 9.0), (96_150, 9.0, 12.0)] {
        assert_eq!(read(Tick(time - 1)), before);
        assert_eq!(read(Tick(time)), after);
        assert_eq!(read(Tick(time + 1)), after);
        assert_eq!(read(sample_tick(Tick(time - 100), Tick(200), 1)), after);
    }
}

#[test]
fn a_walk_ending_at_film_end_has_its_event() {
    let mut raw = authored();
    raw["objects"].as_array_mut().unwrap().truncate(1);
    raw["acts"] =
        json!([{"name":"to_lamp","who":"box","do":"walk_to","from":0,"to":[2.65,0,0.2],"pace":1}]);
    raw["shots"].as_array_mut().unwrap().truncate(1);
    raw["shots"][0]["to"] = json!(3);
    let time = FilmTime {
        end: Tick(144000),
        ..draft(&authored()).time().clone()
    };
    let source = draft_with_clock(&raw, time);
    let solid = rendom_solid::Solid::prepare_draft(&source).unwrap();
    let result = crate::perform(source, &solid).unwrap();
    assert_eq!(result.strike("to_lamp.ends").unwrap(), Tick(144000));
    assert_eq!(result.events("to_lamp.ends").unwrap()[0].tick, Tick(144000));
}

#[test]
fn the_authored_rest_is_in_the_shot_key_and_old_parts_are_collected() {
    let home = tempfile::tempdir().unwrap();
    let mut scene = authored();
    scene["objects"][2]["hidden"] = json!(true);
    scene["shots"][0]["camera"][1]["at"] = json!(2.9);
    scene["tracks"]["window_light"][1]["at"] = json!(2.9);
    scene["acts"] = json!([{"name":"stand","who":"box","do":"stand","from":1,"at":[1,0,0.2]}]);
    let sample = |value: &Value| {
        let draft = draft(value);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        crate::perform_cached(draft, &solid, home.path()).unwrap()
    };
    let (original, _) = sample(&scene);
    scene["objects"][0]["at"][0] = json!(-0.2);
    let (updated, report) = sample(&scene);
    assert_eq!((report.performed, report.reused), (2, 0));
    assert_ne!(shot_bytes(&original), shot_bytes(&updated));
    assert_eq!(
        shot_bytes(&updated),
        shot_bytes(&perform_scene(&scene).unwrap())
    );
    let parts = std::fs::read_dir(home.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|file| file.file_name().to_string_lossy().starts_with("shot."))
        .count();
    assert_eq!(parts, 2);
}

#[test]
fn kept_and_frozen_rows_retain_route_diagnostics() {
    let mut raw = authored();
    raw["objects"][2]["hidden"] = json!(true);
    let snapshot = perform_scene(&raw).unwrap();
    assert_eq!(
        snapshot.performance_notes().omitted,
        [Name::new("stone").unwrap()]
    );
    let draft = draft(&raw);
    let home = tempfile::tempdir().unwrap();
    crate::freeze(&snapshot, draft.time(), &home.path().join("kept")).unwrap();
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let (reopened, report) = crate::perform_cached(draft.clone(), &solid, home.path()).unwrap();
    assert_eq!(report.omitted, snapshot.performance_notes().omitted);
    assert_eq!(reopened.performance_notes(), snapshot.performance_notes());
    assert_eq!(
        crate::open_frozen(draft, &home.path().join("kept"))
            .unwrap()
            .performance_notes(),
        snapshot.performance_notes()
    );
}

fn traveller_walk_scene() -> (Value, std::path::PathBuf) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/desert");
    let file = folder.join("traveller_far.glb");
    let digest = rendom_mesh::digest(&rendom_mesh::Bytes::read(&file).unwrap());
    let mut raw = authored();
    raw.as_object_mut().unwrap().remove("tracks");
    raw["shots"].as_array_mut().unwrap().truncate(1);
    raw["shots"][0]["to"] = json!(8.0);
    raw["shots"][0]["camera"].as_array_mut().unwrap().truncate(1);
    raw["objects"] = json!([
        {"name":"body","class":"person","at":[0,0,0.9835],"yaw":90,
         "size":[1.026,0.806,1.967],"look":"dark_floor",
         "build":{"kind":"mesh","file":"traveller_far.glb","digest":digest}},
        {"name":"floor","class":"stage","at":[1.5,0,-0.1],"size":[8,8,0.2],
         "look":"dark_floor","build":{"kind":"solid"}},
        {"name":"tread","class":"block","at":[0.9,0,0.025],"size":[1,1.2,0.05],"look":"dark_floor",
         "build":{"kind":"solid"}}
    ]);
    raw["acts"] = json!([{"name":"crosses","who":"body","do":"walk_to","from":0,
        "to":[2.4,0,0.9835]}]);
    (raw, folder)
}

fn traveller_walk_draft(raw: &Value, folder: &Path) -> Draft {
    let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
    let time = FilmTime {
        end: Tick::from_seconds(8.0),
        ..draft(&authored()).time().clone()
    };
    Draft::new(SceneId::of(0, &scene, &time), scene, time, folder).unwrap()
}

#[test]
fn a_skin_walk_publishes_alternating_contacts_on_the_scene_terrain() {
    let (raw, folder) = traveller_walk_scene();
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let film = crate::perform(draft.clone(), &solid).unwrap();
    let saved = tempfile::tempdir().unwrap();
    crate::freeze(&film, draft.time(), saved.path()).unwrap();
    let resumed = crate::open_frozen(draft, saved.path()).unwrap();
    assert_eq!(resumed.film().rows.unwrap().shots, film.film().rows.unwrap().shots);
    assert_eq!(resumed.events("body.step").unwrap(), film.events("body.step").unwrap());
    let events = film.events("body.step").unwrap();
    assert!(events.len() >= 4, "{events:?}");
    assert!(events.windows(2).all(|pair| pair[0].foot != pair[1].foot));
    assert!(events.iter().all(|event| event.tick.0 % rendom_scene::ROW_STEP.0 == 0));
    assert!(events.iter().any(|e| (e.place[2] - 0.05).abs() < 0.001), "{events:?}");
    assert!(events.iter().all(|e| e.ground.is_some() && e.strength > 0.0));
    let arrives = film.strike("crosses.ends").unwrap();
    let film = film.film();
    let actor = film.scene.object("body").unwrap();
    let rows = film.pose_at(actor, Tick::from_seconds(0.8) + Tick(200)).unwrap();
    assert_eq!(rows.goals.len(), 2);
    assert!(rows.goals.iter().all(|goal| goal.weight == 1.0 && goal.turn.is_some()));
    let final_base = film.pose_at(actor, arrives).unwrap().base.unwrap();
    assert!((final_base.place[0] - 2.4).abs() <= 0.02);
    assert_eq!(final_base.clips[0].weight, 1.0);
}

#[test]
fn up_a_slope_the_footfalls_and_the_arrival_follow_the_surface() {
    let (mut raw, folder) = traveller_walk_scene();
    let angle = 8.0_f32.to_radians();
    let ground = |x: f32| 0.1 * (angle.cos().recip() - 1.0) + x * angle.tan();
    let arrival = [2.4, 0.0, 0.9835 + ground(2.4)];
    raw["objects"][0]["at"][2] = json!(0.9835 + ground(0.0));
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["objects"][1]["size"] = json!([8, 8, 0.2]);
    raw["objects"][1]["at"] = json!([0, 0, -0.1]);
    raw["objects"][1]["roll"] = json!(-8.0);
    raw["acts"][0]["to"] = json!(arrival);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let floor = film.scene.object("floor").unwrap().id();
    let actor = film.scene.object("body").unwrap();
    let falls = snapshot.events("body.step").unwrap();
    assert!(falls.len() >= 4);
    for event in falls {
        assert_eq!(event.ground, Some(floor));
        assert!((event.place[2] - ground(event.place[0])).abs() < 0.001, "{event:?}");
    }
    let at = snapshot.strike("crosses.ends").unwrap() + Tick::from_seconds(0.30);
    let base = film.pose_at(actor, at).unwrap().base.unwrap();
    assert!((0..3).all(|axis| (base.place[axis] - arrival[axis]).abs() < 0.02));
}

#[test]
fn a_fixed_waypoint_through_a_shoulder_height_door_names_the_post() {
    let (mut raw, folder) = traveller_walk_scene();
    let objects = raw["objects"].as_array_mut().unwrap();
    objects.truncate(2);
    for (name, y) in [("near_post", 0.53), ("far_post", -0.53)] {
        objects.push(json!({"name":name,"class":"block","at":[1.25,y,1.46],
            "size":[0.18,0.18,0.36],"look":"dark_floor","build":{"kind":"solid"}}));
    }
    raw["acts"][0]["by"] = json!([[1.25, 0.0, 0.9835]]);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let error = crate::perform(draft, &solid).err().unwrap();
    assert_eq!(error.code, "act.blocked");
    assert!(error.message.contains("near_post"), "{error:?}");
}

#[test]
fn a_u_shaped_wall_accepts_a_checked_escape_or_names_its_obstruction() {
    let mut raw = authored();
    raw["objects"] = json!([
        {"name":"box","class":"block","size":[0.4,0.4,0.4],"at":[0.6,0,0.2],"look":"dark_floor"},
        {"name":"back","class":"block","size":[0.3,2.4,1],"at":[1.6,0,0.5],"look":"dark_floor"},
        {"name":"left","class":"block","size":[2,0.3,1],"at":[0.6,1,0.5],"look":"dark_floor"},
        {"name":"right","class":"block","size":[2,0.3,1],"at":[0.6,-1,0.5],"look":"dark_floor"}
    ]);
    raw["acts"][0] = json!({"name":"to_lamp","who":"box","do":"walk_to","from":0,
        "to":[2.2,0,0.2],"pace":3});
    match perform_scene(&raw) {
        Ok(film) => {
            let at = film.strike("to_lamp.ends").unwrap();
            let film = film.film();
            let state = film.state_at(at).unwrap();
            assert_eq!(state.object("box").unwrap().space().unwrap().middle, [2.2,0.0,0.2]);
            assert!((0..at.0).step_by(400).any(|tick| {
                film.state_at(Tick(tick)).unwrap().object("box").unwrap().space().unwrap().middle[1].abs() > 1.2
            }));
        }
        Err(error) => {
            assert_eq!(error.code, "act.blocked");
            assert!(error.message.contains("back"), "{error:?}");
            assert!(error.next.contains("waypoint"));
        }
    }
}
