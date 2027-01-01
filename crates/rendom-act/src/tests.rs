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
fn camera_and_track_wait_for_the_walk_but_a_destination_key_can_form_a_circle() {
    let mut value = authored();
    let scene = draft(&value);
    let mut strikes = scene.time().strikes.clone();
    let mut order = Order::new(&scene).unwrap();
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name.as_str(), "to_lamp");
    let [starts, ends] = act_strikes(&act.name);
    strikes.0.extend([(starts, Tick(0)), (ends, Tick(96_000))]);
    assert!(order.next(&scene, &strikes).unwrap().is_none());

    value["objects"][1]["keys"] = json!([{"at":"to_lamp.ends","pos":[4,0,0.2]}]);
    let scene = draft(&value);
    let fault = Order::new(&scene)
        .unwrap()
        .next(&scene, &scene.time().strikes)
        .unwrap_err();
    assert_eq!(fault.code, "act.circle");
    assert!(fault.message.contains("lamp.keys[0]"));
    assert_ne!(fault.place, fault.more[0].place);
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
