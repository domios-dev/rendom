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

fn floating_scene() -> Value {
    json!({
        "schema": "rendom.scene/1", "name": "boat", "frame": [960, 540], "seed": 1,
        "film": {"rules": 2},
        "looks": {"plain": {"kind": "material.plain"}},
        "objects": [
            {"name": "boat", "class": "block", "size": [0.8, 1.3, 0.5],
             "at": [0.2, -0.25, 1.3], "yaw": 13, "look": "plain"},
            {"name": "pool", "class": "block", "size": [5, 4, 1],
             "at": [0, 0, 0.45], "yaw": 23, "look": "plain",
             "build": {"kind": "water", "waves": 0.09, "length": 1.8, "wind": 35, "cell": 0.1}}
        ],
        "acts": [{"name": "afloat", "who": "boat", "from": 0, "do": "float_on", "water": "pool"}],
        "shots": [
            {"name": "one", "from": 0, "to": 1.777, "shutter": 0,
             "camera": [{"at": 0, "pos": [5,-6,3], "target": [0,0,0], "vfov": 38}]},
            {"name": "two", "from": 1.777, "to": 4, "shutter": 0,
             "camera": [{"at": 1.777, "pos": [5,-6,3], "target": [0,0,0], "vfov": 38}]}
        ]
    })
}

fn floating_draft(value: &Value) -> Draft {
    let time = FilmTime {
        rate: rendom_core::FrameRate::new(24, 1).unwrap(),
        end: Tick::from_seconds(4.0),
        strikes: Default::default(),
    };
    draft_with_clock(value, time)
}

#[test]
fn float_on_fits_the_four_corner_plane_for_ninety_six_frames() {
    use rendom_core::math::{dot, rotate};

    let draft = floating_draft(&floating_scene());
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let water = rendom_water::Water::prepare(film, &Name::new("pool").unwrap()).unwrap();
    let boat = film.scene.object("boat").unwrap();
    let [width, length, _] = boat.size;
    let [right, forward] = [
        rotate(boat.turn(), [1.0, 0.0, 0.0]),
        rotate(boat.turn(), [0.0, 1.0, 0.0]),
    ];
    let corners = [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]].map(|[a, b]| {
        std::array::from_fn(|axis| boat.at[axis] + a * width * right[axis] + b * length * forward[axis])
    });
    let mut poses = Vec::new();
    for frame in 0..96 {
        let tick = film.time.rate.frame_to_tick(frame);
        let state = film.state_at(tick).unwrap();
        let pose = state.object("boat").unwrap().space().unwrap();
        let [a, b, c, d] = corners.map(|corner| water.at(corner, tick).unwrap().height);
        let up = rotate(pose.turn, [0.0, 0.0, 1.0]);
        let x_rise = ((b - a) + (d - c)) / (2.0 * width);
        let y_rise = ((c - a) + (d - b)) / (2.0 * length);
        assert_eq!(pose.middle[..2], boat.at[..2]);
        assert!((pose.middle[2] - 0.25 * (a + b + c + d)).abs() < 0.001);
        assert!((-dot(up, right) / up[2] - x_rise).abs() < 0.002);
        assert!((-dot(up, forward) / up[2] - y_rise).abs() < 0.002);
        poses.push(pose);
    }
    assert!(poses.windows(2).any(|pair| pair[0].turn != pair[1].turn));
    for frame in (0..96).rev() {
        let tick = film.time.rate.frame_to_tick(frame);
        assert_eq!(film.state_at(tick).unwrap().object("boat").unwrap().space().unwrap(), poses[frame as usize]);
    }
}

#[test]
fn float_on_reports_a_dry_hull_corner() {
    let mut outside = floating_scene();
    outside["objects"][0]["at"][0] = json!(2.9);
    let mut on_stone = floating_scene();
    on_stone["objects"][1]["build"]["bed"] = json!("stone");
    on_stone["objects"].as_array_mut().unwrap().push(json!({
        "name": "stone", "class": "block", "look": "plain",
        "at": [0.2, -0.25, 0.45], "size": [2, 2, 0.5]
    }));
    for value in [outside, on_stone] {
        let draft = floating_draft(&value);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        assert_eq!(crate::perform(draft, &solid).unwrap_err().code, "water.hull_dry");
    }
}

#[test]
fn editing_pool_waves_replaces_cached_boat_rows() {
    let mut value = floating_scene();
    let store = tempfile::tempdir().unwrap();
    let perform = |value: &Value| {
        let draft = floating_draft(value);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        crate::perform_cached(draft, &solid, store.path()).unwrap()
    };
    let (before, _) = perform(&value);
    value["objects"][1]["build"]["waves"] = json!(0.02);
    let (after, report) = perform(&value);
    let at = |snapshot: &rendom_scene::Snapshot| {
        snapshot.film().state_at(Tick(48_000)).unwrap().object("boat").unwrap().space().unwrap()
    };
    assert_eq!(report.performed, 2);
    assert_ne!(at(&before), at(&after));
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
        end: Tick::from_seconds(raw["shots"].as_array().unwrap().last().unwrap()["to"].as_f64().unwrap()),
        ..draft(&authored()).time().clone()
    };
    Draft::new(SceneId::of(0, &scene, &time), scene, time, folder).unwrap()
}

#[test]
fn a_later_walk_keeps_the_earlier_authored_foot_in_cold_and_cached_shots() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["objects"][0]["build"]["ik"] = json!([{
        "name":"foot_l","bone":"foot_l","kind":"two_bone","target":[0,0.12,0.13],"weight":0.8
    }]);
    let mut later = raw["shots"][0].clone();
    later["name"] = json!("later");
    later["from"] = json!(1.0);
    later["camera"][0]["at"] = json!(1.0);
    raw["shots"][0]["to"] = json!(1.0);
    raw["shots"].as_array_mut().unwrap().push(later);
    let early = Name::new(raw["shots"][0]["name"].as_str().unwrap()).unwrap();

    let mut walk = raw["acts"].as_array_mut().unwrap().pop().unwrap();
    walk["from"] = json!(1.5);
    walk["to"][0] = json!(1.6);
    raw["acts"] = json!([{"name":"marks","who":"tread","do":"stand","from":0,"at":[0.9,0,0.025]}]);
    let home = tempfile::tempdir().unwrap();
    let check = |value: &Value| {
        let draft = traveller_walk_draft(value, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let cold = crate::perform(draft.clone(), &solid).unwrap();
        let (warm, report) = crate::perform_cached(draft, &solid, home.path()).unwrap();
        let earlier = |snapshot: &rendom_scene::Snapshot| {
            let film = snapshot.film();
            let actor = film.scene.object("body").unwrap();
            let pose = film.pose_at(actor, Tick::from_seconds(0.5)).unwrap();
            assert!(pose.goals.is_empty(), "{:?}", pose.goals);
            serde_json::to_vec(film.rows.unwrap().shots[&early].as_ref()).unwrap()
        };
        assert_eq!(earlier(&cold), earlier(&warm));
        (earlier(&cold), report.reused)
    };
    let (before, _) = check(&raw);
    raw["acts"].as_array_mut().unwrap().push(walk);
    assert_eq!(check(&raw), (before.clone(), 1));
    raw["acts"].as_array_mut().unwrap().pop();
    assert_eq!(check(&raw), (before, 1));
}

#[test]
fn landing_uses_terrain_present_at_touchdown() {
    for (before, after) in [(0, 1), (1, 0)] {
        let (mut raw, folder) = traveller_walk_scene();
        raw["objects"][2]["keys"] = json!([
            {"at":0, "scale":[before,before,before], "ease":"hold"},
            {"at":0.25, "scale":[after,after,after]}
        ]);
        let draft = traveller_walk_draft(&raw, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let snapshot = crate::perform(draft, &solid).unwrap();
        let tread = snapshot.film().scene.object("tread").unwrap().id();
        let events = snapshot.events("body.step").unwrap();
        assert_eq!(events.iter().any(|e| e.ground == Some(tread)), after == 1, "{events:?}");
    }
}

#[test]
fn a_support_cannot_disappear_from_under_a_planted_foot() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["objects"][2]["at"] = json!([0,0,0.025]);
    raw["objects"][2]["keys"] = json!([
        {"at":0, "scale":[1,1,1], "ease":"hold"},
        {"at":0.1, "scale":[0,0,0]}
    ]);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let error = crate::perform(draft, &solid).unwrap_err();
    assert_eq!(error.code, "act.moving_support");
    assert!(error.message.contains("tread"));
}

#[test]
fn a_key_at_the_walk_end_is_verified_after_its_strike_resolves() {
    for (ease, expected) in [("hold", None), ("line", Some("act.moving_support"))] {
        let (mut raw, folder) = traveller_walk_scene();
        raw["objects"][1]["keys"] = json!([
            {"at":0, "pos":[1.5,0,-0.1], "ease":ease},
            {"at":"crosses.ends", "pos":[1.5,0,-0.5]}
        ]);
        let draft = traveller_walk_draft(&raw, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let result = crate::perform(draft, &solid);
        if let Some(code) = expected {
            assert_eq!(result.unwrap_err().code, code);
        } else {
            let snapshot = result.unwrap();
            let end = snapshot.strike("crosses.ends").unwrap();
            let film = snapshot.film();
            let floor = film.state_at(end).unwrap();
            assert_eq!(floor.object("floor").unwrap().space().unwrap().middle[2], -0.5);
        }
    }
}

#[test]
fn a_new_tread_cannot_rise_through_feet_on_an_unchanged_floor() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(30.0);
    raw["objects"][2]["at"] = json!([0,0,0.025]);
    raw["objects"][2]["keys"] = json!([
        {"at":0, "scale":[0,0,0], "ease":"hold"},
        {"at":0.1, "scale":[1,1,1]}
    ]);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let error = crate::perform(draft, &solid).unwrap_err();
    assert_eq!(error.code, "act.support_intrusion", "{error:?}");
    assert!(error.message.contains("tread"));
}

#[test]
fn a_handoff_can_shorten_the_release_after_touchdown() {
    for give_to_another_act in [false, true] {
        let (mut raw, folder) = traveller_walk_scene();
        let draft = traveller_walk_draft(&raw, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let baseline = crate::perform(draft, &solid).unwrap();
        let touchdown = baseline.events("body.step").unwrap().last().unwrap().tick;
        let handoff = touchdown + Tick::from_seconds(0.10);
        if give_to_another_act {
            raw["acts"].as_array_mut().unwrap().push(json!({
                "name":"rests", "who":"body", "do":"stand", "from":handoff.seconds()
            }));
        } else {
            raw["objects"][1]["keys"] = json!([
                {"at":0, "pos":[1.5,0,-0.1], "ease":"hold"},
                {"at":handoff.seconds(), "pos":[1.5,0,-0.5]}
            ]);
        }
        let draft = traveller_walk_draft(&raw, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let snapshot = crate::perform(draft, &solid).unwrap();
        let film = snapshot.film();
        let actor = film.scene.object("body").unwrap();
        let contact = film.pose_at(actor, touchdown).unwrap();
        assert_eq!(contact.goals.len(), 2);
        assert!(contact.goals.iter().all(|goal| goal.weight == 1.0), "{:?}", contact.goals);
        let pose = film.pose_at(actor, handoff + rendom_scene::ROW_STEP).unwrap();
        assert!(pose.goals.iter().all(|goal| goal.weight == 0.0), "{:?}", pose.goals);
    }
}

#[test]
fn a_narrow_strip_cannot_support_a_whole_sole() {
    reject_support_without_a_legal_sole_plane([0.006, 1.2, 0.05], 0.0, 0.025);
}

#[test]
fn a_steep_face_cannot_support_a_sole() {
    reject_support_without_a_legal_sole_plane([0.16, 1.2, 0.008], 60.0, 0.055);
}

fn reject_support_without_a_legal_sole_plane(size: [f32; 3], roll: f32, height: f32) {
    let (mut raw, folder) = traveller_walk_scene();
    let obstacle = raw["objects"].as_array_mut().unwrap().pop().unwrap();
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let play = crate::Play::new(draft, &solid).unwrap();
    let action = &play.actions[&Name::new("body").unwrap()][0];
    let crate::play::Movement::Walk { feet: Some(feet), .. } = &action.movement else {
        panic!("traveller must have feet");
    };
    let (_, _, plant) = feet.plants(action.ends).next().unwrap();
    let [x, y, _] = plant.footprint[6];
    raw["objects"].as_array_mut().unwrap().push(obstacle);
    raw["objects"][2]["at"] = json!([x,y,height]);
    raw["objects"][2]["size"] = json!(size);
    raw["objects"][2]["roll"] = json!(roll);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let error = crate::perform(draft, &solid).err().expect("invalid tread won over the ordinary floor");
    assert_eq!(error.code, "act.no_ground");
}

#[test]
fn a_millimetre_tail_keeps_the_arrival_and_heading() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["acts"][0]["by"] = json!([[2.4, 0, 0.9835]]);
    raw["acts"][0]["to"][1] = json!(0.001);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let actor = film.scene.object("body").unwrap();
    let end = snapshot.strike("crosses.ends").unwrap();
    let pose = film.pose_at(actor, end).unwrap().base.unwrap();
    assert!((pose.place[1] - 0.001).abs() < 0.0001);
    let before = film.pose_at(actor, end - Tick::from_seconds(0.5)).unwrap().base.unwrap();
    assert!(rendom_core::math::dot(
        [pose.turn[0], pose.turn[1], pose.turn[2]],
        [before.turn[0], before.turn[1], before.turn[2]],
    ) + pose.turn[3] * before.turn[3] > 0.999);
}

#[test]
fn a_reversal_takes_small_alternating_steps_in_place() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(20.0);
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["acts"][0]["by"] = json!([[1.1, 0, 0.9835]]);
    raw["acts"][0]["to"] = json!([0.3, 0, 0.9835]);
    raw["acts"][0]["pace"] = json!(0.40);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let actor = film.scene.object("body").unwrap();
    let arrived = snapshot.strike("crosses.ends").unwrap();
    let pose = |tick| film.pose_at(actor, tick).unwrap().base.unwrap();
    let mut previous = pose(Tick(0)).turn;
    for frame in (400..arrived.0).step_by(400) {
        let current = pose(Tick(frame)).turn;
        let dot = (0..4).map(|i| current[i] * previous[i]).sum::<f32>().abs().min(1.0);
        assert!(2.0 * dot.acos() * 120.0 < 2.0, "heading snaps at {frame}");
        previous = current;
    }
    let feet = snapshot.events("body.step").unwrap();
    let turning = feet.iter().filter(|event| (pose(event.tick).place[0] - 1.1).abs() < 0.03)
        .collect::<Vec<_>>();
    assert!(turning.len() >= 4, "{feet:?}");
    assert!(turning.windows(2).all(|p| p[0].foot != p[1].foot));
    let start = pose(Tick(0));
    let end = pose(arrived);
    assert!((end.place[0] - 0.3).abs() < 0.02);
    let facing = rendom_core::math::rotate(start.turn, [0.0,-1.0,0.0]);
    let reversed = rendom_core::math::rotate(end.turn, [0.0,-1.0,0.0]);
    assert!(rendom_core::math::dot(facing, reversed) < -0.99);
}

#[test]
fn a_cut_after_the_last_touchdown_can_trim_the_release() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(7.4);
    let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
    let time = FilmTime {
        end: Tick::from_seconds(7.4),
        ..draft(&authored()).time().clone()
    };
    let source = Draft::new(SceneId::of(0, &scene, &time), scene, time.clone(), &folder).unwrap();
    let solid = rendom_solid::Solid::prepare_draft(&source).unwrap();
    let snapshot = crate::perform(source, &solid).unwrap();
    assert_eq!(snapshot.strike("crosses.ends").unwrap(), time.end);
    assert!(snapshot.events("body.step").unwrap().last().unwrap().tick < time.end);
}

#[derive(Debug, Default, Clone)]
struct PlantDrift {
    metres: f32,
    measured: usize,
    intervals: usize,
}

impl PlantDrift {
    fn sample(&mut self, before: &[[f32; 3]], after: &[[f32; 3]], floor: impl Fn([f32; 3]) -> f32) {
        self.intervals += 1;
        // Use the entire legal sole-height band. Track matching material
        // vertices so a pitched shoe can change its contact point without
        // counting rotation about a fixed contact as translation.
        let slide = before.iter().zip(after).filter_map(|(&a, &b)| {
            let ground = floor(a);
            (ground == floor(b) && (a[2] - ground).abs() <= 0.010 && (b[2] - ground).abs() <= 0.010)
                .then(|| crate::walk::length([a[0] - b[0], a[1] - b[1], 0.0]))
        }).min_by(f32::total_cmp);
        if let Some(slide) = slide {
            self.measured += 1;
            self.metres += slide;
        }
    }

    fn passes(&self) -> bool {
        self.measured > 0 && self.measured == self.intervals && self.metres <= 0.005
    }
}

#[test]
fn slide_measurement_catches_a_sliding_sole_and_requires_coverage() {
    let sole = [[0.0, 0.0, 0.006], [0.0, 0.08, 0.006], [0.22, 0.0, 0.006], [0.22, 0.08, 0.006]];
    let mut slide = PlantDrift::default();
    assert!(!slide.passes());
    slide.sample(&sole, &sole.map(|[x, y, z]| [x + 0.02, y, z]), |_| 0.0);
    assert_eq!(slide.measured, 1);
    assert!((slide.metres - 0.02).abs() < 0.00001);
    assert!(!slide.passes());
    let mut uncovered = PlantDrift::default();
    uncovered.sample(&[[0.0, 0.0, 0.006]], &[[0.0, 0.0, 0.006]], |_| 0.0);
    assert!(uncovered.passes());
    uncovered.sample(&[[0.0, 0.0, 0.020]], &[[0.0, 0.0, 0.020]], |_| 0.0);
    assert!(!uncovered.passes());
}

#[test]
#[ignore = "requires the read-only recorded hero asset in RENDOM_TEST_HERO"]
fn solved_contacts_on_flat_step_and_stones_at_rows_and_half_rows() {
    let path = std::path::PathBuf::from(std::env::var_os("RENDOM_TEST_HERO").expect("set RENDOM_TEST_HERO to hero.glb"));
    audit_walking_contacts(&path, false);
}

#[test]
fn traveller_contact_limits_at_directed_paces() {
    let (_, folder) = traveller_walk_scene();
    audit_walking_contacts(&folder.join("traveller_far.glb"), true);
}

#[test]
#[ignore = "requires the read-only recorded hero asset in RENDOM_TEST_HERO"]
fn hero_contact_limits_at_directed_paces() {
    let path = std::path::PathBuf::from(std::env::var_os("RENDOM_TEST_HERO").expect("set RENDOM_TEST_HERO to hero.glb"));
    audit_walking_contacts(&path, true);
}

fn audit_walking_contacts(path: &Path, directed: bool) {
    use crate::walk::length;
    use rendom_core::math::{dot, sub, turn_after};
    use rendom_mesh::{ClipSample, GaitRig, IkConstraint, Mesh, mesh_to_world_point, world_to_mesh_point};
    use rendom_scene::Foot;

    let folder = path.parent().unwrap();
    let mesh = Mesh::read(&path).unwrap();
    let digest = rendom_mesh::digest(&rendom_mesh::Bytes::read(&path).unwrap());
    let size = mesh.size();
    let height = size[2] * 0.5;
    let skeleton = mesh.skeleton.as_ref().unwrap();
    let gait = GaitRig::from_skeleton(skeleton).unwrap();
    let walker = crate::feet::Walker::from_mesh(
        mesh.clone(), rendom_scene::WorldBox {
            middle: [0.0, 0.0, height], turn: rendom_core::math::UPRIGHT, size,
        }, ["foot_l", "foot_r"].map(|name| Name::new(name).unwrap()),
    ).unwrap().unwrap();
    let pace = 0.42_f32.min(walker.captured_pace_limit(2.7));
    let clip_peak = ["stand", "walk", "run"].into_iter()
        .filter_map(|name| gait.measure(skeleton, skeleton.clip_index(name)?))
        .map(|facts| facts.max_joint_speed)
        .fold(0.0, f32::max);
    let shoes = gait.legs.each_ref().map(|leg| {
        let joints: Vec<_> = skeleton.joints.iter().enumerate()
            .filter(|(_, joint)| joint.node as usize == leg.chain[2] || Some(joint.node as usize) == leg.toe)
            .map(|(index, _)| index as u16)
            .collect();
        let indices: Vec<_> = skeleton.weights.iter().enumerate().filter(|(_, skin)| {
            skin.joints.iter().zip(skin.weights)
                .filter(|(index, _)| joints.contains(index))
                .map(|(_, weight)| weight).sum::<f32>() >= 0.5
        }).map(|(index, _)| index).collect();
        assert!(!indices.is_empty());
        let mut shoe = skeleton.clone();
        shoe.rest_places = indices.iter().map(|&i| skeleton.rest_places[i]).collect();
        shoe.rest_normals = indices.iter().map(|&i| skeleton.rest_normals[i]).collect();
        shoe.weights = indices.iter().map(|&i| skeleton.weights[i]).collect();
        shoe
    });
    let joint = |matrix: &[[f64; 4]; 4]| [matrix[3][0] as f32, matrix[3][1] as f32, matrix[3][2] as f32];
    let bend = |world: &[[[f64; 4]; 4]], side: usize| {
        let [hip, knee, ankle] = gait.legs[side].chain.map(|index| joint(&world[index]));
        let thigh = sub(hip, knee);
        let shin = sub(ankle, knee);
        180.0 - (dot(thigh, shin) / (length(thigh) * length(shin))).clamp(-1.0, 1.0).acos().to_degrees()
    };
    let fixtures = if directed {
        [0.4, 0.8, 1.2, 1.6, 3.0].into_iter().map(|speed| ("directed pace", &[][..], speed)).collect()
    } else {vec![
        ("flat", &[][..], pace),
        ("12 cm step", &[(1.36_f32, 0.0_f32, 0.12_f32, 1.08_f32, 1.30_f32)][..], pace),
        ("stones", &[(0.67, 0.05, 0.025, 0.42, 0.52), (1.2, -0.08, 0.07, 0.42, 0.52),
            (1.75, 0.1, 0.04, 0.42, 0.52), (2.32, 0.0, 0.08, 0.42, 0.52)][..], pace),
        ("half turn", &[][..], pace),
    ]};
    let mut failures = Vec::new();
    let mut previous_duration = f64::INFINITY;
    for (surface, stones, pace) in fixtures {
        let (mut raw, _) = traveller_walk_scene();
        let yaw = if directed { -gait.forward[1].atan2(gait.forward[0]).to_degrees() } else { -90.0 };
        raw["objects"][0] = json!({"name":"body","class":"free","size_reason":"measured actor",
            "at":[0,0,height],"yaw":yaw,"size":size,"look":"dark_floor",
            "build":{"kind":"mesh","file":path.file_name().unwrap().to_str().unwrap(),"digest":digest}});
        let destination = if directed {
            raw["shots"][0]["to"] = json!(22.0);
            raw["objects"][1]["size"][0] = json!(20.0);
            [6.0, 0.0, height]
        } else if surface == "half turn" {
            raw["shots"][0]["to"] = json!(16.0);
            raw["acts"][0]["by"] = json!([[1.2, 0.0, height]]);
            [0.35, 0.0, height]
        } else {
            [2.7, 0.0, height]
        };
        raw["acts"][0]["to"] = json!(destination);
        raw["acts"][0]["pace"] = json!(pace);
        let objects = raw["objects"].as_array_mut().unwrap();
        objects.truncate(2);
        for (i, &(x, y, z, width, depth)) in stones.iter().enumerate() {
            objects.push(json!({"name":format!("stone_{i}"),"class":"block","at":[x,y,z*0.5],
                "size":[width,depth,z],"look":"dark_floor","build":{"kind":"solid"}}));
        }
        let floor = |point: [f32; 3]| stones.iter().filter(|&&(x, y, _, width, depth)| {
            (point[0] - x).abs() <= width * 0.5 && (point[1] - y).abs() <= depth * 0.5
        }).map(|&(_, _, z, _, _)| z).fold(0.0, f32::max);
        let draft = traveller_walk_draft(&raw, folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let snapshot = match crate::perform(draft.clone(), &solid) {
            Ok(snapshot) => snapshot,
            Err(error) if directed && pace > walker.fastest_pace() => {
                assert_eq!(error.code, "act.pace_too_fast");
                eprintln!("{path:?} {pace:.1} m/s: {}", error.message);
                assert!(pace > 1.2, "the asset must be able to walk at 1.2 m/s");
                continue;
            }
            Err(error) => {
                failures.push(format!("{path:?} {surface} {pace:.1} m/s: {error:?}"));
                continue;
            }
        };
        let saved = tempfile::tempdir().unwrap();
        crate::freeze(&snapshot, draft.time(), saved.path()).unwrap();
        let reopened = crate::open_frozen(draft, saved.path()).unwrap();
        let film = snapshot.film();
        let actor = film.scene.object("body").unwrap();
        let falls = snapshot.events("body.step").unwrap();
        assert!(falls.len() >= 4, "{surface}: {falls:?}");
        assert_eq!(falls, reopened.events("body.step").unwrap());
        if !stones.is_empty() {
            assert!(falls.windows(2).any(|p| p[0].place[2] - p[1].place[2] > 0.02), "{surface}: no descent");
        }
        for event in falls.iter().rev() {
            let other = reopened.film();
            let other_actor = other.scene.object("body").unwrap();
            assert_eq!(film.pose_at(actor, event.tick).unwrap(), other.pose_at(other_actor, event.tick).unwrap());
        }
        let ends = snapshot.strike("crosses.ends").unwrap();
        if directed {
            assert!(ends.seconds() < previous_duration);
            previous_duration = ends.seconds();
        }
        let arrival = film.pose_at(actor, ends).unwrap().base.unwrap().place;
        assert!(length(sub(arrival, destination)) <= 0.02, "{surface}: {arrival:?}");

        let mut last_rotations: Vec<[f32; 4]> = Vec::new();
        let mut last_contact: [Option<(usize, Vec<[f32; 3]>)>; 2] = [None, None];
        let mut slide = vec![PlantDrift::default(); 2 + falls.len()];
        let mut sole_error = 0.0_f32;
        let mut sole_at = Tick(0);
        let mut toe_penetration = [0.0_f32; 2];
        let mut speed = 0.0_f32;
        let mut speed_at = Tick(0);
        let mut knee = [0.0_f32; 2];
        let mut knee_at = [Tick(0); 2];
        let mut knee_peak = None;
        let mut absolute_knee = 0.0_f32;
        let centre_speed = if directed {
            let middle = ends.seconds() * 0.5;
            let distance = |seconds| film.pose_at(actor, Tick::from_seconds(seconds)).unwrap().base.unwrap().place[0];
            (distance(middle + 0.75) - distance(middle - 0.75)) / 1.5
        } else { 0.0 };
        for time in (0..=ends.0).step_by((rendom_scene::ROW_STEP.0 / 2) as usize) {
            let tick = Tick(time);
            let pose = film.pose_at(actor, tick).unwrap();
            let base = pose.base.unwrap();
            let samples = base.clips.map(|c| ClipSample { clip: c.clip as usize, time: c.time, weight: c.weight });
            let (_, uncorrected) = skeleton.mix(&samples, true);
            let goals = ["foot_l", "foot_r"].map(|name| pose.goals.iter().find(|g| g.limb.as_str() == name));
            let mesh_point = |p| world_to_mesh_point(p, base.place, base.turn, actor.body(), mesh.middle(), mesh.size());
            let constraints: Vec<_> = goals.iter().enumerate().filter_map(|(side, goal)| {
                let goal = goal.as_ref()?;
                let mut ik = IkConstraint::two_bone(skeleton.nodes[gait.legs[side].chain[2]].name.clone(), mesh_point(goal.target));
                ik.weight = goal.weight;
                ik.pole = goal.pole.map(mesh_point);
                Some(skeleton.resolve_ik(&ik).unwrap())
            }).collect();
            let (mut local, mut world) = skeleton.mix_with_ik_and_layers(&samples, true, &constraints, &[]);
            let inverse = [-base.turn[0], -base.turn[1], -base.turn[2], base.turn[3]];
            for (side, goal) in goals.into_iter().enumerate() {
                if let Some(goal) = goal {
                    skeleton.orient_effector(&mut local, &mut world, gait.legs[side].chain[2],
                        turn_after(inverse, goal.turn.unwrap()), goal.weight);
                }
            }
            let rotations: Vec<_> = local.iter().map(|matrix| rendom_mesh::bone_rotation(
                &std::array::from_fn(|r| std::array::from_fn(|c| matrix[c][r] as f32))
            )).collect();
            for (&a, &b) in rotations.iter().zip(&last_rotations) {
                let sign = if (0..4).map(|k| a[k] * b[k]).sum::<f32>() < 0.0 { -1.0 } else { 1.0 };
                let chord = (0..4).map(|k| (a[k] - sign * b[k]).powi(2)).sum::<f32>().sqrt();
                let next_speed = 960.0 * (0.5 * chord).min(1.0).asin();
                if next_speed > speed {
                    speed_at = tick;
                    speed = next_speed;
                }
            }
            last_rotations = rotations;
            let landed = falls.partition_point(|event| event.tick <= tick);
            let bones = skeleton.worlds_to_skin_bones(&world);
            for (side, shoe) in shoes.iter().enumerate() {
                absolute_knee = absolute_knee.max(bend(&world, side));
                let points: Vec<_> = shoe.skin(&bones).places.into_iter().map(|p| {
                    mesh_to_world_point(p, base.place, base.turn, actor.body(), mesh.middle(), mesh.size())
                }).collect();
                let gap = |p: [f32; 3]| p[2] - floor(p);
                let foot = if side == 0 { Foot::Left } else { Foot::Right };
                let next = falls[landed..].iter().find(|e| e.foot == Some(foot));
                let swinging = next.is_some_and(|e| e.swing_from.is_some_and(|lift| lift < tick));
                if swinging {
                    last_contact[side] = None;
                    for point in points {
                        let raised = usize::from(floor(point) > 0.0);
                        toe_penetration[raised] = toe_penetration[raised].max(-gap(point));
                    }
                } else {
                    let start = usize::from(landed <= 1);
                    let added = bend(&world, side) - bend(&uncorrected, side);
                    if added > knee[start] {
                        knee[start] = added;
                        knee_at[start] = tick;
                        if start == 0 {
                            knee_peak = Some((side, base, pose.goals.clone()));
                        }
                    }
                    let sole = points.iter().copied().map(gap).fold(f32::INFINITY, f32::min);
                    if sole.abs() > sole_error {
                        sole_error = sole.abs();
                        sole_at = tick;
                    }
                    let index = falls[..landed].iter().rposition(|e| e.foot == Some(foot))
                        .map_or(side, |step| step + 2);
                    if let Some((previous, before)) = &last_contact[side]
                        && *previous == index
                    {
                        slide[index].sample(before, &points, floor);
                    }
                    last_contact[side] = Some((index, points));
                }
            }
        }
        let drift = slide.iter().map(|plant| plant.metres).fold(0.0, f32::max);
        let (steady_knee, first_knee) = match surface {
            "directed pace" => (105.0, 105.0),
            "flat" => (12.0, 20.0),
            "half turn" => (28.0, 20.0),
            _ => (28.0, 28.0),
        };
        eprintln!("{surface} {pace:.3} m/s {path:?}: {drift:.5} m slide, {sole_error:.5} m sole, {toe_penetration:.5?} m toe (floor, raised), {speed:.2}/{clip_peak:.2} rad/s, {knee:?} degrees added, {absolute_knee:.1} absolute, {centre_speed:.3} m/s at centre, {:.3} s", ends.seconds());
        eprintln!("  drift by contact: {slide:.5?}; sole at {:.4}s; speed at {:.4}s; knees at {:?}", sole_at.seconds(), speed_at.seconds(), knee_at.map(Tick::seconds));
        if !directed && slide.iter().any(|plant| !plant.passes()) {
            eprintln!("  contacts: {falls:?}");
        }
        if surface == "half turn" && knee[0] > steady_knee {
            eprintln!("turn peak {knee_peak:?}");
            eprintln!("turn contacts: {:?}", falls.iter().map(|event| (event.tick.seconds(), event.place)).collect::<Vec<_>>());
        }
        // The floor uses the 10 mm sole budget. A raised lip has only 1 mm of
        // tolerance so sliding the toe through a stair cannot pass the test.
        let pace_checks = !directed || (absolute_knee <= 105.0 && (centre_speed - pace).abs() <= 0.08);
        if !(slide.iter().all(PlantDrift::passes) && sole_error <= 0.010
            && toe_penetration[0] <= 0.010 && toe_penetration[1] <= 0.001 && pace_checks
            && speed <= 2.0 * clip_peak && knee[0] <= steady_knee && knee[1] <= first_knee)
        {
            failures.push(format!("{path:?} {surface} {pace:.3} m/s: contact limits exceeded"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn solver_version_tracks_the_golden_walk_rows() {
    let (raw, folder) = traveller_walk_scene();
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let name = Name::new("near").unwrap();
    let shot = &film.rows.unwrap().shots[&name];
    let digest = rendom_core::Digest::of(&serde_json::to_vec(shot.as_ref()).unwrap()).to_string();
    let expected = match crate::stored::SOLVER_VERSION {
        2 => "3346867fe167403e590d130cbfce34553a8f623b9658eff9ff588019c2531ac5",
        3 => "43451add8903387bc3eeb976ad9f0782242902141a0718228caf4ce62c598bb6",
        4 => "550818b477f5ebe2ff83e80b75195a8e51e05afcff2efeb0ac21926945b3fc93",
        5 => "550818b477f5ebe2ff83e80b75195a8e51e05afcff2efeb0ac21926945b3fc93",
        6 => "550818b477f5ebe2ff83e80b75195a8e51e05afcff2efeb0ac21926945b3fc93",
        7 => "16780c921eefb56b9534566c92758c358fe48ddf25e977ce8372081ce3aba351",
        8 => "cbc38ab246de8699bca2b768e3c9b10d1cedfb58d1bbf7bb3685f987fb1e113b",
        9 => "abc4654ccb8221a6a487c85c20a0a10bd32fbd41be96c20aca5b9482cd72a605",
        version => panic!("missing golden rows for performer version {version}"),
    };
    assert_eq!(digest, expected, "increment the solver version when existing walks change");
}

#[test]
fn play_blends_clips_on_the_base_while_gaze_has_its_own_rows() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["objects"][0]["build"]["ik"] = json!([{
        "name":"gaze", "kind":"look_at", "bone":"head", "target":[2,1,1.7], "weight":0.0
    }]);
    raw["acts"] = json!([
        {"name":"wait", "who":"body", "do":"stand", "from":0},
        {"name":"gesture", "who":"body", "do":"play", "from":1.005, "clip":"walk", "lasts":0.6, "blend":0.25},
        {"name":"look", "who":"body", "do":"look_at", "from":1.005, "at":[2,1,1.7], "lasts":0.6},
        {"name":"rest", "who":"body", "do":"stand", "from":"gesture.ends"}
    ]);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid).unwrap();
    let film = snapshot.film();
    let actor = film.scene.object("body").unwrap();
    let at = |seconds| film.pose_at(actor, Tick::from_seconds(seconds)).unwrap();
    assert!(at(1.002).base.unwrap().clips.iter().all(|clip| clip.weight == 0.0));
    let blend = at(1.13);
    let base = blend.base.unwrap();
    assert!((base.clips[0].weight - 0.5).abs() < 0.001);
    assert!((base.clips[1].weight - 0.5).abs() < 0.001);
    assert!((base.clips[1].time - 0.125).abs() < 0.001);
    assert!(blend.goals.iter().any(|goal| goal.limb.as_str() == "gaze" && goal.weight > 0.0));
    let held = at(1.605).base.unwrap();
    assert_eq!(held.clips[1].weight, 1.0);
    assert_eq!(held.clips, at(1.7).base.unwrap().clips);
    assert_eq!(held.place, [0.0, 0.0, 0.9835]);
}

#[test]
fn a_frozen_manifest_from_the_previous_solver_is_refused() {
    let draft = draft(&authored());
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft.clone(), &solid).unwrap();
    let saved = tempfile::tempdir().unwrap();
    crate::freeze(&snapshot, draft.time(), saved.path()).unwrap();
    let file = saved.path().join("performance.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    let previous = crate::stored::SOLVER_VERSION - 1;
    manifest["performer"] = json!(rendom_core::Digest::of_parts([(
        "rendom performer", previous.to_le_bytes().as_slice(),
    )]));
    std::fs::write(file, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert_eq!(crate::open_frozen(draft, saved.path()).unwrap_err().code, "perform.wrong_snapshot");
}

#[test]
fn saving_a_planted_walk_resumes_the_same_film_poses() {
    for (raised_tread, pace) in [(false, None), (true, None), (false, Some(1.2))] {
        resume_walk_fixture(raised_tread, pace);
    }
}

fn resume_walk_fixture(raised_tread: bool, pace: Option<f32>) {
    let (mut raw, folder) = traveller_walk_scene();
    if !raised_tread {
        raw["objects"].as_array_mut().unwrap().truncate(2);
    }
    if let Some(pace) = pace {
        raw["acts"][0]["pace"] = json!(pace);
        raw["acts"][0]["to"][0] = json!(3.6);
    }
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let play = crate::Play::new(draft.clone(), &solid).unwrap();
    let actor = draft.scene().object("body").unwrap();
    let action = &play.actions[&actor.name][0];
    let crate::play::Movement::Walk { base, walk, feet: Some(film) } = &action.movement else {
        panic!("traveller must have feet");
    };
    let bodies = draft.scene().objects.iter().map(|object| {
        draft.body_at(object, &play.strikes, Tick(0), None).unwrap()
    }).collect::<Vec<_>>();
    let world = |_| solid.at_draft(&draft, &bodies);
    let profile = crate::WalkProfile::from_mesh(
        rendom_mesh::Mesh::read(&folder.join("traveller_far.glb")).unwrap(),
        bodies[0].space().unwrap(),
        ["foot_l", "foot_r"].map(|s| Name::new(s).unwrap()),
    ).unwrap().unwrap();
    let start_world = world(Tick(0)).unwrap();
    let (plan, mut state) = profile.prepare_steps(
        walk, Tick(0), *base, actor.body(), actor.id(), &start_world,
    ).unwrap();
    let snap = |tick: Tick| Tick(((tick.0 + 200) / 400) * 400);
    let mut before_save = None;
    for index in 0.. {
        let mut queried = Vec::new();
        let prior = state.tick();
        let Some(step) = plan.step(&mut state, snap, |tick| {
            queried.push(tick);
            world(tick)
        }).unwrap() else { break };
        assert_eq!(queried.last().copied(), Some(step.touchdown()));
        assert!(queried.len() <= 2 && queried.iter().all(|&tick| {
            tick > prior && tick <= step.touchdown()
        }), "{queried:?}");
        if index == 2 {
            let middle = step.poses.len() / 2;
            let saved = serde_json::to_vec(&(&state, &step, middle)).unwrap();
            before_save = Some(state);
            let (reopened, pending, at): (crate::FootstepState, crate::WalkStep, usize) =
                serde_json::from_slice(&saved).unwrap();
            assert_eq!(pending.poses[at..], step.poses[middle..]);
            assert_eq!(reopened.tick(), pending.touchdown());
            state = reopened;
        } else if let Some(original) = &mut before_save {
            let continued = plan.step(original, snap, world).unwrap().unwrap();
            assert_eq!(step.poses, continued.poses, "resumed swing {index}");
        }
        for pose in step.poses {
            assert_eq!(pose.base, film.base(*base, pose.tick), "base at {}", pose.tick.0);
            assert_eq!(pose.goals, film.goals(pose.tick), "goals at {}", pose.tick.0);
        }
    }
    let mut original = before_save.expect("walk must reach its checkpoint");
    assert_eq!(plan.finish(&mut state), plan.finish(&mut original));
}

#[test]
#[ignore = "CPU performance measurement; run explicitly in an optimized build"]
fn timing_an_incremental_footstep() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["objects"][1]["size"][0] = json!(60.0);
    let draft = traveller_walk_draft(&raw, &folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies = draft.scene().objects.iter().map(|object| {
        draft.body_at(object, &draft.time().strikes, Tick(0), None).unwrap()
    }).collect::<Vec<_>>();
    let actor = draft.scene().object("body").unwrap();
    let profile = crate::WalkProfile::from_mesh(
        rendom_mesh::Mesh::read(&folder.join("traveller_far.glb")).unwrap(),
        bodies[0].space().unwrap(), ["foot_l", "foot_r"].map(|s| Name::new(s).unwrap()),
    ).unwrap().unwrap();
    let base = bodies[0].pose.base.unwrap();
    let points = [base.place, [19.2, 0.0, base.place[2]]];
    let world = |_| solid.at_draft(&draft, &bodies);
    let begin = world(Tick(0)).unwrap();
    for pace in [profile.captured_pace_limit(19.2).min(profile.speed()), 0.335, 1.2] {
        let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &points, pace).unwrap();
        let (plan, start) = profile.prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &begin).unwrap();
        let mut timings = Vec::new();
        for repeat in 0..=20 {
            let mut state = start.clone();
            loop {
                let clock = std::time::Instant::now();
                let Some(step) = plan.step(&mut state, |t| Tick(((t.0 + 200) / 400) * 400), world).unwrap() else { break };
                if repeat > 0 {
                    timings.push(clock.elapsed());
                }
                std::hint::black_box(step);
            }
        }
        timings.sort_unstable();
        let count = timings.len();
        let ms = |index: usize| timings[index].as_secs_f64() * 1_000.0;
        eprintln!("{count} steps at {pace:.3} m/s, median {:.4} ms, p95 {:.4} ms, maximum {:.4} ms",
            ms(count / 2), ms((count * 95).div_ceil(100) - 1), ms(count - 1));
    }
}

#[test]
#[ignore = "CPU performance measurement; run explicitly in an optimized build"]
fn one_minute_of_skinned_walking() {
    let (mut raw, folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(60);
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["objects"][1]["size"][0] = json!(60.0);
    raw["acts"][0]["to"][0] = json!(19.2);
    raw["acts"][0]["pace"] = json!(0.335);
    let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
    let time = FilmTime {
        end: Tick::from_seconds(60.0),
        ..draft(&authored()).time().clone()
    };
    let source = Draft::new(SceneId::of(0, &scene, &time), scene, time, &folder).unwrap();
    let solid = rendom_solid::Solid::prepare_draft(&source).unwrap();
    let mut times = Vec::with_capacity(20);
    for pass in 0..21 {
        let draft = source.clone();
        let start = std::time::Instant::now();
        let snapshot = crate::perform(draft, &solid).unwrap();
        let elapsed = start.elapsed();
        let walk = snapshot.strike("crosses.ends").unwrap().seconds();
        assert!(walk >= 55.0, "walk only lasts {walk:.2} s");
        if pass > 0 {
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    eprintln!("60 s film: median {:?}, p95 {:?}, 20 repeats after warm-up", (times[9] + times[10]) / 2, times[18]);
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

fn scaled_actor_scene(hero_path: Option<&Path>, scale: f32) -> (Value, std::path::PathBuf, f32) {
    let (mut raw, mut folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(60.0);
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["objects"][1]["size"] = json!([60, 60, 0.2]);
    let mut half_height = 0.9835_f32;
    if let Some(path) = hero_path {
        folder = path.parent().unwrap().to_path_buf();
        let digest = rendom_mesh::digest(&rendom_mesh::Bytes::read(path).unwrap());
        half_height = 1.8135 * 0.5;
        raw["objects"][0]["build"] = json!({
            "kind": "mesh",
            "file": path.file_name().unwrap().to_str().unwrap(),
            "digest": digest,
        });
        raw["objects"][0]["yaw"] = json!(-90);
        raw["objects"][0]["size"] = json!([0.8867, 0.4488, 1.8135]);
    }
    raw["objects"][0]["class"] = json!("free");
    raw["objects"][0]["size_reason"] = json!("measured actor");
    for axis in 0..3 {
        let value = raw["objects"][0]["size"][axis].as_f64().unwrap() as f32 * scale;
        raw["objects"][0]["size"][axis] = json!(value);
    }
    raw["objects"][0]["at"][2] = json!(half_height * scale);
    (raw, folder, half_height * scale)
}

fn walk_rows(
    raw: &Value,
    folder: &Path,
) -> Result<(Vec<rendom_scene::Pose>, Tick), rendom_core::Error> {
    let draft = traveller_walk_draft(raw, folder);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let snapshot = crate::perform(draft, &solid)?;
    let film = snapshot.film();
    let actor = film.scene.object("body").unwrap();
    let end = snapshot.strike("crosses.ends").unwrap();
    let poses = (0..=end.0 + 4800)
        .step_by(rendom_scene::ROW_STEP.0 as usize)
        .map(|tick| film.pose_at(actor, Tick(tick)).unwrap())
        .collect();
    Ok((poses, end))
}

fn assert_steady_pelvis_speed(hero_path: Option<&Path>) {
    let label = if hero_path.is_some() { "hero" } else { "traveller" };
    let mut failures = Vec::new();
    for pace in [None, Some(0.8_f32), Some(1.2), Some(1.6)] {
        let (mut raw, folder, half_height) = scaled_actor_scene(hero_path, 1.0);
        raw["acts"][0]["to"] = json!([8.0, 0.0, half_height]);
        if let Some(speed) = pace {
            raw["acts"][0]["pace"] = json!(speed);
        }
        let (poses, end) = walk_rows(&raw, &folder).unwrap_or_else(|e| {
            panic!("{label} pace {pace:?} refused: {} {}", e.code, e.message)
        });
        let n = poses.len();
        let speeds: Vec<f32> = poses
            .windows(2)
            .map(|pair| {
                (pair[1].base.unwrap().place[0] - pair[0].base.unwrap().place[0]) * 120.0
            })
            .collect();
        let (from, to) = (n * 2 / 5, n * 3 / 5);
        let middle = &speeds[from..to];
        let mean = middle.iter().sum::<f32>() / middle.len() as f32;
        let low = middle.iter().copied().fold(f32::MAX, f32::min);
        let high = middle.iter().copied().fold(f32::MIN, f32::max);
        let z: Vec<f32> = poses[from..to]
            .iter()
            .map(|pose| pose.base.unwrap().place[2])
            .collect();
        let bob = z.iter().copied().fold(f32::MIN, f32::max)
            - z.iter().copied().fold(f32::MAX, f32::min);
        eprintln!(
            "steady {label} pace {pace:?}: {:.2} s, mean {mean:.3} m/s, low {low:.3}, high {high:.3}, bob {:.1} mm",
            end.seconds(),
            bob * 1000.0
        );
        if low < mean * 0.85 || high > mean * 1.15 {
            failures.push(format!(
                "{label} pace {pace:?}: steady forward speed [{low:.3}, {high:.3}] outside +/-15% of mean {mean:.3}"
            ));
        }
        if pace.is_none() && hero_path.is_none() && (low < 0.39 || high > 0.41) {
            failures.push(format!(
                "traveller default pace worse than main: [{low:.3}, {high:.3}], bob {:.1} mm",
                bob * 1000.0
            ));
        }
        if matches!(pace, Some(p) if p <= 1.21) && bob > 0.050 {
            failures.push(format!(
                "{label} pace {pace:?}: steady vertical bob {:.1} mm exceeds 50 mm",
                bob * 1000.0
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn pelvis_forward_speed_is_steady_across_paces() {
    assert_steady_pelvis_speed(None);
}

#[test]
#[ignore = "requires the read-only recorded hero asset in RENDOM_TEST_HERO"]
fn hero_pelvis_forward_speed_is_steady_across_paces() {
    let path = std::path::PathBuf::from(
        std::env::var_os("RENDOM_TEST_HERO").expect("set RENDOM_TEST_HERO to hero.glb"),
    );
    assert_steady_pelvis_speed(Some(&path));
}

fn assert_random_walks_stay_within_speed_limits(hero_path: Option<&Path>) {
    use rendom_core::math::{scale, sub};
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next_f32 = |lo: f32, hi: f32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        lo + (hi - lo) * ((seed >> 40) as f32 / 16777216.0)
    };
    let mut ok = 0usize;
    let mut refused = std::collections::BTreeMap::<String, usize>::new();
    let mut failures = Vec::new();
    for i in 0..400 {
        let use_hero = hero_path.filter(|_| i % 2 == 1);
        let (mut raw, folder, half_height) = scaled_actor_scene(use_hero, 1.0);
        let (dist, angle) = (next_f32(0.05, 7.0), next_f32(-3.14, 3.14));
        let to = [dist * angle.cos(), dist * angle.sin()];
        raw["acts"][0]["to"] = json!([to[0], to[1], half_height]);
        let pace = (i % 4 > 1).then(|| next_f32(0.3, 1.6));
        if let Some(speed) = pace {
            raw["acts"][0]["pace"] = json!(speed);
        }
        if i % 5 == 0 {
            raw["acts"][0]["by"] =
                json!([[next_f32(-2.0, 2.0), next_f32(-2.0, 2.0), half_height]]);
        }
        match walk_rows(&raw, &folder) {
            Ok((poses, _)) => {
                ok += 1;
                let mut worst_body = (0.0_f32, 0usize, [0.0_f32; 3]);
                let mut worst_foot = (0.0_f32, 0usize);
                for (row, pair) in poses.windows(2).enumerate() {
                    let delta = sub(pair[1].base.unwrap().place, pair[0].base.unwrap().place);
                    let velocity = scale(delta, 120.0);
                    let speed = crate::walk::length(velocity);
                    if speed > worst_body.0 {
                        worst_body = (speed, row, velocity);
                    }
                    for (a, b) in pair[0].goals.iter().zip(&pair[1].goals) {
                        if a.weight > 0.5 && b.weight > 0.5 {
                            let v = crate::walk::length(scale(sub(b.target, a.target), 120.0));
                            if v > worst_foot.0 {
                                worst_foot = (v, row);
                            }
                        }
                    }
                }
                if worst_body.0 > 3.5 || worst_foot.0 > 7.0 {
                    failures.push(format!(
                        "walk {i} {} {dist:.2}m@{:.0}deg pace {pace:?} by {}: body {:.2} m/s ({:?}) at {:.3}s, foot {:.2} m/s at {:.3}s",
                        if use_hero.is_some() { "hero" } else { "traveller" },
                        angle.to_degrees(),
                        i % 5 == 0,
                        worst_body.0,
                        worst_body.2,
                        worst_body.1 as f32 / 120.0,
                        worst_foot.0,
                        worst_foot.1 as f32 / 120.0,
                    ));
                }
            }
            Err(error) => {
                *refused.entry(error.code).or_default() += 1;
            }
        }
    }
    eprintln!("400 random walks: ok {ok}, refused {refused:?}, jumps {}", failures.len());
    assert!(ok >= 350, "too many random walks refused: ok {ok}, refused {refused:?}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn four_hundred_random_walks_stay_below_body_and_foot_speed_limits() {
    assert_random_walks_stay_within_speed_limits(None);
}

#[test]
#[ignore = "requires the read-only recorded hero asset in RENDOM_TEST_HERO"]
fn four_hundred_random_walks_with_hero_stay_below_body_and_foot_speed_limits() {
    let path = std::path::PathBuf::from(
        std::env::var_os("RENDOM_TEST_HERO").expect("set RENDOM_TEST_HERO to hero.glb"),
    );
    assert_random_walks_stay_within_speed_limits(Some(&path));
}

fn assert_scaled_bodies_stay_smooth(hero_path: Option<&Path>) {
    use rendom_core::math::{scale, sub};
    let base_height = if hero_path.is_some() { 1.8135_f32 } else { 1.967_f32 };
    let label = if hero_path.is_some() { "hero" } else { "traveller" };
    let mut failures = Vec::new();
    for target_height in [0.3_f32, 0.6, 1.0, base_height, 3.0, 4.5, 5.5, 7.0] {
        let k = target_height / base_height;
        let max_body_speed = 3.5 * k.max(0.5);
        for dist in [2.0_f32, 3.0, 5.0, 9.0, 15.0] {
            let (mut raw, folder, half_height) = scaled_actor_scene(hero_path, k);
            raw["acts"][0]["to"] = json!([dist, 0.0, half_height]);
            if let Ok((poses, _)) = walk_rows(&raw, &folder) {
                let mut worst = (0.0_f32, 0usize, [0.0_f32; 3]);
                for (row, pair) in poses.windows(2).enumerate() {
                    let vel = scale(sub(pair[1].base.unwrap().place, pair[0].base.unwrap().place), 120.0);
                    let speed = crate::walk::length(vel);
                    if speed > worst.0 {
                        worst = (speed, row, vel);
                    }
                }
                if worst.0 > max_body_speed {
                    failures.push(format!(
                        "{label} height {target_height:.2}m dist {dist}m: body {:.2} m/s ({:?}) at {:.3}s (limit {max_body_speed:.2})",
                        worst.0, worst.2, worst.1 as f32 / 120.0
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn scaled_traveller_from_thirty_centimetres_to_seven_metres_stays_smooth() {
    assert_scaled_bodies_stay_smooth(None);
}

#[test]
#[ignore = "requires the read-only recorded hero asset in RENDOM_TEST_HERO"]
fn scaled_hero_from_thirty_centimetres_to_seven_metres_stays_smooth() {
    let path = std::path::PathBuf::from(
        std::env::var_os("RENDOM_TEST_HERO").expect("set RENDOM_TEST_HERO to hero.glb"),
    );
    assert_scaled_bodies_stay_smooth(Some(&path));
}

#[test]
fn very_short_walks_never_throw_the_foot_or_body() {
    use rendom_core::math::{scale, sub};
    let mut failures = Vec::new();
    for metres in [0.002_f32, 0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.50, 0.80] {
        for pace in [None, Some(0.8_f32), Some(1.2)] {
            let (mut raw, folder, half_height) = scaled_actor_scene(None, 1.0);
            raw["acts"][0]["to"] = json!([metres, 0.0, half_height]);
            if let Some(speed) = pace {
                raw["acts"][0]["pace"] = json!(speed);
            }
            if let Ok((poses, _)) = walk_rows(&raw, &folder) {
                let mut worst_body = 0.0_f32;
                let mut worst_foot = 0.0_f32;
                for pair in poses.windows(2) {
                    let bv = crate::walk::length(scale(
                        sub(pair[1].base.unwrap().place, pair[0].base.unwrap().place),
                        120.0,
                    ));
                    worst_body = worst_body.max(bv);
                    for (a, b) in pair[0].goals.iter().zip(&pair[1].goals) {
                        if a.weight > 0.5 && b.weight > 0.5 {
                            let fv = crate::walk::length(scale(sub(b.target, a.target), 120.0));
                            worst_foot = worst_foot.max(fv);
                        }
                    }
                }
                if worst_body > 3.5 || worst_foot > 5.0 {
                    failures.push(format!(
                        "short {metres}m pace {pace:?}: body {worst_body:.2} m/s, foot {worst_foot:.2} m/s"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn flat_traveller_rig(extra_objects: Vec<Value>) -> (Draft, crate::WalkProfile) {
    let (mut raw, folder) = traveller_walk_scene();
    raw["shots"][0]["to"] = json!(30.0);
    raw["objects"].as_array_mut().unwrap().truncate(2);
    raw["objects"][1]["size"] = json!([30, 30, 0.2]);
    raw["objects"].as_array_mut().unwrap().extend(extra_objects);
    let draft = traveller_walk_draft(&raw, &folder);
    let actor = draft.scene().object("body").unwrap();
    let body = draft
        .body_at(actor, &draft.time().strikes, Tick(0), None)
        .unwrap();
    let profile = crate::WalkProfile::from_mesh(
        rendom_mesh::Mesh::read(&folder.join("traveller_far.glb")).unwrap(),
        body.space().unwrap(),
        ["foot_l", "foot_r"].map(|s| Name::new(s).unwrap()),
    )
    .unwrap()
    .unwrap();
    (draft, profile)
}

#[test]
fn saved_footstep_state_ignores_start_world_changes() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let run_walk = |start_draft: &Draft,
                    reopen_draft: Option<(&Draft, usize)>,
                    profile: &crate::WalkProfile|
     -> Vec<crate::StepPose> {
        let bodies_of = |d: &Draft| {
            d.scene()
                .objects
                .iter()
                .map(|o| d.body_at(o, &d.time().strikes, Tick(0), None).unwrap())
                .collect::<Vec<_>>()
        };
        let solid = rendom_solid::Solid::prepare_draft(start_draft).unwrap();
        let bodies = bodies_of(start_draft);
        let base = bodies[0].pose.base.unwrap();
        let actor = start_draft.scene().object("body").unwrap();
        let world = |_: Tick| solid.at_draft(start_draft, &bodies);
        let w0 = world(Tick(0)).unwrap();
        let pts = [[0.0, 0.0, 0.9835], [5.0, 0.0, 0.9835]];
        let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &pts, 1.2).unwrap();
        let (plan, mut state) = profile
            .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w0)
            .unwrap();
        let (reopen, switch_after) = reopen_draft.unwrap_or((start_draft, usize::MAX));
        let solid2 = rendom_solid::Solid::prepare_draft(reopen).unwrap();
        let bodies2 = bodies_of(reopen);
        let world2 = |_: Tick| solid2.at_draft(reopen, &bodies2);
        let w2 = world2(Tick(0)).unwrap();
        let (plan2, _) = profile
            .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w2)
            .unwrap();
        let mut out = Vec::new();
        let mut step_n = 0;
        loop {
            let use_reopen = reopen_draft.is_some() && step_n >= switch_after;
            let step = if use_reopen {
                plan2.step(&mut state, snap, world2).unwrap()
            } else {
                plan.step(&mut state, snap, world).unwrap()
            };
            let Some(step) = step else {
                break;
            };
            if reopen_draft.is_some() {
                let bytes = serde_json::to_vec(&(&state, &step)).unwrap();
                let (reopened, reopened_step): (crate::FootstepState, crate::WalkStep) =
                    serde_json::from_slice(&bytes).unwrap();
                state = reopened;
                out.extend(reopened_step.poses);
            } else {
                out.extend(step.poses);
            }
            step_n += 1;
        }
        out.extend(if reopen_draft.is_some() {
            plan2.finish(&mut state)
        } else {
            plan.finish(&mut state)
        });
        out
    };

    let (clean, profile) = flat_traveller_rig(vec![]);
    let baseline = run_walk(&clean, None, &profile);

    // Once the actor has cleared the start area, a 10 cm plate placed behind them
    // must not alter any resumed row even when querying the changed world.
    let (with_plate, _) = flat_traveller_rig(vec![json!({
        "name": "plate", "class": "free", "size_reason": "probe",
        "at": [0.0, 0.0, 0.05], "size": [0.8, 0.8, 0.1],
        "look": "dark_floor", "build": {"kind": "solid"}
    })]);
    let resumed_plate = run_walk(&clean, Some((&with_plate, 3)), &profile);
    assert_eq!(baseline, resumed_plate, "plate at start changed resumed rows");

    // A cart placed beside the start after step 0 must not alter any resumed row
    // even when querying the changed world.
    for y in [0.72_f32, -0.72] {
        let (with_cart, _) = flat_traveller_rig(vec![json!({
            "name": "cart", "class": "free", "size_reason": "probe",
            "at": [0.0, y, 1.0], "size": [0.6, 0.1, 1.2],
            "look": "dark_floor", "build": {"kind": "solid"}
        })]);
        let resumed_cart = run_walk(&clean, Some((&with_cart, 1)), &profile);
        assert_eq!(baseline, resumed_cart, "cart at y={y} changed resumed rows");
    }
}

#[test]
fn public_walk_path_turns_smoothly_without_snapping() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    for (label, pts) in [
        ("straight on", vec![[0.0, 0.0, 0.9835], [3.0, 0.0, 0.9835]]),
        ("goal behind", vec![[0.0, 0.0, 0.9835], [-3.0, 0.0, 0.9835]]),
        (
            "there and back",
            vec![[0.0, 0.0, 0.9835], [2.0, 0.0, 0.9835], [0.0, 0.0, 0.9835]],
        ),
        (
            "right angle",
            vec![[0.0, 0.0, 0.9835], [2.0, 0.0, 0.9835], [2.0, 2.0, 0.9835]],
        ),
    ] {
        let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &pts, 0.8).unwrap();
        let (plan, mut state) = profile
            .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w0)
            .unwrap();
        let mut rows = Vec::new();
        while let Some(step) = plan.step(&mut state, snap, world).unwrap() {
            let lead = crate::swing::signed_yaw_delta(state.feet_direction(), state.body_direction())
                .abs()
                .to_degrees();
            assert!(lead <= 30.1, "{label}: body led feet by {lead:.2} deg");
            rows.extend(step.poses);
        }
        rows.extend(plan.finish(&mut state));
        let mut worst_deg = 0.0_f32;
        for pair in rows.windows(2) {
            let d = (0..4)
                .map(|i| pair[0].base.turn[i] * pair[1].base.turn[i])
                .sum::<f32>()
                .abs()
                .min(1.0);
            worst_deg = worst_deg.max((2.0 * d.acos()).to_degrees());
        }
        assert!(
            worst_deg < 1.5,
            "{label}: heading turned {worst_deg:.2} deg in one 1/120 s row"
        );
    }
}

#[test]
fn changing_goal_from_a_moving_pose_is_continuous() {
    use rendom_core::math::{dot, scale, sub};
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let pts = [[0.0, 0.0, 0.9835], [5.0, 0.0, 0.9835]];
    let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &pts, 1.2).unwrap();
    let (plan, mut state) = profile
        .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    let mut rows = Vec::new();
    while let Some(step) = plan.step(&mut state, snap, world).unwrap() {
        rows.extend(step.poses);
    }
    let at = rows
        .iter()
        .position(|p| p.tick >= Tick::from_seconds(2.0))
        .unwrap();
    let now = &rows[at];
    let prev = &rows[at - 1];
    let velocity = scale(
        sub(now.base.place, prev.base.place),
        1.0 / (now.tick - prev.tick).seconds() as f32,
    );
    let p = now.base.place;
    let custom_knobs = crate::WalkKnobs {
        crouch: Some(0.03),
        turn_rate: 22.0,
        body_lead: 18.0,
        reaim_limit: 0.45,
        toe_clearance: 0.025,
        ..Default::default()
    };
    let redirect = crate::WalkPath::new(now.tick, &[p, [p[0] + 2.0, 1.0, p[2]]], 1.2).unwrap();
    let (new_plan, mut new_state) = profile
        .prepare_steps_from_pose(
            &redirect,
            now,
            velocity,
            actor.body(),
            actor.id(),
            &w0,
            custom_knobs,
        )
        .unwrap();
    assert_eq!(new_state.knobs(), custom_knobs);
    let first_step = new_plan.step(&mut new_state, snap, world).unwrap().unwrap();
    assert_eq!(new_state.knobs(), custom_knobs);
    let next = &first_step.poses[0];
    assert!(
        next.base.clips[1].weight > 0.9,
        "walk clip weight dropped: {:?}",
        next.base.clips
    );
    for side in 0..2 {
        assert!(
            next.goals[side].weight > 0.99,
            "foot {side} weight dropped to {}",
            next.goals[side].weight
        );
        let d = sub(next.goals[side].target, now.goals[side].target);
        let jump_mm = dot(d, d).sqrt() * 1000.0;
        assert!(
            jump_mm < 35.0,
            "foot {side} target jumped {jump_mm:.1} mm on goal change"
        );
    }
    let dt = (next.tick - now.tick).seconds() as f32;
    let speed = crate::walk::length(sub(next.base.place, now.base.place)) / dt;
    assert!(speed > 0.7, "body speed dropped to {speed:.3} m/s");
}

#[test]
fn direct_step_input_walks_turns_and_stops_without_a_route() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    let mut last_phase = f32::NEG_INFINITY;
    let commands = [
        ([0.24, 0.0, 0.0], [1.0, 0.0, 0.0], 0.48, 1.8, false),
        ([0.48, 0.12, 0.0], [0.94, 0.34, 0.0], 0.50, 2.0, false),
        ([0.44, 0.24, 0.0], [0.76, 0.65, 0.0], 0.52, 1.9, false),
        ([0.34, 0.34, 0.0], [0.70, 0.71, 0.0], 0.50, 1.7, true),
        ([0.0, 0.0, 0.0], [0.70, 0.71, 0.0], 0.50, 1.7, true),
    ];
    for (delta, dir, stride, cadence, stop) in commands {
        let prev_feet = state.feet_direction();
        let input = crate::StepInput {
            place: rendom_core::math::add(state.place(), delta),
            direction: dir,
            speed: if stop { 0.0 } else { stride * cadence },
            stride,
            cadence,
            stop,
        };
        let step = profile.step(&mut state, input, snap, world).unwrap();
        let foot_turn = crate::swing::signed_yaw_delta(prev_feet, state.feet_direction())
            .abs()
            .to_degrees();
        let lead = crate::swing::signed_yaw_delta(state.feet_direction(), state.body_direction())
            .abs()
            .to_degrees();
        assert!(foot_turn <= 30.1, "foot turned {foot_turn:.2} deg in one step");
        assert!(lead <= 30.1, "body led feet by {lead:.2} deg");
        for pose in &step.poses {
            let phase = pose.base.clips[1].time;
            assert!(
                phase >= last_phase - 1e-4,
                "clip phase jumped backwards from {last_phase} to {phase}"
            );
            last_phase = phase;
        }
    }
    assert!(state.is_stopped());
    assert!(!profile.finish(&mut state).is_empty());
}

#[test]
fn swing_reaim_succeeds_before_sixty_percent_and_locks_after() {
    use rendom_core::math::sub;
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    let first = crate::StepInput {
        place: [0.35, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    profile.step(&mut state, first, snap, world).unwrap();

    let before = state.clone();
    let straight = crate::StepInput {
        place: [before.place()[0] + 0.45, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    let step = profile.step(&mut state, straight, snap, world).unwrap();
    let lift = step.lift_off();
    let land = step.touchdown();
    let early = snap(lift + Tick(((land - lift).0 as f32 * 0.30) as i64));
    let late = snap(lift + Tick(((land - lift).0 as f32 * 0.70) as i64));
    assert!(step.can_reaim_at(early));
    assert!(!step.can_reaim_at(late));

    let shifted = crate::StepInput {
        place: [before.place()[0] + 0.42, 0.16, base.place[2]],
        direction: [0.94, 0.34, 0.0],
        ..straight
    };
    let (reaimed_state, reaimed) = profile
        .reaim_step(&before, &step, early, shifted, snap, world)
        .unwrap()
        .expect("re-aim at 30% must succeed");
    assert!(
        (reaimed.place()[1] - step.place()[1]).abs() > 0.08,
        "re-aimed landing did not move laterally: {:?} vs {:?}",
        reaimed.place(),
        step.place()
    );
    let orig_prefix: Vec<_> = step.poses.iter().filter(|p| p.tick <= early).collect();
    let new_prefix: Vec<_> = reaimed.poses.iter().filter(|p| p.tick <= early).collect();
    assert_eq!(orig_prefix, new_prefix);
    let split = reaimed.poses.iter().position(|p| p.tick == early).unwrap();
    let a = &reaimed.poses[split];
    let b = &reaimed.poses[split + 1];
    let dt = (b.tick - a.tick).seconds() as f32;
    assert!(crate::walk::length(sub(b.base.place, a.base.place)) / dt < 3.0);
    assert!(reaimed_state.place()[1] > 0.10);

    // Past 60%, re-aiming returns None (landing is fixed).
    assert!(
        profile
            .reaim_step(&before, &step, late, shifted, snap, world)
            .unwrap()
            .is_none()
    );

    // Custom `reaim_limit` knob (0.25) locks even at 30%.
    let mut strict_before = before.clone();
    strict_before
        .set_knobs(crate::WalkKnobs {
            reaim_limit: 0.25,
            ..Default::default()
        })
        .unwrap();
    assert!(
        profile
            .reaim_step(&strict_before, &step, early, shifted, snap, world)
            .unwrap()
            .is_none()
    );
}

#[test]
fn walk_knobs_shape_scene_walks_and_reject_invalid_values() {
    let (mut base_raw, folder) = traveller_walk_scene();
    base_raw["shots"][0]["to"] = json!(30.0);
    base_raw["objects"].as_array_mut().unwrap().truncate(2);
    base_raw["objects"][1]["size"] = json!([20, 20, 0.2]);
    base_raw["acts"][0]["to"] = json!([4.0, 0.0, 0.9835]);
    base_raw["acts"][0]["pace"] = json!(1.2);

    // Crouch knob visibly changes mid-walk pelvis height.
    let mut upright = base_raw.clone();
    upright["acts"][0]["crouch"] = json!(0.0);
    let mut crouched = base_raw.clone();
    crouched["acts"][0]["crouch"] = json!(0.045);
    let (up_poses, _) = walk_rows(&upright, &folder).unwrap();
    let (low_poses, _) = walk_rows(&crouched, &folder).unwrap();
    let mid_z = |poses: &[rendom_scene::Pose]| {
        let mid = poses.len() / 2;
        poses[mid].base.unwrap().place[2]
    };
    assert!(
        mid_z(&up_poses) - mid_z(&low_poses) > 0.02,
        "crouch knob had no effect: upright {:.4} vs crouched {:.4}",
        mid_z(&up_poses),
        mid_z(&low_poses)
    );

    // Stride and cadence knobs change the step count.
    let mut short_steps = base_raw.clone();
    short_steps["acts"][0]["stride"] = json!(0.40);
    short_steps["acts"][0]["cadence"] = json!(2.0);
    short_steps["acts"][0].as_object_mut().unwrap().remove("pace");
    let mut long_steps = base_raw.clone();
    long_steps["acts"][0]["stride"] = json!(0.60);
    long_steps["acts"][0]["cadence"] = json!(1.6);
    long_steps["acts"][0].as_object_mut().unwrap().remove("pace");
    let step_count = |raw: &Value| {
        let draft = traveller_walk_draft(raw, &folder);
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        crate::perform(draft, &solid)
            .unwrap()
            .events("body.step")
            .unwrap()
            .len()
    };
    assert!(step_count(&short_steps) > step_count(&long_steps));

    // Turn-rate knob changes the number of in-place turning steps on a 180-degree reversal.
    let mut turn_fast = base_raw.clone();
    turn_fast["acts"][0]["to"] = json!([-2.0, 0.0, 0.9835]);
    turn_fast["acts"][0]["pace"] = json!(0.5);
    turn_fast["acts"][0]["turn_rate"] = json!(30.0);
    turn_fast["acts"][0]["body_lead"] = json!(30.0);
    let mut turn_slow = turn_fast.clone();
    turn_slow["acts"][0]["turn_rate"] = json!(15.0);
    turn_slow["acts"][0]["body_lead"] = json!(15.0);
    assert!(step_count(&turn_slow) > step_count(&turn_fast));

    // Toe-clearance and reaim_limit knobs are accepted and round-trip cleanly.
    let mut tuned = base_raw.clone();
    tuned["acts"][0]["toe_clearance"] = json!(0.025);
    tuned["acts"][0]["reaim_limit"] = json!(0.5);
    assert!(walk_rows(&tuned, &folder).is_ok());

    // Invalid knob values are refused at scene validation with act.bad_walk.
    for (key, value) in [
        ("stride", json!(-0.2)),
        ("cadence", json!(0.0)),
        ("crouch", json!(0.8)),
        ("turn_rate", json!(120.0)),
        ("body_lead", json!(-5.0)),
        ("reaim_limit", json!(1.5)),
        ("toe_clearance", json!(-0.01)),
    ] {
        let mut bad = base_raw.clone();
        bad["acts"][0][key] = value;
        let err = Scene::read("scene.json", &bad.to_string()).unwrap_err();
        assert_eq!(err.code, "act.bad_walk", "knob {key} should refuse");
    }
}

#[test]
fn direct_and_resumed_steps_refuse_missing_standing_support() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    // Floor split into two separate slabs: slab A at x in [-1, 0.55], slab B at x in [0.55, 6].
    let make_rig = |keep_slab_a: bool| {
        let (mut raw, folder) = traveller_walk_scene();
        raw["shots"][0]["to"] = json!(15.0);
        raw["objects"].as_array_mut().unwrap().truncate(1);
        if keep_slab_a {
            raw["objects"].as_array_mut().unwrap().push(json!({
                "name": "slab_a", "class": "stage", "size": [1.55, 10.0, 0.2],
                "at": [-0.225, 0.0, -0.1], "look": "dark_floor", "build": {"kind": "solid"}
            }));
        }
        raw["objects"].as_array_mut().unwrap().push(json!({
            "name": "slab_b", "class": "stage", "size": [6.0, 10.0, 0.2],
            "at": [3.55, 0.0, -0.1], "look": "dark_floor", "build": {"kind": "solid"}
        }));
        let draft = traveller_walk_draft(&raw, &folder);
        let actor = draft.scene().object("body").unwrap();
        let body = draft.body_at(actor, &draft.time().strikes, Tick(0), None).unwrap();
        let profile = crate::WalkProfile::from_mesh(
            rendom_mesh::Mesh::read(&folder.join("traveller_far.glb")).unwrap(),
            body.space().unwrap(),
            ["foot_l", "foot_r"].map(|s| Name::new(s).unwrap()),
        )
        .unwrap()
        .unwrap();
        (draft, profile)
    };
    let bodies_of = |d: &Draft| {
        d.scene()
            .objects
            .iter()
            .map(|o| d.body_at(o, &d.time().strikes, Tick(0), None).unwrap())
            .collect::<Vec<_>>()
    };

    let (full_draft, profile) = make_rig(true);
    let (missing_draft, _) = make_rig(false);
    let solid_full = rendom_solid::Solid::prepare_draft(&full_draft).unwrap();
    let solid_missing = rendom_solid::Solid::prepare_draft(&missing_draft).unwrap();
    let b_full = bodies_of(&full_draft);
    let b_missing = bodies_of(&missing_draft);
    let actor = full_draft.scene().object("body").unwrap();
    let base = b_full[0].pose.base.unwrap();
    let w_full = solid_full.at_draft(&full_draft, &b_full).unwrap();

    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w_full)
        .unwrap();
    // Step 0 lands foot_1 on slab_b (x ~ 0.65), while standing foot_0 remains on slab_a (x ~ 0.0).
    let step0 = crate::StepInput {
        place: [0.30, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    // Direct step: removing slab_a under the standing foot must be refused with act.moving_support.
    let err = profile
        .step(&mut state, step0, snap, |_| {
            solid_missing.at_draft(&missing_draft, &b_missing)
        })
        .unwrap_err();
    assert_eq!(err.code, "act.moving_support");

    // Resumed StepPlan::step: removing the standing slab after save/reload must also refuse.
    let pts = [[0.0, 0.0, base.place[2]], [3.0, 0.0, base.place[2]]];
    let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &pts, 0.8).unwrap();
    let (plan, saved) = profile
        .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w_full)
        .unwrap();
    let bytes = serde_json::to_vec(&saved).unwrap();
    let mut resumed: crate::FootstepState = serde_json::from_slice(&bytes).unwrap();
    let err = plan
        .step(&mut resumed, snap, |_| {
            solid_missing.at_draft(&missing_draft, &b_missing)
        })
        .unwrap_err();
    assert_eq!(err.code, "act.moving_support");

    // Resumed StepPlan::step: a plate rising into the standing sole must refuse with act.support_intrusion.
    let (intruded, _) = flat_traveller_rig(vec![json!({
        "name": "plate", "class": "free", "size_reason": "probe",
        "at": [0.0, 0.0, 0.05], "size": [0.8, 0.8, 0.1],
        "look": "dark_floor", "build": {"kind": "solid"}
    })]);
    let solid_in = rendom_solid::Solid::prepare_draft(&intruded).unwrap();
    let b_in = bodies_of(&intruded);
    let (clean, clean_profile) = flat_traveller_rig(vec![]);
    let solid_c = rendom_solid::Solid::prepare_draft(&clean).unwrap();
    let b_c = bodies_of(&clean);
    let w_c = solid_c.at_draft(&clean, &b_c).unwrap();
    let clean_actor = clean.scene().object("body").unwrap();
    let clean_base = b_c[0].pose.base.unwrap();
    let (clean_plan, clean_saved) = clean_profile
        .prepare_steps(&walk, Tick(0), clean_base, clean_actor.body(), clean_actor.id(), &w_c)
        .unwrap();
    let mut clean_resumed: crate::FootstepState =
        serde_json::from_slice(&serde_json::to_vec(&clean_saved).unwrap()).unwrap();
    let err = clean_plan
        .step(&mut clean_resumed, snap, |_| solid_in.at_draft(&intruded, &b_in))
        .unwrap_err();
    assert_eq!(err.code, "act.support_intrusion");
}

#[test]
fn mid_swing_checkpoint_round_trips_redirects_and_matches_live_steering() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let custom_knobs = crate::WalkKnobs {
        crouch: Some(0.03),
        turn_rate: 25.0,
        body_lead: 20.0,
        reaim_limit: 0.60,
        toe_clearance: 0.022,
        ..Default::default()
    };

    let mut live_state = profile
        .start_standing_with_knobs(Tick(0), base, actor.body(), actor.id(), &w0, custom_knobs)
        .unwrap();
    let step0_in = crate::StepInput {
        place: [0.30, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    profile.step(&mut live_state, step0_in, snap, world).unwrap();

    let before = live_state.clone();
    let step1_in = crate::StepInput {
        place: [before.place()[0] + 0.44, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    let step1 = profile.step(&mut live_state, step1_in, snap, world).unwrap();
    let at30 = snap(
        step1.lift_off()
            + Tick(((step1.touchdown() - step1.lift_off()).0 as f32 * 0.30) as i64),
    );
    let redirect_in = crate::StepInput {
        place: [before.place()[0] + 0.46, 0.16, base.place[2]],
        direction: [0.94, 0.34, 0.0],
        ..step1_in
    };

    // Uninterrupted live steering path.
    let (mut live_after, live_reaimed) = profile
        .reaim_step(&before, &step1, at30, redirect_in, snap, world)
        .unwrap()
        .expect("live re-aim at 30% must succeed");
    assert_eq!(live_after.knobs(), custom_knobs);
    let mut live_rows: Vec<crate::StepPose> = live_reaimed
        .poses
        .iter()
        .filter(|p| p.tick > at30)
        .cloned()
        .collect();
    let follow_up = [
        crate::StepInput {
            place: [live_after.place()[0] + 0.44, live_after.place()[1] + 0.14, base.place[2]],
            direction: [0.95, 0.31, 0.0],
            speed: 0.0,
            stride: 0.45,
            cadence: 1.8,
            stop: true,
        },
        crate::StepInput {
            place: [live_after.place()[0] + 0.44, live_after.place()[1] + 0.14, base.place[2]],
            direction: [0.95, 0.31, 0.0],
            speed: 0.0,
            stride: 0.45,
            cadence: 1.8,
            stop: true,
        },
    ];
    for cmd in follow_up {
        let s = profile.step(&mut live_after, cmd, snap, world).unwrap();
        live_rows.extend(s.poses);
    }
    live_rows.extend(profile.finish(&mut live_after));

    // Checkpointed path: save at 30%, reload, redirect, save again, reload, continue.
    let cp = crate::WalkCheckpoint {
        before,
        active: step1,
        at: at30,
        after: live_state,
    };
    assert!(cp.can_reaim());
    let cp_loaded: crate::WalkCheckpoint =
        serde_json::from_slice(&serde_json::to_vec(&cp).unwrap()).unwrap();
    let cp_redirected = profile
        .reaim_checkpoint(&cp_loaded, redirect_in, snap, world)
        .unwrap()
        .expect("checkpoint re-aim at 30% must succeed");
    let mut cp_reloaded: crate::WalkCheckpoint =
        serde_json::from_slice(&serde_json::to_vec(&cp_redirected).unwrap()).unwrap();
    assert_eq!(cp_reloaded.after.knobs(), custom_knobs);
    let mut saved_rows = cp_reloaded.remaining_poses();
    for cmd in follow_up {
        let s = profile
            .step(&mut cp_reloaded.after, cmd, snap, world)
            .unwrap();
        saved_rows.extend(s.poses);
    }
    saved_rows.extend(profile.finish(&mut cp_reloaded.after));

    assert_eq!(saved_rows.len(), live_rows.len());
    assert_eq!(saved_rows, live_rows);
}

#[test]
fn double_swing_reaim_preserves_phase_ankle_position_and_angular_speed() {
    use rendom_core::math::sub;
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    let first = crate::StepInput {
        place: [0.25, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    profile.step(&mut state, first, snap, world).unwrap();

    let before = state.clone();
    let initial = crate::StepInput {
        place: [before.place()[0] + 0.38, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    let step0 = profile.step(&mut state, initial, snap, world).unwrap();
    let t1 = snap(
        step0.lift_off()
            + Tick(((step0.touchdown() - step0.lift_off()).0 as f32 * 0.25) as i64),
    );
    // First redirect extends the target farther forward and sideways, extending touchdown.
    let target1 = crate::StepInput {
        place: [before.place()[0] + 0.52, 0.14, base.place[2]],
        direction: [0.95, 0.30, 0.0],
        ..initial
    };
    let (_, step1) = profile
        .reaim_step(&before, &step0, t1, target1, snap, world)
        .unwrap()
        .expect("first redirect at 25% must succeed");
    let t2 = snap(
        step1.lift_off()
            + Tick(((step1.touchdown() - step1.lift_off()).0 as f32 * 0.45) as i64),
    );
    let target2 = crate::StepInput {
        place: [before.place()[0] + 0.48, -0.08, base.place[2]],
        direction: [0.97, -0.22, 0.0],
        ..initial
    };
    let (_, step2) = profile
        .reaim_step(&before, &step1, t2, target2, snap, world)
        .unwrap()
        .expect("second redirect at 45% must succeed");

    // Check foot linear speed and angular speed across every consecutive row (including both splices).
    let foot_idx = (step2.foot() - 1) as usize;
    for pair in step2.poses.windows(2) {
        let dt = (pair[1].tick - pair[0].tick).seconds() as f32;
        let a = &pair[0].goals[foot_idx];
        let b = &pair[1].goals[foot_idx];
        let lin_speed = crate::walk::length(sub(b.target, a.target)) / dt;
        assert!(
            lin_speed < 5.0,
            "foot linear jump {lin_speed:.2} m/s at {:.4}s (splices {:.4}s, {:.4}s)",
            pair[1].tick.seconds(),
            t1.seconds(),
            t2.seconds()
        );
        let qa = a.turn.unwrap();
        let qb = b.turn.unwrap();
        let d = (0..4).map(|k| qa[k] * qb[k]).sum::<f32>().abs().min(1.0);
        let ang_speed = 2.0 * d.acos() / dt;
        assert!(
            ang_speed < 12.0,
            "foot angular jump {ang_speed:.2} rad/s at {:.4}s (splices {:.4}s, {:.4}s)",
            pair[1].tick.seconds(),
            t1.seconds(),
            t2.seconds()
        );
    }
}

#[test]
fn reaim_refuses_ticks_outside_active_swing_even_at_full_limit() {
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();

    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    state
        .set_knobs(crate::WalkKnobs {
            reaim_limit: 1.0,
            ..Default::default()
        })
        .unwrap();
    let before = state.clone();
    let input = crate::StepInput {
        place: [0.25, 0.0, base.place[2]],
        direction: [1.0, 0.0, 0.0],
        speed: 0.8,
        stride: 0.45,
        cadence: 1.8,
        stop: false,
    };
    let step = profile.step(&mut state, input, snap, world).unwrap();
    for outside in [
        step.lift_off() - rendom_scene::ROW_STEP,
        step.touchdown(),
        step.touchdown() + rendom_scene::ROW_STEP,
    ] {
        assert!(
            !step.can_reaim_at(outside),
            "tick {} outside active swing [{}, {}) must not be re-aimable",
            outside.0,
            step.lift_off().0,
            step.touchdown().0
        );
        let err = profile
            .reaim_step(&before, &step, outside, input, snap, world)
            .unwrap_err();
        assert_eq!(err.code, "act.outside_swing");
    }
}

#[test]
fn walk_knobs_refuse_beyond_effective_limits_and_lift_toe_clearance() {
    let (mut base_raw, folder) = traveller_walk_scene();
    base_raw["shots"][0]["to"] = json!(15.0);
    base_raw["objects"].as_array_mut().unwrap().truncate(2);
    base_raw["objects"][1]["size"] = json!([20, 20, 0.2]);
    base_raw["acts"][0]["to"] = json!([3.0, 0.0, 0.9835]);
    base_raw["acts"][0]["pace"] = json!(0.8);

    // Cadence 0.1 must be refused (not silently clamped to 0.4).
    let mut slow_cadence = base_raw.clone();
    slow_cadence["acts"][0]["cadence"] = json!(0.1);
    let err = Scene::read("scene.json", &slow_cadence.to_string()).unwrap_err();
    assert_eq!(err.code, "act.bad_walk");

    // Crouch 0.40 exceeds 0.25 * body_scale (~0.25 m) and must be refused with the limit named.
    let mut deep_crouch = base_raw.clone();
    deep_crouch["acts"][0]["crouch"] = json!(0.40);
    let err = walk_rows(&deep_crouch, &folder).unwrap_err();
    assert_eq!(err.code, "act.bad_walk");
    assert!(
        err.message.contains("limit"),
        "missing effective limit in error: {}",
        err.message
    );

    // Direct StepInput and live StepPlan::step refuse out-of-range stride/cadence/crouch
    // and honor mid-walk state.set_knobs() updates.
    let snap = |t: Tick| Tick(((t.0 + 200) / 400) * 400);
    let (draft, profile) = flat_traveller_rig(vec![]);
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    let bodies: Vec<_> = draft
        .scene()
        .objects
        .iter()
        .map(|o| draft.body_at(o, &draft.time().strikes, Tick(0), None).unwrap())
        .collect();
    let base = bodies[0].pose.base.unwrap();
    let actor = draft.scene().object("body").unwrap();
    let world = |_: Tick| solid.at_draft(&draft, &bodies);
    let w0 = world(Tick(0)).unwrap();
    let mut state = profile
        .start_standing(Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    let err = profile
        .step(
            &mut state,
            crate::StepInput {
                place: [0.3, 0.0, base.place[2]],
                direction: [1.0, 0.0, 0.0],
                speed: 0.8,
                stride: profile.max_stride() + 0.20,
                cadence: 1.5,
                stop: false,
            },
            snap,
            world,
        )
        .unwrap_err();
    assert_eq!(err.code, "act.bad_walk");
    let err = profile
        .step(
            &mut state,
            crate::StepInput {
                place: [0.3, 0.0, base.place[2]],
                direction: [1.0, 0.0, 0.0],
                speed: 0.8,
                stride: 0.45,
                cadence: 0.2,
                stop: false,
            },
            snap,
            world,
        )
        .unwrap_err();
    assert_eq!(err.code, "act.bad_walk");
    let err = profile
        .step(
            &mut state,
            crate::StepInput {
                place: [0.3, 0.0, base.place[2]],
                direction: [1.0, 0.0, 0.0],
                speed: 0.8,
                stride: 0.45,
                cadence: profile.max_cadence() + 0.5,
                stop: false,
            },
            snap,
            world,
        )
        .unwrap_err();
    assert_eq!(err.code, "act.pace_too_fast");

    // Changing knobs on FootstepState immediately changes StepPlan's next step.
    let pts = [[0.0, 0.0, base.place[2]], [4.0, 0.0, base.place[2]]];
    let walk = crate::WalkPath::new(Tick::from_seconds(0.18), &pts, 0.8).unwrap();
    let (plan, mut plan_state) = profile
        .prepare_steps(&walk, Tick(0), base, actor.body(), actor.id(), &w0)
        .unwrap();
    plan_state
        .set_knobs(crate::WalkKnobs {
            stride: Some(0.36),
            cadence: Some(2.0),
            ..Default::default()
        })
        .unwrap();
    let _ = plan.step(&mut plan_state, snap, world).unwrap().unwrap();
    assert!((plan_state.stride() - 0.36).abs() < 1e-4);
    assert!((plan_state.cadence() - 2.0).abs() < 1e-4);

    // Toe clearance measurably lifts the swinging foot over a raised step.
    let (mut step_raw, folder) = traveller_walk_scene();
    step_raw["acts"][0]["toe_clearance"] = json!(0.008);
    let (low_poses, _) = walk_rows(&step_raw, &folder).unwrap();
    step_raw["acts"][0]["toe_clearance"] = json!(0.045);
    let (high_poses, _) = walk_rows(&step_raw, &folder).unwrap();
    let max_foot_z = |poses: &[rendom_scene::Pose]| {
        poses
            .iter()
            .flat_map(|p| p.goals.iter().map(|g| g.target[2]))
            .fold(0.0_f32, f32::max)
    };
    assert!(
        max_foot_z(&high_poses) - max_foot_z(&low_poses) > 0.015,
        "toe_clearance did not raise swing apex: low {:.4} vs high {:.4}",
        max_foot_z(&low_poses),
        max_foot_z(&high_poses)
    );
}
