use super::*;
use rendom_core::FilmTime;
use rendom_scene::{Draft, Scene, SceneId, Snapshot};
use rendom_solid::Solid;
use serde_json::{Value as Json, json};
use std::path::Path;

const GUIDE: &str = include_str!("../../../docs/guide/film-scripts.md");

fn example(tag: &str) -> &'static str {
    let source = GUIDE.split_once(&format!("```{tag}")).unwrap().1;
    source.split_once("```").unwrap().0.trim()
}

fn draft() -> Draft {
    let scene = Scene::read("scene.json", example("json scene")).unwrap();
    let time = FilmTime::read("time.json", example("json time")).unwrap();
    Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new(".")).unwrap()
}

fn run(machine: &Vm, text: &str) -> Result<Snapshot, Error> {
    let draft = draft();
    let solid = Solid::prepare_draft(&draft)?;
    let mut play = Play::new(draft, &solid)?;
    machine.film_script(
        &Source {
            api: 1,
            file: "arrival.luau",
            text,
        },
        &mut play,
    )?;
    play.finish()
}

#[test]
fn the_guide_directions_move_the_box_light_and_camera_repeatably() {
    let script = example("text arrival.luau");
    let first = run(&Vm::new(false).unwrap(), script).unwrap();
    let second = run(&Vm::new(false).unwrap(), script).unwrap();
    let bytes = |snapshot: &Snapshot| -> Json {
        let film = snapshot.film();
        let rows: std::collections::BTreeMap<_, _> = film
            .rows
            .unwrap()
            .shots
            .iter()
            .map(|(name, shot)| (name, shot.as_ref()))
            .collect();
        json!((&film.time.strikes, rows))
    };
    assert_eq!(bytes(&first), bytes(&second));
    let arrives = first.strike("arrival.ends").unwrap();
    let state = first.film().state_at(arrives).unwrap();
    let box_place = state.object("box").unwrap().space().unwrap().middle;
    assert!((box_place[0] - 1.6).abs() < 0.001);
    assert_eq!(state.camera.target, [1.6, 0.0, 0.4]);
    let glow = Name::new("glow.strength").unwrap();
    assert_eq!(first.film().state_at(Tick(0)).unwrap().values[&glow], 0.0);
    let after = first.film().state_at(arrives + Tick(400)).unwrap();
    assert!((5.0..=9.0).contains(&after.values[&glow]));
}

#[test]
fn film_look_at_writes_the_same_gaze_rows_as_an_authored_act() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/desert");
    let mesh = std::fs::read(folder.join("traveller_far.glb")).unwrap();
    let mut raw: Json = serde_json::from_str(example("json scene")).unwrap();
    raw.as_object_mut().unwrap().remove("scripts");
    raw["shots"][0]["camera"].as_array_mut().unwrap().truncate(1);
    raw["objects"][1]["build"] = json!({
        "kind": "mesh",
        "file": "traveller_far.glb",
        "digest": rendom_core::Digest::of(&mesh),
        "ik": [{"name": "gaze", "kind": "look_at", "bone": "head", "target": [0, -1, 0], "weight": 0}]
    });
    let make = |raw: &Json| {
        let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
        let time = FilmTime::read("time.json", example("json time")).unwrap();
        Draft::new(SceneId::of(0, &scene, &time), scene, time, &folder).unwrap()
    };
    let scripted = make(&raw);
    let solid = Solid::prepare_draft(&scripted).unwrap();
    let mut play = Play::new(scripted, &solid).unwrap();
    Vm::new(false).unwrap().film_script(
        &Source {
            api: 1,
            file: "gaze.luau",
            text: "actor('box'):look_at(thing('lamp'), {name='glance', from=0.25, lasts=1, share=0.7})",
        },
        &mut play,
    ).unwrap();
    let scripted = play.finish().unwrap();
    raw["acts"] = json!([{
        "name": "glance", "who": "box", "do": "look_at", "at": "lamp",
        "from": 0.25, "lasts": 1, "share": 0.7,
    }]);
    let authored = make(&raw);
    let solid = Solid::prepare_draft(&authored).unwrap();
    let authored = rendom_act::perform(authored, &solid).unwrap();
    let (a, b) = (scripted.film(), authored.film());
    assert_eq!(a.time.strikes, b.time.strikes);
    assert_eq!(a.rows.unwrap().shots, b.rows.unwrap().shots);
    let weight = |seconds| {
        let state = a.state_at(Tick::from_seconds(seconds)).unwrap();
        state.object("box").unwrap().pose.goals[0].weight
    };
    assert_eq!(weight(0.25), 0.0);
    assert!((0.2..0.4).contains(&weight(0.35)));
    assert_eq!(weight(0.75), 0.7);
    assert!((0.2..0.4).contains(&weight(1.15)));
    assert_eq!(weight(1.25), 0.0);
}

#[test]
fn film_play_writes_the_same_clip_blend_as_an_authored_act() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/desert");
    let bytes = std::fs::read(folder.join("traveller_far.glb")).unwrap();
    let mut raw: Json = serde_json::from_str(example("json scene")).unwrap();
    raw.as_object_mut().unwrap().remove("scripts");
    raw["shots"][0]["camera"].as_array_mut().unwrap().truncate(1);
    raw["objects"][1]["build"] = json!({
        "kind":"mesh", "file":"traveller_far.glb", "digest":rendom_core::Digest::of(&bytes)
    });
    let make = |raw: &Json| {
        let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
        let time = FilmTime::read("time.json", example("json time")).unwrap();
        Draft::new(SceneId::of(0, &scene, &time), scene, time, &folder).unwrap()
    };
    let scripted = make(&raw);
    let solid = Solid::prepare_draft(&scripted).unwrap();
    let mut play = Play::new(scripted, &solid).unwrap();
    film_script(&Source {
        api: 1,
        file: "play.luau",
        text: "actor('box'):play('walk', {name='step_clip', from=1.005, lasts=0.6, blend=0.25})",
    }, &mut play).unwrap();
    let scripted = play.finish().unwrap();

    raw["acts"] = json!([{
        "name":"step_clip", "who":"box", "do":"play", "clip":"walk",
        "from":1.005, "lasts":0.6, "blend":0.25
    }]);
    let authored = make(&raw);
    let solid = Solid::prepare_draft(&authored).unwrap();
    let authored = Play::new(authored, &solid).unwrap().finish().unwrap();
    assert_eq!(scripted.film().rows.unwrap().shots, authored.film().rows.unwrap().shots);
    assert_eq!(scripted.strike("step_clip.ends").unwrap(), Tick::from_seconds(1.605));
}

#[test]
fn refusals_report_the_source_and_the_machine_can_be_used_again() {
    let vm = Vm::new(false).unwrap();
    let error = run(&vm, "local box = actor 'box'\nbox:play('stand')").unwrap_err();
    assert_eq!(error.code, "act.not_yet");
    assert!(error.message.contains("without a local skeletal clip"));
    assert_eq!(error.place.unwrap().line, 2);
    let error = run(&vm, "local box = actor 'box'\nbox:look_at(thing 'lamp')").unwrap_err();
    assert_eq!(error.code, "act.not_yet");
    assert!(error.message.contains("without a gaze limb"));
    assert_eq!(error.place.unwrap().line, 2);
    let text = "local box = actor 'box'
box:stand { name = 'arrival', from = 1 }
local lamp = thing 'lamp'
local prior = lamp:place(2)
local moving = actor 'lamp'
moving:stand {from = 1, at = {3,0,0.45}}";
    let error = run(&vm, text).unwrap_err();
    assert_eq!(error.code, "perform.too_late");
    let location = error.place.unwrap();
    assert_eq!((location.file.as_str(), location.line), ("arrival.luau", 6));
    assert!(
        error
            .more
            .iter()
            .any(|error| error.place.as_ref().is_some_and(|place| place.line == 4))
    );
    assert!(run(&vm, "actor('box'):stand { name = 'arrival', from = 1 }").is_ok());
}

#[test]
fn one_minute_with_ten_bodies_and_twenty_channels_fits_the_machine_budget() {
    let mut scene: Json = serde_json::from_str(example("json scene")).unwrap();
    scene["objects"] = Json::Array(
        (0..10)
            .map(|i| {
                json!({
                    "name": format!("body{i}"), "class": "block", "look": "blue",
                    "at": [0, 3 * i, 0.3], "size": [0.6, 0.6, 0.6]
                })
            })
            .collect(),
    );
    for i in 1..=20 {
        scene["looks"][format!("signal{i}")] = json!({"kind":"light.small"});
    }
    scene["shots"][0]["to"] = json!(60);
    scene["shots"][0]["camera"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let mut time = FilmTime::read("time.json", example("json time")).unwrap();
    time.end = Tick::from_seconds(60.0);
    let draft = Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new(".")).unwrap();
    let solid = Solid::prepare_draft(&draft).unwrap();
    let mut play = Play::new(draft, &solid).unwrap();
    let mut text = String::new();
    for i in 0..10 {
        use std::fmt::Write as _;
        writeln!(
            text,
            "actor('body{i}'):walk_to({{4,{},0.3}}, {{name='walk{i}', from={i}}})",
            3 * i
        )
        .unwrap();
    }
    text.push_str(
        "for i = 1,20 do
    track('signal' .. i .. '.strength', function(t) return 7 + 2 * wobble(7 * t) end)
end",
    );
    let machine = Vm::new(false).unwrap();
    machine
        .film_script(
            &Source {
                api: 1,
                file: "minute.luau",
                text: &text,
            },
            &mut play,
        )
        .unwrap();
    let checkpoints = machine.checkpoints();
    let snapshot = play.finish().unwrap();
    let last = snapshot.film().state_at(Tick::from_seconds(59.0)).unwrap();
    assert_eq!(last.values.len(), 20);
    assert_eq!(snapshot.strike("walk9.starts").unwrap().seconds(), 9.0);
    eprintln!("one-minute film used {checkpoints} VM and host checkpoints");
}

#[test]
fn channels_refuse_unknown_targets_values_ranges_and_memory() {
    let vm = Vm::new(false).unwrap();
    let prefix = "actor('box'):stand { name = 'arrival' }\n";
    for (line, code) in [
        (
            "track('glwo.strength', function() return 7 end)",
            "script.unknown_name",
        ),
        (
            "track('glow.strenght', function() return 7 end)",
            "script.unknown_name",
        ),
        (
            "track('box.yaw', function() return 7 end)",
            "script.unknown_name",
        ),
        (
            "track('glow.strength', function(t) return t < 9 and 7 or -5 end)",
            "look.outside_range",
        ),
        (
            "local n=0; track('glow.strength', function() n+=0.1; return n end)",
            "script.track_memory",
        ),
        ("thing('box'):place(10)", "perform.outside"),
    ] {
        let refusal = run(&vm, &format!("{prefix}{line}")).unwrap_err();
        assert_eq!(refusal.code, code, "{line}");
        assert_eq!(refusal.place.unwrap().line, 2, "{line}");
        if line.contains("box.yaw") {
            assert!(refusal.message.contains("box has no such channels"));
        }
    }
}

#[test]
fn thing_keys_keep_the_same_order_in_independent_luau_processes() {
    const CHILD: &str = "RENDOM_TEST_DIRECTED_THING_KEYS";
    const TEST: &str = "film::tests::thing_keys_keep_the_same_order_in_independent_luau_processes";
    if std::env::var_os(CHILD).is_some() {
        let mut scene: Json = serde_json::from_str(example("json scene")).unwrap();
        scene["objects"] = Json::Array(
            (0..8)
                .map(|i| {
                    json!({
                        "name": format!("body{i}"), "class": "block", "look": "blue",
                        "at": [0, 3 * i, 0.3], "size": [0.6, 0.6, 0.6]
                    })
                })
                .collect(),
        );
        scene["shots"][0]["camera"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
        let time = FilmTime::read("time.json", example("json time")).unwrap();
        let draft = Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new(".")).unwrap();
        let solid = Solid::prepare_draft(&draft).unwrap();
        let mut play = Play::new(draft, &solid).unwrap();
        let text = r#"
            local keys = {}
            for i = 0,7 do
                local label = 'body' .. i
                assert(actor(label) == thing(label))
                keys[thing(label)] = true
            end
            local at = 0
            for body in keys do
                body:stand {name = body.name, from = at}
                at += 0.5
            end
        "#;
        film_script(
            &Source {
                api: 1,
                file: "keys.luau",
                text,
            },
            &mut play,
        )
        .unwrap();
        let film = play.finish().unwrap();
        let bytes = serde_json::to_vec(&film.film().time.strikes).unwrap();
        assert_eq!(film.film().time.strikes.0.len(), 16);
        println!("thing-key-digest {}", Digest::of(&bytes));
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let digests: std::collections::BTreeSet<_> = (0..6)
        .map(|_| {
            let result = std::process::Command::new(&exe)
                .args(["--exact", TEST, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8(result.stdout).unwrap();
            assert!(
                result.status.success(),
                "{stdout} {}",
                String::from_utf8_lossy(&result.stderr)
            );
            stdout
                .lines()
                .find_map(|line| line.strip_prefix("thing-key-digest "))
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(digests.len(), 1, "{digests:?}");
}

#[test]
fn film_channels_can_lead_a_named_mesh_layer() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/mesh");
    let digest = Digest::of(&std::fs::read(folder.join("stone.glb")).unwrap());
    let mut scene: Json = serde_json::from_str(example("json scene")).unwrap();
    scene["objects"][1]["build"] = json!({
        "kind": "mesh", "file": "stone.glb", "digest": digest,
        "layers": [{"name": "reach"}, {"name": "hold"}],
    });
    scene["shots"][0]["camera"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", example("json time")).unwrap();
    let draft = Draft::new(SceneId::of(0, &scene, &time), scene, time, &folder).unwrap();
    let solid = Solid::prepare_draft(&draft).unwrap();
    let run = |text| {
        let mut play = Play::new(draft.clone(), &solid)?;
        film_script(
            &Source {
                api: 1,
                file: "layers.luau",
                text,
            },
            &mut play,
        )?;
        play.finish()
    };

    let snapshot = run("track('box.layer.reach.weight', function() return 0.75 end)").unwrap();
    let state = snapshot.film().state_at(Tick(0)).unwrap();
    assert_eq!(
        state.values[&Name::new("box.layer.reach.weight").unwrap()],
        0.75
    );

    let error = run("track('box.layer.rech.weight', function() return 0.75 end)").unwrap_err();
    assert_eq!(error.code, "script.unknown_name");
    assert!(error.message.contains("Nearby names are reach"));
    assert_eq!(error.place.unwrap().line, 1);
}

#[test]
fn duplicate_script_act_names_report_both_declarations() {
    let draft = draft();
    let solid = Solid::prepare_draft(&draft).unwrap();
    let mut play = Play::new(draft, &solid).unwrap();
    let vm = Vm::new(false).unwrap();
    vm.film_script(
        &Source {
            api: 1,
            file: "first.luau",
            text: "\nactor('box'):stand { name = 'arrival' }",
        },
        &mut play,
    )
    .unwrap();

    let error = vm
        .film_script(
            &Source {
                api: 1,
                file: "second.luau",
                text: "\n\nactor('lamp'):stand { name = 'arrival' }",
            },
            &mut play,
        )
        .unwrap_err();
    assert_eq!(error.code, "perform.two_writers");
    assert_eq!(
        error.place.as_deref(),
        Some(&Place {
            file: "second.luau".into(),
            line: 3
        })
    );
    assert_eq!(
        error.more[0].place.as_deref(),
        Some(&Place {
            file: "first.luau".into(),
            line: 2
        })
    );
}

#[test]
fn walk_to_script_accepts_all_walk_knobs_and_rejects_bad_values() {
    let vm = Vm::new(false).unwrap();
    let snapshot = run(
        &vm,
        r#"
            actor('box'):walk_to('lamp', {
                name = 'arrival',
                from = 0,
                stop = 0.9,
                pace = 1.0,
                stride = 0.5,
                cadence = 2.0,
                crouch = 0.01,
                turn_rate = 25,
                body_lead = 20,
                reaim_limit = 0.55,
                toe_clearance = 0.015,
            })
        "#,
    )
    .unwrap();
    assert!(snapshot.strike("arrival.ends").is_ok());

    let err = run(
        &vm,
        "actor('box'):walk_to('lamp', { name = 'arrival', from = 0, turn_rate = 120 })",
    )
    .unwrap_err();
    assert_eq!(err.code, "act.bad_walk");
}
