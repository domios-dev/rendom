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
fn refusals_report_the_source_and_the_machine_can_be_used_again() {
    let vm = Vm::new(false).unwrap();
    for method in ["look_at", "play"] {
        let text = format!("local box = actor 'box'\nbox:{method}('lamp')");
        let error = run(&vm, &text).unwrap_err();
        assert_eq!(error.code, "scene.not_yet");
        assert_eq!(error.place.unwrap().line, 2);
    }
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
