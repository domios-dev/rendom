//! What a newcomer stumbled over with his first whole film. `trial/tower.json` is his scene: a tower of 104 things,
//! each placed beside another, with falling snow and three shots. No card is needed here.

#[path = "shell/mod.rs"]
mod shell;

use rendom_core::{Digest, FilmTime};
use rendom_jobs::{ClaimStatus, FrameSpec, JobQueue, JobSpec};
use rendom_render::{ENGINE, FrameInputs, Quality};
use rendom_scene::Scene;
use serde_json::{Value, json};
use shell::split_cmd;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

const TOWER: &str = include_str!("trial/tower.json");
const CLOCK: &str = r#"{"schema": "rendom.clock/1", "end": 576000, "fps": [24, 1], "lines": [], "strikes": {"beat": {"at": 120000}}}"#;

struct Film(TempDir);

impl Film {
    fn new(scene: &str) -> Self {
        let film = Self(TempDir::new().unwrap());
        std::fs::write(film.path("scene.json"), scene).unwrap();
        std::fs::write(film.path("clock.json"), CLOCK).unwrap();
        film
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    fn run(&self, words: &[String]) -> Value {
        let program = env!("CARGO_BIN_EXE_rendom");
        let out = Command::new(program)
            .args(words)
            .current_dir(self.0.path())
            .output()
            .unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{words:?}: {e}: {text}"))
    }

    fn ok(&self, line: &str) -> Value {
        let answer = self.run(&split_cmd(line));
        assert_eq!(answer["ok"], true, "{line}\n{answer}");
        answer["data"].clone()
    }

    fn refused(&self, line: &str, code: &str) -> Value {
        let answer = self.run(&split_cmd(line));
        assert_eq!(answer["error"]["code"], code, "{line}\n{answer}");
        answer["error"].clone()
    }

    fn scene(&self) -> Value {
        serde_json::from_str(&std::fs::read_to_string(self.path("scene.json")).unwrap()).unwrap()
    }

    fn object(&self, name: &str) -> Value {
        let scene = self.scene();
        scene["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|one| one["name"] == name)
            .unwrap()
            .clone()
    }
}

/// Every command of a text, up to its end or to the words that explain it.
fn commands(text: &str) -> Vec<String> {
    let ways = text
        .split("; ")
        .filter_map(|way| way.split_once("rendom ").map(|(_, command)| command));
    ways.map(|way| match way.split_once(" --dry-run") {
        Some((command, _)) => format!("{command} --dry-run"),
        None => way.to_owned(),
    })
    .collect()
}

#[test]
fn a_tower_grows_as_a_whole_or_only_in_height_with_one_command() {
    for (more, stone, aside) in [
        ("", [1.2, 0.8, 1.2], -1.8),
        ("--axis z", [0.9, 0.6, 1.2], -1.35),
    ] {
        let film = Film::new(TOWER);
        let data = film.ok(&format!("scene scale tower 4/3 {more} --by anna"));
        assert_eq!(
            (&data["check"]["failed"], &data["not_scaled"]),
            (&json!(0), &Value::Null)
        );
        assert_eq!(
            film.ok("scene check")["errors"]
                .as_array()
                .map_or(0, Vec::len),
            0
        );
        let one = film.object("f1_1");
        assert_eq!(
            (&one["size"], &one["aside"][0]),
            (&json!(stone), &json!(aside)),
            "{more}"
        );
        // It hides under the ground before it comes, so its way grows with it.
        let start = &film.object("core")["build"]["extra"]["start_place"]["vec3"][0][2];
        assert!(
            (start.as_f64().unwrap() + 40.0 / 3.0).abs() < 1e-9,
            "{start}"
        );
        let whole = film.ok("probe tower --at 5");
        let height = whole["tower"]["size_m"][2].as_f64().unwrap();
        assert!((height - 13.2).abs() < 1e-3, "{whole}");
        // The same in a line of `apply`.
        let lines = Film::new(TOWER);
        lines.ok(&format!("scene apply \"scale tower 4/3 {more}\" --by anna"));
        assert_eq!(lines.object("f1_1"), one);
    }
}

#[test]
fn pieces_grow_with_their_thing_and_what_stands_by_numbers_keeps_its_foot() {
    let film = Film::new(TOWER);
    let before = film.object("snow");
    film.ok("scene set snow.at [0,0,7] snow.on null snow.front_of null snow.gap null snow.into '[\"island\",\"plinth\",\"tower\",\"water\"]' --by anna --dry-run");
    film.ok("scene scale snow 1.5 --axis z --by anna");
    let after = film.object("snow");
    let row = |thing: &Value, column: &str| thing["build"]["table"][column]["vec3"][3].clone();
    let z = |value: &Value| value[2].as_f64().unwrap();
    for column in ["rest_place", "full_size"] {
        let (old, new) = (row(&before, column), row(&after, column));
        assert!(
            (z(&new) - 1.5 * z(&old)).abs() < 1e-9 && new[0] == old[0],
            "{column}: {old} {new}"
        );
    }
    assert_eq!(
        after["build"]["operators"], before["build"]["operators"],
        "the floor is a height in the world"
    );

    let plain = Film::new(
        r#"{"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
        "objects": [{"name": "ground", "class": "stage", "size": [90, 90, 1], "at": [0, 0, -0.5]},
            {"name": "a", "class": "wall", "size": [2, 1, 2], "at": [-3, 0, 1]},
            {"name": "b", "class": "wall", "size": [2, 1, 2], "at": [-3, 0, 3]},
            {"name": "c", "class": "wall", "size": [2, 1, 2], "on": "ground", "right_of": "a", "gap": 1, "aside": [0, 0.5]}],
        "groups": [{"name": "all", "members": ["a", "b", "c"]}],
        "shots": [{"name": "s", "from": 0, "to": 12, "camera": {"pos": [0, -20, 3], "target": [0, 0, 1], "vfov": 34}}]}"#,
    );
    plain.ok("scene scale all 2 --by anna");
    let at = |name: &str| plain.object(name)["at"].clone();
    assert_eq!((at("a"), at("b")), (json!([-3, 0, 2]), json!([-3, 0, 6])));
    let c = plain.object("c");
    assert_eq!((&c["gap"], &c["aside"]), (&json!(2), &json!([0, 1])));
    plain.ok("scene scale c 1/2 --by anna");
    let c = plain.object("c");
    assert_eq!(
        (&c["gap"], &c["size"]),
        (&json!(2), &json!([2, 1, 2])),
        "its distance to another thing stays"
    );
}

#[test]
fn every_wish_that_is_proposed_after_a_change_of_size_holds() {
    let film = Film::new(TOWER);
    let data = film.ok("scene scale tower 4/3 --axis z --by anna");
    let notes: Vec<&str> = data["wishes_kept"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(notes.len(), 6);
    assert!(
        notes.iter().any(|note| note.contains("has room for")),
        "{notes:?}"
    );
    for note in notes {
        for command in commands(note) {
            film.ok(&command);
        }
    }
    for shot in ["build", "windows", "dawn"] {
        let solved = film.ok(&format!("camera solve {shot}"));
        assert_eq!(solved["cut_by_the_edge"], Value::Null, "{shot}");
    }
    assert_eq!(film.ok("probe tower --at beat")["tower"]["in_frame"], "yes");
}

#[test]
fn a_camera_without_an_answer_names_only_what_was_solved() {
    let film = Film::new(TOWER);
    let error = film.refused("scene set windows.camera.0.want.tower.height 99 windows.camera.0.want.horizon_y 80 --by anna", "camera.no_answer");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("windows.camera.0"),
        "{error}"
    );
    let next = error["next"].as_str().unwrap();
    assert!(!next.contains("drop"), "{next}");
    // The change and its repair in one step.
    let found = commands(next);
    assert!(!found.is_empty(), "{next}");
    found.iter().for_each(|command| drop(film.ok(command)));

    // By itself each way out repairs a scene in which the wish stands already.
    let mut scene: Value = serde_json::from_str(TOWER).unwrap();
    let want = scene.pointer_mut("/shots/1/camera/0/want").unwrap();
    *want = json!({"tower": {"height": 60, "x": 50}, "horizon_y": 90});
    let broken = Film::new(&scene.to_string());
    let error = broken.refused("scene check", "camera.no_answer");
    let next = error["next"].as_str().unwrap();
    let ways = commands(next);
    assert!(
        ways.len() >= 2 && next.contains("removes the key horizon_y"),
        "{next}"
    );
    for way in ways {
        let by = if way.contains("--by") {
            way
        } else {
            format!("{way} --by anna")
        };
        broken.ok(&by);
    }
}

#[test]
fn what_flies_is_judged_where_it_has_landed() {
    let film = Film::new(TOWER);
    let data = film.ok("probe win_1 --at 0");
    let one = &data["win_1"];
    assert!(
        one["flies"].as_str().unwrap().contains("in the air"),
        "{one}"
    );
    assert_eq!(
        (&one["gap_m"], &one["stands_on"]),
        (&json!(0.0), &json!("f1_1")),
        "{one}"
    );
    let answer = film.run(&split_cmd("probe win_1"));
    assert!(!answer["next"].to_string().contains("lift"), "{answer}");
    assert_eq!(film.ok("probe win_1 --at 3")["win_1"]["flies"], Value::Null);

    // A strike behind the end of the film: it never lands.
    let late = Film::new(
        &TOWER
            .replace("\"land\": \"beat\"", "\"land\": 20")
            .replace("\"land\":\"beat\"", "\"land\":20"),
    );
    let one = late.ok("probe win_1 --at 0")["win_1"].clone();
    assert!(
        one["gap_m"].is_null() && one["flies"].as_str().unwrap().contains("in no frame"),
        "{one}"
    );
}

#[test]
fn a_track_of_a_look_is_set_by_its_name_with_the_dot() {
    let film = Film::new(TOWER);
    film.ok("scene set tracks.pane_1.glow '[{\"at\":0,\"value\":1},{\"at\":\"beat\",\"value\":2}]' --by anna");
    film.ok("scene set tracks.pane_1.glow.1.value 3 --by anna");
    let track = film.scene()["tracks"]["pane_1.glow"].clone();
    assert_eq!(
        track,
        json!([{"at": 0, "value": 1}, {"at": "beat", "value": 3}])
    );
    film.ok("scene set tracks.sun.strength '[{\"at\":0,\"value\":1}]' --by anna --dry-run");
    film.ok("scene apply \"set tracks.pane_1.glow null\" --by anna");
    assert_eq!(film.scene()["tracks"].get("pane_1.glow"), None);
}

#[test]
fn a_value_with_spaces_stands_in_quotes_or_the_answer_shows_how() {
    let film = Film::new(TOWER);
    let error = film.refused("scene add flag class=free size_reason=a small flag size=[1,1,1] on=plinth right_of=tower gap=1 into=[\"water\"] --by anna", "cli.usage");
    assert!(
        error["next"]
            .as_str()
            .unwrap()
            .contains("\"size_reason=a small flag\""),
        "{error}"
    );
    let line = "add flag class=free size_reason=\"a small flag\" size=[1, 1, 1] on=island left_of=plinth gap=0.5 # by the wall";
    std::fs::write(film.path("lines.txt"), line).unwrap();
    film.ok("scene apply lines.txt --by anna");
    assert_eq!(film.object("flag")["size_reason"], "a small flag");
    let error = film.refused(
        "scene set flag.size_reason a very small flag --by anna",
        "cli.usage",
    );
    film.ok(&commands(error["next"].as_str().unwrap())[0]);
    assert_eq!(film.object("flag")["size_reason"], "a very small flag");
}

#[test]
fn a_part_in_plain_numbers_is_refused_with_the_command_that_repairs_it() {
    let film = Film::new(TOWER);
    let part = r#"{"with":{"cap":{"unit":"m","range":[0.5,2],"default":0.5,"see":"how high the cap is"}},"objects":[{"name":"post","class":"wall","size":[1,1,2]},{"name":"cap","class":"wall","size":[1,1,"$cap"],"on":"post"}]}"#;
    let add = r#"add mark class=wall size=[1,1,2.5] on=island left_of=plinth gap=0.5 part=mark"#;
    let line = format!("scene set parts.mark '{part}' --by anna");
    let error = film.refused(&line, "size.twice");
    let whole = commands(error["next"].as_str().unwrap()).remove(0);
    film.ok(&whole);
    film.ok(whole.trim_end_matches(" --dry-run"));
    film.ok(&format!("scene {add} --by anna"));
    assert_eq!(
        film.scene()["parts"]["mark"]["objects"][0]["size"][2],
        "self-$cap"
    );

    // A share of the whole: two halves fill it.
    film.ok("scene set parts.mark.objects.0.size.2 self/2 parts.mark.objects.1.size.2 self/2 parts.mark.with null --by anna");
    let solved = film.ok("scene show mark");
    assert!(solved.to_string().contains("1.25"), "{solved}");
}

#[test]
fn the_tower_and_the_snow_of_the_film_come_from_one_command_each() {
    let tower = "table make keep --builtin wall class=tower size=[3.6,3.6,9.9] on=island left_of=plinth gap=0.2 look=slate with.thick=0.6 with.course=0.9 with.teeth=0.9 --land beat --scene scene.json --by anna";
    let snow = "table make flakes --builtin scatter size=[4,3,14] on=island front_of=plinth gap=0.4 look=slate with.count=48 --fall 4 --scene scene.json --by anna";
    let made = || {
        let film = Film::new(TOWER);
        film.ok("scene rm snow --by anna");
        // Room beside the tower that stands there.
        film.ok("scene set island.size [40,40,1.5] rock_l.size.x 6 --by anna");
        let [tower, snow] = [tower, snow]
            .map(|line| film.path(film.ok(line)["files"][0]["file"].as_str().unwrap()));
        assert_eq!(film.ok("scene check")["failed"], 0);
        (
            film,
            std::fs::read(tower).unwrap(),
            std::fs::read(snow).unwrap(),
        )
    };
    let (film, stones, flakes) = made();
    let (_other, again, flakes_again) = made();
    assert!(
        stones == again && flakes == flakes_again,
        "the same seed, the same bytes"
    );

    let shown = film.ok("table show --scene scene.json --object keep --limit 1");
    assert!(shown["rows_total"].as_u64().unwrap() > 100, "{shown}");
    // Said again nothing happens; with another seed only this one is made anew, and its other knobs stay.
    let rev = film.ok("scene show")["rev"].clone();
    film.ok(tower);
    assert_eq!(film.ok("scene show")["rev"], rev);
    film.ok("table make keep --builtin wall with.seed=5 --scene scene.json --by anna");
    let with = film.object("keep")["build"]["table"]["made_by"]["with"].clone();
    assert_eq!((&with["seed"], &with["thick"]), (&json!(5), &json!(0.6)));
    assert_eq!(
        film.object("keep")["build"]["operators"][0]["set"]["land"],
        "beat"
    );
    // A new size asks for new stones, and the answer names the command.
    let taller = film.run(&split_cmd("scene scale keep 4/3 --axis z --by anna"));
    let next: Vec<&str> = taller["next"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let make = next
        .iter()
        .find(|next| next.contains("table make"))
        .unwrap();
    film.ok(make);
    assert_eq!(film.ok("scene check")["failed"], 0);

    film.refused(
        "table make keep --builtin wall with.cours=1 --scene scene.json --by anna",
        "scene.unknown_name",
    );
    film.refused(
        "table make keep --builtin wall --fall 1 --scene scene.json --by anna",
        "cli.usage",
    );
}

#[test]
fn a_pile_grows_upwards_and_can_be_opened() {
    let film = Film::new(TOWER);
    film.ok("scene set island.size [40,40,1.5] --by anna");
    film.ok("scene add box class=block size=[1,1,1] on=island left_of=plinth gap=2 look=slate --by anna");
    film.ok("scene repeat box --count 5 --along z --gap 0 --by anna");
    let top = film.ok("probe box/5 --at 3");
    assert_eq!(
        (&top["box/5"]["gap_m"], &top["box/5"]["stands_on"]),
        (&json!(0.0), &json!("box/4")),
        "{top}"
    );
    film.ok("scene scale box 0.5 --by anna");
    let whole = film.ok("probe box --at 3");
    assert_eq!(whole["box"]["size_m"], json!([0.5, 0.5, 2.5]));
    film.ok("scene split box --by anna");
    assert_eq!(film.object("box_3")["on"], "box_2");
    assert_eq!(film.ok("scene check")["failed"], 0);
}

#[test]
fn a_column_is_multiplied() {
    let film = Film::new(TOWER);
    let size = |film: &Film| {
        film.object("snow")["build"]["table"]["full_size"]["vec3"][0][0]
            .as_f64()
            .unwrap()
    };
    let before = size(&film);
    film.ok("table set --scene scene.json --object snow --all --set full_size*=2 --by anna");
    assert!((size(&film) - 2.0 * before).abs() < 1e-6);
    film.ok("table set --scene scene.json --object snow --all --set rest_place.z*=0.5 --by anna");
    film.ok("table set --scene scene.json --object snow --rows 2 --set fall_after*=0.5 --by anna");
    assert_eq!(
        film.object("snow")["build"]["table"]["fall_after"]["i32"][2],
        6000
    );
}

/// Two shots; a stone lands in the first one on `beat`, and rests in the second one.
const SHORT: &str = r#"{"schema": "rendom.scene/1", "name": "short", "frame": [1080, 1920], "seed": 1,
    "objects": [{"name": "ground", "class": "stage", "size": [90, 90, 1], "at": [0, 0, -0.5], "look": "grey"},
        {"name": "stone", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "grey", "build": {"kind": "solid",
            "extra": {"start_place": {"vec3": [[0, 0, 5]]}, "spin": {"vec3": [[0, 0, 0]]}, "lift": {"f32": [0]}, "arrive": {"i32": [0]}},
            "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "beat", "flight": 0.5}}]}}],
    "looks": {"grey": {"kind": "material.plain"}},
    "shots": [{"name": "a", "from": 0, "to": 4, "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 34}]},
        {"name": "b", "from": 4, "to": 12, "camera": [{"at": 4, "pos": [3, -9, 2], "target": [0, 0, 1], "vfov": 34}]}]}"#;

/// Writes what a render of a draft leaves behind, frame by frame, without drawing.
fn drawn(film: &Film, frames: std::ops::Range<u32>) {
    drawn_by(film, frames, ENGINE);
}

fn drawn_by(film: &Film, frames: std::ops::Range<u32>, engine: &str) {
    let scene = Scene::load_file(film.path("scene.json")).unwrap();
    let time = rendom_clock::Clock::load(&film.path("clock.json"))
        .unwrap()
        .film_time()
        .unwrap();
    let identities = identities(&scene, &time, 0..288, engine);
    let specs: Vec<_> = frames
        .clone()
        .map(|frame| FrameSpec::new(frame, kept(&identities[frame as usize], engine)))
        .collect();
    let status = film.ok("render draft --scene scene.json --out out --dry-run");
    let job = film.path(status["job_dir"].as_str().unwrap());
    let queue = JobQueue::open(&job, JobSpec::new(specs)).unwrap();
    while let ClaimStatus::Claimed(ticket) = queue.try_claim().unwrap() {
        let file = film
            .path("out")
            .join(format!("f_{:05}.png", ticket.frame()));
        std::fs::write(file, b"\x89PNG\r\n\x1a\n").unwrap();
        ticket.finish().unwrap();
    }
    let manifest = json!({
        "scene": "scene.json", "time_from_default": true, "quality": "draft", "out_dir": "out", "range": [0, 288],
        "folder": film.0.path(), "shaders": [],
    });
    std::fs::write(job.join("job.json"), manifest.to_string()).unwrap();
}

/// As `rendom render` writes it: the identity, then the engine.
fn kept(identity: &Digest, engine: &str) -> Vec<u8> {
    [&identity.0[..], engine.as_bytes()].concat()
}

fn identities(
    scene: &Scene,
    time: &FilmTime,
    frames: std::ops::Range<u32>,
    engine: &str,
) -> Vec<Digest> {
    let quality = Quality::named("draft").unwrap();
    let inputs = FrameInputs {
        frame: 0,
        scene,
        time,
        shaders: &[],
        quality: &quality,
        caches: &[],
        engine,
        tracing: "simple, instances, rebuild, query",
    };
    inputs.identities(frames).unwrap()
}

#[test]
fn dry_run_and_status_tell_old_frames_after_a_new_time_and_a_new_scene_without_the_card() {
    let film = Film::new(SHORT);
    drawn(&film, 0..280);
    let dry = "render draft --scene scene.json --out out --dry-run";
    let ranges = |data: &Value| {
        let of = |key: &str| data["frames"][key]["ranges"].clone();
        [of("up_to_date"), of("out_of_date"), of("missing")]
    };
    let both = |expected: [Value; 3], state: &str| {
        let (dry, status) = (film.ok(dry), film.ok("job status --out out"));
        assert_eq!(
            (ranges(&dry), ranges(&status)),
            (expected.clone(), expected),
            "{dry}\n{status}"
        );
        assert_eq!(status["state"], state, "{status}");
    };
    both(
        [json!(["0f..280f"]), json!([]), json!(["280f..288f"])],
        "done",
    );

    // 2.5 s is frame 60. The stone sets off half a second before, and at the tick of frame 48 it still waits. Behind the later of both times the stone rests; the second shot begins with frame 96.
    let moved = film.ok("clock set beat --at 3 --by anna");
    assert_eq!(
        moved["frames_out_of_date"],
        "23 of 288 frames, if they are drawn already: 49f..72f"
    );
    both(
        [
            json!(["0f..49f", "72f..280f"]),
            json!(["49f..72f"]),
            json!(["280f..288f"]),
        ],
        "out_of_date",
    );
    film.ok("clock set beat --at 2.5 --by anna");
    both(
        [json!(["0f..280f"]), json!([]), json!(["280f..288f"])],
        "done",
    );

    std::fs::remove_file(film.path("out/f_00100.png")).unwrap();
    both(
        [
            json!(["0f..100f", "101f..280f"]),
            json!([]),
            json!(["100f..101f", "280f..288f"]),
        ],
        "done",
    );

    // The stone stands in every frame, so its turn makes them all anew.
    film.ok("scene set stone.yaw 10 --by anna");
    both(
        [json!([]), json!(["0f..280f"]), json!(["280f..288f"])],
        "out_of_date",
    );
    let next = film.run(&split_cmd("job status --out out"))["next"][0]
        .as_str()
        .unwrap()
        .to_owned();
    film.ok(&format!(
        "{} --dry-run",
        next.strip_prefix("rendom ").unwrap()
    ));
    assert!(!Path::new(&film.path("out/.jobs/scene.lock")).exists());
}

#[test]
fn frames_of_another_engine_say_so_and_how_to_finish_the_film() {
    let film = Film::new(SHORT);
    drawn(&film, 0..280);
    let commands = [
        "render draft --scene scene.json --out out --dry-run",
        "job status --out out",
    ];
    for command in commands {
        let answer = film.ok(command);
        assert_eq!(
            answer["frames"]["by_another_engine"]["count"], 0,
            "{answer}"
        );
        assert!(
            !answer["status_message"]
                .as_str()
                .unwrap()
                .contains("engine"),
            "{answer}"
        );
    }

    // The same frames as an engine with another name would have written them, and as programs did before engines
    // wrote their names. Everything else of the film is as it was.
    let log = std::fs::read_dir(film.path("out/.jobs"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("records.log"));
    let log = log.into_iter().find(|log| log.is_file()).unwrap();
    std::fs::remove_dir_all(log.parent().unwrap()).unwrap();
    for (engine, named) in [
        ("0.1.0 0123456789abcdef", "0.1.0 0123456789abcdef"),
        ("", "an earlier one"),
    ] {
        drawn_by(&film, 0..280, engine);
        for command in commands {
            let answer = film.ok(command);
            let old = &answer["frames"]["by_another_engine"];
            assert_eq!(
                (&old["count"], &old["ranges"]),
                (&json!(280), &json!(["0f..280f"])),
                "{answer}"
            );
            assert_eq!(old["this_program"], ENGINE);
            let words = answer["status_message"].as_str().unwrap();
            for part in [
                "280 of the frames out of date were drawn by another version of the engine",
                named,
                ENGINE,
                "To finish the film as it was begun",
            ] {
                assert!(words.contains(part), "{part}: {words}");
            }
        }
        std::fs::remove_dir_all(log.parent().unwrap()).unwrap();
    }
}

#[test]
fn the_clock_says_its_own_revision() {
    let film = Film::new(SHORT);
    film.ok("clock set beat --at 3 --by anna");
    let shown = film.ok("clock show");
    assert!(shown["rev"].as_u64().unwrap() >= 2, "{shown}");
}

#[test]
fn doctor_names_no_file_that_is_not_there() {
    let film = Film(TempDir::new().unwrap());
    let answer = film.run(&split_cmd("doctor"));
    let next = answer["next"].to_string();
    assert!(!next.contains("fixtures"), "{answer}");
}
