//! `rendom frame` as a user calls it: the program, its envelope, its exit code and its file.

use rendom_output::read_png;
use serde_json::Value;
use std::path::Path;
use std::process::Command;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

struct Answer {
    code: i32,
    envelope: Value,
    log: String,
}

fn rendom(words: &[&str]) -> Answer {
    let program = env!("CARGO_BIN_EXE_rendom");
    let output = Command::new(program).args(words).output().unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        text.lines().count(),
        1,
        "one envelope and nothing else: {text}"
    );
    Answer {
        code: output.status.code().unwrap(),
        envelope: serde_json::from_str(&text).unwrap(),
        log: String::from_utf8(output.stderr).unwrap(),
    }
}

/// A copy of the fixture in a new folder, with one file changed.
fn copy(file: &str, from: &str, to: &str) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(FOLDER).unwrap() {
        let entry = entry.unwrap();
        let mut text = std::fs::read_to_string(entry.path()).unwrap();
        if entry.file_name() == file {
            assert!(text.contains(from), "{from}");
            text = text.replacen(from, to, 1);
        }
        std::fs::write(folder.path().join(entry.file_name()), text).unwrap();
    }
    folder
}

fn frame(folder: &Path, at: &str, out: &Path) -> Answer {
    let scene = folder.join("scene.json");
    let [scene, out] = [scene.to_str().unwrap(), out.to_str().unwrap()];
    rendom(&["frame", "--scene", scene, "--at", at, "--out", out])
}

#[test]
fn one_command_gives_a_checked_picture_and_two_processes_the_same() {
    let folder = tempfile::tempdir().unwrap();
    let files = ["a.png", "b.png"].map(|name| folder.path().join("new/folder").join(name));
    let answers = files
        .each_ref()
        .map(|out| frame(Path::new(FOLDER), "22f", out));
    let passes = "move build camera trace surface.plain surface.film ask shadow light";
    let crates = "core motion scene shader gpu graph render image output check cli";
    for answer in &answers {
        let data = &answer.envelope["data"];
        assert_eq!(answer.code, 0, "{}", answer.envelope);
        assert_eq!(answer.envelope["ok"], true);
        assert_eq!(answer.envelope["command"], "frame");
        assert_eq!(
            (&data["frame"], &data["tick"]),
            (&22.into(), &44_000.into())
        );
        assert_eq!(data["check"]["verdict"], "pass");
        let times = data["passes"].as_array().unwrap();
        for name in passes.split(' ') {
            let pass = times.iter().find(|pass| pass["name"] == name);
            let ms = pass.and_then(|pass| pass["ms"].as_f64());
            assert!(ms.is_some_and(|ms| ms > 0.0), "{name}");
        }
        for part in crates.split(' ') {
            let mut said = answer.log.lines().map(|line| line.split(' ').next());
            assert!(
                said.any(|who| who == Some(part)),
                "{part} is not in: {}",
                answer.log
            );
        }
        assert!(answer.log.contains("motion/arrival.slang"));
    }
    let [a, b] = files.map(|file| read_png(&file).unwrap());
    assert_eq!((a.width(), a.height()), (540, 960));
    assert!(a == b, "two processes, two pictures");
}

/// Also in an order in which no film would run, and of two scenes on one card.
#[test]
fn several_from_one_start_are_the_pictures_they_are_alone() {
    let other = copy("scene.json", "\"seed\": 11", "\"seed\": 12");
    let folder = tempfile::tempdir().unwrap();
    let scenes = [Path::new(FOLDER), other.path()].map(|scene| scene.join("scene.json"));
    let [one, two] = scenes.each_ref().map(|scene| scene.to_str().unwrap());
    let out = folder.path().join("{scene}/{frame}.png");
    let words = ["frame", "--scene", one, "--scene", two, "--at", "26f", "--at", "22f,30f", "--out"];
    let answer = rendom(&[&words[..], &[out.to_str().unwrap()]].concat());
    assert_eq!(answer.code, 0, "{}", answer.envelope);
    let frames = answer.envelope["data"]["frames"].as_array().unwrap();
    let numbers: Vec<_> = frames.iter().map(|data| data["frame"].as_u64().unwrap()).collect();
    assert_eq!(numbers, [26, 22, 30, 26, 22, 30]);
    let starts = |who: &str| answer.log.lines().filter(|line| line.starts_with(who)).count();
    assert_eq!((starts("gpu "), starts("shader ")), (1, 2), "{}", answer.log);

    for (scene, number) in [(0, 22), (0, 30), (1, 26)] {
        let alone = folder.path().join("alone.png");
        let data = &frame(scenes[scene].parent().unwrap(), &format!("{number}f"), &alone).envelope["data"];
        let same = frames[scene * 3..].iter().find(|data| data["frame"] == number).unwrap();
        assert_eq!(data["tick"], same["tick"]);
        let file = same["file"].as_str().unwrap();
        assert!(file.ends_with(&format!("/{number:05}.png")), "{file}");
        assert!(read_png(&alone).unwrap() == read_png(Path::new(file)).unwrap(), "{scene} {number}");
    }
}

#[test]
fn the_three_ways_to_write_a_time_mean_the_same_frame() {
    let folder = tempfile::tempdir().unwrap();
    for at in ["26f", "box.hit+0.08", "1.07"] {
        let answer = frame(Path::new(FOLDER), at, &folder.path().join("a.png"));
        assert_eq!(answer.envelope["data"]["frame"], 26, "{at}");
    }
}

/// Exit code, error code and next step, and no file, not even half of one.
fn fails(answer: &Answer, code: i32, error: &str, out: &Path) {
    let envelope = &answer.envelope;
    assert_eq!(
        (answer.code, envelope["error"]["code"].as_str()),
        (code, Some(error)),
        "{envelope}"
    );
    assert_eq!(envelope["ok"], false);
    assert!(!envelope["error"]["message"].as_str().unwrap().is_empty());
    assert!(!envelope["error"]["next"].as_str().unwrap().is_empty());
    assert!(!out.exists());
    let left = out.parent().unwrap().read_dir().into_iter().flatten();
    let left = left.map(|file| file.unwrap().file_name().into_string().unwrap());
    let left: Vec<_> = left.filter(|name| name.ends_with("png")).collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn a_mistake_in_the_scene_names_its_line() {
    let folder = copy("scene.json", "\"seed\": 11", "\"seeds\": 11");
    let out = folder.path().join("a.png");
    let answer = frame(folder.path(), "22f", &out);
    fails(&answer, 6, "scene.unknown_key", &out);
    assert_eq!(answer.envelope["error"]["line"], 1);
    let folder = copy(
        "scene.json",
        "\"look\": \"dark_floor\"",
        "\"look\": \"dark_flor\"",
    );
    let out = folder.path().join("a.png");
    fails(
        &frame(folder.path(), "22f", &out),
        3,
        "scene.unknown_name",
        &out,
    );
}

#[test]
fn a_mistake_in_a_shader_names_file_and_line() {
    for (file, from, to) in [
        ("field.slang", "length(own)", "lenght(own)"),
        ("grey_stone.slang", "hit.normal", "hit.norml"),
    ] {
        let folder = copy(file, from, to);
        let text = std::fs::read_to_string(folder.path().join(file)).unwrap();
        let line = 1 + text.lines().position(|line| line.contains(to)).unwrap();
        let out = folder.path().join("a.png");
        let answer = frame(folder.path(), "22f", &out);
        fails(&answer, 5, "shader.compile", &out);
        let error = &answer.envelope["error"];
        assert!(error["file"].as_str().unwrap().ends_with(file), "{error}");
        assert_eq!(error["line"], line, "{error}");
    }
}

#[test]
fn a_missing_film_function_does_not_send_the_author_into_the_engine() {
    let folder = copy("field.slang", "film_distance", "film_dist");
    let out = folder.path().join("a.png");
    let answer = frame(folder.path(), "22f", &out);
    fails(&answer, 5, "shader.compile", &out);
    let error = &answer.envelope["error"];
    assert!(error["message"].as_str().unwrap().contains("film_distance"));
    assert!(
        error["next"].as_str().unwrap().contains("film.slang"),
        "{error}"
    );
}

#[test]
fn a_surface_that_gives_no_number_ends_in_the_check() {
    let folder = copy("grey_stone.slang", "0.35 * dark", "sqrt(-dark)");
    let out = folder.path().join("a.png");
    let answer = frame(folder.path(), "22f", &out);
    fails(&answer, 6, "check.frame_nan_or_inf", &out);
}

#[test]
fn a_mark_in_front_of_the_text_does_no_harm() {
    let folder = copy("time.json", "{", "\u{feff}{");
    let answer = frame(folder.path(), "22f", &folder.path().join("a.png"));
    assert_eq!(answer.code, 0, "{}", answer.envelope);
}

#[test]
fn a_folder_that_cannot_be_written_is_an_error() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("file"), "in the way").unwrap();
    let out = folder.path().join("file").join("a.png");
    let answer = frame(Path::new(FOLDER), "22f", &out);
    fails(&answer, 5, "output.io_error", &out);
}

#[test]
fn wrong_words_never_reach_the_card() {
    let scene = &format!("{FOLDER}/scene.json");
    let nowhere = tempfile::tempdir().unwrap();
    let wrong = |more: &str, code, error| {
        let words: Vec<&str> = ["frame"]
            .into_iter()
            .chain(more.split_whitespace())
            .collect();
        let words: Vec<&str> = words
            .iter()
            .map(|w| if *w == "SCENE" { scene.as_str() } else { *w })
            .collect();
        let answer = rendom(&words);
        fails(&answer, code, error, &nowhere.path().join("a.png"));
        let mut log = answer.log.lines();
        assert!(
            !log.any(|line| line.starts_with("gpu ")),
            "{more}: {}",
            answer.log
        );
    };
    wrong("", 2, "cli.usage");
    wrong("--scene SCENE", 2, "cli.usage");
    wrong("--scene --at 0f", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --at 1f --out a.png", 2, "cli.usage");
    wrong("--scene SCENE --at 0f,1f --out {scene}.png", 2, "cli.usage");
    wrong("--scene SCENE --at 0f,1f --out {frame}.png --linear a.exr", 2, "cli.usage");
    wrong("--scene SCENE --scene SCENE --at 0f --out {scene}_{frame}.png", 2, "cli.usage");
    wrong("--scene SCENE --at 24f,0.96,1.0", 2, "cli.usage");
    wrong("--scene SCENE --at 0f,,1f", 2, "cli.usage");
    wrong("--scene SCENE --at 0f,120f", 3, "clock.outside");
    wrong("--scene SCENE --at 0f --fast", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --out a.jpg", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --samples 0", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --samples abc", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --samples 4 --samples 8", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --linear a.png", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --linear a.exr --linear b.exr", 2, "cli.usage");
    wrong("--scene SCENE --at 0f --quality best", 2, "quality.unknown");
    wrong("--scene gone.json --at 0f", 3, "scene.missing");
    wrong("--scene SCENE --at 0f --time gone.json", 3, "cli.no_file");
    wrong("--scene SCENE --at -1f", 3, "clock.outside");
    wrong("--scene SCENE --at 120f", 3, "clock.outside");
    wrong("--scene SCENE --at tower.hit", 3, "clock.unknown_strike");
    wrong("--scene SCENE --at NaN", 6, "clock.bad_time");
}

/// Each beat of a film may be a scene of its own that begins in the middle of the film, also with
/// an odd frame: nothing may ask for a moment before it.
#[test]
fn the_first_frame_of_a_scene_that_begins_later_is_drawn() {
    let folder = copy("scene.json", "\"from\": 0,", "\"from\": 0.375,");
    let out = folder.path().join("first.png");
    let answer = frame(folder.path(), "9f", &out);
    assert_eq!(answer.envelope["ok"], true, "{}", answer.envelope);
    let before = frame(folder.path(), "8f", &out);
    assert_eq!(before.envelope["error"]["code"], "clock.outside");
}

/// Editing a `material.film` look colour via `rendom scene set` changes the rendered pixels cleanly
/// while compiling zero shaders (`all kept from before`).
#[test]
fn editing_film_look_colour_via_scene_set_compiles_zero_shaders_and_changes_pixels() {
    let folder = tempfile::tempdir().unwrap();
    let stamp = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let shader = format!(
        "import film; import hit; import names;\n\
         Surface film_surface(Hit hit, float pixel, FilmMoment moment) {{\n\
             Surface s = plainSurface(float3(0.0), 1.0, hit.normal);\n\
             s.mirror = 0.0; s.chalk = 0.0;\n\
             s.glow = filmValue3(LOOK_COLOUR);\n\
             return s;\n\
         }}\n\
         // run {stamp}\n"
    );
    std::fs::write(folder.path().join("flat.slang"), shader).unwrap();
    let scene = serde_json::json!({
        "schema": "rendom.scene/1",
        "name": "cli_look_values",
        "frame": [512, 512],
        "seed": 1,
        "objects": [
            {"name": "coat", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [-0.8, 0.0, 0.0], "look": "hero_coat"},
            {"name": "scarf", "class": "wall", "size": [1.0, 0.5, 1.0], "at": [0.8, 0.0, 0.0], "look": "hero_scarf"}
        ],
        "looks": {
            "hero_coat": {"kind": "material.film", "surface": "flat.slang", "values": {"colour": [0.05, 0.10, 0.25]}},
            "hero_scarf": {"kind": "material.film", "surface": "flat.slang", "values": {"colour": [0.90, 0.05, 0.02]}},
            "night": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
            "end": {"kind": "picture.finish", "values": {"bounces": 0, "grain": 0.0, "bloom": 0.0}}
        },
        "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 0], "target": [0, 0, 0], "vfov": 38}]}]
    });
    std::fs::write(folder.path().join("scene.json"), scene.to_string()).unwrap();
    std::fs::write(
        folder.path().join("time.json"),
        serde_json::json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string(),
    )
    .unwrap();

    let scene_path = folder.path().join("scene.json");
    let before_png = folder.path().join("before.png");
    let after_png = folder.path().join("after.png");

    // Warm compile & baseline render.
    let first = rendom(&[
        "frame",
        "--scene",
        scene_path.to_str().unwrap(),
        "--at",
        "0f",
        "--samples",
        "2",
        "--out",
        before_png.to_str().unwrap(),
    ]);
    assert_eq!(first.code, 0, "{}\n{}", first.envelope, first.log);
    assert!(
        first.log.contains("compiled anew"),
        "cold run must compile flat.slang: {}",
        first.log
    );

    // Edit scarf colour via `rendom scene set`.
    let set = rendom(&[
        "scene",
        "set",
        "looks.hero_scarf.values.colour",
        "[0.05,0.85,0.20]",
        "--scene",
        scene_path.to_str().unwrap(),
        "--by",
        "turner",
    ]);
    assert_eq!(set.code, 0, "{}\n{}", set.envelope, set.log);
    assert_eq!(set.envelope["ok"], true, "{}", set.envelope);

    // Render after colour edit: MUST compile 0 shaders and produce changed pixels!
    let second = rendom(&[
        "frame",
        "--scene",
        scene_path.to_str().unwrap(),
        "--at",
        "0f",
        "--samples",
        "2",
        "--out",
        after_png.to_str().unwrap(),
    ]);
    assert_eq!(second.code, 0, "{}\n{}", second.envelope, second.log);
    assert!(
        second.log.contains("all kept from before"),
        "colour edit must compile 0 shaders, got:\n{}",
        second.log
    );
    let a = read_png(&before_png).unwrap();
    let b = read_png(&after_png).unwrap();
    assert_ne!(a, b, "editing scarf colour must change rendered pixels");
}
