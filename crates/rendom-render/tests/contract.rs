//! Quality has five fields, and the identity of a frame notices every change.

use rendom_core::{Digest, FilmTime, Tick};
use rendom_render::{FrameInputs, Quality};
use rendom_scene::Scene;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

fn fixture() -> (Scene, FilmTime) {
    let text = |file: &str| std::fs::read_to_string(format!("{FOLDER}/{file}")).unwrap();
    let scene = Scene::read("scene.json", &text("scene.json")).unwrap();
    (scene, serde_json::from_str(&text("time.json")).unwrap())
}

#[test]
fn quality_has_exactly_five_fields() {
    let value = serde_json::to_value(Quality::named("draft").unwrap()).unwrap();
    let mut fields: Vec<_> = value.as_object().unwrap().keys().cloned().collect();
    fields.sort();
    assert_eq!(fields, ["denoise", "file", "half_size", "samples", "size"]);
    assert_eq!(Quality::named("best").unwrap_err().code, "quality.unknown");
}

/// The search of `docs/ARCHITECTURE.md`, section 3, point 5, taken from there.
#[test]
fn nobody_else_asks_which_quality_is_drawn() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let document = std::fs::read_to_string(format!("{root}/docs/ARCHITECTURE.md")).unwrap();
    let start = document.find("git grep -nE").unwrap();
    let command = document[start..].split('`').next().unwrap();
    let words: Vec<&str> = command
        .split(' ')
        .map(|word| word.trim_matches('\''))
        .collect();
    let search = |words: &[&str]| {
        let mut git = std::process::Command::new("git");
        let output = git.args(words).current_dir(root).output().unwrap();
        String::from_utf8(output.stdout).unwrap()
    };
    assert_eq!(search(&words[1..]), "");
    // Without the exception it finds the one file, so it does look somewhere.
    let all = search(&words[1..words.len() - 1]);
    let one = |line: &str| line.starts_with("crates/rendom-render/src/quality.rs:");
    assert!(!all.is_empty() && all.lines().all(one), "{all}");
}

#[test]
fn a_quality_must_fit_the_shape_of_the_scene() {
    let (scene, _) = fixture();
    for name in ["draft", "look", "final"] {
        assert!(
            Quality::named(name).unwrap().check(&scene).is_empty(),
            "{name}"
        );
    }
    let wrong = Quality {
        size: [1920, 1080],
        samples: 0,
        ..Quality::named("draft").unwrap()
    };
    let codes: Vec<_> = wrong.check(&scene).into_iter().map(|e| e.code).collect();
    assert_eq!(codes, ["quality.wrong_shape", "quality.no_samples"]);
}

#[test]
fn the_engine_is_named_by_its_source() {
    let (version, source) = rendom_render::ENGINE.split_once(' ').unwrap();
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
    assert!(source.len() == 16 && source.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn every_change_gives_another_identity() {
    let (scene, time) = fixture();
    let quality = Quality::named("final").unwrap();
    let shaders = [("film.slang".to_owned(), Digest::of(b"a"))];
    let caches = [Digest::of(b"bake")];
    let first = FrameInputs {
        frame: 7,
        scene: &scene,
        time: &time,
        shaders: &shaders,
        quality: &quality,
        caches: &caches,
        engine: "0.1.0 abc",
        tracing: "instances, rebuild, query",
    };
    assert_eq!(first.identity(), first.identity());

    let mut other_scene = scene.clone();
    let stone = other_scene.looks.values_mut().next().unwrap();
    stone.values.values_mut().next().unwrap()[0] += 0.001;
    let mut other_time = time.clone();
    *other_time.strikes.0.values_mut().next().unwrap() = Tick(48_001);
    let other_quality = Quality {
        samples: 65,
        ..quality.clone()
    };
    let other_shaders = [("film.slang".to_owned(), Digest::of(b"b"))];
    let other_caches = [Digest::of(b"new bake")];
    let changed = [
        FrameInputs { frame: 8, ..first },
        FrameInputs {
            scene: &other_scene,
            ..first
        },
        FrameInputs {
            time: &other_time,
            ..first
        },
        FrameInputs {
            quality: &other_quality,
            ..first
        },
        FrameInputs {
            shaders: &other_shaders,
            ..first
        },
        FrameInputs {
            caches: &other_caches,
            ..first
        },
        FrameInputs {
            engine: "0.1.0 abd",
            ..first
        },
        FrameInputs {
            tracing: "instances, refit, query",
            ..first
        },
    ];
    let mut all: Vec<_> = changed.iter().map(FrameInputs::identity).collect();
    all.push(first.identity());
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 9);

    let longer = FilmTime {
        end: Tick(999_999),
        ..time.clone()
    };
    assert_eq!(
        FrameInputs {
            time: &longer,
            ..first
        }
        .identity(),
        first.identity()
    );
}
