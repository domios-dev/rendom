//! Quality has five fields, and the identity of a frame notices every change.

use rendom_core::{Column, Digest, FilmTime, Table, Tick};
use rendom_render::{FrameInputs, Quality};
use rendom_scene::{Build, Scene};
use rendom_sim::Bake;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

/// A stored simulation that has begun before the film.
fn bake(text: &[u8]) -> Bake {
    Bake {
        digest: Digest::of(text),
        at: Tick(-1),
        end: Tick(9),
        objects: Vec::new(),
    }
}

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
    let all = search(&words[1..words.len() - 2]);
    assert!(all.contains("crates/rendom-render/src/quality.rs:"));
    assert!(all.contains("crates/rendom-render/src/view.rs:"));
    assert!(
        all.lines().all(|line| line.starts_with("crates/rendom-render/src/quality.rs:")
            || line.starts_with("crates/rendom-render/src/view.rs:")),
        "{all}"
    );
}

#[test]
fn a_quality_must_fit_the_shape_of_the_scene() {
    let (scene, _) = fixture();
    for name in Quality::NAMES {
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
    let caches = [bake(b"bake")];
    let first = FrameInputs {
        frame: 7,
        scene: &scene,
        time: &time,
        shaders: &shaders,
        quality: &quality,
        caches: &caches,
        pictures: rendom_render::Pictures::none(),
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
    let other_caches = [bake(b"new bake")];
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
    for inputs in &changed {
        assert_eq!(inputs.film().frame(inputs.frame), inputs.identity());
    }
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

/// Each frame wrote the whole scene anew before: minutes for a film of 100,000 pieces.
#[test]
fn the_identities_of_a_long_film_take_less_than_a_second() {
    const PIECES: usize = 100_000;
    let (mut scene, time) = fixture();
    let some = |seed: usize| move |i: usize| ((i * 7919 + seed) % 100_003) as f32 * 0.00137;
    let vec3 = |seed: usize| {
        let row = |i| [some(seed)(i), some(seed + 1)(i), some(seed + 2)(i)];
        Column::Vec3((0..PIECES).map(row).collect())
    };
    let table = Table::default()
        .with("id", Column::U32((0..PIECES as u32).collect()))
        .with("rest_place", vec3(1))
        .with("full_size", vec3(4))
        .with("start_place", vec3(7))
        .with("spin", vec3(10))
        .with("lift", Column::F32((0..PIECES).map(some(13)).collect()))
        .with("arrive", Column::I32((0..PIECES as i32).collect()));
    scene.objects[4].build = Build::Pieces {
        table,
        shapes: vec![],
        operators: Default::default(),
    };
    let quality = Quality::named("final").unwrap();
    let inputs = FrameInputs {
        frame: 0,
        scene: &scene,
        time: &time,
        shaders: &[],
        quality: &quality,
        caches: &[],
        pictures: rendom_render::Pictures::none(),
        engine: rendom_render::ENGINE,
        tracing: "instances, rebuild, query",
    };
    let start = std::time::Instant::now();
    let film = inputs.film();
    let all: std::collections::BTreeSet<_> = (0..2_600).map(|frame| film.frame(frame)).collect();
    let took = start.elapsed();
    println!("{took:?}");
    assert_eq!(all.len(), 2_600);
    // Without optimisation the same takes many times longer and says nothing.
    assert!(
        cfg!(debug_assertions) || took.as_secs_f64() < 1.0,
        "{took:?}"
    );
    // One value of one piece changes them all.
    let mut other = scene.clone();
    let Build::Pieces { table, .. } = &mut other.objects[4].build else {
        unreachable!()
    };
    let Some(Column::F32(lift)) = table
        .columns
        .values_mut()
        .find(|c| matches!(c, Column::F32(_)))
    else {
        unreachable!()
    };
    lift[77_777] += 0.001;
    let inputs = FrameInputs {
        scene: &other,
        ..inputs
    };
    assert_ne!(inputs.film(), film);
}

#[test]
fn progressive_final_matches_the_still_and_stops_at_a_cancelled_checkpoint() {
    use rendom_gpu::{Device, DeviceOptions, Memory};
    use rendom_render::{Film, PictureOut, Renderer, for_file};
    use std::path::Path;

    let (scene, time) = fixture();
    let film = Film { scene: &scene, time: &time, folder: Path::new(FOLDER), rows: None };
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let mut quality = Quality::named(Quality::FILM).unwrap();
    quality.size = [90, 160];
    let mut still = Renderer::new(&gpu, film, &quality).unwrap();
    still.remember(0);
    let frame = still.start(8).unwrap();
    let drawn = still.finish(frame).unwrap();
    let png = for_file(&drawn, quality.file).unwrap();
    let expected = png.color().unwrap().image().pixels().as_u16().unwrap();

    let mut play = Renderer::new(&gpu, film, &quality).unwrap();
    play.remember(0);
    play.set_picture_out(PictureOut::GpuImage).unwrap();
    let mut seen = Vec::new();
    let cancelled = play.start_progressive(8, |preview| {
        if let Some((samples, _)) = preview {
            seen.push(samples);
            return false;
        }
        true
    });
    assert!(matches!(cancelled, Err(error) if error.code == "render.cancelled"));
    assert_eq!(seen, [1]);
    let frame = play.start_progressive(8, |preview| {
        if let Some((samples, _)) = preview {
            seen.push(samples);
        }
        true
    }).unwrap();
    let (picture, _) = play.finish_gpu_image(frame).unwrap();
    assert!(seen.ends_with(&[1, 2, 4, 8, 16, 24]), "{seen:?}");
    assert_eq!(picture.desc().format, rendom_gpu::Format::Rgba16Unorm);
    let read = gpu.buffer("progressive parity", picture.desc().bytes(), Memory::Readback).unwrap();
    let mut commands = gpu.commands().unwrap();
    commands.copy_image_to_buffer(&picture, &read).unwrap();
    let flight = gpu.submit(commands).unwrap();
    gpu.wait(&flight, "progressive parity").unwrap();
    let rgba = read.read().unwrap();
    let rgb: Vec<u16> = rgba.chunks_exact(8).flat_map(|pixel| {
        [0, 2, 4].map(|i| u16::from_le_bytes([pixel[i], pixel[i + 1]]))
    }).collect();
    let mismatch = rgb.iter().zip(expected).enumerate()
        .find(|(_, (render, still))| render != still);
    assert_eq!(mismatch, None);
    assert_eq!(rgb.len(), expected.len());
}
