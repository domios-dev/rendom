//! Clay shows what the whole way shows, and waits for nothing: no look, no bake, no light.

mod common {
    pub mod film;
}

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer, Way};
use rendom_scene::Scene;
use std::path::Path;
use std::sync::LazyLock;

static GPU: LazyLock<Device> = LazyLock::new(|| Device::new(DeviceOptions::default()).unwrap());

fn quality(name: &str) -> Quality {
    Quality { size: [180, 320], samples: 4, ..Quality::named(name).unwrap() }
}

fn read(film: &common::film::Film) -> (Scene, FilmTime) {
    let scene = Scene::read("scene.json", &film.scene.to_string()).unwrap();
    (scene, FilmTime::read("time.json", &film.time.to_string()).unwrap())
}

/// A frame, the names of the compiled shaders and the notes.
fn draw(film: &common::film::Film, folder: &Path, quality: &Quality, frame: u32) -> (Drawn, Vec<String>, Vec<String>) {
    let (scene, time) = read(film);
    let mut renderer = Renderer::new(&GPU, Film { scene: &scene, time: &time, folder }, quality).unwrap();
    let started = renderer.start(frame).unwrap();
    let drawn = renderer.finish(started).unwrap();
    let names = renderer.costs().0.iter().map(|cost| cost.name.replace('\\', "/")).collect();
    (drawn, names, renderer.notes().to_vec())
}

fn objects(drawn: &Drawn) -> Vec<u32> {
    let ids = drawn.frame.layers().iter().find(|layer| layer.name() == "ids").unwrap();
    ids.image().pixels().as_u32().unwrap().chunks(2).map(|id| id[0]).collect()
}

/// Pieces, copies, words, named shapes, a plane and the film's own distance function stand where the whole way draws them.
#[test]
fn every_kind_of_thing_stands_where_it_does_in_the_draft() {
    let film = common::film::with_shaders();
    let folder = film.folder();
    let [clay, draft] = ["clay", "draft"].map(quality);
    for frame in [1, 14] {
        let (clay, compiled, notes) = draw(&film, folder.path(), &clay, frame);
        let (draft, ..) = draw(&film, folder.path(), &draft, frame);
        let (here, there) = (objects(&clay), objects(&draft));
        let mut all = there.clone();
        all.sort();
        all.dedup();
        assert!(all.len() >= 9, "only {} things are seen in frame {frame}", all.len());
        for object in all {
            let count = |list: &[u32]| list.iter().filter(|id| **id == object).count() as f32;
            let both = here.iter().zip(&there).filter(|(a, b)| **a == object && a == b).count() as f32;
            // the lens and the shutter of the draft move an edge by a pixel or two
            let around = 5.0 * count(&there).sqrt() + 12.0;
            assert!((count(&there) - both) <= around && (count(&here) - both) <= around,
                "object {object} in frame {frame}: {} pixels of clay, {} of the draft, {both} the same", count(&here), count(&there));
        }
        assert!(clay.picture.pixels().as_f32().unwrap().iter().all(|share| (0.0..=1.0).contains(share)));
        // the film's function once, and nothing of the look or the light
        assert_eq!(compiled.iter().filter(|name| name.contains("clay_field")).count(), 1, "{compiled:?}");
        assert!(!compiled.iter().any(|name| name.contains("/look/") || name.contains("/dust/") || name.contains("checks")), "{compiled:?}");
        assert!(notes.is_empty(), "{notes:?}");
    }
}

#[test]
fn a_film_without_a_distance_function_marches_nowhere() {
    let film = common::film::film();
    let folder = film.folder();
    let (_, compiled, _) = draw(&film, folder.path(), &quality("clay"), 1);
    assert!(!compiled.iter().any(|name| name.contains("field")), "{compiled:?}");
}

#[test]
fn points_are_seen() {
    let film = common::film::film();
    let folder = film.folder();
    let mut without = film.clone();
    without.scene["objects"].as_array_mut().unwrap().retain(|object| object["name"] != "motes");
    let [with, without] = [&film, &without].map(|film| draw(film, folder.path(), &quality("clay"), 1).0);
    let light = |drawn: &Drawn| drawn.picture.pixels().as_f32().unwrap().iter().sum::<f32>();
    assert!(light(&with) > light(&without) + 10.0, "{} and {}", light(&with), light(&without));
}

/// The same frame in any order and alone.
#[test]
fn a_frame_does_not_know_the_one_before_it() {
    let film = common::film::with_shaders();
    let folder = film.folder();
    let (scene, time) = read(&film);
    let quality = quality("clay");
    let mut renderer = Renderer::new(&GPU, Film { scene: &scene, time: &time, folder: folder.path() }, &quality).unwrap();
    let mut picture = |frame| {
        let started = renderer.start(frame).unwrap();
        renderer.finish(started).unwrap().picture.pixels().as_f32().unwrap().to_vec()
    };
    let row: Vec<_> = [6, 7, 8].map(&mut picture).into();
    assert!(row[0] != row[1], "something moves");
    for (frame, there) in [8, 6, 7].map(|frame| (frame, picture(frame))) {
        assert!(row[frame as usize - 6] == there, "frame {frame}");
    }
}

/// The way stands in the identity of clay only, so frames drawn before there was clay stay good.
#[test]
fn the_other_qualities_are_written_as_before() {
    for name in Quality::NAMES {
        let own = Quality::named(name).unwrap();
        let text = serde_json::to_value(&own).unwrap();
        assert_eq!(text.get("way").is_none(), own.way == Way::Full, "{text}");
        assert_eq!(serde_json::from_value::<Quality>(text).unwrap(), own);
    }
}
