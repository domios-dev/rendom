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

/// Pixels by which an edge may differ.
const REACH: i32 = 3;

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
    let mut renderer = Renderer::new(&GPU, Film { scene: &scene, time: &time, folder, rows: None }, quality).unwrap();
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
        assert!(all.len() >= 7, "only {} things are seen in frame {frame}", all.len());
        // the draft hews the edges of stones, and its lens and shutter move them a little: an edge may lie so far away
        let near = |list: &[u32], at: usize, object: u32| {
            let (x, y) = ((at % 180) as i32, (at / 180) as i32);
            let around = (-REACH..=REACH).flat_map(|v| (-REACH..=REACH).map(move |u| (x + u, y + v)));
            let mut inside = around.filter(|(x, y)| (0..180).contains(x) && (0..320).contains(y));
            inside.any(|(x, y)| list[(y * 180 + x) as usize] == object)
        };
        for (one, other, who) in [(&here, &there, "the draft"), (&there, &here, "clay")] {
            let far = |at: &usize| !near(other, *at, one[*at]);
            let far: Vec<_> = (0..one.len()).filter(far).map(|at| (at % 180, at / 180, one[at], other[at])).collect();
            assert!(far.len() <= 12, "frame {frame}: {who} lacks {} pixels: {:?}", far.len(), &far[..12]);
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

/// Such a function has no place for the values of the film, and is drawn all the same.
#[test]
fn a_distance_function_that_reads_no_value_is_drawn() {
    let mut film = common::film::with_shaders();
    let plain = film.files["field.slang"].replace("filmValue(VALUE_PANE_GLOW)", "1.0");
    assert!(!plain.contains("filmValue"));
    film.files.insert("field.slang".into(), plain);
    let folder = film.folder();
    let (drawn, ..) = draw(&film, folder.path(), &quality("clay"), 1);
    let ball = read(&film).0.objects.iter().find(|object| object.name.as_str() == "ball").unwrap().id().0;
    assert!(objects(&drawn).contains(&ball));
}

/// The same frame in any order and alone.
#[test]
fn a_frame_does_not_know_the_one_before_it() {
    let film = common::film::with_shaders();
    let folder = film.folder();
    let (scene, time) = read(&film);
    let quality = quality("clay");
    let mut renderer = Renderer::new(&GPU, Film { scene: &scene, time: &time, folder: folder.path(), rows: None }, &quality).unwrap();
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

/// Linear colours of the pixels that show an object.
fn colours(drawn: &Drawn, object: u32) -> Vec<[f32; 3]> {
    let all = drawn.frame.color().unwrap().image().pixels().as_f32().unwrap();
    let own = objects(drawn).into_iter().zip(all.chunks(3)).filter(|(id, _)| *id == object);
    own.map(|(_, colour)| [colour[0], colour[1], colour[2]]).collect()
}

fn number(film: &common::film::Film, name: &str) -> u32 {
    read(film).0.objects.iter().find(|object| object.name.as_str() == name).unwrap().id().0
}

/// The test film without its points, which add their light.
fn bare() -> common::film::Film {
    let mut film = common::film::with_shaders();
    film.scene["objects"].as_array_mut().unwrap().retain(|object| object["name"] != "motes");
    film
}

/// A look with bands shows these colours and no others, a wall throws its shadow, and no shader of a look is compiled.
#[test]
fn raw_shows_the_bands_of_the_film_and_the_shadow_of_the_key() {
    const BANDS: [[f32; 4]; 3] = [[0.02, 0.03, 0.2, 0.0], [0.1, 0.5, 0.1, 0.3], [0.9, 0.6, 0.2, 0.7]];
    let mut film = bare();
    film.scene["looks"]["checks"]["values"]["bands"] = serde_json::json!(BANDS);
    let folder = film.folder();
    let quality = Quality { samples: 1, ..quality("raw") };
    // how many pixels of the box show each band; a line at an edge makes it darker, up to a third
    let count = |film: &common::film::Film| {
        let (drawn, compiled, _) = draw(film, folder.path(), &quality, 1);
        assert!(!compiled.iter().any(|name| name.contains("checks") || name.contains("/look/")), "{compiled:?}");
        let mut count = [0; 3];
        for colour in colours(&drawn, number(film, "box")) {
            let is = |band: &[f32; 4]| {
                let share = colour[0] / band[0];
                (0.6..1.001).contains(&share) && (1..3).all(|i| (colour[i] - share * band[i]).abs() < 1e-4)
            };
            count[BANDS.iter().position(is).unwrap_or_else(|| panic!("{colour:?} is no band"))] += 1;
        }
        count
    };
    let free = count(&film);
    assert!(free[1] + free[2] > 100, "the box is lit: {free:?}");
    // a roof over the box, out of the picture
    let roof = serde_json::json!({"name": "roof", "class": "free", "size": [30, 30, 0.1], "at": [0, 0, 6], "look": "stone"});
    film.scene["objects"].as_array_mut().unwrap().push(roof);
    let dark = count(&film);
    assert!(dark[1] + dark[2] == 0 && dark[0] > 100, "in the shadow {dark:?}, without it {free:?}");
}

/// The march of the camera's rays answers for the shadow, too.
#[test]
fn a_distance_function_throws_a_shadow_in_raw() {
    let mut film = bare();
    let ball = film.scene["objects"].as_array_mut().unwrap().iter_mut().find(|object| object["name"] == "ball").unwrap();
    // room for a roof of the same function
    ball["size"] = serde_json::json!([30, 30, 14]);
    let field = |roof: f32| format!(
        "import film;\nimport names;\nFieldPoint film_distance(float3 place, FilmMoment moment)\n{{\n    float3 own = place - float3(-1.4, -0.8, 0.4);\n    \
         return {{ min(length(own) - 0.3, abs(place.z - {roof:.1}) - 0.1), OBJECT_BALL, own }};\n}}\n"
    );
    let light = |film: &common::film::Film| {
        let folder = film.folder();
        let (drawn, ..) = draw(film, folder.path(), &quality("raw"), 1);
        let all = colours(&drawn, number(film, "box"));
        all.iter().flatten().sum::<f32>() / all.len() as f32
    };
    film.files.insert("field.slang".into(), field(6.0));
    let under = light(&film);
    film.files.insert("field.slang".into(), field(60.0));
    let free = light(&film);
    assert!(under < 0.7 * free, "{under} under the roof, {free} without it");
}

/// The shader of a look reads the same bands, by the light it wants.
#[test]
fn a_surface_of_the_film_reads_its_bands() {
    let mut film = bare();
    film.scene["looks"]["checks"]["values"]["bands"] = serde_json::json!([[0.0, 0.0, 9.0], [0.0, 9.0, 0.0, 0.5]]);
    let blue_and_green = |light: f32| {
        let mut film = film.clone();
        let surface = format!(
            "import film;\nimport hit;\nimport names;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{{\n    \
             Surface s = plainSurface(float3(0.0), 1.0, hit.normal);\n    s.glow = filmBand({light:.1});\n    return s;\n}}\n"
        );
        film.files.insert("checks.slang".into(), surface);
        let (drawn, ..) = draw(&film, film.folder().path(), &quality("draft"), 1);
        let all = colours(&drawn, number(&film, "box"));
        [2, 1].map(|i| all.iter().map(|colour| colour[i]).sum::<f32>())
    };
    let [blue, green] = blue_and_green(0.4);
    assert!(blue > 10.0 * green, "{blue} {green}");
    let [blue, green] = blue_and_green(0.6);
    assert!(green > 10.0 * blue, "{blue} {green}");
}
