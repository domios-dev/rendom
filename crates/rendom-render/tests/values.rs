//! Values that operators of a film write for single pieces, on their way into the picture.

use rendom_core::time::sample_tick;
use rendom_core::{FilmTime, Name, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, ENGINE, Film, FrameInputs, Quality, Renderer};
use rendom_scene::{Scene, state_at};
use serde_json::{Value, json};
use std::sync::{LazyLock, Mutex};

static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

const SIDE: usize = 10;

/// Glows from the start and falls to a half every 0.1 s times (1 + weight).
const COOL: &str = "CoolOut cool(CoolIn my)\n{\n    float seconds = float(max(my.tick - my.at, 0)) / 48000.0;\n    \
                    return { exp2(-seconds / (0.1 * (1.0 + my.weight))) };\n}\n";

fn plain_heat(weight: f32, tick: i64) -> f64 {
    let seconds = tick.max(0) as f64 / 48_000.0;
    (-seconds / (0.1 * (1.0 + f64::from(weight)))).exp2()
}

const GLOW: &str = "import film;\nimport hit;\nimport names;\nSurface film_surface(Hit hit, float pixel, FilmMoment moment)\n{\n    \
                    Surface s = plainSurface(float3(0.0), 1.0, hit.normal);\n    s.glow = float3(piece_heat(hit), piece_soot(hit), 0.25);\n    return s;\n}\n";

fn weight(i: usize) -> f32 {
    i as f32 / 40.0
}

/// A hundred stones that lie still from the first tick, whatever comes before, and cool.
fn film() -> Value {
    let rows = 0..SIDE * SIDE;
    let place = |i: usize| [(i % SIDE) as f32 - 4.5, 0.0, (i / SIDE) as f32 - 4.5];
    let ports = |list: &[(&str, &str)]| -> Vec<Value> {
        let one = |(name, kind): &(&str, &str)| json!({"name": name, "kind": kind});
        list.iter().map(one).collect()
    };
    json!({"schema": "rendom.scene/1", "name": "t", "frame": [1, 1], "seed": 3,
        "film": {"operators": [{"name": "cool", "about": "cools", "file": "cool.slang", "reads": ports(&[("weight", "f32")]),
            "writes": ports(&[("heat", "f32")]), "parameters": {"at": "time"}}]},
        "objects": [
            // before the others, so that a row in the joined buffers is not the row in the table; it has soot and no heat
            {"name": "bar", "class": "wall", "size": [10, 1, 0.8], "at": [0, 0, 5.6], "look": "hot",
             "build": {"kind": "solid", "extra": {"soot": {"f32": [0.75]}}}},
            {"name": "stones", "class": "wall", "size": [10, 1, 10], "at": [0, 0, 0], "look": "hot",
             "build": {"kind": "pieces",
                "table": {"id": {"u32": rows.clone().collect::<Vec<_>>()}, "rest_place": {"vec3": rows.clone().map(place).collect::<Vec<_>>()},
                    "full_size": {"vec3": vec![[0.8, 0.8, 0.8]; SIDE * SIDE]}, "weight": {"f32": rows.map(weight).collect::<Vec<_>>()}},
                "operators": [{"name": "cooling", "operator": "cool", "set": {"at": 0}},
                              {"name": "still", "operator": "stop", "inputs": ["cooling"], "set": {"at": 0}}]}}],
        "looks": {"hot": {"kind": "material.film", "surface": "glow.slang"},
            "night": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
            "end": {"kind": "picture.finish", "values": {"bounces": 0}}},
        "shots": [{"name": "s", "from": 0, "to": 2, "shutter": 1.0,
            "camera": [{"at": 0, "pos": [0, -30, 0.5], "target": [0, 0, 0.5], "vfov": 24}]}]})
}

struct Stage {
    folder: tempfile::TempDir,
    scene: Scene,
    time: FilmTime,
    quality: Quality,
}

impl Stage {
    fn new(film: &Value, surface: &str) -> Self {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("cool.slang"), COOL).unwrap();
        std::fs::write(folder.path().join("glow.slang"), surface).unwrap();
        let time = json!({"rate": [24, 1], "end": 96000, "strikes": {}}).to_string();
        Self {
            folder,
            scene: Scene::read("scene.json", &film.to_string()).unwrap(),
            time: FilmTime::read("time.json", &time).unwrap(),
            quality: Quality {
                size: [320, 320],
                samples: 8,
                ..Quality::named("draft").unwrap()
            },
        }
    }

    fn renderer(&self) -> Result<Renderer<'_>, rendom_core::Error> {
        let film = Film {
            scene: &self.scene,
            time: &self.time,
            folder: self.folder.path(),
            rows: None,
        };
        let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
        Renderer::new(&gpu, film, &self.quality)
    }
}

fn draw(renderer: &mut Renderer, frame: u32) -> Drawn {
    let started = renderer.start(frame).unwrap();
    renderer.finish(started).unwrap()
}

fn colour(drawn: &Drawn) -> &[f32] {
    let image = drawn.frame.color().unwrap().image();
    image.pixels().as_f32().unwrap()
}

#[test]
fn a_hundred_stones_show_the_heat_that_the_plain_version_says_also_in_an_open_shutter() {
    let stage = Stage::new(&film(), GLOW);
    let mut renderer = stage.renderer().unwrap();
    let stones = Name::new("stones").unwrap().object_id().0;
    let bar = Name::new("bar").unwrap().object_id().0;
    for frame in [0_i64, 5, 13] {
        let drawn = draw(&mut renderer, frame as u32);
        let ids = drawn.frame.layer("ids").unwrap().image().pixels();
        let ids: Vec<&[u32]> = ids.as_u32().unwrap().chunks(2).collect();
        let open = stage.time.rate.frame_to_tick(frame);
        let state = state_at(&stage.scene, &stage.time.strikes, open).unwrap();
        let length = stage.time.rate.shutter(frame, state.shutter);
        let (mut worst, mut blur) = (0.0_f64, 0.0_f64);
        for id in 0..(SIDE * SIDE) as u32 {
            let own = |at: &usize| ids[*at] == [stones, id];
            let pixels: Vec<usize> = (0..ids.len()).filter(own).collect();
            // the pixel in its middle, away from the edges
            let mean = |of: fn(usize) -> usize| {
                pixels.iter().map(|at| of(*at)).sum::<usize>() / pixels.len()
            };
            let at = 320 * mean(|at| at / 320) + mean(|at| at % 320);
            let samples = (0..stage.quality.samples).map(|s| sample_tick(open, length, s));
            let heat: Vec<f64> = samples
                .map(|t: Tick| plain_heat(weight(id as usize), t.0))
                .collect();
            let mean = heat.iter().sum::<f64>() / heat.len() as f64;
            let seen = &colour(&drawn)[3 * at..3 * at + 3];
            worst = worst.max((f64::from(seen[0]) - mean).abs());
            blur = blur.max((heat[0] - mean).abs());
            assert_eq!(seen[1], 0.0, "stones have no soot");
        }
        println!("frame {frame}: {worst:.1e} apart; the first sample alone would be {blur:.3} off");
        assert!(worst < 2e-6 && blur > 0.001, "frame {frame}: {worst}");
        let at = ids.iter().position(|id| id[0] == bar).unwrap() + 320 * 5 + 40;
        assert_eq!(colour(&drawn)[3 * at..3 * at + 2], [0.0, 0.75]);
    }
}

/// `still` keeps the light of what rests. These stones rest, and all the same they are darker in each frame.
#[test]
fn a_stone_that_lies_still_and_cools_is_never_remembered() {
    let mut film = film();
    film["looks"]["end"]["values"] = json!({"bounces": 1, "still": 1, "bake": 1});
    // without the cooling the same picture is remembered, so the way to go wrong is open
    let mut resting = film.clone();
    resting["objects"][1]["build"]["operators"] = json!([]);
    resting["objects"][1]["build"]["table"]["heat"] = json!({"f32": vec![0.5; SIDE * SIDE]});
    let stage = Stage::new(&resting, GLOW);
    let mut renderer = stage.renderer().unwrap();
    draw(&mut renderer, 3);
    assert!(draw(&mut renderer, 4).remembered.read > 0 && renderer.baked_bytes() > 0);

    let stage = Stage::new(&film, GLOW);
    let mut with = stage.renderer().unwrap();
    let mut without = stage.renderer().unwrap();
    without.remember(0);
    let mut before: Vec<f32> = Vec::new();
    for frame in 3..7 {
        let [a, b] = [&mut with, &mut without].map(|renderer| draw(renderer, frame));
        let differ = colour(&a)
            .iter()
            .zip(colour(&b))
            .filter(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differ.count(), 0, "frame {frame}: {:?}", a.remembered);
        assert_ne!(before, colour(&a), "it cools");
        before = colour(&a).to_vec();
    }
}

/// The stones lie still from the first tick on, so only their heat hangs on the strike.
#[test]
fn a_moved_strike_makes_the_frames_outdated_in_which_a_resting_stone_cools() {
    let mut film = film();
    film["objects"][1]["build"]["operators"][0]["set"]["at"] = json!("beat");
    let stage = Stage::new(&film, GLOW);
    let of = |beat: i64| {
        let time = json!({"rate": [24, 1], "end": 96000, "strikes": {"beat": beat}}).to_string();
        let inputs = FrameInputs {
            frame: 0,
            scene: &stage.scene,
            time: &FilmTime::read("time.json", &time).unwrap(),
            shaders: &[],
            quality: &stage.quality,
            caches: &[],
            pictures: rendom_render::Pictures::none(),
            engine: ENGINE,
            tracing: "",
        };
        inputs.identities(0..40).unwrap()
    };
    let (a, b) = (of(20_000), of(30_000));
    assert!(a.iter().zip(&b).all(|(a, b)| a != b));
}

#[test]
fn a_value_that_no_piece_has_is_refused_in_the_file_of_the_author() {
    let stage = Stage::new(&film(), &GLOW.replace("piece_heat", "piece_heta"));
    let error = stage.renderer().err().unwrap();
    let place = error.place.as_ref().unwrap();
    assert_eq!(place.line, 7, "{error}");
    assert!(place.file.ends_with("glow.slang"), "{error}");
    assert!(error.next.contains("piece_"), "{error}");
}
