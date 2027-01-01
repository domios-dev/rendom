//! Grains in whole frames against numbers that can be calculated by hand. Needs the card.

use rendom_core::FilmTime;
use rendom_core::random::{of_element, unit};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{FileFormat, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{LazyLock, Mutex};

/// With the validation layer: every frame proves that it is silent.
static GPU: LazyLock<Mutex<Device>> = LazyLock::new(|| {
    let options = DeviceOptions {
        validation: true,
        ..Default::default()
    };
    Mutex::new(Device::new(options).unwrap())
});

const SIZE: [u32; 2] = [270, 480];
const FAR: f64 = 20.0;
/// Pixels for each metre at the distance [`FAR`], with the camera of [`scene`].
const PIXELS: f64 = 480.0 / 10.0;

/// A black night. The camera looks level from the zero of the world at a place 20 m away; the picture is 10 m high there.
fn scene(objects: Value, looks: Value) -> Value {
    let vfov = 2.0 * (5.0_f64 / FAR).atan().to_degrees();
    let camera = |at: f64, x: f64| json!({"at": at, "pos": [x, 0, 0], "target": [x, FAR, 0], "vfov": vfov, "focus": FAR});
    let mut all = json!({
        "night": {"kind": "light.sky", "values": {"low": [0, 0, 0], "high": [0, 0, 0]}},
        "air": {"kind": "air.fog", "values": {"haze": 0, "dense": 0}},
    });
    let looks = looks.as_object().unwrap().clone();
    all.as_object_mut().unwrap().extend(looks);
    json!({"schema": "rendom.scene/1", "name": "dust", "frame": [9, 16], "seed": 5, "objects": objects, "looks": all,
        "shots": [{"name": "a", "from": 0, "to": 1, "shutter": 0.5, "camera": [camera(0.0, 0.0)]}]})
}

fn dust(places: &[[f64; 3]], radius: f64) -> Value {
    json!({"name": "dust", "class": "dust", "size": [1, 1, 1], "at": [0, 0, 0], "look": "grains", "build": {"kind": "points",
        "table": {"id": {"u32": (0..places.len()).collect::<Vec<_>>()}, "rest_place": {"vec3": places},
            "rest_radius": {"f32": vec![radius; places.len()]}}}})
}

fn solid(name: &str, look: &str, at: [f64; 3], size: [f64; 3]) -> Value {
    json!({"name": name, "class": "wall", "size": size, "at": at, "look": look, "build": {"kind": "solid"}})
}

/// The linear pictures of these frames, `[r, g, b]` for each pixel.
fn draw_in(folder: &Path, scene: &Value, frames: &[u32], samples: u32) -> Vec<Vec<[f32; 3]>> {
    draw_quality(folder, scene, frames, samples, "draft")
}

fn draw_quality(
    folder: &Path,
    scene: &Value,
    frames: &[u32],
    samples: u32,
    name: &str,
) -> Vec<Vec<[f32; 3]>> {
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = r#"{"rate": [24, 1], "end": 48000, "strikes": {}}"#;
    let time = FilmTime::read("time.json", time).unwrap();
    let quality = Quality {
        size: SIZE,
        samples,
        file: if name == Quality::FAST {
            FileFormat::Png16Small
        } else {
            FileFormat::Png8Fast
        },
        ..Quality::named(name).unwrap()
    };
    let gpu = GPU.lock().unwrap_or_else(|broken| broken.into_inner());
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let draw = |frame: &u32| {
        let started = renderer.start(*frame).unwrap();
        let drawn = renderer.finish(started).unwrap();
        let pixels = drawn.frame.color().unwrap().image().pixels();
        let floats = pixels.as_f32().unwrap();
        floats.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
    };
    frames.iter().map(draw).collect()
}

fn draw(scene: &Value) -> Vec<[f32; 3]> {
    draw_in(Path::new("."), scene, &[0], 8).remove(0)
}

fn sum(picture: &[[f32; 3]]) -> f64 {
    picture.iter().map(|c| f64::from(c[1])).sum()
}

fn at(picture: &[[f32; 3]], x: u32, y: u32) -> f64 {
    f64::from(picture[(y * SIZE[0] + x) as usize][1])
}

fn near(is: f64, wanted: f64, share: f64) {
    assert!((is / wanted - 1.0).abs() < share, "{is}, not {wanted}");
}

fn glowing(more: Value) -> Value {
    let mut values = json!({"colour": [1, 1, 1], "bright": 0, "glow": 1});
    values.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    json!({"grains": {"kind": "material.dust", "values": values}})
}

/// Places spread by chance over a box.
fn cloud(count: u32, low: [f64; 3], high: [f64; 3]) -> Vec<[f64; 3]> {
    let place = |i| {
        std::array::from_fn(|k| {
            low[k] + (high[k] - low[k]) * f64::from(unit(of_element(i, k as u32)))
        })
    };
    (0..count).map(place).collect()
}

#[test]
fn a_grain_has_the_light_of_its_disc_at_every_size() {
    for radius in [0.002, 0.01, 0.05, 0.4] {
        let picture = draw(&scene(json!([dust(&[[0.013, FAR, 0.021]], radius)]), glowing(json!({"soft": 0}))));
        let disc = std::f64::consts::PI * (radius * PIXELS).powi(2);
        near(sum(&picture), disc, 0.005);
    }
}

#[test]
fn resting_grains_keep_their_brightness_while_the_camera_moves() {
    let places = cloud(4000, [-2.0, 18.0, -4.0], [2.0, 22.0, 4.0]);
    let mut looks = glowing(json!({"glow": 0, "bright": 1}));
    looks["moon"] = json!({"kind": "light.key", "values": {"direction": [-0.6, 0.3, 0.5]}});
    let mut film = scene(json!([dust(&places, 0.008)]), looks);
    let mut there = film["shots"][0]["camera"][0].clone();
    // a third of a pixel for each frame
    let far = 7.0 / PIXELS;
    (there["at"], there["pos"], there["target"]) = (json!(1), json!([far, 0, 0]), json!([far, FAR, 0]));
    film["shots"][0]["camera"].as_array_mut().unwrap().push(there);
    let frames: Vec<u32> = (0..8).collect();
    let sums: Vec<f64> = draw_in(Path::new("."), &film, &frames, 8).iter().map(|p| sum(p)).collect();
    println!("{sums:?}");
    for pair in sums.windows(2) {
        near(pair[1], pair[0], 0.005);
    }
}

#[test]
fn an_even_cloud_is_even_up_to_the_edges_of_the_picture() {
    let places = cloud(200_000, [-3.6, FAR, -6.0], [3.6, FAR + 0.01, 6.0]);
    let picture = draw(&scene(json!([dust(&places, 0.01)]), glowing(json!({}))));
    let column = |xs: std::ops::Range<u32>| {
        let count = f64::from(xs.end - xs.start);
        xs.map(|x| (0..SIZE[1]).map(|y| at(&picture, x, y)).sum::<f64>()).sum::<f64>() / count
    };
    near(column(0..5), column(100..170), 0.06);
    near(column(265..270), column(100..170), 0.06);
}

#[test]
fn a_sum_beyond_one_word_is_right() {
    // 40 discs of light 36 on one place: 1440 in each sample, where one word holds 256
    let looks = glowing(json!({"glow": 6, "soft": 0}));
    let picture = draw(&scene(json!([dust(&[[0.0, FAR, 0.0]; 40], 0.3)]), looks));
    near(at(&picture, 135, 240), 1440.0, 0.02);
}

#[test]
fn stones_hide_grains_and_throw_shadows_on_them() {
    let grain = |x: f64, y: f64| draw_grain([x, y, 0.0], "draft");
    let lit = grain(-1.5, FAR);
    assert!(lit > 0.0);
    // behind the wall for the eye, and in its shadow
    assert_eq!(grain(1.5, FAR), 0.0);
    // to the right of the wall the light comes from the left through it
    assert_eq!(grain(2.45, 15.0), 0.0);
}

/// What a grain adds to a picture with a wall.
fn draw_grain(place: [f64; 3], quality: &str) -> f64 {
    let mut looks = glowing(json!({"glow": 0, "bright": 1}));
    looks["moon"] = json!({"kind": "light.key", "values": {"direction": [-1, 0, 0], "size": 0.1}});
    looks["black"] = json!({"kind": "material.plain", "values": {"colour": [0, 0, 0], "mirror": 0}});
    let wall = solid("wall", "black", [1.5, 15.0, 0.0], [1.0, 1.0, 3.0]);
    let draw = |objects, looks| {
        draw_quality(Path::new("."), &scene(objects, looks), &[0], 8, quality).remove(0)
    };
    let with = draw(json!([dust(&[place], 0.05), wall]), looks.clone());
    sum(&with) - sum(&draw(json!([wall]), looks))
}

#[test]
fn fast_depth_and_shadow_hide_grain_light() {
    let grain = |x, y| draw_grain([x, y, 0.0], Quality::FAST);
    let lit = grain(-1.5, FAR);
    assert!(lit > 0.1, "unobstructed grain adds {lit}");
    assert_eq!(grain(1.5, FAR), 0.0);
    assert_eq!(grain(2.45, 15.0), 0.0);
}

#[test]
fn fast_grains_respect_partial_raster_coverage() {
    let mut looks = glowing(json!({}));
    looks["black"] = json!({"kind": "material.plain", "values": {"colour": [0, 0, 0], "mirror": 0}});
    let grain = dust(&[[0.5 / PIXELS, FAR, -0.5 / PIXELS]], 0.02);
    // The front face is at 14.5 m. Its left edge bisects the pixel through the grain.
    let edge = (0.5 / PIXELS) * (14.5 / FAR);
    let wall = solid("wall", "black", [0.5 + edge, 15.0, 0.0], [1.0, 1.0, 3.0]);
    let draw = |objects| {
        let film = scene(objects, looks.clone());
        draw_quality(Path::new("."), &film, &[0], 4, Quality::FAST).remove(0)
    };
    let filled = draw(json!([grain]));
    let half = draw(json!([grain, wall]));
    assert!(at(&filled, 135, 240) > 0.1);
    near(at(&half, 135, 240), 0.5 * at(&filled, 135, 240), 0.001);
}

#[test]
fn fast_grains_are_independent_of_row_and_frame_order() {
    let places = cloud(1024, [-2.0, 18.0, -4.0], [2.0, 22.0, 4.0]);
    let mut looks = glowing(json!({"bright": 1.0, "forward": 0.35}));
    looks["moon"] = json!({"kind": "light.key", "values": {"direction": [-0.6, 0.3, 0.5]}});
    let mut film = scene(json!([dust(&places, 0.015)]), looks);
    let mut moved = film["shots"][0]["camera"][0].clone();
    (moved["at"], moved["pos"], moved["target"]) =
        (json!(1), json!([0.5, 0, 0]), json!([0.5, FAR, 0]));
    film["shots"][0]["camera"]
        .as_array_mut()
        .unwrap()
        .push(moved);
    let draw = |film: &Value, frames| draw_quality(Path::new("."), film, frames, 4, Quality::FAST);
    let frames = draw(&film, &[0, 1, 2]);
    assert!(sum(&frames[1]) > 1.0);
    assert_ne!(frames[0], frames[1]);
    near(sum(&frames[0]), sum(&frames[2]), 0.005);
    assert_eq!(frames[1], draw(&film, &[1])[0]);

    let mut reversed = film.clone();
    let table = reversed["objects"][0]["build"]["table"]
        .as_object_mut()
        .unwrap();
    for column in table.values_mut() {
        for values in column.as_object_mut().unwrap().values_mut() {
            values.as_array_mut().unwrap().reverse();
        }
    }
    assert_eq!(frames[1], draw(&reversed, &[1])[0]);
}

#[test]
fn an_empty_cloud_leaves_fast_pixels_alone() {
    let looks = glowing(json!({}));
    let wall = solid("wall", "black", [0.0, 15.0, 0.0], [1.0; 3]);
    let mut looks = looks;
    looks["black"] = json!({"kind": "material.plain", "values": {"colour": [0.02, 0.03, 0.04]}});
    let draw = |objects| {
        draw_quality(
            Path::new("."),
            &scene(objects, looks.clone()),
            &[0],
            4,
            Quality::FAST,
        )
        .remove(0)
    };
    assert_eq!(draw(json!([wall])), draw(json!([wall, dust(&[], 0.02)])));
}

#[test]
fn light_is_that_of_a_ball_and_fog_takes_its_share() {
    let of = |forward: f64, haze: f64| {
        let mut looks = glowing(json!({"glow": 0, "bright": 1, "forward": forward}));
        looks["moon"] = json!({"kind": "light.key", "values": {"direction": [-1, 0, 0], "colour": [1, 1, 1], "strength": 2}});
        // this fog shows nothing of its own
        looks["air"] = json!({"kind": "air.fog", "values": {"haze": haze, "dense": 0, "key": 0, "colour": [0, 0, 0], "halo": 0}});
        sum(&draw(&scene(json!([dust(&[[0.0, FAR, 0.0]], 0.05)]), looks)))
    };
    let disc = std::f64::consts::PI * (0.05 * PIXELS).powi(2);
    // a white ball lit from all sides in turn shows a quarter of the light on a face
    near(of(0.0, 0.0), 0.25 * 2.0 * disc, 0.01);
    near(of(0.0, 0.05), 0.25 * 2.0 * disc * (-0.05 * FAR).exp(), 0.01);
    // from the side, by the formula of Henyey and Greenstein
    near(of(0.5, 0.0), 0.25 * 2.0 * disc * 0.75 / 1.25_f64.powf(1.5), 0.02);
}

#[test]
fn water_shows_a_grain_as_bright_as_a_glowing_stone() {
    let water = json!({"name": "lake", "class": "water", "size": [400, 400, 2], "at": [0, 0, -3], "look": "calm", "build": {"kind": "plane"}});
    let calm = json!({"kind": "material.water", "values": {"ripple_height": 0, "roughness": 0.03, "colour": [0, 0, 0]}});
    let share = |thing: Value, mut looks: Value| {
        looks["calm"] = calm.clone();
        looks["finish"] = json!({"kind": "picture.finish", "values": {"dots": 1000}});
        let picture = draw_in(Path::new("."), &scene(json!([thing, water]), looks), &[0], 32).remove(0);
        // the level of the eye is the middle of the picture, all water lies below it
        let (above, below) = picture.split_at((SIZE[0] * SIZE[1] / 2) as usize);
        sum(below) / sum(above)
    };
    let grain = share(dust(&[[0.0, FAR, 1.0]], 0.15), glowing(json!({})));
    let stone = json!({"glowing": {"kind": "material.plain", "values": {"colour": [0, 0, 0], "mirror": 0, "glow": [1, 1, 1]}}});
    let stone = share(solid("lamp", "glowing", [0.0, FAR, 1.0], [0.27, 0.01, 0.27]), stone);
    println!("in water: grain {grain}, stone {stone}");
    assert!(stone > 0.05);
    near(grain, stone, 0.08);
}

#[test]
fn a_fast_spark_leaves_a_stroke_without_gaps_and_loses_no_light() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("fly.slang"),
        "FlyOut fly(FlyIn my) { return { my.place + my.speed * (float(my.tick) / 48000.0) }; }").unwrap();
    let place = json!([{"name": "place", "kind": "vec3"}]);
    let film = |streak: f64, quality: &str| {
        let mut spark = dust(&[[-1.8, FAR, 0.0]], 0.02);
        // 48 m/s, one metre while the shutter is open: 48 pixels
        spark["build"]["operators"] = json!([{"name": "fly", "operator": "fly", "set": {"speed": [48, 0, 0]}}]);
        let mut film = scene(json!([spark]), glowing(json!({"streak": streak})));
        film["film"] = json!({"operators": [{"name": "fly", "about": "flies", "file": "fly.slang", "reads": place, "writes": place, "parameters": {"speed": "vector"}}]});
        draw_quality(folder.path(), &film, &[0], 8, quality).remove(0)
    };
    let disc = std::f64::consts::PI * (0.02 * PIXELS).powi(2);
    let begins = (135.0 - 1.8 * PIXELS) as u32;
    for quality in [Quality::DEFAULT, Quality::FAST] {
        for (streak, long) in [(1.0, 48), (2.0, 96), (0.0, 0)] {
            let picture = film(streak, quality);
            near(sum(&picture), disc, 0.01);
            let column = |x: u32| (0..SIZE[1]).map(|y| at(&picture, x, y)).sum::<f64>();
            for x in 4..u32::max(long, 4) - 4 {
                // the last stroke ends a tick before the shutter closes, and so is 0.8 % shorter and brighter
                near(column(begins + x), disc / f64::from(long), 0.02);
            }
            assert_eq!(column(begins + long + 4), 0.0, "streak {streak}");
        }
    }
}

#[test]
fn a_second_time_gives_the_same_bits() {
    let places = cloud(50_000, [-2.0, 6.0, -4.0], [2.0, 30.0, 4.0]);
    let mut looks = glowing(json!({"bright": 2}));
    looks["moon"] = json!({"kind": "light.key", "values": {"direction": [-0.6, 0.3, 0.5]}});
    let film = scene(json!([dust(&places, 0.02)]), looks);
    let pictures = draw_in(Path::new("."), &film, &[3, 3], 16);
    assert!(sum(&pictures[0]) > 0.0);
    assert!(pictures[0] == pictures[1]);
}

#[test]
fn points_need_a_look_of_their_kind() {
    let check = |scene: &Value| {
        let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
        let errors = rendom_render::points::check(&scene);
        errors.into_iter().map(|e| e.code.to_string()).collect::<Vec<_>>()
    };
    let stone = json!({"grains": {"kind": "material.plain"}});
    assert_eq!(check(&scene(json!([dust(&[[0.0; 3]], 1.0)]), stone)), ["render.points_look"]);
    let wall = solid("wall", "grains", [0.0, 9.0, 0.0], [1.0; 3]);
    assert_eq!(check(&scene(json!([wall]), glowing(json!({})))), ["render.points_look"]);
    assert!(check(&scene(json!([dust(&[[0.0; 3]], 1.0)]), glowing(json!({})))).is_empty());
}

#[test]
fn the_strokes_of_the_samples_join() {
    for rounds in [1, 2, 3, 4, 7, 8, 22, 64] {
        let count = rendom_dust::samples(rounds);
        let mut begins: Vec<i64> = (0..count)
            .map(|s| rendom_core::time::sample_tick(rendom_core::Tick(0), rendom_core::Tick(8000), s).0)
            .collect();
        begins.sort();
        let even: Vec<i64> = (0..i64::from(count)).map(|i| i * 8000 / i64::from(count)).collect();
        assert_eq!(begins, even);
        assert!(count <= rounds);
    }
}
