//! Time and error of a frame with and without memory and bake, for the race in the speed of the film.
//!
//! `race compile SCENE...` makes all shaders and draws nothing. `race time SCENE FRAME...` gives milliseconds on the
//! card: whole, whole with a bake to use, and with a memory of the frame before. `race error REF_FOLDER SCENE FRAME...`
//! compares with 1,024 samples without either; the reference is kept in the folder.
use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use std::path::Path;

fn scene_of(path: &Path, change: impl Fn(&mut serde_json::Value)) -> Scene {
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    change(&mut json);
    if json["film"].is_null() {
        json.as_object_mut().unwrap().remove("film");
    }
    // beside the scene, because its paths are relative to it
    let own = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&own, json.to_string()).unwrap();
    let scene = Scene::load_file(&own);
    std::fs::remove_file(&own).unwrap();
    scene.unwrap()
}

fn floats(drawn: &Drawn) -> [Vec<f32>; 2] {
    let linear = drawn.frame.color().unwrap().image().pixels();
    [
        linear.as_f32().unwrap().to_vec(),
        drawn.picture.pixels().as_f32().unwrap().to_vec(),
    ]
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

fn mean(a: &[f32]) -> f64 {
    a.iter().map(|v| f64::from(*v)).sum::<f64>() / a.len() as f64
}

fn median(mut all: Vec<f64>) -> f64 {
    all.sort_by(f64::total_cmp);
    all[all.len() / 2]
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let time_of = |scene: &Path| {
        let file = scene.with_file_name("time.json");
        FilmTime::read("time.json", &std::fs::read_to_string(file).unwrap()).unwrap()
    };
    let quality = Quality::named("final").unwrap();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match &words[..] {
        ["compile", scenes @ ..] => {
            for path in scenes.iter().map(Path::new) {
                let (scene, time) = (Scene::load_file(path).unwrap(), time_of(path));
                let folder = path.parent().unwrap();
                let film = Film {
                    scene: &scene,
                    time: &time,
                    folder,
                };
                let made = Renderer::new(&gpu, film, &quality);
                println!("{} {:?}", path.display(), made.err());
            }
        }
        ["time", path, frames @ ..] => {
            let path = Path::new(path);
            let (scene, time) = (Scene::load_file(path).unwrap(), time_of(path));
            let film = Film {
                scene: &scene,
                time: &time,
                folder: path.parent().unwrap(),
            };
            for frame in frames.iter().map(|f| f.parse::<u32>().unwrap()) {
                let mut r = Renderer::new(&gpu, film, &quality).unwrap();
                let mut draw = |r: &mut Renderer, frame| {
                    let started = r.start(frame).unwrap();
                    r.finish(started).unwrap()
                };
                let mut five = |r: &mut Renderer| {
                    let ms = (0..5).map(|_| draw(r, frame).report.gpu_ms).collect();
                    median(ms)
                };
                r.remember(0);
                r.bake(false);
                draw_once(&mut r, frame);
                let plain = five(&mut r);
                r.bake(true);
                let first = draw_once(&mut r, frame);
                let make: f64 = first.report.gpu_ms;
                let baked = five(&mut r);
                r.remember(u32::MAX);
                let store = draw_once(&mut r, frame);
                let last = draw_once(&mut r, frame);
                let both = five(&mut r);
                let passes = last.report.passes.iter().filter(|p| p.ms > 0.01 * both);
                println!(
                    "{frame}: plain {plain:.0} ms, baked {baked:.0} (the first with its bake {make:.0}, {:.1} MB), storing {:.0}, remembered {both:.0} ({} samples, {:.0} MB) {}",
                    r.baked_bytes() as f64 / 1e6,
                    store.report.gpu_ms,
                    last.remembered.read,
                    last.remembered.bytes as f64 / 1e6,
                    passes
                        .map(|p| format!("{} {:.0}", p.name, p.ms))
                        .collect::<Vec<_>>()
                        .join(", "),
                );
            }
        }
        ["error", folder, path, frames @ ..] => {
            let (folder, path) = (Path::new(folder), Path::new(path));
            let time = time_of(path);
            let name = path.file_name().unwrap().to_string_lossy();
            let plain = Scene::load_file(path).unwrap();
            // no tile may rest in the reference
            let still = scene_of(path, |json| {
                for look in json["looks"].as_object_mut().unwrap().values_mut() {
                    if look["kind"] == "picture.finish" {
                        look["values"]["noise"] = 0.into();
                    }
                }
            });
            let many = Quality {
                samples: 1024,
                ..quality.clone()
            };
            for frame in frames.iter().map(|f| f.parse::<u32>().unwrap()) {
                let file = folder.join(format!("{name}-{frame}.f32"));
                let film = |scene| Film {
                    scene,
                    time: &time,
                    folder: path.parent().unwrap(),
                };
                if !file.is_file() {
                    let mut r = Renderer::new(&gpu, film(&still), &many).unwrap();
                    r.remember(0);
                    r.bake(false);
                    let all = floats(&draw_once(&mut r, frame)).concat();
                    std::fs::write(&file, bytemuck::cast_slice(&all)).unwrap();
                }
                let bytes = std::fs::read(&file).unwrap();
                let all = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect::<Vec<f32>>();
                let (linear, picture) = all.split_at(all.len() / 2);
                for bake in [false, true] {
                    let mut r = Renderer::new(&gpu, film(&plain), &quality).unwrap();
                    r.remember(0);
                    r.bake(bake);
                    let [l, p] = floats(&draw_once(&mut r, frame));
                    println!(
                        "{name} {frame} bake {bake}: rms linear {:.5} picture {:.5}; mean linear {:+.3} % of {:.5}",
                        rms(&l, linear),
                        rms(&p, picture),
                        100.0 * (mean(&l) / mean(linear) - 1.0),
                        mean(linear),
                    );
                }
            }
        }
        _ => panic!("compile | time | error"),
    }
}

fn draw_once(r: &mut Renderer, frame: u32) -> Drawn {
    let started = r.start(frame).unwrap();
    r.finish(started).unwrap()
}
