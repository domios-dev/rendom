//! Time, error and sameness of frames with and without the memory and the bake, for the speed of the film.
//!
//! - `race time SCENE FRAME...`: milliseconds on the card, alone and with a memory of the frame before.
//! - `race row SCENE A..B[/STEP]`: these frames one after the other: samples read, room, milliseconds and wall time of
//!   each. With a step each frame comes after the one before it, which is drawn as well but not told.
//! - `race same SCENE A..B[/STEP]...`: draws these frames in a row with the memory and without it, and counts bits.
//! - `race error REF_FOLDER SCENE FRAME...`: against 1,024 samples, which are kept in the folder.
//!
//! The variable `QUALITY` names another quality than `final`, `SAMPLES` another count of samples, and `REPEATS`
//! another count than 5 for each time.
//! The switches `still` and `bake` of the scene are set
//! here; the file stays as it is.
use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use std::path::Path;

/// `still` and `bake`. The variable `ONLY`, such as `10`, takes one of them when times are asked.
const SWITCHES: [(u32, u32); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

/// The scene with other values of its finish.
fn scene_of(path: &Path, values: &[(&str, u32)]) -> Scene {
    let text = std::fs::read_to_string(path).unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let looks = json["looks"].as_object_mut().unwrap();
    for look in looks.values_mut() {
        if look["kind"] == "picture.finish" {
            for (name, value) in values {
                look["values"][*name] = (*value).into();
            }
        }
    }
    // beside the scene, because its paths are relative to it
    let own = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&own, json.to_string()).unwrap();
    let scene = Scene::load_file(&own);
    std::fs::remove_file(&own).unwrap();
    scene.unwrap()
}

fn time_of(scene: &Path) -> FilmTime {
    let file = scene.with_file_name("time.json");
    FilmTime::read("time.json", &std::fs::read_to_string(file).unwrap()).unwrap()
}

fn film_of<'a>(scene: &'a Scene, time: &'a FilmTime, path: &'a Path) -> Film<'a> {
    Film {
        scene,
        time,
        folder: path.parent().unwrap(),
        rows: None,
    }
}

fn draw(r: &mut Renderer, frame: u32) -> Drawn {
    let started = r.start(frame).unwrap();
    r.finish(started).unwrap()
}

/// The light, and the finished picture.
fn floats(drawn: &Drawn) -> [&[f32]; 2] {
    let linear = drawn.frame.color().unwrap().image().pixels();
    let picture = drawn.picture.pixels();
    [linear.as_f32().unwrap(), picture.as_f32().unwrap()]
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
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let quality = std::env::var("QUALITY").unwrap_or("final".into());
    let mut quality = Quality::named(&quality).unwrap();
    if let Ok(samples) = std::env::var("SAMPLES") {
        quality.samples = samples.parse().unwrap();
    }
    match &words[..] {
        ["time", path, frames @ ..] => {
            for frame in frames {
                times(&gpu, &quality, Path::new(path), frame.parse().unwrap());
            }
        }
        ["row", path, range] => row(&gpu, &quality, Path::new(path), range),
        ["same", path, ranges @ ..] => same(&gpu, &quality, Path::new(path), ranges),
        ["error", folder, path, frames @ ..] => {
            for frame in frames {
                let frame = frame.parse().unwrap();
                error(&gpu, &quality, Path::new(folder), Path::new(path), frame);
            }
        }
        _ => panic!("time | same | error"),
    }
}

fn times(gpu: &Device, quality: &Quality, path: &Path, frame: u32) {
    let repeats = std::env::var("REPEATS").map_or(5, |n| n.parse().unwrap());
    let time = time_of(path);
    for (still, bake) in SWITCHES {
        if std::env::var("ONLY").is_ok_and(|only| only != format!("{still}{bake}")) {
            continue;
        }
        let scene = scene_of(path, &[("still", still), ("bake", bake)]);
        let film = Film {
            scene: &scene,
            time: &time,
            folder: path.parent().unwrap(),
            rows: None,
        };
        let mut r = Renderer::new(gpu, film, quality).unwrap();
        r.remember(0);
        // it also tells the runner what the passes cost
        let first = draw(&mut r, frame).report.gpu_ms;
        let alone = median(
            (0..repeats)
                .map(|_| draw(&mut r, frame).report.gpu_ms)
                .collect(),
        );
        r.remember(u32::MAX);
        let store = draw(&mut r, frame).report.gpu_ms;
        let later: Vec<Drawn> = (0..repeats).map(|_| draw(&mut r, frame)).collect();
        let ms = median(later.iter().map(|d| d.report.gpu_ms).collect());
        let last = &later[later.len() - 1];
        let passes = last.report.passes.iter().filter(|p| p.ms > 0.02 * ms);
        let passes: Vec<String> = passes.map(|p| format!("{} {:.0}", p.name, p.ms)).collect();
        println!(
            "{frame} still {still} bake {bake}, {:.1} GB free: alone {alone:.0} ms (the very first {first:.0}), storing {store:.0}, \
             later {ms:.0} with {} samples read, {:.0} + {:.0} MB, {:.1} M rays; {}",
            last.remembered.room as f64 / 1e9,
            last.remembered.read,
            last.remembered.bytes as f64 / 1e6,
            r.baked_bytes() as f64 / 1e6,
            last.rays.rays as f64 / 1e6,
            passes.join(", "),
        );
    }
}

fn row(gpu: &Device, quality: &Quality, path: &Path, range: &str) {
    let time = time_of(path);
    let (range, step) = range.split_once('/').unwrap_or((range, "1"));
    let (a, b) = range.split_once("..").unwrap();
    let frames = a.parse::<u32>().unwrap()..b.parse().unwrap();
    let step: usize = step.parse().unwrap();
    for (still, bake) in SWITCHES {
        if std::env::var("ONLY").is_ok_and(|only| only != format!("{still}{bake}")) {
            continue;
        }
        let scene = scene_of(path, &[("still", still), ("bake", bake)]);
        let mut r = Renderer::new(gpu, film_of(&scene, &time, path), quality).unwrap();
        // the first one also tells the runner what the passes cost
        draw(&mut r, frames.start);
        r.remember(0);
        r.remember(u32::MAX);
        for frame in frames.clone().step_by(step) {
            // the first frame of a shot has none before it
            if step > 1
                && still > 0
                && let Ok(before) = r.start(frame - 1)
            {
                r.finish(before).unwrap();
            }
            let begun = std::time::Instant::now();
            let started = r.start(frame).unwrap();
            let handed = begun.elapsed().as_secs_f64() * 1e3;
            let drawn = r.finish(started).unwrap();
            let wall = begun.elapsed().as_secs_f64() * 1e3;
            let (did, gpu_ms) = (&drawn.remembered, drawn.report.gpu_ms);
            let passes = drawn.report.passes.iter().filter(|p| p.ms > 0.02 * gpu_ms);
            let passes: Vec<String> = passes.map(|p| format!("{} {:.0}", p.name, p.ms)).collect();
            println!(
                "{frame} still {still} bake {bake}: read {} stored {}, {:.1} GB free, card {gpu_ms:.0} ms, wall {wall:.0} \
                 (before the card {handed:.0}); {} {}",
                did.read,
                did.stored,
                did.room as f64 / 1e9,
                passes.join(", "),
                did.why,
            );
        }
    }
}

fn same(gpu: &Device, quality: &Quality, path: &Path, ranges: &[&str]) {
    let time = time_of(path);
    let scene = scene_of(path, &[("still", 1)]);
    let film = Film {
        scene: &scene,
        time: &time,
        folder: path.parent().unwrap(),
        rows: None,
    };
    let mut with = Renderer::new(gpu, film, quality).unwrap();
    let mut without = Renderer::new(gpu, film, quality).unwrap();
    without.remember(0);
    let (mut frames, mut read, mut other) = (0, 0, 0);
    let (mut ms, mut whole) = (0.0, 0.0);
    for range in ranges {
        let (range, step) = range.split_once('/').unwrap_or((range, "1"));
        let (a, b) = range.split_once("..").unwrap();
        let all = a.parse::<u32>().unwrap()..b.parse().unwrap();
        for frame in all.step_by(step.parse().unwrap()) {
            let (a, b) = (draw(&mut with, frame), draw(&mut without, frame));
            let bits = |d: &Drawn| {
                floats(d)
                    .concat()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            let differ = bits(&a)
                .iter()
                .zip(bits(&b))
                .filter(|(a, b)| **a != *b)
                .count();
            if differ > 0 {
                println!(
                    "frame {frame}: {differ} numbers differ, {} samples read",
                    a.remembered.read
                );
                if let Ok(file) = std::env::var("MAP") {
                    // a grey picture, white where a number differs
                    let (x, y) = (floats(&a)[0], floats(&b)[0]);
                    let [w, h] = quality.size;
                    let parts = x.len() / (w * h) as usize;
                    let white = |i: usize| {
                        if x[i * parts..][..parts] == y[i * parts..][..parts] {
                            0u8
                        } else {
                            255
                        }
                    };
                    let mut out = format!("P5 {w} {h} 255\n").into_bytes();
                    out.extend((0..(w * h) as usize).map(white));
                    std::fs::write(file, out).unwrap();
                }
                // where, and how much: the first few in the linear light
                let (x, y) = (floats(&a)[0], floats(&b)[0]);
                let wide = quality.size[0] as usize;
                let list = x.iter().zip(y).enumerate().filter(|(_, (a, b))| a != b);
                for (i, (a, b)) in list.take(8) {
                    let (pixel, part) = (i / (x.len() / (wide * quality.size[1] as usize)), i % 3);
                    println!(
                        "  pixel {} {} ({part}): {a} and {b}",
                        pixel % wide,
                        pixel / wide
                    );
                }
                other += 1;
            }
            frames += 1;
            read += u32::from(a.remembered.read > 0);
            ms += a.report.gpu_ms;
            whole += b.report.gpu_ms;
        }
    }
    println!(
        "{}: {frames} frames, {read} with a memory, {other} differ; {whole:.0} -> {ms:.0} ms on the card",
        path.display()
    );
}

fn error(gpu: &Device, quality: &Quality, folder: &Path, path: &Path, frame: u32) {
    let time = time_of(path);
    let name = path.file_name().unwrap().to_string_lossy();
    let file = folder.join(format!("{name}-{frame}-{}.f32", quality.size[0]));
    if !file.is_file() {
        // all tiles take all samples
        let scene = scene_of(path, &[("still", 0), ("bake", 0), ("noise", 0)]);
        let many = Quality {
            samples: 1024,
            ..quality.clone()
        };
        let mut r = Renderer::new(gpu, film_of(&scene, &time, path), &many).unwrap();
        let drawn = draw(&mut r, frame);
        std::fs::write(&file, bytemuck::cast_slice(&floats(&drawn).concat())).unwrap();
    }
    let bytes = std::fs::read(&file).unwrap();
    let words = bytes.as_chunks::<4>().0.iter();
    let all: Vec<f32> = words.map(|word| f32::from_le_bytes(*word)).collect();
    let (linear, picture) = all.split_at(all.len() / 2);
    for (still, bake) in SWITCHES {
        let scene = scene_of(path, &[("still", still), ("bake", bake)]);
        let mut r = Renderer::new(gpu, film_of(&scene, &time, path), quality).unwrap();
        r.remember(0);
        let drawn = draw(&mut r, frame);
        let [l, p] = floats(&drawn);
        println!(
            "{name} {frame} still {still} bake {bake}: rms linear {:.5} picture {:.5}; mean {:+.3} % of {:.5}",
            rms(l, linear),
            rms(p, picture),
            100.0 * (mean(l) / mean(linear) - 1.0),
            mean(linear),
        );
    }
}
