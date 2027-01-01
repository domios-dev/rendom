//! What a scene costs: time to read it and to set it up, room on the card, and each pass as median and 95th percentile
//! over many frames.
//!
//! `cargo run --release -p rendom-render --example pass_cost -- SCENE TIME FIRST_FRAME FRAMES [PASS]`

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::Scene;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Frames before the first one that counts.
const WARM_UP: u32 = 2;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [scene_path, time_path, first, count, rest @ ..] = &words[..] else {
        panic!("SCENE TIME FIRST_FRAME FRAMES [PASS]");
    };
    let start = Instant::now();
    let scene = Scene::load_file(scene_path).unwrap();
    let read = start.elapsed().as_secs_f64();
    let text = std::fs::read_to_string(time_path).unwrap();
    let time = FilmTime::read(time_path, &text).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: Path::new(scene_path).parent().unwrap(),
        rows: None,
    };
    let quality = Quality::named("final").unwrap();
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let empty = gpu.memory_use().0;
    let start = Instant::now();
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let setup = start.elapsed().as_secs_f64();
    let film_takes = gpu.memory_use().0 - empty;
    let (first, count): (u32, u32) = (first.parse().unwrap(), count.parse().unwrap());
    let mut costs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for i in 0..count + WARM_UP {
        let started = renderer.start(first + i.saturating_sub(WARM_UP)).unwrap();
        let drawn = renderer.finish(started).unwrap();
        if i < WARM_UP {
            continue;
        }
        let mut add = |name: &str, ms: f64| costs.entry(name.into()).or_default().push(ms);
        let passes = &drawn.report.passes;
        passes.iter().for_each(|pass| add(&pass.name, pass.ms));
        let styles = passes
            .iter()
            .filter(|pass| pass.name.starts_with("picture"));
        add("= film.picture together", styles.map(|pass| pass.ms).sum());
        add("= frame", drawn.report.gpu_ms);
    }
    let all = gpu.memory_use().0 - empty;
    println!(
        "read {read:.2} s, set up {setup:.2} s; {:.0} MB for the film, {:.0} MB with its frames",
        film_takes as f64 / 1e6,
        all as f64 / 1e6
    );
    for (name, mut ms) in costs {
        if !name.starts_with('=') && !rest.iter().all(|word| name.contains(word)) {
            continue;
        }
        ms.sort_by(f64::total_cmp);
        let at = |share: f64| ms[((ms.len() - 1) as f64 * share).round() as usize];
        println!(
            "{name:28} median {:8.2} ms   95 % {:8.2} ms",
            at(0.5),
            at(0.95)
        );
    }
}
