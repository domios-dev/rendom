//! What each pass of a scene costs on the card: median and 95th percentile over many frames.
//!
//! `cargo run --release -p rendom-render --example pass_cost -- SCENE TIME FIRST_FRAME FRAMES [PASS]`

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::Scene;
use std::collections::BTreeMap;
use std::path::Path;

/// Frames before the first one that counts.
const WARM_UP: u32 = 2;

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [scene_path, time_path, first, count, rest @ ..] = &words[..] else {
        panic!("SCENE TIME FIRST_FRAME FRAMES [PASS]");
    };
    let scene = Scene::load_file(scene_path).unwrap();
    let text = std::fs::read_to_string(time_path).unwrap();
    let time = FilmTime::read(time_path, &text).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: Path::new(scene_path).parent().unwrap(),
    };
    let quality = Quality::named("final").unwrap();
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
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
