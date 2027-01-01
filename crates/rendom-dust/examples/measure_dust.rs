//! What a scene costs on the card: each pass, the whole frame, and memory. And whether a preview shows the same picture.
//!
//! ```text
//! cargo run --release -p rendom-dust --example measure_dust -- examples/hardcase/hardcase.scene.json [frames, 24]
//! cargo run --release -p rendom-dust --example measure_dust -- preview draft.png final.png
//! cargo run --release -p rendom-dust --example measure_dust -- scene.json 24 fast
//! ```
//! For numbers that count, alone on the card. Median and 95th percentile over different frames, after two to warm up.

use rendom_check::{PreviewFinalConfig, check_preview_vs_final};
use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::Scene;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn middle_and_most(mut all: Vec<f64>) -> [f64; 2] {
    all.sort_by(f64::total_cmp);
    [all[all.len() / 2], all[(all.len() * 95).div_ceil(100) - 1]]
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if let [word, preview, last] = &words[..]
        && word == "preview"
    {
        let read = |file: &str| rendom_output::read_png(Path::new(file)).expect("a picture");
        let config = PreviewFinalConfig::default();
        println!("{:?}", check_preview_vs_final(&read(preview), &read(last), config));
        return;
    }
    let file = Path::new(words.first().expect("a scene"));
    let count: u32 = words.get(1).map_or(24, |n| n.parse().expect("a number"));
    let folder = file.parent().expect("a folder");
    let begin = Instant::now();
    let scene = Scene::load_file(file).expect("a scene");
    let time = std::fs::read_to_string(folder.join("time.json")).expect("times");
    let time = FilmTime::read("time.json", &time).expect("times");
    let read = begin.elapsed();
    let gpu = Device::new(DeviceOptions::default()).expect("a card");
    let quality = match words.get(2) {
        Some(name) => Quality::named(name)
            .expect("a quality")
            .for_frame(scene.frame),
        None => Quality::named(Quality::FILM).expect("a quality"),
    };
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let initial_memory = gpu.memory_use().0;
    let begin = Instant::now();
    let mut renderer = Renderer::new(&gpu, film, &quality).expect("a film that can be drawn");
    let mut peak_memory = gpu.memory_use().0;
    println!(
        "{}: read in {:.1} s, ready in {:.1} s",
        file.display(),
        read.as_secs_f32(),
        begin.elapsed().as_secs_f32()
    );

    let mut passes: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let (mut card, mut wall, mut longest) = (vec![], vec![], 0.0_f64);
    let last = (time.rate.tick_to_frame(time.end) - 1) as u32;
    for i in 0..count + 2 {
        let begin = Instant::now();
        let started = renderer.start(i % last).expect("a frame");
        let drawn = renderer.finish(started).expect("a frame");
        let elapsed_ms = begin.elapsed().as_secs_f64() * 1e3;
        peak_memory = peak_memory.max(gpu.memory_use().0);
        if i < 2 {
            continue;
        }
        wall.push(elapsed_ms);
        card.push(drawn.report.gpu_ms);
        longest = longest.max(drawn.report.longest_submission_ms);
        for pass in drawn.report.passes {
            passes.entry(pass.name).or_default().push(pass.ms);
        }
    }
    let mut lines: Vec<([f64; 2], String)> =
        passes.into_iter().map(|(name, all)| (middle_and_most(all), name)).collect();
    lines.sort_by(|a, b| b.0[0].total_cmp(&a.0[0]));
    for ([middle, most], name) in lines.iter().filter(|line| line.0[0] >= 0.05) {
        println!("  {name:<20} {middle:>9.2} / {most:>9.2} ms");
    }
    let ([gpu_ms, gpu_most], [wall_ms, wall_most]) = (middle_and_most(card), middle_and_most(wall));
    println!("  frame on the card    {gpu_ms:>9.1} / {gpu_most:>9.1} ms");
    println!("  frame by the clock   {wall_ms:>9.1} / {wall_most:>9.1} ms, {:.0} frames per hour", 3.6e6 / wall_ms);
    let (used, there) = gpu.memory_use();
    println!(
        "  longest piece of work {longest:.0} ms; memory of the card {:.0} of {:.0} MB",
        used as f64 / 1e6,
        there as f64 / 1e6
    );
    println!(
        "  peak observed GPU memory above device start {:.1} MB",
        peak_memory.saturating_sub(initial_memory) as f64 / 1e6
    );
}
