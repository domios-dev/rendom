//! How long the start of a film takes, and what of it belongs to the shaders. The numbers stand in `docs/measurements.md`.

mod common {
    pub mod film;
}

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::shaders::Cost;
use rendom_render::{Film, Parts, Quality, Renderer};
use rendom_scene::Scene;
use std::time::{Duration, Instant};

/// One start and one frame.
fn start(gpu: &Device, film: &common::film::Film) -> (Duration, Duration, Vec<Cost>) {
    let folder = film.folder();
    let scene = Scene::read("scene.json", &film.scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &film.time.to_string()).unwrap();
    let show = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
        rows: None,
    };
    let quality = Quality {
        size: [36, 64],
        samples: 3,
        ..Quality::named("draft").unwrap()
    };
    let mut costs = Vec::new();
    let begin = Instant::now();
    let renderer = Renderer::with(gpu, show, &quality, |shaders, world, film| {
        let parts = Parts::simple(shaders, world, film);
        costs = shaders.costs();
        parts
    });
    let mut renderer = renderer.unwrap();
    let whole = begin.elapsed();
    let begin = Instant::now();
    let frame = renderer.start(4).unwrap();
    renderer.finish(frame).unwrap();
    (whole, begin.elapsed(), costs)
}

fn seconds(costs: &[Cost], of: fn(&Cost) -> Duration) -> f64 {
    costs.iter().map(of).sum::<Duration>().as_secs_f64()
}

/// Set `RENDOM_CACHE` to an empty folder for a cold start.
#[test]
#[ignore = "a measurement"]
fn how_long_a_start_takes() {
    let begin = Instant::now();
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    println!("device {:.2} s", begin.elapsed().as_secs_f64());
    for (name, film) in [
        ("without shaders", common::film::film()),
        ("the same again", common::film::film()),
        ("with shaders", common::film::with_shaders()),
        ("the same again", common::film::with_shaders()),
    ] {
        let (whole, frame, costs) = start(&gpu, &film);
        println!(
            "{name}: start {:.2} s, frame {:.2} s; {} shaders: slang {:.2} s ({} of them kept), pipelines {:.2} s ({} kept)",
            whole.as_secs_f64(),
            frame.as_secs_f64(),
            costs.len(),
            seconds(&costs, |c| c.compile),
            costs.iter().filter(|c| c.compiled).count(),
            seconds(&costs, |c| c.pipeline),
            costs.iter().filter(|c| c.kept).count(),
        );
        if std::env::var("EACH").is_ok() {
            for c in &costs {
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                println!(
                    "  {:7.1} {:5} {:7.1} {:5} {}",
                    ms(c.compile),
                    c.compiled,
                    ms(c.pipeline),
                    c.kept,
                    c.name
                );
            }
        }
    }
}
