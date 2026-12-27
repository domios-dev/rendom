//! Vulkan 1.3 dynamic-rendering 4x MSAA hardware rasterizer + 1-ray RT shadow/bounce tests & 48f benchmark.

#[allow(dead_code)]
mod common {
    pub mod film;
}

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{FileFormat, Film, Quality, Renderer};
use rendom_scene::Scene;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: std::env::var_os("RENDOM_VALIDATION").is_some_and(|v| v != "0"),
        ..DeviceOptions::default()
    })
    .unwrap()
});

#[test]
fn fast_raster_zero_validation_errors_and_matches_full_ids() {
    let film = common::film::film();
    let folder = film.folder();
    let scene = Scene::read("scene.json", &film.scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &film.time.to_string()).unwrap();
    let f = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
    };

    // Full-layer mode (Png16Small) writes linear + picture + ids + depth.
    let q_fast_layers = Quality {
        size: [180, 320],
        samples: 4,
        file: FileFormat::Png16Small,
        ..Quality::named(Quality::FAST).unwrap()
    };
    let q_fast_u8 = Quality {
        size: [180, 320],
        samples: 4,
        file: FileFormat::Png8Fast,
        ..Quality::named(Quality::FAST).unwrap()
    };
    let q_full = Quality {
        size: [180, 320],
        samples: 8,
        ..Quality::named(Quality::DEFAULT).unwrap()
    };

    let mut r_fast_layers = Renderer::new(&GPU, f, &q_fast_layers).unwrap();
    let s = r_fast_layers.start(0).unwrap();
    let d_fast_layers = r_fast_layers.finish(s).unwrap();
    GPU.check().unwrap();

    let mut r_fast_u8 = Renderer::new(&GPU, f, &q_fast_u8).unwrap();
    let s = r_fast_u8.start(0).unwrap();
    let d_fast_u8 = r_fast_u8.finish(s).unwrap();
    GPU.check().unwrap();

    let mut r_full = Renderer::new(&GPU, f, &q_full).unwrap();
    let s = r_full.start(0).unwrap();
    let d_full = r_full.finish(s).unwrap();
    GPU.check().unwrap();

    // Verify packed RGBA8 -> Rgb8 output is valid and non-empty.
    let u8_bytes = d_fast_u8.picture.pixels().as_u8().unwrap();
    assert_eq!(u8_bytes.len(), 180 * 320 * 3);
    assert!(u8_bytes.iter().any(|&b| b > 0), "fast u8 picture must not be all black");

    // Verify full-layer Fast picture is finite and in [0, 1].
    let f32_px = d_fast_layers.picture.pixels().as_f32().unwrap();
    assert!(f32_px.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    // Compare object IDs between Fast 4x MSAA rasterizer and Full ray tracer.
    let ids_of = |d: &rendom_render::Drawn| -> Vec<u32> {
        let layer = d.frame.layers().iter().find(|l| l.name() == "ids").unwrap();
        layer.image().pixels().as_u32().unwrap().chunks(2).map(|c| c[0]).collect()
    };
    let fast_ids = ids_of(&d_fast_layers);
    let full_ids = ids_of(&d_full);
    assert_eq!(fast_ids.len(), full_ids.len());
    let agree = fast_ids.iter().zip(&full_ids).filter(|(a, b)| a == b).count();
    let agree_ratio = agree as f64 / fast_ids.len() as f64;
    assert!(
        agree_ratio > 0.98,
        "Fast rasterizer object IDs must agree >98% with Full ray tracer, got {:.2}%",
        agree_ratio * 100.0
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
#[ignore]
fn bench_fast_48f() {
    let Some(dir) = std::env::var_os("RENDOM_BENCH_FAST_DIR") else {
        eprintln!("Skipping external fast benchmark: set RENDOM_BENCH_FAST_DIR to run");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let scene_path = dir.join("opening_20s_wide_v3.scene.json");
    let time_path = dir.join("time.json");
    assert!(scene_path.is_file(), "missing {}", scene_path.display());

    let scene = Scene::load_file(&scene_path).unwrap();
    let time = FilmTime::read(
        time_path.to_str().unwrap(),
        &std::fs::read_to_string(&time_path).unwrap(),
    )
    .unwrap();
    let folder = scene_path.parent().unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
    };

    for (label, qname, limit_gpu_ms) in [
        ("960x540 (fast_half)", Quality::FAST_HALF, 4.0_f64),
        ("1920x1080 (fast)", Quality::FAST, 10.0_f64),
    ] {
        let q = Quality::named(qname).unwrap().for_frame(scene.frame);
        let mut renderer = Renderer::new(&GPU, film, &q).unwrap();
        renderer.set_picture_only(true);

        let mut gpu_times = Vec::with_capacity(48);
        let mut wall_times = Vec::with_capacity(48);

        // 2-deep GPU pipeline (frame N+1 submitted while frame N runs, matching live playback).
        let mut prev: Option<(Instant, rendom_render::Started)> = None;
        for frame in 0..48u32 {
            let t0 = Instant::now();
            let started = renderer.start(frame).unwrap();
            if let Some((pt0, pstarted)) = prev.replace((t0, started)) {
                let drawn = renderer.finish(pstarted).unwrap();
                wall_times.push(pt0.elapsed().as_secs_f64() * 1000.0);
                gpu_times.push(drawn.report.gpu_ms);
            }
        }
        if let Some((pt0, pstarted)) = prev.take() {
            let drawn = renderer.finish(pstarted).unwrap();
            wall_times.push(pt0.elapsed().as_secs_f64() * 1000.0);
            gpu_times.push(drawn.report.gpu_ms);
        }
        GPU.check().unwrap();

        // Steady-state frames 4..48 (44 repeats after 4-frame warm-up).
        let mut steady_gpu = gpu_times[4..].to_vec();
        let mut steady_wall = wall_times[4..].to_vec();
        steady_gpu.sort_by(|a, b| a.total_cmp(b));
        steady_wall.sort_by(|a, b| a.total_cmp(b));
        let gpu_med = percentile(&steady_gpu, 0.50);
        let gpu_p95 = percentile(&steady_gpu, 0.95);
        let gpu_mean = steady_gpu.iter().sum::<f64>() / steady_gpu.len() as f64;
        let wall_med = percentile(&steady_wall, 0.50);
        let wall_p95 = percentile(&steady_wall, 0.95);
        println!(
            "{label} ({}x{}, n=44 steady of 48f): GPU median={gpu_med:.3} ms ({:.1} fps), p95={gpu_p95:.3} ms, mean={gpu_mean:.3} ms, min={:.3} ms, max={:.3} ms | wall(2-in-flight) median={wall_med:.3} ms, p95={wall_p95:.3} ms",
            q.size[0],
            q.size[1],
            1000.0 / gpu_med,
            steady_gpu[0],
            steady_gpu[steady_gpu.len() - 1],
        );
        assert!(
            gpu_med <= limit_gpu_ms,
            "{label}: median GPU {gpu_med:.3} ms exceeded target {limit_gpu_ms:.1} ms"
        );
    }

    // Verify existing path tracer (Way::Full) is deterministic & bit-identical across runs.
    let q_pt = Quality {
        size: [480, 270],
        samples: 4,
        ..Quality::named(Quality::DEFAULT).unwrap()
    };
    let mut r_pt = Renderer::new(&GPU, film, &q_pt).unwrap();
    let s1 = r_pt.start(0).unwrap();
    let d1 = r_pt.finish(s1).unwrap();
    let s2 = r_pt.start(0).unwrap();
    let d2 = r_pt.finish(s2).unwrap();
    assert_eq!(
        d1.picture.pixels().as_f32().unwrap(),
        d2.picture.pixels().as_f32().unwrap(),
        "Way::Full path tracer must be bit-identical across identical frames"
    );
    GPU.check().unwrap();
}
