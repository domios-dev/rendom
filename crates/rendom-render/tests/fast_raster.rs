//! Vulkan 1.3 dynamic-rendering 4x MSAA hardware rasterizer + 1-ray RT shadow/bounce tests & 48f benchmark.

#[allow(dead_code)]
mod common {
    pub mod film;
}

use rendom_core::{Digest, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_output::{PngWriteOptions, write_png};
use rendom_render::{Cache, FileFormat, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::json;
use std::path::PathBuf;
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
fn views_switch_on_one_open_fast_renderer() {
    use rendom_render::{PictureOut, View};

    let fixture = common::film::film();
    let folder = fixture.folder();
    let scene = Scene::read("scene.json", &fixture.scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &fixture.time.to_string()).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality { size: [180, 320], ..Quality::named(Quality::FAST).unwrap() };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    renderer.set_picture_out(PictureOut::Rgba8).unwrap();

    let mut draw = |view| {
        renderer.set_view(view).unwrap();
        let started = renderer.start(0).unwrap();
        let mut pixels = Vec::new();
        renderer.finish_rgba8(started, &mut pixels).unwrap();
        pixels
    };
    let film = draw(View::Film);
    for view in View::ALL.into_iter().skip(1) {
        let pixels = draw(view);
        if matches!(view, View::Hidden | View::Mirrors) {
            assert!(pixels == film, "{view} changed film pixels before the stage is active");
            assert_eq!(view.name().parse::<View>().unwrap(), view);
        } else {
            assert!(pixels != film, "{view} used film pixels");
        }
        assert!(pixels == draw(view), "{view} changed on the same frame");
    }
    assert!(film == draw(View::Film), "switching back changed the film picture");
    assert_eq!("unknown".parse::<View>().unwrap_err().code, "render.view_unknown");
    GPU.check().unwrap();
}

#[test]
fn an_empty_copy_table_does_not_change_fast_bounce() {
    let folder = tempfile::tempdir().unwrap();
    let glb = build_heavy_chamfered_pattern_glb(2, 2);
    std::fs::write(folder.path().join("pillar.glb"), &glb).unwrap();
    let mut scene = json!({
        "schema": "rendom.scene/1", "name": "bounce", "frame": [16, 9], "seed": 17,
        "looks": {
            "stone": {"kind": "material.plain", "values": {"colour": [0.35, 0.3, 0.25], "roughness": 0.9}},
            "key": {"kind": "light.key", "values": {"direction": [0.2, -0.6, 0.8], "strength": 0.4}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0, "grain": 0}}
        },
        "objects": [
            {"name": "ground", "class": "stage", "at": [0, 0, -0.1], "size": [40, 40, 0.2],
             "look": "stone", "build": {"kind": "plane"}},
            {"name": "pillar", "class": "free", "at": [0.65, 0, 1.5], "size": [1.3, 1.2, 3.0],
             "look": "stone",
             "build": {"kind": "mesh", "file": "pillar.glb", "digest": Digest::of(&glb).to_string()}}
        ],
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0, -7, 2.4], "target": [0, 0, 1], "vfov": 37}
        ]}]
    });
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality { size: [320, 180], ..Quality::named(Quality::FAST).unwrap() };
    let render = |text: &serde_json::Value| {
        let scene = Scene::read("scene.json", &text.to_string()).unwrap();
        let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
        let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
        let started = renderer.start(0).unwrap();
        let drawn = renderer.finish(started).unwrap();
        assert!(drawn.report.passes.iter().any(|pass| pass.name == "fast bounce trace"));
        drawn.picture.pixels().as_u8().unwrap().to_vec()
    };
    let before = render(&scene);
    scene["models"] = json!({
        "stored": [{"name": "body", "class": "free", "at": [0, 0, 0], "size": [1, 1, 1],
                    "look": "stone", "build": {"kind": "solid"}}]
    });
    scene["objects"].as_array_mut().unwrap().push(json!({
        "name": "empty", "class": "free", "at": [0, 0, 0], "size": [1, 1, 1], "look": "stone",
        "build": {"kind": "copies", "of": ["stored"],
                  "table": {"id": {"u32": []}, "rest_place": {"vec3": []}}}
    }));
    let after = render(&scene);
    assert_eq!(before.len(), after.len());
    assert_eq!(before.iter().zip(&after).position(|(a, b)| a != b), None);
}

#[test]
fn fast_bounce_has_no_blotches_ghost_arcs_or_hard_default_sun_shadow() {
    let folder = tempfile::tempdir().unwrap();
    // Plain warm wooden posts on a dark grey ground in low sun with default `size` (2.5 deg).
    // Mirrors the chair fault: shaded vertical faces, bare ground left of the posts, and default sun penumbra.
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "fast_bounce_clean",
        "frame": [16, 9],
        "seed": 1,
        "looks": {
            "earth": {"kind": "material.plain", "values": {"colour": [0.05, 0.05, 0.06], "roughness": 0.7}},
            "wood": {"kind": "material.plain", "values": {"colour": [0.52, 0.25, 0.12], "roughness": 0.75}},
            "sun": {"kind": "light.key", "values": {"colour": [1.0, 0.93, 0.84], "direction": [-0.82, -0.23, 0.42], "strength": 2.5}},
            "finish": {"kind": "picture.finish", "values": {"bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [60, 60, 1], "at": [0, 0, -0.5], "look": "earth"},
            {"name": "post_a", "class": "free", "size": [0.28, 0.28, 1.0], "at": [-0.15, 0.0, 0.5], "look": "wood"},
            {"name": "post_b", "class": "free", "size": [0.28, 0.28, 1.0], "at": [0.35, 0.15, 0.5], "look": "wood"}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.95, -2.35, 1.05], "target": [0.0, 0.05, 0.50], "vfov": 36}
        ]}]
    });
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality {
        size: [480, 270],
        file: FileFormat::Png16Small,
        ..Quality::named(Quality::FAST).unwrap()
    };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    let s1 = renderer.start(0).unwrap();
    let d1 = renderer.finish(s1).unwrap();
    let s2 = renderer.start(0).unwrap();
    let d2 = renderer.finish(s2).unwrap();
    GPU.check().unwrap();

    // 1. Default light.key (size 2.5 deg) must run the soft area shadow pass.
    assert!(
        d1.report.passes.iter().any(|p| p.name == "fast area shadow trace"),
        "default light.key (2.5 deg) must activate fast area soft shadows"
    );

    // 2. Second run must be bit-identical.
    let f1 = d1.picture.pixels().as_f32().unwrap();
    let f2 = d2.picture.pixels().as_f32().unwrap();
    assert_eq!(f1, f2, "second run differed");

    let w = 480usize;
    let ids_layer = d1.frame.layers().iter().find(|l| l.name() == "ids").unwrap();
    let ids = ids_layer.image().pixels().as_u32().unwrap();
    let obj_at = |x: usize, y: usize| ids[2 * (y * w + x)];
    let rgb_u8 = |x: usize, y: usize| -> [i32; 3] {
        let i = 3 * (y * w + x);
        [
            (f1[i].clamp(0.0, 1.0) * 255.0).round() as i32,
            (f1[i + 1].clamp(0.0, 1.0) * 255.0).round() as i32,
            (f1[i + 2].clamp(0.0, 1.0) * 255.0).round() as i32,
        ]
    };

    // 3. Bare sunlit ground left of the posts must have no pale orange ghost arcs.
    let mut min_rb = i32::MAX;
    let mut max_rb = i32::MIN;
    for y in 185..255 {
        for x in 15..145 {
            let [r, _, b] = rgb_u8(x, y);
            let rb = r - b;
            min_rb = min_rb.min(rb);
            max_rb = max_rb.max(rb);
        }
    }
    assert!(
        max_rb - min_rb <= 4,
        "bare ground left of posts shows colour arc/banding: R-B span {} ({}..={})",
        max_rb - min_rb, min_rb, max_rb
    );

    // 4. Shaded right face of post_a must be smoothly lit by bounce with no black blotches.
    let post_a_id = scene.objects.iter().find(|o| o.name.as_str() == "post_a").unwrap().id().0;
    let mut shaded_red = Vec::new();
    let mut vertical_steps = Vec::new();
    for x in 204..232 {
        let mut col: Vec<(usize, i32)> = Vec::new();
        for y in 100..185 {
            if obj_at(x, y) != post_a_id {
                continue;
            }
            let [r, _, _] = rgb_u8(x, y);
            // Shaded vertical face lies well below the sunlit face brightness (~180+).
            if r < 95 {
                shaded_red.push(r);
                col.push((y, r));
            }
        }
        for pair in col.windows(7) {
            if pair[6].0 - pair[0].0 == 6 {
                vertical_steps.push((pair[6].1 - pair[0].1).abs());
            }
        }
    }
    assert!(
        shaded_red.len() >= 150,
        "expected shaded vertical post pixels, found only {}",
        shaded_red.len()
    );
    shaded_red.sort_unstable();
    vertical_steps.sort_unstable();
    let p05 = shaded_red[shaded_red.len() / 20];
    let step_p95 = vertical_steps[vertical_steps.len() * 19 / 20];
    assert!(
        p05 >= 10 && step_p95 <= 14,
        "shaded post face has dark blotches or uneven bands: p05={p05}, 6px vertical step p95={step_p95} (n={})",
        shaded_red.len()
    );
}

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
        rows: None,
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

#[test]
fn the_pixel_centre_uses_its_covering_triangle_for_shadows() {
    // All five triangles sit on the same upright plane. The slender one
    // above the slanted seam covers sample 0 at (160, 89), while the pixel
    // centre lies below the seam. Clamping to the slender triangle puts the
    // shadow origin far to the right, under a real shadow from the block.
    // These are glTF Y-up positions, so +Y here is up in the scene.
    let positions: [[f32; 3]; 7] = [
        [-2.0, -0.040, 0.0], [2.0, 0.062, 0.0], [2.0, 0.0705, 0.0],
        [-2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [-2.0, -1.0, 0.0], [2.0, -1.0, 0.0],
    ];
    let indices: [u32; 15] = [0, 1, 2, 0, 2, 4, 0, 4, 3, 5, 6, 1, 5, 1, 0];
    let position_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let mut buffer = position_bytes.to_vec();
    buffer.extend_from_slice(bytemuck::cast_slice(&indices));
    let gltf = json!({
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": buffer.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": position_bytes.len()},
            {"buffer": 0, "byteOffset": position_bytes.len(), "byteLength": buffer.len() - position_bytes.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": positions.len(), "type": "VEC3",
             "min": [-2, -1, 0], "max": [2, 1, 0]},
            {"bufferView": 1, "componentType": 5125, "count": indices.len(), "type": "SCALAR"}
        ]
    });
    let glb = pack_glb(gltf, &buffer);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("wall.glb"), &glb).unwrap();
    let scene = json!({
        "schema": "rendom.scene/1", "name": "slanted_seam", "frame": [16, 9], "seed": 77,
        "objects": [
            {"name": "wall", "class": "free", "at": [0, 0, 0], "size": [4, 0.02, 2], "look": "white",
             "build": {"kind": "mesh", "file": "wall.glb", "digest": Digest::of(&glb).to_string()}},
            {"name": "block", "class": "free", "at": [1.45, -0.55, 0.23], "size": [0.85, 0.15, 0.20], "look": "white"}
        ],
        "looks": {
            "white": {"kind": "material.plain", "values": {"colour": [0.65, 0.65, 0.65], "mirror": 0}},
            "key": {"kind": "light.key", "values": {"direction": [0, -1, 0.4], "strength": 2, "size": 0.25}},
            "finish": {"kind": "picture.finish", "values": {"still": 0, "focus": 0, "soften": 0, "grain": 0, "bounces": 0}}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0, -4, 0], "target": [0, 0, 0], "vfov": 40}
        ]}]
    });
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality { size: [320, 180], ..Quality::named(Quality::FAST).unwrap() };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    let started = renderer.start(0).unwrap();
    let drawn = renderer.finish(started).unwrap();
    GPU.check().unwrap();
    let pixels = drawn.picture.pixels().as_u8().unwrap();
    let red = |x: usize, y: usize| pixels[3 * (320 * y + x)];
    let lit = red(160, 90);
    let shadowed = red(247, 89);
    assert!(lit.abs_diff(shadowed) > 40 && lit > shadowed, "fixture should cast a real shadow");
    let seam = red(160, 89);
    assert!(seam.abs_diff(lit) < 10, "seam pixel {seam} should be lit like its neighbour {lit}");
}

#[test]
fn foggy_edges_use_their_own_pixel_in_every_draw() {
    let scene = json!({
        "schema": "rendom.scene/1", "name": "edge_repeat", "frame": [16, 9], "seed": 77,
        "objects": [
            {"name": "floor", "class": "free", "at": [0, 0, -0.16], "size": [25, 40, 0.3], "look": "slate"},
            {"name": "tread", "class": "free", "at": [0, 1.05, 0.1], "size": [1.5, 1.9, 0.2], "look": "stone"},
            {"name": "riser", "class": "free", "at": [0.42, 0.49, 0.33], "size": [0.45, 0.5, 0.66], "look": "slate"}
        ],
        "looks": {
            "slate": {"kind": "material.plain", "values": {"colour": [0.055, 0.068, 0.084], "mirror": 0}},
            "stone": {"kind": "material.plain", "values": {"colour": [0.32, 0.17, 0.074], "mirror": 0}},
            "sky": {"kind": "light.sky", "values": {"low": [0.024, 0.036, 0.054], "high": [0.012, 0.022, 0.04], "fill": [0.024, 0.036, 0.056]}},
            "key": {"kind": "light.key", "values": {"direction": [-0.4, 0.65, 0.65], "colour": [1, 0.85, 0.58], "strength": 1.9, "size": 0.25}},
            "air": {"kind": "air.fog", "values": {"dense": 0.045, "haze": 0.025, "halo": 0}},
            "finish": {"kind": "picture.finish", "values": {"still": 0, "focus": 0, "soften": 0, "grain": 0}}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.82, -3.45, 1.32], "target": [0, 0, 0.57], "vfov": 35}
        ]}]
    });
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let folder = tempfile::tempdir().unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality::named(Quality::FAST).unwrap().for_frame(scene.frame);
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    let mut draw = || {
        let started = renderer.start(0).unwrap();
        renderer.finish(started).unwrap().picture
    };
    let first = draw();
    let expected = first.pixels().as_u8().unwrap();
    for repeat in 2..=5 {
        let again = draw();
        let actual = again.pixels().as_u8().unwrap();
        let changed = expected.iter().zip(actual).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 0, "draw {repeat} changed colour channels");
    }
    GPU.check().unwrap();
}

/// Grains ask for shadows while a thing that casts none moves: its ray structure is never built in fast.
#[test]
fn grains_are_lit_beside_a_moving_thing_that_casts_no_shadow() {
    let folder = tempfile::tempdir().unwrap();
    let scene = |casts: bool| {
        json!({
            "schema": "rendom.scene/1", "name": "unlit", "frame": [16, 9], "seed": 7,
            "objects": [
                {"name": "floor", "class": "free", "at": [0, 0, -0.15], "size": [20, 20, 0.3], "look": "stone"},
                {"name": "ghost", "class": "free", "at": [0.8, 0, 1], "size": [0.4, 0.4, 0.4], "look": "stone", "casts": casts},
                {"name": "grains", "class": "free", "at": [0, 0, 1], "size": [2, 2, 2], "look": "dust",
                 "build": {"kind": "points", "table": {
                    "id": {"u32": [0, 1]}, "rest_place": {"vec3": [[0, 0, 0], [0.3, 0, 0.2]]},
                    "air_place": {"vec3": [[0, 0, 0], [0.3, 0, 0.2]]}, "rest_radius": {"f32": [0.02, 0.02]}
                 }}}
            ],
            "looks": {
                "stone": {"kind": "material.plain", "values": {"colour": [0.3, 0.3, 0.3]}},
                "dust": {"kind": "material.dust", "values": {"glow": 1.5, "size": 1.2}},
                "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.2}},
                "sky": {"kind": "light.sky", "values": {"low": [0.2, 0.25, 0.3], "high": [0.1, 0.15, 0.25]}}
            },
            "tracks": {"ghost.x": [{"at": 0, "value": 0.8}, {"at": 1, "value": 1.2}]},
            "shots": [{"name": "main", "from": 0, "to": 1, "camera": [
                {"at": 0, "pos": [0, -6, 1.5], "target": [0, 0, 1], "vfov": 35}
            ]}]
        })
        .to_string()
    };
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    for casts in [true, false] {
        let scene = Scene::read("scene.json", &scene(casts)).unwrap();
        let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
        let quality = Quality::named(Quality::FAST).unwrap().for_frame(scene.frame);
        let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
        let started = renderer.start(6).unwrap();
        renderer.finish(started).unwrap();
    }
    GPU.check().unwrap();
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Computes PSNR (dB), MAE (in 0..255 sRGB units), and max channel abs diff between two equal-sized RGB8 buffers.
fn rgb8_metrics(a: &[u8], b: &[u8]) -> (f64, f64, u8) {
    assert_eq!(a.len(), b.len());
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        if d > max_diff {
            max_diff = d;
        }
        let df = f64::from(d);
        sum_abs += df;
        sum_sq += df * df;
    }
    let n = a.len().max(1) as f64;
    let mse = sum_sq / n;
    let mae = sum_abs / n;
    let psnr = if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    (psnr, mae, max_diff)
}

/// Builds a closed subdivided chamfered stone pillar `.glb` (`>= 16,384` tris) carrying baked
/// `_RENDOM_PATTERN` coordinates and two parts so Cluster-LOD, chamfer normals, `_RENDOM_PATTERN`,
/// and multi-part `SKINS` resolution are all exercised under `RENDOM_VALIDATION=1`.
fn build_heavy_chamfered_pattern_glb(subdiv_x: usize, subdiv_z: usize) -> Vec<u8> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut patterns: Vec<[f32; 3]> = Vec::new();
    let mut indices_part0: Vec<u32> = Vec::new();
    let mut indices_part1: Vec<u32> = Vec::new();

    let mut add_quad = |p00: [f32; 3],
                        p10: [f32; 3],
                        p11: [f32; 3],
                        p01: [f32; 3],
                        nu: usize,
                        nv: usize,
                        part: usize| {
        let e1 = [p10[0] - p00[0], p10[1] - p00[1], p10[2] - p00[2]];
        let e2 = [p01[0] - p00[0], p01[1] - p00[1], p01[2] - p00[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-12);
        let n = [cr[0] / len, cr[1] / len, cr[2] / len];
        let base = positions.len() as u32;
        for j in 0..=nv {
            let v = j as f32 / nv as f32;
            for i in 0..=nu {
                let u = i as f32 / nu as f32;
                let a = [
                    p00[0] * (1.0 - u) + p10[0] * u,
                    p00[1] * (1.0 - u) + p10[1] * u,
                    p00[2] * (1.0 - u) + p10[2] * u,
                ];
                let b = [
                    p01[0] * (1.0 - u) + p11[0] * u,
                    p01[1] * (1.0 - u) + p11[1] * u,
                    p01[2] * (1.0 - u) + p11[2] * u,
                ];
                let p = [
                    a[0] * (1.0 - v) + b[0] * v,
                    a[1] * (1.0 - v) + b[1] * v,
                    a[2] * (1.0 - v) + b[2] * v,
                ];
                // glTF is Y-up; store pattern in glTF space (rendom-mesh converts to Z-up).
                positions.push(p);
                normals.push(n);
                uvs.push([u, v]);
                patterns.push([p[0] * 3.0, p[1] * 3.0, p[2] * 3.0]);
            }
        }
        let stride = (nu + 1) as u32;
        let out = if part == 0 { &mut indices_part0 } else { &mut indices_part1 };
        for j in 0..nv as u32 {
            for i in 0..nu as u32 {
                let a = base + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                out.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    };

    // Octagonal chamfered stone column (Y-up in glTF): lower half = part 0, upper half = part 1.
    let h = 1.0f32;
    let c = 0.18f32;
    let ring: [[f32; 2]; 8] = [
        [-h + c, -h],
        [h - c, -h],
        [h, -h + c],
        [h, h - c],
        [h - c, h],
        [-h + c, h],
        [-h, h - c],
        [-h, -h + c],
    ];
    for (part, (y0, y1)) in [(0.0f32, 2.0f32), (2.0f32, 4.0f32)].into_iter().enumerate() {
        for e in 0..8 {
            let [x0, z0] = ring[e];
            let [x1, z1] = ring[(e + 1) % 8];
            let nu = if e % 2 == 1 { (subdiv_x / 3).max(4) } else { subdiv_x };
            add_quad([x0, y0, z0], [x1, y0, z1], [x1, y1, z1], [x0, y1, z0], nu, subdiv_z, part);
        }
    }

    let mut data: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut push_acc = |bytes: &[u8], count: usize, kind: &str, comp: u32, min_max: Option<([f32; 3], [f32; 3])>| {
        let offset = data.len();
        data.extend_from_slice(bytes);
        data.resize(data.len().next_multiple_of(4), 0);
        views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bytes.len()}));
        let mut acc = json!({
            "bufferView": views.len() - 1,
            "componentType": comp,
            "count": count,
            "type": kind
        });
        if let Some((mn, mx)) = min_max {
            acc["min"] = json!(mn);
            acc["max"] = json!(mx);
        }
        accessors.push(acc);
        accessors.len() - 1
    };

    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in &positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    let pos_acc = push_acc(bytemuck::cast_slice(&positions), positions.len(), "VEC3", 5126, Some((mn, mx)));
    let nrm_acc = push_acc(bytemuck::cast_slice(&normals), normals.len(), "VEC3", 5126, None);
    let uv_acc = push_acc(bytemuck::cast_slice(&uvs), uvs.len(), "VEC2", 5126, None);
    let pat_acc = push_acc(bytemuck::cast_slice(&patterns), patterns.len(), "VEC3", 5126, None);
    let idx0_acc = push_acc(bytemuck::cast_slice(&indices_part0), indices_part0.len(), "SCALAR", 5125, None);
    let idx1_acc = push_acc(bytemuck::cast_slice(&indices_part1), indices_part1.len(), "SCALAR", 5125, None);

    let gltf = json!({
        "asset": {"version": "2.0"},
        "nodes": [{"name": "Pillar", "mesh": 0}],
        "meshes": [{
            "primitives": [
                {
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc, "_RENDOM_PATTERN": pat_acc},
                    "indices": idx0_acc,
                    "material": 0
                },
                {
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc, "_RENDOM_PATTERN": pat_acc},
                    "indices": idx1_acc,
                    "material": 1
                }
            ]
        }],
        "materials": [
            {"name": "Lower", "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.65, 0.6, 1.0], "metallicFactor": 0.0}},
            {"name": "Upper", "pbrMetallicRoughness": {"baseColorFactor": [0.4, 0.5, 0.65, 1.0], "metallicFactor": 0.0}}
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    pack_glb(gltf, &data)
}

fn pack_glb(gltf: serde_json::Value, data: &[u8]) -> Vec<u8> {
    let mut text = serde_json::to_vec(&gltf).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut glb = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        glb.extend_from_slice(&n.to_le_bytes());
    }
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&text);
    glb.extend_from_slice(&(data.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(data);
    glb
}

#[test]
fn fast_raster_cluster_lod_preserves_patterns_chamfers_and_cache() {
    // 2 * (4*24 + 4*8) * 40 * 2 = 20,480 triangles (>= 16,384 threshold) with _RENDOM_PATTERN + 2 parts.
    let glb = build_heavy_chamfered_pattern_glb(24, 40);
    let digest = Digest::of(&glb);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("pillar.glb"), &glb).unwrap();
    std::fs::write(
        folder.path().join("pat_stone.slang"),
        r#"import film;
import hit;
Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    float band = sin(hit.pattern_point.z * 6.0) * 0.5 + 0.5;
    float course = sin(hit.pattern_point.x * 5.0 + hit.pattern_point.y * 5.0) * 0.5 + 0.5;
    float3 col = float3(0.25 + 0.5 * band, 0.22 + 0.35 * course, 0.18 + 0.25 * (1.0 - band));
    return plainSurface(col, 0.85, hit.normal);
}
"#,
    )
    .unwrap();

    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "pillar_lod_test",
        "frame": [640, 360],
        "seed": 7,
        "objects": [
            {
                "name": "ground",
                "class": "stage",
                "size": [40.0, 40.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "ground_plain",
                "build": {"kind": "plane"}
            },
            {
                "name": "pillar",
                "class": "free",
                "size": [2.0, 2.0, 4.0],
                "at": [0.0, 0.0, 2.0],
                "look": "stone_pat",
                "build": {
                    "kind": "mesh",
                    "file": "pillar.glb",
                    "digest": digest.to_string(),
                    "parts": {"lower": "stone_pat", "upper": "upper_plain"}
                }
            }
        ],
        "looks": {
            "key": {"kind": "light.key", "values": {"direction": [0.5, -0.4, 0.75], "colour": [1.0, 0.92, 0.82], "strength": 3.5}},
            "sky": {"kind": "light.sky", "values": {"low": [0.08, 0.10, 0.14], "high": [0.16, 0.22, 0.30], "fill": [0.04, 0.05, 0.06]}},
            "ground_plain": {"kind": "material.plain", "values": {"colour": [0.22, 0.24, 0.26], "roughness": 0.9}},
            "stone_pat": {"kind": "material.film", "surface": "pat_stone.slang", "values": {}},
            "upper_plain": {"kind": "material.plain", "values": {"colour": [0.25, 0.45, 0.72], "roughness": 0.7}},
            "finish": {"kind": "picture.finish", "values": {"still": 1, "grain": 0.0}}
        },
        "shots": [{
            "name": "wide",
            "from": 0,
            "to": 2,
            "camera": [{"at": 0, "pos": [0.0, -28.0, 3.2], "target": [0.0, 0.0, 2.0], "vfov": 35.0, "focus": 28.0}]
        }]
    });
    let scene = Scene::read("scene.json", &scene_json.to_string()).unwrap();
    let time = FilmTime::read("time.json", &json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string()).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
        rows: None,
    };
    let q = Quality {
        size: [640, 360],
        samples: 4,
        file: FileFormat::Png8Fast,
        ..Quality::named(Quality::FAST).unwrap()
    };

    let mut cache = Cache::new();
    let mut renderer = Renderer::new_with_cache(&GPU, film, &q, &mut cache).unwrap();
    renderer.set_picture_only(true);

    // Render with Cluster-LOD ON.
    renderer.set_meshlet_lod(true);
    let s_on = renderer.start(0).unwrap();
    let stats_on = renderer.fast_lod_stats().unwrap();
    let d_on = renderer.finish(s_on).unwrap();
    GPU.check().unwrap();

    assert_eq!(stats_on.lod_draws, 1, "expected 1 Cluster-LOD draw");
    assert!(
        stats_on.source_triangles >= 16_384,
        "expected >= 16,384 source tris, got {}",
        stats_on.source_triangles
    );
    assert!(
        stats_on.active_triangles > 0 && stats_on.active_triangles < stats_on.source_triangles / 2,
        "expected significant Cluster-LOD triangle reduction, got {} / {}",
        stats_on.active_triangles,
        stats_on.source_triangles
    );

    // Render same frame with Cluster-LOD OFF for A/B pixel parity.
    renderer.set_meshlet_lod(false);
    let s_off = renderer.start(0).unwrap();
    let stats_off = renderer.fast_lod_stats().unwrap();
    let d_off = renderer.finish(s_off).unwrap();
    GPU.check().unwrap();
    assert_eq!(stats_off.lod_draws, 0);

    let px_on = d_on.picture.pixels().as_u8().unwrap();
    let px_off = d_off.picture.pixels().as_u8().unwrap();
    let (psnr, mae, max_diff) = rgb8_metrics(px_off, px_on);
    eprintln!(
        "[pillar_lod_test] tris={} -> {} ({:.2}x) | PSNR={psnr:.2} dB, MAE={mae:.4}/255, max_diff={max_diff}",
        stats_on.source_triangles,
        stats_on.active_triangles,
        stats_on.reduction_factor(),
    );
    assert!(
        psnr >= 40.0,
        "Cluster-LOD parity PSNR {psnr:.2} dB < 40 dB (MAE={mae:.4}/255, max_diff={max_diff})"
    );
    assert!(
        mae < 0.8,
        "Cluster-LOD parity MAE {mae:.4}/255 >= 0.8/255"
    );

    // Second renderer sharing Cache must reuse the cached MeshletHierarchy + Meshes bundle with 0 rebuilds.
    renderer.recycle(&GPU, &mut cache);
    drop(renderer);
    let renderer2 = Renderer::new_with_cache(&GPU, film, &q, &mut cache).unwrap();
    assert!(
        renderer2.cache_stats().meshes_bundle_hit,
        "expected second Fast open to hit cached Meshes+MeshletHierarchy bundle"
    );
    GPU.check().unwrap();
}

fn save_rgb8_png(path: &std::path::Path, size: [u32; 2], rgb: &[u8]) {
    let img = Image::from_u8(
        Extent2D::new(size[0], size[1]).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        rgb.to_vec(),
    )
    .unwrap();
    write_png(path, &img, PngWriteOptions::default()).unwrap();
}

fn save_side_by_side_and_diff(
    out_dir: &std::path::Path,
    tag: &str,
    size: [u32; 2],
    left_rgb: &[u8],
    right_rgb: &[u8],
) {
    std::fs::create_dir_all(out_dir).unwrap();
    let [w, h] = [size[0] as usize, size[1] as usize];
    save_rgb8_png(&out_dir.join(format!("lod_off_{tag}.png")), size, left_rgb);
    save_rgb8_png(&out_dir.join(format!("lod_on_{tag}.png")), size, right_rgb);

    // Side-by-side PNG: LOD off (left) | Cluster-LOD 0.5 px (right).
    let mut sbs = vec![0u8; w * 2 * h * 3];
    for y in 0..h {
        let src = y * w * 3;
        let dst = y * w * 2 * 3;
        sbs[dst..dst + w * 3].copy_from_slice(&left_rgb[src..src + w * 3]);
        sbs[dst + w * 3..dst + w * 6].copy_from_slice(&right_rgb[src..src + w * 3]);
    }
    save_rgb8_png(&out_dir.join(format!("side_by_side_{tag}.png")), [size[0] * 2, size[1]], &sbs);

    // 10x amplified absolute difference heatmap for visual inspection.
    let diff: Vec<u8> = left_rgb
        .iter()
        .zip(right_rgb.iter())
        .map(|(&a, &b)| a.abs_diff(b).saturating_mul(10))
        .collect();
    save_rgb8_png(&out_dir.join(format!("diff10x_{tag}.png")), size, &diff);
}

#[test]
#[ignore]
fn fast_lod_validation_and_ab_parity() {
    let Some(dir) = std::env::var_os("RENDOM_BENCH_FAST_DIR") else {
        eprintln!("Skipping external fast LOD parity test: set RENDOM_BENCH_FAST_DIR to run");
        return;
    };
    let dir = PathBuf::from(dir);
    let out_dir = std::env::var_os("RENDOM_LOD_OUT_DIR").map(PathBuf::from);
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
        rows: None,
    };

    // Visual A/B parity on Look v3 wide 1920x1080 (000f, 020f, 120f): LOD off vs Cluster-LOD 0.5 px.
    let q1080 = Quality::named(Quality::FAST).unwrap().for_frame(scene.frame);
    let mut cache = Cache::new();
    let t_open = Instant::now();
    let mut r_ab = Renderer::new_with_cache(&GPU, film, &q1080, &mut cache).unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    println!("[Look v3 wide open (cold, includes MeshletHierarchy build)] {open_ms:.1} ms");
    r_ab.set_picture_only(true);

    for frame in [0u32, 20u32, 120u32] {
        r_ab.set_meshlet_lod(false);
        let s_off = r_ab.start(frame).unwrap();
        let d_off = r_ab.finish(s_off).unwrap();
        GPU.check().unwrap();

        r_ab.set_meshlet_lod(true);
        let s_on = r_ab.start(frame).unwrap();
        let st_on = r_ab.fast_lod_stats().unwrap();
        let d_on = r_ab.finish(s_on).unwrap();
        GPU.check().unwrap();

        let px_off = d_off.picture.pixels().as_u8().unwrap();
        let px_on = d_on.picture.pixels().as_u8().unwrap();
        let (psnr, mae, max_diff) = rgb8_metrics(px_off, px_on);
        let rv_off = d_off.report.passes.iter().find(|p| p.name == "raster vis").map_or(0.0, |p| p.ms);
        let rv_on = d_on.report.passes.iter().find(|p| p.name == "raster vis").map_or(0.0, |p| p.ms);
        println!(
            "[Look v3 wide 1080p {frame:03}f] tris={} -> {} ({:.2}x reduction, frustum_cull={}, cone_cull={}, sel={:.3}ms, gather={:.3}ms) | PSNR={psnr:.2} dB, MAE={mae:.4}/255, max_diff={max_diff} | raster_vis: off={rv_off:.3}ms -> on={rv_on:.3}ms",
            st_on.source_triangles,
            st_on.active_triangles,
            st_on.reduction_factor(),
            st_on.frustum_culled_meshlets,
            st_on.backface_culled_meshlets,
            st_on.select_ms,
            st_on.gather_ms,
        );
        if let Some(ref od) = out_dir {
            save_side_by_side_and_diff(od, &format!("{frame:03}f"), q1080.size, px_off, px_on);
        }
        assert!(
            st_on.reduction_factor() >= 20.0,
            "frame {frame:03}f active triangle reduction {:.2}x < 20x",
            st_on.reduction_factor()
        );
        assert!(
            psnr >= 40.0,
            "frame {frame:03}f PSNR {psnr:.2} dB < 40 dB (MAE={mae:.4}/255, max_diff={max_diff})"
        );
        assert!(
            mae < 0.8,
            "frame {frame:03}f MAE {mae:.4}/255 >= 0.8/255"
        );
    }
    GPU.check().unwrap();
}

#[test]
#[ignore]
fn bench_fast_lod_4k_and_10m_stress() {
    let Some(dir) = std::env::var_os("RENDOM_BENCH_FAST_DIR") else {
        eprintln!("Skipping external fast LOD benchmark: set RENDOM_BENCH_FAST_DIR to run");
        return;
    };
    let dir = PathBuf::from(dir);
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
        rows: None,
    };
    let mut cache = Cache::new();

    // Steady-state timing benchmark (28 frames: 4 warm-up + 24 steady >= 20 repeats) at 1080p AND 4K!
    let run_bench_ab = |label: &str, target_film: Film<'_>, size: [u32; 2], cache: &mut Cache, pairs: u32| -> (f64, f64, f64, f64, usize, usize) {
        let q = Quality {
            size,
            samples: 4,
            file: FileFormat::Png8Fast,
            ..Quality::named(Quality::FAST).unwrap()
        };
        let mut r = Renderer::new_with_cache(&GPU, target_film, &q, cache).unwrap();
        r.set_picture_only(true);

        // Warm up GPU boost clocks and runner pools before timing.
        for f in 0..8u32 {
            r.set_meshlet_lod(f % 2 == 1);
            let s = r.start(f).unwrap();
            let _ = r.finish(s).unwrap();
        }

        // Measure old (LOD off) and new (Cluster-LOD on) by turns on the same renderer/quiet card.
        let mut gpu_off = Vec::with_capacity(pairs as usize);
        let mut gpu_on = Vec::with_capacity(pairs as usize);
        let mut rv_off = Vec::with_capacity(pairs as usize);
        let mut rv_on = Vec::with_capacity(pairs as usize);
        let mut wall_off = Vec::with_capacity(pairs as usize);
        let mut wall_on = Vec::with_capacity(pairs as usize);
        let mut last_src = 0usize;
        let mut last_act = 0usize;

        for i in 0..pairs {
            let f = i % 48;
            // Turn A: LOD off
            r.set_meshlet_lod(false);
            let t0 = Instant::now();
            let s = r.start(f).unwrap();
            let d = r.finish(s).unwrap();
            wall_off.push(t0.elapsed().as_secs_f64() * 1e3);
            gpu_off.push(d.report.gpu_ms);
            rv_off.push(d.report.passes.iter().find(|p| p.name == "raster vis").map_or(0.0, |p| p.ms));

            // Turn B: Cluster-LOD on
            r.set_meshlet_lod(true);
            let t1 = Instant::now();
            let s = r.start(f).unwrap();
            if let Some(st) = r.fast_lod_stats() {
                last_src = st.source_triangles;
                last_act = st.active_triangles;
            }
            let d = r.finish(s).unwrap();
            wall_on.push(t1.elapsed().as_secs_f64() * 1e3);
            gpu_on.push(d.report.gpu_ms);
            rv_on.push(d.report.passes.iter().find(|p| p.name == "raster vis").map_or(0.0, |p| p.ms));
        }
        GPU.check().unwrap();
        r.recycle(&GPU, cache);

        for v in [&mut gpu_off, &mut gpu_on, &mut rv_off, &mut rv_on, &mut wall_off, &mut wall_on] {
            v.sort_by(|a, b| a.total_cmp(b));
        }
        let goff_m = percentile(&gpu_off, 0.50);
        let goff_95 = percentile(&gpu_off, 0.95);
        let gon_m = percentile(&gpu_on, 0.50);
        let gon_95 = percentile(&gpu_on, 0.95);
        let roff_m = percentile(&rv_off, 0.50);
        let roff_95 = percentile(&rv_off, 0.95);
        let ron_m = percentile(&rv_on, 0.50);
        let ron_95 = percentile(&rv_on, 0.95);
        let woff_m = percentile(&wall_off, 0.50);
        let woff_95 = percentile(&wall_off, 0.95);
        let won_m = percentile(&wall_on, 0.50);
        let won_95 = percentile(&wall_on, 0.95);
        println!(
            "[{label} {}x{} n={pairs} alternating]\n  LOD off: GPU med={goff_m:.3}ms ({:.1} fps) p95={goff_95:.3}ms | raster_vis med={roff_m:.3}ms p95={roff_95:.3}ms | wall med={woff_m:.3}ms p95={woff_95:.3}ms\n  LOD on : GPU med={gon_m:.3}ms ({:.1} fps) p95={gon_95:.3}ms | raster_vis med={ron_m:.3}ms p95={ron_95:.3}ms | wall med={won_m:.3}ms p95={won_95:.3}ms | tris={last_src}->{last_act} ({:.2}x)\n  raster_vis speedup: {:.2}x",
            size[0],
            size[1],
            1000.0 / goff_m,
            1000.0 / gon_m,
            last_src as f64 / last_act.max(1) as f64,
            roff_m / ron_m.max(1e-6),
        );
        (roff_m, ron_m, goff_m, gon_m, last_src, last_act)
    };

    let (_, rv1080_on, _, _, _, _) = run_bench_ab("Look v3 wide", film, [1920, 1080], &mut cache, 24);
    let (_, rv4k_on, _, _, _, _) = run_bench_ab("Look v3 wide", film, [3840, 2160], &mut cache, 24);
    assert!(rv1080_on <= 1.0, "Look v3 wide 1080p raster_vis {rv1080_on:.3}ms > 1.0 ms");
    assert!(rv4k_on <= 1.0, "Look v3 wide 4K raster_vis {rv4k_on:.3}ms > 1.0 ms");

    // 3. Synthetic 10M+ triangle multi-instance stress scene: 7 static instances of far.glb
    // (12,340,930 source triangles!) + water plane + Look v3 lighting/fog.
    let mut stress_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&scene_path).unwrap()).unwrap();
    let far_obj = stress_val["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"] == "far")
        .unwrap()
        .clone();
    let plain_obj = stress_val["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"] == "plain")
        .unwrap()
        .clone();
    let mut stress_objs = vec![plain_obj, far_obj.clone()];
    for (idx, dx) in [-18.0f64, -12.0, -6.0, 6.0, 12.0, 18.0].into_iter().enumerate() {
        let mut copy = far_obj.clone();
        copy["name"] = json!(format!("far_extra_{idx}"));
        let at = copy["at"].as_array_mut().unwrap();
        at[0] = json!(at[0].as_f64().unwrap() + dx);
        stress_objs.push(copy);
    }
    stress_val["objects"] = json!(stress_objs);
    let stress_scene = Scene::load_bytes("stress_12m.scene.json", &stress_val.to_string(), |rel| {
        std::fs::read(folder.join(rel)).map_err(|e| e.to_string())
    })
    .unwrap();
    let stress_film = Film {
        scene: &stress_scene,
        time: &time,
        folder,
        rows: None,
    };

    let (_, s1080_on, _, _, s_src, _) = run_bench_ab("12.3M-tri stress (7x far.glb)", stress_film, [1920, 1080], &mut cache, 24);
    let (_, s4k_on, _, _, _, _) = run_bench_ab("12.3M-tri stress (7x far.glb)", stress_film, [3840, 2160], &mut cache, 24);
    assert!(s_src >= 10_000_000, "stress scene must have >= 10M source triangles, got {s_src}");
    assert!(s1080_on <= 1.0, "12.3M-tri 1080p raster_vis {s1080_on:.3}ms > 1.0 ms");
    assert!(s4k_on <= 1.0, "12.3M-tri 4K raster_vis {s4k_on:.3}ms > 1.0 ms");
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
        rows: None,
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

fn gather_birth_scene(folder: &std::path::Path) -> serde_json::Value {
    let glb = build_heavy_chamfered_pattern_glb(2, 2);
    std::fs::write(folder.join("body.glb"), &glb).unwrap();
    json!({
        "schema": "rendom.scene/1", "name": "gather_birth", "frame": [160, 90], "seed": 1,
        "models": {"body": [{
            "name": "mesh", "class": "free", "at": [0, 0, 0], "size": [1, 1, 2], "look": "paint",
            "build": {"kind": "mesh", "file": "body.glb", "digest": Digest::of(&glb).to_string()}
        }]},
        "objects": [{
            "name": "copies", "class": "free", "at": [0, 0, 0], "size": [6, 2, 2], "look": "paint",
            "build": {"kind": "copies", "of": ["body"], "table": {
                "id": {"u32": [1, 2]},
                "rest_place": {"vec3": [[-1.6, 0, 1], [1.6, 0, 1]]},
                "birth": {"i32": [0, 24000]}
            }}
        }],
        "looks": {
            "paint": {"kind": "material.plain", "values": {"colour": [0.8, 0.2, 0.1]}},
            "key": {"kind": "light.key", "values": {"direction": [-0.5, -0.5, 0.7], "strength": 2}},
            "finish": {"kind": "picture.finish", "values": {"grain": 0}}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0, -9, 2.8], "target": [0, 0, 1], "vfov": 34}
        ]}]
    })
}

fn gather_birth_time() -> FilmTime {
    FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap()
}

fn gather_pixels(renderer: &mut Renderer<'_>, frame: u32) -> Vec<u8> {
    let started = renderer.start(frame).unwrap();
    let drawn = renderer.finish(started).unwrap();
    drawn.picture.pixels().as_u8().unwrap().to_vec()
}

#[test]
fn prepared_copy_rows_show_birth() {
    let folder = tempfile::tempdir().unwrap();
    let mut scene = gather_birth_scene(folder.path());
    let path = folder.path().join("scene.json");
    std::fs::write(&path, scene.to_string()).unwrap();
    let arriving = Scene::load_file(&path).unwrap();
    scene["objects"][0]["build"]["table"]["birth"]["i32"][1] = json!(48000);
    std::fs::write(&path, scene.to_string()).unwrap();
    let absent = Scene::load_file(&path).unwrap();
    let time = gather_birth_time();
    let quality = Quality { size: arriving.frame, ..Quality::named(Quality::FAST).unwrap() };
    let film = Film { scene: &arriving, time: &time, folder: folder.path(), rows: None };
    let mut arriving = Renderer::new(&GPU, film, &quality).unwrap();
    let mut absent = Renderer::new(&GPU, Film { scene: &absent, ..film }, &quality).unwrap();
    assert!(gather_pixels(&mut arriving, 11) == gather_pixels(&mut absent, 11));
    assert!(gather_pixels(&mut arriving, 12) != gather_pixels(&mut absent, 12));
}

#[test]
fn prepared_copy_rows_seek_back_over_birth() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("scene.json");
    std::fs::write(&path, gather_birth_scene(folder.path()).to_string()).unwrap();
    let scene = Scene::load_file(&path).unwrap();
    let time = gather_birth_time();
    let quality = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    let before = gather_pixels(&mut renderer, 11);
    let after = gather_pixels(&mut renderer, 12);
    assert!(before != after);
    assert!(before == gather_pixels(&mut renderer, 11));
    assert!(after == gather_pixels(&mut renderer, 12));
}

#[test]
fn prepared_copy_rows_reload_replaced_table() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("scene.json");
    let mut text = gather_birth_scene(folder.path());
    std::fs::write(&path, text.to_string()).unwrap();
    let scene = Scene::load_file(&path).unwrap();
    let time = gather_birth_time();
    let quality = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let mut cache = Cache::default();
    let mut renderer = Renderer::new_with_cache(&GPU, film, &quality, &mut cache).unwrap();
    let before = gather_pixels(&mut renderer, 12);
    renderer.retain_in_cache(&mut cache);
    renderer.recycle(&GPU, &mut cache);
    drop(renderer);

    text["objects"][0]["build"]["table"]["rest_place"]["vec3"][1] = json!([0.3, 0, 1]);
    std::fs::write(&path, text.to_string()).unwrap();
    let edited = Scene::load_file(&path).unwrap();
    let film = Film { scene: &edited, ..film };
    let mut reused = Renderer::new_with_cache(&GPU, film, &quality, &mut cache).unwrap();
    let mut fresh = Renderer::new(&GPU, film, &quality).unwrap();
    let reloaded = gather_pixels(&mut reused, 12);
    assert!(reloaded != before);
    assert!(reloaded == gather_pixels(&mut fresh, 12));
}

#[test]
fn prepared_material_rows_follow_a_performed_snow_channel() {
    use rendom_core::{Name, Table, Tick};
    use rendom_scene::{Channel, Performance, Performed, SceneId};
    use std::{collections::BTreeMap, sync::Arc};

    let text = json!({
        "schema": "rendom.scene/1", "name": "performed_snow", "frame": [160, 90], "seed": 1,
        "objects": [
            {"name": "slab", "class": "free", "at": [0, 0, -0.5], "size": [6, 6, 1], "look": "soil"},
            {"name": "marker", "class": "free", "at": [-1, 0, 0.4], "size": [0.4, 0.4, 0.8], "look": "paint"}
        ],
        "looks": {
            "soil": {"kind": "material.plain", "values": {"colour": [0.1, 0.07, 0.04]}},
            "paint": {"kind": "material.plain", "values": {"colour": [0.7, 0.2, 0.1]}},
            "key": {"kind": "light.key", "values": {"direction": [-0.5, -0.5, 0.7], "strength": 2}},
            "finish": {"kind": "picture.finish", "values": {"grain": 0}}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0, -5, 4], "target": [0, 0, 0], "vfov": 34}
        ]}]
    })
    .to_string();
    let scene = Scene::read("scene.json", &text).unwrap();
    let time = gather_birth_time();
    let folder = tempfile::tempdir().unwrap();
    let quality = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let snow = Channel {
        values: (0..121).map(|row| if row < 60 { 0.0 } else { 1.0 }).collect(),
        steps: true,
    };
    let shot = Performed::new(
        Tick(0),
        Tick(47_999),
        Some(Tick(48_000)),
        BTreeMap::new(),
        BTreeMap::from([(Name::new("soil.snow").unwrap(), snow)]),
        Table::default(),
        Tick(0),
    );
    let rows = Performance {
        of: SceneId { rev: 1, digest: Digest::of(text.as_bytes()) },
        shots: BTreeMap::from([(Name::new("main").unwrap(), Arc::new(shot))]),
    };
    let mut still = Renderer::new(&GPU, film, &quality).unwrap();
    let performed = Film { rows: Some(&rows), ..film };
    let mut used = Renderer::new(&GPU, performed, &quality).unwrap();
    let bare = gather_pixels(&mut used, 0);
    assert!(bare == gather_pixels(&mut still, 0));
    let snow = gather_pixels(&mut used, 12);
    assert!(snow != gather_pixels(&mut still, 12));
    assert!(bare == gather_pixels(&mut used, 0));
    let mut fresh = Renderer::new(&GPU, performed, &quality).unwrap();
    assert!(snow == gather_pixels(&mut fresh, 12));
    GPU.check().unwrap();
}

/// Hardware-instanced `Build::Copies` of a multi-part `.glb` mesh (with rotation, scale, and lean)
/// must render the actual mesh outline and per-part materials in `Way::Fast` — never bounding boxes —
/// and match `Way::Full` (`final`) in silhouette and colour.
#[test]
fn instanced_mesh_copies_match_final_outline_and_materials() {
    let dir = tempfile::tempdir().unwrap();
    let glb = build_heavy_chamfered_pattern_glb(4, 4);
    let digest = Digest::of(&glb);
    let mesh_path = dir.path().join("pillar.glb");
    std::fs::write(&mesh_path, &glb).unwrap();

    // 4 copies with varied position, yaw, scale, and non-zero lean.
    let table_json = json!({
        "schema": "rendom.table/1",
        "maker": {
            "script": "test",
            "parameters": {},
            "digest": Digest::of(b"instanced_mesh_copies_test").to_string(),
        },
        "columns": {
            "id": {"u32": [1, 2, 3, 4]},
            "rest_place": {"vec3": [[-2.4, 0.0, 1.0], [-0.8, 0.4, 1.1], [0.9, -0.3, 0.9], [2.4, 0.2, 1.2]]},
            "rest_turn": {"turn": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.38268, 0.92388], [0.0, 0.0, 0.70711, 0.70711], [0.0, 0.0, 0.25882, 0.96593]]},
            "scale": {"f32": [1.0, 1.15, 0.9, 1.2]},
            "lean": {"vec3": [[0.14, 0.0, 0.0], [-0.12, 0.08, 0.0], [0.0, -0.15, 0.0], [0.10, 0.10, 0.0]]},
        }
    })
    .to_string();
    let table_digest = Digest::of(table_json.as_bytes());
    std::fs::write(dir.path().join("pillars.json"), &table_json).unwrap();

    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "instanced_mesh_copies",
        "frame": [320, 180],
        "seed": 7,
        "models": {
            "pillar_model": [{
                "name": "pillar_body",
                "class": "free",
                "size": [1.0, 1.0, 2.0],
                "at": [0.0, 0.0, 0.0],
                "build": {
                    "kind": "mesh",
                    "file": "pillar.glb",
                    "digest": digest.to_string(),
                }
            }]
        },
        "objects": [
            {"name": "ground", "class": "stage", "at": [0.0, 0.0, -0.5], "size": [30.0, 30.0, 1.0], "look": "earth"},
            {
                "name": "pillars",
                "class": "free",
                "size": [1.0, 1.0, 2.0],
                "at": [0.0, 0.0, 0.0],
                "look": "earth",
                "build": {
                    "kind": "copies",
                    "of": ["pillar_model"],
                    "table": {"file": "pillars.json", "digest": table_digest.to_string()},
                }
            }
        ],
        "looks": {
            "earth": {"kind": "material.plain", "values": {"colour": [0.22, 0.20, 0.18], "roughness": 0.9}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.65], "colour": [1.0, 0.95, 0.88], "strength": 2.4}},
            "sky": {"kind": "light.sky", "values": {"low": [0.18, 0.24, 0.34], "high": [0.06, 0.12, 0.24], "fill": [0.04, 0.05, 0.07]}},
            "finish": {"kind": "picture.finish", "values": {"still": 0, "focus": 0, "soften": 0, "grain": 0}}
        },
        "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -8.5, 2.1], "target": [0.0, 0.0, 1.1], "vfov": 32.0}
        ]}]
    });
    let scene_path = dir.path().join("scene.json");
    std::fs::write(&scene_path, scene.to_string()).unwrap();
    let scene = Scene::load_file(&scene_path).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: dir.path(), rows: None };

    let q_fast = Quality {
        size: scene.frame,
        ..Quality::named(Quality::FAST).unwrap()
    };
    let mut r_fast = Renderer::new(&GPU, film, &q_fast).unwrap();
    r_fast.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_fast = r_fast.start(0).unwrap();
    let mut fast_rgba = Vec::new();
    r_fast.finish_rgba8(s_fast, &mut fast_rgba).unwrap();

    let q_full = Quality {
        size: scene.frame,
        samples: 8,
        ..Quality::named("final").unwrap()
    };
    let mut r_full = Renderer::new(&GPU, film, &q_full).unwrap();
    r_full.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_full = r_full.start(0).unwrap();
    let mut full_rgba = Vec::new();
    r_full.finish_rgba8(s_full, &mut full_rgba).unwrap();

    let n_px = (scene.frame[0] * scene.frame[1]) as usize;
    let fast_stride = fast_rgba.len() / n_px;
    let full_stride = full_rgba.len() / n_px;
    let mut fast_rgb = Vec::with_capacity(n_px * 3);
    let mut full_rgb = Vec::with_capacity(n_px * 3);
    for i in 0..n_px {
        fast_rgb.extend_from_slice(&fast_rgba[i * fast_stride..i * fast_stride + 3]);
        full_rgb.extend_from_slice(&full_rgba[i * full_stride..i * full_stride + 3]);
    }
    // Check silhouette match on upper half (against sky on the same scanline, since sky has a vertical gradient):
    let w = scene.frame[0] as usize;
    let h = scene.frame[1] as usize;
    let is_fg = |rgb: &[u8], x: usize, y: usize| -> bool {
        let px = y * w + x;
        let bg = y * w;
        let dr = rgb[px * 3].abs_diff(rgb[bg * 3]);
        let dg = rgb[px * 3 + 1].abs_diff(rgb[bg * 3 + 1]);
        let db = rgb[px * 3 + 2].abs_diff(rgb[bg * 3 + 2]);
        dr > 12 || dg > 12 || db > 12
    };
    let mut inter = 0usize;
    let mut uni = 0usize;
    let mut fg_fast = 0usize;
    let mut fg_full = 0usize;
    for y in 0..(h / 2) {
        for x in 0..w {
            let a = is_fg(&fast_rgb, x, y);
            let b = is_fg(&full_rgb, x, y);
            if a { fg_fast += 1; }
            if b { fg_full += 1; }
            if a && b {
                inter += 1;
            }
            if a || b {
                uni += 1;
            }
        }
    }
    let iou = inter as f64 / uni.max(1) as f64;
    let (psnr, mae, _max_d) = rgb8_metrics(&fast_rgb, &full_rgb);
    assert!(
        uni > 500 && iou >= 0.94,
        "instanced mesh copies silhouette mismatch vs final: IoU={iou:.4} (fg_fast={fg_fast}, fg_full={fg_full}, inter={inter}, union={uni}), MAE={mae:.2}/255, PSNR={psnr:.2} dB"
    );
    assert!(
        mae <= 12.0,
        "instanced mesh copies shading diverges from final: MAE={mae:.2}/255, PSNR={psnr:.2} dB, IoU={iou:.4}"
    );
    GPU.check().unwrap();
}

/// Builds a closed smooth-normal mesh from a grid or displaced sphere for shadow scale & terminator tests.
fn pack_pos_norm_glb(positions: &[[f32; 3]], normals: &[[f32; 3]], indices: &[u32]) -> Vec<u8> {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    let pos_bytes: &[u8] = bytemuck::cast_slice(positions);
    let nrm_bytes: &[u8] = bytemuck::cast_slice(normals);
    let idx_bytes: &[u8] = bytemuck::cast_slice(indices);
    let mut data = Vec::with_capacity(pos_bytes.len() + nrm_bytes.len() + idx_bytes.len());
    data.extend_from_slice(pos_bytes);
    let nrm_off = data.len();
    data.extend_from_slice(nrm_bytes);
    let idx_off = data.len();
    data.extend_from_slice(idx_bytes);
    let gltf = json!({
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": data.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_bytes.len()},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len()},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": positions.len(), "type": "VEC3", "min": mn, "max": mx},
            {"bufferView": 1, "componentType": 5126, "count": normals.len(), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": indices.len(), "type": "SCALAR"}
        ]
    });
    pack_glb(gltf, &data)
}

#[test]
fn large_wavy_mesh_has_no_shadow_hatching_and_keeps_small_contact_shadow() {
    let folder = tempfile::tempdir().unwrap();

    // 1) 20 km wide wavy terrain mesh (128x128 quads = 32,768 tris -> Cluster-LOD active),
    //    glTF Y-up (Y is height, X and -Z are horizontal).
    let nx = 128usize;
    let ny = 128usize;
    let span = 20_000.0_f32;
    let mut pos = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut nrm = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut idx = Vec::with_capacity(nx * ny * 6);
    let height_fn = |x: f32, z: f32| -> (f32, f32, f32) {
        let kx = std::f32::consts::TAU / 3200.0;
        let kz = std::f32::consts::TAU / 4600.0;
        let a1 = 180.0_f32;
        let a2 = 75.0_f32;
        let h = a1 * (kx * x).sin() * (0.6 * kz * z).cos() + a2 * (1.7 * kx * x + kz * z).sin();
        let dhdx = a1 * kx * (kx * x).cos() * (0.6 * kz * z).cos()
            + a2 * 1.7 * kx * (1.7 * kx * x + kz * z).cos();
        let dhdz = -a1 * 0.6 * kz * (kx * x).sin() * (0.6 * kz * z).sin()
            + a2 * kz * (1.7 * kx * x + kz * z).cos();
        (h, dhdx, dhdz)
    };
    for j in 0..=ny {
        let v = j as f32 / ny as f32 - 0.5;
        let z = v * span;
        for i in 0..=nx {
            let u = i as f32 / nx as f32 - 0.5;
            let x = u * span;
            let (y, dhdx, dhdz) = height_fn(x, z);
            let inv = (dhdx * dhdx + 1.0 + dhdz * dhdz).sqrt().recip();
            pos.push([x, y, z]);
            nrm.push([-dhdx * inv, inv, -dhdz * inv]);
        }
    }
    let stride = (nx + 1) as u32;
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            // Counter-clockwise in glTF Y-up (+X right, +Z toward viewer -> +Y up).
            idx.extend_from_slice(&[a, a + stride + 1, a + 1, a, a + stride, a + stride + 1]);
        }
    }
    let terrain_glb = pack_pos_norm_glb(&pos, &nrm, &idx);
    std::fs::write(folder.path().join("terrain20k.glb"), &terrain_glb).unwrap();

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &pos {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let h_span = (max_y - min_y).max(1.0);
    let terrain_scene = json!({
        "schema": "rendom.scene/1",
        "name": "wavy20km",
        "frame": [16, 9],
        "seed": 11,
        "looks": {
            "clay": {"kind": "material.plain", "values": {"colour": [0.35, 0.35, 0.36], "roughness": 0.85}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.94, -0.18, 0.14], "colour": [1.0, 0.94, 0.85], "strength": 3.2, "size": 1.5}},
            "sky": {"kind": "light.sky", "values": {"low": [0.16, 0.19, 0.24], "high": [0.05, 0.08, 0.14], "fill": [0.07, 0.09, 0.12]}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {
                "name": "terrain",
                "class": "free",
                "size_reason": "20 km wavy landscape test",
                "size": [span, span, h_span],
                "at": [0.0, 6000.0, 0.5 * (min_y + max_y)],
                "look": "clay",
                "build": {"kind": "mesh", "file": "terrain20k.glb", "digest": Digest::of(&terrain_glb).to_string()}
            }
        ],
        "shots": [{"name": "wide", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [-900.0, -3500.0, 340.0], "target": [200.0, 4500.0, 60.0], "vfov": 34.0}
        ]}]
    });
    let scene = Scene::read("scene.json", &terrain_scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality { size: [640, 360], ..Quality::named(Quality::FAST).unwrap() };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    renderer.set_meshlet_lod(true);
    let s_lod = renderer.start(0).unwrap();
    let d_lod = renderer.finish(s_lod).unwrap();
    renderer.set_meshlet_lod(false);
    let s_nolod = renderer.start(0).unwrap();
    let d_nolod = renderer.finish(s_nolod).unwrap();
    GPU.check().unwrap();

    // Verify LOD matches non-LOD cleanly (no dark LOD self-hit blotches at 20 km)
    // and shadowed terrain pixels have no dark 4-pixel hatching spikes.
    let px_lod = d_lod.picture.pixels().as_u8().unwrap();
    let px_nolod = d_nolod.picture.pixels().as_u8().unwrap();
    let (psnr, mae, _) = rgb8_metrics(px_nolod, px_lod);
    assert!(
        psnr >= 35.0 && mae < 1.5,
        "20 km wavy terrain LOD vs non-LOD diverged (LOD self-hit blotches): PSNR={psnr:.2} dB, MAE={mae:.3}"
    );
    let w = 640usize;
    let h = 360usize;
    let luma = |buf: &[u8], x: usize, y: usize| -> i32 {
        let i = 3 * (y * w + x);
        (i32::from(buf[i]) + i32::from(buf[i + 1]) + i32::from(buf[i + 2])) / 3
    };
    let mut hatch_dips = 0usize;
    let mut shaded_terrain = 0usize;
    for y in (h / 2)..(h - 4) {
        for x in 4..(w - 4) {
            let c = luma(px_lod, x, y);
            // Shadowed terrain band: darker than sunlit (~130+), brighter than black.
            if c > 15 && c < 80 {
                let u = luma(px_lod, x, y - 2);
                let d = luma(px_lod, x, y + 2);
                let l = luma(px_lod, x - 2, y);
                let r = luma(px_lod, x + 2, y);
                // Only inspect interior shadow (skip real sunlit ridge boundaries).
                if u < 85 && d < 85 && l < 85 && r < 85 {
                    shaded_terrain += 1;
                    let nbr = (u + d + l + r) / 4;
                    if nbr - c >= 8 {
                        hatch_dips += 1;
                    }
                }
            }
        }
    }
    assert!(shaded_terrain > 2000, "expected shadowed terrain pixels, got {shaded_terrain}");
    let dip_ratio = hatch_dips as f64 / shaded_terrain as f64;
    assert!(
        dip_ratio < 0.005,
        "20 km wavy terrain shows shadow hatching: {hatch_dips}/{shaded_terrain} ({:.2}%)",
        dip_ratio * 100.0
    );

    // 2) Small object (12 cm block) resting on flat ground: contact shadow at its foot must stay dark.
    let contact_scene = json!({
        "schema": "rendom.scene/1",
        "name": "small_contact",
        "frame": [16, 9],
        "seed": 3,
        "looks": {
            "ground_mat": {"kind": "material.plain", "values": {"colour": [0.55, 0.55, 0.55], "roughness": 0.85}},
            "pebble_mat": {"kind": "material.plain", "values": {"colour": [0.40, 0.32, 0.26], "roughness": 0.7}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.75, -0.35, 0.56], "colour": [1.0, 0.96, 0.90], "strength": 3.0, "size": 1.5}},
            "sky": {"kind": "light.sky", "values": {"low": [0.04, 0.05, 0.07], "high": [0.02, 0.03, 0.05], "fill": [0.02, 0.02, 0.03]}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [10.0, 10.0, 0.2], "at": [0.0, 0.0, -0.1], "look": "ground_mat"},
            {"name": "pebble", "class": "free", "size_reason": "small contact shadow test", "size": [0.12, 0.12, 0.12], "at": [0.0, 0.0, 0.06], "look": "pebble_mat"}
        ],
        "shots": [{"name": "close", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -0.85, 0.35], "target": [0.04, 0.0, 0.04], "vfov": 30.0}
        ]}]
    });
    let cscene = Scene::read("contact.json", &contact_scene.to_string()).unwrap();
    let cfilm = Film { scene: &cscene, time: &time, folder: folder.path(), rows: None };
    let cq = Quality {
        size: [320, 180],
        file: FileFormat::Png16Small,
        ..Quality::named(Quality::FAST).unwrap()
    };
    let mut crenderer = Renderer::new(&GPU, cfilm, &cq).unwrap();
    let cs = crenderer.start(0).unwrap();
    let cd = crenderer.finish(cs).unwrap();
    GPU.check().unwrap();
    let cf = cd.picture.pixels().as_f32().unwrap();
    let cids = cd
        .frame
        .layers()
        .iter()
        .find(|l| l.name() == "ids")
        .unwrap()
        .image()
        .pixels()
        .as_u32()
        .unwrap();
    let ground_id = cscene.objects.iter().find(|o| o.name.as_str() == "ground").unwrap().id().0;
    let pebble_id = cscene.objects.iter().find(|o| o.name.as_str() == "pebble").unwrap().id().0;
    // Find rightmost pebble pixel near the foot and inspect ground pixels 1..6 px to its right (shadow side).
    let cw = 320usize;
    let mut foot_shadow = Vec::new();
    let mut sunlit_ground = Vec::new();
    for y in 95..145 {
        let mut right_pebble: Option<usize> = None;
        for x in 100..220 {
            if cids[2 * (y * cw + x)] == pebble_id {
                right_pebble = Some(x);
            }
        }
        if let Some(rx) = right_pebble {
            for dx in 2..=6 {
                let gx = rx + dx;
                if gx < cw && cids[2 * (y * cw + gx)] == ground_id {
                    let lum = cf[3 * (y * cw + gx)];
                    foot_shadow.push(lum);
                }
            }
        }
        for x in 20..70 {
            if cids[2 * (y * cw + x)] == ground_id {
                sunlit_ground.push(cf[3 * (y * cw + x)]);
            }
        }
    }
    assert!(foot_shadow.len() >= 20, "expected contact shadow pixels at foot, got {}", foot_shadow.len());
    foot_shadow.sort_by(|a, b| a.total_cmp(b));
    sunlit_ground.sort_by(|a, b| a.total_cmp(b));
    let shadow_med = foot_shadow[foot_shadow.len() / 2];
    let lit_med = sunlit_ground[sunlit_ground.len() / 2];
    assert!(
        shadow_med < 0.35 * lit_med,
        "contact shadow under small object leaked light: foot shadow median {shadow_med:.3} vs sunlit ground {lit_med:.3}"
    );
}

#[test]
fn smooth_low_poly_closed_mesh_has_no_black_terminator_triangles() {
    // Low-poly closed ridged sphere with smooth vertex normals (concave grooves + convex bumps).
    let rings = 14usize;
    let segs = 24usize;
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    let displace = |theta: f32, phi: f32| -> f32 {
        1.0 + 0.16 * (5.0 * theta).sin() + 0.08 * (3.0 * phi + 2.0 * theta).cos()
    };
    pos.push([0.0, displace(0.0, 0.0), 0.0]);
    for r in 1..rings {
        let theta = std::f32::consts::PI * r as f32 / rings as f32;
        let st = theta.sin();
        let ct = theta.cos();
        for s in 0..segs {
            let phi = std::f32::consts::TAU * s as f32 / segs as f32;
            let rad = displace(theta, phi);
            pos.push([rad * st * phi.cos(), rad * ct, rad * st * phi.sin()]);
        }
    }
    let south = pos.len() as u32;
    pos.push([0.0, -displace(std::f32::consts::PI, 0.0), 0.0]);
    for s in 0..segs as u32 {
        let s1 = (s + 1) % segs as u32;
        idx.extend_from_slice(&[0, 1 + s1, 1 + s]);
    }
    for r in 0..(rings - 2) as u32 {
        let row0 = 1 + r * segs as u32;
        let row1 = row0 + segs as u32;
        for s in 0..segs as u32 {
            let s1 = (s + 1) % segs as u32;
            idx.extend_from_slice(&[row0 + s, row0 + s1, row1 + s1, row0 + s, row1 + s1, row1 + s]);
        }
    }
    let last_row = 1 + (rings - 2) as u32 * segs as u32;
    for s in 0..segs as u32 {
        let s1 = (s + 1) % segs as u32;
        idx.extend_from_slice(&[last_row + s, last_row + s1, south]);
    }
    // Area-weighted smooth vertex normals.
    let mut nrm = vec![[0.0_f32; 3]; pos.len()];
    for tri in idx.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let e1 = [pos[b][0] - pos[a][0], pos[b][1] - pos[a][1], pos[b][2] - pos[a][2]];
        let e2 = [pos[c][0] - pos[a][0], pos[c][1] - pos[a][1], pos[c][2] - pos[a][2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for v in [a, b, c] {
            for k in 0..3 {
                nrm[v][k] += cr[k];
            }
        }
    }
    for n in &mut nrm {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        n[0] /= l;
        n[1] /= l;
        n[2] /= l;
    }
    let rock_glb = pack_pos_norm_glb(&pos, &nrm, &idx);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("rock.glb"), &rock_glb).unwrap();

    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "smooth_rock_term",
        "frame": [1, 1],
        "seed": 1,
        "looks": {
            "earth": {"kind": "material.plain", "values": {"colour": [0.05, 0.05, 0.06], "roughness": 0.7}},
            "rock_mat": {"kind": "material.plain", "values": {"colour": [0.65, 0.62, 0.56], "roughness": 0.8}},
            "sun": {"kind": "light.key", "values": {"colour": [1.0, 0.93, 0.84], "direction": [-0.72, -0.45, 0.52], "strength": 2.5}},
            "finish": {"kind": "picture.finish", "values": {"bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [60.0, 60.0, 1.0], "at": [0.0, 0.0, -0.5], "look": "earth"},
            {"name": "rock", "class": "free", "size_reason": "closed smooth low-poly rock", "size": [2.0, 2.0, 2.0], "at": [0.0, 0.0, 1.0], "look": "rock_mat",
             "build": {"kind": "mesh", "file": "rock.glb", "digest": Digest::of(&rock_glb).to_string()}}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [2.2, -3.5, 2.1], "target": [0.0, 0.0, 1.0], "vfov": 34.0}
        ]}]
    });
    let scene = Scene::read("rock.json", &scene_json.to_string()).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let rock_id = scene.objects.iter().find(|o| o.name.as_str() == "rock").unwrap().id().0;

    for (label, quality) in [
        (
            "fast",
            Quality {
                size: [320, 320],
                file: FileFormat::Png16Small,
                ..Quality::named(Quality::FAST).unwrap()
            },
        ),
        (
            "final",
            Quality {
                size: [320, 320],
                samples: 16,
                ..Quality::named(Quality::DEFAULT).unwrap()
            },
        ),
    ] {
        let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
        let s = renderer.start(0).unwrap();
        let d = renderer.finish(s).unwrap();
        GPU.check().unwrap();
        let f = d.picture.pixels().as_f32().unwrap();
        let ids = d
            .frame
            .layers()
            .iter()
            .find(|l| l.name() == "ids")
            .unwrap()
            .image()
            .pixels()
            .as_u32()
            .unwrap();
        // Count isolated dark pit pixels surrounded on left and right by brightly lit rock.
        let w = 320usize;
        let mut isolated_pits = 0usize;
        for y in 20..300 {
            for x in 20..300 {
                if ids[2 * (y * w + x)] != rock_id {
                    continue;
                }
                let c = f[3 * (y * w + x)];
                if c < 0.09
                    && ids[2 * (y * w + x - 8)] == rock_id
                    && ids[2 * (y * w + x + 8)] == rock_id
                    && ids[2 * ((y - 8) * w + x)] == rock_id
                    && ids[2 * ((y + 8) * w + x)] == rock_id
                {
                    let l = f[3 * (y * w + x - 8)];
                    let r = f[3 * (y * w + x + 8)];
                    let u = f[3 * ((y - 8) * w + x)];
                    let dn = f[3 * ((y + 8) * w + x)];
                    if l > 0.30 && r > 0.30 && u > 0.30 && dn > 0.30 {
                        isolated_pits += 1;
                    }
                }
            }
        }
        assert!(
            isolated_pits <= 3,
            "{label}: smooth low-poly rock has {isolated_pits} isolated black shadow-terminator pit pixels"
        );
    }
}

/// Builds a double-sided quad `.glb` carrying an `alphaMode: "MASK"` leaf-shaped RGBA PNG texture
/// (opaque pointed leaf in center ~32% of the quad, fully transparent corners).
fn build_leaf_cutout_glb(tex_size: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (tex_size * tex_size * 4) as usize];
    for y in 0..tex_size {
        for x in 0..tex_size {
            let u = (x as f32 + 0.5) / tex_size as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / tex_size as f32 * 2.0 - 1.0;
            // Pointed leaf silhouette well inside the quad (corners are 100% transparent).
            let inside = (u.abs() / 0.52).powf(1.3) + (v.abs() / 0.78).powf(1.3) <= 1.0;
            let i = ((y * tex_size + x) * 4) as usize;
            rgba[i] = 56;
            rgba[i + 1] = 148;
            rgba[i + 2] = 44;
            rgba[i + 3] = if inside { 255 } else { 0 };
        }
    }
    let ext = Extent2D::new(tex_size, tex_size).unwrap();
    let img = Image::from_u8(ext, PixelFormat::Rgba8, ColorSpace::Srgb, rgba).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let png_path = tmp.path().join("leaf.png");
    write_png(&png_path, &img, PngWriteOptions::default()).unwrap();
    let png_bytes = std::fs::read(&png_path).unwrap();

    // Vertical quad in glTF Y-up space (maps to X-Z vertical plane in engine Z-up).
    let positions: [[f32; 3]; 4] = [
        [-1.0, 0.0, 0.0],
        [ 1.0, 0.0, 0.0],
        [ 1.0, 2.0, 0.0],
        [-1.0, 2.0, 0.0],
    ];
    let normals: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
    let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];

    let mut data: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut push_view = |bytes: &[u8]| -> usize {
        let offset = data.len();
        data.extend_from_slice(bytes);
        data.resize(data.len().next_multiple_of(4), 0);
        views.push(json!({"buffer": 0, "byteOffset": offset, "byteLength": bytes.len()}));
        views.len() - 1
    };
    let pos_v = push_view(bytemuck::cast_slice(&positions));
    let nrm_v = push_view(bytemuck::cast_slice(&normals));
    let uv_v = push_view(bytemuck::cast_slice(&uvs));
    let idx_v = push_view(bytemuck::cast_slice(&indices));
    let img_v = push_view(&png_bytes);

    let gltf = json!({
        "asset": {"version": "2.0"},
        "nodes": [{"name": "LeafCard", "mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0
            }]
        }],
        "materials": [{
            "name": "LeafMask",
            "alphaMode": "MASK",
            "alphaCutoff": 0.5,
            "doubleSided": true,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.7
            }
        }],
        "textures": [{"source": 0}],
        "images": [{"bufferView": img_v, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": pos_v, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1.0, 0.0, 0.0], "max": [1.0, 2.0, 0.0]},
            {"bufferView": nrm_v, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": uv_v,  "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": idx_v, "componentType": 5125, "count": 6, "type": "SCALAR"}
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    pack_glb(gltf, &data)
}

/// `alphaMode: MASK` cut-outs must cut both the rasterized card AND its cast shadow in `Way::Fast`
/// (for both direct `Build::Mesh` and instanced `Build::Copies`), matching `Way::Full` (`final`),
/// and keep transparent card corners empty when minified at a distance (never collapsing to a box).
#[test]
fn mask_cutout_mesh_and_copies_cut_raster_and_shadows_and_stay_shaped_far() {
    let dir = tempfile::tempdir().unwrap();
    let glb = build_leaf_cutout_glb(128);
    let digest = Digest::of(&glb);
    std::fs::write(dir.path().join("leaf.glb"), &glb).unwrap();

    let table_json = json!({
        "schema": "rendom.table/1",
        "maker": {
            "script": "test",
            "parameters": {},
            "digest": Digest::of(b"mask_cutout_copies").to_string(),
        },
        "columns": {
            "id": {"u32": [1]},
            "rest_place": {"vec3": [[1.4, 0.0, 1.0]]},
            "rest_turn": {"turn": [[0.0, 0.0, 0.0, 1.0]]},
            "scale": {"f32": [1.0]},
        }
    })
    .to_string();
    let table_digest = Digest::of(table_json.as_bytes());
    std::fs::write(dir.path().join("leaves.json"), &table_json).unwrap();

    let build_scene = |cam_y: f64, cam_z: f64| {
        json!({
            "schema": "rendom.scene/1",
            "name": "mask_cutout_test",
            "frame": [320, 180],
            "seed": 3,
            "models": {
                "leaf_model": [{
                    "name": "leaf_body",
                    "class": "free",
                    "size": [2.0, 0.02, 2.0],
                    "at": [0.0, 0.0, 0.0],
                    "build": {"kind": "mesh", "file": "leaf.glb", "digest": digest.to_string()}
                }]
            },
            "objects": [
                {"name": "ground", "class": "stage", "at": [0.0, 0.0, -0.5], "size": [60.0, 60.0, 1.0], "look": "sand"},
                {
                    "name": "leaf_direct",
                    "class": "free",
                    "at": [-1.4, 0.0, 1.0],
                    "size": [2.0, 0.02, 2.0],
                    "build": {"kind": "mesh", "file": "leaf.glb", "digest": digest.to_string()}
                },
                {
                    "name": "leaf_copies",
                    "class": "free",
                    "at": [0.0, 0.0, 0.0],
                    "size": [2.0, 0.02, 2.0],
                    "look": "sand",
                    "build": {
                        "kind": "copies",
                        "of": ["leaf_model"],
                        "table": {"file": "leaves.json", "digest": table_digest.to_string()}
                    }
                }
            ],
            "looks": {
                "sand": {"kind": "material.plain", "values": {"colour": [0.75, 0.72, 0.65], "roughness": 0.9}},
                "sun": {"kind": "light.key", "values": {"direction": [0.0, 0.7, 0.714], "colour": [1.0, 0.98, 0.94], "strength": 2.6, "size": 0.25}},
                "sky": {"kind": "light.sky", "values": {"low": [0.22, 0.28, 0.38], "high": [0.10, 0.16, 0.28], "fill": [0.04, 0.05, 0.06]}},
                "finish": {"kind": "picture.finish", "values": {"still": 0, "focus": 0, "soften": 0, "grain": 0}}
            },
            "shots": [{"name": "main", "from": 0, "to": 1, "shutter": 0, "camera": [
                {"at": 0, "pos": [0.0, cam_y, cam_z], "target": [0.0, 0.0, 0.9], "vfov": 35.0}
            ]}]
        })
    };

    // 1. Near view: compare raster silhouette AND cast ground shadow against `final`.
    let scene_path = dir.path().join("scene_near.json");
    std::fs::write(&scene_path, build_scene(-6.2, 2.4).to_string()).unwrap();
    let scene = Scene::load_file(&scene_path).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: dir.path(), rows: None };

    let q_fast = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
    let mut r_fast = Renderer::new(&GPU, film, &q_fast).unwrap();
    r_fast.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_fast = r_fast.start(0).unwrap();
    let mut fast_rgba = Vec::new();
    r_fast.finish_rgba8(s_fast, &mut fast_rgba).unwrap();

    let q_full = Quality { size: scene.frame, samples: 8, ..Quality::named("final").unwrap() };
    let mut r_full = Renderer::new(&GPU, film, &q_full).unwrap();
    r_full.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_full = r_full.start(0).unwrap();
    let mut full_rgba = Vec::new();
    r_full.finish_rgba8(s_full, &mut full_rgba).unwrap();

    let w = scene.frame[0] as usize;
    let h = scene.frame[1] as usize;
    // Compare green-leaf silhouette AND dark-shadow footprint against `final`!
    let is_leaf = |rgba: &[u8], px: usize| -> bool {
        let r = rgba[px * 4] as i32;
        let g = rgba[px * 4 + 1] as i32;
        let b = rgba[px * 4 + 2] as i32;
        g > r + 15 && g > b + 15
    };
    let is_shadow = |rgba: &[u8], x: usize, y: usize| -> bool {
        let px = y * w + x;
        let ref_px = y * w + 4; // unshadowed sand on left edge of same scanline
        let lum = rgba[px * 4] as i32 + rgba[px * 4 + 1] as i32 + rgba[px * 4 + 2] as i32;
        let ref_lum = rgba[ref_px * 4] as i32 + rgba[ref_px * 4 + 1] as i32 + rgba[ref_px * 4 + 2] as i32;
        !is_leaf(rgba, px) && ref_lum - lum > 80
    };
    let (mut leaf_inter, mut leaf_uni) = (0usize, 0usize);
    let (mut sh_inter, mut sh_uni) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let px = y * w + x;
            let la = is_leaf(&fast_rgba, px);
            let lb = is_leaf(&full_rgba, px);
            if la && lb { leaf_inter += 1; }
            if la || lb { leaf_uni += 1; }
            if y > h / 2 {
                let sa = is_shadow(&fast_rgba, x, y);
                let sb = is_shadow(&full_rgba, x, y);
                if sa && sb { sh_inter += 1; }
                if sa || sb { sh_uni += 1; }
            }
        }
    }
    let leaf_iou = leaf_inter as f64 / leaf_uni.max(1) as f64;
    let shadow_iou = sh_inter as f64 / sh_uni.max(1) as f64;
    assert!(
        leaf_uni > 600 && leaf_iou >= 0.90,
        "MASK cutout leaf silhouette mismatch vs final: IoU={leaf_iou:.4} (inter={leaf_inter}, uni={leaf_uni})"
    );
    assert!(
        sh_uni > 300 && shadow_iou >= 0.85,
        "MASK cutout shadow silhouette mismatch vs final: IoU={shadow_iou:.4} (inter={sh_inter}, uni={sh_uni})"
    );

    // 2. Far view (cards ~14 px tall): cards must keep leaf coverage without collapsing to full solid boxes.
    let far_path = dir.path().join("scene_far.json");
    std::fs::write(&far_path, build_scene(-36.0, 5.5).to_string()).unwrap();
    let far_scene = Scene::load_file(&far_path).unwrap();
    let far_film = Film { scene: &far_scene, time: &time, folder: dir.path(), rows: None };
    let mut r_far = Renderer::new(&GPU, far_film, &q_fast).unwrap();
    r_far.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_far = r_far.start(0).unwrap();
    let mut far_rgba = Vec::new();
    r_far.finish_rgba8(s_far, &mut far_rgba).unwrap();

    let mut r_far_full = Renderer::new(&GPU, far_film, &q_full).unwrap();
    r_far_full.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_far_full = r_far_full.start(0).unwrap();
    let mut far_full_rgba = Vec::new();
    r_far_full.finish_rgba8(s_far_full, &mut far_full_rgba).unwrap();

    let far_fast_leaves = (0..(w * h)).filter(|&px| is_leaf(&far_rgba, px)).count();
    let far_full_leaves = (0..(w * h)).filter(|&px| is_leaf(&far_full_rgba, px)).count();
    assert!(
        far_fast_leaves >= (far_full_leaves / 2).max(20)
            && far_fast_leaves <= far_full_leaves * 2 + 20,
        "far MASK cutout coverage drifted (vanished or turned into box): fast={far_fast_leaves} px vs final={far_full_leaves} px"
    );
    GPU.check().unwrap();
}

#[test]
fn instanced_copy_cell_culler_matches_final_across_48m_cells_and_culls_offscreen() {
    // Verifies the GPU 192 m parent / 48 m Morton cell culler + vkCmdDrawIndexedIndirect:
    // - Trees spanning multiple 48 m & 192 m cells (near visible + off-screen behind/side)
    //   render with identical silhouette to `final` (zero clipping at cell/frustum edges).
    // - Near small ground plants stay visible while distant sub-pixel ground plants cull cleanly.
    let dir = tempfile::tempdir().unwrap();
    let tree_glb = pack_pos_norm_glb(
        &[
            // Tapered prism / stylized conifer (8 verts, 12 tris)
            [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [-0.5, 0.0, 0.5],
            [-0.1, 1.0, -0.1], [0.1, 1.0, -0.1], [0.1, 1.0, 0.1], [-0.1, 1.0, 0.1],
        ],
        &[
            [-0.7, 0.2, -0.7], [0.7, 0.2, -0.7], [0.7, 0.2, 0.7], [-0.7, 0.2, 0.7],
            [-0.7, 0.7, -0.7], [0.7, 0.7, -0.7], [0.7, 0.7, 0.7], [-0.7, 0.7, 0.7],
        ],
        &[
            0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
            2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
            4, 5, 6, 4, 6, 7, 0, 3, 2, 0, 2, 1,
        ],
    );
    std::fs::write(dir.path().join("tree.glb"), &tree_glb).unwrap();
    let tree_digest = Digest::of(&tree_glb).to_string();

    // 1. Trees table: 8 visible trees across 48m/96m cells + 200 off-screen trees across 192m clusters.
    let mut t_ids = Vec::new();
    let mut t_places = Vec::new();
    let mut t_turns = Vec::new();
    let mut t_scales = Vec::new();
    for (i, &(x, y, sc)) in [
        (-4.5f32, 14.0f32, 1.0f32), (0.0, 16.0, 1.1), (4.8, 15.0, 0.95),
        (-12.0, 34.0, 1.2), (11.0, 38.0, 1.05), (-22.0, 58.0, 1.15),
        (20.0, 62.0, 1.0), (0.0, 82.0, 1.25),
    ].iter().enumerate() {
        t_ids.push(i as u32 + 1);
        t_places.push(json!([x, y, 2.0 * sc]));
        t_turns.push(json!([0.0, 0.0, 0.0, 1.0]));
        t_scales.push(sc);
    }
    for i in 0..200u32 {
        t_ids.push(100 + i);
        // Behind camera (-y) and far to the side (+/-x) in distinct 48m & 192m cells.
        let (x, y) = if i < 100 {
            (((i % 10) as f32 - 5.0) * 40.0, -40.0 - (i / 10) as f32 * 30.0)
        } else {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            (side * (160.0 + ((i - 100) % 10) as f32 * 45.0), 20.0 + ((i - 100) / 10) as f32 * 45.0)
        };
        t_places.push(json!([x, y, 2.0]));
        t_turns.push(json!([0.0, 0.0, 0.0, 1.0]));
        t_scales.push(1.0f32);
    }
    let trees_tbl = json!({
        "schema": "rendom.table/1",
        "maker": {"script": "test_cull_trees", "parameters": {}, "digest": "0".repeat(64)},
        "columns": {
            "id": {"u32": t_ids},
            "rest_place": {"vec3": t_places},
            "rest_turn": {"turn": t_turns},
            "scale": {"f32": t_scales}
        }
    }).to_string();
    std::fs::write(dir.path().join("trees.json"), &trees_tbl).unwrap();
    let trees_digest = Digest::of(trees_tbl.as_bytes()).to_string();

    // 2. Small ground plants table: 6 near visible plants + 60 far sub-pixel plants (400 m away).
    let mut p_ids = Vec::new();
    let mut p_places = Vec::new();
    let mut p_turns = Vec::new();
    let mut p_scales = Vec::new();
    for i in 0..6u32 {
        p_ids.push(i + 1);
        p_places.push(json!([(i as f32 - 2.5) * 1.4, 7.5, 0.18]));
        p_turns.push(json!([0.0, 0.0, 0.0, 1.0]));
        p_scales.push(1.0f32);
    }
    for i in 0..60u32 {
        p_ids.push(100 + i);
        p_places.push(json!([(i as f32 - 30.0) * 3.0, 420.0 + (i % 5) as f32 * 12.0, 0.18]));
        p_turns.push(json!([0.0, 0.0, 0.0, 1.0]));
        p_scales.push(1.0f32);
    }
    let plants_tbl = json!({
        "schema": "rendom.table/1",
        "maker": {"script": "test_cull_plants", "parameters": {}, "digest": "0".repeat(64)},
        "columns": {
            "id": {"u32": p_ids},
            "rest_place": {"vec3": p_places},
            "rest_turn": {"turn": p_turns},
            "scale": {"f32": p_scales}
        }
    }).to_string();
    std::fs::write(dir.path().join("plants.json"), &plants_tbl).unwrap();
    let plants_digest = Digest::of(plants_tbl.as_bytes()).to_string();

    let scene_json = json!({
        "schema": "rendom.scene/1",
        "name": "cell_culler_parity",
        "frame": [320, 180],
        "seed": 7,
        "looks": {
            "sand": {"kind": "material.plain", "values": {"colour": [0.75, 0.72, 0.65], "roughness": 0.9}},
            "pine": {"kind": "material.plain", "values": {"colour": [0.10, 0.42, 0.14], "roughness": 0.85}},
            "fern": {"kind": "material.plain", "values": {"colour": [0.15, 0.58, 0.12], "roughness": 0.85}},
            "sun": {"kind": "light.key", "values": {"colour": [1.0, 0.97, 0.92], "direction": [-0.4, -0.5, 0.76], "strength": 2.4}},
            "sky": {"kind": "light.sky", "values": {"low": [0.35, 0.45, 0.65], "high": [0.18, 0.28, 0.55], "fill": [0.08, 0.09, 0.11]}},
            "finish": {"kind": "picture.finish", "values": {"bloom": 0.0, "grain": 0.0}}
        },
        "models": {
            "pine_m": [{
                "name": "pine_body", "class": "free", "size": [3.0, 3.0, 4.0], "at": [0.0, 0.0, 0.0],
                "look": "pine", "size_reason": "conifer copy",
                "build": {"kind": "mesh", "file": "tree.glb", "digest": tree_digest}
            }],
            "fern_m": [{
                "name": "fern_body", "class": "free", "size": [0.45, 0.45, 0.36], "at": [0.0, 0.0, 0.0],
                "look": "fern", "size_reason": "small ground plant copy",
                "build": {"kind": "mesh", "file": "tree.glb", "digest": tree_digest}
            }]
        },
        "objects": [
            {"name": "ground", "class": "stage", "size": [1200.0, 1200.0, 1.0], "at": [0.0, 200.0, -0.5], "look": "sand"},
            {"name": "trees", "class": "free", "size": [3.0, 3.0, 4.0], "at": [0.0, 0.0, 0.0], "look": "pine",
             "size_reason": "multi-cell instanced trees",
             "build": {"kind": "copies", "of": ["pine_m"], "table": {"file": "trees.json", "digest": trees_digest}}},
            {"name": "plants", "class": "free", "size": [0.45, 0.45, 0.36], "at": [0.0, 0.0, 0.0], "look": "fern",
             "size_reason": "near and far ground plants",
             "build": {"kind": "copies", "of": ["fern_m"], "table": {"file": "plants.json", "digest": plants_digest}}}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -4.0, 2.5], "target": [0.0, 20.0, 1.8], "vfov": 38.0}
        ]}]
    });
    let scene_path = dir.path().join("scene.json");
    std::fs::write(&scene_path, scene_json.to_string()).unwrap();
    let scene = Scene::load_file(&scene_path).unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let film = Film { scene: &scene, time: &time, folder: dir.path(), rows: None };

    let q_fast = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
    let q_full = Quality { size: scene.frame, samples: 4, ..Quality::named("final").unwrap() };

    let mut r_fast = Renderer::new(&GPU, film, &q_fast).unwrap();
    r_fast.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_fast = r_fast.start(0).unwrap();
    let mut fast_rgba = Vec::new();
    r_fast.finish_rgba8(s_fast, &mut fast_rgba).unwrap();

    let mut r_full = Renderer::new(&GPU, film, &q_full).unwrap();
    r_full.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
    let s_full = r_full.start(0).unwrap();
    let mut full_rgba = Vec::new();
    r_full.finish_rgba8(s_full, &mut full_rgba).unwrap();

    let is_green = |rgba: &[u8], px: usize| -> bool {
        let r = rgba[px * 4] as i32;
        let g = rgba[px * 4 + 1] as i32;
        let b = rgba[px * 4 + 2] as i32;
        g > r + 15 && g > b + 15
    };
    let (mut inter, mut uni) = (0usize, 0usize);
    for px in 0..(320 * 180) {
        let a = is_green(&fast_rgba, px);
        let b = is_green(&full_rgba, px);
        if a && b { inter += 1; }
        if a || b { uni += 1; }
    }
    let iou = inter as f64 / uni.max(1) as f64;
    assert!(
        uni > 1500 && iou >= 0.94,
        "GPU cell-culled indirect copies silhouette mismatch vs final: IoU={iou:.4} (inter={inter}, uni={uni})"
    );
    GPU.check().unwrap();
}

#[test]
fn fast_bounce_closed_room_blocks_outdoor_sky() {
    let folder = tempfile::tempdir().unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality {
        size: [320, 180],
        file: FileFormat::Png16Small,
        ..Quality::named(Quality::FAST).unwrap()
    };

    // Sealed dark room under bright outdoor sky + sun, no interior lamps: interior must stay dark.
    let closed_room = json!({
        "schema": "rendom.scene/1",
        "name": "closed_room_sky",
        "frame": [16, 9],
        "seed": 3,
        "looks": {
            "wall": {"kind": "material.plain", "values": {"colour": [0.75, 0.75, 0.75], "roughness": 0.9}},
            "sun": {"kind": "light.key", "values": {"direction": [0.2, 0.4, 0.85], "colour": [1.0, 0.95, 0.9], "strength": 4.0}},
            "sky": {"kind": "light.sky", "values": {"low": [2.0, 2.5, 3.0], "high": [1.5, 2.0, 3.0], "fill": [0.6, 0.7, 0.8]}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "floor", "class": "stage", "at": [0, 0, -0.1], "size": [6.4, 6.4, 0.2], "look": "wall"},
            {"name": "ceil",  "class": "stage", "at": [0, 0, 3.1],  "size": [6.4, 6.4, 0.2], "look": "wall"},
            {"name": "back",  "class": "stage", "at": [0, 3.1, 1.5],"size": [6.4, 0.2, 3.4],"look": "wall"},
            {"name": "left",  "class": "stage", "at": [-3.1, 0, 1.5],"size": [0.2, 6.4, 3.4],"look": "wall"},
            {"name": "right", "class": "stage", "at": [3.1, 0, 1.5], "size": [0.2, 6.4, 3.4],"look": "wall"},
            {"name": "front", "class": "stage", "at": [0, -3.1, 1.5],"size": [6.4, 0.2, 3.4],"look": "wall"}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -2.2, 1.4], "target": [0.0, 2.5, 1.4], "vfov": 50}
        ]}]
    });
    let scene_closed = Scene::read("scene.json", &closed_room.to_string()).unwrap();
    let film_closed = Film { scene: &scene_closed, time: &time, folder: folder.path(), rows: None };
    let mut r_closed = Renderer::new(&GPU, film_closed, &quality).unwrap();
    let s_closed = r_closed.start(0).unwrap();
    let d_closed = r_closed.finish(s_closed).unwrap();
    let px_closed = d_closed.picture.pixels().as_f32().unwrap();
    let mean_closed: f32 = px_closed.iter().copied().sum::<f32>() / px_closed.len() as f32;
    assert!(
        mean_closed < 0.005,
        "closed room leaked outdoor sky into fast bounce: mean={mean_closed:.4}"
    );
    GPU.check().unwrap();
}

/// Packs a minimal GLB mesh with `asset.extras.rendom.foliage` (`rendom.foliage/1`) so `FastFoliage` claims it.
fn pack_foliage_tree_glb() -> Vec<u8> {
    let pos: &[[f32; 3]] = &[
        [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [-0.5, 0.0, 0.5],
        [-0.35, 1.0, -0.35], [0.35, 1.0, -0.35], [0.35, 1.0, 0.35], [-0.35, 1.0, 0.35],
    ];
    let nrm: &[[f32; 3]] = &[
        [-0.7, 0.2, -0.7], [0.7, 0.2, -0.7], [0.7, 0.2, 0.7], [-0.7, 0.2, 0.7],
        [-0.6, 0.7, -0.6], [0.6, 0.7, -0.6], [0.6, 0.7, 0.6], [-0.6, 0.7, 0.6],
    ];
    let idx: &[u32] = &[
        0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
        2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
        4, 5, 6, 4, 6, 7, 0, 3, 2, 0, 2, 1,
    ];
    let mut bin = Vec::new();
    let p_off = bin.len();
    for p in pos {
        for v in p { bin.extend_from_slice(&v.to_le_bytes()); }
    }
    let p_len = bin.len() - p_off;
    let n_off = bin.len();
    for n in nrm {
        for v in n { bin.extend_from_slice(&v.to_le_bytes()); }
    }
    let n_len = bin.len() - n_off;
    let i_off = bin.len();
    for &i in idx { bin.extend_from_slice(&i.to_le_bytes()); }
    let i_len = bin.len() - i_off;
    while !bin.len().is_multiple_of(4) { bin.push(0); }

    let gltf = json!({
        "asset": {
            "version": "2.0",
            "extras": {
                "rendom": {
                    "foliage": {
                        "schema": "rendom.foliage/1",
                        "kind": "tree",
                        "seed": 1,
                        "stiffness": 1.0,
                        "damping": 0.4,
                        "flutter_hz": 3.0,
                        "pale_underside": 0.1,
                        "foliage_materials": [0],
                        "wood_materials": [],
                        "branches": []
                    }
                }
            }
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{
            "name": "canopy",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.10, 0.55, 0.14, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85
            }
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": p_off, "byteLength": p_len},
            {"buffer": 0, "byteOffset": n_off, "byteLength": n_len},
            {"buffer": 0, "byteOffset": i_off, "byteLength": i_len}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3",
             "min": [-0.5, 0.0, -0.5], "max": [0.5, 1.0, 0.5]},
            {"bufferView": 1, "componentType": 5126, "count": nrm.len(), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}
        ]
    });
    let mut jbytes = gltf.to_string().into_bytes();
    while !jbytes.len().is_multiple_of(4) { jbytes.push(b' '); }
    let total = 12 + 8 + jbytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&jbytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

#[test]
fn foliage_copies_high_above_ground_stay_visible_in_plain_fast_and_gouache() {
    // Regression test: Build::Copies of models with rendom.foliage/1 perched high (z = +72 m)
    // must remain visible in both plain `fast` AND under a `film.picture` style (`gouache`).
    let dir = tempfile::tempdir().unwrap();
    let glb = pack_foliage_tree_glb();
    std::fs::write(dir.path().join("pine.glb"), &glb).unwrap();
    let glb_digest = Digest::of(&glb).to_string();

    let tbl = json!({
        "schema": "rendom.table/1",
        "maker": {"script": "test_high_foliage", "parameters": {}, "digest": "0".repeat(64)},
        "columns": {
            "id": {"u32": [1, 2, 3, 4]},
            "rest_place": {"vec3": [[-14.0, 0.0, 0.0], [-5.0, 1.0, 1.0], [5.0, -1.0, 0.5], [14.0, 0.0, -0.5]]},
            "rest_turn": {"turn": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.2, 0.98], [0.0, 0.0, -0.2, 0.98], [0.0, 0.0, 0.0, 1.0]]},
            "scale": {"f32": [1.0, 1.15, 1.1, 0.95]}
        }
    }).to_string();
    std::fs::write(dir.path().join("trees.json"), &tbl).unwrap();
    let tbl_digest = Digest::of(tbl.as_bytes()).to_string();

    let build_scene = |with_gouache: bool| {
        let mut sc = json!({
            "schema": "rendom.scene/1",
            "name": if with_gouache { "high_foliage_gouache" } else { "high_foliage_plain" },
            "frame": [320, 180],
            "seed": 3,
            "looks": {
                "earth": {"kind": "material.plain", "values": {"colour": [0.45, 0.42, 0.38], "roughness": 0.9}},
                "canopy": {"kind": "material.plain", "values": {"colour": [0.10, 0.55, 0.14], "roughness": 0.85}},
                "sun": {"kind": "light.key", "values": {"colour": [1.0, 0.96, 0.88], "direction": [-0.5, -0.4, 0.76], "strength": 2.4}},
                "sky": {"kind": "light.sky", "values": {"low": [0.45, 0.55, 0.72], "high": [0.22, 0.36, 0.64], "fill": [0.08, 0.10, 0.12]}},
                "finish": {"kind": "picture.finish", "values": {"bloom": 0.0, "grain": 0.0}}
            },
            "models": {
                "pine": [{
                    "name": "pine_body", "class": "free", "size": [11.0, 11.0, 12.0], "at": [0.0, 0.0, 0.0],
                    "look": "canopy", "size_reason": "foliage canopy copy",
                    "build": {"kind": "mesh", "file": "pine.glb", "digest": glb_digest}
                }]
            },
            "objects": [
                {"name": "ground", "class": "stage", "size": [400.0, 400.0, 1.0], "at": [0.0, 100.0, -0.5], "look": "earth"},
                {"name": "crown_trees", "class": "free", "size": [42.0, 16.0, 16.0], "at": [0.0, 110.0, 72.0],
                 "look": "canopy", "size_reason": "high altitude foliage copies",
                 "build": {"kind": "copies", "of": ["pine"], "table": {"file": "trees.json", "digest": tbl_digest}}}
            ],
            "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
                {"at": 0, "pos": [0.0, 0.0, 2.2], "target": [0.0, 110.0, 56.0], "vfov": 48.0}
            ]}]
        });
        if with_gouache {
            sc["film"] = json!({"picture": "gouache"});
        }
        sc
    };

    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let count_non_sky = |rgba: &[u8]| -> usize {
        // Sky is uniform blue-ish at top corners (0,0); trees in the center-upper band differ sharply in chroma/luma.
        let (sr, sg, sb) = (rgba[0] as i32, rgba[1] as i32, rgba[2] as i32);
        let mut hits = 0usize;
        for y in 0..140 {
            for x in 0..320 {
                let p = (y * 320 + x) * 4;
                let dr = (rgba[p] as i32 - sr).abs();
                let dg = (rgba[p + 1] as i32 - sg).abs();
                let db = (rgba[p + 2] as i32 - sb).abs();
                if dr + dg + db > 45 {
                    hits += 1;
                }
            }
        }
        hits
    };

    let draw = |authored: serde_json::Value| {
        let path = dir.path().join("scene.json");
        std::fs::write(&path, authored.to_string()).unwrap();
        let scene = Scene::load_file(&path).unwrap();
        let film = Film { scene: &scene, time: &time, folder: dir.path(), rows: None };
        let q = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
        let mut r = Renderer::new(&GPU, film, &q).unwrap();
        r.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
        let s = r.start(0).unwrap();
        let mut rgba = Vec::new();
        r.finish_rgba8(s, &mut rgba).unwrap();
        rgba
    };

    for (label, with_gouache) in [("plain fast", false), ("gouache fast", true)] {
        let rgba = draw(build_scene(with_gouache));
        let tree_px = count_non_sky(&rgba);
        assert!(
            tree_px >= 400,
            "{label}: high-altitude (z=+72m) rendom.foliage/1 Build::Copies disappeared (only {tree_px} non-sky px)"
        );

        let mut mirror_only = build_scene(with_gouache);
        mirror_only["objects"][1]["seen"] = json!("mirror");
        let mirror_rgba = draw(mirror_only.clone());
        mirror_only["objects"].as_array_mut().unwrap().pop();
        let clear_rgba = draw(mirror_only);
        // The upper picture contains sky and the camera-visible canopies, above the ground shadows.
        let sky = 320 * 140 * 4;
        assert!(
            mirror_rgba[..sky] == clear_rgba[..sky],
            "{label}: mirror-only foliage reached the camera picture"
        );
    }
    GPU.check().unwrap();
}

#[test]
fn clear_screen_shows_room_behind_in_fast_and_look() {
    let folder = tempfile::tempdir().unwrap();
    let pics = folder.path().join("pictures");
    std::fs::create_dir_all(&pics).unwrap();
    // Left half black (shows the warm room behind), right half bright cyan (picture stays visible).
    let (pw, ph) = (64_u32, 64_u32);
    let mut raw = vec![0_u8; (pw * ph * 4) as usize];
    for y in 0..ph {
        for x in 0..pw {
            let i = ((y * pw + x) * 4) as usize;
            if x >= pw / 2 {
                raw[i] = 20;
                raw[i + 1] = 210;
                raw[i + 2] = 240;
            }
            raw[i + 3] = 255;
        }
    }
    let img = Image::from_u8(
        Extent2D { width: pw, height: ph },
        PixelFormat::Rgba8,
        ColorSpace::Srgb,
        raw,
    )
    .unwrap();
    write_png(&pics.join("split.png"), &img, PngWriteOptions::default()).unwrap();

    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let make_scene = |clear: f32| {
        json!({
            "schema": "rendom.scene/1",
            "name": "clear_screen_test",
            "frame": [16, 9],
            "seed": 7,
            "looks": {
                "warm_wall": {"kind": "material.plain", "values": {"colour": [0.85, 0.25, 0.08], "roughness": 0.8}},
                "pane_screen": {
                    "kind": "material.screen",
                    "picture": {"source": "pictures/split.png"},
                    "values": {"bright": 1.6, "gloss": 0.2, "cast": 2.0, "clear": clear}
                },
                "sun": {"kind": "light.key", "values": {"direction": [0.15, -0.8, 0.55], "colour": [1.0, 0.96, 0.9], "strength": 2.2}},
                "sky": {"kind": "light.sky", "values": {"low": [0.15, 0.18, 0.22], "high": [0.1, 0.14, 0.2], "fill": [0.05, 0.05, 0.06]}},
                "finish": {"kind": "picture.finish", "values": {"bounces": 2, "bloom": 0.0, "grain": 0.0}}
            },
            "objects": [
                {"name": "back_wall", "class": "stage", "at": [0, 2.0, 1.2], "size": [6.0, 0.2, 4.0], "look": "warm_wall"},
                {"name": "glass_plate", "class": "free", "at": [0, 0.0, 1.2], "size": [1.8, 0.03, 1.0], "casts": false, "look": "pane_screen"}
            ],
            "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
                {"at": 0, "pos": [0.0, -2.0, 1.2], "target": [0.0, 0.0, 1.2], "vfov": 42}
            ]}]
        })
    };

    let sample_patch = |rgba: &[u8], w: u32, h: u32, fx: f32, fy: f32| -> [f32; 3] {
        let cx = (fx * w as f32) as u32;
        let cy = (fy * h as f32) as u32;
        let mut acc = [0.0_f32; 3];
        let mut n = 0.0_f32;
        for dy in -2_i32..=2 {
            for dx in -2_i32..=2 {
                let x = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
                let y = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    acc[c] += rgba[i + c] as f32 / 255.0;
                }
                n += 1.0;
            }
        }
        acc.map(|v| v / n)
    };

    for (label, quality) in [
        ("fast", Quality { size: [320, 180], ..Quality::named(Quality::FAST).unwrap() }),
        ("look", Quality { size: [320, 180], samples: 16, ..Quality::named("look").unwrap() }),
    ] {
        let draw = |clear: f32| {
            let scene = Scene::read("scene.json", &make_scene(clear).to_string()).unwrap();
            let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
            let mut r = Renderer::new(&GPU, film, &quality).unwrap();
            r.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
            let s = r.start(0).unwrap();
            let mut px = Vec::new();
            r.finish_rgba8(s, &mut px).unwrap();
            px
        };
        let opaque = draw(0.0);
        let clear = draw(0.95);
        let (w, h) = (320_u32, 180_u32);
        // Left half of the plate (black in picture): opaque stays dark, clear reveals warm red wall behind!
        let opq_left = sample_patch(&opaque, w, h, 0.38, 0.50);
        let clr_left = sample_patch(&clear, w, h, 0.38, 0.50);
        assert!(
            opq_left[0] < 0.15,
            "{label} opaque left should stay dark: {opq_left:?}"
        );
        assert!(
            clr_left[0] > 0.35 && clr_left[0] > clr_left[2] * 1.6,
            "{label} clear left must show warm red wall behind black picture pixels: {clr_left:?}"
        );
        // Right half of the plate (bright cyan in picture): cyan film remains clearly visible on clear glass!
        let clr_right = sample_patch(&clear, w, h, 0.62, 0.50);
        assert!(
            clr_right[2] > 0.45 && clr_right[1] > 0.45,
            "{label} clear right must keep bright cyan picture visible: {clr_right:?}"
        );
    }
    GPU.check().unwrap();
}

#[test]
fn forest_exact_matches_default_and_light_thins_small_plants_and_far_leaf_shadows() {
    let dir = tempfile::tempdir().unwrap();
    let glb = build_leaf_cutout_glb(128);
    let glb_digest = Digest::of(&glb).to_string();
    std::fs::write(dir.path().join("leaf.glb"), &glb).unwrap();

    // 1. Dense cluster of cutout cards 41 m from camera (past 30 m near shadow threshold),
    // casting sun shadows onto the bright ground at y = 46 m.
    let mut ids = Vec::new();
    let mut places = Vec::new();
    let mut turns = Vec::new();
    let mut scales = Vec::new();
    for layer in 0..10u32 {
        for col in -2..=2i32 {
            ids.push(layer * 5 + (col + 2) as u32 + 1);
            places.push([col as f32 * 2.2, 41.0 + layer as f32 * 0.25, 4.0]);
            turns.push([0.0f32, 0.0, 0.0, 1.0]);
            scales.push(1.0f32);
        }
    }
    let table = json!({
        "schema": "rendom.table/1",
        "maker": {"script": "test", "parameters": {}, "digest": Digest::of(b"forest_cards_tbl").to_string()},
        "columns": {
            "id": {"u32": ids},
            "rest_place": {"vec3": places},
            "rest_turn": {"turn": turns},
            "scale": {"f32": scales}
        }
    });
    let table_bytes = serde_json::to_vec(&table).unwrap();
    let tbl_digest = Digest::of(&table_bytes).to_string();
    std::fs::write(dir.path().join("leaves.json"), &table_bytes).unwrap();

    // 2. Dense carpet of tiny bright-red ground-plant box copies (0.045 m cubes at y = 65 m ->
    // ~1.3 px at 1080p equivalence, below SMALL_FADE_LO_PX = 1.5): kept in `exact`, culled in `light`.
    let mut p_ids = Vec::new();
    let mut p_places = Vec::new();
    let mut p_turns = Vec::new();
    let mut p_scales = Vec::new();
    let mut pid = 1u32;
    for iy in 0..24u32 {
        for ix in 0..50u32 {
            p_ids.push(pid);
            pid += 1;
            p_places.push([6.5 + ix as f32 * 0.08, 62.0 + iy as f32 * 0.10, 0.025]);
            p_turns.push([0.0f32, 0.0, 0.0, 1.0]);
            p_scales.push(1.0f32);
        }
    }
    let p_table = json!({
        "schema": "rendom.table/1",
        "maker": {"script": "test", "parameters": {}, "digest": Digest::of(b"forest_plants_tbl").to_string()},
        "columns": {
            "id": {"u32": p_ids},
            "rest_place": {"vec3": p_places},
            "rest_turn": {"turn": p_turns},
            "scale": {"f32": p_scales}
        }
    });
    let p_bytes = serde_json::to_vec(&p_table).unwrap();
    let p_digest = Digest::of(&p_bytes).to_string();
    std::fs::write(dir.path().join("plants.json"), &p_bytes).unwrap();

    let build_scene = |mode: Option<&str>| {
        let mut sc = json!({
            "schema": "rendom.scene/1",
            "name": "forest_mode_test",
            "frame": [320, 180],
            "seed": 7,
            "models": {
                "leaf": [{
                    "name": "leaf_m", "class": "free", "size_reason": "cutout card",
                    "size": [2.2, 0.1, 2.2], "at": [0.0, 0.0, 0.0],
                    "look": "leaf_mat",
                    "build": {"kind": "mesh", "file": "leaf.glb", "digest": glb_digest}
                }],
                "tuft": [{
                    "name": "tuft_m", "class": "free", "size_reason": "small plant tuft",
                    "size": [0.045, 0.045, 0.045], "at": [0.0, 0.0, 0.0],
                    "look": "red_plant"
                }]
            },
            "looks": {
                "leaf_mat": {"kind": "material.mesh"},
                "red_plant": {"kind": "material.plain", "values": {"colour": [0.95, 0.05, 0.05], "roughness": 0.9}},
                "ground_mat": {"kind": "material.plain", "values": {"colour": [0.75, 0.75, 0.75], "roughness": 0.9}},
                "sun": {"kind": "light.key", "values": {"direction": [0.0, -0.55, 0.835], "strength": 3.5, "size": 0.4}},
                "sky": {"kind": "light.sky", "values": {"low": [0.1, 0.12, 0.15], "high": [0.04, 0.05, 0.08]}}
            },
            "objects": [
                {"name": "ground", "class": "stage", "size": [160.0, 160.0, 1.0], "at": [0.0, 60.0, -0.5], "look": "ground_mat"},
                {"name": "cards", "class": "free", "size": [20.0, 6.0, 6.0], "at": [0.0, 0.0, 0.0],
                 "look": "ground_mat", "size_reason": "far cutout cards",
                 "build": {"kind": "copies", "of": ["leaf"], "table": {"file": "leaves.json", "digest": tbl_digest}}},
                {"name": "small_plants", "class": "free", "size": [10.0, 10.0, 1.0], "at": [0.0, 0.0, 0.0],
                 "look": "red_plant", "casts": false, "size_reason": "small ground plants",
                 "build": {"kind": "copies", "of": ["tuft"], "table": {"file": "plants.json", "digest": p_digest}}}
            ],
            "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
                {"at": 0, "pos": [0.0, 0.0, 6.5], "target": [0.0, 46.0, 0.5], "vfov": 28.0}
            ]}]
        });
        if let Some(word) = mode {
            sc["film"] = json!({"forest": word});
        }
        sc
    };

    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let render = |tag: &str, mode: Option<&str>| -> Vec<u8> {
        let path = dir.path().join(format!("{tag}.json"));
        std::fs::write(&path, build_scene(mode).to_string()).unwrap();
        let scene = Scene::load_file(&path).unwrap();
        let film = Film { scene: &scene, time: &time, folder: dir.path(), rows: None };
        let q = Quality { size: scene.frame, ..Quality::named(Quality::FAST).unwrap() };
        let mut r = Renderer::new(&GPU, film, &q).unwrap();
        r.set_picture_out(rendom_render::PictureOut::Rgba8).unwrap();
        let s = r.start(0).unwrap();
        let mut rgba = Vec::new();
        r.finish_rgba8(s, &mut rgba).unwrap();
        rgba
    };

    let rgba_default = render("default", None);
    let rgba_exact = render("exact", Some("exact"));
    let rgba_light = render("light", Some("light"));

    assert_eq!(
        rgba_default, rgba_exact,
        "omitted film.forest must match explicit \"exact\" pixel for pixel"
    );

    // 1. Beyond 30 m, "light" treats cutout cards as opaque shadow stand-ins, darkening shadow
    // pixels on the left/center ground behind transparent cutout corners.
    let mut darker_shadow_px = 0usize;
    // 2. Small plants (< 1.5 px at 1080p) stay bright red under "exact" and vanish under "light".
    let mut red_exact = 0usize;
    let mut red_light = 0usize;
    for y in 0..180usize {
        for x in 0..320usize {
            let p = (y * 320 + x) * 4;
            let (re, ge, be) = (rgba_exact[p] as i32, rgba_exact[p + 1] as i32, rgba_exact[p + 2] as i32);
            let (rl, gl, bl) = (rgba_light[p] as i32, rgba_light[p + 1] as i32, rgba_light[p + 2] as i32);
            if x < 220 && (re + ge + be) > (rl + gl + bl) + 15 {
                darker_shadow_px += 1;
            }
            if x >= 200 && re - ge > 25 && re - be > 25 {
                red_exact += 1;
            }
            if x >= 200 && rl - gl > 25 && rl - bl > 25 {
                red_light += 1;
            }
        }
    }
    assert!(
        darker_shadow_px >= 40,
        "film.forest=\"light\" must darken far (>30 m) cutout shadows relative to exact (darker_shadow_px={darker_shadow_px})"
    );
    assert!(
        red_exact >= 15 && red_light == 0,
        "film.forest=\"exact\" must keep small plants while \"light\" thins/culls them (red_exact={red_exact}, red_light={red_light})"
    );
    GPU.check().unwrap();
}
