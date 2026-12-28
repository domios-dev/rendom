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
    let film = Film { scene: &scene, time: &time, folder: folder.path() };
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
        assert!(pixels != film, "{view} used film pixels");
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
        let film = Film { scene: &scene, time: &time, folder: folder.path() };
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
    let film = Film { scene: &scene, time: &time, folder: folder.path() };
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
    let film = Film { scene: &scene, time: &time, folder: folder.path() };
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
        let film = Film { scene: &scene, time: &time, folder: folder.path() };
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
    let film = Film { scene: &scene, time: &time, folder: dir.path() };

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
