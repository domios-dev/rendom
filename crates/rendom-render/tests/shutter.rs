//! Closed shutter: state, movement and ray structure run once per frame, bit-for-bit identical to
//! per-sample evaluation across pieces, copies, animated meshes, dust and a style over the picture.

use rendom_core::{Digest, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::LazyLock;
use std::time::Instant;

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap()
});

/// A 3-moment animated `.glb` quad that shifts vertically at ticks `[0, 2000, 4000]`.
fn animated_mesh() -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        accessors.push(json!({
            "bufferView": views.len() - 1,
            "componentType": number,
            "count": count,
            "type": kind,
            "min": [-2, -2, -2],
            "max": [2, 2, 2]
        }));
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let indices = add(
        [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect(),
        6,
        "SCALAR",
        5123,
    );
    let normals = add(floats(&[0.0, 0.0, 1.0].repeat(4)), 4, "VEC3", 5126);
    let mut nodes = Vec::new();
    let mut meshes = Vec::new();
    for (i, lift) in [0.0f32, 0.35, 0.7].into_iter().enumerate() {
        let places = add(
            floats(&[
                -0.6,
                lift,
                0.0,
                0.6,
                lift,
                0.0,
                0.6,
                lift + 1.0,
                0.0,
                -0.6,
                lift + 1.0,
                0.0,
            ]),
            4,
            "VEC3",
            5126,
        );
        nodes.push(json!({"name": format!("M{i}"), "mesh": i}));
        meshes.push(json!({"primitives": [{
            "attributes": {"POSITION": places, "NORMAL": normals},
            "indices": indices,
            "material": 0
        }]}));
    }
    let gltf = json!({
        "asset": {
            "version": "2.0",
            "extras": {
                "rendom": {
                    "ticks": [0, 2000, 4000],
                    "box": [[-0.6, -0.1, 0.0], [0.6, 0.1, 1.7]]
                }
            }
        },
        "nodes": nodes,
        "meshes": meshes,
        "materials": [{"name": "Mat", "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.3, 0.2, 1.0], "metallicFactor": 0}}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&gltf).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [
        2u32,
        (28 + text.len() + data.len()) as u32,
        text.len() as u32,
    ] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

/// Builds a scene exercising pieces, copies with sway, an animated mesh, dust, and optional `film.picture`.
fn rich_scene(
    mesh_digest: Digest,
    shutter: f32,
    style: Option<&str>,
    piece_count: usize,
    copy_count: usize,
) -> (Value, FilmTime) {
    let mut piece_ids = Vec::with_capacity(piece_count);
    let mut piece_places = Vec::with_capacity(piece_count);
    let mut piece_sizes = Vec::with_capacity(piece_count);
    let mut piece_starts = Vec::with_capacity(piece_count);
    let mut piece_spins = Vec::with_capacity(piece_count);
    let mut piece_lifts = Vec::with_capacity(piece_count);
    let mut piece_arrives = Vec::with_capacity(piece_count);
    for i in 0..piece_count {
        let x = ((i % 8) as f32 - 3.5) * 0.45;
        let z = (i / 8) as f32 * 0.42 - 0.6;
        piece_ids.push(i as u32 + 1);
        piece_places.push([x, 0.0, z]);
        piece_sizes.push([0.36, 0.36, 0.36]);
        piece_starts.push([x * 2.0, -2.5, z + 3.0]);
        piece_spins.push([0.4, 0.6, 0.3]);
        piece_lifts.push(1.2);
        // First half landed, second half flying around tick 2000 (sorted by arrive, then id).
        piece_arrives.push(if i < piece_count / 2 { -20_000 } else { 20_000 });
    }
    let pieces_table = json!({
        "id": {"u32": piece_ids},
        "rest_place": {"vec3": piece_places},
        "full_size": {"vec3": piece_sizes},
        "start_place": {"vec3": piece_starts},
        "spin": {"vec3": piece_spins},
        "lift": {"f32": piece_lifts},
        "arrive": {"i32": piece_arrives}
    });

    let copy_ids: Vec<u32> = (1..=copy_count as u32).collect();
    let copy_places: Vec<[f32; 3]> = (0..copy_count)
        .map(|i| [((i % 6) as f32 - 2.5) * 0.6, ((i / 6) as f32) * 0.5, 0.0])
        .collect();
    let copies_table = json!({
        "id": {"u32": copy_ids},
        "rest_place": {"vec3": copy_places}
    });

    let dust_count = 32usize;
    let dust_ids: Vec<u32> = (1..=dust_count as u32).collect();
    let dust_places: Vec<[f32; 3]> = (0..dust_count)
        .map(|i| [((i % 8) as f32 - 3.5) * 0.5, -1.0 + (i / 8) as f32 * 0.5, 0.5 + (i % 4) as f32 * 0.4])
        .collect();
    let dust_radii = vec![0.05f32; dust_count];
    let dust_table = json!({
        "id": {"u32": dust_ids},
        "rest_place": {"vec3": dust_places},
        "air_place": {"vec3": dust_places},
        "rest_radius": {"f32": dust_radii}
    });

    let mut film_block = json!({});
    if let Some(style) = style {
        film_block["picture"] = json!(style);
    }

    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "shutter_test",
        "frame": [9, 16],
        "seed": 7,
        "film": film_block,
        "models": {
            "tuft": [{
                "name": "blade",
                "class": "free",
                "size": [0.2, 0.2, 0.7],
                "at": [0, 0, 0.35],
                "look": "green"
            }]
        },
        "objects": [
            {
                "name": "floor",
                "class": "stage",
                "size": [30, 30, 0.2],
                "at": [0, 0, -0.1],
                "look": "ground",
                "build": {"kind": "plane"}
            },
            {
                "name": "stones",
                "class": "wall",
                "size": [4.0, 1.0, 2.0],
                "at": [-0.8, 1.5, 1.0],
                "look": "stone",
                "build": {
                    "kind": "pieces",
                    "table": pieces_table,
                    "operators": [{
                        "name": "fly",
                        "operator": "arrival",
                        "set": {"land": "hit", "flight": 1.0, "power": 2.0}
                    }]
                }
            },
            {
                "name": "weeds",
                "class": "free",
                "size": [4.0, 3.0, 1.0],
                "at": [0.0, -1.0, 0.0],
                "look": "green",
                "build": {
                    "kind": "copies",
                    "of": ["tuft"],
                    "table": copies_table,
                    "operators": [{
                        "name": "wind",
                        "operator": "sway",
                        "set": {"strength": 0.25}
                    }]
                }
            },
            {
                "name": "walker",
                "class": "free",
                "size": [1.2, 0.2, 1.7],
                "at": [1.4, 0.6, 0.85],
                "look": "paint",
                "build": {
                    "kind": "mesh",
                    "file": "walker.glb",
                    "digest": mesh_digest,
                    "ticks": [0, 2000, 4000]
                }
            },
            {
                "name": "motes",
                "class": "free",
                "size": [5.0, 3.0, 3.0],
                "at": [0.0, 0.0, 1.5],
                "look": "dust",
                "build": {
                    "kind": "points",
                    "table": dust_table,
                    "operators": [{
                        "name": "drift",
                        "operator": "drift",
                        "set": {"wind": [0.6, 0.2, 0.1]}
                    }]
                }
            }
        ],
        "looks": {
            "ground": {"kind": "material.plain", "values": {"colour": [0.2, 0.22, 0.25], "roughness": 0.8}},
            "stone": {"kind": "material.slate", "values": {}},
            "green": {"kind": "material.plain", "values": {"colour": [0.18, 0.42, 0.2], "roughness": 0.7}},
            "paint": {"kind": "material.plain", "values": {"colour": [0.7, 0.3, 0.2], "roughness": 0.5}},
            "dust": {"kind": "material.dust", "values": {"glow": 1.5, "size": 1.2}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.2}},
            "sky": {"kind": "light.sky", "values": {"low": [0.2, 0.25, 0.3], "high": [0.1, 0.15, 0.25]}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 1}}
        },
        "shots": [{
            "name": "s",
            "from": 0,
            "to": 2,
            "shutter": shutter,
            "camera": [
                {"at": 0, "pos": [0, -8.0, 2.2], "target": [0, 0.5, 1.0], "vfov": 40, "focus": 8.0},
                {"at": 1, "pos": [0.6, -7.6, 2.4], "target": [0, 0.5, 1.0], "vfov": 40, "focus": 8.0}
            ]
        }]
    });
    let time = FilmTime::read(
        "time.json",
        r#"{"rate": [24, 1], "end": 96000, "strikes": {"hit": 12000}}"#,
    )
    .unwrap();
    (scene, time)
}

fn assert_bit_identical(a: &Drawn, b: &Drawn, label: &str) {
    let f32_bits = |slice: &[f32]| -> Vec<u32> { slice.iter().map(|x| x.to_bits()).collect() };
    let a_color = a.frame.color().unwrap().image().pixels().as_f32().unwrap();
    let b_color = b.frame.color().unwrap().image().pixels().as_f32().unwrap();
    assert_eq!(
        f32_bits(a_color),
        f32_bits(b_color),
        "{label}: linear color differs"
    );
    let a_pic = a.picture.pixels().as_f32().unwrap();
    let b_pic = b.picture.pixels().as_f32().unwrap();
    assert_eq!(
        f32_bits(a_pic),
        f32_bits(b_pic),
        "{label}: finished picture differs"
    );
    let a_ids = a
        .frame
        .layer("ids")
        .unwrap()
        .image()
        .pixels()
        .as_u32()
        .unwrap();
    let b_ids = b
        .frame
        .layer("ids")
        .unwrap()
        .image()
        .pixels()
        .as_u32()
        .unwrap();
    assert_eq!(a_ids, b_ids, "{label}: ids differ");
    let a_depth = a
        .frame
        .layer("depth")
        .unwrap()
        .image()
        .pixels()
        .as_f32()
        .unwrap();
    let b_depth = b
        .frame
        .layer("depth")
        .unwrap()
        .image()
        .pixels()
        .as_f32()
        .unwrap();
    assert_eq!(
        f32_bits(a_depth),
        f32_bits(b_depth),
        "{label}: depth differs"
    );
    assert_eq!(a.rays, b.rays, "{label}: ray counts differ");
}

fn runs_of(drawn: &Drawn, name: &str) -> u32 {
    drawn
        .report
        .passes
        .iter()
        .find(|p| p.name == name)
        .map_or(0, |p| p.runs)
}

#[test]
fn closed_shutter_matches_per_sample_bit_for_bit_across_all_scene_kinds() {
    let dir = tempfile::tempdir().unwrap();
    let mesh_bytes = animated_mesh();
    let mesh_digest = Digest::of(&mesh_bytes);
    std::fs::write(dir.path().join("walker.glb"), &mesh_bytes).unwrap();

    for (label, style) in [("plain", None), ("styled_wash", Some("wash"))] {
        let (scene_val, time) = rich_scene(mesh_digest, 0.0, style, 16, 12);
        let scene = Scene::read("scene.json", &scene_val.to_string()).unwrap();
        let film = Film {
            scene: &scene,
            time: &time,
            folder: Path::new(dir.path()),
            rows: None,
        };
        let quality = Quality {
            size: [180, 320],
            samples: 8,
            ..Quality::named("draft").unwrap()
        };

        let mut old_r = Renderer::new(&GPU, film, &quality).unwrap();
        old_r.share_closed_shutter(false);
        let old_f = old_r.start(1).unwrap();
        let old_drawn = old_r.finish(old_f).unwrap();

        let mut new_r = Renderer::new(&GPU, film, &quality).unwrap();
        let new_f = new_r.start(1).unwrap();
        let new_drawn = new_r.finish(new_f).unwrap();

        assert_bit_identical(&old_drawn, &new_drawn, label);

        // Verify per-frame work runs once with closed shutter vs once per round before.
        let expected_old = runs_of(&old_drawn, "build");
        assert!(
            expected_old >= 8,
            "{label}: expected per-sample build >= 8, got {expected_old}"
        );
        assert_eq!(runs_of(&new_drawn, "build"), 1, "{label}: build runs");
        assert_eq!(runs_of(&new_drawn, "place"), 1, "{label}: place runs");
        assert_eq!(runs_of(&new_drawn, "lean"), 1, "{label}: lean runs");
        assert_eq!(
            runs_of(&old_drawn, "lean"),
            expected_old,
            "{label}: old lean runs"
        );
    }
}

#[test]
fn open_shutter_is_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let mesh_bytes = animated_mesh();
    let mesh_digest = Digest::of(&mesh_bytes);
    std::fs::write(dir.path().join("walker.glb"), &mesh_bytes).unwrap();

    let (scene_val, time) = rich_scene(mesh_digest, 0.5, None, 16, 12);
    let scene = Scene::read("scene.json", &scene_val.to_string()).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: Path::new(dir.path()),
        rows: None,
    };
    let quality = Quality {
        size: [180, 320],
        samples: 8,
        ..Quality::named("draft").unwrap()
    };

    let mut old_r = Renderer::new(&GPU, film, &quality).unwrap();
    old_r.share_closed_shutter(false);
    let old_f = old_r.start(1).unwrap();
    let old_drawn = old_r.finish(old_f).unwrap();

    let mut new_r = Renderer::new(&GPU, film, &quality).unwrap();
    let new_f = new_r.start(1).unwrap();
    let new_drawn = new_r.finish(new_f).unwrap();

    assert_bit_identical(&old_drawn, &new_drawn, "open_shutter");
    assert_eq!(
        runs_of(&old_drawn, "build"),
        runs_of(&new_drawn, "build"),
        "open shutter must keep per-sample build"
    );
    assert_eq!(
        runs_of(&old_drawn, "lean"),
        runs_of(&new_drawn, "lean"),
        "open shutter must keep per-sample lean"
    );
}

fn stats(mut xs: Vec<f64>) -> (f64, f64) {
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    let median = if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    };
    let p95 = xs[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)];
    (median, p95)
}

#[test]
#[ignore = "measures on quiet card"]
fn measure_closed_shutter_time_saved() {
    let external = std::env::var("RENDOM_SHUTTER_SCENE").ok();
    let dir = tempfile::tempdir().unwrap();
    let (scene, time, folder, frame, size) = if let Some(scene_path) = external {
        let scene_path = std::path::PathBuf::from(scene_path);
        let folder = scene_path
            .parent()
            .unwrap_or(Path::new("."))
            .to_path_buf();
        let scene = Scene::load_file(&scene_path).unwrap();
        let time = if let Ok(time_path) = std::env::var("RENDOM_SHUTTER_TIME") {
            let ttext = std::fs::read_to_string(&time_path).unwrap();
            FilmTime::read(&time_path, &ttext).unwrap()
        } else {
            let end_s = scene
                .shots
                .iter()
                .map(|s| s.to.plus.seconds())
                .fold(2.0_f64, f64::max);
            let end_ticks = (end_s * 48_000.0).ceil() as i64;
            FilmTime::read(
                "time.json",
                &format!(r#"{{"rate": [24, 1], "end": {end_ticks}, "strikes": {{}}}}"#),
            )
            .unwrap()
        };
        let frame: u32 = std::env::var("RENDOM_SHUTTER_FRAME")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                let first_tick = scene.shots[0].from.resolve(&time.strikes).unwrap();
                time.rate.tick_to_frame(first_tick).max(0) as u32
            });
        let size = match std::env::var("RENDOM_SHUTTER_SIZE").ok().as_deref() {
            Some("final") => [1080, 1920],
            _ => [540, 960],
        };
        (scene, time, folder, frame, size)
    } else {
        let mesh_bytes = animated_mesh();
        let mesh_digest = Digest::of(&mesh_bytes);
        std::fs::write(dir.path().join("walker.glb"), &mesh_bytes).unwrap();
        let (scene_val, time) = rich_scene(mesh_digest, 0.0, None, 256, 128);
        let scene = Scene::read("scene.json", &scene_val.to_string()).unwrap();
        (scene, time, dir.path().to_path_buf(), 1, [540, 960])
    };
    let film = Film {
        scene: &scene,
        time: &time,
        folder: Path::new(&folder),
        rows: None,
    };
    let repeats: usize = std::env::var("RENDOM_SHUTTER_REPEATS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);

    for samples in [2u32, 8, 16] {
        let quality = Quality {
            size,
            samples,
            ..Quality::named("draft").unwrap()
        };
        let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
        renderer.remember(0);
        // Verify bit-for-bit equality on this scene first.
        renderer.share_closed_shutter(false);
        let f_old = renderer.start(frame).unwrap();
        let d_old = renderer.finish(f_old).unwrap();
        renderer.share_closed_shutter(true);
        let f_new = renderer.start(frame).unwrap();
        let d_new = renderer.finish(f_new).unwrap();
        assert_bit_identical(&d_old, &d_new, &format!("samples={samples} frame={frame}"));
        // Extra warm-up.
        for on in [false, true] {
            renderer.share_closed_shutter(on);
            let f = renderer.start(frame).unwrap();
            let _ = renderer.finish(f).unwrap();
        }
        let (mut old_gpu, mut new_gpu) = (Vec::with_capacity(repeats), Vec::with_capacity(repeats));
        let (mut old_wall, mut new_wall) = (Vec::with_capacity(repeats), Vec::with_capacity(repeats));
        for rep in 0..repeats {
            let order = if rep % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for on in order {
                renderer.share_closed_shutter(on);
                let t0 = Instant::now();
                let f = renderer.start(frame).unwrap();
                let drawn = renderer.finish(f).unwrap();
                let wall = t0.elapsed().as_secs_f64() * 1e3;
                if on {
                    new_gpu.push(drawn.report.gpu_ms);
                    new_wall.push(wall);
                } else {
                    old_gpu.push(drawn.report.gpu_ms);
                    old_wall.push(wall);
                }
            }
        }
        let (og_m, og_p95) = stats(old_gpu);
        let (ng_m, ng_p95) = stats(new_gpu);
        let (ow_m, ow_p95) = stats(old_wall);
        let (nw_m, nw_p95) = stats(new_wall);
        println!(
            "frame={frame} size={}x{} samples={samples:2} n={repeats} (bit-identical) | GPU old={og_m:.2}ms (p95 {og_p95:.2}) new={ng_m:.2}ms (p95 {ng_p95:.2}) saved={:.2}ms | Wall old={ow_m:.2}ms (p95 {ow_p95:.2}) new={nw_m:.2}ms (p95 {nw_p95:.2}) saved={:.2}ms",
            size[0],
            size[1],
            og_m - ng_m,
            ow_m - nw_m
        );
    }
}
