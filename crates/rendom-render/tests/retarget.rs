//! GPU end-to-end tests for live skeletal animation retargeting (`build.retarget`):
//! - Runs in BOTH `Way::Full` (`final`) and `Way::Fast` (`fast`)
//! - Live retarget matches baked retarget `.glb` visually and geometrically
//! - Switching clips or setting retarget compiles 0 shaders and rebuilds 0 BLASes with resident `Cache`

use rendom_core::{Digest, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_mesh::{Bytes, Mesh, RetargetMap, RetargetSession, bake_clip_to_glb};
use rendom_render::{Cache, Drawn, FileFormat, Film, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::sync::LazyLock;

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..DeviceOptions::default()
    })
    .unwrap()
});

/// Builds a compact rigged humanoid GLB with configurable height, optional 2 clips (`wave_a`, `wave_b`),
/// and different bone names when `short_names` is true (to test cross-rig name mapping).
fn rigged_actor_glb(hip_y: f32, short_names: bool, with_clips: bool) -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };

    // Build a simple visible skinned humanoid stick-box (torso + right arm tube).
    let mut places = Vec::<[f32; 3]>::new();
    let mut normals = Vec::<[f32; 3]>::new();
    let mut joints = Vec::<[u16; 4]>::new();
    let mut weights = Vec::<[f32; 4]>::new();
    let mut indices = Vec::<u16>::new();

    let push_box = |places: &mut Vec<[f32; 3]>,
                    normals: &mut Vec<[f32; 3]>,
                    joints: &mut Vec<[u16; 4]>,
                    weights: &mut Vec<[f32; 4]>,
                    indices: &mut Vec<u16>,
                    lo: [f32; 3],
                    hi: [f32; 3],
                    joint: u16| {
        let base = places.len() as u16;
        let pts = [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ];
        for p in pts {
            places.push(p);
            normals.push([0.0, 0.0, 1.0]);
            joints.push([joint, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
        }
        for [a, b, c, d] in [
            [0u16, 1, 2, 3],
            [4, 7, 6, 5],
            [0, 4, 5, 1],
            [2, 6, 7, 3],
            [0, 3, 7, 4],
            [1, 5, 6, 2],
        ] {
            indices.extend([base + a, base + b, base + c, base + a, base + c, base + d]);
        }
    };

    let s = hip_y;
    // Torso box (joint 1)
    push_box(&mut places, &mut normals, &mut joints, &mut weights, &mut indices, [-0.14 * s, 0.9 * s, -0.08 * s], [0.14 * s, 1.45 * s, 0.08 * s], 1);
    // Right upper arm box (joint 3)
    push_box(&mut places, &mut normals, &mut joints, &mut weights, &mut indices, [0.16 * s, 1.08 * s, -0.05 * s], [0.26 * s, 1.38 * s, 0.05 * s], 3);
    // Right forearm box (joint 4)
    push_box(&mut places, &mut normals, &mut joints, &mut weights, &mut indices, [0.16 * s, 0.78 * s, -0.05 * s], [0.26 * s, 1.08 * s, 0.05 * s], 4);
    // Right hand box (joint 5)
    push_box(&mut places, &mut normals, &mut joints, &mut weights, &mut indices, [0.15 * s, 0.66 * s, -0.06 * s], [0.27 * s, 0.78 * s, 0.06 * s], 5);

    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u16s = |all: &[u16]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &places {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let pos_acc = add(floats(places.as_flattened()), places.len(), "VEC3", 5126, Some((lo, hi)));
    let nrm_acc = add(floats(normals.as_flattened()), normals.len(), "VEC3", 5126, None);
    let jnt_acc = add(u16s(joints.as_flattened()), joints.len(), "VEC4", 5123, None);
    let wgt_acc = add(floats(weights.as_flattened()), weights.len(), "VEC4", 5126, None);
    let idx_acc = add(u16s(&indices), indices.len(), "SCALAR", 5123, None);

    let ibm = |tx: f32, ty: f32| -> [f32; 16] {
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -tx, -ty, 0.0, 1.0]
    };
    let mut ibms = Vec::new();
    for (tx, ty) in [
        (0.0, 0.9 * s),
        (0.0, 1.38 * s),
        (0.0, 1.60 * s),
        (0.21 * s, 1.38 * s),
        (0.21 * s, 1.08 * s),
        (0.21 * s, 0.78 * s),
    ] {
        ibms.extend_from_slice(&ibm(tx, ty));
    }
    let ibm_acc = add(floats(&ibms), 6, "MAT4", 5126, None);

    let mut anims = Vec::new();
    if with_clips {
        let t_acc = add(floats(&[0.0, 0.5, 1.0]), 3, "SCALAR", 5126, None);
        // Clip 1: raise arm out sideways (+Z in glTF -> rot around Z).
        let a1 = 1.4_f32;
        let r1 = add(
            floats(&[
                0.0, 0.0, (a1 * 0.5).sin(), (a1 * 0.5).cos(),
                0.0, 0.0, (a1 * 0.5).sin(), (a1 * 0.5).cos(),
                0.0, 0.0, (a1 * 0.5).sin(), (a1 * 0.5).cos(),
            ]),
            3,
            "VEC4",
            5126,
            None,
        );
        anims.push(json!({
            "name": "raise_side",
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r1}],
            "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}]
        }));
        // Clip 2: pitch arm forward (-X in glTF).
        let a2 = -1.3_f32;
        let r2 = add(
            floats(&[
                (a2 * 0.5).sin(), 0.0, 0.0, (a2 * 0.5).cos(),
                (a2 * 0.5).sin(), 0.0, 0.0, (a2 * 0.5).cos(),
                (a2 * 0.5).sin(), 0.0, 0.0, (a2 * 0.5).cos(),
            ]),
            3,
            "VEC4",
            5126,
            None,
        );
        anims.push(json!({
            "name": "reach_front",
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r2}],
            "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}]
        }));
    }

    let names = if short_names {
        ["hips", "torso", "head", "uarm_R", "farm_R", "hand_R"]
    } else {
        ["pelvis", "chest", "head", "upper_arm_R", "forearm_R", "hand_R"]
    };
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 6]}],
        "nodes": [
            {"name": names[0], "translation": [0.0, 0.9 * s, 0.0], "children": [1]},
            {"name": names[1], "translation": [0.0, 0.48 * s, 0.0], "children": [2, 3]},
            {"name": names[2], "translation": [0.0, 0.22 * s, 0.0]},
            {"name": names[3], "translation": [0.21 * s, 0.0, 0.0], "children": [4]},
            {"name": names[4], "translation": [0.0, -0.30 * s, 0.0], "children": [5]},
            {"name": names[5], "translation": [0.0, -0.30 * s, 0.0]},
            {"name": "actor_mesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2, 3, 4, 5], "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc,
            "material": 0
        }]}],
        "materials": [{"name": "clay", "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.35, 0.2, 1.0], "roughnessFactor": 0.6, "metallicFactor": 0.0}}],
        "animations": anims,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&doc).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

fn scene_json(file: &str, glb: &[u8], retarget: Option<Value>) -> Value {
    let mut build = json!({
        "kind": "mesh",
        "file": file,
        "digest": Digest::of(glb)
    });
    if let Some(rt) = retarget {
        build["retarget"] = rt;
    }
    json!({
        "schema": "rendom.scene/1",
        "name": "retarget_gpu_test",
        "frame": [16, 9],
        "seed": 7,
        "objects": [
            {
                "name": "floor",
                "class": "stage",
                "size": [20, 20, 1],
                "at": [0, 0, -0.5],
                "look": "ground",
                "build": {"kind": "solid"}
            },
            {
                "name": "actor",
                "class": "free",
                "size": [0.6, 0.3, 1.2],
                "at": [0.0, 0.0, 0.6],
                "build": build
            }
        ],
        "looks": {
            "ground": {"kind": "material.plain", "values": {"colour": [0.22, 0.24, 0.28], "roughness": 0.9}},
            "sky": {"kind": "light.sky", "values": {"low": [0.8, 0.85, 0.9], "high": [0.9, 0.95, 1.0], "fill": [0.1, 0.1, 0.1]}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.4, -0.7, 0.6], "strength": 2.5}},
            "plain": {"kind": "picture.finish", "values": {"bounces": 1}}
        },
        "tracks": {},
        "shots": [{
            "name": "s1",
            "from": 0,
            "to": 2,
            "camera": [{
                "at": 0,
                "pos": [0.0, -3.5, 0.8],
                "target": [0.0, 0.0, 0.7],
                "vfov": 35,
                "focus": 3.5
            }]
        }]
    })
}

fn rgb_pixels(drawn: &Drawn) -> Vec<f32> {
    if let Some(f) = drawn.picture.pixels().as_f32() {
        f.to_vec()
    } else if let Some(u) = drawn.picture.pixels().as_u8() {
        u.iter().map(|&b| f32::from(b) / 255.0).collect()
    } else {
        panic!("unexpected pixel format");
    }
}

fn mean_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

#[test]
fn live_retarget_works_in_fast_and_final_with_zero_shader_compiles_and_resident_cache() {
    let src_glb = rigged_actor_glb(1.0, false, true);
    let tgt_glb = rigged_actor_glb(0.6, true, false);
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("src.glb"), &src_glb).unwrap();
    std::fs::write(folder.path().join("tgt.glb"), &tgt_glb).unwrap();

    // Build map JSON + baked GLB for `raise_side`.
    let src_mesh = Mesh::of(&Bytes {
        name: "src.glb".into(),
        file: src_glb.clone(),
        beside: Default::default(),
    })
    .unwrap();
    let tgt_mesh = Mesh::of(&Bytes {
        name: "tgt.glb".into(),
        file: tgt_glb.clone(),
        beside: Default::default(),
    })
    .unwrap();
    let map = RetargetMap::build(
        src_mesh.skeleton.as_ref().unwrap(),
        tgt_mesh.skeleton.as_ref().unwrap(),
        None,
    )
    .unwrap();
    std::fs::write(
        folder.path().join("map.json"),
        serde_json::to_string_pretty(&map).unwrap(),
    )
    .unwrap();
    let session = RetargetSession::new(
        src_mesh.skeleton.clone().unwrap(),
        tgt_mesh.skeleton.clone().unwrap(),
        &map,
        0,
    )
    .unwrap();
    let baked_glb = bake_clip_to_glb(&session, &tgt_glb, 24.0, None).unwrap();
    std::fs::write(folder.path().join("tgt_baked.glb"), &baked_glb).unwrap();

    let time = FilmTime::read(
        "time.json",
        &json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string(),
    )
    .unwrap();

    let scene_rest = Scene::read("scene.json", &scene_json("tgt.glb", &tgt_glb, None).to_string()).unwrap();
    let scene_live_a = Scene::read(
        "scene.json",
        &scene_json(
            "tgt.glb",
            &tgt_glb,
            Some(json!({"from": "src.glb", "clip": "raise_side", "map": "map.json"})),
        )
        .to_string(),
    )
    .unwrap();
    let scene_live_b = Scene::read(
        "scene.json",
        &scene_json(
            "tgt.glb",
            &tgt_glb,
            Some(json!({"from": "src.glb", "clip": "reach_front", "map": "map.json"})),
        )
        .to_string(),
    )
    .unwrap();
    let scene_baked = Scene::read(
        "scene.json",
        &scene_json("tgt_baked.glb", &baked_glb, None).to_string(),
    )
    .unwrap();

    let qualities = [
        (
            "Way::Full",
            Quality {
                size: [160, 90],
                samples: 8,
                ..Quality::named(Quality::DEFAULT).unwrap()
            },
        ),
        (
            "Way::Fast",
            Quality {
                size: [160, 90],
                samples: 4,
                file: FileFormat::Png16Small,
                ..Quality::named(Quality::FAST).unwrap()
            },
        ),
    ];

    for (label, quality) in qualities {
        let mut cache = Cache::new();
        let mut draw_cached = |scene: &Scene, frame: u32| -> (Drawn, rendom_render::CacheStats) {
            let film = Film { scene, time: &time, folder: folder.path(), rows: None };
            let mut r = Renderer::new_with_cache(&GPU, film, &quality, &mut cache).unwrap();
            let stats = r.cache_stats();
            let s = r.start(frame).unwrap();
            let drawn = r.finish(s).unwrap();
            GPU.check().unwrap();
            r.recycle(&GPU, &mut cache);
            (drawn, stats)
        };

        // 1. Warm with rest scene.
        let (d_rest, _) = draw_cached(&scene_rest, 0);
        // 2. Enable live retarget clip A (`raise_side`) -> 0 shaders compiled!
        let (d_live_a, stats_a) = draw_cached(&scene_live_a, 0);
        assert_eq!(
            stats_a.shaders_compiled, 0,
            "{label}: enabling live retarget must compile 0 shaders, got {}",
            stats_a.shaders_compiled
        );
        // 3. Switch live retarget to clip B (`reach_front`) -> 0 shaders compiled, 0 BLASes rebuilt, 0 meshes loaded!
        let (d_live_b, stats_b) = draw_cached(&scene_live_b, 0);
        assert_eq!(
            stats_b.shaders_compiled, 0,
            "{label}: switching retarget clip must compile 0 shaders, got {}",
            stats_b.shaders_compiled
        );
        assert_eq!(
            stats_b.blas_built, 0,
            "{label}: switching retarget clip must rebuild 0 BLASes, got {}",
            stats_b.blas_built
        );
        assert_eq!(
            stats_b.meshes_loaded, 0,
            "{label}: switching retarget clip must reuse cached source+target meshes, got {}",
            stats_b.meshes_loaded
        );

        // 4. Render baked GLB and compare against live retarget clip A!
        let (d_baked, _) = draw_cached(&scene_baked, 0);

        let px_rest = rgb_pixels(&d_rest);
        let px_a = rgb_pixels(&d_live_a);
        let px_b = rgb_pixels(&d_live_b);
        let px_baked = rgb_pixels(&d_baked);

        assert!(mean_abs_diff(&px_rest, &px_a) > 0.003, "{label}: live retarget clip A did not move actor");
        assert!(mean_abs_diff(&px_a, &px_b) > 0.003, "{label}: switching clip A -> B did not change pose");

        // Live retarget vs baked retarget must match closely (exact geometry!).
        let ids_of = |d: &Drawn| -> Vec<u32> {
            d.frame
                .layers()
                .iter()
                .find(|l| l.name() == "ids")
                .unwrap()
                .image()
                .pixels()
                .as_u32()
                .unwrap()
                .to_vec()
        };
        assert_eq!(
            ids_of(&d_live_a),
            ids_of(&d_baked),
            "{label}: live retarget and baked retarget silhouettes must match identically"
        );
        let diff_baked = mean_abs_diff(&px_a, &px_baked);
        assert!(
            diff_baked < 1e-3,
            "{label}: live vs baked pixel diff {diff_baked} too large"
        );
    }
}
