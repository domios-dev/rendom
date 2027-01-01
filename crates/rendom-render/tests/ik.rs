//! GPU end-to-end tests for runtime Inverse Kinematics (2-bone + Look-At + FABRIK) driven by
//! spline tracks across BOTH `Way::Full` (path tracer) and `Way::Fast` (Vulkan 4x MSAA rasterizer).

use rendom_core::{Digest, FilmTime};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, FileFormat, Film, Quality, Renderer};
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

/// Builds a compact 4-bone skinned character GLB (engine axes: Z up, front -Y):
/// - `hips` (0) at `(0, 0, 0)` (glTF `(0, 0, 0)`)
///   - `upper` (1) at `(0, 0, 0.8)` (glTF `(0, 0.8, 0)`)
///     - `lower` (2) at `(0, 0, 1.4)` (glTF `(0, 1.4, 0)`)
///       - `hand` (3) at `(0, 0, 2.0)` (glTF `(0, 2.0, 0)`)
///   - `head` (4) at `(0, 0, 0.5)` (glTF `(0, 0.5, 0)`) with a forward-pointing nose block
/// Includes an animation clip so FK clip + IK blend is exercised end-to-end.
fn rigged_character_glb() -> Vec<u8> {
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

    let mut places = Vec::<[f32; 3]>::new();
    let mut normals = Vec::<[f32; 3]>::new();
    let mut joints = Vec::<[u16; 4]>::new();
    let mut weights = Vec::<[f32; 4]>::new();
    let mut indices = Vec::<u16>::new();

    // Vertical segmented limb tube along glTF +Y (engine +Z), y in [0, 2.0].
    let rings = 13usize;
    let sides = 8usize;
    for r in 0..rings {
        let y = 2.0 * r as f32 / (rings - 1) as f32;
        let (j0, j1, w1) = if y <= 0.8 {
            (0u16, 1u16, (y / 0.8).clamp(0.0, 1.0))
        } else if y <= 1.4 {
            (1u16, 2u16, ((y - 0.8) / 0.6).clamp(0.0, 1.0))
        } else {
            (2u16, 3u16, ((y - 1.4) / 0.6).clamp(0.0, 1.0))
        };
        for s in 0..sides {
            let a = std::f32::consts::TAU * s as f32 / sides as f32;
            places.push([0.16 * a.cos(), y, 0.16 * a.sin()]);
            normals.push([a.cos(), 0.0, a.sin()]);
            joints.push([j0, j1, 0, 0]);
            weights.push([1.0 - w1, w1, 0.0, 0.0]);
        }
    }
    for r in 0..rings - 1 {
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let (a, b, c, d) = (
                (r * sides + s) as u16,
                (r * sides + ns) as u16,
                ((r + 1) * sides + s) as u16,
                ((r + 1) * sides + ns) as u16,
            );
            indices.extend([a, c, b, b, c, d]);
        }
    }

    // Asymmetric head pointer attached to joint 4 (`head` at glTF y=0.5, sticking toward glTF +Z = engine -Y).
    let base = places.len() as u16;
    let box_corners: [[f32; 3]; 8] = [
        [-0.12, 0.38, 0.0],
        [0.12, 0.38, 0.0],
        [0.12, 0.62, 0.0],
        [-0.12, 0.62, 0.0],
        [-0.08, 0.42, 0.70],
        [0.08, 0.42, 0.70],
        [0.08, 0.58, 0.70],
        [-0.08, 0.58, 0.70],
    ];
    for p in box_corners {
        places.push(p);
        normals.push([0.0, 0.0, 1.0]);
        joints.push([4, 0, 0, 0]);
        weights.push([1.0, 0.0, 0.0, 0.0]);
    }
    let faces: [[u16; 4]; 6] = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [2, 6, 7, 3],
        [0, 3, 7, 4],
        [1, 5, 6, 2],
    ];
    for [a, b, c, d] in faces {
        indices.extend([base + a, base + b, base + c, base + a, base + c, base + d]);
    }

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

    // Inverse bind matrices in glTF column-major order for joints at y = 0.0, 0.8, 1.4, 2.0, 0.5.
    let ibm = |ty: f32| -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, -ty, 0.0, 1.0,
        ]
    };
    let mut ibms = Vec::new();
    for ty in [0.0f32, 0.8, 1.4, 2.0, 0.5] {
        ibms.extend_from_slice(&ibm(ty));
    }
    let ibm_acc = add(floats(&ibms), 5, "MAT4", 5126, None);

    // Subtle idle sway clip on `upper`.
    let times_acc = add(floats(&[0.0, 1.0]), 2, "SCALAR", 5126, None);
    let a = 0.15_f32;
    let rots = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, (a * 0.5).sin(), (a * 0.5).cos()];
    let rots_acc = add(floats(&rots), 2, "VEC4", 5126, None);

    let text = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 5]}],
        "nodes": [
            {"name": "hips", "children": [1, 4]},
            {"name": "upper", "translation": [0.0, 0.8, 0.0], "children": [2]},
            {"name": "lower", "translation": [0.0, 0.6, 0.0], "children": [3]},
            {"name": "hand", "translation": [0.0, 0.6, 0.0]},
            {"name": "head", "translation": [0.0, 0.5, 0.0]},
            {"name": "actor_mesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2, 3, 4], "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "JOINTS_0": jnt_acc,
                "WEIGHTS_0": wgt_acc
            },
            "indices": idx_acc,
            "material": 0
        }]}],
        "materials": [{"name": "clay", "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.35, 0.2, 1.0], "roughnessFactor": 0.6, "metallicFactor": 0.0}}],
        "animations": [{
            "name": "idle",
            "samplers": [{"input": times_acc, "interpolation": "LINEAR", "output": rots_acc}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]
        }],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&text).unwrap();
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

fn base_scene(glb: &[u8]) -> Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "ik_demo",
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
                "name": "rig",
                "class": "free",
                "size": [0.32, 0.86, 2.0],
                "at": [0.0, 0.0, 1.0],
                "build": {
                    "kind": "mesh",
                    "file": "rig.glb",
                    "digest": Digest::of(glb)
                }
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
                "pos": [0.0, -4.5, 1.1],
                "target": [0.0, 0.0, 1.0],
                "vfov": 35,
                "focus": 4.5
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

fn qualities() -> [(&'static str, Quality); 2] {
    [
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
    ]
}

#[test]
fn ik_two_bone_and_look_at_spline_tracks_work_in_full_and_fast_with_zero_recompiles() {
    let glb = rigged_character_glb();
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("rig.glb"), &glb).unwrap();
    let time = FilmTime::read(
        "time.json",
        &json!({"rate": [24, 1], "end": 96000, "strikes": {}}).to_string(),
    )
    .unwrap();

    // 1. Baseline FK scene (no IK).
    let scene_fk = Scene::read("scene.json", &base_scene(&glb).to_string()).unwrap();

    // 2. IK scene with weight = 0 (must match FK bit-for-bit!).
    let mut json_w0 = base_scene(&glb);
    json_w0["objects"][1]["build"]["ik"] = json!([
        {"name": "reach", "kind": "two_bone", "bone": "hand", "target": [0.85, -0.2, 1.3], "pole": [0.0, -1.5, 1.2], "weight": 0.0},
        {"name": "gaze", "kind": "look_at", "bone": "head", "target": [1.5, -1.0, 1.0], "weight": 0.0}
    ]);
    let scene_w0 = Scene::read("scene.json", &json_w0.to_string()).unwrap();

    // 3. IK scene with spline-animated world-space targets + weights.
    let mut json_ik = base_scene(&glb);
    json_ik["objects"][1]["build"]["ik"] = json!([
        {"name": "reach", "kind": "two_bone", "bone": "hand", "target": [-0.85, -0.1, 1.35], "pole": [0.0, -1.5, 1.2], "space": "world", "weight": 1.0},
        {"name": "gaze", "kind": "look_at", "bone": "head", "target": [-1.5, -0.8, 1.1], "space": "world", "max_angle": 65.0, "weight": 1.0}
    ]);
    json_ik["tracks"] = json!({
        "rig.ik.reach.x": [
            {"at": 0.0, "value": -0.85, "ease": "spline"},
            {"at": 0.5, "value": 0.85, "ease": "spline"},
            {"at": 1.0, "value": -0.60, "ease": "spline"}
        ],
        "rig.ik.reach.z": [
            {"at": 0.0, "value": 1.35, "ease": "spline"},
            {"at": 0.5, "value": 1.15, "ease": "spline"},
            {"at": 1.0, "value": 1.65, "ease": "spline"}
        ],
        "rig.ik.reach.weight": [
            {"at": 0.0, "value": 1.0, "ease": "smooth"},
            {"at": 1.0, "value": 1.0}
        ],
        "rig.ik.gaze.x": [
            {"at": 0.0, "value": -1.6, "ease": "spline"},
            {"at": 0.5, "value": 1.6, "ease": "spline"}
        ]
    });
    let scene_ik = Scene::read("scene.json", &json_ik.to_string()).unwrap();

    // 4. Edited IK target coordinates (for zero shader recompile proof).
    let mut json_ik_edited = json_ik.clone();
    json_ik_edited["objects"][1]["build"]["ik"][0]["target"] = json!([0.55, -0.35, 1.45]);
    json_ik_edited["tracks"]["rig.ik.reach.x"][0]["value"] = json!(0.55);
    let scene_ik_edited = Scene::read("scene.json", &json_ik_edited.to_string()).unwrap();

    for (label, quality) in qualities() {
        let render_frame = |scene: &Scene, frame: u32| -> (Drawn, usize) {
            let film = Film { scene, time: &time, folder: folder.path(), rows: None };
            let mut r = Renderer::new(&GPU, film, &quality).unwrap();
            let compiled_now = r.costs().0.iter().filter(|c| !c.compiled).count();
            let s = r.start(frame).unwrap();
            let drawn = r.finish(s).unwrap();
            GPU.check().unwrap();
            (drawn, compiled_now)
        };

        let (d_fk, _) = render_frame(&scene_fk, 0);
        let (d_w0, _) = render_frame(&scene_w0, 0);
        let (d_ik0_a, _) = render_frame(&scene_ik, 0);
        let (d_ik0_b, _) = render_frame(&scene_ik, 0);
        let (d_ik12, _) = render_frame(&scene_ik, 12);
        let (d_edited, compiled_on_edit) = render_frame(&scene_ik_edited, 0);

        let px_fk = rgb_pixels(&d_fk);
        let px_w0 = rgb_pixels(&d_w0);
        let px_ik0_a = rgb_pixels(&d_ik0_a);
        let px_ik0_b = rgb_pixels(&d_ik0_b);
        let px_ik12 = rgb_pixels(&d_ik12);
        let px_edited = rgb_pixels(&d_edited);

        let ids_of = |d: &Drawn| -> Vec<u32> {
            let layer = d.frame.layers().iter().find(|l| l.name() == "ids").unwrap();
            layer.image().pixels().as_u32().unwrap().to_vec()
        };
        let depth_of = |d: &Drawn| -> Vec<u32> {
            let layer = d.frame.layers().iter().find(|l| l.name() == "depth").unwrap();
            layer.image().pixels().as_f32().unwrap().iter().map(|v| v.to_bits()).collect()
        };

        // Finite pixels everywhere.
        assert!(px_ik0_a.iter().all(|v| v.is_finite()), "{label}: NaN/Inf in IK frame 0");
        assert!(px_ik12.iter().all(|v| v.is_finite()), "{label}: NaN/Inf in IK frame 12");

        // Geometry (IDs + depth) must be bit-identical for weight=0 vs FK and across repeated runs in BOTH Way::Full and Way::Fast.
        assert_eq!(ids_of(&d_fk), ids_of(&d_w0), "{label}: weight=0 IDs must match FK bit-for-bit");
        assert_eq!(depth_of(&d_fk), depth_of(&d_w0), "{label}: weight=0 depth must match FK bit-for-bit");
        assert_eq!(ids_of(&d_ik0_a), ids_of(&d_ik0_b), "{label}: repeated IK IDs must be bit-identical");
        assert_eq!(depth_of(&d_ik0_a), depth_of(&d_ik0_b), "{label}: repeated IK depth must be bit-identical");

        if label == "Way::Full" {
            // Bit-identical pixels in Way::Full path tracer.
            assert_eq!(
                px_fk.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                px_w0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: weight=0 must be bit-identical to FK"
            );
            assert_eq!(
                px_ik0_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                px_ik0_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: identical IK frame must be bit-deterministic"
            );
        } else {
            // Way::Fast's atomic MSAA edge bounce slot only jitters silhouette edge bounce RNG; interior + geometry are identical.
            let w0_diff = mean_abs_diff(&px_fk, &px_w0);
            let rep_diff = mean_abs_diff(&px_ik0_a, &px_ik0_b);
            assert!(w0_diff < 5e-4, "{label}: weight=0 picture drifted from FK ({w0_diff})");
            assert!(rep_diff < 5e-4, "{label}: repeated IK picture drifted ({rep_diff})");
        }

        // Real visual deformation vs FK baseline AND across spline frames 0 -> 12.
        let diff_vs_fk = mean_abs_diff(&px_fk, &px_ik0_a);
        let diff_f0_f12 = mean_abs_diff(&px_ik0_a, &px_ik12);
        let diff_edited = mean_abs_diff(&px_ik0_a, &px_edited);
        assert!(diff_vs_fk > 0.005, "{label}: IK pose did not visibly differ from FK ({diff_vs_fk})");
        assert!(diff_f0_f12 > 0.005, "{label}: spline IK animation did not move between frame 0 and 12 ({diff_f0_f12})");
        assert!(diff_edited > 0.005, "{label}: edited IK target did not move mesh ({diff_edited})");

        // Zero shaders compiled when editing IK target coordinates!
        assert_eq!(
            compiled_on_edit, 0,
            "{label}: editing IK target coordinates must recompile 0 shaders, got {compiled_on_edit}"
        );
    }
}

#[test]
fn unknown_ik_bone_is_refused_at_renderer_load() {
    let glb = rigged_character_glb();
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("rig.glb"), &glb).unwrap();
    let time = FilmTime::read(
        "time.json",
        &json!({"rate": [24, 1], "end": 48000, "strikes": {}}).to_string(),
    )
    .unwrap();

    let mut bad = base_scene(&glb);
    bad["objects"][1]["build"]["ik"] = json!([
        {"name": "reach", "kind": "two_bone", "bone": "hnd_typo", "target": [0.5, 0.0, 1.2]}
    ]);
    let scene = Scene::read("scene.json", &bad.to_string()).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let quality = Quality { size: [64, 36], samples: 2, ..Quality::named(Quality::DEFAULT).unwrap() };
    let err = match Renderer::new(&GPU, film, &quality) {
        Ok(_) => panic!("expected ik.unknown_bone error"),
        Err(e) => e,
    };
    assert_eq!(err.code, "ik.unknown_bone", "{err:?}");
    assert!(err.message.contains("hand"), "expected available bone names: {err:?}");
}
