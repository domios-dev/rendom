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

#[test]
fn performed_box_and_skinned_actor_share_the_drawn_pose() {
    use rendom_core::{Column, Name, Strikes, Table, Tick, math::UPRIGHT};
    use rendom_scene::{Draft, Performance, Performed, SceneId};
    use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

    let actor = std::env::var_os("RENDOM_LIVING_ACTOR");
    let glb = actor.as_ref().map_or_else(rigged_character_glb, |file| std::fs::read(file).unwrap());
    let scratch = tempfile::tempdir().unwrap();
    let output = std::env::var_os("RENDOM_LIVING_PROOF").map(PathBuf::from);
    let folder = output.as_deref().unwrap_or(scratch.path());
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(folder.join("rig.glb"), &glb).unwrap();
    let mut scene = base_scene(&glb);
    let head_height = if actor.is_some() { 1.65 } else { 0.5 };
    let actor_height = if actor.is_some() { 0.89 } else { 1.0 };
    let actor_turn = if actor.is_some() { rendom_scene::turn_from_angles(180.0, 0.0, 0.0) } else { UPRIGHT };
    scene["objects"][1]["build"]["ik"] = json!([
        {"name":"gaze","kind":"look_at","bone":"head","target":[0,-4,head_height]}
    ]);
    let scarf = if actor.is_some() {
        scene["objects"][1]["size"] = json!([0.75, 0.55, 1.78]);
        ["scarf_a0", "scarf_a1", "scarf_a2"]
    } else {
        ["upper", "lower", "hand"]
    };
    scene["objects"][1]["build"]["cloth"] = json!([
        {"name":"sash","bones":scarf,"kind":"light_scarf"}
    ]);
    scene["wind"] = json!({"speed":1.0, "direction":30.0});
    scene["objects"].as_array_mut().unwrap().push(json!({
        "name":"box","class":"free","at":[-1.0,0.0,0.35],"size":[0.45,0.5,0.7],"look":"ground"
    }));
    scene["acts"] = json!([
        {"name":"go","who":"rig","from":0,"do":"walk_to","to":[1,0,actor_height]},
        {"name":"look","who":"rig","from":0,"do":"look_at","at":[2,-3,head_height]},
        {"name":"slide","who":"box","from":0,"do":"walk_to","to":[-0.8,0,0.35]}
    ]);
    let time_json = json!({"rate":[24,1],"end":96000,"strikes":{}});
    if output.is_some() {
        std::fs::write(folder.join("scene.json"), serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
        std::fs::write(folder.join("time.json"), time_json.to_string()).unwrap();
    }
    let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &time_json.to_string()).unwrap();
    let id = SceneId { rev: 1, digest: Digest::of(&glb) };
    let n = |name: &str| Name::new(name).unwrap();
    let count = 241;
    let rows = |shift: f32, look: bool, sun: f32, clip: u32| {
        let base = |start: f32, y, z, speed, turn| Table::default()
            .with("place", Column::Vec3((0..count).map(|i| [start + speed * (i as f32 / 240.0), y, z]).collect()))
            .with("turn", Column::Turn(vec![turn; count]))
            .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
        let rig = base(shift, 0.0, actor_height, 0.7, actor_turn)
            .with("clip", Column::U32(vec![clip; count]))
            .with("clip.time", Column::F32((0..count).map(|i| i as f32 / 120.0).collect()))
            .with("clip.weight", Column::F32(vec![1.0; count]))
            .with("ik.gaze.target", Column::Vec3(vec![[2.0, -3.0, head_height]; count]))
            .with("ik.gaze.weight", Column::F32((0..count)
                .map(|i| if look && (1..count - 1).contains(&i) { 1.0 } else { 0.0 }).collect()));
        Performance { of: id, shots: BTreeMap::from([(n("s1"), Arc::new(Performed::new(
                     Tick(0), Tick(95_999), Some(Tick(96_000)),
            BTreeMap::from([(n("rig"), rig), (n("box"), base(-1.3 + shift, 0.0, 0.35, 0.3, UPRIGHT))]),
            BTreeMap::from([(n("sun.strength"), rendom_scene::Channel {
                values: vec![sun; count], steps: false,
            })]), Table::default(), Tick(0),
        )))]) }
    };
    let mut made = Strikes::default();
    for act in &scene.acts {
        made.0.insert(n(&format!("{}.starts", act.name)), Tick(0));
        made.0.insert(n(&format!("{}.ends", act.name)), Tick(95_999));
    }
    let snapshot = Draft::new(id, scene, time, folder).unwrap().finish(rows(0.0, true, 2.5, 0), made).unwrap();
    let mut changed = snapshot.clone();
    for index in 1..=100 {
        changed = changed.with_rows(Arc::new(rows(index as f32 * 0.003, true, 2.5, 0))).unwrap();
    }
    let forward = snapshot.with_rows(Arc::new(rows(0.0, false, 2.5, 0))).unwrap();
    let channel = snapshot.with_rows(Arc::new(rows(0.0, true, 0.0, 0))).unwrap();
    let invalid = snapshot.with_rows(Arc::new(rows(0.0, true, 2.5, u32::MAX))).unwrap();
    let quality = Quality { size: [64, 36], ..Quality::named(Quality::FAST).unwrap() };
    let error = Renderer::new(&GPU, invalid.film(), &quality).err().expect("invalid clip is refused");
    assert_eq!(error.code, "perform.bad_clip");
    assert!(error.message.contains("rig") && error.message.contains("4294967295"));
    let tick = Tick(24_000);
    let mut evidence = BTreeMap::new();
    for (label, preset) in [("clay", Quality::CLAY), ("fast", Quality::FAST), ("final", Quality::FILM)] {
        let size = if output.is_some() { [960, 540] } else { [320, 180] };
        let quality = Quality { size, samples: 1, file: FileFormat::Png16Small, ..Quality::named(preset).unwrap() };
        let mut cache = rendom_render::Cache::new();
        let mut pose_pixels = BTreeMap::new();
        let mut baseline_ids = Vec::new();
        let mut baseline_rgb = Vec::new();
        for (case, snapshot) in [("walk-and-look", &snapshot), ("walk", &forward),
            ("rows-replaced", &changed), ("channel", &channel)] {
            let film = snapshot.film();
            let state = film.state_at(tick).unwrap();
            let mut renderer = Renderer::new_with_cache(&GPU, film, &quality, &mut cache).unwrap();
            let counters = renderer.cache_stats();
            if case != "walk-and-look" {
                assert_eq!(counters.meshes_loaded, 0, "{label} reads the mesh again");
                assert_eq!(counters.blas_built, 0, "{label} rebuilds a static BLAS");
            }
            let started = renderer.start(12).unwrap();
            let drawn = renderer.finish(started).unwrap();
            let ids = drawn.frame.layer("ids").unwrap().image().pixels().as_u32().unwrap();
            if case == "walk-and-look" {
                baseline_ids.extend_from_slice(ids);
                baseline_rgb = rgb_pixels(&drawn);
            } else if case == "channel" {
                assert_eq!(ids, baseline_ids, "{label} channel changed geometry");
                if label != "clay" {
                    assert_ne!(rgb_pixels(&drawn), baseline_rgb, "{label} ignored sun.strength");
                }
            } else {
                assert_ne!(ids, baseline_ids, "{label} has the same ID pixels for {case}");
            }
            let mut samples = BTreeMap::new();
            for name in ["box", "rig"] {
                let object = film.scene.object(name).unwrap();
                let pose = film.pose_at(object, tick).unwrap();
                let object_state = state.object(name).unwrap();
                assert_eq!(pose, object_state.pose);
                let place = object_state.space().unwrap().middle;
                let (screen, _) = state.camera.screen(place, size[0] as f32 / size[1] as f32).unwrap();
                let mut count = 0;
                let mut sum = 0;
                for (i, id) in ids.chunks_exact(2).enumerate() {
                    if id[0] == object.id().0 {
                        count += 1;
                        sum += i % size[0] as usize;
                    }
                }
                assert!(count > 0, "{label} has no pixels for {name}");
                let centre = (sum as f32 / count as f32 + 0.5) / size[0] as f32;
                let tolerance = if name == "box" { 0.012 } else { 0.035 };
                assert!((centre - screen[0]).abs() < tolerance, "{label} {name} has x={centre}, pose projects to {}", screen[0]);
                samples.insert(name, json!({"pose":place,"screen_x":screen[0],"ids_x":centre,"pixels":count}));
            }
            pose_pixels.insert(case, samples);
            if output.is_some() {
                let shown = rendom_render::for_file(&drawn, quality.file).unwrap();
                let image = shown.color().unwrap().image();
                rendom_output::write_png(&folder.join(format!("{label}-{case}.png")), image,
                    rendom_output::PngWriteOptions::default()).unwrap();
            }
            renderer.recycle(&GPU, &mut cache);
        }
        evidence.insert(label, pose_pixels);
    }
    if output.is_some() {
        std::fs::write(folder.join("numbers.json"), serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
    eprintln!("{}", serde_json::to_string(&evidence).unwrap());
    GPU.check().unwrap();
}
