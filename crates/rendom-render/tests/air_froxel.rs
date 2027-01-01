//! Focused GPU tests for unified volumetric froxel air (Slice 1):
//! 1. Frame rendered alone equals the same frame in a sequence / after a camera cut (bit-identical).
//! 2. No light leaks through a solid wall into thick froxel fog.
//! 3. Legacy `air.fog` scenes (`froxel=0`, no `Build::Volume`) run zero froxel passes.

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, PictureOut, Quality, Renderer};
use rendom_scene::Scene;
use serde_json::json;
use std::sync::LazyLock;

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: std::env::var_os("RENDOM_VALIDATION").is_some_and(|v| v != "0"),
        ..DeviceOptions::default()
    })
    .unwrap()
});

fn render_rgba8(scene_val: serde_json::Value, frames: &[u32]) -> (Vec<Vec<u8>>, Vec<String>) {
    let folder = tempfile::tempdir().unwrap();
    let scene = Scene::read("scene.json", &scene_val.to_string()).unwrap();
    let time = FilmTime::read(
        "time.json",
        &json!({"rate": [24, 1], "end": 48000 * 3, "strikes": {}}).to_string(),
    )
    .unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
        rows: None,
    };
    let quality = Quality {
        size: [320, 180],
        ..Quality::named(Quality::FAST).unwrap()
    };
    let mut renderer = Renderer::new(&GPU, film, &quality).unwrap();
    renderer.set_picture_out(PictureOut::Rgba8).unwrap();

    let mut out = Vec::with_capacity(frames.len());
    let mut last_passes = Vec::new();
    for &f in frames {
        let started = renderer.start(f).unwrap();
        let mut pixels = Vec::new();
        let report = renderer.finish_rgba8(started, &mut pixels).unwrap();
        last_passes = report.passes.iter().map(|p| p.name.clone()).collect();
        out.push(pixels);
    }
    GPU.check().unwrap();
    (out, last_passes)
}

#[test]
fn frame_alone_equals_sequence_after_camera_cut() {
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "froxel_cut_determinism",
        "frame": [16, 9],
        "seed": 42,
        "wind": {"speed": 1.5, "direction": 30.0, "turbulence": 0.4},
        "objects": [
            {"name": "ground", "class": "stage", "size": [30, 30, 0.2], "at": [0, 8, -0.1], "look": "stone", "build": {"kind": "plane"}},
            {"name": "pillar", "class": "wall", "size": [1.2, 1.2, 5.0], "at": [-1.5, 8.0, 2.5], "look": "stone", "build": {"kind": "solid"}},
            {"name": "mist", "class": "air", "size": [18, 22, 8], "at": [0, 8, 4], "look": "mist_look", "build": {"kind": "volume", "shape": "box"}}
        ],
        "looks": {
            "stone": {"kind": "material.plain", "values": {"colour": [0.22, 0.22, 0.24], "roughness": [0.7]}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.7, 0.3, 0.6], "colour": [1.0, 0.85, 0.65], "strength": [5.0]}},
            "lamp": {"kind": "light.small", "values": {"place": [1.5, 9.0, 2.0], "colour": [1.0, 0.5, 0.15], "strength": [18.0]}},
            "mist_look": {"kind": "air.volume", "values": {"dense": [0.12], "forward": [0.65], "detail": [0.6], "scale": [4.0]}},
            "finish": {"kind": "picture.finish", "values": {"bloom": [0.0], "grain": [0.0]}}
        },
        "shots": [
            {
                "name": "s1", "from": 0, "to": 1, "shutter": 0,
                "camera": [{"at": 0, "pos": [8.0, -4.0, 5.0], "target": [0.0, 8.0, 1.0], "vfov": 45}]
            },
            {
                "name": "s2", "from": 1, "to": 3, "shutter": 0,
                "camera": [{"at": 1, "pos": [0.0, -2.0, 1.8], "target": [0.0, 8.0, 2.0], "vfov": 40}]
            }
        ]
    });

    // Render frame 24 (immediately after the hard camera cut at t=1.0s) ALONE.
    let (alone, passes) = render_rgba8(scene.clone(), &[24]);
    assert!(
        passes.iter().any(|p| p == "froxel march"),
        "expected froxel passes to run, got {passes:?}"
    );
    // Render frames 0, 12 (shot 1, totally different camera), then 24 (after cut) in sequence.
    let (seq, _) = render_rgba8(scene, &[0, 12, 24]);
    assert_eq!(
        alone[0], seq[2],
        "frame 24 rendered alone differed from frame 24 rendered after a camera cut!"
    );
}

#[test]
fn no_light_leaks_through_solid_wall_in_thick_fog() {
    let make_scene = |hidden_lamp_strength: f32| {
        json!({
            "schema": "rendom.scene/1",
            "name": "no_wall_leak",
            "frame": [16, 9],
            "seed": 7,
            "objects": [
                {"name": "ground", "class": "stage", "size": [30, 30, 0.2], "at": [0, 8, -0.1], "look": "dark", "build": {"kind": "plane"}},
                // Tall thick solid stone wall completely blocking the camera view from the lamp behind it.
                {"name": "wall", "class": "wall", "size": [20.0, 1.0, 12.0], "at": [0.0, 6.0, 6.0], "look": "dark", "build": {"kind": "solid"}},
                {"name": "thick_fog", "class": "air", "size": [20.0, 20.0, 12.0], "at": [0.0, 6.0, 6.0], "look": "fog_look", "build": {"kind": "volume", "shape": "box"}}
            ],
            "looks": {
                "dark": {"kind": "material.plain", "values": {"colour": [0.08, 0.08, 0.08], "roughness": [0.9]}},
                "sky": {"kind": "light.sky", "values": {"low": [0.0, 0.0, 0.0], "high": [0.0, 0.0, 0.0], "fill": [0.0, 0.0, 0.0]}},
                // Blindingly bright lamp strictly BEHIND the solid wall (wall is at y=5.5..6.5, lamp at y=9.0).
                "behind_lamp": {"kind": "light.small", "values": {"place": [0.0, 9.0, 2.5], "colour": [0.2, 0.8, 1.0], "strength": [hidden_lamp_strength], "size": [0.1]}},
                "fog_look": {"kind": "air.volume", "values": {"dense": [0.25], "albedo": [1.0, 1.0, 1.0], "forward": [0.5], "ambient": [0.0]}},
                "finish": {"kind": "picture.finish", "values": {"bloom": [0.0], "grain": [0.0]}}
            },
            "shots": [{
                "name": "s1", "from": 0, "to": 1, "shutter": 0,
                "camera": [{"at": 0, "pos": [0.0, 0.0, 2.0], "target": [0.0, 6.0, 2.0], "vfov": 40}]
            }]
        })
    };

    let (off_px, _) = render_rgba8(make_scene(0.0), &[0]);
    let (on_px, _) = render_rgba8(make_scene(400.0), &[0]);
    let max_diff = off_px[0]
        .iter()
        .zip(&on_px[0])
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "bright lamp behind solid wall leaked into front fog (max channel diff = {max_diff})"
    );
}

#[test]
fn legacy_fog_scene_skips_froxel_passes() {
    let scene = json!({
        "schema": "rendom.scene/1",
        "name": "legacy_fog_only",
        "frame": [16, 9],
        "seed": 3,
        "objects": [
            {"name": "ground", "class": "stage", "size": [30, 30, 0.2], "at": [0, 8, -0.1], "look": "stone", "build": {"kind": "plane"}}
        ],
        "looks": {
            "stone": {"kind": "material.plain", "values": {"colour": [0.2, 0.2, 0.2]}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, 0.5, 0.7], "strength": [2.0]}},
            "fog": {"kind": "air.fog", "values": {"dense": [0.03], "height": [3.0], "shafts": [1.0]}},
            "finish": {"kind": "picture.finish", "values": {"grain": [0.0]}}
        },
        "shots": [{
            "name": "s1", "from": 0, "to": 1, "shutter": 0,
            "camera": [{"at": 0, "pos": [0.0, -4.0, 2.0], "target": [0.0, 8.0, 1.5], "vfov": 40}]
        }]
    });

    let (a, passes) = render_rgba8(scene.clone(), &[0]);
    let (b, _) = render_rgba8(scene, &[0]);
    assert!(
        !passes.iter().any(|p| p.contains("froxel")),
        "legacy air.fog scene unexpectedly ran froxel passes: {passes:?}"
    );
    assert_eq!(a[0], b[0], "legacy air.fog scene was not deterministic");
}
