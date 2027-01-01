//! GPU & CPU integration tests for the unified 3D Light Grid (`light_grid.slang`) and named baked zones:
//! - Thin-wall (0.12 m) Chebyshev occlusion (zero light leak across walls)
//! - Deterministic bit-identical frames (alone vs in sequence)
//! - Emissive-only room cured of 4-ray square blocks by 3D Light Grid
//! - Stale-zone detection (moving wall -> Stale; moving `live` lamp -> stays Fresh), graceful live fallback
//! - Auto-zone proposal with memory & bake-time estimates

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{
    Film, Quality, Renderer, ZoneState, check_light_zones, propose_light_zones,
};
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

#[test]
fn light_grid_thin_wall_no_leak_and_film_determinism() {
    let folder = tempfile::tempdir().unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality {
        size: [320, 180],
        ..Quality::named(Quality::FAST).unwrap()
    };

    // Two adjacent rooms separated by a thin 0.12 m wall at x = 0:
    // Left room x in [-3, -0.06] has a bright warm lamp + red wall.
    // Right room x in [+0.06, +3] is completely dark (no lamps).
    // One baked light zone spans BOTH rooms across the 0.12 m thin wall.
    let make_split = |cam_x: f32| {
        json!({
            "schema": "rendom.scene/1",
            "name": "thin_wall_test",
            "frame": [16, 9],
            "seed": 11,
            "looks": {
                "white": {"kind": "material.plain", "values": {"colour": [0.78, 0.78, 0.78], "roughness": 0.9}},
                "dark":  {"kind": "material.plain", "values": {"colour": [0.10, 0.10, 0.10], "roughness": 0.9}},
                "red":   {"kind": "material.plain", "values": {"colour": [0.88, 0.05, 0.03], "roughness": 0.9}},
                "lamp":  {"kind": "light.small", "light_mode": "mixed", "values": {"place": [-1.5, -0.4, 2.1], "colour": [1.0, 1.0, 1.0], "strength": 24.0, "size": 0.15}},
                "finish": {"kind": "picture.finish", "values": {"bounces": 2, "bloom": 0.0, "grain": 0.0}}
            },
            "objects": [
                {"name": "floor", "class": "stage", "at": [0.0, 0.0, -0.1], "size": [6.4, 5.4, 0.2], "look": "dark"},
                {"name": "ceil",  "class": "stage", "at": [0.0, 0.0, 3.1],  "size": [6.4, 5.4, 0.2], "look": "dark"},
                {"name": "back",  "class": "stage", "at": [0.0, 2.6, 1.5],  "size": [6.4, 0.2, 3.4], "look": "white"},
                {"name": "front", "class": "stage", "at": [0.0, -2.6, 1.5], "size": [6.4, 0.2, 3.4], "look": "dark"},
                {"name": "left",  "class": "stage", "at": [-3.1, 0.0, 1.5], "size": [0.2, 5.4, 3.4], "look": "red"},
                {"name": "right", "class": "stage", "at": [3.1, 0.0, 1.5],  "size": [0.2, 5.4, 3.4], "look": "white"},
                {"name": "divider", "class": "stage", "at": [0.0, 0.0, 1.5], "size": [0.12, 5.4, 3.4], "look": "dark"},
                {"name": "shade",   "class": "stage", "at": [-1.5, 0.2, 1.95], "size": [2.6, 0.08, 1.1], "look": "dark"}
            ],
            "light_zones": [{
                "name": "both_rooms",
                "min": [-2.95, -2.45, 0.05],
                "max": [2.95, 2.45, 2.95],
                "spacing": 0.45,
                "fade": 0.5,
                "bounces": 2,
                "rays": 192
            }],
            "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
                {"at": 0, "pos": [cam_x, -2.0, 0.9], "target": [cam_x, 2.4, 0.9], "vfov": 50}
            ]}]
        })
    };

    // 1. Before baking, status is Missing; bake on GPU -> Fresh.
    let scene_dark = Scene::read("scene.json", &make_split(1.5).to_string()).unwrap();
    let before = check_light_zones(&scene_dark, folder.path());
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].state, ZoneState::Missing);

    let film_dark = Film { scene: &scene_dark, time: &time, folder: folder.path(), rows: None };
    let mut r_dark = Renderer::new(&GPU, film_dark, &quality).unwrap();
    let baked = r_dark.bake_light_zones(0, None).unwrap();
    assert_eq!(baked[0].state, ZoneState::Fresh);
    assert!(baked[0].probes > 100);

    // 2. Dark right room behind the 0.12 m thin wall must receive ZERO leaked light.
    let s_dark = r_dark.start(0).unwrap();
    let d_dark = r_dark.finish(s_dark).unwrap();
    let px_dark = d_dark.picture.pixels().as_u8().unwrap();
    let mean_dark: f64 = px_dark.iter().map(|&b| f64::from(b)).sum::<f64>() / (px_dark.len() as f64 * 255.0);
    assert!(
        mean_dark < 0.008,
        "baked light leaked through 0.12 m thin wall into dark room: mean={mean_dark:.4}"
    );

    // 3. Lit left room reads the exact same `.rlight` cache from disk and renders bit-identically
    //    alone vs in a sequence of frames.
    let scene_lit = Scene::read("scene.json", &make_split(-1.5).to_string()).unwrap();
    assert_eq!(check_light_zones(&scene_lit, folder.path())[0].state, ZoneState::Fresh);
    let film_lit = Film { scene: &scene_lit, time: &time, folder: folder.path(), rows: None };
    let mut r_lit_a = Renderer::new(&GPU, film_lit, &quality).unwrap();
    let s0 = r_lit_a.start(0).unwrap();
    let f0_alone = r_lit_a.finish(s0).unwrap().picture.pixels().as_u8().unwrap().to_vec();

    // Render 3 frames in a row and compare frame 0 bit-for-bit.
    for _ in 0..2 {
        let s = r_lit_a.start(0).unwrap();
        let _ = r_lit_a.finish(s).unwrap();
    }
    let s_seq = r_lit_a.start(0).unwrap();
    let f0_seq = r_lit_a.finish(s_seq).unwrap().picture.pixels().as_u8().unwrap().to_vec();
    assert_eq!(f0_alone, f0_seq, "baked light grid frame must be bit-identical alone vs in sequence");

    // Verify warm red bounce reached the white back wall in the lit room.
    let (w, mut r_sum, mut b_sum, mut n) = (320usize, 0.0f64, 0.0f64, 0usize);
    for y in 60..120 {
        for x in 130..210 {
            let i = 3 * (y * w + x);
            r_sum += f64::from(f0_alone[i]) / 255.0;
            b_sum += f64::from(f0_alone[i + 2]) / 255.0;
            n += 1;
        }
    }
    let back_r = r_sum / n as f64;
    let back_b = b_sum / n as f64;
    assert!(
        back_r > 0.25 && back_r > back_b * 1.4,
        "lit room back wall should show warm red bounce: r={back_r:.3}, b={back_b:.3}"
    );
    GPU.check().unwrap();
}

#[test]
fn light_grid_emissive_room_smooth_and_staleness_lifecycle() {
    let folder = tempfile::tempdir().unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality {
        size: [320, 180],
        ..Quality::named(Quality::FAST).unwrap()
    };

    let mut room = json!({
        "schema": "rendom.scene/1",
        "name": "emissive_grid_room",
        "frame": [16, 9],
        "seed": 7,
        "looks": {
            "white": {"kind": "material.plain", "values": {"colour": [0.75, 0.74, 0.72], "roughness": 0.9}},
            "panel": {"kind": "material.plain", "values": {"colour": [0.0, 0.0, 0.0], "glow": [12.0, 5.0, 1.5], "roughness": 0.9}},
            "rover": {"kind": "light.small", "light_mode": "live", "values": {"place": [0.5, 0.0, 1.5], "colour": [0.2, 0.4, 1.0], "strength": 0.0, "size": 0.1}},
            "finish": {"kind": "picture.finish", "values": {"bounces": 2, "bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "floor", "class": "stage", "at": [0, 0, -0.1], "size": [6.4, 6.4, 0.2], "look": "white"},
            {"name": "ceil",  "class": "stage", "at": [0, 0, 3.1],  "size": [6.4, 6.4, 0.2], "look": "white"},
            {"name": "back",  "class": "stage", "at": [0, 3.1, 1.5],"size": [6.4, 0.2, 3.4],"look": "white"},
            {"name": "left",  "class": "stage", "at": [-3.1, 0, 1.5],"size": [0.2, 6.4, 3.4],"look": "white"},
            {"name": "right", "class": "stage", "at": [3.1, 0, 1.5], "size": [0.2, 6.4, 3.4],"look": "white"},
            {"name": "front", "class": "stage", "at": [0, -3.1, 1.5],"size": [6.4, 0.2, 3.4],"look": "white"},
            {"name": "light_panel", "class": "free", "at": [-2.92, 0.5, 1.6], "size": [0.1, 1.6, 1.2], "look": "panel"}
        ],
        "light_zones": [{
            "name": "hall",
            "min": [-2.95, -2.95, 0.05],
            "max": [2.95, 2.95, 2.95],
            "spacing": 0.5,
            "fade": 0.6,
            "bounces": 2,
            "rays": 128
        }],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -2.5, 1.4], "target": [0.0, 2.5, 1.3], "vfov": 50}
        ]}]
    });

    // 1. Auto-zone proposal returns sensible bounds, VRAM and bake estimate.
    let scene = Scene::read("scene.json", &room.to_string()).unwrap();
    let proposed = propose_light_zones(&scene);
    assert_eq!(proposed.len(), 1);
    assert!(proposed[0].probes > 100 && proposed[0].vram_bytes > 0 && proposed[0].est_bake_s > 0.0);

    // 2. Bake hall zone and render: smooth warm bounce on back wall with no blocky 9x9 square jumps!
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let mut r = Renderer::new(&GPU, film, &quality).unwrap();
    let st = r.bake_light_zones(0, Some("hall")).unwrap();
    assert_eq!(st[0].state, ZoneState::Fresh);
    let s = r.start(0).unwrap();
    let d = r.finish(s).unwrap();
    let px = d.picture.pixels().as_u8().unwrap();
    let w = 320usize;
    let (mut r_sum, mut b_sum, mut n, mut max_step) = (0.0f64, 0.0f64, 0usize, 0i32);
    for y in 65..115 {
        for x in 140..240 {
            let i = 3 * (y * w + x);
            let i_right = 3 * (y * w + x + 1);
            r_sum += f64::from(px[i]) / 255.0;
            b_sum += f64::from(px[i + 2]) / 255.0;
            max_step = max_step.max((i32::from(px[i]) - i32::from(px[i_right])).abs());
            n += 1;
        }
    }
    let back_r = r_sum / n as f64;
    let back_b = b_sum / n as f64;
    assert!(
        back_r > 0.18 && back_r > back_b * 1.4,
        "emissive room back wall must receive warm bounce from baked grid: r={back_r:.3}, b={back_b:.3}"
    );
    assert!(
        max_step <= 8,
        "baked emissive room back wall must be smooth (no 4-ray square blocks): max adjacent step={max_step}/255"
    );

    // Wall immediately beside the glowing panel (left wall x in 18..42, y in 65..115) must NOT
    // have a dark AO halo around the emitter: it must stay bright beside the glowing panel.
    let (mut halo_r, mut halo_n) = (0.0f64, 0usize);
    for y in 65..115 {
        for x in 20..42 {
            let i = 3 * (y * w + x);
            halo_r += f64::from(px[i]) / 255.0;
            halo_n += 1;
        }
    }
    let beside_r = halo_r / halo_n as f64;
    assert!(
        beside_r >= back_r * 0.75,
        "left wall beside glowing panel must not darken into a contact halo: beside_r={beside_r:.3}, back_r={back_r:.3}"
    );

    // 3. Moving a `live` lamp does NOT invalidate the baked zone!
    room["looks"]["rover"]["values"]["place"] = json!([-0.5, 0.2, 1.8]);
    let scene_live_moved = Scene::read("scene.json", &room.to_string()).unwrap();
    assert_eq!(
        check_light_zones(&scene_live_moved, folder.path())[0].state,
        ZoneState::Fresh,
        "moving a live lamp must not stale baked zones"
    );

    // 4. Moving a static object marks the zone Stale (never blocks render; falls back cleanly).
    room["objects"][6]["at"] = json!([-2.92, -0.5, 1.6]);
    let scene_stale = Scene::read("scene.json", &room.to_string()).unwrap();
    assert_eq!(
        check_light_zones(&scene_stale, folder.path())[0].state,
        ZoneState::Stale,
        "moving a static glowing panel must mark the baked zone stale"
    );
    let film_stale = Film { scene: &scene_stale, time: &time, folder: folder.path(), rows: None };
    let mut r_stale = Renderer::new(&GPU, film_stale, &quality).unwrap();
    let ss = r_stale.start(0).unwrap();
    let _ = r_stale.finish(ss).unwrap();
    GPU.check().unwrap();
}

#[test]
fn froxel_narrow_spot_beam_is_smooth_and_deterministic() {
    let folder = tempfile::tempdir().unwrap();
    let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
    let quality = Quality {
        size: [320, 180],
        ..Quality::named(Quality::FAST).unwrap()
    };

    // Narrow 15-degree spotlight shining right (+X) across froxel: 1 dusk fog, with a
    // vertical wall at x = +12 blocking the right half of the beam.
    let spec = json!({
        "schema": "rendom.scene/1",
        "name": "narrow_spot_froxel",
        "frame": [16, 9],
        "seed": 5,
        "looks": {
            "dark": {"kind": "material.plain", "values": {"colour": [0.02, 0.02, 0.03], "roughness": 0.9}},
            "fog":  {"kind": "air.fog", "values": {"colour": [0.02, 0.03, 0.06], "dense": 0.03, "haze": 0.008, "height": 20.0, "floor": 0.0, "forward": 0.65, "froxel": 1}},
            "beam": {"kind": "light.spot", "values": {"place": [-8.0, 20.0, 6.0], "target": [18.0, 20.0, 6.0], "strength": 30.0, "colour": [1.0, 0.85, 0.45], "angle": 15.0, "beam": 65.0, "edge": 0.45}},
            "finish": {"kind": "picture.finish", "values": {"bloom": 0.0, "grain": 0.0}}
        },
        "objects": [
            {"name": "ground",  "class": "stage", "at": [0.0, 20.0, -0.5], "size": [100.0, 100.0, 1.0], "look": "dark"},
            {"name": "blocker", "class": "stage", "at": [6.0, 20.0, 6.0],  "size": [0.5, 16.0, 14.0], "look": "dark"}
        ],
        "shots": [{"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
            {"at": 0, "pos": [0.0, -8.0, 6.0], "target": [0.0, 20.0, 6.0], "vfov": 42}
        ]}]
    });

    let scene = Scene::read("scene.json", &spec.to_string()).unwrap();
    let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
    let mut r = Renderer::new(&GPU, film, &quality).unwrap();
    let s0 = r.start(0).unwrap();
    let px0 = r.finish(s0).unwrap().picture.pixels().as_u8().unwrap().to_vec();
    let s1 = r.start(0).unwrap();
    let px1 = r.finish(s1).unwrap().picture.pixels().as_u8().unwrap().to_vec();
    assert_eq!(px0, px1, "narrow froxel spot beam must be bit-identical across frames");

    // Sample horizontal profile along beam centerline (y = 90) across the lit span x in [105..195]
    // (strictly between the spotlight apex at x ~ 93 and the blocker wall at x ~ 210):
    // a smooth cone has every pixel lit with small adjacent steps (no string of bright beads).
    let (w, y) = (320usize, 90usize);
    let mut min_r = 1.0f64;
    let mut max_r = 0.0f64;
    let mut max_adj = 0.0f64;
    let mut prev = f64::from(px0[3 * (y * w + 105)]) / 255.0;
    for x in 105..195 {
        let rv = f64::from(px0[3 * (y * w + x)]) / 255.0;
        min_r = min_r.min(rv);
        max_r = max_r.max(rv);
        max_adj = max_adj.max((rv - prev).abs());
        prev = rv;
    }
    assert!(
        min_r > 0.15 && max_adj < 0.08,
        "narrow spot beam must be continuous without dark bead gaps: min_r={min_r:.3}, max_r={max_r:.3}, max_adj={max_adj:.3}"
    );

    // Behind the blocker wall (x in [245..290], y = 90) the beam must be shadowed cleanly.
    let mut behind_sum = 0.0f64;
    for x in 245..290 {
        behind_sum += f64::from(px0[3 * (y * w + x)]) / 255.0;
    }
    let behind_r = behind_sum / 45.0;
    assert!(
        behind_r < min_r * 0.4,
        "beam must be shadowed behind blocker wall: behind_r={behind_r:.3}, lit_min_r={min_r:.3}"
    );
    GPU.check().unwrap();
}
