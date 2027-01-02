use rendom_core::{Camera, FilmTime, FrameRate, Name, Strikes, Tick};
use rendom_scene::{Scene, Snapshot};
use rendom_sound::Sample;
use rendom_sound::film::{Clip, Mix, RATE, Read};
use rendom_sound::place::{Placement, Settings, distance_gain, equal_power};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;

fn tone(frames: usize, hz: f32, volume: f32) -> Arc<[Sample]> {
    (0..frames)
        .map(|i| [(i as f32 * hz * std::f32::consts::TAU / RATE as f32).sin() * volume; 2])
        .collect()
}

fn dc(frames: usize, value: f32) -> Arc<[Sample]> {
    vec![[value; 2]; frames].into()
}

fn read_all(mix: &Mix, from: usize, count: usize) -> Vec<Sample> {
    let mut out = vec![[0.0; 2]; count];
    assert_eq!(mix.read(from as i64, &mut out), Ok(Read::Samples(count)));
    out
}

fn rms_window(samples: &[Sample]) -> [f32; 2] {
    let n = samples.len() as f32;
    let sum_l: f32 = samples.iter().map(|s| s[0] * s[0]).sum();
    let sum_r: f32 = samples.iter().map(|s| s[1] * s[1]).sum();
    [(sum_l / n).sqrt(), (sum_r / n).sqrt()]
}

fn build_snapshot(scene_json: serde_json::Value, end_seconds: f64) -> Snapshot {
    let scene = Scene::read("scene.json", &scene_json.to_string()).unwrap();
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick::from_seconds(end_seconds),
        strikes: Strikes::default(),
    };
    Snapshot::unperformed(scene, time, Path::new("."), 1).unwrap()
}

fn base_scene(end_seconds: f64) -> serde_json::Value {
    json!({
        "schema": "rendom.scene/1",
        "name": "place_test",
        "frame": [320, 180],
        "seed": 1,
        "looks": {
            "stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}
        },
        "objects": [
            {"name": "lamp", "class": "block", "size": [0.4, 0.4, 0.4], "at": [0.0, 2.0, 1.6], "look": "stone"}
        ],
        "shots": [{
            "name": "main",
            "from": 0.0,
            "to": end_seconds,
            "camera": [{
                "at": 0.0,
                "pos": [0.0, 0.0, 1.6],
                "target": [0.0, 1.0, 1.6],
                "vfov": 50.0
            }]
        }]
    })
}

#[test]
fn tone_circles_ear_with_smooth_equal_power_curve() {
    // Source circles the camera at radius 2 m over 4 seconds (32 keys around the circle).
    let end = 4.0;
    let radius = 2.0_f32;
    let mut keys = Vec::new();
    for step in 0..=32 {
        let t = end * step as f64 / 32.0;
        let angle = std::f64::consts::TAU * step as f64 / 32.0;
        let x = (radius as f64 * angle.sin()) as f32;
        let y = (radius as f64 * angle.cos()) as f32;
        keys.push(json!({"at": t, "pos": [x, y, 1.6], "ease": "line"}));
    }
    let mut raw = base_scene(end);
    raw["objects"][0]["keys"] = json!(keys);
    let snapshot = build_snapshot(raw, end);

    let end_ticks = (end as usize) * RATE;
    let mut clip = Clip::new(tone(end_ticks, 440.0, 0.4), 0, "world");
    clip.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0));
    let mix = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![clip],
        vec![],
        Some(snapshot.clone()),
        Settings::default(),
    )
    .unwrap();

    let samples = read_all(&mix, 0, end_ticks);
    let expected_dist_gain = distance_gain(radius, 1.0, 20.0);
    let expected_rms = 0.4 / std::f32::consts::SQRT_2 * expected_dist_gain;

    // Sample RMS at 100 ms windows across the full 4-second circle.
    let mut max_power_err = 0.0_f32;
    let mut left_peak = 0.0_f32;
    let mut right_peak = 0.0_f32;
    for chunk_idx in 0..40 {
        let start = chunk_idx * (RATE / 10);
        let [rms_l, rms_r] = rms_window(&samples[start..start + RATE / 10]);
        let total = (rms_l * rms_l + rms_r * rms_r).sqrt();
        let err = (total - expected_rms).abs() / expected_rms;
        max_power_err = max_power_err.max(err);
        left_peak = left_peak.max(rms_l);
        right_peak = right_peak.max(rms_r);
    }
    assert!(
        max_power_err < 0.03,
        "equal-power circle drifted by {:.2}%",
        max_power_err * 100.0
    );
    assert!(left_peak > expected_rms * 0.95 && right_peak > expected_rms * 0.95);

    // Check cardinal directions: t=0.05s (front), t=1.0s (right), t=2.0s (back), t=3.0s (left).
    let at_sec = |sec: f64| {
        let mid = (sec * RATE as f64) as usize;
        rms_window(&samples[mid - 480..mid + 480])
    };
    let [fl, fr] = at_sec(0.05);
    assert!((fl - fr).abs() < 0.02, "front should be centred: [{fl}, {fr}]");
    let [rl, rr] = at_sec(1.0);
    assert!(rr > expected_rms * 0.95 && rl < 0.02, "right should pan right: [{rl}, {rr}]");
    let [bl, br] = at_sec(2.0);
    assert!((bl - br).abs() < 0.02, "back should be centred: [{bl}, {br}]");
    let [ll, lr] = at_sec(3.0);
    assert!(ll > expected_rms * 0.95 && lr < 0.02, "left should pan left: [{ll}, {lr}]");

    // Verify zero clicks on the DC envelope of the exact same motion.
    let mut env_clip = Clip::new(dc(end_ticks, 0.5), 0, "world");
    env_clip.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0));
    let env_mix = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![env_clip],
        vec![],
        Some(snapshot),
        Settings::default(),
    )
    .unwrap();
    let env = read_all(&env_mix, 0, end_ticks);
    let max_step = env
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(max_step < 1.0e-4, "envelope jumped by {max_step} in one sample");
}

#[test]
fn hard_cut_near_to_far_and_left_to_right_settles_within_20ms_without_click() {
    // Cut at 0.99 s (47_520 ticks) so the 20 ms ramp crosses the 1-second block boundary!
    let cut_sec = 0.99;
    let cut_tick = (cut_sec * RATE as f64).round() as usize;
    let end = 2.0;
    let end_ticks = 2 * RATE;
    let mut raw = base_scene(end);
    raw["objects"][0]["at"] = json!([-1.0, 0.0, 1.6]);
    raw["shots"] = json!([
        {
            "name": "near_shot",
            "from": 0.0,
            "to": cut_sec,
            "camera": [{"at": 0.0, "pos": [0.0, 0.0, 1.6], "target": [0.0, 1.0, 1.6], "vfov": 50.0}]
        },
        {
            "name": "far_shot",
            "from": cut_sec,
            "to": end,
            "camera": [{"at": cut_sec, "pos": [-11.0, 0.0, 1.6], "target": [-11.0, 1.0, 1.6], "vfov": 50.0}]
        }
    ]);
    let snapshot = build_snapshot(raw, end);

    let mut clip = Clip::new(dc(end_ticks, 0.5), 0, "world");
    clip.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0));
    let mix = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![clip],
        vec![],
        Some(snapshot),
        Settings::default(),
    )
    .unwrap();

    let samples = read_all(&mix, 0, end_ticks);
    // Before cut: distance 1 m (gain=1.0), hard left ([1, 0]) -> [0.5, 0.0].
    let before = samples[cut_tick - 1];
    assert!((before[0] - 0.5).abs() < 1e-5 && before[1].abs() < 1e-5, "{before:?}");

    // Right across the cut: zero click!
    let at_cut = samples[cut_tick];
    assert!(
        (at_cut[0] - before[0]).abs() < 1e-5 && (at_cut[1] - before[1]).abs() < 1e-5,
        "cut jumped: {before:?} -> {at_cut:?}"
    );

    // Throughout the whole 20 ms ramp, single-sample step stays tiny (no click).
    let ramp = (Settings::default().cut_smooth_ms * RATE as f32 / 1000.0).round() as usize;
    let max_step = samples[cut_tick - 10..cut_tick + ramp + 10]
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(max_step < 0.0015, "hard cut clicked with step {max_step}");

    // At cut + 20 ms: settled to far_shot (distance 10 m, hard right -> [0, 0.5 * g(10)]).
    let expected_far = 0.5 * distance_gain(10.0, 1.0, 20.0);
    let after = samples[cut_tick + ramp];
    assert!(
        after[0].abs() < 1e-5 && (after[1] - expected_far).abs() < 1e-5,
        "did not settle by 20 ms: {after:?} vs [0, {expected_far}]"
    );
}

#[test]
fn placed_blocks_in_any_order_equal_the_whole_to_the_byte() {
    let end = 4.0;
    let end_ticks = 4 * RATE;
    let mut raw = base_scene(end);
    // Moving source + shot cut straddling block 1/2 boundary + voice ducking.
    raw["objects"][0]["keys"] = json!([
        {"at": 0.0, "pos": [-4.0, 2.0, 1.6], "ease": "line"},
        {"at": 4.0, "pos": [4.0, 2.0, 1.6], "ease": "line"}
    ]);
    raw["shots"] = json!([
        {
            "name": "s1",
            "from": 0.0,
            "to": 1.99,
            "camera": [{"at": 0.0, "pos": [0.0, 0.0, 1.6], "target": [0.0, 1.0, 1.6], "vfov": 50.0}]
        },
        {
            "name": "s2",
            "from": 1.99,
            "to": 4.0,
            "camera": [{"at": 1.99, "pos": [0.0, -3.0, 1.6], "target": [0.0, 1.0, 1.6], "vfov": 50.0}]
        }
    ]);
    let snapshot = build_snapshot(raw, end);

    let make = || {
        let mut hum = Clip::new(tone(end_ticks, 220.0, 0.35), 0, "music");
        hum.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 15.0));
        let voice = Clip::new(tone(RATE / 2, 500.0, 0.4), (RATE * 2 - 4000) as i64, "voice");
        Mix::prepare_in(
            Some(end_ticks as i64),
            vec![hum, voice],
            vec![],
            Some(snapshot.clone()),
            Settings::default(),
        )
        .unwrap()
    };

    let sequential = make();
    let whole: Vec<[u32; 2]> = read_all(&sequential, 0, end_ticks)
        .into_iter()
        .map(|s| s.map(f32::to_bits))
        .collect();

    // Read blocks in scrambled order [3, 1, 0, 2] with a tight cache limit that forces evictions.
    let scrambled = make().with_cache_limit(RATE * 8 * 2);
    for block in [3usize, 1, 0, 2] {
        let start = block * RATE;
        let part: Vec<[u32; 2]> = read_all(&scrambled, start, RATE)
            .into_iter()
            .map(|s| s.map(f32::to_bits))
            .collect();
        assert_eq!(part, whole[start..start + RATE], "mismatch in block {block}");
    }

    // Also test a non-16-aligned cut tick (47_525) where lookahead and block boundaries
    // fall inside a substep near a 10 ms knot.
    let mut unaligned = base_scene(end);
    unaligned["objects"][0]["keys"] = json!([
        {"at": 0.0, "pos": [-4.0, 2.0, 1.6], "ease": "line"},
        {"at": 4.0, "pos": [4.0, 2.0, 1.6], "ease": "line"}
    ]);
    let cut_sec = 47_525.0 / RATE as f64;
    unaligned["shots"] = json!([
        {
            "name": "s1",
            "from": 0.0,
            "to": cut_sec,
            "camera": [{"at": 0.0, "pos": [0.0, 0.0, 1.6], "target": [0.0, 1.0, 1.6], "vfov": 50.0}]
        },
        {
            "name": "s2",
            "from": cut_sec,
            "to": end,
            "camera": [{"at": cut_sec, "pos": [0.0, -3.0, 1.6], "target": [0.0, 1.0, 1.6], "vfov": 50.0}]
        }
    ]);
    let snap2 = build_snapshot(unaligned, end);
    let make2 = || {
        let mut hum = Clip::new(tone(end_ticks, 220.0, 0.35), 0, "world");
        hum.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 15.0));
        Mix::prepare_in(
            Some(end_ticks as i64),
            vec![hum],
            vec![],
            Some(snap2.clone()),
            Settings::default(),
        )
        .unwrap()
    };
    let seq2: Vec<[u32; 2]> = read_all(&make2(), 0, end_ticks)
        .into_iter()
        .map(|s| s.map(f32::to_bits))
        .collect();
    let rev2 = make2().with_cache_limit(RATE * 8 * 2);
    for block in (0..4usize).rev() {
        let start = block * RATE;
        let part: Vec<[u32; 2]> = read_all(&rev2, start, RATE)
            .into_iter()
            .map(|s| s.map(f32::to_bits))
            .collect();
        assert_eq!(part, seq2[start..start + RATE], "unaligned mismatch in block {block}");
    }
}

#[test]
fn unplaced_film_keeps_exact_samples_and_ignores_snapshot() {
    let end_ticks = 2 * RATE;
    let clip = Clip::new(tone(end_ticks, 330.0, 0.25), 100, "effects");
    let baseline = Mix::prepare(Some(end_ticks as i64), vec![clip.clone()], vec![]).unwrap();
    let snapshot = build_snapshot(base_scene(2.0), 2.0);
    let with_snap = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![clip],
        vec![],
        Some(snapshot),
        Settings::default(),
    )
    .unwrap();

    let a: Vec<[u32; 2]> = read_all(&baseline, 0, end_ticks)
        .into_iter()
        .map(|s| s.map(f32::to_bits))
        .collect();
    let b: Vec<[u32; 2]> = read_all(&with_snap, 0, end_ticks)
        .into_iter()
        .map(|s| s.map(f32::to_bits))
        .collect();
    assert_eq!(a, b);
}

#[test]
fn equal_power_pan_direction_matches_camera_axes() {
    let cam = Camera {
        pos: [0.0, 0.0, 1.6],
        target: [0.0, 1.0, 1.6],
        vfov: 50.0,
        focus: 1.0,
        aperture: 0.0,
        shift: [0.0; 2],
    };
    let (d, p) = rendom_sound::place::direction_pan(&cam, [3.0, 0.0, 1.6]);
    assert!((d - 3.0).abs() < 1e-6 && (p - 1.0).abs() < 1e-6);
    assert!((equal_power(p)[1] - 1.0).abs() < 1e-6);
    let (_, p_left) = rendom_sound::place::direction_pan(&cam, [-3.0, 0.0, 1.6]);
    assert!((p_left + 1.0).abs() < 1e-6);
    assert!((equal_power(p_left)[0] - 1.0).abs() < 1e-6);
}
