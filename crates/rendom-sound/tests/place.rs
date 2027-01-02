use rendom_core::{Camera, FilmTime, FrameRate, Name, Strikes, Tick};
use rendom_scene::{Draft, Scene, SceneId, Snapshot};
use rendom_sound::film::{Clip, Mix, RATE, Read};
use rendom_sound::place::{
    FilePicker, Placement, Settings, WorldShare, direction_pan, distance_gain, equal_power,
};
use rendom_sound::room::RoomSpec;
use rendom_sound::{Block, BlockSource, Sample};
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
        None,
        vec![],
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
        None,
        vec![],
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
        None,
        vec![],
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
            None,
            vec![],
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
            None,
            vec![],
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
        None,
        vec![],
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
    let (_, p_left) = direction_pan(&cam, [-3.0, 0.0, 1.6]);
    assert!((p_left + 1.0).abs() < 1e-6);
    assert!((equal_power(p_left)[0] - 1.0).abs() < 1e-6);
}

fn perform_walk(start_sec: f64, to_x: f64) -> Snapshot {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/desert");
    let file = folder.join("traveller_far.glb");
    let bytes = std::fs::read(&file).expect("traveller_far.glb fixture");
    let digest = rendom_core::Digest::of(&bytes);
    let end_sec = 9.0;
    let raw = json!({
        "schema": "rendom.scene/1",
        "name": "walk_steps",
        "frame": [320, 180],
        "seed": 7,
        "looks": {
            "stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}
        },
        "objects": [
            {
                "name": "hero",
                "class": "person",
                "at": [-1.2, 2.0, 0.9835],
                "yaw": 90.0,
                "size": [1.026, 0.806, 1.967],
                "look": "stone",
                "build": {"kind": "mesh", "file": "traveller_far.glb", "digest": digest}
            },
            {
                "name": "floor",
                "class": "stage",
                "at": [0.0, 2.0, -0.1],
                "size": [12.0, 8.0, 0.2],
                "look": "stone",
                "build": {"kind": "solid"}
            }
        ],
        "acts": [{
            "name": "crosses",
            "who": "hero",
            "do": "walk_to",
            "from": start_sec,
            "to": [to_x, 2.0, 0.9835]
        }],
        "shots": [{
            "name": "main",
            "from": 0.0,
            "to": end_sec,
            "camera": [{
                "at": 0.0,
                "pos": [0.0, -1.5, 1.5],
                "target": [0.0, 2.0, 1.0],
                "vfov": 50.0
            }]
        }]
    });
    let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick::from_seconds(end_sec),
        strikes: Strikes::default(),
    };
    let draft = Draft::new(SceneId::of(1, &scene, &time), scene, time, &folder).unwrap();
    let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
    rendom_act::perform(draft, &solid).unwrap()
}

fn step_clips_for(
    snapshot: &Snapshot,
    files: &[Arc<[Sample]>],
    near: f32,
    far: f32,
) -> (Vec<Clip>, Vec<usize>, Vec<rendom_scene::Event>) {
    let events = snapshot.events("hero.step").unwrap();
    let mut picker = FilePicker::new(
        snapshot.film().scene.seed,
        Name::new("steps").unwrap().object_id().0,
        files.len(),
    );
    let mut choices = Vec::with_capacity(events.len());
    let mut clips = Vec::with_capacity(events.len());
    for event in &events {
        let choice = picker.next_index();
        choices.push(choice);
        let mut clip = Clip::new(Arc::clone(&files[choice]), event.tick.0, "world");
        clip.strength = event.strength;
        clip.place = Some(Placement::point(event.place, near, far));
        clips.push(clip);
    }
    (clips, choices, events)
}

#[test]
fn footsteps_land_within_one_tick_at_foot_place_with_no_consecutive_repeats() {
    let snapshot = perform_walk(0.2, 1.2);
    let end = snapshot.film().time.end.0 as usize;
    // Three distinct short impulses (tag amplitudes 0.3, 0.4, 0.5) so onsets and files are crisp.
    let files: Vec<Arc<[Sample]>> = [0.30_f32, 0.40, 0.50]
        .into_iter()
        .map(|amp| {
            let mut buf = vec![[0.0; 2]; 128];
            for (i, sample) in buf.iter_mut().enumerate() {
                let env = (1.0 - i as f32 / 128.0).powi(2);
                *sample = [amp * env; 2];
            }
            buf.into()
        })
        .collect();

    let (clips, choices, events) = step_clips_for(&snapshot, &files, 1.0, 20.0);
    assert!(events.len() >= 4, "expected >= 4 footfalls, got {}", events.len());
    // Never the same file twice in a row.
    assert!(
        choices.windows(2).all(|pair| pair[0] != pair[1]),
        "repeated consecutive file in {choices:?}"
    );

    let mix_a = Mix::prepare_in(
        Some(end as i64),
        clips.clone(),
        vec![],
        Some(snapshot.clone()),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();
    let mix_b = Mix::prepare_in(
        Some(end as i64),
        clips,
        vec![],
        Some(snapshot.clone()),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();
    let samples_a = read_all(&mix_a, 0, end);
    let samples_b = read_all(&mix_b, 0, end);
    // Two runs are equal to the byte.
    assert_eq!(
        samples_a.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>(),
        samples_b.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>()
    );

    let camera = snapshot.film().state_at(Tick(0)).unwrap().camera;
    let mut saw_left_step = false;
    let mut saw_right_step = false;
    for (idx, event) in events.iter().enumerate() {
        let t = event.tick.0 as usize;
        // Sample right before the event must be silent (events are > 128 samples apart).
        assert_eq!(samples_a[t - 1], [0.0, 0.0], "early energy before step {idx}");
        // Onset peak lies at exact event tick (within 1 tick).
        let onset = samples_a[t];
        let (dist, pan) = direction_pan(&camera, event.place);
        let [gl, gr] = equal_power(pan);
        let amp = [0.30_f32, 0.40, 0.50][choices[idx]];
        let expected_scale = amp * event.strength * distance_gain(dist, 1.0, 20.0);
        let expected = [expected_scale * gl, expected_scale * gr];
        assert!(
            (onset[0] - expected[0]).abs() < 1e-4 && (onset[1] - expected[1]).abs() < 1e-4,
            "step {idx} at tick {t} place {:?}: got {onset:?}, expected {expected:?}",
            event.place
        );
        if event.place[0] < -0.5 {
            assert!(onset[0] > onset[1], "left-side footstep must lean left: {onset:?}");
            saw_left_step = true;
        }
        if event.place[0] > 0.5 {
            assert!(onset[1] > onset[0], "right-side footstep must lean right: {onset:?}");
            saw_right_step = true;
        }
    }
    assert!(saw_left_step && saw_right_step, "walk should cross from left to right");
}

#[test]
fn editing_the_walk_moves_all_steps_and_strength_scales_loudness() {
    let before = perform_walk(0.1, 1.2);
    let after = perform_walk(0.8, 1.2);
    let end = before.film().time.end.0 as usize;
    let pulse: Arc<[Sample]> = vec![[0.4; 2]; 64].into();

    let (clips_before, _, events_before) =
        step_clips_for(&before, std::slice::from_ref(&pulse), 1.0, 20.0);
    let (clips_after, _, events_after) =
        step_clips_for(&after, std::slice::from_ref(&pulse), 1.0, 20.0);
    assert_eq!(events_before.len(), events_after.len());
    for (a, b) in events_before.iter().zip(&events_after) {
        assert!(b.tick.0 - a.tick.0 > RATE as i64 / 2, "step did not shift with walk edit");
    }

    let mix_after = Mix::prepare_in(
        Some(end as i64),
        clips_after,
        vec![],
        Some(after.clone()),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();
    let samples = read_all(&mix_after, 0, end);
    // Old step ticks (before new walk starts) are now silent, and every new step tick fires cleanly.
    assert_eq!(samples[events_before[0].tick.0 as usize], [0.0, 0.0]);
    for event in &events_after {
        let s = samples[event.tick.0 as usize];
        assert!(s[0].abs() + s[1].abs() > 0.01, "missing step at new tick {:?}", event.tick);
    }
    let _ = clips_before;

    // Strength scales loudness directly at the exact same place.
    let snap = build_snapshot(base_scene(1.0), 1.0);
    let mut soft = Clip::new(dc(64, 0.5), 1000, "world");
    soft.strength = 0.25;
    soft.place = Some(Placement::point([0.0, 1.0, 1.6], 1.0, 20.0));
    let mut loud = Clip::new(dc(64, 0.5), 5000, "world");
    loud.strength = 0.75;
    loud.place = Some(Placement::point([0.0, 1.0, 1.6], 1.0, 20.0));
    let strength_mix = Mix::prepare_in(
        Some(RATE as i64),
        vec![soft, loud],
        vec![],
        Some(snap),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();
    let s = read_all(&strength_mix, 0, 6000);
    let ratio = s[5000][0] / s[1000][0];
    assert!((ratio - 3.0).abs() < 1e-5, "expected 3x amplitude for 3x strength, got {ratio}");
}

#[test]
fn silent_speaker_receives_the_exact_samples_of_the_placed_mix() {
    let snapshot = perform_walk(0.2, 1.2);
    let end = RATE * 2;
    let pulse: Arc<[Sample]> = tone(400, 300.0, 0.3);
    let (clips, _, events) = step_clips_for(&snapshot, &[pulse], 1.0, 20.0);
    let mix = Mix::prepare_in(
        Some(end as i64),
        clips,
        vec![],
        Some(snapshot),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();

    let expected = read_all(&mix, 0, end);
    // Pull the entire mix via BlockSource (the exact path play/sound.rs feeds the speaker).
    let mut pulled = Vec::with_capacity(end);
    let mut buf = [[0.0; 2]; 2048];
    let mut cursor = 0_i64;
    while (cursor as usize) < end {
        let take = mix.block(
            &mut buf,
            Block {
                from: cursor,
                end: end as i64,
                tail: 0,
                scrub: None,
                looping: None,
            },
        );
        assert!(take > 0);
        pulled.extend_from_slice(&buf[..take]);
        cursor += take as i64;
    }
    assert_eq!(
        pulled.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>(),
        expected.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>()
    );

    // Feed a 4096-sample window covering the first footstep into Speaker::silent().
    let step_tick = events[0].tick.0.saturating_sub(512).max(0) as usize;
    let window = &pulled[step_tick..(step_tick + 4096).min(end)];
    let mut speaker = rendom_speaker::Speaker::silent();
    let generation = speaker.begin(Tick(step_tick as i64), 1.0);
    assert_eq!(speaker.feed(generation, window), window.len());
    assert_eq!(speaker.heard().generation, generation);
    assert_eq!(speaker.heard().gaps, 0);
}

/// Write a real triangulated glTF wall (in Y-up glTF axes -> engine Z-up) with an open doorway hole.
fn write_doorway_wall_glb(path: &Path) -> rendom_core::Digest {
    // Wall spans X in [-3, 3], Z (glTF Y) in [0, 3], Y (glTF -Z) = 0.
    // Open doorway hole: X in [-0.6, 0.6], Z in [0, 2.2].
    // Three rectangles (left pier, right pier, lintel above doorway) = 6 triangles.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut quad = |x0: f32, x1: f32, z0: f32, z1: f32| {
        let base = positions.len() as u32;
        // glTF axes: (x, y_up=z, z_front=0)
        positions.push([x0, z0, 0.0]);
        positions.push([x1, z0, 0.0]);
        positions.push([x1, z1, 0.0]);
        positions.push([x0, z1, 0.0]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    quad(-3.0, -0.6, 0.0, 3.0); // left pier
    quad(0.6, 3.0, 0.0, 3.0); // right pier
    quad(-0.6, 0.6, 2.2, 3.0); // lintel

    let mut bin = Vec::new();
    for p in &positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let gltf = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": idx_offset},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": indices.len() * 4}
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": positions.len(), "type": "VEC3",
                "min": [-3.0, 0.0, 0.0], "max": [3.0, 3.0, 0.0]
            },
            {
                "bufferView": 1, "componentType": 5125, "count": indices.len(), "type": "SCALAR"
            }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&gltf).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    std::fs::write(path, &glb).unwrap();
    rendom_core::Digest::of(&glb)
}

fn band_rms(samples: &[Sample], hz: f32) -> f32 {
    // Goertzel-like single-frequency DFT magnitude on mono sum.
    let n = samples.len() as f64;
    let w = std::f64::consts::TAU * f64::from(hz) / RATE as f64;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (i, s) in samples.iter().enumerate() {
        let x = 0.5 * f64::from(s[0] + s[1]);
        let a = w * i as f64;
        re += x * a.cos();
        im += x * a.sin();
    }
    ((re * re + im * im).sqrt() * 2.0 / n) as f32
}

#[test]
fn wall_makes_tone_dull_and_half_open_door_lets_it_through_by_real_triangles() {
    let dir = std::env::temp_dir().join(format!("rendom-sound-wall-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wall_path = dir.join("doorway_wall.glb");
    let wall_digest = write_doorway_wall_glb(&wall_path);

    let end = 1.0;
    let end_ticks = RATE;
    // Two-tone probe: 250 Hz low + 3500 Hz high.
    let probe: Arc<[Sample]> = (0..end_ticks)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            let v = 0.25 * (std::f32::consts::TAU * 250.0 * t).sin()
                + 0.25 * (std::f32::consts::TAU * 3500.0 * t).sin();
            [v; 2]
        })
        .collect();

    let run_case = |source_x: f32, door_yaw_deg: f32| -> (f32, f32) {
        // Hinged door of width 1.2 m pivoting around (-0.6, 2.0):
        // centre = (-0.6 + 0.6*cos(yaw), 2.0 + 0.6*sin(yaw)).
        let rad = door_yaw_deg.to_radians();
        let door_pos = [-0.6 + 0.6 * rad.cos(), 2.0 + 0.6 * rad.sin(), 1.1];
        let raw = json!({
            "schema": "rendom.scene/1",
            "name": "wall_door",
            "frame": [320, 180],
            "seed": 1,
            "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}},
            "objects": [
                {
                    "name": "wall",
                    "class": "wall",
                    "at": [0.0, 2.0, 1.5],
                    "size": [6.0, 0.1, 3.0],
                    "look": "stone",
                    "build": {"kind": "mesh", "file": "doorway_wall.glb", "digest": wall_digest}
                },
                {
                    "name": "door",
                    "class": "block",
                    "at": door_pos,
                    "yaw": door_yaw_deg,
                    "size": [1.2, 0.08, 2.2],
                    "look": "stone",
                    "build": {"kind": "solid"}
                },
                {
                    "name": "radio",
                    "class": "block",
                    "at": [source_x, 4.0, 1.2],
                    "size": [0.25, 0.25, 0.25],
                    "look": "stone",
                    "build": {"kind": "solid"}
                }
            ],
            "shots": [{
                "name": "main",
                "from": 0.0,
                "to": end,
                "camera": [{"at": 0.0, "pos": [0.4, 0.0, 1.2], "target": [0.4, 2.0, 1.2], "vfov": 50.0}]
            }]
        });
        let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick::from_seconds(end),
            strikes: Strikes::default(),
        };
        let snapshot = Snapshot::unperformed(scene, time, &dir, 1).unwrap();
        let solid = Arc::new(rendom_solid::Solid::prepare(&snapshot).unwrap());
        let mut clip = Clip::new(Arc::clone(&probe), 0, "world");
        clip.place = Some(Placement::object(Name::new("radio").unwrap(), 1.0, 20.0));
        let mix = Mix::prepare_in(
            Some(end_ticks as i64),
            vec![clip],
            vec![],
            Some(snapshot),
            Some(solid),
            vec![],
            Settings::default(),
        )
        .unwrap();
        let samples = read_all(&mix, 0, end_ticks);
        let steady = &samples[RATE / 4..];
        (band_rms(steady, 250.0), band_rms(steady, 3500.0))
    };

    // Doorway spans x in [-0.6, 0.6]; hinged at x=-0.6, a 45-degree half-open door leaves x=+0.4 open.
    let (closed_lo, closed_hi) = run_case(0.4, 0.0);
    let (half_lo, half_hi) = run_case(0.4, 45.0);
    let (behind_wall_lo, behind_wall_hi) = run_case(1.8, 45.0);

    let _ = std::fs::remove_dir_all(&dir);

    // Closed door blocks the doorway -> softer AND dull (highs drop much more than lows).
    assert!(
        half_lo > closed_lo * 2.0,
        "half-open door must be clearly louder than closed: half={half_lo}, closed={closed_lo}"
    );
    assert!(
        half_hi > closed_hi * 10.0,
        "closed door must dull 3500 Hz strongly: half={half_hi}, closed={closed_hi}"
    );
    assert!(
        (closed_hi / closed_lo) < 0.25 * (half_hi / half_lo),
        "closed door must tilt spectrum dull: closed ratio {}, half ratio {}",
        closed_hi / closed_lo,
        half_hi / half_lo
    );
    // Same half-open door, source behind solid wall pier -> dull and soft again.
    assert!(
        (behind_wall_hi / behind_wall_lo) < 0.25 * (half_hi / half_lo),
        "solid wall triangles beside open door must still dull sound"
    );
}

#[test]
fn turning_door_is_click_free_and_blocks_in_any_order_match_to_the_byte() {
    let end = 3.0;
    let end_ticks = 3 * RATE;
    // Door slides/turns smoothly out of the line of sight across block 0->1 boundary.
    let raw = json!({
        "schema": "rendom.scene/1",
        "name": "turning_door",
        "frame": [320, 180],
        "seed": 1,
        "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}},
        "objects": [
            {
                "name": "door",
                "class": "block",
                "at": [0.0, 2.0, 1.2],
                "size": [1.4, 0.1, 2.2],
                "look": "stone",
                "keys": [
                    {"at": 0.0, "pos": [0.0, 2.0, 1.2], "yaw": 0.0, "ease": "line"},
                    {"at": 1.0, "pos": [-0.5, 2.4, 1.2], "yaw": 45.0, "ease": "line"},
                    {"at": 2.0, "pos": [-0.8, 2.8, 1.2], "yaw": 90.0, "ease": "line"}
                ]
            },
            {
                "name": "radio",
                "class": "block",
                "at": [0.0, 4.0, 1.2],
                "size": [0.25, 0.25, 0.25],
                "look": "stone"
            }
        ],
        "shots": [{
            "name": "main",
            "from": 0.0,
            "to": end,
            "camera": [{"at": 0.0, "pos": [0.0, 0.0, 1.2], "target": [0.0, 2.0, 1.2], "vfov": 50.0}]
        }]
    });
    let snapshot = build_snapshot(raw, end);
    let solid = Arc::new(rendom_solid::Solid::prepare(&snapshot).unwrap());

    // 1. Check click-free envelope on DC signal while door opens.
    let mut env_clip = Clip::new(dc(end_ticks, 0.4), 0, "world");
    env_clip.place = Some(Placement::object(Name::new("radio").unwrap(), 1.0, 20.0));
    let env_mix = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![env_clip],
        vec![],
        Some(snapshot.clone()),
        Some(Arc::clone(&solid)),
        vec![],
        Settings::default(),
    )
    .unwrap();
    let env = read_all(&env_mix, 0, end_ticks);
    assert!(env[end_ticks - 100][0] > env[1000][0] * 2.5, "door opening must raise level");
    let max_step = env
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(max_step < 0.001, "turning door clicked with step {max_step}");

    // 2. Check block-order bit-identity on a broadband tone with active wall filter state.
    let signal = tone(end_ticks, 1200.0, 0.35);
    let make = || {
        let mut clip = Clip::new(Arc::clone(&signal), 0, "world");
        clip.place = Some(Placement::object(Name::new("radio").unwrap(), 1.0, 20.0));
        Mix::prepare_in(
            Some(end_ticks as i64),
            vec![clip],
            vec![],
            Some(snapshot.clone()),
            Some(Arc::clone(&solid)),
            vec![],
            Settings::default(),
        )
        .unwrap()
    };
    let seq: Vec<[u32; 2]> = read_all(&make(), 0, end_ticks)
        .into_iter()
        .map(|s| s.map(f32::to_bits))
        .collect();
    let scrambled = make().with_cache_limit(RATE * 8 * 2);
    for block in [2usize, 0, 1] {
        let start = block * RATE;
        let part: Vec<[u32; 2]> = read_all(&scrambled, start, RATE)
            .into_iter()
            .map(|s| s.map(f32::to_bits))
            .collect();
        assert_eq!(part, seq[start..start + RATE], "wall block {block} mismatch");
    }
}

#[test]
fn more_than_64_placed_sounds_omits_the_softest_and_names_them() {
    let end = 1.0;
    let end_ticks = RATE;
    let snapshot = build_snapshot(base_scene(end), end);
    let sig = tone(end_ticks, 440.0, 0.02);
    let mut clips = Vec::new();
    for i in 0..70usize {
        let mut clip = Clip::new(Arc::clone(&sig), 0, "world");
        clip.name = format!("cue_{i:02}");
        // Monotonically quieter as i increases so cues 64..70 are strictly the softest.
        clip.gain = -(i as f32) * 0.5;
        clip.place = Some(Placement::point([0.0, 2.0, 1.6], 1.0, 20.0));
        clips.push(clip);
    }
    let mix = Mix::prepare_in(
        Some(end_ticks as i64),
        clips,
        vec![],
        Some(snapshot),
        None,
        vec![],
        Settings::default(),
    )
    .unwrap();
    let omitted = mix.omitted();
    let expected: Vec<String> = (64..70).map(|i| format!("cue_{i:02}")).collect();
    assert_eq!(omitted, expected);
    // Mix still renders cleanly and stays within true peak.
    let meter = mix.measure().unwrap();
    assert!(meter.true_peak <= -1.0);
}

#[test]
fn room_answers_with_tail_across_blocks_and_changes_over_smoothly_at_door() {
    let end = 3.0;
    let end_ticks = 3 * RATE;
    // Hidden solid box defines the stone room interior: x in [-3, 3], y in [2, 8], z in [0, 3].
    let raw = json!({
        "schema": "rendom.scene/1",
        "name": "stone_room",
        "frame": [320, 180],
        "seed": 1,
        "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}},
        "objects": [
            {
                "name": "hall_box",
                "class": "block",
                "at": [0.0, 5.0, 1.5],
                "size": [6.0, 6.0, 3.0],
                "hidden": true,
                "look": "stone"
            },
            {
                "name": "bell",
                "class": "block",
                "at": [0.0, 4.0, 1.5],
                "size": [0.3, 0.3, 0.3],
                "look": "stone"
            }
        ],
        "shots": [{
            "name": "main",
            "from": 0.0,
            "to": end,
            "camera": [{"at": 0.0, "pos": [0.0, 3.0, 1.5], "target": [0.0, 5.0, 1.5], "vfov": 50.0}]
        }]
    });
    let snapshot = build_snapshot(raw, end);
    let solid = Arc::new(rendom_solid::Solid::prepare(&snapshot).unwrap());
    let room = RoomSpec {
        name: "stone".into(),
        inside: Name::new("hall_box").unwrap(),
        decay: 1.2,
        wet: 0.45,
    };

    // Short 40 ms burst ending at 0.94 s -> reverb tail rings across the 1.0 s block boundary into block 1 and 2!
    let burst = tone(RATE / 25, 440.0, 0.45);
    let make = |with_room: bool| {
        let mut clip = Clip::new(Arc::clone(&burst), (RATE * 9 / 10) as i64, "world");
        clip.place = Some(Placement::object(Name::new("bell").unwrap(), 1.0, 20.0));
        Mix::prepare_in(
            Some(end_ticks as i64),
            vec![clip],
            vec![],
            Some(snapshot.clone()),
            Some(Arc::clone(&solid)),
            if with_room { vec![room.clone()] } else { vec![] },
            Settings::default(),
        )
        .unwrap()
    };

    let dry_samples = read_all(&make(false), 0, end_ticks);
    let wet_mix = make(true);
    let wet_samples = read_all(&wet_mix, 0, end_ticks);

    // After the 40 ms burst ends (~0.94 s), dry is completely silent at 1.2 s while room rings clearly!
    let dry_tail = rms_window(&dry_samples[RATE + 8000..RATE + 20_000]);
    let wet_tail = rms_window(&wet_samples[RATE + 8000..RATE + 20_000]);
    assert!(dry_tail[0] < 1e-6 && dry_tail[1] < 1e-6, "dry should be silent: {dry_tail:?}");
    assert!(wet_tail[0] > 0.01 && wet_tail[1] > 0.01, "room must answer in tail: {wet_tail:?}");

    // Blocks in scrambled order [2, 0, 1] with tight cache match sequential whole TO THE BYTE!
    let seq_bits: Vec<[u32; 2]> = wet_samples.iter().map(|s| s.map(f32::to_bits)).collect();
    let scrambled = make(true).with_cache_limit(RATE * 8 * 2);
    for block in [2usize, 0, 1] {
        let start = block * RATE;
        let part: Vec<[u32; 2]> = read_all(&scrambled, start, RATE)
            .into_iter()
            .map(|s| s.map(f32::to_bits))
            .collect();
        assert_eq!(part, seq_bits[start..start + RATE], "room block {block} mismatch");
    }

    // Ear walks across the doorway (y: 0 -> 4, crossing room boundary at y=2 at t=1.5s) while tone plays outside.
    let door_raw = json!({
        "schema": "rendom.scene/1",
        "name": "door_room",
        "frame": [320, 180],
        "seed": 1,
        "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}},
        "objects": [
            {
                "name": "hall_box",
                "class": "block",
                "at": [0.0, 5.0, 1.5],
                "size": [6.0, 6.0, 3.0],
                "hidden": true,
                "look": "stone"
            },
            {
                "name": "lamp",
                "class": "block",
                "at": [0.0, 1.0, 1.5],
                "size": [0.3, 0.3, 0.3],
                "look": "stone"
            }
        ],
        "shots": [{
            "name": "walk_in",
            "from": 0.0,
            "to": end,
            "camera": [
                {"at": 0.0, "pos": [0.0, 0.0, 1.5], "target": [0.0, 6.0, 1.5], "vfov": 50.0, "ease": "line"},
                {"at": 3.0, "pos": [0.0, 4.0, 1.5], "target": [0.0, 6.0, 1.5], "vfov": 50.0, "ease": "line"}
            ]
        }]
    });
    let door_snap = build_snapshot(door_raw, end);
    let door_solid = Arc::new(rendom_solid::Solid::prepare(&door_snap).unwrap());
    let mut env_clip = Clip::new(dc(end_ticks, 0.3), 0, "world");
    env_clip.place = Some(Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0));
    let door_mix = Mix::prepare_in(
        Some(end_ticks as i64),
        vec![env_clip],
        vec![],
        Some(door_snap),
        Some(door_solid),
        vec![room],
        Settings::default(),
    )
    .unwrap();
    let door_samples = read_all(&door_mix, 0, end_ticks);
    // Crossing the room threshold around t=1.5s produces no click!
    let max_step = door_samples[RATE..2 * RATE]
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(max_step < 0.002, "doorway room transition clicked: {max_step}");
}

#[test]
fn world_track_fades_from_radio_onto_film_and_back_without_jump_or_click() {
    let end = 3.0;
    let end_ticks = 3 * RATE;
    let mut raw = base_scene(end);
    // Radio sits 5 m to the right of the camera.
    raw["objects"][0]["at"] = json!([5.0, 0.0, 1.6]);
    let snapshot = build_snapshot(raw, end);

    // Distinct stereo song (330 Hz left, 440 Hz right) so placed mono vs stereo film is unmistakable.
    let song: Arc<[Sample]> = (0..end_ticks)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            [
                0.28 * (std::f32::consts::TAU * 330.0 * t).sin(),
                0.28 * (std::f32::consts::TAU * 440.0 * t).sin(),
            ]
        })
        .collect();

    let world = WorldShare {
        keys: vec![
            (0, 1.0),
            ((RATE / 2) as i64, 1.0),
            ((RATE * 3 / 2) as i64, 0.0),
            ((RATE * 2) as i64, 0.0),
            ((RATE * 5 / 2) as i64, 1.0),
        ],
        steps: false,
    };

    let make = || {
        let mut clip = Clip::new(Arc::clone(&song), 0, "music");
        clip.place = Some(
            Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0).with_world(world.clone()),
        );
        Mix::prepare_in(
            Some(end_ticks as i64),
            vec![clip],
            vec![],
            Some(snapshot.clone()),
            None,
            vec![],
            Settings::default(),
        )
        .unwrap()
    };

    let mix = make();
    let samples = read_all(&mix, 0, end_ticks);

    // At 0.25 s (world = 1): strictly right ear (radio on the right), left channel silent!
    let early = rms_window(&samples[RATE / 5..RATE / 3]);
    assert!(early[0] < 1e-5 && early[1] > 0.02, "expected radio on right: {early:?}");

    // At 1.75 s (world = 0): exact film stereo song (zero time/phase jump, exact bit match!).
    let film_only = Mix::prepare(
        Some(end_ticks as i64),
        vec![Clip::new(Arc::clone(&song), 0, "music")],
        vec![],
    )
    .unwrap();
    let film_samples = read_all(&film_only, 0, end_ticks);
    for i in (RATE * 16 / 10)..(RATE * 19 / 10) {
        assert_eq!(
            samples[i].map(f32::to_bits),
            film_samples[i].map(f32::to_bits),
            "world=0 at sample {i} must match film song exactly"
        );
    }

    // At 2.75 s (world = 1 again): back on the right-hand radio!
    let late = rms_window(&samples[RATE * 27 / 10..RATE * 29 / 10]);
    assert!(late[0] < 1e-5 && late[1] > 0.02, "expected return to radio on right: {late:?}");

    // DC envelope across the full 1 -> 0 -> 1 fade AND across a held step transition has zero click.
    for steps in [false, true] {
        let mut env_clip = Clip::new(dc(end_ticks, 0.35), 0, "music");
        env_clip.place = Some(
            Placement::object(Name::new("lamp").unwrap(), 1.0, 20.0).with_world(WorldShare {
                keys: vec![(0, 1.0), (RATE as i64, 0.0), (2 * RATE as i64, 1.0)],
                steps,
            }),
        );
        let env_mix = Mix::prepare_in(
            Some(end_ticks as i64),
            vec![env_clip],
            vec![],
            Some(snapshot.clone()),
            None,
            vec![],
            Settings::default(),
        )
        .unwrap();
        let env = read_all(&env_mix, 0, end_ticks);
        let max_step = env
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
            .fold(0.0_f32, f32::max);
        assert!(
            max_step < 0.001,
            "world transition (steps={steps}) clicked with step {max_step}"
        );
    }

    // Scrambled blocks equal sequential whole to the byte.
    let seq_bits: Vec<[u32; 2]> = samples.iter().map(|s| s.map(f32::to_bits)).collect();
    let scrambled = make().with_cache_limit(RATE * 8 * 2);
    for block in [2usize, 0, 1] {
        let start = block * RATE;
        let part: Vec<[u32; 2]> = read_all(&scrambled, start, RATE)
            .into_iter()
            .map(|s| s.map(f32::to_bits))
            .collect();
        assert_eq!(part, seq_bits[start..start + RATE], "world block {block} mismatch");
    }
}

#[test]
#[ignore = "release timing benchmark: 64 sounds with a moving door, 20 repeats"]
fn bench_64_sounds_with_moving_door() {
    let end = 4.0;
    let end_ticks = 4 * RATE;
    let raw = json!({
        "schema": "rendom.scene/1",
        "name": "bench_64",
        "frame": [320, 180],
        "seed": 1,
        "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5], "roughness": [0.6]}}},
        "objects": [
            {
                "name": "wall_l", "class": "wall", "at": [-2.0, 2.0, 1.5], "size": [2.8, 0.2, 3.0], "look": "stone"
            },
            {
                "name": "wall_r", "class": "wall", "at": [2.0, 2.0, 1.5], "size": [2.8, 0.2, 3.0], "look": "stone"
            },
            {
                "name": "door", "class": "block", "at": [0.0, 2.0, 1.1], "size": [1.2, 0.08, 2.2], "look": "stone",
                "keys": [
                    {"at": 0.0, "pos": [0.0, 2.0, 1.1], "yaw": 0.0, "ease": "line"},
                    {"at": 2.0, "pos": [-0.6, 2.6, 1.1], "yaw": 90.0, "ease": "line"},
                    {"at": 4.0, "pos": [0.0, 2.0, 1.1], "yaw": 0.0, "ease": "line"}
                ]
            },
            {
                "name": "hall_box", "class": "block", "at": [0.0, 5.0, 1.5], "size": [6.0, 6.0, 3.0], "hidden": true, "look": "stone"
            }
        ],
        "shots": [{
            "name": "main",
            "from": 0.0,
            "to": end,
            "camera": [{"at": 0.0, "pos": [0.0, 0.0, 1.5], "target": [0.0, 4.0, 1.5], "vfov": 50.0}]
        }]
    });
    let snapshot = build_snapshot(raw, end);
    let solid = Arc::new(rendom_solid::Solid::prepare(&snapshot).unwrap());
    let room = RoomSpec {
        name: "hall".into(),
        inside: Name::new("hall_box").unwrap(),
        decay: 1.2,
        wet: 0.35,
    };
    let sig = tone(end_ticks, 330.0, 0.015);
    let clips: Vec<Clip> = (0..64usize)
        .map(|i| {
            let x = ((i % 8) as f32 - 3.5) * 0.7;
            let y = 3.0 + (i / 8) as f32 * 0.5;
            let mut clip = Clip::new(Arc::clone(&sig), 0, "world");
            clip.name = format!("s_{i:02}");
            clip.place = Some(Placement::point([x, y, 1.2], 1.0, 20.0));
            clip
        })
        .collect();

    let run_once = || {
        let mix = Mix::prepare_in(
            Some(end_ticks as i64),
            clips.clone(),
            vec![],
            Some(snapshot.clone()),
            Some(Arc::clone(&solid)),
            vec![room.clone()],
            Settings::default(),
        )
        .unwrap();
        let mut out = vec![[0.0; 2]; end_ticks];
        let t0 = std::time::Instant::now();
        assert_eq!(mix.read(0, &mut out), Ok(Read::Samples(end_ticks)));
        let dt = t0.elapsed();
        let bytes = mix.kept_bytes();
        assert!(bytes <= rendom_sound::film::CACHE_LIMIT);
        (dt.as_secs_f64(), bytes)
    };

    // Warm-up + 20 repeats.
    let _ = run_once();
    let mut times = Vec::with_capacity(20);
    let mut kept = 0usize;
    for _ in 0..20 {
        let (dt, bytes) = run_once();
        times.push(dt);
        kept = bytes;
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let p95 = times[((times.len() as f64 * 0.95).ceil() as usize).min(times.len()) - 1];
    let realtime_x = end / median;
    let p95_x = end / p95;
    println!(
        "64 sounds + moving door + room ({end:.1}s audio, 20 repeats): median={:.2} ms ({:.1}x RT), p95={:.2} ms ({:.1}x RT), kept_bytes={kept}",
        median * 1000.0,
        realtime_x,
        p95 * 1000.0,
        p95_x,
    );
    assert!(
        realtime_x >= 20.0,
        "expected >= 20x realtime, got {realtime_x:.1}x (median {:.2} ms for {end}s)",
        median * 1000.0
    );
}
