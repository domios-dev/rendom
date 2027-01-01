//! Tests for camera by intent errors (`camera.no_answer`, `camera.too_many`, `place.circle`),
//! the 0.1-point guarantee, moving cameras, CPU probe (`covered: null`, `contrast: null`,
//! `maybe_covered_by`), and range probing (including the castle draft 0.9-1.9 s person bug).

use rendom_core::math::UPRIGHT;
use rendom_core::{Camera, FilmTime, FrameRate, Name, Strikes, Tick, When};
use rendom_layout::{
    CameraIntent, InFrame, LayoutScene, MAX_WISH_ERROR, NULL_BECAUSE_NO_PICTURE, horizon_y_camera,
    probe_at, probe_range, probe_scene_range, probe_shot, project_boxes_camera,
    solve, solve_camera_intent,
};
use rendom_scene::{CameraKey, Ease, Look, Object, SCHEMA, Scene, Shot, WorldBox};
use std::collections::BTreeMap;

fn castle_time() -> FilmTime {
    let mut strikes = BTreeMap::new();
    strikes.insert(Name::new("light.on").unwrap(), Tick(38_400)); // 0.8 s
    strikes.insert(Name::new("light.off").unwrap(), Tick(206_400)); // 4.3 s
    FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(3_120_000),
        strikes: Strikes(strikes),
    }
}

fn doc_scene() -> LayoutScene {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/AGENT_WORKFLOW.md");
    let doc = std::fs::read_to_string(path).unwrap();
    let json = doc
        .split("<!-- trial:scene -->")
        .nth(1)
        .unwrap()
        .split("```json")
        .nth(1)
        .unwrap()
        .split("```")
        .next()
        .unwrap();
    LayoutScene::read("AGENT_WORKFLOW.md", json).unwrap()
}

#[test]
fn camera_errors_no_answer_too_many_and_circle() {
    let time = castle_time();

    // 1. camera.too_many — two subjects in want
    {
        let text = r#"{
            "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
            "objects": [
                {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
                {"name": "a", "class": "tower", "size": [2, 2, 10], "on": "table", "at": [-3, 0]},
                {"name": "b", "class": "tower", "size": [2, 2, 10], "on": "table", "at": [3, 0]}
            ],
            "shots": [{"name": "s", "from": 0, "to": 1,
                "camera": {"eye_z": 5, "vfov": 30, "want": {"a": {"height": 30, "x": 30}, "b": {"height": 30, "x": 70}}}}]
        }"#;
        let layout = LayoutScene::read("too_many", text).unwrap();
        let err = solve(&layout, &time.strikes).unwrap_err();
        assert_eq!(err.code, "camera.too_many");
        assert!(err.message.contains("a.height"));
        assert!(err.message.contains("b.height"));
        assert!(err.next.contains("screen"));
    }

    // 2. camera.too_many — unsupported extra wish key on one subject
    {
        let text = r#"{
            "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
            "objects": [
                {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
                {"name": "a", "class": "tower", "size": [2, 2, 10], "on": "table", "at": [0, 0]}
            ],
            "shots": [{"name": "s", "from": 0, "to": 1,
                "camera": {"eye_z": 5, "vfov": 30, "want": {"a": {"height": 30, "x": 40, "width": 20}, "horizon_y": 45}}}]
        }"#;
        let layout = LayoutScene::read("too_many_keys", text).unwrap();
        let err = solve(&layout, &time.strikes).unwrap_err();
        assert_eq!(err.code, "camera.too_many");
    }

    // 3. place.circle — camera wants an object placed by `screen`
    {
        let text = r#"{
            "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
            "objects": [
                {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
                {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "at": [0, -5], "screen": {"x": 82, "at": 0}}
            ],
            "shots": [{"name": "s", "from": 0, "to": 1,
                "camera": {"eye_z": 2, "vfov": 30, "want": {"person": {"height": 30, "x": 50}, "horizon_y": 45}}}]
        }"#;
        // Note: `at: [0, -5]` + `screen` would trigger `place.twice`; use `front_of` so only `screen` fixes X.
        let text = text.replace(
            r#""at": [0, -5], "screen""#,
            r#""front_of": "table", "gap": 1, "screen""#,
        );
        let layout = LayoutScene::read("circle", &text).unwrap();
        let err = solve(&layout, &time.strikes).unwrap_err();
        assert_eq!(err.code, "place.circle");
        assert!(err.message.contains("person"));
        assert!(err.next.contains("person"));
    }

    // 4. place.circle — camera wants a GROUP containing a screen-placed object
    {
        let mut layout = doc_scene();
        layout.groups[0].members.push(Name::new("person").unwrap());
        let err = solve(&layout, &time.strikes).unwrap_err();
        assert_eq!(err.code, "place.circle");
        assert!(err.message.contains("person"));
    }

    // 5. camera.no_answer — geometrically impossible wishes:
    // From eye_z = 50 m looking level (horizon_y = 45, vfov = 20) at a 10 m cube at z in [0, 10],
    // the maximum possible angular height is atan(50/d) - atan(40/d) <= 6.4 deg (~35% of frame),
    // so asking for height = 80% has NO answer at any distance d.
    {
        let wb = WorldBox {
            middle: [0.0, 0.0, 5.0],
            turn: UPRIGHT,
            size: [10.0, 10.0, 10.0],
        };
        let impossible_geom = CameraIntent {
            eye_z: 50.0,
            vfov: 20.0,
            round: 0.0,
            focus: None,
            aperture: 0.0,
            shift: [0.0, 0.0],
            subject: Name::new("castle").unwrap(),
            height: 80.0,
            x: 40.0,
            horizon_y: 45.0,
            horizon_explicit: true,
            x_explicit: true,
        };
        let err = solve_camera_intent(&impossible_geom, &[wb], 9.0 / 16.0).unwrap_err();
        assert_eq!(err.code, "camera.no_answer");
        assert!(err.message.contains("asked"), "msg: {}", err.message);
        assert!(err.message.contains("got"), "msg: {}", err.message);
        assert!(err.message.contains("missing"), "msg: {}", err.message);
        assert!(err.message.contains("costs most"), "msg: {}", err.message);
        assert!(!err.next.is_empty());

        let impossible_neg = CameraIntent {
            height: -5.0,
            ..impossible_geom
        };
        let err2 = solve_camera_intent(&impossible_neg, &[wb], 9.0 / 16.0).unwrap_err();
        assert_eq!(err2.code, "camera.no_answer");
    }
}

#[test]
fn camera_solver_never_returns_result_missing_wish_by_more_than_0_1_point() {
    let boxes = vec![
        WorldBox {
            middle: [-4.4, 3.4, 5.5],
            turn: UPRIGHT,
            size: [1.2, 1.2, 7.0],
        },
        WorldBox {
            middle: [2.0, 3.2, 7.0],
            turn: UPRIGHT,
            size: [1.6, 1.6, 10.0],
        },
        WorldBox {
            middle: [3.9, 3.25, 2.9],
            turn: UPRIGHT,
            size: [2.2, 1.5, 1.8],
        },
    ];
    let aspect = 9.0 / 16.0;

    let mut solved_count = 0usize;
    let mut refused_count = 0usize;

    for &round in &[-45.0, -20.0, 0.0, 30.0, 60.0] {
        for &height in &[-5.0, 15.0, 32.0, 55.0, 180.0] {
            for &x in &[25.0, 40.0, 75.0, 140.0] {
                for &horizon_y in &[20.0, 45.0, 70.0] {
                    let intent = CameraIntent {
                        eye_z: 7.0,
                        vfov: 30.0,
                        round,
                        focus: None,
                        aperture: 0.0,
                        shift: [0.0, 0.0],
                        subject: Name::new("castle").unwrap(),
                        height,
                        x,
                        horizon_y,
                        horizon_explicit: true,
                        x_explicit: true,
                    };
                    match solve_camera_intent(&intent, &boxes, aspect) {
                        Ok((cam, report)) => {
                            solved_count += 1;
                            // Re-verify directly through rendom_core::Camera::screen!
                            let sb = project_boxes_camera(&boxes, &cam, aspect as f32)
                                .expect("solved camera must keep subject in front");
                            let hz = horizon_y_camera(&cam);
                            assert!(
                                (sb.height() - height).abs() <= MAX_WISH_ERROR,
                                "height miss: got {} asked {height}",
                                sb.height()
                            );
                            assert!(
                                (sb.mid_x() - x).abs() <= MAX_WISH_ERROR,
                                "x miss: got {} asked {x}",
                                sb.mid_x()
                            );
                            assert!(
                                (hz - horizon_y).abs() <= MAX_WISH_ERROR,
                                "horizon miss: got {hz} asked {horizon_y}"
                            );
                            assert_eq!(report.wishes.len(), 3);
                        }
                        Err(err) => {
                            refused_count += 1;
                            assert_eq!(err.code, "camera.no_answer");
                        }
                    }
                }
            }
        }
    }
    assert!(solved_count > 100, "expected many solvable cases, got {solved_count}");
    assert!(refused_count > 40, "expected unsolvable cases refused, got {refused_count}");
}

#[test]
fn moving_camera_keys_and_cpu_probe_details() {
    let time = castle_time();
    let text = r#"{
        "schema": "rendom.scene/1", "name": "move_cam", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
            {"name": "tower", "class": "tower", "size": [2, 2, 12], "on": "table", "at": [0, 4]},
            {"name": "blocker", "class": "wall", "size": [3, 0.3, 3], "on": "table", "at": [0, -2]},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "at": [0, 0]}
        ],
        "shots": [
            {"name": "s1", "from": "light.on", "to": "light.off",
             "camera": [
                {"at": "light.on", "eye_z": 3, "vfov": 30, "want": {"tower": {"height": 40, "x": 50}, "horizon_y": 50}},
                {"at": "light.on+2.4", "ease": "stop", "eye_z": 3, "vfov": 30, "round": 25, "want": {"tower": {"height": 45, "x": 45}, "horizon_y": 48}}
             ]}
        ]
    }"#;
    let layout = LayoutScene::read("move_cam", text).unwrap();
    let solved = solve(&layout, &time.strikes).unwrap();

    // Default probe targets include `person` (class person) and `tower` (camera want subject).
    let probes = probe_at(
        &solved,
        &time.strikes,
        &When::parse("light.on").unwrap(),
        None,
        Some(time.rate),
        &[],
    )
    .unwrap();
    assert!(probes.contains_key(&Name::new("person").unwrap()));
    assert!(probes.contains_key(&Name::new("tower").unwrap()));

    let p = &probes[&Name::new("person").unwrap()];
    assert_eq!(p.covered, None);
    assert_eq!(p.contrast, None);
    assert_eq!(p.null_because, NULL_BECAUSE_NO_PICTURE);
    // `blocker` stands between camera (-Y) and `person` (y = 0) at y = -2.
    assert_eq!(p.maybe_covered_by, vec![Name::new("blocker").unwrap()]);

    // Unknown object name in probe -> scene.unknown_name with nearest.
    let err = probe_at(
        &solved,
        &time.strikes,
        &When::parse("light.on").unwrap(),
        None,
        None,
        &["persn"],
    )
    .unwrap_err();
    assert_eq!(err.code, "scene.unknown_name");
    assert!(err.message.contains("person"));

    // Unknown strike in probe -> clock.unknown_strike.
    let err = probe_at(
        &solved,
        &time.strikes,
        &When::parse("missing.strike").unwrap(),
        None,
        None,
        &["person"],
    )
    .unwrap_err();
    assert_eq!(err.code, "clock.unknown_strike");

    // Range probe over the whole shot runs cleanly.
    let range = probe_shot(&solved, &time, "s1", &["person"]).unwrap();
    assert_eq!(range[&Name::new("person").unwrap()].total_frames, 84);
}

#[test]
fn range_probe_catches_mid_shot_out_of_frame_on_castle_draft() {
    // Exact geometry of the castle draft (`mock3.py` lines 128, 156, 163, 165, 171):
    // - Frame 540x960 (aspect 9/16), sensor_height = 36, lens = 34 => vfov = 2 * atan(18/34).
    // - Person at (62, -34, -13), height 8.2 m (k = 8.2/1.75), standing on table at z = -13.
    // - Camera moves from HK = ((80, -78, -8), (24, 0, 15)) at t = 0.8 s
    //   to FRT = ((8, -212, 22), (14, 0, 16)) at t = 3.2 s with cubic ease out 1 - (1 - u)^3.
    // As documented in docs/AGENT_WORKFLOW.md §6 and r1-opus.md:
    // the person is in frame at both ends (0.8 s and 3.2 s) and outside from about 0.9 to 1.9 s!
    let vfov = (2.0 * (18.0_f64 / 34.0).atan().to_degrees()) as f32;
    let hk_pos = [80.0_f64, -78.0, -8.0];
    let hk_tgt = [24.0_f64, 0.0, 15.0];
    let frt_pos = [8.0_f64, -212.0, 22.0];
    let frt_tgt = [14.0_f64, 0.0, 16.0];

    let rate = FrameRate::new(24, 1).unwrap();
    // Sample the cubic ease curve onto camera keys (every 2 frames) so `state_at` reproduces
    // the exact draft trajectory from 0.8 s to 3.2 s.
    let mut cam_keys = Vec::new();
    for step in 0..=48 {
        let u = step as f64 / 48.0;
        let t = 0.8 + u * (3.2 - 0.8);
        let e = 1.0 - (1.0 - u).powi(3);
        let pos = [
            (hk_pos[0] + (frt_pos[0] - hk_pos[0]) * e) as f32,
            (hk_pos[1] + (frt_pos[1] - hk_pos[1]) * e) as f32,
            (hk_pos[2] + (frt_pos[2] - hk_pos[2]) * e) as f32,
        ];
        let target = [
            (hk_tgt[0] + (frt_tgt[0] - hk_tgt[0]) * e) as f32,
            (hk_tgt[1] + (frt_tgt[1] - hk_tgt[1]) * e) as f32,
            (hk_tgt[2] + (frt_tgt[2] - hk_tgt[2]) * e) as f32,
        ];
        cam_keys.push(CameraKey {
            at: When::tick(Tick::from_seconds(t)),
            ease: Ease::Line,
            corner: false,
            camera: Camera {
                pos,
                target,
                vfov,
                focus: 1.0,
                aperture: 0.0,
                shift: [0.0, 0.0],
            },
        });
    }

    let k = (8.2 / 1.75) as f32;
    let mut looks = BTreeMap::new();
    looks.insert(
        Name::new("dark").unwrap(),
        Look {
            kind: Name::new("material.plain").unwrap(),
            surface: None,
            lights: None,
            behind: None,
            picture: Vec::new(),
            values: BTreeMap::new(),
            light_mode: None,
        },
    );
    let scene = Scene {
        schema: SCHEMA.to_owned(),
        name: Name::new("castle_draft").unwrap(),
        frame: [540, 960],
        seed: 1,
        speed: None,
        wind: None,
        film: Default::default(),
        objects: vec![
            Object {
                name: Name::new("table").unwrap(),
                class: "stage".to_owned(),
                size: [900.0, 900.0, 0.2],
                size_reason: None,
                at: [0.0, 0.0, -13.1],
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                look: Name::new("dark").unwrap(),
                seen: Default::default(),
                casts: true,
                hidden: false,
                keys: Vec::new(),
                build: Default::default(),
            },
            Object {
                name: Name::new("person").unwrap(),
                class: "person".to_owned(),
                size: [0.5 * k, 0.35 * k, 8.2],
                size_reason: Some("reproducing mock3.py draft".to_owned()),
                at: [62.0, -34.0, -13.0 + 4.1],
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                look: Name::new("dark").unwrap(),
                seen: Default::default(),
                casts: true,
                hidden: false,
                keys: Vec::new(),
                build: Default::default(),
            },
        ],
        models: Default::default(),
        groups: vec![],
        looks,
        tracks: BTreeMap::new(),
        links: Vec::new(),
        light_zones: Vec::new(),
        acts: Vec::new(),
        scripts: Vec::new(),
        sounds: Vec::new(),
        buses: Vec::new(),
        rooms: Vec::new(),
        shots: vec![Shot {
            name: Name::new("opening").unwrap(),
            from: When::tick(Tick::from_seconds(0.8)),
            to: When::tick(Tick::from_seconds(3.25)),
            shutter: 0.0,
            path: rendom_scene::ShotPath::Line,
            camera: cam_keys,
        }],
    };
    assert!(scene.check().is_empty());

    let time = FilmTime {
        rate,
        end: Tick::from_seconds(4.0),
        strikes: Strikes::default(),
    };

    // Endpoints: in frame at 0.8 s and at 3.2 s!
    let start_p = rendom_layout::probe_scene_at(
        &scene,
        &time.strikes,
        Tick::from_seconds(0.8),
        None,
        Some(rate),
        &["person"],
    )
    .unwrap();
    let end_p = rendom_layout::probe_scene_at(
        &scene,
        &time.strikes,
        Tick::from_seconds(3.2),
        None,
        Some(rate),
        &["person"],
    )
    .unwrap();
    let pname = Name::new("person").unwrap();
    assert_eq!(
        start_p[&pname].in_frame,
        InFrame::Yes,
        "expected person in frame at 0.8 s, screen={:?}",
        start_p[&pname].screen
    );
    assert_eq!(
        end_p[&pname].in_frame,
        InFrame::Yes,
        "expected person in frame at 3.2 s, screen={:?}",
        end_p[&pname].screen
    );

    // Full range probe: catches outside in between, roughly 0.9 to 1.9 s!
    let range = probe_scene_range(
        &scene,
        &time,
        Tick::from_seconds(0.8),
        Tick::from_seconds(3.25),
        &["person"],
    )
    .unwrap();
    let r = &range[&pname];
    assert_eq!(r.worst.in_frame, InFrame::No);
    assert_eq!(r.worst.inside_share, 0.0);
    assert_eq!(r.worst.covered, None);
    assert_eq!(r.worst.contrast, None);
    assert_eq!(r.worst.null_because, NULL_BECAUSE_NO_PICTURE);

    let first_s = r.first_bad_tick.expect("first_bad_tick").seconds();
    let last_s = r.last_bad_tick.expect("last_bad_tick").seconds();
    // Full 2.34 m-wide box starts clipping the right edge at 0.833 s (centre exits ~0.9 s)
    // and stays clipped until ~2.0 s (centre re-enters ~1.9 s).
    assert!(
        (0.80..=0.98).contains(&first_s),
        "first bad frame at {first_s:.3} s (frame {:?}), expected ~0.83-0.9 s",
        r.first_bad_frame
    );
    assert!(
        (1.80..=2.25).contains(&last_s),
        "last bad frame at {last_s:.3} s (frame {:?}), expected ~1.9-2.2 s",
        r.last_bad_frame
    );
    // Also verify the person is completely outside (InFrame::No) across the core ~0.95..1.85 s window.
    let mid_out = rendom_layout::probe_scene_at(
        &scene,
        &time.strikes,
        Tick::from_seconds(1.2),
        None,
        Some(rate),
        &["person"],
    )
    .unwrap();
    assert_eq!(mid_out[&pname].in_frame, InFrame::No);
    assert!(r.first_bad_frame.unwrap() < r.last_bad_frame.unwrap());
    assert!(r.bad_frames >= 20, "bad_frames={}", r.bad_frames);
}

#[test]
fn linear_range_probe_reports_exact_first_and_last_bad_frame() {
    // Simple 2-key linear camera pan where person is inside at t=0 s and t=2 s, and outside
    // in between because the camera pans away and back (3 keys: 0 s -> 1 s -> 2 s).
    let text = r#"{
        "schema": "rendom.scene/1", "name": "pan", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "at": [0, 0]}
        ],
        "shots": [
            {"name": "pan_shot", "from": 0, "to": 2.05,
             "camera": [
                {"at": 0, "pos": [0, -10, 1.5], "target": [0, 0, 1.0], "vfov": 30},
                {"at": 1, "pos": [0, -10, 1.5], "target": [-8, 0, 1.0], "vfov": 30},
                {"at": 2, "pos": [0, -10, 1.5], "target": [0, 0, 1.0], "vfov": 30}
             ]}
        ]
    }"#;
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick::from_seconds(3.0),
        strikes: Strikes::default(),
    };
    let layout = LayoutScene::read("pan", text).unwrap();
    let solved = solve(&layout, &time.strikes).unwrap();
    let res = probe_range(
        &solved,
        &time,
        &When::tick(Tick(0)),
        &When::tick(Tick::from_seconds(2.04)),
        &["person"],
    )
    .unwrap();
    let r = &res[&Name::new("person").unwrap()];
    assert_eq!(r.worst.in_frame, InFrame::No);
    assert_eq!(r.worst.frame, Some(24)); // worst at exactly t = 1.0 s (frame 24)
    assert!(r.first_bad_frame.unwrap() > 0 && r.first_bad_frame.unwrap() < 24);
    assert!(r.last_bad_frame.unwrap() > 24 && r.last_bad_frame.unwrap() < 48);
}

#[test]
fn camera_shift_horizon_plain_mixing_intent_and_screen_placement() {
    let aspect = 9.0_f32 / 16.0;

    // 1. horizon_y_camera matches Camera::screen of a very far point at eye height,
    // with shift = [0.1, 0.2] (tested both level and pitched).
    for target in [[0.0_f32, 10.0, 7.0], [2.5, 10.0, 5.2], [-3.0, 8.0, 9.4]] {
        let cam = Camera {
            pos: [0.0, -20.0, 7.0],
            target,
            vfov: 30.0,
            focus: 1.0,
            aperture: 0.0,
            shift: [0.1, 0.2],
        };
        let [_r, forward, _u] = cam.axes();
        let hlen = forward[0].hypot(forward[1]);
        let far_at_eye_height = [
            cam.pos[0] + (forward[0] / hlen) * 1.0e6,
            cam.pos[1] + (forward[1] / hlen) * 1.0e6,
            cam.pos[2],
        ];
        let ([_sx, sy], _depth) = cam.screen(far_at_eye_height, aspect).expect("far point");
        let hz = horizon_y_camera(&cam);
        assert!(
            (hz - f64::from(sy) * 100.0).abs() < 1e-3,
            "horizon_y_camera {hz} != Camera::screen far y {}",
            f64::from(sy) * 100.0
        );
    }

    // 2. Plain camera passes shift through and mixes shift between keys; screen placement at
    // midpoint sees the exact mixed shift [0.05, 0.1].
    let plain_mix = r#"{
        "schema": "rendom.scene/1", "name": "shift_mix", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table",
             "front_of": "table", "gap": -25, "screen": {"x": 75, "at": 1}}
        ],
        "shots": [
            {"name": "s1", "from": 0, "to": 2.1,
             "camera": [
                {"at": 0, "pos": [0, -20, 2], "target": [0, 0, 2], "vfov": 35, "shift": [0.0, 0.0]},
                {"at": 2, "pos": [0, -20, 2], "target": [0, 0, 2], "vfov": 35, "shift": [0.1, 0.2]}
             ]}
        ]
    }"#;
    let strikes = Strikes::default();
    let solved_mix = solve(&LayoutScene::read("shift_mix", plain_mix).unwrap(), &strikes).unwrap();
    assert_eq!(solved_mix.scene.shots[0].camera[0].camera.shift, [0.0, 0.0]);
    assert_eq!(solved_mix.scene.shots[0].camera[1].camera.shift, [0.1, 0.2]);
    let state_mid =
        rendom_scene::state_at(&solved_mix.scene, &strikes, Tick::from_seconds(1.0)).unwrap();
    assert!((state_mid.camera.shift[0] - 0.05).abs() < 1e-6);
    assert!((state_mid.camera.shift[1] - 0.1).abs() < 1e-6);
    let person_mid = state_mid.object("person").unwrap();
    let sb_mid = project_boxes_camera(&[person_mid.space().unwrap()], &state_mid.camera, aspect).unwrap();
    assert!(
        (sb_mid.mid_x() - 75.0).abs() <= MAX_WISH_ERROR,
        "midpoint shifted screen.x got {}, expected 75.0",
        sb_mid.mid_x()
    );

    // 3. Camera by intent with non-zero shift keeps all 3 wishes AND screen-placed person exact.
    let time = castle_time();
    let mut shifted_castle = doc_scene();
    if let rendom_layout::ShotCamera::Single(ref mut cam) = shifted_castle.shots[0].camera {
        cam.shift = [0.1, 0.2];
    }
    let solved_sh = solve(&shifted_castle, &time.strikes).unwrap();
    let cam_sh = &solved_sh.scene.shots[0].camera[0].camera;
    assert_eq!(cam_sh.shift, [0.1, 0.2]);
    let report = &solved_sh.camera_reports[&Name::new("model_shot").unwrap()][0];
    assert_eq!(report.shift, [0.1, 0.2]);
    for w in &report.wishes {
        assert!(
            w.missing.abs() <= MAX_WISH_ERROR,
            "shifted wish {} missed by {}",
            w.what,
            w.missing
        );
    }
    let person_sh = solved_sh.scene.object("person").unwrap();
    let pb = project_boxes_camera(
        &[rendom_layout::object_world_box(person_sh)],
        cam_sh,
        aspect,
    )
    .unwrap();
    assert!(
        (pb.mid_x() - 82.0).abs() <= MAX_WISH_ERROR,
        "shifted person screen.x got {}, expected 82.0",
        pb.mid_x()
    );

    // 4. Non-finite shift is refused cleanly.
    let mut bad_shift = doc_scene();
    if let rendom_layout::ShotCamera::Single(ref mut cam) = bad_shift.shots[0].camera {
        cam.shift = [f32::NAN, 0.0];
    }
    let err = solve(&bad_shift, &time.strikes).unwrap_err();
    assert_eq!(err.code, "camera.no_answer");
}

/// An operator of the film moves the banner until 1 s: only the card knows its place until then.
#[test]
fn a_place_known_only_on_the_card_shows_in_probe_and_find() {
    use rendom_layout::{FindQuery, NearFilter, find_in_scene};
    let text = r#"{
      "schema": "rendom.scene/1", "name": "gusts", "frame": [1080, 1920], "seed": 1,
      "film": {"operators": [{"name": "gust", "about": "pushes", "file": "gust.slang",
        "reads": [{"name": "place", "kind": "vec3"}], "writes": [{"name": "place", "kind": "vec3"}], "parameters": {}}]},
      "looks": {"cloth": {"kind": "material.plain"}},
      "objects": [
        {"name": "post", "class": "wall", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "cloth"},
        {"name": "banner", "class": "wall", "size": [1, 1, 1], "at": [0, 0, 1.5], "look": "cloth",
         "build": {"kind": "solid", "operators": [{"name": "blow", "operator": "gust"},
           {"name": "calm", "operator": "stop", "inputs": ["blow"], "set": {"at": 1}}]}}],
      "groups": [{"name": "both", "members": ["post", "banner"]}],
      "shots": [{"name": "all", "from": 0, "to": 2,
        "camera": [{"at": 0, "pos": [0, -12, 1], "target": [0, 0, 1], "vfov": 40}]}]
    }"#;
    let scene = Scene::read("gusts.json", text).unwrap();
    let strikes = Strikes::default();
    let names = |names: &[Name]| names.iter().map(Name::to_string).collect::<Vec<_>>();
    let probe = |tick| {
        let targets = ["post", "banner", "both"];
        rendom_layout::probe_scene_at(&scene, &strikes, Tick(tick), None, None, &targets).unwrap()
    };
    let early = probe(0);
    let of = |name: &str| &early[&Name::new(name).unwrap()];
    assert_eq!(of("post").in_frame, InFrame::Yes);
    for name in ["post", "banner", "both"] {
        assert_eq!(names(&of(name).known_only_on_the_card), ["banner"], "{name}");
    }
    for name in ["banner", "both"] {
        assert_eq!(of(name).in_frame, InFrame::Unknown, "{name}");
        assert_eq!(of(name).null_because, "known only on the card");
    }
    let late = probe(48_000);
    let banner = &late[&Name::new("banner").unwrap()];
    assert_eq!(banner.in_frame, InFrame::Yes);
    assert_eq!(banner.stands_on, Some(Name::new("post").unwrap()));
    assert!(banner.known_only_on_the_card.is_empty());

    // Over the whole shot the worst moment is one that somebody can judge.
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(96_000),
        strikes: strikes.clone(),
    };
    let range =
        rendom_layout::probe_scene_range(&scene, &time, Tick(0), Tick(96_000), &["banner"]);
    let range = &range.unwrap()[&Name::new("banner").unwrap()];
    assert_eq!((range.unknown_frames, range.bad_frames, range.total_frames), (24, 0, 48));
    assert_eq!(range.worst.in_frame, InFrame::Yes);

    let near = |of: &str| FindQuery {
        near: Some(NearFilter {
            of: Name::new(of).unwrap(),
            within_m: 5.0,
            at: Some(When::tick(Tick(0))),
        }),
        ..Default::default()
    };
    let in_frame = FindQuery {
        in_frame_at: Some(When::tick(Tick(0))),
        ..Default::default()
    };
    let seen = find_in_scene(&scene, &strikes, &in_frame).unwrap();
    assert_eq!(names(&seen.names), ["post"]);
    assert_eq!(names(&seen.known_only_on_the_card), ["banner"]);
    let around = find_in_scene(&scene, &strikes, &near("post")).unwrap();
    assert_eq!(names(&around.known_only_on_the_card), ["banner"]);
    // Whoever asks from this very place cannot be answered.
    let from = find_in_scene(&scene, &strikes, &near("banner")).unwrap_err();
    assert_eq!(from.code, "operator.no_cpu_version");
}

#[test]
fn probe_reads_the_same_box_as_the_snapshot() {
    use rendom_core::{Column, Digest, Table};
    use rendom_scene::{Draft, Performance, Performed, SceneId};
    use std::{path::Path, sync::Arc};

    let scene = Scene::read("scene.json", include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
    let time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
    let name = Name::new("still_box").unwrap();
    let shot = scene.shots[0].name.clone();
    let id = SceneId { rev: 1, digest: Digest::of(b"probe rows") };
    let snapshot = Draft::new(id, scene, time, Path::new(".")).unwrap()
        .finish(Performance { of: id, shots: BTreeMap::new() }, Strikes::default()).unwrap();
    let places = [[-0.8, 0.6, 0.7], [-0.5, 0.6, 0.7]];
    let table = Table::default()
        .with("place", Column::Vec3(places.to_vec()))
        .with("turn", Column::Turn(vec![UPRIGHT; 2]))
        .with("scale", Column::Vec3(vec![[1.0; 3]; 2]));
    let rows = Performed { first: Tick(0), known: Tick(400), end: None,
        bodies: BTreeMap::from([(name.clone(), table)]), channels: BTreeMap::new(),
        events: Table::default(), events_since: Tick(0),
    };
    let snapshot = snapshot.with_rows(Arc::new(Performance { of: id, shots: BTreeMap::from([(shot, Arc::new(rows))]) })).unwrap();
    let film = snapshot.film();
    let tick = Tick(200);
    let probe = rendom_layout::probe_film_range(film, None, tick, tick + Tick(1),
        &[name.as_str()], None).unwrap();
    let state = film.state_at(tick).unwrap();
    let own = state.object(name.as_str()).unwrap().space().unwrap();
    assert!((own.middle[0] + 0.65).abs() < 1e-6);
    let expected = project_boxes_camera(&[own], &state.camera, film.scene.frame[0] as f32 / film.scene.frame[1] as f32);
    assert_eq!(probe[&name].worst.screen, expected);
}
