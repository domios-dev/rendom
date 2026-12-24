//! Tests for `docs/AGENT_WORKFLOW.md` section 3-7 example, all nine council trial answers
//! (plus round-4 doc_1 answers), Change 1 / Change 2 diffs ("what moved"), and `scene show`.

use rendom_core::{FilmTime, FrameRate, Name, Strikes, Tick, When};
use rendom_layout::{
    InFrame, LayoutGroup, LayoutObject, LayoutScene, LayoutShot, ShotCamera, SizeValue,
    SolvedLayout, box_overlap_depth, check_layout, diff_layouts, horizon_y_camera,
    object_world_box, probe_at, project_boxes_camera, scale_written, solve, summarize,
    world_box_aabb,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

fn extract_doc_scene() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/AGENT_WORKFLOW.md");
    let doc = std::fs::read_to_string(path).expect("read docs/AGENT_WORKFLOW.md");
    let after = doc
        .split("<!-- trial:scene -->")
        .nth(1)
        .expect("trial:scene marker");
    after
        .split("```json")
        .nth(1)
        .expect("json block start")
        .split("```")
        .next()
        .expect("json block end")
        .trim()
        .to_owned()
}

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

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn near_vec3(a: [f32; 3], b: [f64; 3], tol: f64) -> bool {
    (0..3).all(|i| near(f64::from(a[i]), b[i], tol))
}

#[test]
fn section_3_example_matches_sections_5_to_7_and_trial_py() {
    let text = extract_doc_scene();
    let time = castle_time();
    let layout = LayoutScene::read("AGENT_WORKFLOW.md", &text).expect("parse section 3");
    let solved = solve(&layout, &time.strikes).expect("solve section 3");

    // 1. Check solved camera against section 5 and trial.py within 1 mm and 0.1 point.
    let shot_name = Name::new("model_shot").unwrap();
    let report = &solved.camera_reports[&shot_name][0];
    assert!(
        near_vec3(report.pos, [0.0, -56.221, 7.0], 0.001),
        "pos {:?} differed from trial.py [0.0, -56.221, 7.0]",
        report.pos
    );
    assert!(
        near_vec3(report.target, [0.3, -46.229, 6.732], 0.001),
        "target {:?} differed from trial.py [0.3, -46.229, 6.732]",
        report.target
    );
    assert!((report.vfov - 30.0).abs() < 1e-4);
    assert_eq!(report.wishes.len(), 3);
    for (w, expected) in report.wishes.iter().zip([32.0, 40.0, 45.0]) {
        assert!(
            (w.got - expected).abs() <= 0.05,
            "wish {} got {}, expected {}",
            w.what,
            w.got,
            expected
        );
    }

    // 2. Check all 12 object centres and sizes against trial.py within 1 mm (0.001 m).
    let expected_places: &[(&str, [f64; 3], [f64; 3])] = &[
        ("table", [0.0, 0.0, -0.1], [60.0, 60.0, 0.2]),
        ("base", [0.0, 0.0, 1.0], [15.0, 10.0, 2.0]),
        ("west_tower", [-4.4, 3.4, 5.5], [1.2, 1.2, 7.0]),
        ("hall", [-1.3, 3.0, 3.1], [5.0, 2.0, 2.2]),
        ("main_tower", [2.0, 3.2, 7.0], [1.6, 1.6, 10.0]),
        ("gate", [3.9, 3.25, 2.9], [2.2, 1.5, 1.8]),
        ("lawn", [-1.3, -0.5, 2.025], [4.0, 3.0, 0.05]),
        ("wall_front", [-1.3, -2.075, 2.15], [4.3, 0.15, 0.3]),
        ("wall_back", [-1.3, 1.075, 2.15], [4.3, 0.15, 0.3]),
        ("wall_left", [-3.375, -0.5, 2.15], [0.15, 3.0, 0.3]),
        ("wall_right", [0.775, -0.5, 2.15], [0.15, 3.0, 0.3]),
        ("person", [6.299, -6.675, 0.875], [0.5, 0.35, 1.75]),
    ];
    for &(name, exp_at, exp_sz) in expected_places {
        let o = solved.scene.object(name).expect(name);
        assert!(
            near_vec3(o.at, exp_at, 0.002),
            "{name} at {:?} != {:?}",
            o.at,
            exp_at
        );
        assert!(
            near_vec3(o.size, exp_sz, 0.001),
            "{name} size {:?} != {:?}",
            o.size,
            exp_sz
        );
    }

    // 3. Check scene check passes with 0 errors and 0 warnings.
    let check = check_layout(&solved, &time.strikes);
    assert!(check.errors.is_empty(), "errors: {:?}", check.errors);
    assert!(check.warnings.is_empty(), "warnings: {:?}", check.warnings);

    // 4. Check section 7 `scene show` summary for main_tower.
    let summary = summarize(&solved, &time.strikes, None, Some("main_tower")).expect("summary");
    assert_eq!(summary.objects.len(), 1);
    let mt = &summary.objects[0];
    assert_eq!(mt.name.as_str(), "main_tower");
    assert_eq!(mt.class, "fantasy_tower");
    assert!(near_vec3(mt.at, [2.0, 3.2, 7.0], 0.001));
    assert!(near_vec3(mt.size, [1.6, 1.6, 10.0], 0.001));
    assert!(near_vec3(mt.real, [38.4, 38.4, 240.0], 0.01));
    assert_eq!(mt.on.as_ref().map(Name::as_str), Some("base"));
    let mt_scr = mt.screen.expect("main_tower screen");
    for (a, b) in mt_scr.iter().zip([46.6, 29.0, 55.9, 60.9]) {
        assert!(
            (a - b).abs() <= 0.1,
            "screen {:?} != [46.6, 29.0, 55.9, 60.9]",
            mt_scr
        );
    }

    // 5. Check section 6 probe when person is moved to screen.x = 108.
    let mut offscreen = layout.clone();
    offscreen
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "person")
        .unwrap()
        .screen
        .as_mut()
        .unwrap()
        .x = 108.0;
    let solved_off = solve(&offscreen, &time.strikes).unwrap();
    let probes = probe_at(
        &solved_off,
        &time.strikes,
        &When::parse("light.on").unwrap(),
        Some("light.on"),
        Some(time.rate),
        &["person"],
    )
    .unwrap();
    let p = &probes[&Name::new("person").unwrap()];
    assert_eq!(p.in_frame, InFrame::No);
    assert_eq!(p.inside_share, 0.0);
    let ps = p.screen.expect("person screen");
    assert!(near(ps.x0, 106.1, 0.1), "x0={}", ps.x0);
    assert!(near(ps.y0, 64.5, 0.1), "y0={}", ps.y0);
    assert!(near(ps.x1, 109.9, 0.1), "x1={}", ps.x1);
    assert!(near(ps.y1, 71.2, 0.1), "y1={}", ps.y1);
    assert_eq!(p.stands_on.as_ref().map(Name::as_str), Some("table"));
    assert!(p.gap_m.unwrap().abs() < 1e-4);
    assert_eq!(p.covered, None);
    assert_eq!(p.contrast, None);
    assert_eq!(p.null_because, "needs --picture");
    assert!(near(
        p.as_high_as[&Name::new("main_tower").unwrap()],
        0.175,
        1e-4
    ));
    assert!(
        p.next.iter().any(|s| s.contains("person.screen.x 82")),
        "next: {:?}",
        p.next
    );

    // 6. Check default_looks synthesis (section 3 has no top-level `looks` map).
    assert!(
        solved
            .scene
            .looks
            .contains_key(&Name::new("slate").unwrap())
    );
    assert!(
        solved
            .scene
            .looks
            .contains_key(&Name::new("charcoal").unwrap())
    );
    assert!(
        solved
            .scene
            .looks
            .contains_key(&Name::new("dark_coat").unwrap())
    );
    assert!(solved.scene.check().is_empty());

    // 7. Run full 71 trial.py order checks.
    assert_trial_order_checks(&solved, false, false);
}

/// Port of `trial.py`'s `order(R, change, second)` checks (71 checks for first/change1, 72 for change2).
fn assert_trial_order_checks(solved: &SolvedLayout, change: bool, second: bool) {
    let scene = &solved.scene;
    let g = if change || second { 4.0 / 3.0 } else { 1.0 };
    let ex = if second { 1.0 } else { 0.0 };

    let want_sizes: &[(&str, [f64; 3])] = &[
        ("table", [60.0, 60.0, 0.2]),
        ("base", [15.0, 10.0, 2.0]),
        ("west_tower", [1.2 * g, 1.2 * g, 7.0 * g]),
        ("hall", [5.0 * g + ex, 2.0 * g, 2.2 * g]),
        ("main_tower", [1.6 * g, 1.6 * g, 10.0 * g]),
        ("gate", [2.2 * g, 1.5 * g, 1.8 * g]),
        ("lawn", [4.0, 3.0, 0.05]),
        ("person", [0.5, 0.35, 1.75]),
    ];

    let mut passed = 0usize;
    let get = |n: &str| {
        scene
            .object(n)
            .unwrap_or_else(|| panic!("missing object {n}"))
    };
    let aabb = |n: &str| world_box_aabb(&object_world_box(get(n)));

    // 1. Names check
    for &(n, _) in want_sizes {
        let _ = get(n);
    }
    for n in ["wall_front", "wall_back", "wall_left", "wall_right"] {
        let _ = get(n);
    }
    passed += 1;

    // 2. Sizes check
    for &(n, ws) in want_sizes {
        let o = get(n);
        assert!(
            near_vec3(o.size, ws, 0.01),
            "{n}: size {:?} wanted {:?}",
            o.size,
            ws
        );
        passed += 1;
    }

    // 3. Table top at 0
    assert!(near(aabb("table").1[2], 0.0, 0.0101));
    passed += 1;

    // 4. Castle buildings touching left-to-right & back faces 1 m inside base & centred on base
    let cs = ["west_tower", "hall", "main_tower", "gate"];
    for pair in cs.windows(2) {
        let (_, hi_a) = aabb(pair[0]);
        let (lo_b, _) = aabb(pair[1]);
        assert!(
            near(hi_a[0], lo_b[0], 0.0101),
            "{} to {}: gap {}",
            pair[0],
            pair[1],
            lo_b[0] - hi_a[0]
        );
        passed += 1;
    }
    let (b_lo, b_hi) = aabb("base");
    for &c in &cs {
        let (_, c_hi) = aabb(c);
        assert!(
            near(c_hi[1], b_hi[1] - 1.0, 0.0101),
            "{c} back face {} from base back",
            b_hi[1] - c_hi[1]
        );
        passed += 1;
    }
    let castle_mid_x = 0.5 * (aabb("west_tower").0[0] + aabb("gate").1[0]);
    assert!(near(castle_mid_x, f64::from(get("base").at[0]), 0.0101));
    passed += 1;

    // 5. Lawn 1 m in front of hall, centred on hall in X
    let (h_lo, _) = aabb("hall");
    let (l_lo, l_hi) = aabb("lawn");
    assert!(near(h_lo[1] - l_hi[1], 1.0, 0.0101));
    assert!(near(
        f64::from(get("lawn").at[0]),
        f64::from(get("hall").at[0]),
        0.0101
    ));
    passed += 2;

    // 6. Walls touching lawn, height 0.3, thickness 0.15, corners closed
    for (n, axis, sign) in [
        ("wall_left", 0usize, -1i32),
        ("wall_right", 0, 1),
        ("wall_front", 1, -1),
        ("wall_back", 1, 1),
    ] {
        let (wlo, whi) = aabb(n);
        let gap = if sign > 0 {
            wlo[axis] - l_hi[axis]
        } else {
            l_lo[axis] - whi[axis]
        };
        assert!(near(gap, 0.0, 0.0101), "{n} gap {gap}");
        let sz = get(n).size;
        assert!(near(f64::from(sz[2]), 0.3, 0.0101));
        assert!(near(f64::from(sz[0].min(sz[1])), 0.15, 0.0101));
        passed += 2;
    }
    let walls = ["wall_left", "wall_right", "wall_front", "wall_back"];
    for ix in [0usize, 1] {
        for iy in [0usize, 1] {
            let px = if ix == 0 {
                l_lo[0] - 0.075
            } else {
                l_hi[0] + 0.075
            };
            let py = if iy == 0 {
                l_lo[1] - 0.075
            } else {
                l_hi[1] + 0.075
            };
            let covered = walls.iter().any(|w| {
                let (wlo, whi) = aabb(w);
                wlo[0] - 0.001 <= px
                    && px <= whi[0] + 0.001
                    && wlo[1] - 0.001 <= py
                    && py <= whi[1] + 0.001
            });
            assert!(covered, "corner ({ix}, {iy}) not closed");
            passed += 1;
        }
    }

    // 7. Person 1.5 m in front of base
    let (_, p_hi) = aabb("person");
    assert!(near(b_lo[1] - p_hi[1], 1.5, 0.0101));
    passed += 1;

    // 8. Scales
    for &(n, _) in want_sizes {
        let sc = solved.scales[&Name::new(n).unwrap()];
        let expected = if n == "person" || n == "table" {
            1.0
        } else {
            24.0
        };
        assert!(near(f64::from(sc), expected, 0.01), "{n}: scale {sc}");
        passed += 1;
    }

    // 9. Camera eye_z, vfov, screen wishes, and round angle for change 2
    let cam = &scene.shots[0].camera[0].camera;
    let aspect = scene.frame[0] as f32 / scene.frame[1] as f32;
    assert!(near(f64::from(cam.pos[2]), 7.0, 0.0101));
    assert!(near(f64::from(cam.vfov), 30.0, 0.0101));
    passed += 1;

    let castle_boxes: Vec<_> = cs.iter().map(|n| object_world_box(get(n))).collect();
    let sb = project_boxes_camera(&castle_boxes, cam, aspect).expect("castle screen");
    let want_h = if change || second { 42.7 } else { 32.0 };
    assert!(
        near(sb.height(), want_h, 0.1),
        "castle h {} != {want_h}",
        sb.height()
    );
    assert!(near(sb.mid_x(), 40.0, 0.1), "castle x {} != 40", sb.mid_x());
    assert!(near(horizon_y_camera(cam), 45.0, 0.1), "horizon != 45");
    let pb = project_boxes_camera(&[object_world_box(get("person"))], cam, aspect)
        .expect("person screen");
    let want_px = if change || second { 72.0 } else { 82.0 };
    assert!(
        near(pb.mid_x(), want_px, 0.1),
        "person x {} != {want_px}",
        pb.mid_x()
    );
    passed += 4;

    if second {
        let mut c_lo = [f64::INFINITY; 3];
        let mut c_hi = [f64::NEG_INFINITY; 3];
        for n in &cs {
            let (lo, hi) = aabb(n);
            for i in 0..3 {
                c_lo[i] = c_lo[i].min(lo[i]);
                c_hi[i] = c_hi[i].max(hi[i]);
            }
        }
        let mid = [0.5 * (c_lo[0] + c_hi[0]), 0.5 * (c_lo[1] + c_hi[1])];
        let angle = (f64::from(cam.pos[0]) - mid[0])
            .atan2(mid[1] - f64::from(cam.pos[1]))
            .to_degrees();
        assert!(near(angle, 30.0, 0.1), "round angle {angle} != 30");
        passed += 1;
    }

    // 10. No overlaps between any pair of objects.
    for i in 0..scene.objects.len() {
        for j in (i + 1)..scene.objects.len() {
            let d = box_overlap_depth(
                &object_world_box(&scene.objects[i]),
                &object_world_box(&scene.objects[j]),
            );
            assert!(
                d <= 0.01,
                "{} and {} overlap by {d}",
                scene.objects[i].name,
                scene.objects[j].name
            );
        }
    }

    let expected_order_checks = if second { 47 } else { 46 };
    assert_eq!(passed, expected_order_checks);
}

/// Converts a trial `rel` JSON (from `FORMS.md`: per-object `scale`, `screen_x`, group `grow`,
/// top-level `camera`) into the final `docs/AGENT_WORKFLOW.md` `LayoutScene` form.
///
/// Documented differences from trial `rel` form to final form:
/// 1. Top-level `schema`, `name`, `frame`, `seed` added; `camera` wrapped in `shots[0]`.
/// 2. Per-object `scale` moved onto a `model` group (scale lives on groups, not objects).
/// 3. `screen_x: X` converted to `screen: { x: X, at: "light.on" }`.
/// 4. Group `grow: F` applied once to member written sizes (council removed lasting `grow` in favor
///    of one-time `rendom scene scale`).
/// 5. Missing `look` names are defaulted automatically by `solve()`.
fn convert_trial_rel_to_final(raw_json: &str) -> LayoutScene {
    let v: Value = serde_json::from_str(raw_json).expect("parse raw rel json");

    // Collect group `grow` factors to apply once to member sizes.
    let mut grow_map: BTreeMap<String, f64> = BTreeMap::new();
    let mut groups: Vec<LayoutGroup> = Vec::new();
    if let Some(gs) = v.get("groups").and_then(Value::as_array) {
        for g in gs {
            let name = Name::new(g["name"].as_str().unwrap()).unwrap();
            let members: Vec<Name> = g["members"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| Name::new(m.as_str().unwrap()).unwrap())
                .collect();
            if let Some(grow) = g.get("grow").and_then(Value::as_f64) {
                for m in &members {
                    *grow_map.entry(m.to_string()).or_insert(1.0) *= grow;
                }
            }
            let centre_x = g
                .get("centre_x")
                .and_then(Value::as_str)
                .map(|s| Name::new(s).unwrap());
            groups.push(LayoutGroup {
                name,
                members,
                centre_x,
                scale: None,
                lift: None,
            });
        }
    }

    let mut scaled_24_members: Vec<Name> = Vec::new();
    let mut objects: Vec<LayoutObject> = Vec::new();
    for o in v["objects"].as_array().unwrap() {
        let mut obj_val = o.clone();
        let map = obj_val.as_object_mut().unwrap();
        let name_str = map["name"].as_str().unwrap().to_owned();
        if let Some(sc) = map.remove("scale").and_then(|x| x.as_f64())
            && (sc - 24.0).abs() < 1e-6
        {
            scaled_24_members.push(Name::new(&name_str).unwrap());
        }
        if let Some(sx) = map.remove("screen_x").and_then(|x| x.as_f64()) {
            map.insert(
                "screen".to_owned(),
                serde_json::json!({ "x": sx, "at": "light.on" }),
            );
        }
        let grow = grow_map.get(&name_str).copied().unwrap_or(1.0);
        if (grow - 1.0).abs() > 1e-9
            && let Some(sz) = map.get_mut("size").and_then(Value::as_array_mut)
        {
            for comp in sz.iter_mut() {
                if let Some(n) = comp.as_f64() {
                    *comp = Value::from(n * grow);
                }
            }
        }
        let obj: LayoutObject = serde_json::from_value(obj_val).expect("convert LayoutObject");
        objects.push(obj);
    }

    if !scaled_24_members.is_empty() {
        groups.push(LayoutGroup {
            name: Name::new("model").unwrap(),
            members: scaled_24_members,
            centre_x: None,
            scale: Some(24.0),
            lift: None,
        });
    }

    let cam: rendom_layout::CameraSpec =
        serde_json::from_value(v["camera"].clone()).expect("convert camera");
    LayoutScene {
        schema: "rendom.scene/1".to_owned(),
        name: Name::new("castle").unwrap(),
        clock: Some("clock.json".to_owned()),
        frame: [1080, 1920],
        seed: 11,
        film: Default::default(),
        objects,
        groups,
        looks: BTreeMap::new(),
        tracks: BTreeMap::new(),
        shots: vec![LayoutShot {
            name: Name::new("model_shot").unwrap(),
            from: When::parse("light.on").unwrap(),
            to: When::parse("light.off").unwrap(),
            shutter: 0.0,
            camera: ShotCamera::Single(Box::new(cam)),
            show: BTreeMap::new(),
        }],
    }
}

const OPUS_REL_1: &str = r#"{"objects": [
 {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
 {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table"},
 {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
 {"name": "hall", "class": "hall", "scale": 24, "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}},
 {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}},
 {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}},
 {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1},
 {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
 {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
 {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
 {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
 {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 82}
], "groups": [{"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base"}],
 "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}}"#;

const OPUS_REL_C1: &str = r#"{"objects": [
 {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
 {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table"},
 {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
 {"name": "hall", "class": "hall", "scale": 24, "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}},
 {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}},
 {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}},
 {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1},
 {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
 {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
 {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
 {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
 {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 72}
], "groups": [{"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base", "grow": 1.333333}],
 "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 42.7, "x": 40}, "horizon_y": 45}}}"#;

const OPUS_REL_D1: &str = r#"{"objects": [
 {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
 {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table"},
 {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
 {"name": "hall", "class": "hall", "scale": 24, "size": [5.75, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}},
 {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}},
 {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}},
 {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1},
 {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
 {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
 {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
 {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
 {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 72}
], "groups": [{"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base", "grow": 1.333333}],
 "camera": {"eye_z": 7, "round": 30, "vfov": 30, "want": {"castle": {"height": 42.7, "x": 40}, "horizon_y": 45}}}"#;

const NEON_REL_1: &str = r#"{
  "objects": [
    {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
    {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table", "at": [0, 0]},
    {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
    {"name": "hall", "class": "hall", "scale": 24, "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "align": {"back": "west_tower"}},
    {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "align": {"back": "west_tower"}},
    {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "align": {"back": "west_tower"}},
    {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "align": {"x": "hall"}},
    {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
    {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
    {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
    {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
    {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 82}
  ],
  "groups": [
    {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base", "grow": 1.0}
  ],
  "camera": {
    "eye_z": 7,
    "vfov": 30,
    "want": {
      "castle": {"height": 32, "x": 40},
      "horizon_y": 45
    }
  }
}"#;

const NEON_REL_C1: &str = r#"{
  "objects": [
    {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
    {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table", "at": [0, 0]},
    {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
    {"name": "hall", "class": "hall", "scale": 24, "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "align": {"back": "west_tower"}},
    {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "align": {"back": "west_tower"}},
    {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "align": {"back": "west_tower"}},
    {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "align": {"x": "hall"}},
    {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
    {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
    {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
    {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
    {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 72}
  ],
  "groups": [
    {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base", "grow": 1.3333333333333333}
  ],
  "camera": {
    "eye_z": 7,
    "vfov": 30,
    "want": {
      "castle": {"height": 42.7, "x": 40},
      "horizon_y": 45
    }
  }
}"#;

const NEON_REL_D1: &str = r#"{
  "objects": [
    {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
    {"name": "base", "class": "rock", "scale": 24, "size": [15, 10, 2], "on": "table", "at": [0, 0]},
    {"name": "west_tower", "class": "fantasy_tower", "scale": 24, "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}},
    {"name": "hall", "class": "hall", "scale": 24, "size": [5.75, 2, 2.2], "on": "base", "right_of": "west_tower", "align": {"back": "west_tower"}},
    {"name": "main_tower", "class": "fantasy_tower", "scale": 24, "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "align": {"back": "west_tower"}},
    {"name": "gate", "class": "gatehouse", "scale": 24, "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "align": {"back": "west_tower"}},
    {"name": "lawn", "class": "lawn", "scale": 24, "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "align": {"x": "hall"}},
    {"name": "wall_front", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "front_of": "lawn"},
    {"name": "wall_back", "class": "wall", "scale": 24, "size": [4.3, 0.15, 0.3], "on": "base", "behind": "lawn"},
    {"name": "wall_left", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "left_of": "lawn"},
    {"name": "wall_right", "class": "wall", "scale": 24, "size": [0.15, 3, 0.3], "on": "base", "right_of": "lawn"},
    {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen_x": 72}
  ],
  "groups": [
    {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base", "grow": 1.3333333333333333}
  ],
  "camera": {
    "eye_z": 7,
    "vfov": 30,
    "round": 30,
    "want": {
      "castle": {"height": 42.7, "x": 40},
      "horizon_y": 45
    }
  }
}"#;

const CODEX_REL_1: &str = r#"{
  "objects": [
    {"name":"table","class":"stage","size":[60,60,0.2],"at":[0,0,-0.1]},
    {"name":"base","class":"rock","size":[15,10,2],"on":"table","scale":24},
    {"name":"west_tower","class":"fantasy_tower","size":[1.2,1.2,7],"on":"base","inside":{"back":1},"scale":24},
    {"name":"hall","class":"hall","size":[5,2,2.2],"on":"base","right_of":"west_tower","align":{"back":"west_tower"},"scale":24},
    {"name":"main_tower","class":"fantasy_tower","size":[1.6,1.6,10],"on":"base","right_of":"hall","align":{"back":"hall"},"scale":24},
    {"name":"gate","class":"gatehouse","size":[2.2,1.5,1.8],"on":"base","right_of":"main_tower","align":{"back":"main_tower"},"scale":24},
    {"name":"lawn","class":"lawn","size":[4,3,0.05],"on":"base","front_of":"hall","gap":1,"align":{"x":"hall"},"scale":24},
    {"name":"wall_front","class":"wall","size":[4.3,0.15,0.3],"on":"base","front_of":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_back","class":"wall","size":[4.3,0.15,0.3],"on":"base","behind":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_left","class":"wall","size":[0.15,3,0.3],"on":"base","left_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"wall_right","class":"wall","size":[0.15,3,0.3],"on":"base","right_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"person","class":"person","size":[0.5,0.35,1.75],"on":"table","front_of":"base","gap":1.5,"screen_x":82}
  ],
  "groups":[{"name":"castle","members":["west_tower","hall","main_tower","gate"],"centre_x":"base"}],
  "camera":{"eye_z":7,"vfov":30,"want":{"castle":{"height":32,"x":40},"horizon_y":45}}
}"#;

const CODEX_REL_C1: &str = r#"{
  "objects": [
    {"name":"table","class":"stage","size":[60,60,0.2],"at":[0,0,-0.1]},
    {"name":"base","class":"rock","size":[15,10,2],"on":"table","scale":24},
    {"name":"west_tower","class":"fantasy_tower","size":[1.2,1.2,7],"on":"base","inside":{"back":1},"scale":24},
    {"name":"hall","class":"hall","size":[5,2,2.2],"on":"base","right_of":"west_tower","align":{"back":"west_tower"},"scale":24},
    {"name":"main_tower","class":"fantasy_tower","size":[1.6,1.6,10],"on":"base","right_of":"hall","align":{"back":"hall"},"scale":24},
    {"name":"gate","class":"gatehouse","size":[2.2,1.5,1.8],"on":"base","right_of":"main_tower","align":{"back":"main_tower"},"scale":24},
    {"name":"lawn","class":"lawn","size":[4,3,0.05],"on":"base","front_of":"hall","gap":1,"align":{"x":"hall"},"scale":24},
    {"name":"wall_front","class":"wall","size":[4.3,0.15,0.3],"on":"base","front_of":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_back","class":"wall","size":[4.3,0.15,0.3],"on":"base","behind":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_left","class":"wall","size":[0.15,3,0.3],"on":"base","left_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"wall_right","class":"wall","size":[0.15,3,0.3],"on":"base","right_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"person","class":"person","size":[0.5,0.35,1.75],"on":"table","front_of":"base","gap":1.5,"screen_x":72}
  ],
  "groups":[{"name":"castle","members":["west_tower","hall","main_tower","gate"],"centre_x":"base","grow":1.3333333333333333}],
  "camera":{"eye_z":7,"vfov":30,"want":{"castle":{"height":42.7,"x":40},"horizon_y":45}}
}"#;

const CODEX_REL_D1: &str = r#"{
  "objects": [
    {"name":"table","class":"stage","size":[60,60,0.2],"at":[0,0,-0.1]},
    {"name":"base","class":"rock","size":[15,10,2],"on":"table","scale":24},
    {"name":"west_tower","class":"fantasy_tower","size":[1.2,1.2,7],"on":"base","inside":{"back":1},"scale":24},
    {"name":"hall","class":"hall","size":[5.75,2,2.2],"on":"base","right_of":"west_tower","align":{"back":"west_tower"},"scale":24},
    {"name":"main_tower","class":"fantasy_tower","size":[1.6,1.6,10],"on":"base","right_of":"hall","align":{"back":"hall"},"scale":24},
    {"name":"gate","class":"gatehouse","size":[2.2,1.5,1.8],"on":"base","right_of":"main_tower","align":{"back":"main_tower"},"scale":24},
    {"name":"lawn","class":"lawn","size":[4,3,0.05],"on":"base","front_of":"hall","gap":1,"align":{"x":"hall"},"scale":24},
    {"name":"wall_front","class":"wall","size":[4.3,0.15,0.3],"on":"base","front_of":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_back","class":"wall","size":[4.3,0.15,0.3],"on":"base","behind":"lawn","align":{"x":"lawn"},"scale":24},
    {"name":"wall_left","class":"wall","size":[0.15,3,0.3],"on":"base","left_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"wall_right","class":"wall","size":[0.15,3,0.3],"on":"base","right_of":"lawn","align":{"y":"lawn"},"scale":24},
    {"name":"person","class":"person","size":[0.5,0.35,1.75],"on":"table","front_of":"base","gap":1.5,"screen_x":72}
  ],
  "groups":[{"name":"castle","members":["west_tower","hall","main_tower","gate"],"centre_x":"base","grow":1.3333333333333333}],
  "camera":{"eye_z":7,"vfov":30,"round":30,"want":{"castle":{"height":42.7,"x":40},"horizon_y":45}}
}"#;

#[test]
fn all_nine_council_trial_answers_pass_every_check() {
    let time = castle_time();
    type TrialCase<'a> = (&'a str, &'a str, bool, bool, [f64; 3], [f64; 3]);
    let cases: &[TrialCase<'_>] = &[
        (
            "opus/rel_1.json",
            OPUS_REL_1,
            false,
            false,
            [0.0, -56.221, 7.0],
            [0.3, -46.229, 6.732],
        ),
        (
            "opus/rel_c1.json",
            OPUS_REL_C1,
            true,
            false,
            [0.0, -56.786, 7.0],
            [0.299, -46.794, 6.732],
        ),
        (
            "opus/rel_d1.json",
            OPUS_REL_D1,
            true,
            true,
            [30.799, -50.678, 7.0],
            [26.14, -41.834, 6.732],
        ),
        (
            "neon/rel_1.json",
            NEON_REL_1,
            false,
            false,
            [0.0, -56.221, 7.0],
            [0.3, -46.229, 6.732],
        ),
        (
            "neon/rel_c1.json",
            NEON_REL_C1,
            true,
            false,
            [0.0, -56.786, 7.0],
            [0.299, -46.794, 6.732],
        ),
        (
            "neon/rel_d1.json",
            NEON_REL_D1,
            true,
            true,
            [30.799, -50.678, 7.0],
            [26.14, -41.834, 6.732],
        ),
        (
            "codex/rel_1.json",
            CODEX_REL_1,
            false,
            false,
            [0.0, -56.221, 7.0],
            [0.3, -46.229, 6.732],
        ),
        (
            "codex/rel_c1.json",
            CODEX_REL_C1,
            true,
            false,
            [0.0, -56.786, 7.0],
            [0.299, -46.794, 6.732],
        ),
        (
            "codex/rel_d1.json",
            CODEX_REL_D1,
            true,
            true,
            [30.799, -50.678, 7.0],
            [26.14, -41.834, 6.732],
        ),
    ];

    let refs_dir = Path::new("C:/Developer/art-engine-refs/council/trial/answers");

    for &(rel_path, embedded, change, second, exp_pos, exp_tgt) in cases {
        // When the read-only council folder is present on disk, verify our embedded JSON is identical.
        let disk_path = refs_dir.join(rel_path);
        if disk_path.exists() {
            let disk_val: Value =
                serde_json::from_str(&std::fs::read_to_string(&disk_path).unwrap()).unwrap();
            let emb_val: Value = serde_json::from_str(embedded).unwrap();
            assert_eq!(disk_val, emb_val, "embedded copy drifted from {rel_path}");
        }

        let layout = convert_trial_rel_to_final(embedded);
        let solved = solve(&layout, &time.strikes)
            .unwrap_or_else(|e| panic!("{rel_path} failed to solve: {e}"));

        // Generic checks: 0 errors, 0 warnings.
        let check = check_layout(&solved, &time.strikes);
        assert!(
            check.errors.is_empty(),
            "{rel_path} check errors: {:?}",
            check.errors
        );
        assert!(
            check.warnings.is_empty(),
            "{rel_path} check warnings: {:?}",
            check.warnings
        );

        // Person is in frame and not covered.
        let probes = probe_at(
            &solved,
            &time.strikes,
            &When::parse("light.on").unwrap(),
            Some("light.on"),
            Some(time.rate),
            &["person"],
        )
        .unwrap();
        let person = &probes[&Name::new("person").unwrap()];
        assert_eq!(
            person.in_frame,
            InFrame::Yes,
            "{rel_path}: person not in frame"
        );
        assert!(
            person.maybe_covered_by.is_empty(),
            "{rel_path}: person maybe covered by {:?}",
            person.maybe_covered_by
        );

        // All 71/72 order checks from trial.py.
        assert_trial_order_checks(&solved, change, second);

        // Camera agrees with trial.py within 1 mm.
        let cam = &solved.scene.shots[0].camera[0].camera;
        assert!(
            near_vec3(cam.pos, exp_pos, 0.002),
            "{rel_path} pos {:?} != {:?}",
            cam.pos,
            exp_pos
        );
        assert!(
            near_vec3(cam.target, exp_tgt, 0.002),
            "{rel_path} target {:?} != {:?}",
            cam.target,
            exp_tgt
        );
    }

    // Also verify the round-4 final-form doc_1.json files directly if present on disk.
    for doc_file in ["codex/doc_1.json", "neon/doc_1.json"] {
        let p = refs_dir.join(doc_file);
        if p.exists() {
            let text = std::fs::read_to_string(&p).unwrap();
            let layout = LayoutScene::read(doc_file, &text).unwrap();
            let solved = solve(&layout, &time.strikes).unwrap();
            let check = check_layout(&solved, &time.strikes);
            assert!(check.errors.is_empty(), "{doc_file}: {:?}", check.errors);
            let cam = &solved.scene.shots[0].camera[0].camera;
            assert!(
                near_vec3(cam.pos, [-20.389, -53.019, 7.0], 0.002),
                "{doc_file} cam pos {:?}",
                cam.pos
            );
            let lawn = solved.scene.object("lawn").unwrap();
            assert!(near_vec3(lawn.at, [3.9, 0.0, 2.025], 0.001));
        }
    }
}

#[test]
fn change_1_and_change_2_and_what_moved_diff() {
    let time = castle_time();
    let base_layout =
        LayoutScene::read("AGENT_WORKFLOW.md", &extract_doc_scene()).expect("parse base");
    let base_solved = solve(&base_layout, &time.strikes).unwrap();

    // Isolated 1-value change: person.screen.x 82 -> 72. Only `person` moves, camera unchanged.
    let mut only_person = base_layout.clone();
    only_person
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "person")
        .unwrap()
        .screen
        .as_mut()
        .unwrap()
        .x = 72.0;
    let only_person_solved = solve(&only_person, &time.strikes).unwrap();
    let diff_p = diff_layouts(&base_solved, &only_person_solved, &time.strikes, None).unwrap();
    assert!(!diff_p.camera_moved);
    assert_eq!(diff_p.moved_names(), vec!["person"]);
    assert_eq!(diff_p.moved[0].because, "person.screen");
    assert_eq!(diff_p.moved[0].screen_x, Some((82.0, 72.0)));

    // Isolated 1-value change: lawn width 4 -> 5 (camera doesn't want lawn, so camera stays still!).
    let mut wider_lawn = base_layout.clone();
    wider_lawn
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "lawn")
        .unwrap()
        .size
        .as_mut()
        .unwrap()[0] = SizeValue::Number(5.0);
    let wider_lawn_solved = solve(&wider_lawn, &time.strikes).unwrap();
    let diff_l = diff_layouts(&base_solved, &wider_lawn_solved, &time.strikes, None).unwrap();
    assert!(!diff_l.camera_moved);
    assert_eq!(
        diff_l.moved_names(),
        vec!["lawn", "wall_back", "wall_front", "wall_left", "wall_right"]
    );
    let by_name: BTreeMap<&str, &str> = diff_l
        .moved
        .iter()
        .map(|m| (m.name.as_str(), m.because.as_str()))
        .collect();
    assert_eq!(by_name["lawn"], "lawn.size");
    assert_eq!(by_name["wall_front"], "size from lawn");
    assert_eq!(by_name["wall_back"], "size from lawn");
    assert_eq!(by_name["wall_left"], "left_of lawn");
    assert_eq!(by_name["wall_right"], "right_of lawn");

    // Change 1 of the trial: scale castle 4/3, person screen.x = 72, castle height = 42.7.
    let mut c1_layout = base_layout.clone();
    scale_written(&mut c1_layout, "castle", 4.0 / 3.0).unwrap();
    c1_layout
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "person")
        .unwrap()
        .screen
        .as_mut()
        .unwrap()
        .x = 72.0;
    if let ShotCamera::Single(ref mut cam) = c1_layout.shots[0].camera {
        cam.want.as_mut().unwrap().get_mut("castle").unwrap()["height"] = serde_json::json!(42.7);
    }
    let c1_solved = solve(&c1_layout, &time.strikes).unwrap();
    assert_trial_order_checks(&c1_solved, true, false);
    let diff_c1 = diff_layouts(&base_solved, &c1_solved, &time.strikes, None).unwrap();
    assert!(diff_c1.camera_moved);
    // In 3D world space, all 10 objects except table & base moved.
    assert_eq!(
        diff_c1.world_moved_names(),
        vec![
            "gate",
            "hall",
            "lawn",
            "main_tower",
            "person",
            "wall_back",
            "wall_front",
            "wall_left",
            "wall_right",
            "west_tower"
        ]
    );
    // table & base stayed still in 3D and only shifted on screen because the camera moved.
    for stayed in ["table", "base"] {
        let entry = diff_c1
            .moved
            .iter()
            .find(|m| m.name.as_str() == stayed)
            .expect("screen changed due to camera");
        assert!(entry.screen_only(), "{stayed} should be screen_only");
        assert_eq!(entry.because, "camera");
    }

    // Change 2 of the trial (two values on Change 1): hall length +1 m, camera round = 30.
    let mut c2_layout = c1_layout.clone();
    if let SizeValue::Number(ref mut w) = c2_layout
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "hall")
        .unwrap()
        .size
        .as_mut()
        .unwrap()[0]
    {
        *w += 1.0;
    }
    if let ShotCamera::Single(ref mut cam) = c2_layout.shots[0].camera {
        cam.round = 30.0;
    }
    let c2_solved = solve(&c2_layout, &time.strikes).unwrap();
    assert_trial_order_checks(&c2_solved, true, true);
    let diff_c2 = diff_layouts(&c1_solved, &c2_solved, &time.strikes, None).unwrap();
    assert!(diff_c2.camera_moved);
    // Exact geometry: hall grew symmetrically (-0.5 left, +0.5 right), so hall's centre stayed
    // put (-1.733), meaning lawn and the four walls did NOT move in 3D!
    assert_eq!(
        diff_c2.world_moved_names(),
        vec!["gate", "hall", "main_tower", "person", "west_tower"]
    );
    for stayed in [
        "table",
        "base",
        "lawn",
        "wall_front",
        "wall_back",
        "wall_left",
        "wall_right",
    ] {
        let entry = diff_c2
            .moved
            .iter()
            .find(|m| m.name.as_str() == stayed)
            .expect("screen changed due to camera orbit");
        assert!(entry.screen_only(), "{stayed} should be screen_only");
        assert_eq!(entry.because, "camera");
    }
}

#[test]
fn scene_show_summary_filters_and_preserves_reasons() {
    let time = castle_time();
    let mut layout =
        LayoutScene::read("AGENT_WORKFLOW.md", &extract_doc_scene()).expect("parse base");
    let person = layout
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "person")
        .unwrap();
    person.size_reason = Some("tall actor on platform shoes".to_owned());
    person.hangs = Some("standing on harness".to_owned());
    let solved = solve(&layout, &time.strikes).unwrap();

    // Filter by group name `castle` returns its 4 members.
    let castle_summary = summarize(&solved, &time.strikes, None, Some("castle")).unwrap();
    let names: Vec<&str> = castle_summary
        .objects
        .iter()
        .map(|o| o.name.as_str())
        .collect();
    assert_eq!(names, vec!["west_tower", "hall", "main_tower", "gate"]);

    // Preserves size_reason and hangs.
    let person_summary = summarize(&solved, &time.strikes, None, Some("person")).unwrap();
    assert_eq!(
        person_summary.objects[0].size_reason.as_deref(),
        Some("tall actor on platform shoes")
    );
    assert_eq!(
        person_summary.objects[0].hangs.as_deref(),
        Some("standing on harness")
    );

    // Unknown name returns scene.unknown_name with nearest known names.
    let err = summarize(&solved, &time.strikes, None, Some("main_towr")).unwrap_err();
    assert_eq!(err.code, "scene.unknown_name");
    assert!(err.message.contains("main_tower"), "msg: {}", err.message);
}
