//! Tests for `docs/SCALE.md`: class table sync with documentation, all seven check codes,
//! five simultaneous faults reported at once, and the 8.2 m vs 1.75 m castle draft person.

use rendom_core::{FilmTime, FrameRate, Name, Strikes, Tick, When};
use rendom_layout::{
    CLASSES, CameraSpec, LayoutGroup, LayoutObject, LayoutScene, LayoutShot, ShotCamera,
    SizeValue, check_layout, lookup_class, solve,
};
use std::collections::BTreeMap;

fn base_time() -> FilmTime {
    let mut strikes = BTreeMap::new();
    strikes.insert(Name::new("light.on").unwrap(), Tick(38_400));
    strikes.insert(Name::new("light.off").unwrap(), Tick(206_400));
    FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(3_120_000),
        strikes: Strikes(strikes),
    }
}

fn minimal_valid_scene() -> LayoutScene {
    let text = r#"{
        "schema": "rendom.scene/1",
        "name": "test_scale",
        "frame": [1080, 1920],
        "seed": 1,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "charcoal"},
            {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "at": [0, 0], "look": "coat"}
        ],
        "groups": [],
        "shots": [
            {"name": "s1", "from": 0, "to": 2,
             "camera": {"pos": [0, -10, 1.5], "target": [0, 0, 1.0], "vfov": 30}}
        ]
    }"#;
    LayoutScene::read("minimal", text).unwrap()
}

/// Parses a range cell from `docs/SCALE.md`: `"any"`, `"same as height"`, `"up to N"`, `"A to B"`.
fn parse_doc_range(cell: &str, height: Option<(f64, f64)>) -> (Option<(f64, f64)>, bool) {
    let trimmed = cell.trim();
    let needs_reason = trimmed.contains("needs `size_reason`");
    let main = trimmed.split(',').next().unwrap().trim();
    if main == "any" {
        return (None, needs_reason);
    }
    if main == "same as height" {
        return (height, needs_reason);
    }
    if let Some(rest) = main.strip_prefix("up to ") {
        let hi: f64 = rest.trim().parse().expect("parse up to");
        return (Some((0.0, hi)), needs_reason);
    }
    let (a, b) = main
        .split_once(" to ")
        .unwrap_or_else(|| panic!("unexpected range cell: {cell:?}"));
    let lo: f64 = a.trim().parse().expect("parse lo");
    let hi: f64 = b.trim().parse().expect("parse hi");
    (Some((lo, hi)), needs_reason)
}

#[test]
fn class_table_matches_docs_scale_md() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/SCALE.md");
    let doc = std::fs::read_to_string(path).expect("read docs/SCALE.md");

    type DocClassRow = (
        String,
        Option<String>,
        Option<(f64, f64)>,
        Option<(f64, f64)>,
        bool,
    );
    let mut parsed: Vec<DocClassRow> = Vec::new();
    let mut in_table = false;
    for line in doc.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("| Class | Typical |") {
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        if trimmed.starts_with("|---") {
            continue;
        }
        if !trimmed.starts_with('|') {
            break;
        }
        let cols: Vec<&str> = trimmed
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        assert_eq!(cols.len(), 4, "expected 4 columns in row: {trimmed}");

        // Parse primary class name in backticks and optional alias after comma.
        let class_cell = cols[0];
        let name = class_cell
            .split('`')
            .nth(1)
            .unwrap_or_else(|| panic!("no backtick class in {class_cell:?}"))
            .to_owned();
        let after_tick = class_cell.split('`').nth(2).unwrap_or("").trim();
        let alias = after_tick
            .strip_prefix(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        let (height, _) = parse_doc_range(cols[2], None);
        let (side, needs_reason) = parse_doc_range(cols[3], height);
        parsed.push((name, alias, height, side, needs_reason));
    }

    assert_eq!(
        parsed.len(),
        CLASSES.len(),
        "docs/SCALE.md has {} classes, code has {}",
        parsed.len(),
        CLASSES.len()
    );

    for (doc_row, code_row) in parsed.iter().zip(CLASSES.iter()) {
        assert_eq!(doc_row.0, code_row.name, "class name mismatch");
        assert_eq!(doc_row.1.as_deref(), code_row.alias, "alias mismatch for {}", code_row.name);
        assert_eq!(doc_row.2, code_row.height, "height range mismatch for {}", code_row.name);
        assert_eq!(doc_row.3, code_row.side, "side range mismatch for {}", code_row.name);
        assert_eq!(doc_row.4, code_row.needs_reason, "needs_reason mismatch for {}", code_row.name);
    }

    // Verify alias lookup works too.
    assert_eq!(lookup_class("furniture").unwrap().name, "table_top");
}

#[test]
fn castle_draft_person_8_2m_refused_and_1_75m_passes() {
    let time = base_time();
    let mut scene = minimal_valid_scene();

    // Castle draft person: k = 8.2 / 1.75 -> 8.2 m tall!
    let k = 8.2 / 1.75;
    scene.objects[1].size = Some(vec![
        SizeValue::Number(0.5 * k),
        SizeValue::Number(0.35 * k),
        SizeValue::Number(8.2),
    ]);
    let solved_tall = solve(&scene, &time.strikes).unwrap();
    let rep_tall = check_layout(&solved_tall, &time.strikes);
    assert_eq!(rep_tall.errors.len(), 1);
    assert_eq!(rep_tall.errors[0].code, "size.outside_class");
    assert!(rep_tall.errors[0].message.contains("person"));
    assert!(rep_tall.errors[0].message.contains("8.20"));
    assert!(!rep_tall.errors[0].next.is_empty());

    // Same person at 1.75 m passes with 0 errors and 0 warnings.
    scene.objects[1].size = Some(vec![
        SizeValue::Number(0.5),
        SizeValue::Number(0.35),
        SizeValue::Number(1.75),
    ]);
    let solved_ok = solve(&scene, &time.strikes).unwrap();
    let rep_ok = check_layout(&solved_ok, &time.strikes);
    assert!(rep_ok.errors.is_empty(), "{:?}", rep_ok.errors);
    assert!(rep_ok.warnings.is_empty(), "{:?}", rep_ok.warnings);
}

#[test]
fn each_of_the_seven_scale_codes_is_caught() {
    let time = base_time();

    // 1. size.missing (missing size, zero size, missing class)
    {
        let mut s = minimal_valid_scene();
        s.objects[1].size = Some(vec![
            SizeValue::Number(0.5),
            SizeValue::Number(0.0),
            SizeValue::Number(1.75),
        ]);
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "size.missing"));
    }
    {
        let mut s = minimal_valid_scene();
        s.objects[1].class = None;
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "size.missing"));
    }

    // 2. size.outside_class (and free without size_reason, empty size_reason, valid size_reason)
    {
        let mut s = minimal_valid_scene();
        s.objects[1].class = Some("free".to_owned());
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "size.outside_class"));

        // Empty size_reason is still refused.
        s.objects[1].size_reason = Some("   ".to_owned());
        let solved2 = solve(&s, &time.strikes).unwrap();
        let rep2 = check_layout(&solved2, &time.strikes);
        assert!(rep2.errors.iter().any(|e| e.code == "size.outside_class"));

        // Non-empty size_reason passes.
        s.objects[1].size_reason = Some("abstract glowing monolith".to_owned());
        let solved3 = solve(&s, &time.strikes).unwrap();
        let rep3 = check_layout(&solved3, &time.strikes);
        assert!(rep3.errors.is_empty(), "{:?}", rep3.errors);
    }

    // 3. size.scale_twice
    {
        let mut s = minimal_valid_scene();
        s.groups.push(LayoutGroup {
            name: Name::new("g1").unwrap(),
            members: vec![Name::new("person").unwrap()],
            centre_x: None,
            scale: Some(1.0),
            lift: None,
        });
        s.groups.push(LayoutGroup {
            name: Name::new("g2").unwrap(),
            members: vec![Name::new("g1").unwrap()],
            centre_x: None,
            scale: Some(1.0),
            lift: None,
        });
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "size.scale_twice"));
    }

    // 4. place.floating (lifted > 1 cm, less than half foot on support, hangs escape hatch)
    {
        let mut s = minimal_valid_scene();
        s.objects[1].lift = Some(0.05);
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "place.floating"));

        // Empty hangs is refused.
        s.objects[1].hangs = Some("".to_owned());
        let solved2 = solve(&s, &time.strikes).unwrap();
        assert!(
            check_layout(&solved2, &time.strikes)
                .errors
                .iter()
                .any(|e| e.code == "place.floating")
        );

        // Non-empty hangs passes.
        s.objects[1].hangs = Some("leaping over the gap".to_owned());
        let solved3 = solve(&s, &time.strikes).unwrap();
        assert!(check_layout(&solved3, &time.strikes).errors.is_empty());
    }
    // Less than 50% foot on support.
    {
        let mut s = minimal_valid_scene();
        // Table ends at x = 30.0. Person width is 0.5 -> placing at x = 30.1 puts only 30% on table.
        s.objects[1].at = Some(vec![30.1, 0.0]);
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "place.floating"));
    }

    // 5. place.overlap (including yawed boxes and `into` escape hatch)
    {
        let mut s = minimal_valid_scene();
        let other = LayoutObject {
            name: Name::new("person_two").unwrap(),
            class: Some("person".to_owned()),
            size: Some(vec![
                SizeValue::Number(0.5),
                SizeValue::Number(0.35),
                SizeValue::Number(1.75),
            ]),
            size_reason: None,
            at: Some(vec![0.2, 0.0]),
            on: Some(Name::new("table").unwrap()),
            lift: None,
            sink: None,
            left_of: None,
            right_of: None,
            front_of: None,
            behind: None,
            gap: None,
            align: None,
            inside: None,
            screen: None,
            aside: None,
            yaw: 30.0,
            pitch: 0.0,
            roll: 0.0,
            seen: Default::default(),
            casts: true,
            hidden: false,
            keys: Vec::new(),
            look: Some(Name::new("coat").unwrap()),
            build: Default::default(),
            land: None,
            hangs: None,
            into: vec![],
        };
        s.objects.push(other);
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.iter().any(|e| e.code == "place.overlap"));

        // Dust is in the air around it, that is no overlap.
        let mut dusty = s.clone();
        dusty.objects.last_mut().unwrap().build = rendom_scene::Build::Points {
            table: rendom_core::Table::default()
                .with("id", rendom_core::Column::U32(vec![1]))
                .with("rest_place", rendom_core::Column::Vec3(vec![[0.0; 3]]))
                .with("rest_radius", rendom_core::Column::F32(vec![0.01])),
            operators: Default::default(),
        };
        let solved = solve(&dusty, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(!rep.errors.iter().any(|e| e.code == "place.overlap"));

        // Adding `into: ["person"]` clears the overlap error.
        s.objects.last_mut().unwrap().into.push(Name::new("person").unwrap());
        let solved2 = solve(&s, &time.strikes).unwrap();
        let rep2 = check_layout(&solved2, &time.strikes);
        assert!(rep2.errors.is_empty(), "{:?}", rep2.errors);
    }

    // 6. block.too_large — exact example from docs/SCALE.md line 73!
    // Stone 1.75 m long, lens 34 mm on 36 mm high frame (vfov = 2 * atan(18/34) = 55.79 deg), 9:16:
    // At 205 m -> 1.43% (good, no warning); at 63 m -> 4.66% (warning!).
    {
        let vfov = 2.0 * (18.0_f64 / 34.0).atan().to_degrees();
        let mut s = minimal_valid_scene();
        s.objects.push(LayoutObject {
            name: Name::new("stone").unwrap(),
            class: Some("block".to_owned()),
            size: Some(vec![
                SizeValue::Number(1.75),
                SizeValue::Number(0.8),
                SizeValue::Number(0.6),
            ]),
            size_reason: None,
            at: Some(vec![0.0, 200.0]),
            on: Some(Name::new("table").unwrap()),
            lift: None,
            sink: None,
            left_of: None,
            right_of: None,
            front_of: None,
            behind: None,
            gap: None,
            align: None,
            inside: None,
            screen: None,
            aside: None,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            seen: Default::default(),
            casts: true,
            hidden: false,
            keys: Vec::new(),
            look: None,
            build: Default::default(),
            land: None,
            hangs: None,
            into: vec![],
        });
        // Far shot: 205 m from stone (camera at y = -5, stone at y = 200) -> 1.43% < 1.5%, no warning.
        s.shots[0] = LayoutShot {
            name: Name::new("wide").unwrap(),
            from: When::tick(Tick(0)),
            to: When::tick(Tick(48_000)),
            shutter: 0.0,
            path: Default::default(),
            camera: ShotCamera::Single(Box::new(CameraSpec {
                pos: Some([0.0, -5.0, 2.0]),
                target: Some([0.0, 200.0, 2.0]),
                vfov,
                focus: None,
                aperture: 0.0,
                shift: [0.0, 0.0],
                eye_z: None,
                round: 0.0,
                want: None,
            })),
            show: BTreeMap::new(),
        };
        let solved_far = solve(&s, &time.strikes).unwrap();
        let rep_far = check_layout(&solved_far, &time.strikes);
        assert!(
            !rep_far.warnings.iter().any(|w| w.code == "block.too_large"),
            "205 m stone should be ~1.43% (no warning), got {:?}",
            rep_far.warnings
        );

        // Near shot: 63 m from stone (camera at y = 137, stone at y = 200) -> 4.66% > 1.5%, warns!
        s.shots[0].camera = ShotCamera::Single(Box::new(CameraSpec {
            pos: Some([0.0, 137.0, 2.0]),
            target: Some([0.0, 200.0, 2.0]),
            vfov,
            focus: None,
            aperture: 0.0,
            shift: [0.0, 0.0],
            eye_z: None,
            round: 0.0,
            want: None,
        }));
        let solved_near = solve(&s, &time.strikes).unwrap();
        let rep_near = check_layout(&solved_near, &time.strikes);
        assert!(
            rep_near.warnings.iter().any(|w| w.code == "block.too_large"),
            "63 m stone should warn block.too_large, got {:?}",
            rep_near.warnings
        );
    }

    // Copies that lean too far
    for (lean, warned) in [(0.4, false), (0.8, true)] {
        let mut s = minimal_valid_scene();
        let thing = |name: &str, build: serde_json::Value| {
            serde_json::json!({"name": name, "class": "free", "size_reason": "a test", "hangs": "a test", "size": [1.0, 1.0, 1.0], "at": [0, 0, 30], "look": "stone", "build": build})
        };
        let blade = serde_json::json!({"name": "blade", "class": "free", "size": [0.1, 0.1, 1.0], "at": [0, 0, 0.5], "look": "stone"});
        s.models = serde_json::from_value(serde_json::json!({"tuft": [blade]})).unwrap();
        let table = serde_json::json!({"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}, "lean": {"vec3": [[0, lean, 0]]}});
        let field = thing("field", serde_json::json!({"kind": "copies", "of": ["tuft"], "table": table}));
        s.objects.push(serde_json::from_value(field).unwrap());
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert_eq!(rep.warnings.iter().any(|w| w.code == "copies.leans_far"), warned, "{:?}", rep.warnings);
    }

    // 7. scale.compare (shot with no person or known human-scale reference in frame)
    {
        let mut s = minimal_valid_scene();
        // Replace person with a rock so no reference class exists in the shot.
        s.objects[1].class = Some("rock".to_owned());
        s.objects[1].size = Some(vec![
            SizeValue::Number(2.5),
            SizeValue::Number(2.5),
            SizeValue::Number(2.0),
        ]);
        let solved = solve(&s, &time.strikes).unwrap();
        let rep = check_layout(&solved, &time.strikes);
        assert!(rep.errors.is_empty(), "{:?}", rep.errors);
        assert!(
            rep.warnings.iter().any(|w| w.code == "scale.compare"),
            "expected scale.compare warning, got {:?}",
            rep.warnings
        );
    }
}

#[test]
fn five_simultaneous_faults_are_all_reported_at_once() {
    let time = base_time();
    let text = r#"{
        "schema": "rendom.scene/1",
        "name": "five_faults",
        "frame": [1080, 1920],
        "seed": 1,
        "objects": [
            {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
            {"name": "fault_missing", "size": [1, 1, 1], "on": "table", "at": [-10, 0]},
            {"name": "fault_giant", "class": "person", "size": [2.3, 1.6, 8.2], "on": "table", "at": [-5, 0]},
            {"name": "fault_scaled", "class": "rock", "size": [2, 2, 2], "on": "table", "at": [0, 0]},
            {"name": "fault_float", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "at": [5, 0], "lift": 1.0},
            {"name": "fault_ov_a", "class": "rock", "size": [2, 2, 2], "on": "table", "at": [10, 0]},
            {"name": "fault_ov_b", "class": "rock", "size": [2, 2, 2], "on": "table", "at": [10.5, 0]}
        ],
        "groups": [
            {"name": "scale_a", "members": ["fault_scaled"], "scale": 2},
            {"name": "scale_b", "members": ["fault_scaled"], "scale": 4}
        ],
        "shots": [
            {"name": "s1", "from": 0, "to": 2,
             "camera": {"pos": [0, -30, 5], "target": [0, 0, 2], "vfov": 40}}
        ]
    }"#;

    let layout = LayoutScene::read("five_faults.json", text).unwrap();
    let solved = solve(&layout, &time.strikes).unwrap();
    let rep = check_layout(&solved, &time.strikes);

    let codes: Vec<&str> = rep.errors.iter().map(|e| e.code.as_str()).collect();
    for expected in [
        "size.missing",
        "size.outside_class",
        "size.scale_twice",
        "place.floating",
        "place.overlap",
    ] {
        assert!(
            codes.contains(&expected),
            "missing fault {expected}; got {:?}",
            codes
        );
    }
    assert_eq!(rep.errors.len(), 5, "expected exactly 5 faults, got {:?}", codes);
    for err in &rep.errors {
        assert!(!err.next.is_empty(), "empty next step for {}", err.code);
    }

    // Combined Error::all preserves all 5 (1 primary + 4 in `more`).
    let combined = rep.into_error().unwrap();
    assert_eq!(combined.more.len(), 4);
}

/// `aside` adds to the place that the other keys give, whichever they are, and fixes nothing.
#[test]
fn aside_is_added_to_every_kind_of_place() {
    let time = base_time();
    let place = |keys: &str| {
        let text = format!(
            r#"{{"schema": "rendom.scene/1", "name": "aside", "frame": [1080, 1920], "seed": 1, "objects": [
             {{"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [2, 0, -0.1]}},
             {{"name": "box", "class": "wall", "size": [4, 2, 2], "on": "table"}},
             {{"name": "thing", "class": "wall", "size": [2, 1, 1], "on": "table", {keys}}}],
             "shots": [{{"name": "s", "from": 0, "to": 2, "camera": {{"pos": [0, -30, 3], "target": [0, 0, 1], "vfov": 30}}}}]}}"#
        );
        let layout = LayoutScene::read("aside", &text).unwrap();
        solve(&layout, &time.strikes).map(|solved| solved.scene.object("thing").unwrap().at)
    };
    assert_eq!(place(r#""aside": [1, -3]"#).unwrap(), [3.0, -3.0, 0.5]);
    assert_eq!(place(r#""right_of": "box", "aside": [1, -3]"#).unwrap(), [6.0, -3.0, 0.5]);
    assert_eq!(place(r#""at": [5, 5], "aside": [1, -3]"#).unwrap(), [6.0, 2.0, 0.5]);
    let screen = |aside: &str| place(&format!(r#""front_of": "box", "screen": {{"x": 60, "at": 1}}{aside}"#)).unwrap();
    // Half a metre further back the same point of the screen lies further to the side.
    let (plain, moved) = (screen(""), screen(r#", "aside": [1, 0]"#));
    assert!((moved[0] - plain[0] - 1.0).abs() < 1e-5, "{plain:?} {moved:?}");
    assert_eq!(screen(r#", "aside": [0, 0.5]"#)[1], plain[1] + 0.5);
    let twice = place(r#""right_of": "box", "left_of": "box", "aside": [1, 0]"#).unwrap_err();
    assert_eq!(twice.code, "place.twice");
}
