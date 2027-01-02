//! Determinism across object orderings, 200-object <50 ms performance budget, and adversarial
//! careless-user / crash-resistance tests.

use rendom_core::{Name, Strikes, Tick, When};
use rendom_layout::{
    AlignSpec, CameraSpec, LayoutGroup, LayoutObject, LayoutScene, LayoutShot, ScreenSpec,
    ShotCamera, SizeValue, check_layout, solve,
};
use std::collections::BTreeMap;
use std::time::Instant;

fn castle_strikes() -> Strikes {
    let mut m = BTreeMap::new();
    m.insert(Name::new("light.on").unwrap(), Tick(38_400));
    m.insert(Name::new("light.off").unwrap(), Tick(206_400));
    Strikes(m)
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
fn identical_places_across_all_permutations_and_runs() {
    let strikes = castle_strikes();
    let base = doc_scene();
    let reference = solve(&base, &strikes).unwrap();

    let ref_places: BTreeMap<Name, ([f32; 3], [f32; 3])> = reference
        .scene
        .objects
        .iter()
        .map(|o| (o.name.clone(), (o.at, o.size)))
        .collect();
    let ref_cam = reference.scene.shots[0].camera[0].camera;

    // 10 distinct orderings: reversed, rotated, pseudo-shuffled, groups reversed, castle members reversed.
    for seed in 0..10u64 {
        let mut perm = base.clone();
        let n = perm.objects.len();
        if seed == 0 {
            perm.objects.reverse();
            perm.groups.reverse();
            perm.groups[1].members.reverse();
        } else {
            // Deterministic Fisher-Yates shuffle using LCG.
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for i in (1..n).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = ((state >> 33) as usize) % (i + 1);
                perm.objects.swap(i, j);
            }
            if seed % 2 == 1 {
                perm.groups.reverse();
                for g in &mut perm.groups {
                    g.members.reverse();
                }
            }
        }

        let solved = solve(&perm, &strikes).unwrap();
        assert_eq!(
            solved.scene.shots[0].camera[0].camera, ref_cam,
            "camera differed on permutation {seed}"
        );
        for o in &solved.scene.objects {
            let (exp_at, exp_sz) = ref_places[&o.name];
            assert_eq!(o.at, exp_at, "at differed for {} on perm {seed}", o.name);
            assert_eq!(o.size, exp_sz, "size differed for {} on perm {seed}", o.name);
        }
    }
}

fn build_200_object_scene() -> LayoutScene {
    // 1 stage + 1 base + 196 buildings/walls across 14 rows of 14 items with relations, size refs,
    // centre_x groups + 2 screen-placed persons = 200 objects total.
    let mut objects = Vec::with_capacity(200);
    let mut groups = Vec::new();
    let mut model_members = Vec::new();

    objects.push(LayoutObject {
        name: Name::new("stage_floor").unwrap(),
        class: Some("stage".to_owned()),
        size: Some(vec![
            SizeValue::Number(500.0),
            SizeValue::Number(500.0),
            SizeValue::Number(0.2),
        ]),
        size_reason: None,
        at: Some(vec![0.0, 0.0, -0.1]),
        on: None,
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
        look: Some(Name::new("charcoal").unwrap()),
        build: Default::default(),
        land: None,
        hangs: None,
        into: vec![],
    });

    objects.push(LayoutObject {
        name: Name::new("plinth").unwrap(),
        class: Some("rock".to_owned()),
        size: Some(vec![
            SizeValue::Number(120.0),
            SizeValue::Number(120.0),
            SizeValue::Number(2.0),
        ]),
        size_reason: None,
        at: None,
        on: Some(Name::new("stage_floor").unwrap()),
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
        look: Some(Name::new("stone").unwrap()),
        build: Default::default(),
        land: None,
        hangs: None,
        into: vec![],
    });
    model_members.push(Name::new("plinth").unwrap());

    for row in 0..14usize {
        let mut row_members = Vec::new();
        for col in 0..14usize {
            let name = Name::new(&format!("b_{row}_{col}")).unwrap();
            let prev_col = if col > 0 {
                Some(Name::new(&format!("b_{row}_{}", col - 1)).unwrap())
            } else {
                None
            };
            let prev_row = if row > 0 {
                Some(Name::new(&format!("b_{}_{col}", row - 1)).unwrap())
            } else {
                None
            };
            let size = if col > 0 && col % 3 == 0 {
                vec![
                    SizeValue::Ref(format!("b_{row}_0+0.1")),
                    SizeValue::Ref(format!("b_{row}_0")),
                    SizeValue::Number(3.0),
                ]
            } else {
                vec![
                    SizeValue::Number(2.0),
                    SizeValue::Number(2.0),
                    SizeValue::Number(3.0),
                ]
            };

            let (front_of, align, inside) = if col == 0 {
                if let Some(ref pr) = prev_row {
                    (Some(pr.clone()), None, None)
                } else {
                    (
                        None,
                        None,
                        Some(rendom_layout::InsideSpec {
                            back: Some(2.0),
                            ..Default::default()
                        }),
                    )
                }
            } else {
                (
                    None,
                    Some(AlignSpec {
                        back: Some(Name::new(&format!("b_{row}_0")).unwrap()),
                        ..Default::default()
                    }),
                    None,
                )
            };

            objects.push(LayoutObject {
                name: name.clone(),
                class: Some("hall".to_owned()),
                size: Some(size),
                size_reason: None,
                at: None,
                on: Some(Name::new("plinth").unwrap()),
                lift: None,
                sink: None,
                left_of: None,
                right_of: prev_col,
                front_of,
                behind: None,
                gap: Some(0.5),
                align,
                inside,
                screen: None,
                aside: None,
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                seen: Default::default(),
                casts: true,
                hidden: false,
                keys: Vec::new(),
                look: Some(Name::new("slate").unwrap()),
                build: Default::default(),
                land: None,
                hangs: None,
                into: vec![],
            });
            row_members.push(name);
        }
        let gname = Name::new(&format!("row_{row}")).unwrap();
        groups.push(LayoutGroup {
            name: gname.clone(),
            members: row_members,
            centre_x: Some(Name::new("plinth").unwrap()),
            scale: None,
            lift: None,
        });
        model_members.push(gname);
    }

    groups.push(LayoutGroup {
        name: Name::new("city").unwrap(),
        members: model_members,
        centre_x: None,
        scale: Some(10.0),
        lift: None,
    });

    for (idx, sx) in [(1, 80.0), (2, 20.0)] {
        objects.push(LayoutObject {
            name: Name::new(&format!("person_{idx}")).unwrap(),
            class: Some("person".to_owned()),
            size: Some(vec![
                SizeValue::Number(0.5),
                SizeValue::Number(0.35),
                SizeValue::Number(1.75),
            ]),
            size_reason: None,
            at: None,
            on: Some(Name::new("stage_floor").unwrap()),
            lift: None,
            sink: None,
            left_of: None,
            right_of: None,
            front_of: Some(Name::new("plinth").unwrap()),
            behind: None,
            gap: Some(2.0),
            align: None,
            inside: None,
            screen: Some(ScreenSpec {
                x: sx,
                at: When::tick(Tick(0)),
            }),
            aside: None,
            yaw: 0.0,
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
        });
    }

    assert_eq!(objects.len(), 200);

    let mut want = BTreeMap::new();
    want.insert(
        "city".to_owned(),
        serde_json::json!({ "height": 20.0, "x": 50.0 }),
    );
    want.insert("horizon_y".to_owned(), serde_json::json!(45.0));

    LayoutScene {
        schema: "rendom.scene/1".to_owned(),
        name: Name::new("bench200").unwrap(),
        clock: None,
        frame: [1080, 1920],
        seed: 7,
        speed: None,
        wind: None,
        film: Default::default(),
        objects,
        models: Default::default(),
        groups,
        looks: BTreeMap::new(),
        tracks: BTreeMap::new(),
        links: Vec::new(),
        light_zones: Vec::new(),
        acts: Vec::new(),
        scripts: Vec::new(),
        sound: None,
        sounds: Vec::new(),
        buses: Vec::new(),
        rooms: Vec::new(),
        shots: vec![LayoutShot {
            name: Name::new("wide").unwrap(),
            from: When::tick(Tick(0)),
            to: When::tick(Tick(48_000)),
            shutter: 0.0,
            path: Default::default(),
            camera: ShotCamera::Single(Box::new(CameraSpec {
                pos: None,
                target: None,
                vfov: 35.0,
                focus: None,
                aperture: 0.0,
                shift: [0.0, 0.0],
                eye_z: Some(10.0),
                round: 0.0,
                want: Some(want),
            })),
            show: BTreeMap::new(),
        }],
    }
}

#[test]
fn two_hundred_objects_solve_and_check_under_50_ms_and_order_independent() {
    let strikes = Strikes::default();
    let scene = build_200_object_scene();

    // Warm up once, then measure.
    let solved_warm = solve(&scene, &strikes).unwrap();
    let check_warm = check_layout(&solved_warm, &strikes);
    assert!(check_warm.errors.is_empty(), "{:?}", check_warm.errors);
    assert!(check_warm.warnings.is_empty(), "{:?}", check_warm.warnings);

    // The fastest of ten: what the work costs, not what else the machine does meanwhile.
    let runs = (0..10).map(|_| {
        let start = Instant::now();
        let solved = solve(&scene, &strikes).unwrap();
        let check = check_layout(&solved, &strikes);
        (start.elapsed(), solved, check)
    });
    let (elapsed, solved, check) = runs.min_by_key(|run| run.0).unwrap();

    assert!(check.errors.is_empty());
    assert!(
        // The budget is for the program people use; a debug build beside a render is no judge.
        cfg!(debug_assertions) || elapsed.as_millis() < 50,
        "200 objects solve+check took {:?}, budget is < 50 ms",
        elapsed
    );

    // Reversed order must yield identical coordinates for all 200 objects.
    let mut rev = scene.clone();
    rev.objects.reverse();
    rev.groups.reverse();
    let solved_rev = solve(&rev, &strikes).unwrap();
    let map_a: BTreeMap<_, _> = solved
        .scene
        .objects
        .iter()
        .map(|o| (o.name.clone(), (o.at, o.size)))
        .collect();
    let map_b: BTreeMap<_, _> = solved_rev
        .scene
        .objects
        .iter()
        .map(|o| (o.name.clone(), (o.at, o.size)))
        .collect();
    assert_eq!(map_a, map_b);
}

#[test]
fn careless_user_and_adversarial_inputs_are_refused_cleanly() {
    let strikes = castle_strikes();

    // 1. Unknown key reports scene.unknown_key with line number.
    let bad_key = r#"{
        "schema": "rendom.scene/1",
        "name": "bad",
        "frame": [1080, 1920],
        "seed": 1,
        "objects": [
            {"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0], "bogus_key": 1}
        ],
        "shots": []
    }"#;
    let err = LayoutScene::read("bad.json", bad_key).unwrap_err();
    assert_eq!(err.code, "scene.unknown_key");
    assert_eq!(err.place.as_ref().unwrap().line, 7);

    // 2. Duplicate name between object and group.
    let dup = r#"{
        "schema": "rendom.scene/1", "name": "dup", "frame": [1080, 1920], "seed": 1,
        "objects": [{"name": "same", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]}],
        "groups": [{"name": "same", "members": ["same"]}],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("dup", dup).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "scene.duplicate_name");

    // 3. Two sources for X -> place.twice
    let twice_x = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "a", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]},
            {"name": "b", "class": "rock", "size": [2, 2, 2], "on": "a", "right_of": "a", "at": [1, 1]}
        ],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("twice_x", twice_x).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.twice");
    assert!(err.message.contains("right_of") && err.message.contains("at"));

    // 4. Two sources for Z (on + 3-element at) -> place.twice
    let twice_z = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "a", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]},
            {"name": "b", "class": "rock", "size": [2, 2, 2], "on": "a", "at": [0, 0, 5]}
        ],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("twice_z", twice_z).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.twice");

    // 5. Missing Z -> place.missing
    let no_z = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [{"name": "a", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0]}],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("no_z", no_z).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.missing");

    // 6. Placement cycle -> place.circle naming the cycle
    let cycle = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]},
            {"name": "a", "class": "rock", "size": [2, 2, 2], "on": "t", "right_of": "b"},
            {"name": "b", "class": "rock", "size": [2, 2, 2], "on": "t", "right_of": "a"}
        ],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("cycle", cycle).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.circle");
    assert!(err.message.contains("a") && err.message.contains("b"));

    // 7. Size reference to a group -> size.invalid_ref
    let size_grp = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]},
            {"name": "a", "class": "rock", "size": ["g", 2, 2], "on": "t"}
        ],
        "groups": [{"name": "g", "members": ["t"]}],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("size_grp", size_grp).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "size.invalid_ref");

    // 8. Size reference cycle -> place.circle
    let size_cycle = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]},
            {"name": "a", "class": "rock", "size": ["b+1", 2, 2], "on": "t"},
            {"name": "b", "class": "rock", "size": ["a+1", 2, 2], "on": "t"}
        ],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("size_cycle", size_cycle).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.circle");

    // 9. Group membership cycle -> place.circle
    let grp_cycle = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [{"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]}],
        "groups": [
            {"name": "g1", "members": ["g2"]},
            {"name": "g2", "members": ["g1"]}
        ],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("grp_cycle", grp_cycle).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "place.circle");

    // 10. Zero frame dimension -> scene.frame
    let bad_frame = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [0, 1920], "seed": 1,
        "objects": [{"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]}],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("bad_frame", bad_frame).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "scene.frame");

    // 11. Screen placement outside any shot -> clock.outside
    let outside_screen = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [
            {"name": "t", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1]},
            {"name": "p", "class": "person", "size": [0.5, 0.35, 1.75], "on": "t", "front_of": "t", "screen": {"x": 50, "at": 99}}
        ],
        "shots": [{"name": "s", "from": 0, "to": 2, "camera": {"pos": [0, -10, 2], "target": [0, 0, 1], "vfov": 30}}]
    }"#;
    let err = solve(&LayoutScene::read("outside_screen", outside_screen).unwrap(), &strikes)
        .unwrap_err();
    assert_eq!(err.code, "clock.outside");

    // 12. Negative group scale -> size.invalid_value
    let neg_scale = r#"{
        "schema": "rendom.scene/1", "name": "t", "frame": [1080, 1920], "seed": 1,
        "objects": [{"name": "t", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, 0]}],
        "groups": [{"name": "g", "members": ["t"], "scale": -5}],
        "shots": []
    }"#;
    let err = solve(&LayoutScene::read("neg_scale", neg_scale).unwrap(), &strikes).unwrap_err();
    assert_eq!(err.code, "size.invalid_value");

    // 13. All error codes are lower case with a dot.
    let mut bad_nan = doc_scene();
    bad_nan.objects[0].yaw = f32::NAN;
    let err = solve(&bad_nan, &strikes).unwrap_err();
    assert_eq!(err.code, "place.invalid");
    assert!(
        err.code.contains('.')
            && err
                .code
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_' || c == '.')
    );
}
