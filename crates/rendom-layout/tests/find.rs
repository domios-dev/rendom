//! Tests for `find` (class, group, look, near within metres, in_frame at a time,
//! combined narrowing conditions, empty answer naming the condition that left nothing over,
//! on both the section 3 example scene and a 200-object scene).

use rendom_core::{Name, Strikes, Tick, When};
use rendom_layout::{
    AlignSpec, CameraSpec, FindQuery, InsideSpec, LayoutGroup, LayoutObject, LayoutScene,
    LayoutShot, NearFilter, ShotCamera, SizeValue, find_in_layout, find_in_scene, solve,
};
use std::collections::BTreeMap;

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

fn names_str(names: &[Name]) -> Vec<&str> {
    names.iter().map(Name::as_str).collect()
}

#[test]
fn find_single_and_combined_conditions_on_example_scene() {
    let strikes = castle_strikes();
    let layout = doc_scene();
    let solved = solve(&layout, &strikes).unwrap();

    // 1. By class
    let res = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("wall".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&res.names),
        vec!["wall_back", "wall_front", "wall_left", "wall_right"]
    );
    assert_eq!(res.emptied_by, None);

    let towers = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("fantasy_tower".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(names_str(&towers.names), vec!["main_tower", "west_tower"]);

    // 2. By group (including nested group `model` which contains `castle`)
    let castle_grp = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            group: Some(Name::new("castle").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&castle_grp.names),
        vec!["gate", "hall", "main_tower", "west_tower"]
    );

    let model_grp = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            group: Some(Name::new("model").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(model_grp.names.len(), 10); // everything except table and person
    assert!(!model_grp.names.contains(&Name::new("person").unwrap()));
    assert!(!model_grp.names.contains(&Name::new("table").unwrap()));

    // 3. By look
    let honey = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            look: Some(Name::new("honey").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&honey.names),
        vec!["wall_back", "wall_front", "wall_left", "wall_right"]
    );

    // 4. Near another thing within N metres
    // hall (x in [-3.8, 1.2], y in [2.0, 4.0]) touches west_tower (0 m), main_tower (0 m),
    // base (0 m); wall_back is 0.85 m in front; lawn, wall_left, wall_right are exactly 1.0 m in front.
    let near_hall = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            near: Some(NearFilter {
                of: Name::new("hall").unwrap(),
                within_m: 1.0,
                at: None,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&near_hall.names),
        vec![
            "base",
            "lawn",
            "main_tower",
            "wall_back",
            "wall_left",
            "wall_right",
            "west_tower"
        ]
    );
    // At 0.9 m, lawn/wall_left/wall_right (at 1.0 m) drop out while wall_back (0.85 m) stays!
    let near_hall_tight = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            near: Some(NearFilter {
                of: Name::new("hall").unwrap(),
                within_m: 0.9,
                at: None,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&near_hall_tight.names),
        vec!["base", "main_tower", "wall_back", "west_tower"]
    );
    // Reference object itself is excluded.
    assert!(!near_hall.names.contains(&Name::new("hall").unwrap()));

    // 5. In frame at a time: move person to 108 -> person is NOT in frame at light.on!
    let mut off = layout.clone();
    off.objects
        .iter_mut()
        .find(|o| o.name.as_str() == "person")
        .unwrap()
        .screen
        .as_mut()
        .unwrap()
        .x = 108.0;
    let solved_off = solve(&off, &strikes).unwrap();
    let visible = find_in_layout(
        &solved_off,
        &strikes,
        &FindQuery {
            in_frame_at: Some(When::parse("light.on").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!visible.names.contains(&Name::new("person").unwrap()));
    assert!(visible.names.contains(&Name::new("main_tower").unwrap()));
    assert_eq!(visible.names.len(), 11);

    // 6. Two conditions together narrow the answer:
    // class = "fantasy_tower" AND near "gate" within 1.0 m -> only `main_tower` (touches gate; west_tower is > 5 m away)!
    let narrowed = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("fantasy_tower".to_owned()),
            near: Some(NearFilter {
                of: Name::new("gate").unwrap(),
                within_m: 1.0,
                at: None,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(names_str(&narrowed.names), vec!["main_tower"]);
    assert_eq!(narrowed.emptied_by, None);

    // group = "model" AND look = "slate" -> the 4 castle buildings
    let slate_in_model = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            group: Some(Name::new("model").unwrap()),
            look: Some(Name::new("slate").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        names_str(&slate_in_model.names),
        vec!["gate", "hall", "main_tower", "west_tower"]
    );

    // 7. Empty answer names the exact condition that left nothing over!
    // (a) class = "person" (1 left) AND in_frame at light.on (on offscreen scene -> 0 left!)
    let empty_in_frame = find_in_layout(
        &solved_off,
        &strikes,
        &FindQuery {
            class: Some("person".to_owned()),
            in_frame_at: Some(When::parse("light.on").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(empty_in_frame.names.is_empty());
    assert_eq!(
        empty_in_frame.emptied_by.as_deref(),
        Some("in_frame at light.on")
    );

    // (b) class = "wall" (4 left) AND group = "castle" (0 left!)
    let empty_group = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("wall".to_owned()),
            group: Some(Name::new("castle").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(empty_group.names.is_empty());
    assert_eq!(
        empty_group.emptied_by.as_deref(),
        Some("group = \"castle\"")
    );

    // (c) class = "bridge" (0 left immediately!)
    let empty_class = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("bridge".to_owned()),
            group: Some(Name::new("model").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(empty_class.names.is_empty());
    assert_eq!(
        empty_class.emptied_by.as_deref(),
        Some("class = \"bridge\"")
    );

    // (d) class = "person" (1 left) AND near "hall" within 1.0 m (0 left!)
    let empty_near = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("person".to_owned()),
            near: Some(NearFilter {
                of: Name::new("hall").unwrap(),
                within_m: 1.0,
                at: None,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(empty_near.names.is_empty());
    assert_eq!(
        empty_near.emptied_by.as_deref(),
        Some("near \"hall\" within 1 m")
    );

    // 8. Works identically on plain `Scene` via `find_in_scene`.
    let plain_res = find_in_scene(
        &solved.scene,
        &strikes,
        &FindQuery {
            class: Some("fantasy_tower".to_owned()),
            group: Some(Name::new("model").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(names_str(&plain_res.names), vec!["main_tower", "west_tower"]);

    // 9. Unknown group or near reference returns scene.unknown_name with nearest.
    let err = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            group: Some(Name::new("castl").unwrap()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code, "scene.unknown_name");
    assert!(err.message.contains("castle"));
}

#[test]
fn find_on_200_object_scene() {
    let strikes = Strikes::default();
    let mut objects = Vec::with_capacity(200);
    let mut groups = Vec::new();

    objects.push(LayoutObject {
        name: Name::new("floor").unwrap(),
        class: Some("stage".to_owned()),
        size: Some(vec![
            SizeValue::Number(400.0),
            SizeValue::Number(400.0),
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
        look: Some(Name::new("dark").unwrap()),
        build: Default::default(),
        land: None,
        hangs: None,
        into: vec![],
    });

    // 199 objects in a 10x20 grid (row 0..10, col 0..20 minus last)
    let mut idx = 0usize;
    let mut row0_members = Vec::new();
    for row in 0..10usize {
        for col in 0..20usize {
            if idx >= 199 {
                break;
            }
            let name = Name::new(&format!("obj_{row}_{col}")).unwrap();
            let class = if col == 0 {
                "tower"
            } else if row == 0 {
                "hall"
            } else {
                "wall"
            };
            let look = if col % 2 == 0 { "slate" } else { "honey" };
            let prev = if col > 0 {
                Some(Name::new(&format!("obj_{row}_{}", col - 1)).unwrap())
            } else {
                None
            };
            let (front_of, align, inside) = if col == 0 {
                if row > 0 {
                    (Some(Name::new(&format!("obj_{}_0", row - 1)).unwrap()), None, None)
                } else {
                    (
                        None,
                        None,
                        Some(InsideSpec {
                            back: Some(10.0),
                            ..Default::default()
                        }),
                    )
                }
            } else {
                (
                    None,
                    Some(AlignSpec {
                        back: Some(Name::new(&format!("obj_{row}_0")).unwrap()),
                        ..Default::default()
                    }),
                    None,
                )
            };
            objects.push(LayoutObject {
                name: name.clone(),
                class: Some(class.to_owned()),
                size: Some(vec![
                    SizeValue::Number(2.0),
                    SizeValue::Number(2.0),
                    SizeValue::Number(if class == "tower" { 10.0 } else { 6.0 }),
                ]),
                size_reason: None,
                at: None,
                on: Some(Name::new("floor").unwrap()),
                lift: None,
                sink: None,
                left_of: None,
                right_of: prev,
                front_of,
                behind: None,
                gap: Some(1.0),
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
                look: Some(Name::new(look).unwrap()),
                build: Default::default(),
                land: None,
                hangs: None,
                into: vec![],
            });
            if row == 0 {
                row0_members.push(name);
            }
            idx += 1;
        }
    }
    assert_eq!(objects.len(), 200);
    groups.push(LayoutGroup {
        name: Name::new("north_row").unwrap(),
        members: row0_members,
        centre_x: Some(Name::new("floor").unwrap()),
        scale: None,
        lift: None,
    });

    let layout = LayoutScene {
        schema: "rendom.scene/1".to_owned(),
        name: Name::new("find200").unwrap(),
        clock: None,
        frame: [1080, 1920],
        seed: 1,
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
            name: Name::new("s1").unwrap(),
            from: When::tick(Tick(0)),
            to: When::tick(Tick(48_000)),
            shutter: 0.0,
            path: Default::default(),
            camera: ShotCamera::Single(Box::new(CameraSpec {
                pos: Some([0.0, 120.0, 8.0]),
                target: Some([0.0, 190.0, 4.0]),
                vfov: 40.0,
                focus: None,
                aperture: 0.0,
                shift: [0.0, 0.0],
                eye_z: None,
                round: 0.0,
                want: None,
            })),
            show: BTreeMap::new(),
        }],
    };
    let solved = solve(&layout, &strikes).unwrap();

    // 1. Class "tower": exactly 10 towers (col 0 of rows 0..10)
    let towers = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("tower".to_owned()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(towers.names.len(), 10);

    // 2. Two conditions: group = "north_row" AND look = "honey" -> odd cols in row 0 (1,3,...,19 => 10 items)
    let north_honey = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            group: Some(Name::new("north_row").unwrap()),
            look: Some(Name::new("honey").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(north_honey.names.len(), 10);
    assert!(north_honey.names.contains(&Name::new("obj_0_1").unwrap()));
    assert!(!north_honey.names.contains(&Name::new("obj_0_0").unwrap()));

    // 3. Two conditions: class = "hall" AND near "obj_0_5" within 1.5 m -> obj_0_4 and obj_0_6 (1 m gap!)
    let near_5 = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("hall".to_owned()),
            near: Some(NearFilter {
                of: Name::new("obj_0_5").unwrap(),
                within_m: 1.5,
                at: None,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(names_str(&near_5.names), vec!["obj_0_4", "obj_0_6"]);

    // 4. Empty intersection on 200-object scene: class = "tower" (10 left) AND look = "honey" (0 left, all towers have col 0 -> slate!)
    let empty = find_in_layout(
        &solved,
        &strikes,
        &FindQuery {
            class: Some("tower".to_owned()),
            look: Some(Name::new("honey").unwrap()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(empty.names.is_empty());
    assert_eq!(empty.emptied_by.as_deref(), Some("look = \"honey\""));
}
