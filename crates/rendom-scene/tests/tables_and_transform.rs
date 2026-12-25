//! Tests for object-local table coordinates, external table files (`rendom.table/1`),
//! dotted object/group name refusal, and identity sensitivity to table file changes.

use rendom_core::math::{Turn, add, dot, rotate, rotate_back, sub, turn_around};
use rendom_core::{Column, Digest, FilmTime, Name, Table, Tick};
use rendom_scene::{Build, Scene, TABLE_SCHEMA, TableFile, TableMaker};
use std::collections::BTreeMap;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

fn fixture_text(file: &str) -> String {
    std::fs::read_to_string(format!("{FOLDER}/{file}")).unwrap()
}

fn fixture() -> (Scene, FilmTime) {
    let scene = Scene::read("scene.json", &fixture_text("scene.json")).unwrap();
    let time: FilmTime = serde_json::from_str(&fixture_text("time.json")).unwrap();
    (scene, time)
}

fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn turn_inv(q: Turn) -> Turn {
    [-q[0], -q[1], -q[2], q[3]]
}

fn quat_close(a: Turn, b: Turn, eps: f32) -> bool {
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs();
    (1.0 - d).abs() < eps
}

#[test]
fn moving_by_10m_and_turning_90deg_moves_every_stone_at_rest_and_in_flight() {
    let (mut base_scene, time) = fixture();
    // Place base wall at origin with yaw 0, and give explicit rest_turn, anchor, pattern_offset.
    let base_wall = base_scene
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "wall")
        .unwrap();
    base_wall.at = [0.0, 0.0, 0.0];
    base_wall.yaw = 0.0;
    if let Build::Pieces { table, .. } = &mut base_wall.build {
        let q0 = turn_around([0.0, 0.0, 1.0], 0.3);
        let q1 = turn_around([0.0, 1.0, 0.0], 0.15);
        *table = table
            .clone()
            .with("rest_turn", Column::Turn(vec![q0, q1, q0, q1]))
            .with("anchor_place", Column::Vec3(vec![[0.1, 0.0, -0.1]; 4]))
            .with("pattern_offset", Column::Vec3(vec![[11.0, 22.0, 33.0]; 4]));
    }

    let mut moved_wall = base_wall.clone();
    moved_wall.at = [10.0, -4.0, 2.5];
    moved_wall.yaw = 90.0;
    let obj_turn = moved_wall.turn();

    // Anchor and pattern_offset belong to the stone and must stay unchanged in PieceRest.
    let base_rest = base_wall
        .pieces()
        .unwrap()
        .0
        .pieces(base_wall.id())
        .unwrap();
    let moved_rest = moved_wall
        .pieces()
        .unwrap()
        .0
        .pieces(moved_wall.id())
        .unwrap();
    for (b, m) in base_rest.iter().zip(&moved_rest) {
        assert_eq!(b.anchor_place, m.anchor_place);
        assert_eq!(b.anchor_turn, m.anchor_turn);
        assert_eq!(b.pattern_offset, m.pattern_offset);
        assert_eq!(b.full_size, m.full_size);
    }

    // Check waiting (0), mid-flight ticks, and landed (48_000, 60_000).
    for tick in [0, 10_000, 24_000, 30_000, 40_000, 47_500, 48_000, 60_000] {
        let base_now = base_wall
            .pieces_at(&time.strikes, Tick(tick))
            .unwrap()
            .unwrap();
        let moved_now = moved_wall
            .pieces_at(&time.strikes, Tick(tick))
            .unwrap()
            .unwrap();
        assert_eq!(base_now.len(), moved_now.len());
        for (b, m) in base_now.iter().zip(&moved_now) {
            let expected_place = add(moved_wall.at, rotate(obj_turn, b.place));
            let err = sub(m.place, expected_place);
            assert!(
                dot(err, err).sqrt() < 1e-4,
                "tick {tick}: got {:?}, expected {:?}",
                m.place,
                expected_place
            );
            let expected_turn = turn_after(obj_turn, b.turn);
            assert!(
                quat_close(m.turn, expected_turn, 1e-4),
                "tick {tick}: got {:?}, expected {:?}",
                m.turn,
                expected_turn
            );
            assert_eq!(m.size, b.size);
            assert_eq!(m.at_rest, b.at_rest);
        }
    }
}

#[test]
fn swap_of_two_stones_in_moved_and_turned_object_lands_on_each_others_rest() {
    let (scene, _) = fixture();
    let mut obj = scene.object("wall").unwrap().clone();
    obj.at = [12.0, -7.0, 3.5];
    obj.yaw = 90.0;

    // Two stones in object space with distinct local places and turns.
    let p0 = [-1.2, 0.4, -0.2];
    let p1 = [0.8, -0.6, 0.5];
    let q0 = turn_around([0.0, 0.0, 1.0], 0.25);
    let q1 = turn_around([0.0, 1.0, 0.0], -0.4);
    // Stone 0 swaps to stone 1's local rest pose; stone 1 swaps to stone 0's.
    let table = Table::default()
        .with("id", Column::U32(vec![10, 20]))
        .with("rest_place", Column::Vec3(vec![p0, p1]))
        .with("rest_turn", Column::Turn(vec![q0, q1]))
        .with("full_size", Column::Vec3(vec![[0.5, 0.5, 0.5]; 2]))
        .with("swap_place", Column::Vec3(vec![p1, p0]))
        .with("swap_turn", Column::Turn(vec![q1, q0]))
        .with("anchor_place", Column::Vec3(vec![[0.0, 0.0, -0.25]; 2]))
        .with("anchor_turn", Column::Turn(vec![[0.0, 0.0, 0.0, 1.0]; 2]));
    obj.build = Build::Pieces {
        table,
        shapes: vec![],
        operators: Default::default(),
    };

    let (world, _) = obj.pieces().unwrap();
    let rest_p = world.vec3s("rest_place").unwrap();
    let swap_p = world.vec3s("swap_place").unwrap();
    let rest_q = world.turns("rest_turn").unwrap();
    let swap_q = world.turns("swap_turn").unwrap();

    // After object placement, stone 0's swap target equals stone 1's world rest pose and vice versa.
    let d01 = sub(swap_p[0], rest_p[1]);
    let d10 = sub(swap_p[1], rest_p[0]);
    assert!(
        dot(d01, d01).sqrt() < 1e-5,
        "{:?} vs {:?}",
        swap_p[0],
        rest_p[1]
    );
    assert!(
        dot(d10, d10).sqrt() < 1e-5,
        "{:?} vs {:?}",
        swap_p[1],
        rest_p[0]
    );
    assert!(quat_close(swap_q[0], rest_q[1], 1e-5));
    assert!(quat_close(swap_q[1], rest_q[0], 1e-5));

    // Anchor place and turn belong to the stone and must NOT move or turn with the object.
    assert_eq!(
        world.vec3s("anchor_place").unwrap(),
        &[[0.0, 0.0, -0.25]; 2]
    );
    assert_eq!(
        world.turns("anchor_turn").unwrap(),
        &[[0.0, 0.0, 0.0, 1.0]; 2]
    );
}

#[test]
fn omitted_rest_turn_column_still_turns_with_object_yaw() {
    let (scene, time) = fixture();
    let mut wall = scene.object("wall").unwrap().clone();
    // Fixture wall has no rest_turn column; turning by 90 deg must rotate all 4 stones.
    wall.yaw = 90.0;
    let now = wall
        .pieces_at(&time.strikes, Tick(48_000))
        .unwrap()
        .unwrap();
    let expected = wall.turn();
    for piece in &now {
        assert!(quat_close(piece.turn, expected, 1e-5));
    }
}

#[test]
fn two_copies_at_different_places_and_yaws_fly_alike() {
    let (scene, time) = fixture();
    let mut copy_a = scene.object("wall").unwrap().clone();
    copy_a.name = Name::new("wall_a").unwrap();
    copy_a.at = [5.0, -3.0, 1.0];
    copy_a.yaw = 35.0;

    let mut copy_b = copy_a.clone();
    copy_b.name = Name::new("wall_b").unwrap();
    copy_b.at = [-22.0, 14.0, 6.0];
    copy_b.yaw = -125.0;

    for tick in [0, 18_000, 32_000, 45_000, 48_000] {
        let a_now = copy_a
            .pieces_at(&time.strikes, Tick(tick))
            .unwrap()
            .unwrap();
        let b_now = copy_b
            .pieces_at(&time.strikes, Tick(tick))
            .unwrap()
            .unwrap();
        for (a, b) in a_now.iter().zip(&b_now) {
            let a_local_p = rotate_back(copy_a.turn(), sub(a.place, copy_a.at));
            let b_local_p = rotate_back(copy_b.turn(), sub(b.place, copy_b.at));
            let err = sub(a_local_p, b_local_p);
            assert!(
                dot(err, err).sqrt() < 1e-4,
                "tick {tick}: local places differ: {a_local_p:?} vs {b_local_p:?}"
            );
            let a_local_q = turn_after(turn_inv(copy_a.turn()), a.turn);
            let b_local_q = turn_after(turn_inv(copy_b.turn()), b.turn);
            assert!(
                quat_close(a_local_q, b_local_q, 1e-4),
                "tick {tick}: local turns differ: {a_local_q:?} vs {b_local_q:?}"
            );
        }
    }
}

#[test]
fn points_transform_by_object_at_and_yaw() {
    let (mut scene, _) = fixture();
    let mut dust = scene.object("still_box").unwrap().clone();
    dust.name = Name::new("dust").unwrap();
    dust.at = [10.0, 2.0, 3.0];
    dust.yaw = 90.0;
    let local_table = Table::default()
        .with("id", Column::U32(vec![1, 2]))
        .with(
            "rest_place",
            Column::Vec3(vec![[1.0, 0.0, 0.5], [0.0, 2.0, -1.0]]),
        )
        .with("rest_radius", Column::F32(vec![0.05, 0.08]));
    dust.build = Build::Points {
        table: local_table,
        operators: Default::default(),
    };
    scene.objects.push(dust);
    assert!(scene.check().is_empty());

    let (world_table, _) = scene.object("dust").unwrap().points().unwrap();
    let places = world_table.vec3s("rest_place").unwrap();
    // [1, 0, 0.5] rotated +90 deg around Z -> [0, 1, 0.5] + [10, 2, 3] = [10, 3, 3.5]
    let d0 = sub(places[0], [10.0, 3.0, 3.5]);
    assert!(dot(d0, d0).sqrt() < 1e-5, "{:?}", places[0]);
    // [0, 2, -1] rotated +90 deg around Z -> [-2, 0, -1] + [10, 2, 3] = [8, 2, 2]
    let d1 = sub(places[1], [8.0, 2.0, 2.0]);
    assert!(dot(d1, d1).sqrt() < 1e-5, "{:?}", places[1]);
}

#[test]
fn dots_are_refused_in_object_and_group_names_but_allowed_in_strikes() {
    let dotted_obj =
        fixture_text("scene.json").replace("\"name\": \"wall\"", "\"name\": \"tower.wall\"");
    let err = Scene::read("scene.json", &dotted_obj).unwrap_err();
    assert_eq!(err.code, "scene.dotted_name");
    assert!(err.place.is_some());
    assert!(err.next.contains("tower_wall"), "{}", err.next);

    let dotted_grp =
        fixture_text("scene.json").replace("\"name\": \"stones\"", "\"name\": \"tower.stones\"");
    let err = Scene::read("scene.json", &dotted_grp).unwrap_err();
    assert_eq!(err.code, "scene.dotted_name");
    assert!(err.place.is_some());
    assert!(err.next.contains("tower_stones"), "{}", err.next);

    // A stroke is for the members that the engine makes of parts and repeats. In a text it is refused,
    // for objects and groups together; in an unfolded scene it is good.
    let stroke = fixture_text("scene.json")
        .replace("\"name\": \"stones\"", "\"name\": \"stones/a\"")
        .replace("\"wall\"", "\"wall/3\"")
        .replace("\"class\": \"wall/3\"", "\"class\": \"wall\"");
    let err = Scene::read("scene.json", &stroke).unwrap_err();
    assert_eq!(
        (err.code.as_str(), err.more.len()),
        ("scene.stroke_name", 1),
        "{err:?}"
    );
    assert!(
        err.place.is_some() && err.next.contains("wall_3"),
        "{}",
        err.next
    );
    let (mut unfolded, _) = fixture();
    let member = Name::new("wall/3").unwrap();
    let wall = unfolded
        .objects
        .iter_mut()
        .find(|o| o.name.as_str() == "wall")
        .unwrap();
    wall.name = member.clone();
    unfolded.groups[0].members[2] = member;
    assert_eq!(unfolded.check(), []);

    // Strikes with dots (e.g. "box.hit") remain valid.
    let (scene, time) = fixture();
    assert!(scene.check().is_empty());
    assert!(scene.check_time(&time).is_empty());
}

#[test]
fn external_table_file_loads_validates_checks_digest_and_affects_identity() {
    let (inline_scene, _) = fixture();
    let wall_table = match &inline_scene.object("wall").unwrap().build {
        Build::Pieces { table, .. } => table.clone(),
        _ => unreachable!(),
    };
    let table_file = TableFile {
        schema: TABLE_SCHEMA.to_owned(),
        maker: TableMaker {
            script: "make_wall.py".to_owned(),
            parameters: BTreeMap::from([("rows".to_owned(), serde_json::json!(4))]),
            digest: Digest::of(b"make_wall.py:rows=4"),
        },
        columns: wall_table,
    };
    let table_text = serde_json::to_string_pretty(&table_file).unwrap();
    let table_digest = Digest::of(table_text.as_bytes());
    let short = &table_digest.to_string()[..8];
    let rel_path = format!("tables/wall.{short}.json");

    // Rewrite fixture scene JSON so `wall` uses the external table file + digest.
    let mut val: serde_json::Value = serde_json::from_str(&fixture_text("scene.json")).unwrap();
    let wall_obj = val["objects"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|o| o["name"] == "wall")
        .unwrap();
    wall_obj["build"]["table"] = serde_json::json!({
        "file": rel_path,
        "digest": table_digest.to_string(),
    });
    let external_scene_text = serde_json::to_string_pretty(&val).unwrap();

    // Pure-text Scene::read refuses external table references clearly.
    let read_err = Scene::read("scene.json", &external_scene_text).unwrap_err();
    assert_eq!(read_err.code, "scene.external_table");
    assert!(read_err.place.is_some());
    assert!(read_err.next.contains("Scene::load"));

    // Scene::load loads via in-memory callback without touching disk.
    let loaded = Scene::load("scene.json", &external_scene_text, |path| {
        assert_eq!(path, rel_path);
        Ok(table_text.clone())
    })
    .unwrap();
    assert_eq!(loaded, inline_scene);

    // Missing table file reports table.missing with place and next step.
    let missing_err = Scene::load("scene.json", &external_scene_text, |_| {
        Err("no such file".to_owned())
    })
    .unwrap_err();
    assert_eq!(missing_err.code, "table.missing");
    assert_eq!(missing_err.place.as_ref().unwrap().file, "scene.json");
    assert!(!missing_err.next.is_empty());

    // Tampered file bytes fail digest check.
    let tampered_text = table_text.replace("0.78", "0.79");
    let mismatch_err = Scene::load("scene.json", &external_scene_text, |_| {
        Ok(tampered_text.clone())
    })
    .unwrap_err();
    assert_eq!(mismatch_err.code, "table.digest_mismatch");
    assert!(mismatch_err.place.is_some());

    // Damaged JSON (without digest pin) reports table.invalid_json with table file + line.
    val["objects"][4]["build"]["table"] = serde_json::json!({"file": rel_path});
    let unpinned_scene_text = serde_json::to_string_pretty(&val).unwrap();
    let damaged_err = Scene::load("scene.json", &unpinned_scene_text, |_| {
        Ok("{\n  \"schema\": \"rendom.table/1\",\n  broken\n}".to_owned())
    })
    .unwrap_err();
    assert_eq!(damaged_err.code, "table.invalid_json");
    assert_eq!(damaged_err.place.as_ref().unwrap().file, rel_path);
    assert_eq!(damaged_err.place.as_ref().unwrap().line, 3);

    // Wrong table schema reports table.schema with table file + line.
    let bad_schema = table_text.replace("rendom.table/1", "rendom.table/99");
    let schema_err = Scene::load("scene.json", &unpinned_scene_text, |_| {
        Ok(bad_schema.clone())
    })
    .unwrap_err();
    assert_eq!(schema_err.code, "table.schema");
    assert_eq!(schema_err.place.as_ref().unwrap().file, rel_path);

    // Unfitting table (missing required rest_place column) reports attribute.missing at table file.
    let mut unfitting_tf = table_file.clone();
    unfitting_tf
        .columns
        .columns
        .remove(&Name::new("rest_place").unwrap());
    let unfitting_text = serde_json::to_string_pretty(&unfitting_tf).unwrap();
    let unfitting_err = Scene::load("scene.json", &unpinned_scene_text, |_| {
        Ok(unfitting_text.clone())
    })
    .unwrap_err();
    assert_eq!(unfitting_err.code, "attribute.missing");
    assert_eq!(unfitting_err.place.as_ref().unwrap().file, rel_path);

    // Changing one number in the table file changes the serialized scene digest (hashed by
    // FrameInputs::identity).
    let loaded_changed = Scene::load("scene.json", &unpinned_scene_text, |_| {
        Ok(tampered_text.clone())
    })
    .unwrap();
    let id_before = Digest::of(&serde_json::to_vec(&loaded).unwrap());
    let id_after = Digest::of(&serde_json::to_vec(&loaded_changed).unwrap());
    assert_ne!(id_before, id_after);
}

#[test]
fn careless_user_and_crash_inputs_fail_cleanly_without_panicking() {
    // 1. Truncated / empty / non-object JSON (simulating crash mid-write).
    let full = fixture_text("scene.json");
    for cut in [0, 1, 15, full.len() / 2, full.len() - 5] {
        let err = Scene::read("truncated.json", &full[..cut]).unwrap_err();
        assert_eq!(err.code, "scene.invalid_json");
        assert!(err.place.is_some());
    }
    assert_eq!(
        Scene::read("arr.json", "[1, 2, 3]").unwrap_err().code,
        "scene.invalid_value"
    );

    // 2. Path traversal and absolute paths in table references are refused.
    for bad_path in ["../escape.json", "/abs/table.json", ""] {
        let mut val: serde_json::Value = serde_json::from_str(&full).unwrap();
        val["objects"][4]["build"]["table"] = serde_json::json!({"file": bad_path});
        let text = serde_json::to_string_pretty(&val).unwrap();
        let err = Scene::load("scene.json", &text, |_| Ok(String::new())).unwrap_err();
        assert_eq!(err.code, "table.invalid_path", "path={bad_path}");
        assert!(err.place.is_some());
    }

    // 3. Cyclic groups, vertical camera, zero/overlapping shots, reversed keys.
    let cyclic = r#"{
  "schema": "rendom.scene/1", "name": "cyc", "frame": [1080, 1920], "seed": 1,
  "objects": [
    {"name": "box_a", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "m"}
  ],
  "groups": [
    {"name": "g1", "members": ["g2"]},
    {"name": "g2", "members": ["g1"]}
  ],
  "looks": {"m": {"kind": "material.plain", "values": {}}},
  "shots": [
    {"name": "s1", "from": 0, "to": 2, "camera": [
      {"at": 0, "pos": [0, 0, 0], "target": [0, 0, 10], "vfov": 30}
    ]}
  ]
}"#;
    let err = Scene::read("cyc.json", cyclic).unwrap_err();
    let mut codes = vec![err.code];
    codes.extend(err.more.into_iter().map(|e| e.code));
    assert!(codes.contains(&"scene.group_cycle".to_owned()), "{codes:?}");
    assert!(codes.contains(&"scene.bad_camera".to_owned()), "{codes:?}");

    // 4. Overlapping shots and out-of-order camera/track keys caught by check_time.
    let (mut scene, time) = fixture();
    scene.shots[1].from = rendom_core::When::tick(Tick(100_000)); // overlaps shot 0 (0..150_500)
    let dup_key = scene.shots[0].camera[0].clone();
    scene.shots[0].camera.push(dup_key); // out-of-order key
    let time_errs: Vec<String> = scene
        .check_time(&time)
        .into_iter()
        .map(|e| e.code)
        .collect();
    assert!(
        time_errs.contains(&"scene.shot_overlap".to_owned()),
        "{time_errs:?}"
    );
    assert!(
        time_errs.contains(&"scene.key_order".to_owned()),
        "{time_errs:?}"
    );

    // 5. Out-of-bounds tick returns clock.outside cleanly.
    assert_eq!(
        rendom_scene::state_at(&scene, &time.strikes, Tick(-1))
            .unwrap_err()
            .code,
        "clock.outside"
    );
}

/// Pieces name their shapes by number, a bad shape is refused with its name and place, and a scene without shapes says
/// nothing of them.
#[test]
fn shapes_are_checked_with_the_scene() {
    let cube: Vec<[f32; 4]> = (0..6)
        .map(|i| {
            let mut face = [0.0, 0.0, 0.0, 0.5];
            face[i / 2] = if i % 2 == 1 { 1.0 } else { -1.0 };
            face
        })
        .collect();
    let text = |of: &str, faces: &[[f32; 4]]| {
        format!(
            r#"{{"schema": "rendom.scene/1", "name": "s", "frame": [9, 16], "seed": 1,
 "objects": [{{"name": "wall", "class": "block", "size": [2, 1, 1], "at": [0, 0, 0], "look": "stone",
  "build": {{"kind": "pieces", "table": {{"id": {{"u32": [1, 2]}}, "rest_place": {{"vec3": [[0, 0, 0], [1, 0, 0]]}},
   "full_size": {{"vec3": [[1, 1, 1], [1, 1, 1]]}}, "shape": {{"u32": {of}}}}},
   "shapes": [
    {{"name": "lid", "faces": {}}}]}}}}],
 "looks": {{"stone": {{"kind": "material.slate"}}}},
 "shots": [{{"name": "a", "from": 0, "to": 1, "camera": [{{"at": 0, "pos": [0, -9, 0], "target": [0, 0, 0], "vfov": 30}}]}}]}}"#,
            serde_json::to_string(faces).unwrap()
        )
    };
    let scene = Scene::read("s.json", &text("[0, 1]", &cube)).unwrap();
    let (of, list) = scene.objects[0].shapes();
    assert_eq!((of, list[0].name.as_str()), (&[0, 1][..], "lid"));
    let refuse =
        |of: &str, faces: &[[f32; 4]]| Scene::read("s.json", &text(of, faces)).unwrap_err();
    let open = refuse("[0, 1]", &cube[..5]);
    assert_eq!(
        (open.code.as_str(), open.place.unwrap().line),
        ("shape.open", 6)
    );
    assert!(
        open.message.contains("\"lid\" of \"wall\""),
        "{}",
        open.message
    );
    assert_eq!(refuse("[0, 2]", &cube).code, "shape.unknown");

    let mut plain = scene.clone();
    if let Build::Pieces { shapes, table, .. } = &mut plain.objects[0].build {
        shapes.clear();
        table.columns.remove(&Name::new("shape").unwrap());
    }
    assert!(!serde_json::to_string(&plain).unwrap().contains("shape"));
}
