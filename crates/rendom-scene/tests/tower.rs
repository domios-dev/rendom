//! End-to-end verification of the proof tower scene, timeline, camera spline,
//! multi-error validation, strikes list, and rising core / rock distance field.

use rendom_core::math::{Vec3, dot, sub};
use rendom_core::{Camera, FilmTime, Name, TICKS_PER_SECOND, Tick, When};
use rendom_scene::{CameraKey, Ease, Scene, Shot, event_ticks, state_at};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

fn tower_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tower")
}

fn load_tower() -> (Scene, FilmTime) {
    let dir = tower_dir();
    let scene = Scene::load_file(dir.join("tower.scene.json")).unwrap();
    let time_text = std::fs::read_to_string(dir.join("time.json")).unwrap();
    let time: FilmTime = serde_json::from_str(&time_text).unwrap();
    (scene, time)
}

fn read_csv(name: &str) -> Vec<HashMap<String, String>> {
    let text = std::fs::read_to_string(tower_dir().join(name)).unwrap();
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines
        .next()
        .unwrap()
        .split(',')
        .map(|s| s.trim().to_owned())
        .collect();
    lines
        .map(|line| {
            header
                .iter()
                .cloned()
                .zip(line.split(',').map(|s| s.trim().to_owned()))
                .collect()
        })
        .collect()
}

fn f32_col(row: &HashMap<String, String>, k: &str) -> f32 {
    row[k].parse::<f32>().unwrap()
}

fn f64_col(row: &HashMap<String, String>, k: &str) -> f64 {
    row[k].parse::<f64>().unwrap()
}

fn u32_col(row: &HashMap<String, String>, k: &str) -> u32 {
    row[k].parse::<u32>().unwrap()
}

fn dist3(a: Vec3, b: Vec3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

#[test]
fn tower_scene_is_short_validates_and_matches_tables_row_by_row() {
    let scene_text = std::fs::read_to_string(tower_dir().join("tower.scene.json")).unwrap();
    let line_count = scene_text.lines().count();
    assert!(
        line_count < 150,
        "tower.scene.json should stay under 150 lines, got {line_count}"
    );
    // Must not inline stone coordinate lists in tower.scene.json.
    assert!(!scene_text.contains("rest_place"));

    let (scene, time) = load_tower();
    assert_eq!(scene.check(), []);
    assert_eq!(scene.check_time(&time), []);
    assert_eq!(scene.frame, [1080, 1920]);
    assert_eq!(time.rate.parts(), (24, 1));
    assert_eq!(time.end, Tick(240_000));

    let tower_group = scene.group("tower").unwrap();
    for required in ["tower_plinth", "tower_wall", "tower_roof"] {
        assert!(
            tower_group.members.iter().any(|m| m.as_str() == required),
            "group tower missing {required}"
        );
    }

    // Compare ALL 3,141 stones row by row against tests/fixtures/tower/stones.csv.
    let stones_csv = read_csv("stones.csv");
    assert_eq!(stones_csv.len(), 3141);
    let tower_hit = time.strikes.0[&Name::new("tower.hit").unwrap()].0;
    assert_eq!(tower_hit, time.rate.frame_to_tick(96).0);

    let mut seen_stones: BTreeMap<u32, (String, usize)> = BTreeMap::new();
    let mat_to_obj = [
        ("slate_plinth", "tower_plinth"),
        ("slate_wall", "tower_wall"),
        ("slate_roof", "tower_roof"),
    ];
    let mut world_tables = HashMap::new();
    let mut world_rests = HashMap::new();
    for (mat, obj_name) in mat_to_obj {
        let obj = scene.object(obj_name).unwrap();
        assert_eq!(obj.look.as_str(), mat);
        let (table, _) = obj.pieces().unwrap();
        let rest = table.pieces(obj.id()).unwrap();
        let ids = table.u32s("id").unwrap();
        for (row_idx, &id) in ids.iter().enumerate() {
            let prev = seen_stones.insert(id, (obj_name.to_owned(), row_idx));
            assert!(prev.is_none(), "duplicate stone id {id}");
        }
        world_tables.insert(obj_name.to_owned(), table);
        world_rests.insert(obj_name.to_owned(), rest);
    }
    assert_eq!(seen_stones.len(), stones_csv.len());

    for csv_row in &stones_csv {
        let id = u32_col(csv_row, "id");
        let (obj_name, r) = &seen_stones[&id];
        let table = &world_tables[obj_name];
        let p = &world_rests[obj_name][*r];

        assert_eq!(p.id, id);
        assert_eq!(p.seed, u32_col(csv_row, "seed"), "seed mismatch for stone {id}");

        let csv_rest = [
            f32_col(csv_row, "rest_x"),
            f32_col(csv_row, "rest_y"),
            f32_col(csv_row, "rest_z"),
        ];
        assert!(
            dist3(p.rest_place, csv_rest) < 1e-4,
            "stone {id} rest_place {:?} != {:?}",
            p.rest_place,
            csv_rest
        );

        let csv_rot = [
            f32_col(csv_row, "rot_x"),
            f32_col(csv_row, "rot_y"),
            f32_col(csv_row, "rot_z"),
            f32_col(csv_row, "rot_w"),
        ];
        for axis in 0..4 {
            assert!(
                (p.rest_turn[axis] - csv_rot[axis]).abs() < 1e-5,
                "stone {id} rest_turn {:?} != {:?}",
                p.rest_turn,
                csv_rot
            );
        }

        let csv_size = [
            f32_col(csv_row, "size_x"),
            f32_col(csv_row, "size_y"),
            f32_col(csv_row, "size_z"),
        ];
        assert!(dist3(p.full_size, csv_size) < 1e-5, "stone {id} size mismatch");

        let csv_anchor = [
            f32_col(csv_row, "anchor_x"),
            f32_col(csv_row, "anchor_y"),
            f32_col(csv_row, "anchor_z"),
        ];
        assert!(dist3(p.anchor_place, csv_anchor) < 1e-5, "stone {id} anchor mismatch");

        let csv_pat = [
            f32_col(csv_row, "pattern_offset_x"),
            f32_col(csv_row, "pattern_offset_y"),
            f32_col(csv_row, "pattern_offset_z"),
        ];
        assert!(
            dist3(p.pattern_offset, csv_pat) < 1e-4,
            "stone {id} pattern_offset mismatch"
        );

        let csv_start = [
            f32_col(csv_row, "start_x"),
            f32_col(csv_row, "start_y"),
            f32_col(csv_row, "start_z"),
        ];
        let start_place = table.vec3s("start_place").unwrap()[*r];
        assert!(
            dist3(start_place, csv_start) < 1e-4,
            "stone {id} start_place {:?} != {:?}",
            start_place,
            csv_start
        );

        let csv_spin = [
            f32_col(csv_row, "spin_x"),
            f32_col(csv_row, "spin_y"),
            f32_col(csv_row, "spin_z"),
        ];
        assert!(dist3(table.vec3s("spin").unwrap()[*r], csv_spin) < 1e-5);
        assert!((table.f32s("lift").unwrap()[*r] - f32_col(csv_row, "arc_lift_m")).abs() < 1e-5);

        let expected_arrive =
            (f64_col(csv_row, "arrive_s") * TICKS_PER_SECOND as f64).round() as i64 - tower_hit;
        assert_eq!(table.i32s("arrive").unwrap()[*r] as i64, expected_arrive);
    }

    // Compare ALL 30 window panes row by row against tests/fixtures/tower/panes.csv.
    let panes_csv = read_csv("panes.csv");
    assert_eq!(panes_csv.len(), 30);
    assert_eq!(
        scene.looks[&Name::new("tower_pane").unwrap()].kind.as_str(),
        "material.pane"
    );
    let mut seen_panes: BTreeMap<u32, (String, usize)> = BTreeMap::new();
    let mut pane_tables = HashMap::new();
    let mut pane_rests = HashMap::new();
    for obj_name in ["tower_windows_lit", "tower_windows_dark"] {
        let obj = scene.object(obj_name).unwrap();
        let (table, _) = obj.pieces().unwrap();
        let rest = table.pieces(obj.id()).unwrap();
        for (row_idx, &id) in table.u32s("id").unwrap().iter().enumerate() {
            assert!(seen_panes.insert(id, (obj_name.to_owned(), row_idx)).is_none());
        }
        pane_tables.insert(obj_name.to_owned(), table);
        pane_rests.insert(obj_name.to_owned(), rest);
    }
    assert_eq!(seen_panes.len(), panes_csv.len());

    for csv_row in &panes_csv {
        let id = u32_col(csv_row, "id");
        let (obj_name, r) = &seen_panes[&id];
        let expected_obj = if csv_row["material"] == "window_lit" {
            "tower_windows_lit"
        } else {
            "tower_windows_dark"
        };
        assert_eq!(obj_name, expected_obj);
        let _table = &pane_tables[obj_name];
        let p = &pane_rests[obj_name][*r];
        assert_eq!(p.seed, u32_col(csv_row, "seed"));
        let csv_c = [
            f32_col(csv_row, "center_x"),
            f32_col(csv_row, "center_y"),
            f32_col(csv_row, "center_z"),
        ];
        assert!(dist3(p.rest_place, csv_c) < 1e-4, "pane {id} center mismatch");
        let csv_s = [
            f32_col(csv_row, "size_x"),
            f32_col(csv_row, "size_y"),
            f32_col(csv_row, "size_z"),
        ];
        assert!(dist3(p.full_size, csv_s) < 1e-5, "pane {id} size mismatch");
        let csv_r = [
            f32_col(csv_row, "rot_x"),
            f32_col(csv_row, "rot_y"),
            f32_col(csv_row, "rot_z"),
            f32_col(csv_row, "rot_w"),
        ];
        for axis in 0..4 {
            assert!((p.rest_turn[axis] - csv_r[axis]).abs() < 1e-5);
        }
    }
}

#[test]
fn every_stone_locks_at_rest_after_arrival_and_last_stone_and_windows_hit_frame_96() {
    let (scene, time) = load_tower();
    let frame96 = time.rate.frame_to_tick(96);
    assert_eq!(frame96, Tick(192_000));
    let tower_hit = time.strikes.0[&Name::new("tower.hit").unwrap()];
    assert_eq!(tower_hit, frame96);

    let mut max_arrive_tick = i64::MIN;
    let mut last_stone_still_flying_at_191999 = false;

    for obj_name in ["tower_plinth", "tower_wall", "tower_roof"] {
        let obj = scene.object(obj_name).unwrap();
        let (table, graph) = obj.pieces().unwrap();
        let rest = table.pieces(obj.id()).unwrap();
        let arrives = table.i32s("arrive").unwrap();

        // Check every stone at frame 96 and frame 119: bit-for-bit resting!
        for check_tick in [frame96, time.rate.frame_to_tick(119)] {
            let now = rendom_motion::pieces_at(&table, obj.id(), graph, &time.strikes, check_tick)
                .unwrap();
            for (r, p) in rest.iter().zip(&now) {
                assert_eq!(p.place, r.rest_place, "{obj_name} id={} drifted", r.id);
                assert_eq!(p.turn, r.rest_turn, "{obj_name} id={} turned", r.id);
                assert_eq!(p.size, r.full_size);
                assert_eq!(p.at_rest, 1);
            }
        }

        // Check 1 tick before frame 96.
        let just_before =
            rendom_motion::pieces_at(&table, obj.id(), graph, &time.strikes, Tick(frame96.0 - 1))
                .unwrap();
        for (i, &rel) in arrives.iter().enumerate() {
            let arr_tick = tower_hit.0 + i64::from(rel);
            if arr_tick > max_arrive_tick {
                max_arrive_tick = arr_tick;
            }
            if arr_tick == frame96.0 && just_before[i].at_rest == 0 {
                last_stone_still_flying_at_191999 = true;
            }
        }

        // Sample individual stones at their exact arrival tick and 1 tick after: zero drift!
        let step = (rest.len() / 25).max(1);
        for i in (0..rest.len()).step_by(step) {
            let arr_tick = Tick(tower_hit.0 + i64::from(arrives[i]));
            for dt in [0_i64, 1, 2000] {
                let t = Tick(arr_tick.0 + dt);
                let now =
                    rendom_motion::pieces_at(&table, obj.id(), graph, &time.strikes, t).unwrap();
                assert_eq!(now[i].place, rest[i].rest_place);
                assert_eq!(now[i].turn, rest[i].rest_turn);
                assert_eq!(now[i].at_rest, 1);
            }
        }
    }

    assert_eq!(max_arrive_tick, frame96.0);
    assert!(
        last_stone_still_flying_at_191999,
        "last stone must still be in flight 1 tick before frame 96"
    );

    // Window glow track `tower_pane.glow` rises on exact frame 96 and holds after.
    let glow_key = Name::new("tower_pane.glow").unwrap();
    assert_eq!(
        state_at(&scene, &time.strikes, Tick(0)).unwrap().values[&glow_key],
        0.0
    );
    assert_eq!(
        state_at(&scene, &time.strikes, time.rate.frame_to_tick(95))
            .unwrap()
            .values[&glow_key],
        0.0
    );
    assert_eq!(
        state_at(&scene, &time.strikes, Tick(frame96.0 - 1))
            .unwrap()
            .values[&glow_key],
        0.0
    );
    let glow_96 = state_at(&scene, &time.strikes, frame96).unwrap().values[&glow_key];
    assert!(glow_96 > 0.0, "windows must light up at frame 96");
    for f in 96..120 {
        let g = state_at(&scene, &time.strikes, time.rate.frame_to_tick(f))
            .unwrap()
            .values[&glow_key];
        assert_eq!(g, glow_96, "window glow must hold steady at frame {f}");
    }
}

#[test]
fn twenty_random_moments_evaluated_alone_match_in_order_evaluation() {
    let (scene, time) = load_tower();
    // 20 deterministic pseudo-random moments across frames and sub-frame ticks.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut random_ticks = Vec::with_capacity(20);
    for _ in 0..20 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let tick = ((state >> 16) % (time.end.0 as u64)) as i64;
        random_ticks.push(Tick(tick));
    }

    // Evaluate all frames 0..120 + all 20 random ticks in strict chronological order.
    let mut ordered_ticks: Vec<Tick> = (0..120).map(|f| time.rate.frame_to_tick(f)).collect();
    ordered_ticks.extend(random_ticks.iter().copied());
    ordered_ticks.sort();
    ordered_ticks.dedup();

    let mut in_order_states = HashMap::new();
    let mut in_order_wall = HashMap::new();
    let wall = scene.object("tower_wall").unwrap();
    let (wall_table, wall_graph) = wall.pieces().unwrap();

    for &t in &ordered_ticks {
        in_order_states.insert(t, state_at(&scene, &time.strikes, t).unwrap());
        if random_ticks.contains(&t) {
            in_order_wall.insert(
                t,
                rendom_motion::pieces_at(&wall_table, wall.id(), wall_graph, &time.strikes, t)
                    .unwrap(),
            );
        }
    }

    // Now evaluate each of the 20 random moments alone, out of order, from a freshly loaded scene.
    for &t in random_ticks.iter().rev() {
        let (fresh_scene, fresh_time) = load_tower();
        let alone_state = state_at(&fresh_scene, &fresh_time.strikes, t).unwrap();
        assert_eq!(alone_state, in_order_states[&t]);
        let alone_wall = fresh_scene
            .object("tower_wall")
            .unwrap()
            .pieces_at(&fresh_time.strikes, t)
            .unwrap()
            .unwrap();
        assert_eq!(alone_wall, in_order_wall[&t]);
    }
}

#[test]
fn tower_camera_agrees_with_layout_camera_at_every_one_of_120_frames() {
    let (scene, time) = load_tower();
    let cam_csv = read_csv("camera.csv");
    assert_eq!(cam_csv.len(), 120);

    for row in &cam_csv {
        let frame: i64 = row["frame"].parse().unwrap();
        let tick = time.rate.frame_to_tick(frame);
        let cam = state_at(&scene, &time.strikes, tick).unwrap().camera;
        let csv_pos = [
            f32_col(row, "pos_x"),
            f32_col(row, "pos_y"),
            f32_col(row, "pos_z"),
        ];
        let csv_tgt = [
            f32_col(row, "target_x"),
            f32_col(row, "target_y"),
            f32_col(row, "target_z"),
        ];
        let csv_vfov = f32_col(row, "vfov_deg");

        let pos_err = dist3(cam.pos, csv_pos);
        let tgt_err = dist3(cam.target, csv_tgt);
        let vfov_err = (cam.vfov - csv_vfov).abs();
        assert!(
            pos_err < 2.5e-4,
            "frame {frame}: pos err {pos_err} m ({:?} vs {:?})",
            cam.pos,
            csv_pos
        );
        assert!(
            tgt_err < 2.5e-4,
            "frame {frame}: target err {tgt_err} m ({:?} vs {:?})",
            cam.target,
            csv_tgt
        );
        assert!(
            vfov_err < 1e-4,
            "frame {frame}: vfov err {vfov_err} ({} vs {})",
            cam.vfov,
            csv_vfov
        );
    }
}

#[test]
fn camera_path_has_continuous_position_and_speed_and_never_overshoots_keys() {
    // 1. Check the tower shot across fine samples inside [0, 240_000).
    let (scene, time) = load_tower();
    let shot = &scene.shots[0];
    let n_samples = 480i64;
    let dt_ticks = time.end.0 / n_samples;
    let dt_s = dt_ticks as f64 / TICKS_PER_SECOND as f64;
    let positions: Vec<Vec3> = (0..n_samples)
        .map(|k| state_at(&scene, &time.strikes, Tick(k * dt_ticks)).unwrap().camera.pos)
        .collect();
    let velocities: Vec<[f64; 3]> = positions
        .windows(2)
        .map(|w| {
            [
                (f64::from(w[1][0]) - f64::from(w[0][0])) / dt_s,
                (f64::from(w[1][1]) - f64::from(w[0][1])) / dt_s,
                (f64::from(w[1][2]) - f64::from(w[0][2])) / dt_s,
            ]
        })
        .collect();
    for (k, w) in velocities.windows(2).enumerate() {
        let dv = ((w[1][0] - w[0][0]).powi(2)
            + (w[1][1] - w[0][1]).powi(2)
            + (w[1][2] - w[0][2]).powi(2))
        .sqrt();
        assert!(
            dv < 0.05,
            "tower camera speed jump at sample {k}: dv={dv:.5} m/s"
        );
    }
    // Check no overshoot between every pair of camera keys in the tower shot.
    for pair in shot.camera.windows(2) {
        let t0 = pair[0].at.resolve(&time.strikes).unwrap().0;
        let t1 = pair[1].at.resolve(&time.strikes).unwrap().0;
        for s in 1..10 {
            let t = Tick(t0 + (t1 - t0) * s / 10);
            if t >= time.end {
                continue;
            }
            let c = state_at(&scene, &time.strikes, t).unwrap().camera;
            for axis in 0..3 {
                let lo = pair[0].camera.pos[axis].min(pair[1].camera.pos[axis]) - 1e-5;
                let hi = pair[0].camera.pos[axis].max(pair[1].camera.pos[axis]) + 1e-5;
                assert!(
                    (lo..=hi).contains(&c.pos[axis]),
                    "tower camera overshot on axis {axis} at tick {}: {} not in [{lo}, {hi}]",
                    t.0,
                    c.pos[axis]
                );
            }
        }
    }

    // 2. Stress test PCHIP spline with steep step, plateau, extremum, and non-uniform spacing!
    let mut stress = scene.clone();
    let stress_keys = vec![
        (0.0, [0.0, -50.0, 5.0]),
        (0.5, [0.0, -50.0, 5.0]),    // flat plateau
        (1.0, [20.0, -30.0, 15.0]),  // steep jump up
        (2.5, [20.0, -30.0, 15.0]),  // flat top (classic overshoot trap for Catmull-Rom!)
        (3.2, [5.0, -45.0, 2.0]),    // reversal down
        (5.0, [18.0, -60.0, 8.0]),   // reversal back up
    ];
    stress.shots = vec![Shot {
        name: Name::new("stress").unwrap(),
        from: When::tick(Tick(0)),
        to: When::tick(Tick(240_000)),
        shutter: 0.0,
        path: rendom_scene::ShotPath::Line,
        camera: stress_keys
            .iter()
            .map(|&(sec, pos)| CameraKey {
                at: When::tick(Tick::from_seconds(sec)),
                ease: Ease::Spline,
                corner: false,
                camera: Camera {
                    pos,
                    target: [10.0, 0.0, 5.0],
                    vfov: 30.0,
                    focus: 40.0,
                    aperture: 0.0,
                    shift: [0.0, 0.0],
                },
            })
            .collect(),
    }];

    // Zero overshoot across every segment!
    for pair in stress_keys.windows(2) {
        let t0 = Tick::from_seconds(pair[0].0).0;
        let t1 = Tick::from_seconds(pair[1].0).0;
        for step in 0..=40 {
            let t = Tick((t0 + (t1 - t0) * step / 40).min(239_999));
            let pos = state_at(&stress, &time.strikes, t).unwrap().camera.pos;
            for axis in 0..3 {
                let lo = pair[0].1[axis].min(pair[1].1[axis]) - 1e-5;
                let hi = pair[0].1[axis].max(pair[1].1[axis]) + 1e-5;
                assert!(
                    (lo..=hi).contains(&pos[axis]),
                    "spline overshot axis {axis} at tick {}: {} not in [{lo}, {hi}]",
                    t.0,
                    pos[axis]
                );
            }
        }
    }

    // Continuous velocity across EVERY interior knot (left derivative == right derivative)!
    let eps_ticks = 48_i64; // 1 ms
    let eps_s = eps_ticks as f64 / TICKS_PER_SECOND as f64;
    for &(sec, _) in &stress_keys[1..stress_keys.len() - 1] {
        let tk = Tick::from_seconds(sec).0;
        let p_minus = state_at(&stress, &time.strikes, Tick(tk - eps_ticks))
            .unwrap()
            .camera
            .pos;
        let p_mid = state_at(&stress, &time.strikes, Tick(tk)).unwrap().camera.pos;
        let p_plus = state_at(&stress, &time.strikes, Tick(tk + eps_ticks))
            .unwrap()
            .camera
            .pos;
        for axis in 0..3 {
            let v_left = (f64::from(p_mid[axis]) - f64::from(p_minus[axis])) / eps_s;
            let v_right = (f64::from(p_plus[axis]) - f64::from(p_mid[axis])) / eps_s;
            assert!(
                (v_left - v_right).abs() < 0.5,
                "speed jump at knot {sec}s axis {axis}: left={v_left:.3}, right={v_right:.3}"
            );
        }
    }
}

#[test]
fn five_different_mistakes_are_all_reported_in_one_run_with_place_and_next_step() {
    let broken = r#"{
  "schema": "rendom.scene/99",
  "name": "bad_film",
  "frame": [0, 1920],
  "seed": 1,
  "objects": [
    {"name": "box_a", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0], "look": "missing_look"},
    {"name": "box_a", "class": "block", "size": [-2, 1, 1], "at": [2, 0, 0], "look": "stone"}
  ],
  "groups": [],
  "looks": {
    "stone": {"kind": "material.plain", "values": {}}
  },
  "tracks": {},
  "shots": [
    {"name": "s1", "from": 0, "to": 5, "shutter": 1.5, "camera": []}
  ]
}"#;
    let err = Scene::read("broken.scene.json", broken).unwrap_err();
    let mut all = vec![err.clone()];
    all.extend(err.more.clone());

    let codes: Vec<&str> = all.iter().map(|e| e.code.as_str()).collect();
    // Expect all 7 distinct mistakes in one run (exceeds the 5-mistake criterion!).
    assert!(all.len() >= 5, "expected at least 5 mistakes, got {codes:?}");
    for expected_code in [
        "scene.schema",
        "scene.frame",
        "scene.duplicate_name",
        "scene.unknown_name",
        "scene.bad_size",
        "scene.bad_shutter",
        "scene.no_camera",
    ] {
        assert!(
            codes.contains(&expected_code),
            "missing {expected_code} in {codes:?}"
        );
    }
    for e in &all {
        let place = e
            .place
            .as_ref()
            .unwrap_or_else(|| panic!("error {} has no place", e.code));
        assert_eq!(place.file, "broken.scene.json");
        assert!(place.line >= 2, "error {} had line {}", e.code, place.line);
        assert!(!e.next.trim().is_empty(), "error {} has empty next step", e.code);
    }

    // Also verify layout relations & camera wishes are refused together with clear messages.
    let layout_scene = r#"{
  "schema": "rendom.scene/1",
  "name": "castle",
  "clock": "clock.json",
  "frame": [1080, 1920],
  "seed": 11,
  "objects": [
    {"name": "base", "class": "rock", "size": [15, 10, 2], "on": "table", "look": "wet_rock"},
    {"name": "wall", "class": "wall", "size": ["base+0.3", 0.2, 1.0], "right_of": "base", "look": "wet_rock"}
  ],
  "groups": [
    {"name": "castle", "members": ["base"], "centre_x": "base"}
  ],
  "looks": {"wet_rock": {"kind": "material.plain", "values": {}}},
  "shots": [
    {"name": "s1", "from": 0, "to": 5, "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32}}}}
  ]
}"#;
    let layout_err = Scene::read("layout.scene.json", layout_scene).unwrap_err();
    let mut layout_all = vec![layout_err.clone()];
    layout_all.extend(layout_err.more.clone());
    assert!(
        layout_all.len() >= 5,
        "expected >= 5 layout refusals, got {}",
        layout_all.len()
    );
    for e in &layout_all {
        assert_eq!(e.code, "scene.unsolved_layout");
        assert!(e.place.is_some());
        assert!(
            e.next.contains("rendom-layout"),
            "next step should mention rendom-layout: {}",
            e.next
        );
    }
}

#[test]
fn timeline_gives_strikes_and_cuts_as_plain_ticks_including_frame_96() {
    let (scene, time) = load_tower();
    let ticks: Vec<i64> = event_ticks(&scene, &time).unwrap();
    let frame96 = time.rate.frame_to_tick(96).0;
    assert!(ticks.contains(&frame96), "frame 96 ({frame96}) missing from {ticks:?}");

    // Compare against strikes.csv: all 6 build strikes must appear in exact sorted order.
    let strikes_csv = read_csv("strikes.csv");
    let expected_ticks: Vec<i64> = strikes_csv
        .iter()
        .map(|r| time.rate.frame_to_tick(r["frame"].parse().unwrap()).0)
        .collect();
    assert_eq!(ticks, expected_ticks);

    // Every strike in time.strikes is covered, and the Hold transition on tower_pane.glow is covered.
    for t in time.strikes.0.values() {
        assert!(ticks.contains(&t.0));
    }
    let glow_on = scene.tracks[&Name::new("tower_pane.glow").unwrap()].keys[1]
        .at
        .resolve(&time.strikes)
        .unwrap();
    assert!(ticks.contains(&glow_on.0));

    // Also check a multi-shot fixture has its cut in event_ticks.
    let first_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/first");
    let first_scene = Scene::load_file(first_dir.join("scene.json")).unwrap();
    let first_time: FilmTime =
        serde_json::from_str(&std::fs::read_to_string(first_dir.join("time.json")).unwrap())
            .unwrap();
    let first_events = event_ticks(&first_scene, &first_time).unwrap();
    assert_eq!(first_events, vec![48_000, 150_500]);
}

// ---------------------------------------------------------------------------
// Plain CPU mirror of tests/fixtures/tower/shaders/field.slang for core & rock SDF checks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct FrustumSeg {
    z_bot: f32,
    z_top: f32,
    r_bot: f32,
    r_top: f32,
}

struct ParsedField {
    tower_core_id: u32,
    rock_id: u32,
    axis: [f32; 2],
    core_z_min: f32,
    rock_z_top: f32,
    core_segs: Vec<FrustumSeg>,
    core_steps: Vec<(i32, f32)>,
    rock_segs: Vec<FrustumSeg>,
}

fn parse_field_slang(text: &str) -> ParsedField {
    let parse_hex = |prefix: &str| -> u32 {
        let line = text.lines().find(|l| l.contains(prefix)).unwrap();
        let hex = line.split("0x").nth(1).unwrap().split('u').next().unwrap();
        u32::from_str_radix(hex, 16).unwrap()
    };
    let parse_const_f32 = |prefix: &str| -> f32 {
        let line = text.lines().find(|l| l.contains(prefix)).unwrap();
        line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
    };
    let axis_line = text.lines().find(|l| l.contains("TOWER_AXIS")).unwrap();
    let axis_inner = axis_line.split("float2(").nth(1).unwrap().split(')').next().unwrap();
    let axis_parts: Vec<f32> = axis_inner.split(',').map(|s| s.trim().parse().unwrap()).collect();

    let parse_frustums = |marker: &str| -> Vec<FrustumSeg> {
        let mut out = Vec::new();
        let mut inside = false;
        for line in text.lines() {
            if line.contains(marker) {
                inside = true;
                continue;
            }
            if inside {
                if line.trim().starts_with("};") {
                    break;
                }
                let inner = line.trim().trim_start_matches('{').trim_end_matches("},").trim();
                let nums: Vec<f32> = inner.split(',').map(|s| s.trim().parse().unwrap()).collect();
                out.push(FrustumSeg {
                    z_bot: nums[0],
                    z_top: nums[1],
                    r_bot: nums[2],
                    r_top: nums[3],
                });
            }
        }
        out
    };

    let mut core_steps = Vec::new();
    let mut in_steps = false;
    for line in text.lines() {
        if line.contains("CORE_STEPS[") {
            in_steps = true;
            continue;
        }
        if in_steps {
            if line.trim().starts_with("};") {
                break;
            }
            let inner = line.trim().trim_start_matches('{').trim_end_matches("},").trim();
            let parts: Vec<&str> = inner.split(',').collect();
            core_steps.push((
                parts[0].trim().parse::<i32>().unwrap(),
                parts[1].trim().parse::<f32>().unwrap(),
            ));
        }
    }

    ParsedField {
        tower_core_id: parse_hex("static const uint TOWER_CORE"),
        rock_id: parse_hex("static const uint ROCK"),
        axis: [axis_parts[0], axis_parts[1]],
        core_z_min: parse_const_f32("static const float CORE_Z_MIN"),
        rock_z_top: parse_const_f32("static const float ROCK_Z_TOP"),
        core_segs: parse_frustums("CORE_SEGS["),
        core_steps,
        rock_segs: parse_frustums("ROCK_SEGS["),
    }
}

impl ParsedField {
    fn sd_seg2(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
        let pax = px - ax;
        let pay = py - ay;
        let bax = bx - ax;
        let bay = by - ay;
        let t = ((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-12)).clamp(0.0, 1.0);
        (pax - bax * t).hypot(pay - bay * t)
    }

    fn core_top_at(&self, tick: i32) -> f32 {
        let mut z_clip = self.core_steps[0].1;
        for &(st, z) in &self.core_steps {
            if st <= tick {
                z_clip = z;
            } else {
                break;
            }
        }
        z_clip
    }

    fn sd_core(&self, p: [f32; 3], tick: i32) -> f32 {
        let z_clip = self.core_top_at(tick);
        if z_clip <= self.core_z_min + 0.01 {
            return 1e6;
        }
        let rho = (p[0] - self.axis[0]).hypot(p[1] - self.axis[1]);
        let mut d = 1e6_f32;
        let z_low = self.core_segs[0].z_bot;
        let r_low = self.core_segs[0].r_bot;
        let mut z_high = z_low;
        let mut r_high = r_low;
        let mut inside = false;
        for s in &self.core_segs {
            if s.z_bot >= z_clip {
                continue;
            }
            let z1 = s.z_top.min(z_clip);
            let u1 = (z1 - s.z_bot) / (s.z_top - s.z_bot).max(1e-6);
            let r1 = s.r_bot + (s.r_top - s.r_bot) * u1;
            d = d.min(Self::sd_seg2(rho, p[2], s.r_bot, s.z_bot, r1, z1));
            if p[2] >= s.z_bot && p[2] <= z1 {
                let u = (p[2] - s.z_bot) / (z1 - s.z_bot).max(1e-6);
                let r_here = s.r_bot + (r1 - s.r_bot) * u;
                if rho <= r_here {
                    inside = true;
                }
            }
            z_high = z1;
            r_high = r1;
        }
        d = d.min((rho - r_low).max(0.0).hypot(p[2] - z_low));
        d = d.min((rho - r_high).max(0.0).hypot(p[2] - z_high));
        if inside { -d } else { d }
    }

    fn sd_rock(&self, p: [f32; 3]) -> f32 {
        let rho = (p[0] - self.axis[0]).hypot(p[1] - self.axis[1]);
        let mut d_base = 1e6_f32;
        let mut inside = false;
        for s in &self.rock_segs {
            d_base = d_base.min(Self::sd_seg2(rho, p[2], s.r_bot, s.z_bot, s.r_top, s.z_top));
            if p[2] >= s.z_bot && p[2] <= s.z_top {
                let u = (p[2] - s.z_bot) / (s.z_top - s.z_bot).max(1e-6);
                let r_here = s.r_bot + (s.r_top - s.r_bot) * u;
                if rho <= r_here {
                    inside = true;
                }
            }
        }
        let top_s = self.rock_segs[0];
        let bot_s = self.rock_segs[self.rock_segs.len() - 1];
        d_base = d_base.min((rho - top_s.r_top).max(0.0).hypot(p[2] - top_s.z_top));
        d_base = d_base.min((rho - bot_s.r_bot).max(0.0).hypot(p[2] - bot_s.z_bot));
        if inside {
            d_base = -d_base;
        }
        let qx = p[0] - self.axis[0];
        let qy = p[1] - self.axis[1];
        let qz = p[2] - self.rock_z_top;
        let mt = (-qz / 1.6).clamp(0.0, 1.0);
        let mask = mt * mt * (3.0 - 2.0 * mt);
        let s1 = (2.6 * qz + 0.45 * (0.22 * qx + 0.17 * qy).sin()).sin();
        let s2 = (5.4 * qz + 0.35 * (0.31 * qy - 0.27 * qx).cos()).sin();
        let ledges = 0.14 * s1 + 0.06 * s2;
        let c1 = (0.42 * qx + 0.35 * qy + 0.12 * qz).sin();
        let c2 = (0.58 * qx - 0.49 * qy + 0.18 * qz).sin();
        let cracks = 0.12 * (-12.0 * c1 * c1).exp() + 0.09 * (-14.0 * c2 * c2).exp();
        (d_base + mask * (ledges + cracks)) / 2.6
    }
}

#[test]
fn core_never_stands_above_built_wall_and_field_distance_never_overestimates() {
    let (scene, time) = load_tower();
    let slang_text = std::fs::read_to_string(tower_dir().join("shaders/field.slang")).unwrap();
    let field = parse_field_slang(&slang_text);

    // Shader object IDs must match the scene's object IDs.
    assert_eq!(field.tower_core_id, scene.object("tower_core").unwrap().id().0);
    assert_eq!(field.rock_id, scene.object("rock").unwrap().id().0);

    // 1. Check EVERY ONE of the 120 frames: core never stands above the built wall.
    let stones_csv = read_csv("stones.csv");
    let stone_info: Vec<(i64, f32, f32)> = stones_csv
        .iter()
        .map(|r| {
            let arr = (f64_col(r, "arrive_s") * TICKS_PER_SECOND as f64).round() as i64;
            let rz = f32_col(r, "rest_z");
            let hz = 0.5 * f32_col(r, "size_z");
            (arr, rz - hz, rz + hz)
        })
        .collect();

    for frame in 0..120_i64 {
        let tick = time.rate.frame_to_tick(frame).0;
        let z_clip = field.core_top_at(tick as i32);

        let mut max_settled_top = 0.0_f32;
        let mut min_unsettled_bot = f32::INFINITY;
        for &(arr, bot, top) in &stone_info {
            if arr <= tick {
                max_settled_top = max_settled_top.max(top);
            } else {
                min_unsettled_bot = min_unsettled_bot.min(bot);
            }
        }

        if frame <= 11 {
            assert!(
                z_clip <= field.core_z_min + 1e-4,
                "frame {frame}: core should be hidden, got z_clip={z_clip}"
            );
        }
        if frame >= 96 {
            assert!(
                (z_clip - 50.76).abs() < 1e-3,
                "frame {frame}: core should reach full height 50.76, got {z_clip}"
            );
        }
        if z_clip <= field.core_z_min + 0.01 {
            // Core is completely hidden before the first course settles.
            assert!(
                field.sd_core([field.axis[0], field.axis[1], 1.0], tick as i32) > 1e5,
                "frame {frame}: hidden core must return large positive distance"
            );
        } else {
            assert!(
                z_clip <= max_settled_top + 1e-4,
                "frame {frame}: core ({z_clip}) stands above built wall ({max_settled_top})"
            );
            if min_unsettled_bot.is_finite() {
                assert!(
                    z_clip <= min_unsettled_bot + 1e-4,
                    "frame {frame}: core ({z_clip}) protrudes into unsettled wall ({min_unsettled_bot})"
                );
            }
        }
        // Any point strictly above z_clip has positive sd_core (never solid above z_clip!).
        let above = [field.axis[0], field.axis[1], z_clip + 0.05];
        assert!(
            field.sd_core(above, tick as i32) > 0.0,
            "frame {frame}: sd_core is <= 0 above z_clip={z_clip}"
        );
    }

    // 2. Conservative SDF proof: |f(p + dp) - f(p)| <= ||dp|| (1-Lipschitz => d <= true distance)
    //    checked across thousands of points for BOTH core (multiple frames) and rock.
    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 40) as f32) / ((1u32 << 24) as f32)
    };

    for &frame in &[26_i64, 48, 71, 96] {
        let tick = time.rate.frame_to_tick(frame).0 as i32;
        for _ in 0..1500 {
            let p = [
                field.axis[0] + (next_f() * 2.0 - 1.0) * 14.0,
                field.axis[1] + (next_f() * 2.0 - 1.0) * 14.0,
                -5.0 + next_f() * 62.0,
            ];
            let dir = [next_f() * 2.0 - 1.0, next_f() * 2.0 - 1.0, next_f() * 2.0 - 1.0];
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-4);
            let step = 0.02 + next_f() * 1.5;
            let q = [
                p[0] + dir[0] / len * step,
                p[1] + dir[1] / len * step,
                p[2] + dir[2] / len * step,
            ];
            let lip = (field.sd_core(q, tick) - field.sd_core(p, tick)).abs() / step;
            assert!(
                lip <= 1.001,
                "core SDF overestimated gradient (L={lip:.4}) at frame {frame} p={p:?}"
            );
        }
    }

    // Direct brute-force distance check for core at frame 96 against dense true surface points:
    // every exterior query point p MUST have sd_core(p) <= true Euclidean distance to surface.
    let tick96 = time.rate.frame_to_tick(96).0 as i32;
    let mut core_surface = Vec::new();
    for s in &field.core_segs {
        for iz in 0..=20 {
            let u = iz as f32 / 20.0;
            let z = s.z_bot + (s.z_top - s.z_bot) * u;
            let r = s.r_bot + (s.r_top - s.r_bot) * u;
            for ia in 0..32 {
                let a = ia as f32 * std::f32::consts::TAU / 32.0;
                core_surface.push([field.axis[0] + r * a.cos(), field.axis[1] + r * a.sin(), z]);
            }
        }
    }
    for _ in 0..200 {
        let p = [
            field.axis[0] + (next_f() * 2.0 - 1.0) * 16.0,
            field.axis[1] + (next_f() * 2.0 - 1.0) * 16.0,
            -4.0 + next_f() * 60.0,
        ];
        let d = field.sd_core(p, tick96);
        if d > 0.0 {
            let upper_bound = core_surface
                .iter()
                .map(|&q| dist3(p, q))
                .fold(f32::INFINITY, f32::min);
            assert!(
                d <= upper_bound + 1e-3,
                "sd_core({p:?}) = {d} exceeded upper bound {upper_bound}"
            );
        }
    }

    // 3. Rock SDF: 1-Lipschitz everywhere AND genuinely rugged (ledges & cracks), flat top plateau.
    for _ in 0..3000 {
        let p = [
            field.axis[0] + (next_f() * 2.0 - 1.0) * 22.0,
            field.axis[1] + (next_f() * 2.0 - 1.0) * 22.0,
            -26.0 + next_f() * 32.0,
        ];
        let dir = [next_f() * 2.0 - 1.0, next_f() * 2.0 - 1.0, next_f() * 2.0 - 1.0];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-4);
        let step = 0.02 + next_f() * 1.5;
        let q = [
            p[0] + dir[0] / len * step,
            p[1] + dir[1] / len * step,
            p[2] + dir[2] / len * step,
        ];
        let lip = (field.sd_rock(q) - field.sd_rock(p)).abs() / step;
        assert!(
            lip <= 1.001,
            "rock SDF overestimated gradient (L={lip:.4}) at p={p:?}"
        );
    }

    // Verify top plateau at z = 0 is flat (inside radius 7.4 m) and cliff below has ledges/cracks.
    let d_top_center = field.sd_rock([field.axis[0], field.axis[1], 0.0]);
    assert!(d_top_center.abs() < 1e-4, "rock top should sit at z=0, got {d_top_center}");

    // Sample azimuth around cliff at z = -6.5 m (profile r = 8.95 m): non-zero variation <= 0.45 m.
    let mut min_r = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;
    for ia in 0..72 {
        let a = ia as f32 * std::f32::consts::TAU / 72.0;
        // Bisect surface radius where sd_rock == 0
        let (mut lo, mut hi) = (7.5_f32, 10.5_f32);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let pt = [field.axis[0] + mid * a.cos(), field.axis[1] + mid * a.sin(), -6.5];
            if field.sd_rock(pt) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        min_r = min_r.min(r);
        max_r = max_r.max(r);
        assert!(
            (r - 8.95).abs() <= 0.45,
            "rock displacement exceeded 0.45 m budget at z=-6.5: r={r}"
        );
    }
    assert!(
        max_r - min_r > 0.15,
        "rock should have ledges and cracks, not a smooth cylinder (span={:.3} m)",
        max_r - min_r
    );
}

#[test]
fn shot_path_spline_is_c1_no_overshoot_honors_corner_and_per_stretch_ease_and_preserves_legacy() {
    use rendom_core::Strikes;
    use rendom_scene::camera_at;
    let strikes = Strikes::default();
    let legacy_json = r#"{
        "schema": "rendom.scene/1",
        "name": "legacy_cam",
        "frame": [16, 9],
        "seed": 1,
        "objects": [
            {"name": "floor", "class": "stage", "size": [20, 20, 0.2], "at": [0, 0, -0.1], "look": "g"}
        ],
        "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.2, 0.2, 0.2]}}},
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 2,
            "camera": [
                {"at": 0, "pos": [-2.4, -4.6, 1.5], "target": [0, 0, 0.8], "vfov": 38},
                {"at": 1, "pos": [0.0, -3.6, 1.9], "target": [0, 0, 0.8], "vfov": 35},
                {"at": 2, "pos": [2.4, -4.6, 1.5], "target": [0, 0, 0.8], "vfov": 32}
            ]
        }]
    }"#;
    let legacy: Scene = serde_json::from_str(legacy_json).unwrap();
    let serialized = serde_json::to_string(&legacy).unwrap();
    assert!(!serialized.contains("\"path\""), "legacy scene must omit path: {serialized}");
    assert!(!serialized.contains("\"corner\""), "legacy scene must omit corner: {serialized}");

    // Legacy defaults to straight chords: at t=0.5, y is exact midpoint -4.1.
    let mid_legacy = camera_at(&legacy, &strikes, Tick::from_seconds(0.5)).unwrap();
    assert!((mid_legacy.pos[1] - (-4.1)).abs() < 1e-4, "got {}", mid_legacy.pos[1]);

    // Smooth spline shot: smooth arch through Key 1, C1 velocity across Key 1, zero overshoot.
    let mut spline = legacy.clone();
    spline.shots[0].path = rendom_scene::ShotPath::Spline;
    let mid_spline = camera_at(&spline, &strikes, Tick::from_seconds(0.5)).unwrap();
    assert!(
        mid_spline.pos[1] > -4.0 && mid_spline.pos[1] < -3.6,
        "spline should arch smoothly above straight chord without overshoot, got {}",
        mid_spline.pos[1]
    );
    let dt = 0.002;
    let c_before = camera_at(&spline, &strikes, Tick::from_seconds(1.0 - dt)).unwrap();
    let c_at = camera_at(&spline, &strikes, Tick::from_seconds(1.0)).unwrap();
    let c_after = camera_at(&spline, &strikes, Tick::from_seconds(1.0 + dt)).unwrap();
    for axis in 0..3 {
        let v_left = (c_at.pos[axis] - c_before.pos[axis]) as f64 / dt;
        let v_right = (c_after.pos[axis] - c_at.pos[axis]) as f64 / dt;
        assert!(
            (v_left - v_right).abs() < 0.05,
            "axis {axis} velocity kink at smooth key: v_left={v_left}, v_right={v_right}"
        );
    }

    // Per-key `corner: true` on Key 1 breaks the spline cleanly into a sharp corner.
    let mut cornered = spline.clone();
    cornered.shots[0].camera[1].corner = true;
    let mid_corner = camera_at(&cornered, &strikes, Tick::from_seconds(0.5)).unwrap();
    assert!(
        (mid_corner.pos[1] - (-4.1)).abs() < 1e-4,
        "corner key should break 3-key spline into straight chords, got {}",
        mid_corner.pos[1]
    );

    // Per-stretch speed easing (`ease: "smooth"`) on a spline shot starts slow and stays on the curve.
    let mut eased = spline.clone();
    eased.shots[0].camera[0].ease = Ease::Smooth;
    let q_even = camera_at(&spline, &strikes, Tick::from_seconds(0.25)).unwrap();
    let q_eased = camera_at(&eased, &strikes, Tick::from_seconds(0.25)).unwrap();
    assert!(
        q_eased.pos[0] < q_even.pos[0] - 0.1,
        "smooth-eased stretch should start slower than even stretch: eased={} vs even={}",
        q_eased.pos[0],
        q_even.pos[0]
    );
    // At u = 0.5, smoothstep(0.5) == 0.5 so eased sits on the exact same spline point as even!
    let half_eased = camera_at(&eased, &strikes, Tick::from_seconds(0.5)).unwrap();
    assert!((half_eased.pos[1] - mid_spline.pos[1]).abs() < 1e-4);

    // Object keyframes: smooth spline by default, corner per key, per-stretch ease, legacy untouched.
    let mut animated = legacy.clone();
    assert!(!serialized.contains("\"keys\""), "legacy scene must omit keys");
    animated.objects.push(rendom_scene::Object {
        name: Name::new("mover").unwrap(),
        class: "block".into(),
        size: [0.5, 0.5, 1.0],
        size_reason: None,
        at: [0.0, 0.0, 0.5],
        yaw: 0.0,
        pitch: 0.0,
        roll: 0.0,
        look: Name::new("g").unwrap(),
        seen: Default::default(),
        casts: true,
        hidden: false,
        keys: vec![
            rendom_scene::ObjectKey {
                at: When::tick(Tick::from_seconds(0.0)),
                ease: Ease::Line,
                corner: false,
                pos: Some([-2.0, 0.0, 0.5]),
                yaw: Some(0.0),
                pitch: None,
                roll: None,
                scale: Some([1.0, 1.0, 1.0]),
            },
            rendom_scene::ObjectKey {
                at: When::tick(Tick::from_seconds(1.0)),
                ease: Ease::Line,
                corner: false,
                pos: Some([0.0, 1.5, 1.0]),
                yaw: Some(45.0),
                pitch: Some(15.0),
                roll: None,
                scale: Some([1.2, 1.2, 1.2]),
            },
            rendom_scene::ObjectKey {
                at: When::tick(Tick::from_seconds(2.0)),
                ease: Ease::Line,
                corner: false,
                pos: Some([2.0, 0.0, 0.5]),
                yaw: Some(90.0),
                pitch: Some(0.0),
                roll: None,
                scale: Some([1.0, 1.0, 1.0]),
            },
        ],
        build: Default::default(),
    });
    let obj = &animated.objects[1];
    let p_mid = rendom_scene::authored_key_at(obj, &strikes, Tick::from_seconds(0.5))
        .unwrap()
        .unwrap();
    assert!(
        p_mid.pos[1] > 0.85 && p_mid.pos[1] < 1.5,
        "object spline should arch smoothly above straight chord (0.75) without overshoot, got {}",
        p_mid.pos[1]
    );
    let st = rendom_scene::state_at(&animated, &strikes, Tick::from_seconds(1.0)).unwrap();
    let box_at_1 = st.object("mover").unwrap().space().unwrap();
    assert!((box_at_1.middle[1] - 1.5).abs() < 1e-4);
    assert!((box_at_1.size[2] - 1.2).abs() < 1e-4);
}
