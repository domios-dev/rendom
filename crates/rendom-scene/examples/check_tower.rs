//! Reads and checks `tests/fixtures/tower/tower.scene.json` and `tests/fixtures/tower/time.json` against the
//! accepted layout tables, printing a short summary.

use rendom_core::math::{dot, sub};
use rendom_core::{FilmTime, Name, Tick};
use rendom_scene::{Scene, event_ticks, state_at};
use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tower");
    let scene_path = dir.join("tower.scene.json");
    let time_path = dir.join("time.json");

    let scene = Scene::load_file(&scene_path).unwrap_or_else(|e| {
        eprintln!("scene load failed: {e}");
        std::process::exit(1);
    });
    let time_text = std::fs::read_to_string(&time_path).unwrap();
    let time: FilmTime = serde_json::from_str(&time_text).unwrap();

    let time_errors = scene.check_time(&time);
    assert!(time_errors.is_empty(), "time check errors: {time_errors:?}");

    let events = event_ticks(&scene, &time).unwrap();
    let frame96 = time.rate.frame_to_tick(96);
    assert!(events.contains(&frame96.0));

    let mut total_stones = 0usize;
    for name in ["tower_plinth", "tower_wall", "tower_roof"] {
        let obj = scene.object(name).unwrap();
        let (table, _) = obj.pieces().unwrap();
        let rest = table.pieces(obj.id()).unwrap();
        let now96 = obj.pieces_at(&time.strikes, frame96).unwrap().unwrap();
        for (r, n) in rest.iter().zip(&now96) {
            assert_eq!(n.place, r.rest_place);
            assert_eq!(n.turn, r.rest_turn);
            assert_eq!(n.at_rest, 1);
        }
        total_stones += rest.len();
    }

    let mut total_panes = 0usize;
    for name in ["tower_windows_lit", "tower_windows_dark"] {
        let (table, _) = scene.object(name).unwrap().pieces().unwrap();
        total_panes += table.rows();
    }

    let glow = Name::new("tower_pane.glow").unwrap();
    let before = state_at(&scene, &time.strikes, Tick(frame96.0 - 1)).unwrap();
    let at96 = state_at(&scene, &time.strikes, frame96).unwrap();
    assert_eq!(before.values[&glow], 0.0);
    assert!(at96.values[&glow] > 0.0);

    // Check camera agreement with camera.csv at frame 0 and frame 119.
    let cam_text = std::fs::read_to_string(dir.join("camera.csv")).unwrap();
    let cam_rows: Vec<Vec<&str>> = cam_text
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').collect())
        .collect();
    for (idx, row) in cam_rows.iter().enumerate() {
        let s = state_at(&scene, &time.strikes, time.rate.frame_to_tick(idx as i64)).unwrap();
        let pos = [
            row[2].parse::<f32>().unwrap(),
            row[3].parse::<f32>().unwrap(),
            row[4].parse::<f32>().unwrap(),
        ];
        let d = sub(s.camera.pos, pos);
        assert!(dot(d, d).sqrt() < 2.5e-4, "camera mismatch at frame {idx}");
    }

    println!(
        "tower ok: {} stones, {} panes, {} camera frames, {} strikes/events (frame 96 tick={}), glow {} -> {}",
        total_stones,
        total_panes,
        cam_rows.len(),
        events.len(),
        frame96.0,
        before.values[&glow],
        at96.values[&glow],
    );
}
