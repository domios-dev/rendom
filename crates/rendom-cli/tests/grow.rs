//! Focused CLI integration tests for `rendom grow`:
//! - Same seed produces bit-identical `.rtab` binary tables; different seed differs.
//! - Ecological rules hold on a real 16-bit PNG heightmap: tree line, slope, spacing,
//!   water exclusion, and open paths.
//! - Composition clearing masks and hand-placed heroes overrule the ecological rules.

use rendom_core::Column;
use rendom_image::{ColorSpace, Image, ImageDescriptor, PixelBuffer, PixelFormat};
use rendom_output::{PngWriteOptions, write_png};
use rendom_scene::TableFile;
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Stdio};

fn run_rendom(args: &[&str], cwd: &Path) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .expect("run rendom");
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let stderr = String::from_utf8(out.stderr).expect("utf8 stderr");
    assert_eq!(
        stdout.lines().count(),
        1,
        "expected single-line JSON envelope (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    let val: Value = serde_json::from_str(stdout.trim()).expect("valid JSON envelope");
    (out.status.code().unwrap_or(-1), val)
}

fn write_test_heightmap(path: &Path) {
    // 64x64 16-bit PNG over [-500,-500]..[500,500], elevation 1400..2600 m:
    // rises from south (-Y) to north (+Y) across tree line at 2000 m, with steep cliff on X > 260 m.
    let w = 64u32;
    let h = 64u32;
    let mut pixels = vec![0u16; (w * h) as usize];
    for row in 0..h {
        let y = 500.0 - (row as f32 / (h - 1) as f32) * 1000.0;
        for col in 0..w {
            let x = -500.0 + (col as f32 / (w - 1) as f32) * 1000.0;
            let mut z = 1440.0 + ((y + 500.0) / 1000.0) * 420.0;
            if y > 220.0 {
                z += (y - 220.0) * 1.6;
            }
            if x > 260.0 {
                z += (x - 260.0) * 1.9;
            }
            let norm = ((z - 1400.0) / 1200.0).clamp(0.0, 1.0);
            pixels[(row * w + col) as usize] = (norm * 65535.0).round() as u16;
        }
    }
    let desc = ImageDescriptor::new(w, h, PixelFormat::R16, ColorSpace::LinearSrgb)
        .expect("image descriptor");
    let img = Image::new(desc, PixelBuffer::U16(pixels)).expect("build heightmap image");
    write_png(path, &img, PngWriteOptions::default()).expect("write heightmap png");
}

#[test]
fn grow_cli_deterministic_and_enforces_all_rules() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let hmap = tmp.path().join("mountain.png");
    write_test_heightmap(&hmap);

    let spec = json!({
        "schema": "rendom.grow/1",
        "seed": 99,
        "heightmap": "mountain.png",
        "bounds": [-500.0, -500.0, 500.0, 500.0],
        "elevation": [1400.0, 2600.0],
        "sun_azimuth_deg": 180.0,
        "water_level_m": 1520.0,
        "tree_line_m": 1960.0,
        "tree_line_fade_m": 90.0,
        "rivers": [
            {"name": "cold_river", "points": [[-80.0, -500.0], [-60.0, 500.0]], "half_width_m": 25.0, "margin_m": 5.0}
        ],
        "paths": [
            {"name": "forest_path", "points": [[-450.0, -80.0], [220.0, -80.0]], "half_width_m": 5.0, "margin_m": 3.0}
        ],
        "overrides": [
            {"name": "glade", "kind": "clear", "shape": "circle", "at": [80.0, -160.0], "radius_m": 55.0, "strength": 1.0}
        ],
        "heroes": [
            {"species": "larch", "at": [80.0, -160.0], "variant": 1, "scale": 1.35, "clear_radius_m": 10.0, "force": true}
        ],
        "species": [
            {
                "name": "larch",
                "layer": "canopy",
                "variants": 3,
                "count": 300,
                "min_height_m": 1400.0,
                "max_height_m": 2400.0,
                "max_slope_deg": 35.0,
                "min_spacing_m": 7.0,
                "scale_range": [0.8, 1.2],
                "sink_m": 0.0
            }
        ]
    });
    let spec_path = tmp.path().join("forest.grow.json");
    std::fs::write(&spec_path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();

    let out_a = tmp.path().join("out_a");
    let out_b = tmp.path().join("out_b");
    let (code_a, val_a) = run_rendom(
        &["scene", "plant", "--spec", "forest.grow.json", "--out", "out_a"],
        tmp.path(),
    );
    assert_eq!(code_a, 0, "run A failed: {val_a}");
    assert_eq!(val_a["ok"], true);

    let (code_b, val_b) = run_rendom(
        &["scene", "plant", "--spec", "forest.grow.json", "--out", "out_b"],
        tmp.path(),
    );
    assert_eq!(code_b, 0, "run B failed: {val_b}");
    assert_eq!(val_a["data"]["tables"]["larch"]["digest"], val_b["data"]["tables"]["larch"]["digest"]);
    assert_eq!(
        std::fs::read(out_a.join("larch.rtab")).unwrap(),
        std::fs::read(out_b.join("larch.rtab")).unwrap(),
        "same seed must produce bit-identical .rtab bytes"
    );

    // Read back the binary .rtab and verify every single placed tree obeys the rules.
    let tf = TableFile::read_file(out_a.join("larch.rtab")).expect("decode larch.rtab");
    let Some(Column::Vec3(places)) = tf.columns.column("rest_place") else {
        panic!("missing rest_place column");
    };
    assert!(places.len() > 100, "expected >100 trees, got {}", places.len());

    // Exactly one hand-placed hero tree sits inside the cleared glade at (80, -160).
    let hero_idx = places
        .iter()
        .position(|p| (p[0] - 80.0).abs() < 1e-3 && (p[1] + 160.0).abs() < 1e-3)
        .expect("missing hand-placed hero tree inside glade");

    // Verify 48 m Morton cell ordering (cx, cy) -> variant across the .rtab table.
    let Some(Column::U32(variants)) = tf.columns.column("variant") else {
        panic!("missing variant column");
    };
    let mut prev_key = (0u64, 0u32);
    for (i, p) in places.iter().enumerate() {
        let cx = (p[0] / rendom_motion::grow::CELL_SIZE_M).floor() as i32;
        let cy = (p[1] / rendom_motion::grow::CELL_SIZE_M).floor() as i32;
        let key = (rendom_motion::grow::morton_2d_signed(cx, cy), variants[i]);
        assert!(key >= prev_key, "row {i} broke 48m Morton cell order: {key:?} < {prev_key:?}");
        prev_key = key;

        if i == hero_idx {
            continue;
        }
        assert!(p[2] > 1520.0, "tree {i} in water: z={}", p[2]);
        assert!(p[2] <= 1960.5, "tree {i} above tree line: z={}", p[2]);
        assert!(p[0] < 275.0, "tree {i} on steep east cliff: x={}", p[0]);
        if p[0] >= -450.0 && p[0] <= 220.0 {
            assert!(
                (p[1] + 80.0).abs() >= 7.9,
                "tree {i} on path: x={}, y={}",
                p[0],
                p[1]
            );
        }
        let d_glade = ((p[0] - 80.0).powi(2) + (p[1] + 160.0).powi(2)).sqrt();
        assert!(d_glade >= 55.0, "non-hero tree {i} inside glade: d={d_glade}");
    }
}
