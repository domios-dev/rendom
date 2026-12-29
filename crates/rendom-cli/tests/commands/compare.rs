//! Focused tests for `rendom compare` (both single-frame and `--range` OLD | NEW mode)
//! and `rendom scene check --edges`.

use super::{copy_fixture, run_rendom};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_output::{PngWriteOptions, VideoConfig, VideoEncoder, probe_video, write_png};
use std::path::Path;

fn write_solid_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgb);
    }
    let img = Image::from_u8(Extent2D::new(w, h).unwrap(), PixelFormat::Rgb8, ColorSpace::Srgb, data)
        .unwrap();
    write_png(path, &img, PngWriteOptions::default()).unwrap();
}

#[test]
fn compare_single_frame_png_form_behaves_as_before() {
    let tmp = tempfile::tempdir().unwrap();
    let a = tmp.path().join("a.png");
    let b = tmp.path().join("b.png");
    let out = tmp.path().join("diff.png");
    write_solid_png(&a, 64, 48, [40, 80, 120]);
    write_solid_png(&b, 64, 48, [40, 80, 120]);

    let ans = run_rendom(&[
        "compare",
        a.to_str().unwrap(),
        b.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(ans.code, 0, "stderr: {}", ans.stderr);
    assert_eq!(ans.envelope["ok"], true);
    assert_eq!(ans.envelope["data"]["mean_difference"], 0.0);
    assert!(out.is_file());
}

#[test]
fn compare_ab_png_folders_with_different_sizes_produces_mp4_sheets_and_top5() {
    let tmp = tempfile::tempdir().unwrap();
    let old_dir = tmp.path().join("old_frames");
    let new_dir = tmp.path().join("new_frames");
    let out_dir = tmp.path().join("ab_out");
    std::fs::create_dir_all(&old_dir).unwrap();
    std::fs::create_dir_all(&new_dir).unwrap();

    // OLD is 9:16 portrait (180x320), NEW is 16:9 landscape (320x180).
    // Frames 1, 3, 5, 6, 7 have distinct known differences so ranking is deterministic.
    let deltas: [u8; 8] = [0, 60, 10, 180, 20, 120, 220, 90];
    for (i, &d) in deltas.iter().enumerate() {
        write_solid_png(&old_dir.join(format!("f_{i:05}.png")), 180, 320, [20, 20, 20]);
        write_solid_png(&new_dir.join(format!("f_{i:05}.png")), 320, 180, [20 + d, 20, 20]);
    }

    let ans = run_rendom(&[
        "compare",
        old_dir.to_str().unwrap(),
        new_dir.to_str().unwrap(),
        "--range",
        "0f..8f",
        "--every",
        "2",
        "--out",
        out_dir.to_str().unwrap(),
    ]);
    assert_eq!(ans.code, 0, "stdout: {}\nstderr: {}", ans.stdout, ans.stderr);
    let data = &ans.envelope["data"];
    assert_eq!(data["frames"], 8);
    assert_eq!(data["old_kind"], "png_dir");
    assert_eq!(data["new_kind"], "png_dir");

    // Verify browser-playable MP4 with exact 8 frames and even dimensions.
    let mp4 = Path::new(data["video"].as_str().unwrap());
    assert!(mp4.is_file(), "missing mp4: {}", mp4.display());
    let probed = probe_video(mp4, None).unwrap();
    assert_eq!(probed.frame_count, 8);
    assert_eq!(probed.pix_fmt, "yuv420p");
    assert_eq!(probed.width % 2, 0);
    assert_eq!(probed.height % 2, 0);

    // Verify sheets exist and each side is >= 320 px.
    let sheets = data["sheets"].as_array().unwrap();
    assert!(!sheets.is_empty());
    for s in sheets {
        assert!(Path::new(s.as_str().unwrap()).is_file());
    }
    let sides = data["tile_side_width"].as_array().unwrap();
    assert!(sides[0].as_u64().unwrap() >= 320);
    assert!(sides[1].as_u64().unwrap() >= 320);

    // Verify top 5 most different moments are ranked descending: frames 6, 3, 5, 7, 1.
    let top5: Vec<u64> = data["most_different"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["frame"].as_u64().unwrap())
        .collect();
    assert_eq!(top5, vec![6, 3, 5, 7, 1]);
}

#[test]
fn compare_ab_video_vs_png_folder_aligns_different_frame_rates() {
    let tmp = tempfile::tempdir().unwrap();
    let vid_path = tmp.path().join("orig_12fps.mp4");
    let png_dir = tmp.path().join("new_24fps");
    let out_dir = tmp.path().join("ab_vid");
    std::fs::create_dir_all(&png_dir).unwrap();

    // Create a 12 fps video (6 frames = 0.5 s) where pixel brightness rises with second.
    let cfg = VideoConfig::h264_bt709(160, 120, (12, 1)).with_expected_frames(6);
    let mut enc = VideoEncoder::start(&vid_path, cfg).unwrap();
    for i in 0..6u8 {
        let v = i * 40;
        let data = vec![v; 160 * 120 * 3];
        let img = Image::from_u8(Extent2D::new(160, 120).unwrap(), PixelFormat::Rgb8, ColorSpace::Srgb, data)
            .unwrap();
        enc.write_frame(&img).unwrap();
    }
    enc.finish().unwrap();

    // Create 12 PNG frames at 24 fps (= 0.5 s).
    std::fs::write(
        png_dir.join("time.json"),
        r#"{"rate":[24,1],"end":24000,"strikes":{}}"#,
    )
    .unwrap();
    for i in 0..12u8 {
        let v = (i / 2) * 40;
        write_solid_png(&png_dir.join(format!("f_{i:05}.png")), 160, 120, [v, v, v]);
    }

    let ans = run_rendom(&[
        "compare",
        vid_path.to_str().unwrap(),
        png_dir.to_str().unwrap(),
        "--range",
        "0f..6f",
        "--out",
        out_dir.to_str().unwrap(),
    ]);
    assert_eq!(ans.code, 0, "stdout: {}\nstderr: {}", ans.stdout, ans.stderr);
    let data = &ans.envelope["data"];
    assert_eq!(data["old_kind"], "video");
    assert_eq!(data["new_kind"], "png_dir");
    assert_eq!(data["frames"], 6);
    assert!(Path::new(data["video"].as_str().unwrap()).is_file());
}

#[test]
fn compare_ab_scene_vs_scene_with_follow_and_scene_check_edges() {
    let dir_a = copy_fixture();
    let dir_b = copy_fixture();
    let out_dir = tempfile::tempdir().unwrap();
    let scene_a = dir_a.path().join("scene.json");
    let scene_b = dir_b.path().join("scene.json");

    // 1. Unknown --follow target returns scene.unknown_name cleanly before rendering.
    let bad = run_rendom(&[
        "compare",
        scene_a.to_str().unwrap(),
        scene_b.to_str().unwrap(),
        "--range",
        "0f..2f",
        "--follow",
        "no_such_thing",
        "--out",
        out_dir.path().to_str().unwrap(),
    ]);
    assert_eq!(bad.code, 3);
    assert_eq!(bad.envelope["error"]["code"], "scene.unknown_name");

    // 2. Real scene vs scene with --follow still_box produces stacked whole+crop MP4 & sheet.
    let ab_out = out_dir.path().join("ab_scene");
    let ans = run_rendom(&[
        "compare",
        scene_a.to_str().unwrap(),
        scene_b.to_str().unwrap(),
        "--range",
        "0f..3f",
        "--follow",
        "still_box",
        "--every",
        "1",
        "--out",
        ab_out.to_str().unwrap(),
    ]);
    assert_eq!(ans.code, 0, "stdout: {}\nstderr: {}", ans.stdout, ans.stderr);
    let data = &ans.envelope["data"];
    assert_eq!(data["frames"], 3);
    assert_eq!(data["follow"], "still_box");
    assert!(Path::new(data["video"].as_str().unwrap()).is_file());
    assert!(!data["sheets"].as_array().unwrap().is_empty());

    // 3. Plain `scene check` remains GPU-free and unchanged.
    let plain = run_rendom(&["scene", "check", "--scene", scene_a.to_str().unwrap()]);
    assert_eq!(plain.code, 0, "stderr: {}", plain.stderr);
    assert!(plain.envelope["data"].get("edges").is_none());

    // 4. `scene check --edges` on reshaped wide fixture produces structured edges report + sheet.
    let mut val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&scene_a).unwrap()).unwrap();
    val["frame"] = serde_json::json!([1920, 1080]);
    std::fs::write(&scene_a, serde_json::to_string_pretty(&val).unwrap()).unwrap();
    let edge_sheet = out_dir.path().join("edges.png");
    let edge_ans = run_rendom(&[
        "scene",
        "check",
        "--scene",
        scene_a.to_str().unwrap(),
        "--edges",
        "--old-shape",
        "9:16",
        "--range",
        "0f..3f",
        "--out",
        edge_sheet.to_str().unwrap(),
    ]);
    assert_eq!(edge_ans.code, 0, "stdout: {}\nstderr: {}", edge_ans.stdout, edge_ans.stderr);
    let edges = &edge_ans.envelope["data"]["edges"];
    assert_eq!(edges["old_shape"], "9:16");
    assert_eq!(edges["frames_checked"], 3);
    assert!(edge_sheet.is_file());
}
