use crate::{FIXTURE, run_rendom};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_output::{PngWriteOptions, write_png};
use std::path::Path;

#[test]
fn film_check_passes_clean_sequence_and_refuses_defects() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("frames");
    let scene = Path::new(FIXTURE).join("scene.json");
    let scene_s = scene.to_string_lossy().into_owned();
    let out_s = out.to_string_lossy().into_owned();

    // Render 6 frames cleanly.
    let rendered = run_rendom(&[
        "render", "draft", "--scene", &scene_s, "--range", "0f..6f", "--out", &out_s, "--json",
    ]);
    assert_eq!(rendered.code, 0, "{}", rendered.envelope);

    // 1. Clean check passes.
    let ok = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(ok.code, 0, "{}", ok.envelope);
    assert_eq!(ok.envelope["command"], "film check");
    assert_eq!(ok.envelope["data"]["verdict"], "pass");
    assert_eq!(ok.envelope["data"]["frames_passed"], 6);
    assert_eq!(ok.envelope["data"]["time_from_default"], true);
    assert!(ok.envelope["data"]["exposure"]["mean_brightness"]["mean"].as_f64().is_some());

    // 2. Leftover temp file is refused with exit 6.
    let stray = out.join("._tmp_rendom_99999_0_f_00001.png");
    std::fs::write(&stray, b"partial").unwrap();
    let temp_fail = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(temp_fail.code, 6, "{}", temp_fail.envelope);
    assert_eq!(temp_fail.envelope["error"]["code"], "check.leftover_temp_files");
    std::fs::remove_file(&stray).unwrap();

    // 3. Corrupt / empty frame is refused with exit 6.
    let frame3 = out.join("f_00003.png");
    let saved_frame3 = std::fs::read(&frame3).unwrap();
    std::fs::write(&frame3, b"").unwrap();
    let empty_fail = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(empty_fail.code, 6, "{}", empty_fail.envelope);
    assert_eq!(empty_fail.envelope["error"]["code"], "check.frame_empty");

    // 4. Missing frame is refused with exit 6.
    std::fs::remove_file(&frame3).unwrap();
    let missing_fail = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(missing_fail.code, 6, "{}", missing_fail.envelope);
    assert_eq!(missing_fail.envelope["error"]["code"], "check.frame_missing");

    // 5. Sudden unallowed brightness jump is refused with exit 6.
    let mut bright = Vec::with_capacity(540 * 960 * 3);
    for y in 0..960u32 {
        for x in 0..540u32 {
            let v = if (x + y) % 2 == 0 { 240u8 } else { 255u8 };
            bright.extend_from_slice(&[v, v, v]);
        }
    }
    let bright_img = Image::from_u8(
        Extent2D::new(540, 960).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        bright,
    )
    .unwrap();
    write_png(&frame3, &bright_img, PngWriteOptions::default()).unwrap();
    let jump_fail = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(jump_fail.code, 6, "{}", jump_fail.envelope);
    assert!(
        jump_fail.envelope["error"]["code"] == "check.brightness_jump"
            || jump_fail.envelope["error"]["code"] == "check.region_glitch",
        "{}",
        jump_fail.envelope
    );
    std::fs::write(&frame3, saved_frame3).unwrap();

    // 6. Missing --dir returns exit 3, missing --scene returns exit 2.
    let no_dir = run_rendom(&["film", "check", "--scene", &scene_s, "--dir", "no_such_dir"]);
    assert_eq!(no_dir.code, 3, "{}", no_dir.envelope);
    assert_eq!(no_dir.envelope["error"]["code"], "cli.no_file");

    let no_scene = run_rendom(&["film", "check"]);
    assert_eq!(no_scene.code, 2, "{}", no_scene.envelope);
    assert_eq!(no_scene.envelope["error"]["code"], "cli.usage");
}
