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
    assert!(
        ok.envelope["data"]["exposure"]["mean_brightness"]["mean"]
            .as_f64()
            .is_some()
    );

    // 2. Leftover temp file is refused with exit 6.
    let stray = out.join("._tmp_rendom_99999_0_f_00001.png");
    std::fs::write(&stray, b"partial").unwrap();
    let temp_fail = run_rendom(&[
        "film", "check", "--scene", &scene_s, "--dir", &out_s, "--range", "0f..6f", "--json",
    ]);
    assert_eq!(temp_fail.code, 6, "{}", temp_fail.envelope);
    assert_eq!(
        temp_fail.envelope["error"]["code"],
        "check.leftover_temp_files"
    );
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
    assert_eq!(
        missing_fail.envelope["error"]["code"],
        "check.frame_missing"
    );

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

    // 6. Missing --dir returns exit 3; omitting --scene defaults to scene.json (scene.missing when absent).
    let no_dir = run_rendom(&["film", "check", "--scene", &scene_s, "--dir", "no_such_dir"]);
    assert_eq!(no_dir.code, 3, "{}", no_dir.envelope);
    assert_eq!(no_dir.envelope["error"]["code"], "cli.no_file");

    let no_scene = run_rendom(&["film", "check"]);
    assert_eq!(no_scene.code, 3, "{}", no_scene.envelope);
    assert_eq!(no_scene.envelope["error"]["code"], "cli.no_file");
}

fn grey(path: &Path, value: u8) {
    let size = Extent2D::new(36, 64).unwrap();
    // Not one flat tone: a flat frame is a finding of its own.
    let pixels = (0..36 * 64 * 3).map(|i| value + (i % 7) as u8).collect();
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, pixels).unwrap();
    write_png(path, &image, PngWriteOptions::default()).unwrap();
}

/// Three scenes with their cuts, one of them inside a scene and one held step; no card is needed.
fn cut_film() -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path();
    std::fs::create_dir(path.join("out")).unwrap();
    std::fs::write(
        path.join("time.json"),
        r#"{"rate": [24, 1], "end": 60000, "strikes": {"flash": 44000}}"#,
    )
    .unwrap();
    let scene = |name: &str, rest: &str| {
        // The table file does not exist: nobody may ask for it.
        let text = format!(
            r#"{{"schema": "rendom.scene/1", "name": "film", "frame": [9, 16], "seed": 1, "objects": [
                {{"name": "wall", "class": "wall", "size": [4, 1, 2], "at": [0, 0, 1], "look": "m", "build": {{"kind": "pieces", "table": {{"file": "tables/none.rtab"}}}}}}], {rest}}}"#
        );
        std::fs::write(path.join(name), text).unwrap();
    };
    let camera = r#""camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 34}]"#;
    // Frames 0 to 5 and 5 to 10.
    let second = "0.20833333333333334";
    scene(
        "a.json",
        &format!(
            r#""shots": [{{"name": "one", "from": 0, "to": {second}, {camera}}}, {{"name": "two", "from": {second}, "to": 0.4166666666666667, {camera}}}]"#
        ),
    );
    // The written form: a wish, and a camera that jumps to another wish at frame 15.
    scene(
        "b.json",
        r#""shots": [{"name": "three", "from": 0.4166666666666667, "to": 0.8333333333333334, "show": {"wall": 1}, "camera": [
        {"at": 0.4166666666666667, "ease": "hold", "eye_z": 2, "vfov": 30, "want": {"wall": {"height": 30}}},
        {"at": 0.625, "eye_z": 2, "vfov": 30, "want": {"wall": {"height": 60}}}]}]"#,
    );
    scene(
        "c.json",
        &format!(
            r#""shots": [{{"name": "four", "from": 0.8333333333333334, "to": 1.25, {camera}}}]"#
        ),
    );
    for frame in 0..30u32 {
        let value = match frame {
            0..5 => 20,
            5..10 => 90,
            10..15 => 20,
            15..20 => 90,
            20..22 => 20,
            _ => 90,
        };
        grey(&path.join(format!("out/f_{frame:05}.png")), value);
    }
    folder
}

#[test]
fn cuts_of_all_scenes_are_no_jumps_and_a_real_jump_between_two_cuts_is_found() {
    let film = cut_film();
    let path = |name: &str| film.path().join(name).to_string_lossy().into_owned();
    let (a, b, c, time, out) = (
        path("a.json"),
        path("b.json"),
        path("c.json"),
        path("time.json"),
        path("out"),
    );
    let all = [
        "film", "check", "--scene", &a, "--scene", &b, "--scene", &c, "--dir", &out,
    ];

    let good = run_rendom(&all);
    assert_eq!(good.code, 0, "{}", good.envelope);
    let jumps = &good.envelope["data"]["brightness_jumps"]["metrics"];
    let frames: Vec<u64> = jumps["suppressed_jumps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["to_frame"].as_u64().unwrap())
        .collect();
    assert_eq!(frames, [5, 10, 15, 20, 22]);

    // Without the scenes only the strike is known, and the answer says how to name the cuts.
    let bare = run_rendom(&["film", "check", "--time", &time, "--dir", &out]);
    assert_eq!(
        (bare.code, &bare.envelope["error"]["code"]),
        (6, &"check.brightness_jump".into())
    );
    assert!(
        bare.envelope["error"]["next"]
            .as_str()
            .unwrap()
            .contains("--scene"),
        "{}",
        bare.envelope
    );

    grey(&film.path().join("out/f_00012.png"), 120);
    let found = run_rendom(&all);
    let error = &found.envelope["error"];
    assert_eq!(
        (found.code, &error["code"]),
        (6, &"check.brightness_jump".into()),
        "{error}"
    );
    assert!(
        error["message"].as_str().unwrap().starts_with("frame 12:"),
        "{error}"
    );
    assert!(
        error["next"].as_str().unwrap().contains("b.json"),
        "{error}"
    );

    // One scene is missing: said, instead of a jump.
    let part = run_rendom(&["film", "check", "--scene", &a, "--scene", &b, "--dir", &out]);
    let error = &part.envelope["error"];
    assert_eq!(
        (part.code, &error["code"]),
        (6, &"film.no_scene".into()),
        "{error}"
    );
    assert!(
        error["message"].as_str().unwrap().contains("20f..30f"),
        "{error}"
    );
}

#[test]
fn frames_drawn_with_another_time_file_are_named_as_such() {
    let film = cut_film();
    let path = |name: &str| film.path().join(name).to_string_lossy().into_owned();
    let (a, b, c, time, out) = (
        path("a.json"),
        path("b.json"),
        path("c.json"),
        path("time.json"),
        path("out"),
    );
    let job = |name: &str, scene: &str, rest: &str| {
        let folder = film.path().join("out/.jobs").join(name);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("queue.state"), "").unwrap();
        let text =
            format!(r#"{{"scene": "film/{scene}", "quality": "draft", "rate": [24, 1], {rest}}}"#);
        std::fs::write(folder.join("job.json"), text).unwrap();
    };
    let all = [
        "film", "check", "--scene", &a, "--scene", &b, "--scene", &c, "--dir", &out, "--time",
        &time,
    ];
    job("a_1", "a.json", r#""range": [0, 10]"#);
    job("b_1", "b.json", r#""range": [10, 20]"#);
    assert_eq!(run_rendom(&all).code, 0);

    // c ran two frames longer when it was drawn.
    job("c_1", "c.json", r#""range": [18, 30]"#);
    let other = run_rendom(&all);
    let error = &other.envelope["error"];
    assert_eq!(
        (other.code, &error["code"]),
        (6, &"film.other_time".into()),
        "{error}"
    );
    let message = error["message"].as_str().unwrap();
    assert!(
        message.contains("18f..30f") && message.contains("20f..30f"),
        "{message}"
    );
    assert!(
        error["next"]
            .as_str()
            .unwrap()
            .contains("rendom render draft --scene"),
        "{error}"
    );

    // The same frames, and yet another strike: the digest in the manifest tells.
    job("c_1", "c.json", r#""range": [20, 30], "time_digest": "00""#);
    let other = run_rendom(&all);
    assert_eq!(
        other.envelope["error"]["code"], "film.other_time",
        "{}",
        other.envelope
    );
    let bare = run_rendom(&["film", "check", "--time", &time, "--dir", &out]);
    assert_eq!(
        bare.envelope["error"]["code"], "film.other_time",
        "{}",
        bare.envelope
    );

    // A strike that the time file does not have.
    let text = std::fs::read_to_string(&c)
        .unwrap()
        .replace("\"to\": 1.25", "\"to\": \"nowhere\"");
    std::fs::write(&c, text).unwrap();
    let strange = run_rendom(&all);
    assert_eq!(
        (strange.code, &strange.envelope["error"]["code"]),
        (3, &"clock.unknown_strike".into())
    );
}

#[test]
fn a_new_time_in_the_clock_makes_the_drawn_frames_out_of_date_that_show_it() {
    let film = crate::copy_fixture();
    let path = |name: &str| film.path().join(name).to_string_lossy().into_owned();
    let (scene, out) = (path("scene.json"), path("out"));
    let clock = |words: &[&str]| {
        let mut all = vec!["clock", "set"];
        all.extend(words);
        all.extend(["--by", "anna", "--scene", &scene]);
        let answer = run_rendom(&all);
        assert_eq!(answer.code, 0, "{}", answer.envelope);
        answer.envelope
    };
    let draw = || {
        let drawn = run_rendom(&[
            "render", "draft", "--scene", &scene, "--range", "0f..3f", "--out", &out,
        ]);
        assert_eq!(drawn.code, 0, "{}", drawn.envelope);
        drawn.envelope["data"]["drawn_by_this_worker"]
            .as_u64()
            .unwrap()
    };
    let check = || {
        run_rendom(&[
            "film", "check", "--scene", &scene, "--range", "0f..3f", "--dir", &out,
        ])
    };
    clock(&["end", "5"]);
    assert_eq!((draw(), draw(), check().code), (3, 0, 0));

    let moved = clock(&["box.hit", "--at", "1.2"]);
    assert_eq!(moved["data"]["moved"][0]["name"], "box.hit");
    assert!(
        moved["data"]["frames_out_of_date"]
            .as_str()
            .unwrap()
            .starts_with("29 of 120 frames, if they are drawn already: 0f..29f"),
        "{moved}"
    );
    let old = check();
    assert_eq!(
        (old.code, &old.envelope["error"]["code"]),
        (6, &"film.other_time".into()),
        "{}",
        old.envelope
    );
    assert_eq!((draw(), check().code), (3, 0));
}
