use rendom_check::{
    BrightnessJumpConfig, FineDetailConfig, FrameStatsConfig, FrameStatsLimits, IntegrityConfig,
    PreviewFinalConfig, ReferenceDiffConfig, Verdict, check_frame_file, check_frame_stats,
    check_fine_detail, check_images_brightness_jumps, check_preview_vs_final, check_reference_diff,
    check_sequence_integrity, compute_frame_stats,
};
use rendom_image::{Extent2D, FrameMetadata};
use rendom_output::read_png;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_make_damaged_script(out_dir: &Path) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir.join("tests").join("make_damaged.py");
    assert!(
        script.exists(),
        "Python damaged-sample generator missing at {}",
        script.display()
    );

    let output = Command::new("py")
        .args(["-3.12"])
        .arg(&script)
        .arg(out_dir)
        .output()
        .expect("failed to execute py -3.12 make_damaged.py");

    assert!(
        output.status.success(),
        "make_damaged.py failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn load_sequence(dir: &Path, count: u32) -> Vec<(u32, i64, PathBuf)> {
    (0..count)
        .map(|f| {
            let tick = FrameMetadata::at_frame_rate(f, 24, 1).tick.unwrap();
            (f, tick, dir.join(format!("f_{f:05}.png")))
        })
        .collect()
}

#[test]
fn all_checks_pass_on_clean_24_frame_sequence_and_catch_every_python_damaged_sample() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    run_make_damaged_script(root);

    let expected_size = Extent2D::new(360, 640).unwrap();
    let integrity_cfg = IntegrityConfig {
        expected_size: Some(expected_size),
        ..IntegrityConfig::default()
    };

    // -------------------------------------------------------------------------
    // 1. Clean 24-frame sequence MUST pass ALL checks
    // -------------------------------------------------------------------------
    let clean_dir = root.join("clean_seq");
    let clean_entries = load_sequence(&clean_dir, 24);

    let seq_integrity = check_sequence_integrity(&clean_dir, &clean_entries, integrity_cfg);
    assert_eq!(seq_integrity.verdict, Verdict::Pass, "clean sequence integrity failed: {}", seq_integrity.to_json_pretty());
    assert_eq!(seq_integrity.metrics.frames_passed, 24);
    assert_eq!(seq_integrity.metrics.frames_failed, 0);
    // Verify JSON round-trip
    let json_val: serde_json::Value = serde_json::from_str(&seq_integrity.to_json_pretty()).unwrap();
    assert_eq!(json_val["verdict"], "pass");

    let clean_images: Vec<_> = clean_entries
        .iter()
        .map(|(f, tick, p)| (*f, *tick, read_png(p).unwrap()))
        .collect();
    let clean_refs: Vec<_> = clean_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();

    let clean_jumps = check_images_brightness_jumps(
        &clean_refs,
        &[],
        BrightnessJumpConfig::for_frame_rate(0.08, (24, 1)),
    )
    .unwrap();
    assert_eq!(clean_jumps.verdict, Verdict::Pass, "clean sequence had unexpected brightness jumps: {}", clean_jumps.to_json_pretty());

    let reference = read_png(&root.join("reference.png")).unwrap();
    let preview_clean = read_png(&root.join("preview_clean.png")).unwrap();

    let clean_detail = check_fine_detail(&clean_images[0].2, &reference, FineDetailConfig::default());
    assert_eq!(clean_detail.verdict, Verdict::Pass);
    assert!((clean_detail.metrics.detail_ratio - 1.0).abs() < 1e-6);

    let clean_ref_diff = check_reference_diff(&clean_images[0].2, &reference, ReferenceDiffConfig::default());
    assert_eq!(clean_ref_diff.verdict, Verdict::Pass);
    assert_eq!(clean_ref_diff.metrics.mean_abs_diff, 0.0);

    let clean_preview_final = check_preview_vs_final(&preview_clean, &reference, PreviewFinalConfig::default());
    assert_eq!(clean_preview_final.verdict, Verdict::Pass, "clean preview vs final failed: {}", clean_preview_final.to_json_pretty());
    assert!(clean_preview_final.metrics.mean_diff_255 < 1.0);
    assert!(clean_preview_final.metrics.max_block_diff_255 < 2.0);

    let clean_stats = check_frame_stats(
        &reference,
        FrameStatsConfig::default(),
        FrameStatsLimits {
            min_mean_brightness: Some(0.10),
            max_mean_brightness: Some(0.80),
            max_black_share: Some(0.10),
            max_burnt_out_share: Some(0.05),
        },
    );
    assert_eq!(clean_stats.verdict, Verdict::Pass, "clean stats failed: {}", clean_stats.to_json_pretty());
    assert!(clean_stats.metrics.mean_brightness > 0.15 && clean_stats.metrics.mean_brightness < 0.70);
    assert_eq!(clean_stats.metrics.black_share, 0.0);
    assert_eq!(clean_stats.metrics.burnt_out_share, 0.0);

    // -------------------------------------------------------------------------
    // 2. Every damaged sample made by Python MUST fail its check with exact code
    // -------------------------------------------------------------------------
    let damaged = root.join("damaged");

    // 2a. Missing frame
    let r_missing = check_frame_file(&damaged.join("missing.png"), Some(0), Some(0), integrity_cfg);
    assert_eq!(r_missing.verdict, Verdict::Fail);
    assert!(r_missing.findings.iter().any(|f| f.code == "check.frame_missing"));

    // 2b. Empty (0-byte) frame
    let r_empty = check_frame_file(&damaged.join("empty.png"), Some(1), Some(2000), integrity_cfg);
    assert_eq!(r_empty.verdict, Verdict::Fail);
    assert!(r_empty.findings.iter().any(|f| f.code == "check.frame_empty"));

    // 2c. Unreadable frames (truncated PNG, garbage PNG, corrupted EXR)
    for bad_name in [
        "unreadable_truncated.png",
        "unreadable_garbage.png",
        "unreadable_corrupt.exr",
    ] {
        let r = check_frame_file(&damaged.join(bad_name), Some(2), Some(4000), integrity_cfg);
        assert_eq!(r.verdict, Verdict::Fail, "{bad_name} must fail");
        assert!(
            r.findings.iter().any(|f| f.code == "check.frame_unreadable"),
            "{bad_name} expected check.frame_unreadable, got: {}",
            r.to_json_pretty()
        );
    }

    // 2d. Wrong size
    let r_wrong_size = check_frame_file(&damaged.join("wrong_size.png"), Some(3), Some(6000), integrity_cfg);
    assert_eq!(r_wrong_size.verdict, Verdict::Fail);
    assert!(r_wrong_size.findings.iter().any(|f| f.code == "check.frame_wrong_size"));

    // 2e. Single colour (solid black and solid grey)
    for flat_name in ["single_color_black.png", "single_color_grey.png"] {
        let r = check_frame_file(&damaged.join(flat_name), Some(4), Some(8000), integrity_cfg);
        assert_eq!(r.verdict, Verdict::Fail, "{flat_name} must fail");
        assert!(r.findings.iter().any(|f| f.code == "check.frame_single_color"));
    }

    // 2f. Not-a-number / Inf in EXR written by Python OpenCV
    let r_nan = check_frame_file(&damaged.join("nan_frame.exr"), Some(5), Some(10000), integrity_cfg);
    assert_eq!(r_nan.verdict, Verdict::Fail, "nan_frame.exr must fail: {}", r_nan.to_json_pretty());
    assert!(r_nan.findings.iter().any(|f| f.code == "check.frame_nan_or_inf"));
    assert_eq!(r_nan.metrics.nan_count, 12);
    assert_eq!(r_nan.metrics.inf_count, 4);

    // 2g. Lost fine detail
    let blurred = read_png(&damaged.join("blur_detail_loss.png")).unwrap();
    let r_detail = check_fine_detail(&blurred, &reference, FineDetailConfig::default());
    assert_eq!(r_detail.verdict, Verdict::Fail, "blurred image must fail fine_detail: {}", r_detail.to_json_pretty());
    assert!(r_detail.findings.iter().any(|f| f.code == "check.detail_loss"));
    assert!(r_detail.metrics.detail_ratio < 0.75);

    // 2h. Brightness jump WITHOUT strike vs WITH strike tick (frame 10 -> tick 20_000)
    let jump_dir = damaged.join("jump_seq");
    let jump_entries = load_sequence(&jump_dir, 24);
    let jump_images: Vec<_> = jump_entries
        .iter()
        .map(|(f, tick, p)| (*f, *tick, read_png(p).unwrap()))
        .collect();
    let jump_refs: Vec<_> = jump_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    let jump_cfg = BrightnessJumpConfig::for_frame_rate(0.08, (24, 1));

    let r_jump_unlisted = check_images_brightness_jumps(&jump_refs, &[], jump_cfg).unwrap();
    assert_eq!(
        r_jump_unlisted.verdict,
        Verdict::Fail,
        "unlisted brightness jump must fail: {}",
        r_jump_unlisted.to_json_pretty()
    );
    assert!(r_jump_unlisted.findings.iter().any(|f| f.code == "check.brightness_jump"));

    let strike_tick = FrameMetadata::at_frame_rate(10, 24, 1).tick.unwrap();
    assert_eq!(strike_tick, 20_000);
    let r_jump_listed = check_images_brightness_jumps(&jump_refs, &[strike_tick], jump_cfg).unwrap();
    assert_eq!(
        r_jump_listed.verdict,
        Verdict::Pass,
        "listed strike at tick 20_000 must suppress the jump: {}",
        r_jump_listed.to_json_pretty()
    );
    assert!(!r_jump_listed.metrics.suppressed_jumps.is_empty());

    // 2i. Difference from approved draft / reference
    let ref_shifted = read_png(&damaged.join("ref_shifted.png")).unwrap();
    let r_ref_diff = check_reference_diff(&ref_shifted, &reference, ReferenceDiffConfig::default());
    assert_eq!(r_ref_diff.verdict, Verdict::Fail);
    assert!(r_ref_diff.findings.iter().any(|f| f.code == "check.reference_diff"));

    // 2j. Preview vs final: mean exceeded (> 2/255) AND single block exceeded (> 8/255)
    let preview_bad_mean = read_png(&damaged.join("preview_bad_mean.png")).unwrap();
    let r_p_mean = check_preview_vs_final(&preview_bad_mean, &reference, PreviewFinalConfig::default());
    assert_eq!(r_p_mean.verdict, Verdict::Fail, "preview_bad_mean must fail: {}", r_p_mean.to_json_pretty());
    assert!(r_p_mean.findings.iter().any(|f| f.code == "check.preview_final_mean"));

    let preview_bad_block = read_png(&damaged.join("preview_bad_block.png")).unwrap();
    let r_p_block = check_preview_vs_final(&preview_bad_block, &reference, PreviewFinalConfig::default());
    assert_eq!(r_p_block.verdict, Verdict::Fail, "preview_bad_block must fail: {}", r_p_block.to_json_pretty());
    assert!(r_p_block.findings.iter().any(|f| f.code == "check.preview_final_max_block"));
    assert!(r_p_block.metrics.mean_diff_255 <= 2.0, "only one block was altered, mean should stay <= 2/255");

    // 2k. Frame stats: burnt-out and mostly-black damaged samples
    let burnt = read_png(&damaged.join("burnt_out.png")).unwrap();
    let r_burnt = check_frame_stats(
        &burnt,
        FrameStatsConfig::default(),
        FrameStatsLimits {
            max_burnt_out_share: Some(0.10),
            ..Default::default()
        },
    );
    assert_eq!(r_burnt.verdict, Verdict::Fail);
    assert!(r_burnt.findings.iter().any(|f| f.code == "check.stats_burnt_out"));
    assert!(r_burnt.metrics.burnt_out_share > 0.35);

    let mostly_black = read_png(&damaged.join("mostly_black.png")).unwrap();
    let r_black = check_frame_stats(
        &mostly_black,
        FrameStatsConfig::default(),
        FrameStatsLimits {
            max_black_share: Some(0.50),
            ..Default::default()
        },
    );
    assert_eq!(r_black.verdict, Verdict::Fail);
    assert!(r_black.findings.iter().any(|f| f.code == "check.stats_excess_black"));
    assert!(r_black.metrics.black_share > 0.90);

    // -------------------------------------------------------------------------
    // 3. Boundary pairs: just below and just above EVERY limit get opposite verdicts
    // -------------------------------------------------------------------------
    let b = root.join("boundaries");

    // 3a. Single-colour min_stddev (2/255)
    let r_std_fail = check_frame_file(&b.join("stddev_below.png"), None, None, integrity_cfg);
    let r_std_pass = check_frame_file(&b.join("stddev_above.png"), None, None, integrity_cfg);
    assert_eq!(r_std_fail.verdict, Verdict::Fail, "stddev_below must fail: {}", r_std_fail.to_json_pretty());
    assert_eq!(r_std_pass.verdict, Verdict::Pass, "stddev_above must pass: {}", r_std_pass.to_json_pretty());

    // 3b. Fine detail min_detail_ratio (0.75)
    let det_fail = check_fine_detail(&read_png(&b.join("detail_below.png")).unwrap(), &reference, FineDetailConfig::default());
    let det_pass = check_fine_detail(&read_png(&b.join("detail_above.png")).unwrap(), &reference, FineDetailConfig::default());
    assert_eq!(det_fail.verdict, Verdict::Fail, "detail_below must fail: {}", det_fail.to_json_pretty());
    assert_eq!(det_pass.verdict, Verdict::Pass, "detail_above must pass: {}", det_pass.to_json_pretty());

    // 3c. Reference diff max_mean_abs_diff (0.02)
    let ref_pass = check_reference_diff(&read_png(&b.join("ref_diff_pass.png")).unwrap(), &reference, ReferenceDiffConfig::default());
    let ref_fail = check_reference_diff(&read_png(&b.join("ref_diff_fail.png")).unwrap(), &reference, ReferenceDiffConfig::default());
    assert_eq!(ref_pass.verdict, Verdict::Pass, "ref_diff_pass must pass: {}", ref_pass.to_json_pretty());
    assert_eq!(ref_fail.verdict, Verdict::Fail, "ref_diff_fail must fail: {}", ref_fail.to_json_pretty());

    // 3d. Preview vs final max_mean_diff (2/255)
    let pm_pass = check_preview_vs_final(&read_png(&b.join("preview_mean_pass.png")).unwrap(), &reference, PreviewFinalConfig::default());
    let pm_fail = check_preview_vs_final(&read_png(&b.join("preview_mean_fail.png")).unwrap(), &reference, PreviewFinalConfig::default());
    assert_eq!(pm_pass.verdict, Verdict::Pass, "preview_mean_pass must pass: {}", pm_pass.to_json_pretty());
    assert_eq!(pm_fail.verdict, Verdict::Fail, "preview_mean_fail must fail: {}", pm_fail.to_json_pretty());

    // 3e. Preview vs final max_block_diff (8/255)
    let pb_pass = check_preview_vs_final(&read_png(&b.join("preview_block_pass.png")).unwrap(), &reference, PreviewFinalConfig::default());
    let pb_fail = check_preview_vs_final(&read_png(&b.join("preview_block_fail.png")).unwrap(), &reference, PreviewFinalConfig::default());
    assert_eq!(pb_pass.verdict, Verdict::Pass, "preview_block_pass must pass: {}", pb_pass.to_json_pretty());
    assert_eq!(pb_fail.verdict, Verdict::Fail, "preview_block_fail must fail: {}", pb_fail.to_json_pretty());

    // 3f. Brightness jump max_step_delta (0.08)
    let jb0 = read_png(&b.join("jump_below_seq/f_00000.png")).unwrap();
    let jb1 = read_png(&b.join("jump_below_seq/f_00001.png")).unwrap();
    let ja0 = read_png(&b.join("jump_above_seq/f_00000.png")).unwrap();
    let ja1 = read_png(&b.join("jump_above_seq/f_00001.png")).unwrap();
    let r_jb = check_images_brightness_jumps(&[(0, 0, &jb0), (1, 2000, &jb1)], &[], jump_cfg).unwrap();
    let r_ja = check_images_brightness_jumps(&[(0, 0, &ja0), (1, 2000, &ja1)], &[], jump_cfg).unwrap();
    assert_eq!(r_jb.verdict, Verdict::Pass, "jump_below must pass: {}", r_jb.to_json_pretty());
    assert_eq!(r_ja.verdict, Verdict::Fail, "jump_above must fail: {}", r_ja.to_json_pretty());

    // 3g. Frame stats burnt_out_share (limit 0.10)
    let burnt_lim = FrameStatsLimits {
        max_burnt_out_share: Some(0.10),
        ..Default::default()
    };
    let r_bp = check_frame_stats(&read_png(&b.join("burnt_pass.png")).unwrap(), FrameStatsConfig::default(), burnt_lim);
    let r_bf = check_frame_stats(&read_png(&b.join("burnt_fail.png")).unwrap(), FrameStatsConfig::default(), burnt_lim);
    assert_eq!(r_bp.verdict, Verdict::Pass);
    assert_eq!(r_bf.verdict, Verdict::Fail);

    // 3h. Frame stats black_share (limit 0.50)
    let black_lim = FrameStatsLimits {
        max_black_share: Some(0.50),
        ..Default::default()
    };
    let r_blp = check_frame_stats(&read_png(&b.join("black_pass.png")).unwrap(), FrameStatsConfig::default(), black_lim);
    let r_blf = check_frame_stats(&read_png(&b.join("black_fail.png")).unwrap(), FrameStatsConfig::default(), black_lim);
    assert_eq!(r_blp.verdict, Verdict::Pass);
    assert_eq!(r_blf.verdict, Verdict::Fail);

    // Plain numbers smoke verification & min/max_mean_brightness boundary check
    let stats_plain = compute_frame_stats(&reference, FrameStatsConfig::default()).unwrap();
    assert!(stats_plain.mean_brightness > 0.0 && stats_plain.mean_brightness < 1.0);

    let min_lim_pass = FrameStatsLimits {
        min_mean_brightness: Some(stats_plain.mean_brightness - 0.01),
        max_mean_brightness: Some(stats_plain.mean_brightness + 0.01),
        ..Default::default()
    };
    let min_lim_fail = FrameStatsLimits {
        min_mean_brightness: Some(stats_plain.mean_brightness + 0.01),
        ..Default::default()
    };
    let max_lim_fail = FrameStatsLimits {
        max_mean_brightness: Some(stats_plain.mean_brightness - 0.01),
        ..Default::default()
    };
    assert_eq!(
        check_frame_stats(&reference, FrameStatsConfig::default(), min_lim_pass).verdict,
        Verdict::Pass
    );
    let r_too_dark = check_frame_stats(&reference, FrameStatsConfig::default(), min_lim_fail);
    assert_eq!(r_too_dark.verdict, Verdict::Fail);
    assert!(r_too_dark.findings.iter().any(|f| f.code == "check.stats_too_dark"));
    let r_too_bright = check_frame_stats(&reference, FrameStatsConfig::default(), max_lim_fail);
    assert_eq!(r_too_bright.verdict, Verdict::Fail);
    assert!(r_too_bright.findings.iter().any(|f| f.code == "check.stats_too_bright"));
}

#[test]
fn catches_nan_in_auxiliary_exr_depth_layer_even_when_color_is_clean() {
    use rendom_image::{ColorSpace, Frame, Image, Layer, PixelFormat};
    use rendom_output::{ExrWriteOptions, write_exr};

    let dir = tempfile::tempdir().unwrap();
    let size = Extent2D::new(16, 16).unwrap();
    let px = 256usize;

    let color_data: Vec<f32> = (0..px)
        .flat_map(|i| {
            let v = (i % 16) as f32 / 15.0;
            [v, 1.0 - v, 0.3]
        })
        .collect();
    let color = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::LinearSrgb, color_data).unwrap();

    let mut depth_data = vec![5.0f32; px];
    depth_data[42] = f32::NAN;
    let depth = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, depth_data).unwrap();

    let frame = Frame::from_color(FrameMetadata::at_frame_rate(0, 24, 1), color)
        .unwrap()
        .with_layer(Layer::depth(depth).unwrap())
        .unwrap();
    let exr_path = dir.path().join("aux_nan.exr");
    write_exr(&exr_path, &frame, ExrWriteOptions::default()).unwrap();

    let res = check_frame_file(
        &exr_path,
        Some(0),
        Some(0),
        IntegrityConfig {
            expected_size: Some(size),
            ..Default::default()
        },
    );
    assert_eq!(res.verdict, Verdict::Fail);
    assert!(res.findings.iter().any(|f| f.code == "check.frame_nan_or_inf"));
    assert_eq!(res.metrics.nan_count, 1);
}
