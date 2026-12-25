use rendom_check::{
    BrightnessJumpConfig, BrightnessSample, FineDetailConfig, FrameStatsConfig, FrameStatsLimits,
    IntegrityConfig, PreviewFinalConfig, ReferenceDiffConfig, RegionGlitchConfig, Verdict,
    check_brightness_jumps, check_fine_detail, check_frame_file, check_frame_image,
    check_frame_stats, check_images_brightness_jumps, check_preview_vs_final, check_reference_diff,
    check_region_glitches, check_sequence_integrity, compute_frame_stats,
};
use rendom_image::{ColorSpace, Extent2D, FrameMetadata, Image, PixelFormat};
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

fn load_sequence_images(dir: &Path, count: u32) -> Vec<(u32, i64, Image)> {
    load_sequence(dir, count)
        .into_iter()
        .map(|(f, tick, p)| (f, tick, read_png(&p).unwrap()))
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
    // 1. Clean 24-frame sequence MUST pass ALL checks (including region_glitch)
    // -------------------------------------------------------------------------
    let clean_dir = root.join("clean_seq");
    let clean_entries = load_sequence(&clean_dir, 24);

    let seq_integrity = check_sequence_integrity(&clean_dir, &clean_entries, integrity_cfg);
    assert_eq!(
        seq_integrity.verdict,
        Verdict::Pass,
        "clean sequence integrity failed: {}",
        seq_integrity.to_json_pretty()
    );
    assert_eq!(seq_integrity.metrics.frames_passed, 24);
    assert_eq!(seq_integrity.metrics.frames_failed, 0);
    let json_val: serde_json::Value =
        serde_json::from_str(&seq_integrity.to_json_pretty()).unwrap();
    assert_eq!(json_val["verdict"], "pass");

    let clean_images = load_sequence_images(&clean_dir, 24);
    let clean_refs: Vec<_> = clean_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();

    let clean_jumps =
        check_images_brightness_jumps(&clean_refs, &[], BrightnessJumpConfig::default()).unwrap();
    assert_eq!(
        clean_jumps.verdict,
        Verdict::Pass,
        "clean sequence had unexpected brightness jumps: {}",
        clean_jumps.to_json_pretty()
    );

    let clean_regions =
        check_region_glitches(&clean_refs, &[], RegionGlitchConfig::default()).unwrap();
    assert_eq!(
        clean_regions.verdict,
        Verdict::Pass,
        "clean sequence had unexpected region glitches: {}",
        clean_regions.to_json_pretty()
    );

    // Dark 24-frame clean sequence (mean ~0.09) must also pass all checks.
    let dark_clean_images = load_sequence_images(&root.join("dark_clean_seq"), 24);
    let dark_clean_refs: Vec<_> = dark_clean_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    assert_eq!(
        check_images_brightness_jumps(&dark_clean_refs, &[], BrightnessJumpConfig::default())
            .unwrap()
            .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_region_glitches(&dark_clean_refs, &[], RegionGlitchConfig::default())
            .unwrap()
            .verdict,
        Verdict::Pass
    );

    let reference = read_png(&root.join("reference.png")).unwrap();
    let preview_clean = read_png(&root.join("preview_clean.png")).unwrap();

    let clean_detail =
        check_fine_detail(&clean_images[0].2, &reference, FineDetailConfig::default());
    assert_eq!(clean_detail.verdict, Verdict::Pass);
    assert!((clean_detail.metrics.detail_ratio - 1.0).abs() < 1e-6);

    let clean_ref_diff = check_reference_diff(
        &clean_images[0].2,
        &reference,
        ReferenceDiffConfig::default(),
    );
    assert_eq!(clean_ref_diff.verdict, Verdict::Pass);
    assert_eq!(clean_ref_diff.metrics.mean_abs_diff, 0.0);

    let clean_preview_final =
        check_preview_vs_final(&preview_clean, &reference, PreviewFinalConfig::default());
    assert_eq!(
        clean_preview_final.verdict,
        Verdict::Pass,
        "clean preview vs final failed: {}",
        clean_preview_final.to_json_pretty()
    );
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
    assert_eq!(
        clean_stats.verdict,
        Verdict::Pass,
        "clean stats failed: {}",
        clean_stats.to_json_pretty()
    );

    // -------------------------------------------------------------------------
    // 2. Every damaged sample made by Python MUST fail its check with exact code
    // -------------------------------------------------------------------------
    let damaged = root.join("damaged");

    // 2a. Missing frame
    let r_missing = check_frame_file(
        &damaged.join("missing.png"),
        Some(0),
        Some(0),
        integrity_cfg,
    );
    assert_eq!(r_missing.verdict, Verdict::Fail);
    assert!(
        r_missing
            .findings
            .iter()
            .any(|f| f.code == "check.frame_missing")
    );

    // 2b. Empty (0-byte) frame
    let r_empty = check_frame_file(
        &damaged.join("empty.png"),
        Some(1),
        Some(2000),
        integrity_cfg,
    );
    assert_eq!(r_empty.verdict, Verdict::Fail);
    assert!(
        r_empty
            .findings
            .iter()
            .any(|f| f.code == "check.frame_empty")
    );

    // 2c. Unreadable frames (truncated PNG, garbage PNG, corrupted EXR)
    for bad_name in [
        "unreadable_truncated.png",
        "unreadable_garbage.png",
        "unreadable_corrupt.exr",
    ] {
        let r = check_frame_file(&damaged.join(bad_name), Some(2), Some(4000), integrity_cfg);
        assert_eq!(r.verdict, Verdict::Fail, "{bad_name} must fail");
        assert!(
            r.findings
                .iter()
                .any(|f| f.code == "check.frame_unreadable"),
            "{bad_name} expected check.frame_unreadable, got: {}",
            r.to_json_pretty()
        );
    }

    // 2d. Wrong size
    let r_wrong_size = check_frame_file(
        &damaged.join("wrong_size.png"),
        Some(3),
        Some(6000),
        integrity_cfg,
    );
    assert_eq!(r_wrong_size.verdict, Verdict::Fail);
    assert!(
        r_wrong_size
            .findings
            .iter()
            .any(|f| f.code == "check.frame_wrong_size")
    );

    // 2e. Single colour (solid black and solid grey)
    for flat_name in ["single_color_black.png", "single_color_grey.png"] {
        let r = check_frame_file(&damaged.join(flat_name), Some(4), Some(8000), integrity_cfg);
        assert_eq!(r.verdict, Verdict::Fail, "{flat_name} must fail");
        assert!(
            r.findings
                .iter()
                .any(|f| f.code == "check.frame_single_color")
        );
    }

    // 2f. Not-a-number / Inf in EXR written by Python OpenCV
    let r_nan = check_frame_file(
        &damaged.join("nan_frame.exr"),
        Some(5),
        Some(10000),
        integrity_cfg,
    );
    assert_eq!(
        r_nan.verdict,
        Verdict::Fail,
        "nan_frame.exr must fail: {}",
        r_nan.to_json_pretty()
    );
    assert!(
        r_nan
            .findings
            .iter()
            .any(|f| f.code == "check.frame_nan_or_inf")
    );
    assert_eq!(r_nan.metrics.nan_count, 12);
    assert_eq!(r_nan.metrics.inf_count, 4);

    // 2g. Lost fine detail
    let blurred = read_png(&damaged.join("blur_detail_loss.png")).unwrap();
    let r_detail = check_fine_detail(&blurred, &reference, FineDetailConfig::default());
    assert_eq!(r_detail.verdict, Verdict::Fail);
    assert!(
        r_detail
            .findings
            .iter()
            .any(|f| f.code == "check.detail_loss")
    );
    assert!(r_detail.metrics.detail_ratio < 0.75);

    // 2h. Brightness jump WITHOUT strike vs WITH strike tick (frame 10 -> tick 20_000),
    //     plus mid-frame tick (19_200 -> first frame at or after is frame 10),
    //     plus post-strike flicker MUST STILL FAIL (only jump INTO strike frame is allowed!).
    let jump_images = load_sequence_images(&damaged.join("jump_seq"), 24);
    let jump_refs: Vec<_> = jump_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    let jump_cfg = BrightnessJumpConfig::default();

    let r_jump_unlisted = check_images_brightness_jumps(&jump_refs, &[], jump_cfg).unwrap();
    assert_eq!(r_jump_unlisted.verdict, Verdict::Fail);
    assert!(
        r_jump_unlisted
            .findings
            .iter()
            .any(|f| f.code == "check.brightness_jump")
    );

    let strike_tick = FrameMetadata::at_frame_rate(10, 24, 1).tick.unwrap();
    assert_eq!(strike_tick, 20_000);
    let r_jump_listed =
        check_images_brightness_jumps(&jump_refs, &[strike_tick], jump_cfg).unwrap();
    assert_eq!(
        r_jump_listed.verdict,
        Verdict::Pass,
        "listed strike at tick 20_000 must suppress the step into frame 10: {}",
        r_jump_listed.to_json_pretty()
    );
    assert_eq!(r_jump_listed.metrics.suppressed_jumps.len(), 1);

    // Mid-frame tick 19_200 belongs to first frame at or after it (frame 10 at 20_000)
    let r_jump_mid_tick = check_images_brightness_jumps(&jump_refs, &[19_200], jump_cfg).unwrap();
    assert_eq!(r_jump_mid_tick.verdict, Verdict::Pass);
    assert_eq!(r_jump_mid_tick.metrics.suppressed_jumps[0].to_frame, 10);

    // Post-strike flicker: frame 10 jumps up AND frame 11 immediately jumps back down.
    // Listing only 20_000 allows 9->10 ONLY, so 10->11 MUST be reported!
    let flicker_images = load_sequence_images(&damaged.join("flicker_after_strike_seq"), 24);
    let flicker_refs: Vec<_> = flicker_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    let r_flicker = check_images_brightness_jumps(&flicker_refs, &[strike_tick], jump_cfg).unwrap();
    assert_eq!(
        r_flicker.verdict,
        Verdict::Fail,
        "jump right AFTER a strike must NOT be suppressed: {}",
        r_flicker.to_json_pretty()
    );
    assert_eq!(r_flicker.metrics.suppressed_jumps.len(), 1);
    assert_eq!(r_flicker.metrics.suppressed_jumps[0].to_frame, 10);
    assert_eq!(r_flicker.metrics.reported_jumps.len(), 1);
    assert_eq!(r_flicker.metrics.reported_jumps[0].to_frame, 11);

    // 2i. Dark-film damaged regions:
    //     - Lower half black on frame 12: caught by BOTH adaptive brightness jump AND region_glitch!
    //     - 64x64 square black on frame 12: caught by region_glitch reporting frame, place, and size!
    let dark_half_images = load_sequence_images(&damaged.join("dark_half_black_seq"), 24);
    let dark_half_refs: Vec<_> = dark_half_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    let r_half_jump = check_images_brightness_jumps(&dark_half_refs, &[], jump_cfg).unwrap();
    assert_eq!(
        r_half_jump.verdict,
        Verdict::Fail,
        "adaptive brightness jump must catch lower-half-black on dark film: {}",
        r_half_jump.to_json_pretty()
    );
    let r_half_region =
        check_region_glitches(&dark_half_refs, &[], RegionGlitchConfig::default()).unwrap();
    assert_eq!(
        r_half_region.verdict,
        Verdict::Fail,
        "region_glitch must catch lower-half-black: {}",
        r_half_region.to_json_pretty()
    );
    assert!(
        r_half_region
            .findings
            .iter()
            .any(|f| f.code == "check.region_glitch" && f.frame_index == Some(12))
    );
    let half_box = r_half_region.metrics.reported_glitches[0].region;
    assert!(half_box.y >= 300 && half_box.height >= 280);

    let dark_tile_images = load_sequence_images(&damaged.join("dark_tile64_black_seq"), 24);
    let dark_tile_refs: Vec<_> = dark_tile_images
        .iter()
        .map(|(f, tick, img)| (*f, *tick, img))
        .collect();
    let r_tile_region =
        check_region_glitches(&dark_tile_refs, &[], RegionGlitchConfig::default()).unwrap();
    assert_eq!(
        r_tile_region.verdict,
        Verdict::Fail,
        "region_glitch must catch 64x64 black square on dark film: {}",
        r_tile_region.to_json_pretty()
    );
    assert!(
        r_tile_region
            .findings
            .iter()
            .any(|f| f.code == "check.region_glitch" && f.frame_index == Some(12))
    );
    let tile_box = r_tile_region.metrics.reported_glitches[0].region;
    assert!(tile_box.x <= 156 && tile_box.x + tile_box.width >= 192);
    assert!(tile_box.y <= 252 && tile_box.y + tile_box.height >= 292);

    // 2j. Difference from approved draft / reference
    let ref_shifted = read_png(&damaged.join("ref_shifted.png")).unwrap();
    let r_ref_diff = check_reference_diff(&ref_shifted, &reference, ReferenceDiffConfig::default());
    assert_eq!(r_ref_diff.verdict, Verdict::Fail);
    assert!(
        r_ref_diff
            .findings
            .iter()
            .any(|f| f.code == "check.reference_diff")
    );

    // 2k. Preview vs final: mean exceeded (> 2/255) AND single block exceeded (> 8/255)
    let preview_bad_mean = read_png(&damaged.join("preview_bad_mean.png")).unwrap();
    let r_p_mean =
        check_preview_vs_final(&preview_bad_mean, &reference, PreviewFinalConfig::default());
    assert_eq!(r_p_mean.verdict, Verdict::Fail);
    assert!(
        r_p_mean
            .findings
            .iter()
            .any(|f| f.code == "check.preview_final_mean")
    );

    let preview_bad_block = read_png(&damaged.join("preview_bad_block.png")).unwrap();
    let r_p_block = check_preview_vs_final(
        &preview_bad_block,
        &reference,
        PreviewFinalConfig::default(),
    );
    assert_eq!(r_p_block.verdict, Verdict::Fail);
    assert!(
        r_p_block
            .findings
            .iter()
            .any(|f| f.code == "check.preview_final_max_block")
    );
    assert!(r_p_block.metrics.mean_diff_255 <= 2.0);

    // 2l. Frame stats: burnt-out and mostly-black damaged samples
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
    assert!(
        r_burnt
            .findings
            .iter()
            .any(|f| f.code == "check.stats_burnt_out")
    );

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
    assert!(
        r_black
            .findings
            .iter()
            .any(|f| f.code == "check.stats_excess_black")
    );

    // -------------------------------------------------------------------------
    // 3. Boundary pairs: just below and just above EVERY limit get opposite verdicts
    // -------------------------------------------------------------------------
    let b = root.join("boundaries");

    // 3a. Single-colour min_stddev (2/255)
    assert_eq!(
        check_frame_file(&b.join("stddev_below.png"), None, None, integrity_cfg).verdict,
        Verdict::Fail
    );
    assert_eq!(
        check_frame_file(&b.join("stddev_above.png"), None, None, integrity_cfg).verdict,
        Verdict::Pass
    );

    // 3b. Fine detail min_detail_ratio (0.75)
    assert_eq!(
        check_fine_detail(
            &read_png(&b.join("detail_below.png")).unwrap(),
            &reference,
            FineDetailConfig::default()
        )
        .verdict,
        Verdict::Fail
    );
    assert_eq!(
        check_fine_detail(
            &read_png(&b.join("detail_above.png")).unwrap(),
            &reference,
            FineDetailConfig::default()
        )
        .verdict,
        Verdict::Pass
    );

    // 3c. Reference diff max_mean_abs_diff (0.02)
    assert_eq!(
        check_reference_diff(
            &read_png(&b.join("ref_diff_pass.png")).unwrap(),
            &reference,
            ReferenceDiffConfig::default()
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_reference_diff(
            &read_png(&b.join("ref_diff_fail.png")).unwrap(),
            &reference,
            ReferenceDiffConfig::default()
        )
        .verdict,
        Verdict::Fail
    );

    // 3d. Preview vs final max_mean_diff (2/255)
    assert_eq!(
        check_preview_vs_final(
            &read_png(&b.join("preview_mean_pass.png")).unwrap(),
            &reference,
            PreviewFinalConfig::default()
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_preview_vs_final(
            &read_png(&b.join("preview_mean_fail.png")).unwrap(),
            &reference,
            PreviewFinalConfig::default()
        )
        .verdict,
        Verdict::Fail
    );

    // 3e. Preview vs final max_block_diff (8/255)
    assert_eq!(
        check_preview_vs_final(
            &read_png(&b.join("preview_block_pass.png")).unwrap(),
            &reference,
            PreviewFinalConfig::default()
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_preview_vs_final(
            &read_png(&b.join("preview_block_fail.png")).unwrap(),
            &reference,
            PreviewFinalConfig::default()
        )
        .verdict,
        Verdict::Fail
    );

    // 3f. Brightness jump fallback limit (0.08 on 2-frame pair)
    let jb0 = read_png(&b.join("jump_below_seq/f_00000.png")).unwrap();
    let jb1 = read_png(&b.join("jump_below_seq/f_00001.png")).unwrap();
    let ja0 = read_png(&b.join("jump_above_seq/f_00000.png")).unwrap();
    let ja1 = read_png(&b.join("jump_above_seq/f_00001.png")).unwrap();
    assert_eq!(
        check_images_brightness_jumps(&[(0, 0, &jb0), (1, 2000, &jb1)], &[], jump_cfg)
            .unwrap()
            .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_images_brightness_jumps(&[(0, 0, &ja0), (1, 2000, &ja1)], &[], jump_cfg)
            .unwrap()
            .verdict,
        Verdict::Fail
    );

    // 3g. Region glitch boundary pair (20x20 patch PASS vs 48x48 patch FAIL)
    let reg_below_imgs = load_sequence_images(&b.join("region_below_seq"), 5);
    let reg_above_imgs = load_sequence_images(&b.join("region_above_seq"), 5);
    let reg_below_refs: Vec<_> = reg_below_imgs.iter().map(|(f, t, i)| (*f, *t, i)).collect();
    let reg_above_refs: Vec<_> = reg_above_imgs.iter().map(|(f, t, i)| (*f, *t, i)).collect();
    assert_eq!(
        check_region_glitches(&reg_below_refs, &[], RegionGlitchConfig::default())
            .unwrap()
            .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_region_glitches(&reg_above_refs, &[], RegionGlitchConfig::default())
            .unwrap()
            .verdict,
        Verdict::Fail
    );

    // 3h. Frame stats burnt_out_share (0.10) and black_share (0.50)
    let burnt_lim = FrameStatsLimits {
        max_burnt_out_share: Some(0.10),
        ..Default::default()
    };
    assert_eq!(
        check_frame_stats(
            &read_png(&b.join("burnt_pass.png")).unwrap(),
            FrameStatsConfig::default(),
            burnt_lim
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_frame_stats(
            &read_png(&b.join("burnt_fail.png")).unwrap(),
            FrameStatsConfig::default(),
            burnt_lim
        )
        .verdict,
        Verdict::Fail
    );

    let black_lim = FrameStatsLimits {
        max_black_share: Some(0.50),
        ..Default::default()
    };
    assert_eq!(
        check_frame_stats(
            &read_png(&b.join("black_pass.png")).unwrap(),
            FrameStatsConfig::default(),
            black_lim
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_frame_stats(
            &read_png(&b.join("black_fail.png")).unwrap(),
            FrameStatsConfig::default(),
            black_lim
        )
        .verdict,
        Verdict::Fail
    );

    // Plain numbers & min/max_mean_brightness boundary check
    let stats_plain = compute_frame_stats(&reference, FrameStatsConfig::default()).unwrap();
    assert!(stats_plain.mean_brightness > 0.0 && stats_plain.mean_brightness < 1.0);
    assert_eq!(
        check_frame_stats(
            &reference,
            FrameStatsConfig::default(),
            FrameStatsLimits {
                min_mean_brightness: Some(stats_plain.mean_brightness - 0.01),
                max_mean_brightness: Some(stats_plain.mean_brightness + 0.01),
                ..Default::default()
            }
        )
        .verdict,
        Verdict::Pass
    );
    assert_eq!(
        check_frame_stats(
            &reference,
            FrameStatsConfig::default(),
            FrameStatsLimits {
                min_mean_brightness: Some(stats_plain.mean_brightness + 0.01),
                ..Default::default()
            }
        )
        .verdict,
        Verdict::Fail
    );
    assert_eq!(
        check_frame_stats(
            &reference,
            FrameStatsConfig::default(),
            FrameStatsLimits {
                max_mean_brightness: Some(stats_plain.mean_brightness - 0.01),
                ..Default::default()
            }
        )
        .verdict,
        Verdict::Fail
    );
}

#[test]
fn adaptive_brightness_limit_follows_dark_vs_bright_film_and_near_black_message_is_clear() {
    // Dark film: normal step 0.0005, sudden jump of 0.020 (below old 0.08 fixed limit!) -> MUST FAIL
    let mut dark_samples: Vec<BrightnessSample> = (0..24u32)
        .map(|f| BrightnessSample {
            frame_index: f,
            tick: f as i64 * 2000,
            mean_brightness: 0.09 + (f as f64) * 0.0005,
        })
        .collect();
    dark_samples[12].mean_brightness -= 0.025;
    let r_dark = check_brightness_jumps(&dark_samples, &[], BrightnessJumpConfig::default());
    assert_eq!(r_dark.verdict, Verdict::Fail);
    assert_eq!(r_dark.metrics.reported_jumps[0].to_frame, 12);
    assert!(r_dark.metrics.reported_jumps[0].limit < 0.02);

    // Bright smoothly-ramping film: steady step 0.015/frame -> adaptive limit is 8 * 0.015 = 0.12 -> PASS
    let bright_ramp: Vec<BrightnessSample> = (0..24u32)
        .map(|f| BrightnessSample {
            frame_index: f,
            tick: f as i64 * 2000,
            mean_brightness: 0.20 + (f as f64) * 0.015,
        })
        .collect();
    let r_bright = check_brightness_jumps(&bright_ramp, &[], BrightnessJumpConfig::default());
    assert_eq!(r_bright.verdict, Verdict::Pass);

    // Nearly-black non-empty image triggers single_color with helpful distinction message
    let size = Extent2D::new(32, 32).unwrap();
    let mut near_black = vec![0u8; 32 * 32 * 3];
    // Subtle dark gradient 0..=2 (stddev < 2/255, but max_luma > 0)
    for y in 0..32usize {
        for x in 0..32usize {
            let v = if y < 16 { 1u8 } else { 2u8 };
            let i = (y * 32 + x) * 3;
            near_black[i] = v;
            near_black[i + 1] = v;
            near_black[i + 2] = v;
        }
    }
    let img = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, near_black).unwrap();
    let res = check_frame_image(&img, Some(0), Some(0), IntegrityConfig::default());
    assert_eq!(res.verdict, Verdict::Fail);
    assert!(res.findings[0].message.contains("max_luma"));
    assert!(res.findings[0].message.contains("near-black"));
}

#[test]
fn catches_nan_in_auxiliary_exr_depth_layer_even_when_color_is_clean() {
    use rendom_image::{Frame, Layer};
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
    let color = Image::from_f32(
        size,
        PixelFormat::Rgb32F,
        ColorSpace::LinearSrgb,
        color_data,
    )
    .unwrap();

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
    assert!(
        res.findings
            .iter()
            .any(|f| f.code == "check.frame_nan_or_inf")
    );
    assert_eq!(res.metrics.nan_count, 1);
}
