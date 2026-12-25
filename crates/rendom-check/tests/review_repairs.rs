use rendom_check::{
    BrightnessJumpConfig, BrightnessSample, FineDetailConfig, FrameStatsConfig, FrameStatsLimits,
    IntegrityConfig, PreviewFinalConfig, ReferenceDiffConfig, RegionGlitchConfig, Verdict,
    check_brightness_jumps, check_fine_detail, check_frame, check_frame_image, check_frame_stats,
    check_images_brightness_jumps, check_preview_vs_final, check_reference_diff,
    check_region_glitches, check_region_glitches_from_grids, check_sequence_integrity,
    extract_block_grid,
};
use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
use std::path::Path;

fn make_gradient_f32(w: u32, h: u32) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32 / w.max(1) as f32) * 0.7 + 0.1;
            let g = (y as f32 / h.max(1) as f32) * 0.7 + 0.1;
            let b = (((x + y) % 17) as f32 / 17.0) * 0.6 + 0.2;
            data.push(r);
            data.push(g);
            data.push(b);
        }
    }
    Image::from_f32(
        Extent2D::new(w, h).unwrap(),
        PixelFormat::Rgb32F,
        ColorSpace::LinearSrgb,
        data,
    )
    .unwrap()
}

fn with_one_nan(mut img: Image, pixel_index: usize) -> Image {
    let buf = img.pixels_mut().as_f32_mut().unwrap();
    buf[pixel_index * 3] = f32::NAN;
    img
}

#[test]
fn finding_7_single_nan_fails_every_check() {
    let clean = make_gradient_f32(64, 64);
    let one_nan = with_one_nan(clean.clone(), 0); // corner pixel (0, 0) also tests border!
    let center_nan = with_one_nan(clean.clone(), 32 * 64 + 32);

    for bad in [&one_nan, &center_nan] {
        assert_eq!(
            check_frame_image(bad, Some(0), Some(0), IntegrityConfig::default()).verdict,
            Verdict::Fail,
            "check_frame_image must fail on single NaN"
        );
        let frame = Frame::from_color(FrameMetadata::new(0), bad.clone()).unwrap();
        assert_eq!(
            check_frame(&frame, IntegrityConfig::default()).verdict,
            Verdict::Fail,
            "check_frame must fail on single NaN"
        );
        assert_eq!(
            check_frame_stats(
                bad,
                FrameStatsConfig::default(),
                FrameStatsLimits::default()
            )
            .verdict,
            Verdict::Fail,
            "check_frame_stats must fail on single NaN"
        );
        assert_eq!(
            check_reference_diff(
                bad,
                &clean,
                ReferenceDiffConfig {
                    max_p99_abs_diff: Some(0.01),
                    max_pixel_abs_diff: Some(0.01),
                    ..Default::default()
                }
            )
            .verdict,
            Verdict::Fail,
            "check_reference_diff must fail on single NaN"
        );
        assert_eq!(
            check_preview_vs_final(bad, &clean, PreviewFinalConfig::default()).verdict,
            Verdict::Fail,
            "check_preview_vs_final must fail on single NaN"
        );
        assert_eq!(
            check_fine_detail(bad, &clean, FineDetailConfig::default()).verdict,
            Verdict::Fail,
            "check_fine_detail must fail on single NaN"
        );
        let seq = [(0u32, 0i64, &clean), (1, 2000, bad), (2, 4000, &clean)];
        assert_eq!(
            check_images_brightness_jumps(&seq, &[], BrightnessJumpConfig::default())
                .unwrap()
                .verdict,
            Verdict::Fail,
            "check_images_brightness_jumps must fail on single NaN"
        );
        assert_eq!(
            check_region_glitches(&seq, &[], RegionGlitchConfig::default())
                .unwrap()
                .verdict,
            Verdict::Fail,
            "check_region_glitches must fail on single NaN"
        );
        let grids = vec![
            extract_block_grid(0, 0, &clean, 30).unwrap(),
            extract_block_grid(1, 2000, bad, 30).unwrap(),
            extract_block_grid(2, 4000, &clean, 30).unwrap(),
        ];
        assert_eq!(
            check_region_glitches_from_grids(&grids, &[], RegionGlitchConfig::default()).verdict,
            Verdict::Fail,
            "check_region_glitches_from_grids must fail on single NaN"
        );
    }

    let nan_samples = [
        BrightnessSample {
            frame_index: 0,
            tick: 0,
            mean_brightness: 0.5,
        },
        BrightnessSample {
            frame_index: 1,
            tick: 2000,
            mean_brightness: f64::NAN,
        },
    ];
    assert_eq!(
        check_brightness_jumps(&nan_samples, &[], BrightnessJumpConfig::default()).verdict,
        Verdict::Fail,
        "check_brightness_jumps must fail on NaN sample"
    );
}

#[test]
fn finding_7_empty_list_fails_every_sequence_check() {
    assert_eq!(
        check_sequence_integrity(Path::new("."), &[], IntegrityConfig::default()).verdict,
        Verdict::Fail,
        "check_sequence_integrity must fail on empty list"
    );
    assert_eq!(
        check_brightness_jumps(&[], &[], BrightnessJumpConfig::default()).verdict,
        Verdict::Fail,
        "check_brightness_jumps must fail on empty list"
    );
    assert_eq!(
        check_images_brightness_jumps(&[], &[], BrightnessJumpConfig::default())
            .unwrap()
            .verdict,
        Verdict::Fail,
        "check_images_brightness_jumps must fail on empty list"
    );
    assert_eq!(
        check_region_glitches(&[], &[], RegionGlitchConfig::default())
            .unwrap()
            .verdict,
        Verdict::Fail,
        "check_region_glitches must fail on empty list"
    );
    assert_eq!(
        check_region_glitches_from_grids(&[], &[], RegionGlitchConfig::default()).verdict,
        Verdict::Fail,
        "check_region_glitches_from_grids must fail on empty list"
    );
    let empty_frame = Frame::new(Extent2D::new(16, 16).unwrap(), FrameMetadata::new(0));
    assert_eq!(
        check_frame(&empty_frame, IntegrityConfig::default()).verdict,
        Verdict::Fail,
        "check_frame must fail on a frame with zero layers"
    );
}

#[test]
fn finding_7_first_and_last_frame_glitches_are_caught_like_middle() {
    let ok = || {
        Image::from_u8(
            Extent2D::new(240, 240).unwrap(),
            PixelFormat::Rgb8,
            ColorSpace::Srgb,
            vec![120; 240 * 240 * 3],
        )
        .unwrap()
    };
    let bad = || {
        let mut v = vec![120u8; 240 * 240 * 3];
        for y in 0..80 {
            for x in 0..80 {
                for c in 0..3 {
                    v[(y * 240 + x) * 3 + c] = 0;
                }
            }
        }
        Image::from_u8(
            Extent2D::new(240, 240).unwrap(),
            PixelFormat::Rgb8,
            ColorSpace::Srgb,
            v,
        )
        .unwrap()
    };

    for k in [0usize, 15, 29] {
        let imgs: Vec<Image> = (0..30).map(|i| if i == k { bad() } else { ok() }).collect();
        let refs: Vec<_> = imgs
            .iter()
            .enumerate()
            .map(|(i, m)| (i as u32, i as i64 * 2000, m))
            .collect();

        let region = check_region_glitches(&refs, &[], RegionGlitchConfig::default()).unwrap();
        assert_eq!(
            region.verdict,
            Verdict::Fail,
            "region check must catch damaged frame {k}"
        );
        assert!(
            region
                .findings
                .iter()
                .any(|f| f.frame_index == Some(k as u32)),
            "region check must blame frame {k}, got: {:?}",
            region.findings
        );

        let bright =
            check_images_brightness_jumps(&refs, &[], BrightnessJumpConfig::default()).unwrap();
        assert_eq!(
            bright.verdict,
            Verdict::Fail,
            "brightness check must catch damaged frame {k}"
        );
    }
}

#[test]
fn parallel_sequence_check_preserves_frame_order_and_matches_single_frame_results() {
    use rendom_check::check_frame_file;
    use rendom_output::{PngWriteOptions, write_png};

    let dir = tempfile::tempdir().unwrap();
    let mut entries = Vec::new();
    let cfg = IntegrityConfig {
        expected_size: Some(Extent2D::new(64, 64).unwrap()),
        ..Default::default()
    };

    for i in 0..24u32 {
        let path = dir.path().join(format!("f_{i:05}.png"));
        match i {
            5 => {
                // Missing file
            }
            11 => {
                // Flat single-colour image
                let flat = Image::from_u8(
                    Extent2D::new(64, 64).unwrap(),
                    PixelFormat::Rgb8,
                    ColorSpace::Srgb,
                    vec![80u8; 64 * 64 * 3],
                )
                .unwrap();
                write_png(
                    &path,
                    &flat,
                    PngWriteOptions {
                        sync_to_disk: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
            17 => {
                // Wrong size
                let small = make_gradient_f32(32, 32).to_srgb_rgb8().unwrap();
                write_png(
                    &path,
                    &small,
                    PngWriteOptions {
                        sync_to_disk: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
            _ => {
                let good = make_gradient_f32(64, 64).to_srgb_rgb8().unwrap();
                write_png(
                    &path,
                    &good,
                    PngWriteOptions {
                        sync_to_disk: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
        }
        entries.push((i, i as i64 * 2000, path));
    }

    let par = check_sequence_integrity(dir.path(), &entries, cfg);
    assert_eq!(par.verdict, Verdict::Fail);
    assert_eq!(par.metrics.frames_expected, 24);
    assert_eq!(par.metrics.frames_passed, 21);
    assert_eq!(par.metrics.frames_failed, 3);
    assert_eq!(par.metrics.per_frame.len(), 24);

    // Every per_frame metric and every finding must match sequential check_frame_file in exact order.
    let mut seq_findings = Vec::new();
    for (slot, (idx, tick, path)) in entries.iter().enumerate() {
        let single = check_frame_file(path, Some(*idx), Some(*tick), cfg);
        assert_eq!(
            par.metrics.per_frame[slot], single.metrics,
            "mismatch at slot {slot}"
        );
        seq_findings.extend(single.findings);
    }
    assert_eq!(par.findings, seq_findings);
}

/// One colour with rectangles `[x, y, width, height, grey]` on it, in a picture 960 wide.
fn boxes(ground: u8, boxes: &[[i32; 5]]) -> Image {
    let (w, h) = (960i32, 540i32);
    let mut grey = vec![ground; (w * h) as usize];
    for &[x, y, bw, bh, level] in boxes {
        for row in y.max(0)..(y + bh).min(h) {
            for col in x.max(0)..(x + bw).min(w) {
                grey[(row * w + col) as usize] = level as u8;
            }
        }
    }
    let rgb = grey.into_iter().flat_map(|v| [v; 3]).collect();
    let size = Extent2D::new(w as u32, h as u32).unwrap();
    Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap()
}

fn blamed(frames: &[Image]) -> Vec<Option<u32>> {
    let refs: Vec<_> = (0u32..)
        .zip(frames)
        .map(|(i, m)| (i, i64::from(i) * 2000, m))
        .collect();
    let result = check_region_glitches(&refs, &[], RegionGlitchConfig::default()).unwrap();
    result.findings.iter().map(|f| f.frame_index).collect()
}

#[test]
fn a_box_moving_a_tenth_of_the_picture_passes_in_every_frame() {
    // [x, y] of the first frame, the step, and the size of the box
    let ways = [
        ([0, 200], [96, 0], [160, 160]),
        ([700, 200], [-96, 0], [160, 160]),
        ([10, 100], [100, 0], [320, 200]),
        ([20, 0], [68, 68], [200, 200]),
        ([300, 5], [0, 96], [128, 128]),
        ([7, 200], [96, 0], [100, 160]),
    ];
    for (start, step, size) in ways {
        for (ground, level) in [(40, 200), (200, 40), (90, 230)] {
            let frames: Vec<Image> = (0..5)
                .map(|i| {
                    let [x, y] = [0, 1].map(|a| start[a] + i * step[a]);
                    boxes(ground, &[[x, y, size[0], size[1], level]])
                })
                .collect();
            let found = blamed(&frames);
            assert!(
                found.is_empty(),
                "{start:?} {step:?} {size:?} on {ground}: {found:?}"
            );
        }
    }
}

#[test]
fn a_damaged_end_frame_is_found_beside_a_moving_box() {
    // a black tile far from the box, the box itself black, and a black tile under it
    let damages: [fn(i32) -> Vec<[i32; 5]>; 3] = [
        |x| vec![[x, 200, 160, 160, 200], [600, 0, 128, 128, 0]],
        |x| vec![[x, 200, 160, 160, 200], [x, 200, 160, 160, 0]],
        |x| vec![[x, 200, 160, 160, 200], [320, 380, 320, 160, 0]],
    ];
    for (which, damage) in damages.iter().enumerate() {
        for bad in [0, 4] {
            let frames: Vec<Image> = (0..5)
                .map(|i| {
                    let x = 96 * i;
                    let clean = vec![[x, 200, 160, 160, 200]];
                    boxes(90, &if i == bad { damage(x) } else { clean })
                })
                .collect();
            assert_eq!(blamed(&frames), [Some(bad as u32)], "damage {which}");
        }
    }
    // A standing thing is missing in the end frame, while the box moves elsewhere.
    for bad in [0, 4] {
        let frames: Vec<Image> = (0..5)
            .map(|i| {
                let mut all = vec![[96 * i, 0, 160, 160, 200]];
                if i != bad {
                    all.push([500, 300, 160, 160, 230]);
                }
                boxes(90, &all)
            })
            .collect();
        assert_eq!(blamed(&frames), [Some(bad as u32)], "missing thing");
    }
}
