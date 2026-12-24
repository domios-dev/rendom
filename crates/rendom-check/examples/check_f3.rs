//! Runs the compiled Rust `rendom-check` checks on a real read-only JPEG/PNG sequence
//! (specifically the 1,560-frame castle draft `C:/Developer/domios-promo/film/hogwarts/mock/f3`),
//! decoding frames read-only via `ffmpeg` raw RGB24 stream without modifying any source files.
//!
//! Usage:
//!   cargo run --release -p rendom-check --example check_f3 -- [f3_dir]

use rendom_check::{
    BlockGridFrame, BrightnessJumpConfig, BrightnessSample, FrameStatsConfig, IntegrityConfig,
    RegionGlitchConfig, check_brightness_jumps, check_frame_image, check_region_glitches,
    check_region_glitches_from_grids, compute_frame_stats, extract_block_grid,
};
use rendom_image::{ColorSpace, Extent2D, FrameMetadata, Image, PixelBuffer, PixelFormat};
use std::env;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const WIDTH: u32 = 540;
const HEIGHT: u32 = 960;
const FRAME_BYTES: usize = (WIDTH * HEIGHT * 3) as usize;
const SUB_START: usize = 560;
const SUB_END: usize = 583; // inclusive, 24 frames
const DMG_LOCAL: usize = 12; // global frame 572

fn damage_copy(src: &Image, y0: u32, y1: u32, x0: u32, x1: u32) -> Image {
    let mut out = src.clone();
    if let PixelBuffer::U8(buf) = out.pixels_mut() {
        let w = WIDTH as usize;
        for y in (y0 as usize)..(y1 as usize) {
            for x in (x0 as usize)..(x1 as usize) {
                let i = (y * w + x) * 3;
                buf[i] = 0;
                buf[i + 1] = 0;
                buf[i + 2] = 0;
            }
        }
    }
    out
}

fn secs_to_tick(s: f64) -> i64 {
    (s * 48_000.0).round() as i64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f3_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Developer\domios-promo\film\hogwarts\mock\f3"));

    let pattern = f3_dir.join("f_%04d.jpg");
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-start_number",
            "0",
            "-i",
        ])
        .arg(&pattern)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut stdout = child.stdout.take().expect("ffmpeg stdout");
    let size = Extent2D::new(WIDTH, HEIGHT)?;

    let mut brightness_samples: Vec<BrightnessSample> = Vec::with_capacity(1600);
    let mut block_grids: Vec<BlockGridFrame> = Vec::with_capacity(1600);
    let mut slice_560_583: Vec<(u32, i64, Image)> = Vec::with_capacity(24);
    let mut integrity_failures = 0usize;
    let integrity_cfg = IntegrityConfig {
        expected_size: Some(size),
        ..Default::default()
    };

    let mut frame_idx = 0u32;
    let mut raw = vec![0u8; FRAME_BYTES];
    loop {
        let mut read_total = 0usize;
        while read_total < FRAME_BYTES {
            let n = stdout.read(&mut raw[read_total..])?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        if read_total == 0 {
            break;
        }
        if read_total != FRAME_BYTES {
            return Err(format!("truncated frame {frame_idx}: got {read_total} bytes").into());
        }

        let tick = FrameMetadata::at_frame_rate(frame_idx, 24, 1).tick.unwrap();
        let img = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, raw.clone())?;

        let integ = check_frame_image(&img, Some(frame_idx), Some(tick), integrity_cfg);
        if !integ.passed() {
            integrity_failures += 1;
        }
        let stats = compute_frame_stats(&img, FrameStatsConfig::default())?;
        brightness_samples.push(BrightnessSample {
            frame_index: frame_idx,
            tick,
            mean_brightness: stats.mean_brightness,
        });
        block_grids.push(extract_block_grid(frame_idx, tick, &img, 30)?);

        let idx_usize = frame_idx as usize;
        if (SUB_START..=SUB_END).contains(&idx_usize) {
            slice_560_583.push((frame_idx, tick, img));
        }

        frame_idx += 1;
    }

    let status = child.wait()?;
    assert!(status.success(), "ffmpeg decode failed: {status}");
    println!("Decoded {frame_idx} frames from {} (read-only)", f3_dir.display());
    println!("Integrity failures across all {frame_idx} frames: {integrity_failures}");

    // -------------------------------------------------------------------------
    // A. Lovelace's 24-frame dark slice (560..=583) clean & damaged copies
    // -------------------------------------------------------------------------
    println!("\n=== A. 24-frame dark slice (frames {SUB_START}..={SUB_END}) ===");
    let sub_samples = &brightness_samples[SUB_START..=SUB_END];
    let sub_refs: Vec<_> = slice_560_583.iter().map(|(f, t, i)| (*f, *t, i)).collect();

    let clean_b = check_brightness_jumps(sub_samples, &[], BrightnessJumpConfig::default());
    let clean_r = check_region_glitches(&sub_refs, &[], RegionGlitchConfig::default())?;
    println!(
        "  Clean 24 frames: brightness={:?} (max_step={:.5}), region={:?} (max_score={:.2})",
        clean_b.verdict,
        clean_b.metrics.max_unallowed_delta,
        clean_r.verdict,
        clean_r.metrics.max_unallowed_score
    );
    assert!(clean_b.passed());
    assert!(clean_r.passed());

    let damage_cases: Vec<(&str, u32, u32, u32, u32)> = vec![
        ("whole_frame_black", 0, HEIGHT, 0, WIDTH),
        ("lower_half_black", HEIGHT / 2, HEIGHT, 0, WIDTH),
        ("64x64_center_black", 448, 512, 238, 302),
        ("64x64_castle_black", 350, 414, 220, 284),
        ("64x64_sky_black", 100, 164, 220, 284),
    ];
    for (name, y0, y1, x0, x1) in damage_cases {
        let mut copy_imgs = slice_560_583.clone();
        copy_imgs[DMG_LOCAL].2 = damage_copy(&copy_imgs[DMG_LOCAL].2, y0, y1, x0, x1);

        let integ = check_frame_image(
            &copy_imgs[DMG_LOCAL].2,
            Some(copy_imgs[DMG_LOCAL].0),
            Some(copy_imgs[DMG_LOCAL].1),
            integrity_cfg,
        );
        let refs: Vec<_> = copy_imgs.iter().map(|(f, t, i)| (*f, *t, i)).collect();
        let b_res = rendom_check::check_images_brightness_jumps(
            &refs,
            &[],
            BrightnessJumpConfig::default(),
        )?;
        let r_res = check_region_glitches(&refs, &[], RegionGlitchConfig::default())?;

        let region_summary = r_res
            .metrics
            .reported_glitches
            .first()
            .map(|g| {
                format!(
                    "frame={} at ({},{}) {}x{}px ({} blocks, score={:.2} > {:.2})",
                    g.frame_index,
                    g.region.x,
                    g.region.y,
                    g.region.width,
                    g.region.height,
                    g.region.block_count,
                    g.score,
                    g.limit
                )
            })
            .unwrap_or_else(|| "none".to_string());

        println!(
            "  Damaged {name:<20}: integrity={:?}, brightness={:?} (max_step={:.5}), region={:?} [{}]",
            integ.verdict,
            b_res.verdict,
            b_res.metrics.max_unallowed_delta,
            r_res.verdict,
            region_summary
        );
        assert!(
            !integ.passed() || !b_res.passed() || !r_res.passed(),
            "damage case {name} must be caught!"
        );
    }

    // -------------------------------------------------------------------------
    // B. Full 1,560-frame clip (without strikes and with mock3.py strike times)
    // -------------------------------------------------------------------------
    println!("\n=== B. Full {frame_idx}-frame clip ===");

    // Scripted strike/chapter event times directly from mock3.py (seconds -> ticks)
    let mock3_strikes: Vec<i64> = [
        0.8,   // T_SPOT (spotlight ON)
        1.0,   // mist start step (t < 1)
        4.3,   // T_OFF (spotlight OFF)
        8.3,   // T_FALL (slate drops, lawn light ramps)
        16.0,  // T_CLIFF
        21.7,  // T_HANG
        27.0,  // lawn light step (t < 27)
        27.6,  // T_GREEN
        29.2,  // T_BREAK
        32.6,  // T_SPIRE
        34.2,  // T_BRIDGE
        36.9,  // T_HILL
        43.2,  // T_TWO
        44.4,  // T_TALL
        46.9,  // T_LAST
        49.4,  // chapter transition / pre-battle
        49.6,  // chapter 7 background switch
        49.9,  // war lake hide_render switch
        52.1,  // T_WAR
        53.6,  // T_CALM
        55.6,  // T_NEW
        55.8,  // T_NEW + 0.2 war ends (lake reappears)
        60.75, // T_BROOM
        61.6,  // dark chapter switch (t > 61.6)
        62.75, // T_WIN (all windows light up)
    ]
    .into_iter()
    .map(secs_to_tick)
    .collect();

    let full_b_no_strikes =
        check_brightness_jumps(&brightness_samples, &[], BrightnessJumpConfig::default());
    let full_b_with_strikes = check_brightness_jumps(
        &brightness_samples,
        &mock3_strikes,
        BrightnessJumpConfig::default(),
    );
    let full_r_no_strikes =
        check_region_glitches_from_grids(&block_grids, &[], RegionGlitchConfig::default());
    let full_r_with_strikes = check_region_glitches_from_grids(
        &block_grids,
        &mock3_strikes,
        RegionGlitchConfig::default(),
    );

    println!(
        "  Brightness jumps (no strikes):   {} reported",
        full_b_no_strikes.metrics.reported_jumps.len()
    );
    println!(
        "  Brightness jumps (with strikes): {} reported ({} suppressed)",
        full_b_with_strikes.metrics.reported_jumps.len(),
        full_b_with_strikes.metrics.suppressed_jumps.len()
    );
    for j in &full_b_with_strikes.metrics.reported_jumps {
        println!(
            "    jump f={} (t={:.2}s): delta={:.5} > limit={:.5} (typical={:?})",
            j.to_frame,
            j.to_frame as f64 / 24.0,
            j.delta,
            j.limit,
            j.local_typical_step.map(|v| (v * 100000.0).round() / 100000.0)
        );
    }

    println!(
        "  Region glitches (no strikes):    {} reported",
        full_r_no_strikes.metrics.reported_glitches.len()
    );
    println!(
        "  Region glitches (with strikes):  {} reported ({} suppressed)",
        full_r_with_strikes.metrics.reported_glitches.len(),
        full_r_with_strikes.metrics.suppressed_glitches.len()
    );
    for g in &full_r_with_strikes.metrics.reported_glitches {
        println!(
            "    glitch f={} (t={:.2}s): box=({},{}) {}x{}px ({} blocks) score={:.2} > limit={:.2}",
            g.frame_index,
            g.frame_index as f64 / 24.0,
            g.region.x,
            g.region.y,
            g.region.width,
            g.region.height,
            g.region.block_count,
            g.score,
            g.limit
        );
    }

    Ok(())
}
