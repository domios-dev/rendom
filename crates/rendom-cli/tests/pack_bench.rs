//! CPU-only benchmark for 1080x1920 16-bit PNG check, conversion, packing and atomic writing.
//! Measures single-frame stage costs and multi-threaded throughput across thread counts for 48 frames.

use rendom_check::{IntegrityConfig, check_frame};
use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, ImageDescriptor, Layer, PixelFormat};
use rendom_output::{PngCompression, PngWriteOptions, encode_png_to_writer, write_png};
use rendom_render::{Drawn, FileFormat, for_file};
use std::sync::Arc;
use std::time::Instant;

const W: u32 = 1080;
const H: u32 = 1920;

fn make_drawn(noisy: bool) -> Drawn {
    let n = (W * H) as usize;
    let mut color = Vec::with_capacity(n * 3);
    let mut picture = Vec::with_capacity(n * 3);
    let mut ids = Vec::with_capacity(n * 2);
    let mut depth = Vec::with_capacity(n);
    let mut state = 0x1234_5678_u32;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for y in 0..H {
        let yf = y as f32 / H as f32;
        for x in 0..W {
            let xf = x as f32 / W as f32;
            let (r, g, b) = if noisy {
                let n0 = (next_u32() & 0xffff) as f32 / 65535.0;
                let n1 = (next_u32() & 0xffff) as f32 / 65535.0;
                let n2 = (next_u32() & 0xffff) as f32 / 65535.0;
                (
                    (0.15 + 0.5 * xf + 0.35 * n0).clamp(0.0, 1.0),
                    (0.12 + 0.5 * yf + 0.35 * n1).clamp(0.0, 1.0),
                    (0.18 + 0.4 * (1.0 - xf) + 0.35 * n2).clamp(0.0, 1.0),
                )
            } else {
                // Flat graphic bands with subtle film grain (~3-5 MB 16-bit PNG).
                let band = ((x / 90 + y / 120) % 5) as f32 * 0.18 + 0.08;
                let grain = ((next_u32() & 0xff) as f32 / 255.0 - 0.5) * 0.008;
                (
                    (band + grain).clamp(0.0, 1.0),
                    (band * 0.9 + 0.05 + grain).clamp(0.0, 1.0),
                    (1.0 - band * 0.6 + grain).clamp(0.0, 1.0),
                )
            };
            color.extend_from_slice(&[r * r, g * g, b * b]);
            picture.extend_from_slice(&[r, g, b]);
            ids.extend_from_slice(&[(x / 64) + 1, (y / 64) + 1]);
            depth.push(5.0 + yf * 20.0);
        }
    }
    let size = Extent2D::new(W, H).unwrap();
    let colour_img = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::LinearSrgb, color).unwrap();
    let picture_img = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::Srgb, picture).unwrap();
    let ids_img = Image::from_u32(size, PixelFormat::Rg32U, ColorSpace::Data, ids).unwrap();
    let depth_img = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, depth).unwrap();
    let frame = Frame::from_color(FrameMetadata::new(0), colour_img)
        .and_then(|f| f.with_layer(Layer::ids("ids", ids_img)?))
        .and_then(|f| f.with_layer(Layer::depth(depth_img)?))
        .unwrap();
    Drawn {
        frame,
        picture: picture_img,
        report: rendom_graph::Report {
            frame: "bench".into(),
            passes: vec![],
            gpu_ms: 0.0,
            span_ms: 0.0,
            wall_ms: 0.0,
            submissions: 0,
            longest_submission_ms: 0.0,
            stops: 0,
            skipped: vec![],
        },
        rays: Default::default(),
        remembered: Default::default(),
        focus_off: None,
    }
}

fn direct_png16(drawn: &Drawn) -> Image {
    let src = drawn.picture.pixels().as_f32().unwrap();
    let mut out = Vec::with_capacity(src.len());
    for &x in src {
        out.push((x.clamp(0.0, 1.0) * 65535.0).round() as u16);
    }
    Image::from_u16(drawn.picture.size(), PixelFormat::Rgb16, ColorSpace::Srgb, out).unwrap()
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

#[test]
#[ignore = "CPU packing benchmark"]
fn measure_png16_packing_and_threads() {
    let dir = tempfile::tempdir().unwrap();
    let expected = IntegrityConfig {
        expected_size: Some(Extent2D::new(W, H).unwrap()),
        ..Default::default()
    };

    // Also measure `from_le_bytes` for 4 layers (75 MB total, as in frame.rs::pack).
    let raw_colour = vec![0u8; (W * H * 12) as usize];
    let raw_ids = vec![0u8; (W * H * 8) as usize];
    let raw_depth = vec![0u8; (W * H * 4) as usize];
    let mut pack_ms = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        let _c = Image::from_le_bytes(ImageDescriptor::new(W, H, PixelFormat::Rgb32F, ColorSpace::LinearSrgb).unwrap(), &raw_colour).unwrap();
        let _p = Image::from_le_bytes(ImageDescriptor::new(W, H, PixelFormat::Rgb32F, ColorSpace::Srgb).unwrap(), &raw_colour).unwrap();
        let _i = Image::from_le_bytes(ImageDescriptor::new(W, H, PixelFormat::Rg32U, ColorSpace::Data).unwrap(), &raw_ids).unwrap();
        let _d = Image::from_le_bytes(ImageDescriptor::new(W, H, PixelFormat::R32F, ColorSpace::Data).unwrap(), &raw_depth).unwrap();
        pack_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!("pack (4 layers, 74.6 MB from_le_bytes): median {:.2} ms", median(pack_ms));

    for (label, noisy) in [("flat_graphic", false), ("detailed_12mb", true)] {
        let drawn = Arc::new(make_drawn(noisy));
        let (mut check_ms, mut for_file_ms, mut direct_ms, mut enc_ms, mut disk_sync_ms, mut disk_nosync_ms) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut png_bytes = 0usize;

        let ready_direct = direct_png16(&drawn);
        let ready_for_file = for_file(&drawn, FileFormat::Png16Small).unwrap();
        assert_eq!(ready_direct, *ready_for_file.color().unwrap().image(), "direct conversion must be bit-identical to for_file");

        for i in 0..7 {
            let t0 = Instant::now();
            let res = check_frame(&drawn.frame, expected);
            assert!(res.passed());
            check_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let _f = for_file(&drawn, FileFormat::Png16Small).unwrap();
            for_file_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let img = direct_png16(&drawn);
            direct_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let mut buf = Vec::with_capacity(14 * 1024 * 1024);
            encode_png_to_writer(
                &mut buf,
                &img,
                PngWriteOptions { compression: PngCompression::Fast, sync_to_disk: false },
                None,
            )
            .unwrap();
            enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            png_bytes = buf.len();

            let p1 = dir.path().join(format!("{label}_sync_{i}.png"));
            let t0 = Instant::now();
            write_png(&p1, &img, PngWriteOptions { compression: PngCompression::Fast, sync_to_disk: true }).unwrap();
            disk_sync_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let _ = std::fs::remove_file(&p1);

            let p2 = dir.path().join(format!("{label}_nosync_{i}.png"));
            let t0 = Instant::now();
            write_png(&p2, &img, PngWriteOptions { compression: PngCompression::Fast, sync_to_disk: false }).unwrap();
            disk_nosync_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let _ = std::fs::remove_file(&p2);
        }

        println!("\n=== {label} (1080x1920 16-bit PNG, {:.2} MB) ===", png_bytes as f64 / (1024.0 * 1024.0));
        println!(
            "single-thread median: check_frame={:.2} ms | for_file={:.2} ms | direct_rgb16={:.2} ms | encode_mem={:.2} ms | write_sync={:.2} ms | write_nosync={:.2} ms",
            median(check_ms),
            median(for_file_ms),
            median(direct_ms),
            median(enc_ms),
            median(disk_sync_ms),
            median(disk_nosync_ms),
        );

        // Multi-threaded 48-frame end-to-end (check + direct_rgb16 + atomic write_png).
        for sync in [true, false] {
            println!("  48 frames (check + direct_rgb16 + write_png, sync_to_disk={sync}):");
            for threads in [1usize, 2, 4, 6, 8, 12] {
                let out_sub = dir.path().join(format!("{label}_s{sync}_t{threads}"));
                std::fs::create_dir_all(&out_sub).unwrap();
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let t0 = Instant::now();
                std::thread::scope(|s| {
                    for _ in 0..threads {
                        let drawn = Arc::clone(&drawn);
                        let out_sub = &out_sub;
                        let next_idx = &next_idx;
                        s.spawn(move || {
                            let opts = PngWriteOptions {
                                compression: PngCompression::Fast,
                                sync_to_disk: sync,
                            };
                            loop {
                                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= 48 {
                                    break;
                                }
                                let res = check_frame(&drawn.frame, expected);
                                assert!(res.passed());
                                let img = direct_png16(&drawn);
                                let path = out_sub.join(format!("f_{i:05}.png"));
                                write_png(&path, &img, opts).unwrap();
                            }
                        });
                    }
                });
                let wall_s = t0.elapsed().as_secs_f64();
                let fps = 48.0 / wall_s;
                let ms_per_frame = (wall_s * 1e3) / 48.0;
                println!("    threads={threads:2}: {wall_s:6.3} s total | {ms_per_frame:6.2} ms/frame | {fps:6.2} pic/s");
                let _ = std::fs::remove_dir_all(&out_sub);
            }
        }
    }
}
