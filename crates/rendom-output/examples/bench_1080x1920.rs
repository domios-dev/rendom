//! Measures wall time (median and 95th percentile over 25 repeats after warm-up) to write
//! one realistic 1080x1920 frame as:
//! - 8-bit RGB PNG (Fast & Default compression, atomic with fsync)
//! - 16-bit RGB PNG (Fast compression, atomic with fsync)
//! - 6-layer OpenEXR (color Rgba16F, depth R32F, normals Rgb16F, motion Rg16F, mask R16F, ids R32U)
//!
//! Also measures multi-worker `FrameWriter` throughput and prints the number of writers needed
//! to sustain 70 frames per minute (857.1 ms/frame budget).
//!
//! Run in release mode for real measurements:
//!   cargo run --release -p rendom-output --example bench_1080x1920

use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, Layer, PixelFormat, f16};
use rendom_output::{
    ExrCompression, ExrWriteOptions, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputTarget,
    PngCompression, PngWriteOptions, write_exr, write_png,
};
use std::fs;
use std::time::Instant;

const W: u32 = 1080;
const H: u32 = 1920;
const WARMUP: usize = 3;
const REPEATS: usize = 25;
const TARGET_FPM: f64 = 70.0;

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn build_realistic_png8() -> Image {
    let size = Extent2D::new(W, H).unwrap();
    let px = (W * H) as usize;
    let mut data = Vec::with_capacity(px * 3);
    for y in 0..H {
        for x in 0..W {
            let h = hash32(x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263));
            let grain = (h & 7) as u8;
            let r = (((x * 180 / W) as u8).saturating_add(grain)).min(250);
            let g = (((y * 160 / H) as u8).saturating_add((h >> 3) as u8 & 7)).min(250);
            let b = ((((x ^ y) & 127) as u8).saturating_add((h >> 6) as u8 & 7)).min(250);
            data.push(r);
            data.push(g);
            data.push(b);
        }
    }
    Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, data).unwrap()
}

fn build_realistic_png16() -> Image {
    let size = Extent2D::new(W, H).unwrap();
    let px = (W * H) as usize;
    let mut data = Vec::with_capacity(px * 3);
    for y in 0..H {
        for x in 0..W {
            let h = hash32(x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263));
            let grain = (h & 255) as u16;
            data.push(((x * 48000 / W) as u16).saturating_add(grain));
            data.push(((y * 48000 / H) as u16).saturating_add(((h >> 8) & 255) as u16));
            data.push((((x ^ y) * 31) as u16).saturating_add(((h >> 16) & 255) as u16));
        }
    }
    Image::from_u16(size, PixelFormat::Rgb16, ColorSpace::Srgb, data).unwrap()
}

fn build_realistic_multilayer_frame() -> Frame {
    let size = Extent2D::new(W, H).unwrap();
    let px = (W * H) as usize;

    let mut color = Vec::with_capacity(px * 4);
    let mut depth = Vec::with_capacity(px);
    let mut normals = Vec::with_capacity(px * 3);
    let mut motion = Vec::with_capacity(px * 2);
    let mut mask = Vec::with_capacity(px);
    let mut ids = Vec::with_capacity(px);

    for y in 0..H {
        let fy = y as f32 / H as f32;
        for x in 0..W {
            let fx = x as f32 / W as f32;
            let h = hash32(x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263));
            let noise = ((h & 255) as f32) * (1.0 / 25500.0);

            color.push(f16::from_f32(0.05 + 0.8 * fx + noise));
            color.push(f16::from_f32(0.05 + 0.6 * fy + noise));
            color.push(f16::from_f32(0.10 + 0.4 * (1.0 - fy) + noise));
            color.push(f16::ONE);

            depth.push(2.0 + 40.0 * fy + 5.0 * fx + noise);

            normals.push(f16::from_f32(fx * 2.0 - 1.0));
            normals.push(f16::from_f32(fy * 2.0 - 1.0));
            normals.push(f16::from_f32(0.5));

            motion.push(f16::from_f32(0.002 * (fx - 0.5)));
            motion.push(f16::from_f32(-0.001 * (fy - 0.5)));

            mask.push(if ((x / 32) + (y / 32)) % 2 == 0 {
                f16::ONE
            } else {
                f16::ZERO
            });

            ids.push(((x / 16) + (y / 16) * 68) + 1);
        }
    }

    let color_img =
        Image::from_f16(size, PixelFormat::Rgba16F, ColorSpace::LinearSrgb, color).unwrap();
    let depth_img = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, depth).unwrap();
    let normals_img =
        Image::from_f16(size, PixelFormat::Rgb16F, ColorSpace::Data, normals).unwrap();
    let motion_img = Image::from_f16(size, PixelFormat::Rg16F, ColorSpace::Data, motion).unwrap();
    let mask_img = Image::from_f16(size, PixelFormat::R16F, ColorSpace::Data, mask).unwrap();
    let ids_img = Image::from_u32(size, PixelFormat::R32U, ColorSpace::Data, ids).unwrap();

    Frame::from_color(FrameMetadata::at_frame_rate(0, 24, 1), color_img)
        .unwrap()
        .with_layer(Layer::depth(depth_img).unwrap())
        .unwrap()
        .with_layer(Layer::normals(normals_img).unwrap())
        .unwrap()
        .with_layer(Layer::motion(motion_img).unwrap())
        .unwrap()
        .with_layer(Layer::mask("mask", mask_img).unwrap())
        .unwrap()
        .with_layer(Layer::ids("ids", ids_img).unwrap())
        .unwrap()
}

fn summarize(label: &str, samples_ms: &mut [f64], file_bytes: u64) {
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let median = if n % 2 == 0 {
        0.5 * (samples_ms[n / 2 - 1] + samples_ms[n / 2])
    } else {
        samples_ms[n / 2]
    };
    let p95_idx = ((n as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95 = samples_ms[p95_idx];
    let min = samples_ms[0];
    let max = samples_ms[n - 1];
    let mean = samples_ms.iter().sum::<f64>() / n as f64;

    let budget_ms = 60_000.0 / TARGET_FPM; // 857.14 ms/frame
    let fpm_one_writer = 60_000.0 / median;
    let writers_median = (median / budget_ms).ceil().max(1.0) as usize;
    let writers_p95 = (p95 / budget_ms).ceil().max(1.0) as usize;

    println!(
        "{label:<36} | median={median:7.2} ms | p95={p95:7.2} ms | mean={mean:7.2} ms | min={min:6.2} max={max:6.2} | size={:5.2} MB | 1-writer={fpm_one_writer:6.1} fpm | writers_for_70fpm: {writers_median} (p95: {writers_p95})",
        file_bytes as f64 / (1024.0 * 1024.0)
    );
}

fn bench_single<F>(label: &str, path: &std::path::Path, mut f: F)
where
    F: FnMut(&std::path::Path),
{
    for _ in 0..WARMUP {
        f(path);
    }
    let mut times = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let t0 = Instant::now();
        f(path);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    summarize(label, &mut times, bytes);
}

fn main() {
    let dir = tempfile::tempdir().expect("tempdir");
    println!(
        "Benchmarking 1080x1920 atomic frame output ({WARMUP} warm-up + {REPEATS} repeats each):"
    );
    println!(
        "Budget for 70 frames/minute = {:.2} ms/frame\n",
        60_000.0 / TARGET_FPM
    );

    let png8 = build_realistic_png8();
    let png16 = build_realistic_png16();
    let exr_frame = build_realistic_multilayer_frame();
    println!(
        "Uncompressed payload sizes: PNG8={:.2} MB, PNG16={:.2} MB, 6-layer EXR={:.2} MB\n",
        png8.byte_len() as f64 / (1024.0 * 1024.0),
        png16.byte_len() as f64 / (1024.0 * 1024.0),
        exr_frame.byte_len() as f64 / (1024.0 * 1024.0),
    );

    bench_single(
        "PNG 8-bit RGB (Fast, fsync=true)",
        &dir.path().join("bench8_fast.png"),
        |p| {
            write_png(
                p,
                &png8,
                PngWriteOptions {
                    compression: PngCompression::Fast,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    bench_single(
        "PNG 8-bit RGB (Default, fsync=true)",
        &dir.path().join("bench8_default.png"),
        |p| {
            write_png(
                p,
                &png8,
                PngWriteOptions {
                    compression: PngCompression::Default,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    bench_single(
        "PNG 16-bit RGB (Fast, fsync=true)",
        &dir.path().join("bench16_fast.png"),
        |p| {
            write_png(
                p,
                &png16,
                PngWriteOptions {
                    compression: PngCompression::Fast,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    bench_single(
        "EXR 6-layer (ZIP16 par, fsync=true)",
        &dir.path().join("bench_zip16.exr"),
        |p| {
            write_exr(
                p,
                &exr_frame,
                ExrWriteOptions {
                    compression: ExrCompression::Zip16,
                    parallel: true,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    bench_single(
        "EXR 6-layer (ZIP1 par, fsync=true)",
        &dir.path().join("bench_zip1.exr"),
        |p| {
            write_exr(
                p,
                &exr_frame,
                ExrWriteOptions {
                    compression: ExrCompression::Zip1,
                    parallel: true,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    bench_single(
        "EXR 6-layer (RLE par, fsync=true)",
        &dir.path().join("bench_rle.exr"),
        |p| {
            write_exr(
                p,
                &exr_frame,
                ExrWriteOptions {
                    compression: ExrCompression::Rle,
                    parallel: true,
                    sync_to_disk: true,
                },
            )
            .unwrap();
        },
    );

    // Measure sustained multi-worker throughput for 20 frames of PNG8 + 6-layer EXR together.
    println!(
        "\nSustained FrameWriter throughput (20 frames of 1080x1920 PNG8 + 6-layer EXR ZIP16):"
    );
    let png_frame =
        Frame::from_color(FrameMetadata::at_frame_rate(0, 24, 1), png8.clone()).unwrap();
    for workers in [1usize, 2, 4] {
        let sub = dir.path().join(format!("pool_w{workers}"));
        fs::create_dir_all(&sub).unwrap();
        let writer = FrameWriter::new(FrameWriterConfig {
            workers,
            max_waiting_frames: workers * 2,
        })
        .unwrap();
        let t0 = Instant::now();
        for i in 0..20u32 {
            writer
                .submit(FrameWriteJob {
                    frame: png_frame.clone(),
                    targets: vec![OutputTarget::Png {
                        path: sub.join(format!("p_{i:05}.png")),
                        layer_name: None,
                        options: PngWriteOptions {
                            compression: PngCompression::Fast,
                            sync_to_disk: true,
                        },
                    }],
                })
                .unwrap();
            writer
                .submit(FrameWriteJob {
                    frame: exr_frame.clone(),
                    targets: vec![OutputTarget::Exr {
                        path: sub.join(format!("e_{i:05}.exr")),
                        options: ExrWriteOptions {
                            compression: ExrCompression::Zip16,
                            parallel: true,
                            sync_to_disk: true,
                        },
                    }],
                })
                .unwrap();
        }
        let stats = writer.finish().unwrap();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let combined_fpm = 20.0 * 60.0 / elapsed_s;
        println!(
            "  workers={workers} (max_waiting={}) | 20 PNG+EXR pairs in {:.2}s => {:.1} frames/min (peak_in_flight={})",
            workers * 2,
            elapsed_s,
            combined_fpm,
            stats.peak_in_flight
        );
        let _ = fs::remove_dir_all(&sub);
    }
}
