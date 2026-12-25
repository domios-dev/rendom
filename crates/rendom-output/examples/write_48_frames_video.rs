//! Example: writes 48 test PNG frames via bounded off-thread `FrameWriter`, encodes an H.264
//! BT.709 24 fps MP4 video via `ffmpeg`, and verifies the output with `ffprobe`.
//!
//! Usage:
//!   cargo run -p rendom-output --example write_48_frames_video -- [output_dir]

use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
use rendom_output::{
    FrameWriteJob, FrameWriter, FrameWriterConfig, OutputTarget, PngCompression, PngWriteOptions,
    VideoConfig, encode_png_sequence_to_video, probe_video,
};
use std::env;
use std::fs;
use std::path::PathBuf;

fn render_test_frame(width: u32, height: u32, frame_idx: u32) -> Image {
    let size = Extent2D::new(width, height).unwrap();
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    let t = frame_idx as f32 / 48.0;
    let cx = width as f32 * (0.3 + 0.4 * t);
    let cy = height as f32 * (0.5 + 0.15 * (t * std::f32::consts::TAU).sin());
    let radius = (width.min(height) as f32) * 0.18;

    for y in 0..height {
        for x in 0..width {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let glow = (1.0 - (dist / (radius * 2.2)).min(1.0)).powf(2.0);
            let checker = (((x / 16) + (y / 16) + frame_idx) % 2) as f32 * 0.08;
            let base_y = y as f32 / height as f32;

            let r = (0.08 + 0.25 * base_y + 0.72 * glow + checker).clamp(0.0, 1.0);
            let g = (0.09 + 0.20 * (1.0 - base_y) + 0.55 * glow + checker).clamp(0.0, 1.0);
            let b = (0.14 + 0.30 * base_y + 0.25 * glow + checker).clamp(0.0, 1.0);

            rgb.push((r * 255.0).round() as u8);
            rgb.push((g * 255.0).round() as u8);
            rgb.push((b * 255.0).round() as u8);
        }
    }
    Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/demo_48"));
    let frames_dir = out_dir.join("frames");
    fs::create_dir_all(&frames_dir)?;

    let width = 540u32;
    let height = 960u32;
    let total_frames = 48u32;
    let frame_rate = (24u32, 1u32);

    let writer = FrameWriter::new(FrameWriterConfig {
        workers: 2,
        max_waiting_frames: 4,
    })?;
    let png_opts = PngWriteOptions {
        compression: PngCompression::Fast,
        sync_to_disk: true,
    };

    for idx in 0..total_frames {
        let img = render_test_frame(width, height, idx);
        let frame = Frame::from_color(
            FrameMetadata::at_frame_rate(idx, frame_rate.0, frame_rate.1),
            img,
        )?;
        writer.submit(FrameWriteJob {
            frame,
            targets: vec![OutputTarget::Png {
                path: frames_dir.join(format!("f_{idx:05}.png")),
                layer_name: None,
                options: png_opts,
            }],
        })?;
    }
    let stats = writer.finish()?;

    let video_path = out_dir.join("demo_48.mp4");
    let config = VideoConfig::h264_bt709(width, height, frame_rate)
        .with_expected_frames(total_frames as usize);
    let summary =
        encode_png_sequence_to_video(&frames_dir.join("f_%05d.png"), 0, &video_path, config)?;
    let probe = probe_video(&video_path, None)?;

    println!("frames_written_png: {}", stats.completed);
    println!("peak_in_flight: {}", stats.peak_in_flight);
    println!("video_path: {}", summary.output_path.display());
    println!(
        "ffprobe: {}x{} {} frames @ {}/{} fps ({:.2} fps), codec={}, pix_fmt={}, color_space={:?}, primaries={:?}, transfer={:?}, range={:?}",
        probe.width,
        probe.height,
        probe.frame_count,
        probe.frame_rate.0,
        probe.frame_rate.1,
        probe.fps,
        probe.codec_name,
        probe.pix_fmt,
        probe.color_space,
        probe.color_primaries,
        probe.color_transfer,
        probe.color_range,
    );

    assert_eq!(probe.frame_count, 48);
    assert_eq!(probe.width, width);
    assert_eq!(probe.height, height);
    assert_eq!(probe.frame_rate, (24, 1));
    Ok(())
}
