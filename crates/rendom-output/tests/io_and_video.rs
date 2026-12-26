use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, Layer, PixelFormat, f16};
use rendom_output::{
    ExrCompression, ExrWriteOptions, encode_exr_to_writer, read_exr_from_reader, FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError,
    OutputErrorCode, OutputTarget, PngCompression, PngWriteOptions, VideoColorTags, VideoConfig,
    VideoEncoder, WriteBackend, encode_png_sequence_to_video, encode_png_to_writer, probe_video, read_exr, read_png,
    write_atomically, write_exr, write_png,
};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn make_rgb8_pattern(w: u32, h: u32, frame_idx: u32) -> Image {
    let size = Extent2D::new(w, h).unwrap();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255 / w.max(1) + frame_idx * 5) % 256) as u8;
            let g = ((y * 255 / h.max(1) + frame_idx * 3) % 256) as u8;
            let b = (((x ^ y) + frame_idx * 7) % 256) as u8;
            data.push(r);
            data.push(g);
            data.push(b);
        }
    }
    Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, data).unwrap()
}

fn make_rgba8_pattern(w: u32, h: u32) -> Image {
    let size = Extent2D::new(w, h).unwrap();
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push((x % 256) as u8);
            data.push((y % 256) as u8);
            data.push(((x + y) % 256) as u8);
            data.push(if (x + y) % 2 == 0 { 255 } else { 128 });
        }
    }
    Image::from_u8(size, PixelFormat::Rgba8, ColorSpace::Srgb, data).unwrap()
}

fn make_rgb16_pattern(w: u32, h: u32) -> Image {
    let size = Extent2D::new(w, h).unwrap();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            data.push(((idx * 257) % 65536) as u16);
            data.push(((idx * 521 + 13) % 65536) as u16);
            data.push((65535 - ((idx * 131) % 65536)) as u16);
        }
    }
    Image::from_u16(size, PixelFormat::Rgb16, ColorSpace::Srgb, data).unwrap()
}

fn make_rgba16_pattern(w: u32, h: u32) -> Image {
    let size = Extent2D::new(w, h).unwrap();
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            data.push((idx % 65536) as u16);
            data.push(((idx * 17) % 65536) as u16);
            data.push(((idx * 97) % 65536) as u16);
            data.push(if idx % 3 == 0 { 65535 } else { 32768 });
        }
    }
    Image::from_u16(size, PixelFormat::Rgba16, ColorSpace::Srgb, data).unwrap()
}

#[test]
fn png_8bit_and_16bit_round_trip_identical_pixels() {
    let dir = tempfile::tempdir().unwrap();
    let opts = PngWriteOptions {
        compression: PngCompression::Fast,
        sync_to_disk: true,
    };

    let cases: Vec<(&str, Image)> = vec![
        ("rgb8.png", make_rgb8_pattern(64, 48, 0)),
        ("rgba8.png", make_rgba8_pattern(64, 48)),
        (
            "r8.png",
            Image::from_u8(
                Extent2D::new(32, 32).unwrap(),
                PixelFormat::R8,
                ColorSpace::Data,
                (0..(32 * 32)).map(|i| (i % 256) as u8).collect(),
            )
            .unwrap(),
        ),
        ("rgb16.png", make_rgb16_pattern(64, 48)),
        ("rgba16.png", make_rgba16_pattern(64, 48)),
        (
            "r16.png",
            Image::from_u16(
                Extent2D::new(32, 32).unwrap(),
                PixelFormat::R16,
                ColorSpace::Data,
                (0..(32 * 32)).map(|i| ((i * 63) % 65536) as u16).collect(),
            )
            .unwrap(),
        ),
    ];

    for (name, original) in cases {
        let path = dir.path().join(name);
        write_png(&path, &original, opts).unwrap();
        let decoded = read_png(&path).unwrap();
        assert_eq!(decoded.descriptor(), original.descriptor(), "descriptor mismatch for {name}");
        assert_eq!(decoded.pixels(), original.pixels(), "pixel mismatch for {name}");
    }
}

#[test]
fn exr_all_layers_round_trip_and_external_ffmpeg_readback() {
    let dir = tempfile::tempdir().unwrap();
    let w = 32u32;
    let h = 24u32;
    let size = Extent2D::new(w, h).unwrap();
    let px = (w * h) as usize;

    // Color layer: F32 linear RGB in [0.0, 1.0] so ffmpeg linear readback matches cleanly too.
    let mut color_f32 = Vec::with_capacity(px * 3);
    for y in 0..h {
        for x in 0..w {
            color_f32.push(x as f32 / (w - 1) as f32);
            color_f32.push(y as f32 / (h - 1) as f32);
            color_f32.push(((x + y) as f32) / ((w + h - 2) as f32));
        }
    }
    let color = Image::from_f32(size, PixelFormat::Rgb32F, ColorSpace::LinearSrgb, color_f32.clone())
        .unwrap();

    // Depth layer (R32F)
    let depth_data: Vec<f32> = (0..px).map(|i| 1.5 + i as f32 * 0.25).collect();
    let depth = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, depth_data).unwrap();

    // Normals layer (Rgb16F)
    let normals_data: Vec<f16> = (0..px)
        .flat_map(|i| {
            let a = (i % 10) as f32 / 10.0;
            [
                f16::from_f32(a),
                f16::from_f32(1.0 - a),
                f16::from_f32(-0.5),
            ]
        })
        .collect();
    let normals = Image::from_f16(size, PixelFormat::Rgb16F, ColorSpace::Data, normals_data).unwrap();

    // Motion layer (Rg32F)
    let motion_data: Vec<f32> = (0..px)
        .flat_map(|i| [((i as f32) * 0.01) - 1.0, -((i as f32) * 0.005)])
        .collect();
    let motion = Image::from_f32(size, PixelFormat::Rg32F, ColorSpace::Data, motion_data).unwrap();

    // Mask layer (R32F)
    let mask_data: Vec<f32> = (0..px).map(|i| if i % 2 == 0 { 1.0 } else { 0.25 }).collect();
    let mask = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, mask_data).unwrap();

    // Ids layer (R32U)
    let ids_data: Vec<u32> = (0..px).map(|i| 10_000 + i as u32 * 37).collect();
    let ids = Image::from_u32(size, PixelFormat::R32U, ColorSpace::Data, ids_data).unwrap();

    let mut meta = FrameMetadata::at_frame_rate(12, 24, 1);
    meta.seed = Some(987_654_321);
    meta.samples = Some(500);
    meta.shot = Some("tower_01".to_string());

    let frame = Frame::from_color(meta.clone(), color)
        .unwrap()
        .with_layer(Layer::depth(depth).unwrap())
        .unwrap()
        .with_layer(Layer::normals(normals).unwrap())
        .unwrap()
        .with_layer(Layer::motion(motion).unwrap())
        .unwrap()
        .with_layer(Layer::mask("mask.glass", mask).unwrap())
        .unwrap()
        .with_layer(Layer::ids("ids.piece", ids).unwrap())
        .unwrap();

    let exr_path = dir.path().join("f_00012.exr");
    write_exr(
        &exr_path,
        &frame,
        ExrWriteOptions {
            compression: ExrCompression::Zip16,
            parallel: true,
            sync_to_disk: true,
        },
    )
    .unwrap();

    // 1) Read back with our reader: exact metadata and bit-for-bit identical layers.
    let decoded = read_exr(&exr_path).unwrap();
    assert_eq!(decoded.metadata(), &meta);
    assert_eq!(decoded.layers().len(), 6);
    for orig_layer in frame.layers() {
        let dec_layer = decoded
            .layer(orig_layer.name())
            .unwrap_or_else(|| panic!("missing EXR layer '{}'", orig_layer.name()));
        assert_eq!(dec_layer.kind(), orig_layer.kind());
        assert_eq!(dec_layer.image().descriptor(), orig_layer.image().descriptor());
        assert_eq!(
            dec_layer.image().pixels(),
            orig_layer.image().pixels(),
            "layer '{}' pixels did not round-trip identically",
            orig_layer.name()
        );
    }

    // 2) Read back with an external program (ffmpeg) to verify third-party EXR compatibility
    //    and exact pixel values (part 0 = beauty RGB32F).
    let ff = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-apply_trc",
            "linear",
            "-i",
        ])
        .arg(&exr_path)
        .args(["-f", "rawvideo", "-pix_fmt", "gbrpf32le", "pipe:1"])
        .output()
        .expect("ffmpeg must be installed to verify EXR readback");
    assert!(
        ff.status.success(),
        "ffmpeg failed to decode our EXR: {}",
        String::from_utf8_lossy(&ff.stderr)
    );
    // gbrpf32le is planar G, B, R float32 little-endian
    assert_eq!(ff.stdout.len(), px * 3 * 4);
    let plane_bytes = px * 4;
    let g_plane = &ff.stdout[0..plane_bytes];
    let b_plane = &ff.stdout[plane_bytes..2 * plane_bytes];
    let r_plane = &ff.stdout[2 * plane_bytes..3 * plane_bytes];
    for i in 0..px {
        let r = f32::from_le_bytes(r_plane[i * 4..i * 4 + 4].try_into().unwrap());
        let g = f32::from_le_bytes(g_plane[i * 4..i * 4 + 4].try_into().unwrap());
        let b = f32::from_le_bytes(b_plane[i * 4..i * 4 + 4].try_into().unwrap());
        assert!(
            (r - color_f32[i * 3]).abs() < 1e-5
                && (g - color_f32[i * 3 + 1]).abs() < 1e-5
                && (b - color_f32[i * 3 + 2]).abs() < 1e-5,
            "ffmpeg EXR pixel mismatch at pixel {i}: got ({r},{g},{b}), expected ({},{},{})",
            color_f32[i * 3],
            color_f32[i * 3 + 1],
            color_f32[i * 3 + 2]
        );
    }

    // 3) Also verify external Python OpenCV (when enabled) can read a single-layer EXR written by us.
    let single_exr = dir.path().join("single_color.exr");
    let single_frame =
        Frame::from_color(FrameMetadata::at_frame_rate(0, 24, 1), frame.color().unwrap().image().clone())
            .unwrap();
    write_exr(&single_exr, &single_frame, ExrWriteOptions::default()).unwrap();
    let py = Command::new("py")
        .args([
            "-3.12",
            "-c",
            "import os, sys; os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'; import cv2, numpy as np; img = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED); assert img is not None and img.shape == (24, 32, 3), f'bad shape: {None if img is None else img.shape}'; assert abs(float(img[0, 31, 2]) - 1.0) < 1e-4 and abs(float(img[23, 0, 1]) - 1.0) < 1e-4, f'bad corners: {img[0,31]}, {img[23,0]}'",
        ])
        .arg(&single_exr)
        .output()
        .expect("py -3.12 must run");
    assert!(
        py.status.success(),
        "OpenCV EXR readback failed: {}",
        String::from_utf8_lossy(&py.stderr)
    );
}

#[test]
fn bounded_writer_enforces_max_waiting_frames_and_slow_disk_backpressure() {
    struct SlowBackend {
        delay: Duration,
        written: Mutex<Vec<u32>>,
    }
    impl WriteBackend for SlowBackend {
        fn write_job(&self, job: &FrameWriteJob) -> Result<(), OutputError> {
            thread::sleep(self.delay);
            self.written.lock().unwrap().push(job.frame.metadata().frame_index);
            Ok(())
        }
    }

    let backend = Arc::new(SlowBackend {
        delay: Duration::from_millis(25),
        written: Mutex::new(Vec::new()),
    });
    let writer = FrameWriter::with_backend(
        FrameWriterConfig {
            workers: 2,
            max_waiting_frames: 3,
        },
        backend.clone(),
    )
    .unwrap();

    let total_frames = 12u32;
    let img = make_rgb8_pattern(32, 32, 0);
    let t0 = Instant::now();
    for i in 0..total_frames {
        let frame = Frame::from_color(FrameMetadata::at_frame_rate(i, 24, 1), img.clone()).unwrap();
        writer
            .submit(FrameWriteJob {
                frame,
                targets: Vec::new(),
            })
            .unwrap();
        assert!(
            writer.stats().in_flight <= 3,
            "in_flight exceeded max_waiting_frames=3"
        );
    }
    let submit_elapsed = t0.elapsed();
    let stats = writer.finish().unwrap();

    assert_eq!(stats.submitted, total_frames as usize);
    assert_eq!(stats.completed, total_frames as usize);
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.in_flight, 0);
    assert!(
        stats.peak_in_flight <= 3,
        "peak_in_flight {} exceeded cap 3",
        stats.peak_in_flight
    );
    assert!(
        stats.blocked_submits > 0,
        "sender should have waited on slow disk"
    );
    assert!(
        submit_elapsed >= Duration::from_millis(80),
        "submit loop returned too quickly ({submit_elapsed:?}); backpressure did not engage"
    );

    let mut written = backend.written.lock().unwrap().clone();
    written.sort_unstable();
    let expected: Vec<u32> = (0..total_frames).collect();
    assert_eq!(written, expected, "every submitted frame must be written with none lost");
}

#[test]
fn full_disk_and_refused_write_return_error_with_next_step_and_no_finished_frame() {
    let dir = tempfile::tempdir().unwrap();

    // 1) Simulated disk-full mid-write through write_atomically
    let full_target = dir.path().join("disk_full_frame.png");
    let err = write_atomically(&full_target, true, |_file| {
        Err(OutputError::from_io(
            io::Error::new(io::ErrorKind::StorageFull, "simulated no space left on device"),
            &full_target,
            "write PNG data",
        ))
    })
    .unwrap_err();
    assert_eq!(err.code, OutputErrorCode::OutputDiskFull);
    assert_eq!(err.code.as_str(), "output.disk_full");
    assert!(!err.next_step.is_empty());
    assert!(
        !full_target.exists(),
        "disk-full failure must never leave a finished frame"
    );
    // Temp file must also be cleaned up
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

    // 2) Real OS refused write: parent path is an existing regular file
    let blocker = dir.path().join("not_a_directory");
    fs::write(&blocker, b"blocker").unwrap();
    let refused_target = blocker.join("f_00000.png");
    let img = make_rgb8_pattern(16, 16, 0);
    let err = write_png(&refused_target, &img, PngWriteOptions::default()).unwrap_err();
    assert!(!err.next_step.is_empty());
    assert!(err.code.as_str().starts_with("output."));
    assert!(!refused_target.exists());

    // 3) Real OS refused write: target path is an existing directory (rename refused)
    let dir_target = dir.path().join("target_is_a_dir.png");
    fs::create_dir(&dir_target).unwrap();
    let err = write_png(&dir_target, &img, PngWriteOptions::default()).unwrap_err();
    assert!(!err.next_step.is_empty());
    assert!(dir_target.is_dir());
    // Ensure no temp files were left behind
    let leftover_temps = fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_str().is_some_and(rendom_output::is_temp_file_name))
        .count();
    assert_eq!(leftover_temps, 0);

    // 4) Error propagation through async FrameWriter
    struct FullDiskBackend(PathBuf);
    impl WriteBackend for FullDiskBackend {
        fn write_job(&self, _job: &FrameWriteJob) -> Result<(), OutputError> {
            Err(OutputError::from_io(
                io::Error::new(io::ErrorKind::StorageFull, "disk full"),
                &self.0,
                "write frame",
            ))
        }
    }
    let async_target = dir.path().join("async_full.png");
    let writer = FrameWriter::with_backend(
        FrameWriterConfig {
            workers: 1,
            max_waiting_frames: 2,
        },
        Arc::new(FullDiskBackend(async_target.clone())),
    )
    .unwrap();
    writer
        .submit(FrameWriteJob {
            frame: Frame::from_color(FrameMetadata::new(0), img).unwrap(),
            targets: vec![OutputTarget::Png {
                path: async_target.clone(),
                layer_name: None,
                options: PngWriteOptions::default(),
            }],
        })
        .unwrap();
    let async_err = writer.finish().unwrap_err();
    assert_eq!(async_err.code, OutputErrorCode::OutputDiskFull);
    assert!(!async_err.next_step.is_empty());
    assert!(!async_target.exists());
}

#[test]
fn video_48_frames_24fps_colour_tags_verified_by_ffprobe() {
    let dir = tempfile::tempdir().unwrap();
    let mp4_path = dir.path().join("test_48.mp4");
    let w = 320u32;
    let h = 180u32;

    let mut config = VideoConfig::h264_bt709(w, h, (24, 1));
    config.color_tags = VideoColorTags::bt709();
    let mut enc = VideoEncoder::start(&mp4_path, config.clone()).unwrap();
    for f in 0..48u32 {
        let img = make_rgb8_pattern(w, h, f);
        enc.write_frame(&img).unwrap();
    }
    let summary = enc.finish().unwrap();
    assert_eq!(summary.frames_written, 48);
    assert!(mp4_path.exists());

    let probe = probe_video(&mp4_path, None).unwrap();
    assert_eq!(probe.frame_count, 48);
    assert_eq!(probe.width, w);
    assert_eq!(probe.height, h);
    assert_eq!(probe.frame_rate, (24, 1));
    assert!((probe.fps - 24.0).abs() < 1e-6);
    assert_eq!(probe.color_space.as_deref(), Some("bt709"));
    assert_eq!(probe.color_primaries.as_deref(), Some("bt709"));
    assert_eq!(probe.color_transfer.as_deref(), Some("bt709"));
    assert_eq!(probe.color_range.as_deref(), Some("tv"));

    // Also verify encoding from a PNG sequence written via FrameWriter.
    let seq_dir = dir.path().join("seq");
    fs::create_dir(&seq_dir).unwrap();
    let writer = FrameWriter::new(FrameWriterConfig {
        workers: 2,
        max_waiting_frames: 4,
    })
    .unwrap();
    for f in 0..12u32 {
        let frame =
            Frame::from_color(FrameMetadata::at_frame_rate(f, 24, 1), make_rgb8_pattern(w, h, f))
                .unwrap();
        writer
            .submit(FrameWriteJob {
                frame,
                targets: vec![OutputTarget::Png {
                    path: seq_dir.join(format!("f_{f:05}.png")),
                    layer_name: None,
                    options: PngWriteOptions::default(),
                }],
            })
            .unwrap();
    }
    let wstats = writer.finish().unwrap();
    assert_eq!(wstats.completed, 12);

    let seq_mp4 = dir.path().join("seq_12.mp4");
    let seq_summary = encode_png_sequence_to_video(
        &seq_dir.join("f_%05d.png"),
        0,
        &seq_mp4,
        config,
    )
    .unwrap();
    assert_eq!(seq_summary.frames_written, 12);
    let seq_probe = probe_video(&seq_mp4, None).unwrap();
    assert_eq!(seq_probe.frame_count, 12);
    assert_eq!(seq_probe.frame_rate, (24, 1));
    assert_eq!(seq_probe.color_space.as_deref(), Some("bt709"));
}

/// Finished films, read only: every PNG in the folder `RENDOM_PNGS`, packed again the fast way, must give the same pixels
/// and the same head (size, form and colours). `cargo test --release ... -- --ignored --nocapture`
#[test]
#[ignore = "needs a folder of pictures"]
fn finished_pictures_packed_fast_have_the_same_pixels() {
    let folder = std::env::var("RENDOM_PNGS").unwrap();
    let mut files: Vec<_> = std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()).collect();
    files.retain(|path| path.extension().is_some_and(|ending| ending == "png"));
    assert!(!files.is_empty());
    let (mut old, mut new, mut time) = (0, 0, std::time::Duration::ZERO);
    for path in &files {
        let there = std::fs::read(path).unwrap();
        let image = read_png(path).unwrap();
        let start = std::time::Instant::now();
        let mut fast = Vec::new();
        encode_png_to_writer(&mut fast, &image, PngWriteOptions { compression: PngCompression::Fast, ..Default::default() }, None).unwrap();
        time += start.elapsed();
        let again = rendom_output::read_png_from_reader(fast.as_slice(), None).unwrap();
        assert_eq!(again.descriptor(), image.descriptor(), "{}", path.display());
        assert!(again.pixels() == image.pixels(), "{}", path.display());
        // everything before the first packed bytes
        let head = |bytes: &[u8]| bytes.windows(4).position(|four| four == b"IDAT").map(|at| bytes[..at - 4].to_vec()).unwrap();
        assert_eq!(head(&there), head(&fast), "{}", path.display());
        (old, new) = (old + there.len(), new + fast.len());
    }
    println!("{} pictures: {:.1} MB, fast {:.1} MB, {:.0} ms each", files.len(), old as f64 / 1e6, new as f64 / 1e6, time.as_secs_f64() * 1e3 / files.len() as f64);
}

/// Whoever compares files by their digest finds the same frame the same, however often and in however many threads it is
/// written, and the entries put in order have moved nothing: every layer is read back as it was.
#[test]
fn the_same_frame_gives_the_same_exr_file() {
    let (w, h) = (90, 70);
    let size = Extent2D::new(w, h).unwrap();
    let numbers = |channels: u32| (0..w * h * channels).map(|i| (i.wrapping_mul(2_654_435_761) >> 12) as f32 / 1e5);
    let halves = numbers(3).map(f16::from_f32).collect();
    let colour = Image::from_f16(size, PixelFormat::Rgb16F, ColorSpace::LinearSrgb, halves).unwrap();
    let depth = Image::from_f32(size, PixelFormat::R32F, ColorSpace::Data, numbers(1).collect()).unwrap();
    let ids = Image::from_u32(size, PixelFormat::Rg32U, ColorSpace::Data, (0..w * h * 2).collect()).unwrap();
    let mut about = FrameMetadata::new(48);
    (about.tick, about.seed, about.samples) = (Some(96_000), Some(42), Some(64));
    (about.frame_rate, about.shot) = (Some((24, 1)), Some("main".to_owned()));
    let one = Frame::from_color(about, colour).unwrap();
    let many = one.clone().with_layer(Layer::ids("ids", ids).unwrap()).unwrap();
    let many = many.with_layer(Layer::depth(depth).unwrap()).unwrap();
    for frame in [one, many] {
        for compression in [ExrCompression::Zip16, ExrCompression::Uncompressed] {
            let write = |parallel: bool| {
                let options = ExrWriteOptions { compression, parallel, ..Default::default() };
                let mut file = io::Cursor::new(Vec::new());
                encode_exr_to_writer(&mut file, &frame, options, None).unwrap();
                file.into_inner()
            };
            let first = write(true);
            for n in 0..8 {
                assert!(write(n % 2 == 0) == first, "writing {n} gives another file");
            }
            assert_eq!(read_exr_from_reader(io::Cursor::new(first), None).unwrap(), frame);
        }
    }
}
