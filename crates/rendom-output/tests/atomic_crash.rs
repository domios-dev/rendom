use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, Layer, PixelFormat};
use rendom_output::{
    ExrCompression, ExrWriteOptions, PngCompression, PngWriteOptions, cleanup_temp_files,
    is_temp_file_name, read_exr, read_png, write_exr, write_png,
};
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const CHILD_DIR_ENV: &str = "RENDOM_CRASH_CHILD_DIR";

fn make_crash_test_png(w: u32, h: u32, frame_idx: u32) -> Image {
    let size = Extent2D::new(w, h).unwrap();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x.wrapping_mul(3) + y + frame_idx * 11) % 256) as u8);
            data.push(((x + y.wrapping_mul(5) + frame_idx * 17) % 256) as u8);
            data.push(((x ^ y ^ frame_idx) % 256) as u8);
        }
    }
    Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, data).unwrap()
}

fn make_crash_test_exr(w: u32, h: u32, frame_idx: u32) -> Frame {
    let size = Extent2D::new(w, h).unwrap();
    let px = (w * h) as usize;
    let color = Image::from_f32(
        size,
        PixelFormat::Rgb32F,
        ColorSpace::LinearSrgb,
        (0..px)
            .flat_map(|i| {
                let v = ((i + frame_idx as usize) % 255) as f32 / 255.0;
                [v, 1.0 - v, 0.5]
            })
            .collect(),
    )
    .unwrap();
    let depth = Image::from_f32(
        size,
        PixelFormat::R32F,
        ColorSpace::Data,
        (0..px).map(|i| 2.0 + (i % 100) as f32 * 0.1).collect(),
    )
    .unwrap();
    Frame::from_color(FrameMetadata::at_frame_rate(frame_idx, 24, 1), color)
        .unwrap()
        .with_layer(Layer::depth(depth).unwrap())
        .unwrap()
}

/// Helper test entry point executed ONLY when spawned as a child process by
/// [`process_killed_mid_write_leaves_no_corrupt_final_files`].
#[test]
fn atomic_crash_child_worker() {
    let Ok(dir_str) = env::var(CHILD_DIR_ENV) else {
        // No-op during normal test runs; only runs when spawned by the parent crash test.
        return;
    };
    let dir = Path::new(&dir_str);
    // Use large-enough frames (720x1280) so each PNG/EXR write spans several milliseconds on disk,
    // guaranteeing the parent's exact-PID kill catches active writes mid-flight.
    let w = 720u32;
    let h = 1280u32;
    let png_opts = PngWriteOptions {
        compression: PngCompression::Default,
        sync_to_disk: true,
    };
    let exr_opts = ExrWriteOptions {
        compression: ExrCompression::Zip16,
        parallel: true,
        sync_to_disk: true,
    };

    let base_png = make_crash_test_png(w, h, 0);
    let base_exr = make_crash_test_exr(w, h, 0);

    for idx in 0..200u32 {
        let png_path = dir.join(format!("f_{idx:05}.png"));
        let _ = write_png(&png_path, &base_png, png_opts);
        let exr_path = dir.join(format!("f_{idx:05}.exr"));
        let _ = write_exr(&exr_path, &base_exr, exr_opts);
    }
}

#[test]
fn process_killed_mid_write_leaves_no_corrupt_final_files() {
    let exe = env::current_exe().expect("current test binary path");
    let root = tempfile::tempdir().unwrap();

    // 12 rounds (> 10 required) killing at varied moments during writing.
    let kill_schedules_ms: [u64; 12] = [0, 2, 5, 10, 18, 25, 35, 50, 70, 95, 120, 160];
    let mut total_final_files_verified = 0usize;
    let mut rounds_with_observed_temp_file = 0usize;

    for (round, &delay_ms) in kill_schedules_ms.iter().enumerate() {
        let round_dir = root.path().join(format!("round_{round:02}"));
        fs::create_dir(&round_dir).unwrap();

        let mut child = Command::new(&exe)
            .args(["--exact", "atomic_crash_child_worker", "--nocapture"])
            .env(CHILD_DIR_ENV, &round_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn crash child process");

        let exact_pid = child.id();
        assert!(exact_pid > 0);

        // Wait until the child has started creating a temporary file (proving active write),
        // then add the round-specific jitter before killing that exact PID. The later half of the
        // rounds also waits for a finished file, so the test does not depend on a fast machine.
        let wait_start = Instant::now();
        let mut saw_temp = false;
        let mut saw_final = round < kill_schedules_ms.len() / 2;
        while wait_start.elapsed() < Duration::from_secs(20) {
            if let Ok(entries) = fs::read_dir(&round_dir) {
                for entry in entries.flatten() {
                    if entry
                        .file_name()
                        .to_str()
                        .is_some_and(is_temp_file_name)
                    {
                        saw_temp = true;
                    } else {
                        saw_final = true;
                    }
                }
            }
            if saw_temp && saw_final {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        if delay_ms > 0 {
            thread::sleep(Duration::from_millis(delay_ms));
        }

        // Kill ONLY the child process we spawned, by its exact OS process handle/PID.
        let _ = child.kill();
        let _ = child.wait();

        let mut temp_count = 0usize;
        for entry in fs::read_dir(&round_dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();

            if is_temp_file_name(&name_str) {
                temp_count += 1;
                continue;
            }

            // Every file under a final name MUST be complete, readable, and valid.
            let len = fs::metadata(&path).unwrap().len();
            assert!(
                len > 0,
                "round {round} (pid {exact_pid}): final file '{name_str}' was empty!"
            );

            if name_str.ends_with(".png") {
                let img = read_png(&path).unwrap_or_else(|e| {
                    panic!(
                        "round {round} (pid {exact_pid}): final PNG '{name_str}' is corrupt/incomplete: {e}"
                    )
                });
                assert_eq!(img.width(), 720);
                assert_eq!(img.height(), 1280);
                total_final_files_verified += 1;
            } else if name_str.ends_with(".exr") {
                let frame = read_exr(&path).unwrap_or_else(|e| {
                    panic!(
                        "round {round} (pid {exact_pid}): final EXR '{name_str}' is corrupt/incomplete: {e}"
                    )
                });
                assert_eq!(frame.size().width, 720);
                assert_eq!(frame.size().height, 1280);
                assert!(frame.color().is_some());
                assert!(frame.layer("depth").is_some());
                total_final_files_verified += 1;
            } else {
                panic!("unexpected file in round {round}: {name_str}");
            }
        }

        if saw_temp || temp_count > 0 {
            rounds_with_observed_temp_file += 1;
        }
        let cleaned = cleanup_temp_files(&round_dir).unwrap();
        assert_eq!(cleaned, temp_count);
    }

    assert!(
        rounds_with_observed_temp_file >= 1,
        "test must observe at least one mid-write temporary file to prove kills interrupted writes"
    );
    assert!(
        total_final_files_verified >= 1,
        "at least one completed final file should have been verified across the 12 rounds"
    );
}
