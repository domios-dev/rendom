use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
use rendom_output::{
    FrameWriteJob, FrameWriter, FrameWriterConfig, OutputError, OutputTarget, PngWriteOptions,
    TEMP_FILE_PREFIX, VideoConfig, VideoEncoder, WriteBackend, cleanup_temp_files,
    encode_png_sequence_to_video, probe_video, read_png, rescue_finished_videos, write_atomically,
    write_png,
};
use std::fs;
use std::io::Write;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn make_rgb8(w: u32, h: u32, seed: u32) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 3 + y + seed * 7) % 256) as u8);
            data.push(((x + y * 5 + seed * 11) % 256) as u8);
            data.push(((x ^ y ^ seed) % 256) as u8);
        }
    }
    Image::from_u8(
        Extent2D::new(w, h).unwrap(),
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        data,
    )
    .unwrap()
}

#[cfg(windows)]
fn hold_without_delete_share(path: &std::path::Path) -> fs::File {
    use std::os::windows::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .share_mode(1 | 2) // FILE_SHARE_READ | FILE_SHARE_WRITE (no DELETE)
        .open(path)
        .unwrap()
}

#[cfg(windows)]
#[test]
fn finding_5_held_old_film_keeps_new_video_and_names_its_path() {
    let dir = tempfile::tempdir().unwrap();
    let film = dir.path().join("film.mp4");
    fs::write(&film, b"old-film-bytes").unwrap();
    let hold = hold_without_delete_share(&film);

    let img = make_rgb8(64, 64, 1);
    let mut enc = VideoEncoder::start(&film, VideoConfig::h264_bt709(64, 64, (24, 1))).unwrap();
    for _ in 0..12 {
        enc.write_frame(&img).unwrap();
    }
    let err = enc.finish().unwrap_err();
    drop(hold);

    // Old film stays intact.
    assert_eq!(fs::read(&film).unwrap(), b"old-film-bytes");

    // Newly encoded temp film must still exist on disk and be named in the error.
    let kept: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p != &film)
        .collect();
    assert_eq!(
        kept.len(),
        1,
        "expected newly encoded film to be kept on disk; error was: {err}"
    );
    let kept_path = &kept[0];
    assert!(
        err.to_string().contains(&kept_path.display().to_string()),
        "error must name kept path '{}', got: {err}",
        kept_path.display()
    );
    let probed = probe_video(kept_path, None).unwrap();
    assert_eq!(probed.frame_count, 12);
}

#[cfg(windows)]
#[test]
fn finding_5_frame_target_held_500ms_delays_and_loses_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let first_target = dir.path().join("f_00000.png");
    fs::write(&first_target, b"stale").unwrap();
    let hold = hold_without_delete_share(&first_target);

    let releaser = thread::spawn(move || {
        thread::sleep(Duration::from_millis(500));
        drop(hold);
    });

    let writer = FrameWriter::new(FrameWriterConfig {
        workers: 2,
        max_waiting_frames: 4,
    })
    .unwrap();
    let img = make_rgb8(32, 32, 3);
    let started = Instant::now();
    for i in 0..12u32 {
        let frame = Frame::from_color(FrameMetadata::at_frame_rate(i, 24, 1), img.clone()).unwrap();
        writer
            .submit(FrameWriteJob {
                frame,
                targets: vec![OutputTarget::Png {
                    path: dir.path().join(format!("f_{i:05}.png")),
                    layer_name: None,
                    options: PngWriteOptions {
                        sync_to_disk: false,
                        ..Default::default()
                    },
                }],
            })
            .expect("submit must not fail due to a 500 ms transient hold");
    }
    let stats = writer
        .finish()
        .expect("writer must succeed after 500 ms hold clears");
    releaser.join().unwrap();

    assert!(started.elapsed() >= Duration::from_millis(450));
    assert_eq!(stats.completed, 12);
    assert_eq!(stats.failed, 0);
    for i in 0..12u32 {
        let decoded = read_png(&dir.path().join(format!("f_{i:05}.png"))).unwrap();
        assert_eq!(decoded, img);
    }
}

#[test]
fn finding_6_cleanup_removes_dead_pid_and_never_living_pid() {
    let dir = tempfile::tempdir().unwrap();

    // Create a leftover temp file owned by a dead process (spawn and wait for a tiny child).
    #[cfg(windows)]
    let dead_pid = {
        let mut child = std::process::Command::new("cmd")
            .args(["/C", "exit 0"])
            .spawn()
            .unwrap();
        let pid = child.id();
        let _ = child.wait();
        pid
    };
    #[cfg(not(windows))]
    let dead_pid = {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        let _ = child.wait();
        pid
    };

    let dead_tmp = dir
        .path()
        .join(format!("{TEMP_FILE_PREFIX}{dead_pid}_0_dead.png"));
    fs::write(&dead_tmp, b"orphan").unwrap();

    // Also create a temp file belonging to our own living process, both closed and actively written.
    let live_closed_tmp = dir.path().join(format!(
        "{TEMP_FILE_PREFIX}{}_999999_live.png",
        std::process::id()
    ));
    fs::write(&live_closed_tmp, b"in-flight").unwrap();

    let final_path = dir.path().join("f.png");
    write_atomically(&final_path, false, |f| {
        f.write_all(b"half")
            .map_err(|e| OutputError::from_io(e, &final_path, "write half"))?;
        let removed = cleanup_temp_files(dir.path())?;
        assert_eq!(
            removed, 1,
            "cleanup must remove only the dead process leftover, not living process temp files"
        );
        f.write_all(b"rest")
            .map_err(|e| OutputError::from_io(e, &final_path, "write rest"))?;
        Ok(())
    })
    .expect("write_atomically must succeed even when cleanup runs concurrently");

    assert!(!dead_tmp.exists(), "dead process temp file must be removed");
    assert!(
        live_closed_tmp.exists(),
        "living process temp file must never be removed"
    );
    assert_eq!(fs::read(&final_path).unwrap(), b"halfrest");
}

#[test]
fn finding_8_png_sequence_gap_fails_names_missing_frame_and_keeps_old_film() {
    let dir = tempfile::tempdir().unwrap();
    let img = make_rgb8(64, 64, 5);
    for i in 0..30u32 {
        if i == 12 {
            continue;
        }
        write_png(
            &dir.path().join(format!("f_{i:05}.png")),
            &img,
            PngWriteOptions {
                sync_to_disk: false,
                ..Default::default()
            },
        )
        .unwrap();
    }

    let out_mp4 = dir.path().join("film.mp4");
    fs::write(&out_mp4, b"previous-good-film").unwrap();

    let err = encode_png_sequence_to_video(
        &dir.path().join("f_%05d.png"),
        0,
        &out_mp4,
        VideoConfig::h264_bt709(64, 64, (24, 1)),
    )
    .unwrap_err();

    let msg = err.to_string();
    assert!(
        msg.contains("12") || msg.contains("00012"),
        "error must name missing frame 12, got: {msg}"
    );
    assert_eq!(
        fs::read(&out_mp4).unwrap(),
        b"previous-good-film",
        "old film must stay intact when sequence has a gap"
    );
}

#[test]
fn finding_9_worker_panic_becomes_frame_error_and_never_hangs() {
    struct PanicOnSome;
    impl WriteBackend for PanicOnSome {
        fn write_job(&self, job: &FrameWriteJob) -> Result<(), OutputError> {
            let idx = job.frame.metadata().frame_index;
            if idx == 1 || idx == 2 {
                panic!("boom on frame {idx}");
            }
            Ok(())
        }
    }

    let writer = FrameWriter::with_backend(
        FrameWriterConfig {
            workers: 2,
            max_waiting_frames: 2,
        },
        Arc::new(PanicOnSome),
    )
    .unwrap();
    let img = make_rgb8(8, 8, 1);

    // Run inside a helper thread with a hard timeout so a deadlock fails the test instead of hanging.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        for i in 0..6u32 {
            let frame = Frame::from_color(FrameMetadata::new(i), img.clone()).unwrap();
            let _ = writer.submit(FrameWriteJob {
                frame,
                targets: Vec::new(),
            });
        }
        let stats_before_finish = writer.stats();
        let finish_res = writer.finish();
        let _ = done_tx.send((stats_before_finish, finish_res));
    });

    let (_before, finish_res) = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("writer hung forever after worker panics");
    let err = finish_res.expect_err("finish must report worker panic as an error");
    assert!(
        err.to_string().contains("panic") || err.to_string().contains("boom"),
        "unexpected panic error message: {err}"
    );
}

#[cfg(windows)]
#[test]
fn finding_5_sequence_encode_held_old_film_keeps_new_video_and_names_its_path() {
    let dir = tempfile::tempdir().unwrap();
    let img = make_rgb8(64, 64, 9);
    for i in 0..8u32 {
        write_png(
            &dir.path().join(format!("f_{i:05}.png")),
            &img,
            PngWriteOptions {
                sync_to_disk: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let film = dir.path().join("film.mp4");
    fs::write(&film, b"old-seq-film").unwrap();
    let hold = hold_without_delete_share(&film);

    let err = encode_png_sequence_to_video(
        &dir.path().join("f_%05d.png"),
        0,
        &film,
        VideoConfig::h264_bt709(64, 64, (24, 1)).with_expected_frames(8),
    )
    .unwrap_err();
    drop(hold);

    assert_eq!(fs::read(&film).unwrap(), b"old-seq-film");
    let kept: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p != &film
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".mp4"))
        })
        .collect();
    assert_eq!(
        kept.len(),
        1,
        "expected newly encoded sequence video to stay on disk; err: {err}"
    );
    assert!(err.to_string().contains(&kept[0].display().to_string()));
    assert_eq!(probe_video(&kept[0], None).unwrap().frame_count, 8);
}

#[test]
fn finding_8_expected_frames_catches_missing_tail_and_streaming_shortfall() {
    let dir = tempfile::tempdir().unwrap();
    let img = make_rgb8(64, 64, 4);
    for i in 0..10u32 {
        write_png(
            &dir.path().join(format!("f_{i:05}.png")),
            &img,
            PngWriteOptions {
                sync_to_disk: false,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let out_mp4 = dir.path().join("film.mp4");
    fs::write(&out_mp4, b"old-film").unwrap();

    // Ask for 12 frames when only 0..10 exist -> must fail naming frame 10 and keep old film.
    let err = encode_png_sequence_to_video(
        &dir.path().join("f_%05d.png"),
        0,
        &out_mp4,
        VideoConfig::h264_bt709(64, 64, (24, 1)).with_expected_frames(12),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("10"),
        "error must name missing frame 10, got: {err}"
    );
    assert_eq!(fs::read(&out_mp4).unwrap(), b"old-film");

    // Streaming VideoEncoder told to expect 10 frames, given only 4 -> must fail and keep old film.
    let mut enc = VideoEncoder::start(
        &out_mp4,
        VideoConfig::h264_bt709(64, 64, (24, 1)).with_expected_frames(10),
    )
    .unwrap();
    for _ in 0..4 {
        enc.write_frame(&img).unwrap();
    }
    let stream_err = enc.finish().unwrap_err();
    assert!(
        stream_err.to_string().contains("4") && stream_err.to_string().contains("10"),
        "streaming shortfall error should report counts, got: {stream_err}"
    );
    assert_eq!(fs::read(&out_mp4).unwrap(), b"old-film");
}

#[test]
fn finding_9_per_frame_receipt_and_callback_report_only_after_final_name() {
    let dir = tempfile::tempdir().unwrap();
    let writer = FrameWriter::new(FrameWriterConfig {
        workers: 2,
        max_waiting_frames: 4,
    })
    .unwrap();

    let cb_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut receipts = Vec::new();
    for i in 0..8u32 {
        let img = make_rgb8(32, 32, i);
        let frame = Frame::from_color(FrameMetadata::at_frame_rate(i, 24, 1), img).unwrap();
        let target_path = dir.path().join(format!("f_{i:05}.png"));
        let cb_path = target_path.clone();
        let cb_seen_clone = Arc::clone(&cb_seen);
        let receipt = writer
            .submit_with_callback(
                FrameWriteJob {
                    frame,
                    targets: vec![OutputTarget::Png {
                        path: target_path.clone(),
                        layer_name: None,
                        options: PngWriteOptions {
                            sync_to_disk: false,
                            ..Default::default()
                        },
                    }],
                },
                move |frame_idx, res| {
                    assert!(res.is_ok(), "frame {frame_idx} failed: {res:?}");
                    // Final path MUST already exist and be readable when the callback fires.
                    assert!(
                        cb_path.exists(),
                        "callback fired before final file '{}' existed",
                        cb_path.display()
                    );
                    assert!(read_png(&cb_path).is_ok());
                    cb_seen_clone.lock().unwrap().push(frame_idx);
                },
            )
            .unwrap();
        receipts.push((i, target_path, receipt));
    }

    for (i, path, receipt) in receipts {
        assert_eq!(receipt.frame_index(), i);
        receipt.wait().unwrap();
        assert!(
            path.exists(),
            "receipt resolved before final file '{}' existed",
            path.display()
        );
        assert!(read_png(&path).is_ok());
    }

    let stats = writer.finish().unwrap();
    assert_eq!(stats.completed, 8);
    assert_eq!(stats.failed, 0);
    let mut seen = cb_seen.lock().unwrap().clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..8u32).collect::<Vec<_>>());
}

#[test]
fn finding_9_per_frame_receipt_isolates_panic_to_that_frame() {
    struct PanicFrame1;
    impl WriteBackend for PanicFrame1 {
        fn write_job(&self, job: &FrameWriteJob) -> Result<(), OutputError> {
            if job.frame.metadata().frame_index == 1 {
                panic!("frame 1 exploded");
            }
            Ok(())
        }
    }

    let writer = FrameWriter::with_backend(
        FrameWriterConfig {
            workers: 2,
            max_waiting_frames: 2,
        },
        Arc::new(PanicFrame1),
    )
    .unwrap();
    let img = make_rgb8(8, 8, 0);
    let mut receipts = Vec::new();
    for i in 0..4u32 {
        let frame = Frame::from_color(FrameMetadata::new(i), img.clone()).unwrap();
        receipts.push(
            writer
                .submit(FrameWriteJob {
                    frame,
                    targets: Vec::new(),
                })
                .unwrap(),
        );
    }

    for r in receipts {
        let idx = r.frame_index();
        let res = r.wait();
        if idx == 1 {
            let err = res.expect_err("panicking frame 1 must return Err");
            assert!(err.to_string().contains("frame 1 exploded"));
        } else {
            res.unwrap_or_else(|e| panic!("healthy frame {idx} should succeed, got {e}"));
        }
    }

    let stats = writer.stats();
    assert_eq!(stats.completed, 3);
    assert_eq!(stats.failed, 1);
    assert_eq!(stats.in_flight, 0);
    assert!(writer.finish().is_err());
}

#[test]
fn cleaning_takes_a_torn_film_and_leaves_a_whole_one_which_then_gets_a_free_name() {
    let dir = tempfile::tempdir().unwrap();
    let film = dir.path().join("clip.mp4");
    let mut enc = VideoEncoder::start(&film, VideoConfig::h264_bt709(64, 64, (24, 1))).unwrap();
    for seed in 0..6 {
        enc.write_frame(&make_rgb8(64, 64, seed)).unwrap();
    }
    enc.finish().unwrap();
    let whole_bytes = fs::read(&film).unwrap();
    let earlier = dir.path().join("clip.new.mp4");
    fs::write(&earlier, b"kept before").unwrap();

    let mut child = std::process::Command::new("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let dead = child.id();
    child.wait().unwrap();
    let left = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(format!("{TEMP_FILE_PREFIX}{dead}_{name}"));
        fs::write(&path, bytes).unwrap();
        path
    };
    let whole = left("0_clip.mp4", &whole_bytes);
    let unknown = left("1_notes.txt", b"nobody knows");
    let torn = [
        left("2_clip.mp4", &whole_bytes[..whole_bytes.len() - 1]),
        left("3_clip.mp4", &whole_bytes[..40]),
        left("4_clip.mp4", b""),
        left("5_f_00001.png", b"half"),
    ];

    assert_eq!(cleanup_temp_files(dir.path()).unwrap(), torn.len());
    assert!(torn.iter().all(|path| !path.exists()));
    assert!(whole.exists() && unknown.exists());

    let kept = dir.path().join("clip.new2.mp4");
    assert_eq!(rescue_finished_videos(dir.path()).unwrap(), [kept.clone()]);
    assert_eq!(fs::read(&kept).unwrap(), whole_bytes);
    assert_eq!(fs::read(&earlier).unwrap(), b"kept before");
    assert!(!whole.exists());
}

#[test]
fn a_frame_of_another_size_is_named_before_anything_is_encoded() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..10u32 {
        let side = if i == 7 { 32 } else { 64 };
        let path = dir.path().join(format!("f_{i:05}.png"));
        write_png(&path, &make_rgb8(side, side, i), PngWriteOptions::default()).unwrap();
    }
    let film = dir.path().join("film.mp4");
    fs::write(&film, b"old film").unwrap();
    for expected in [Some(10), None] {
        let mut config = VideoConfig::h264_bt709(64, 64, (24, 1));
        config.expected_frames = expected;
        // Whoever starts the encoder gets another error: there is none.
        config.ffmpeg_bin = dir.path().join("no_ffmpeg");
        let pattern = dir.path().join("f_%05d.png");
        let err = encode_png_sequence_to_video(&pattern, 0, &film, config).unwrap_err();
        assert_eq!(err.code.as_str(), "output.invalid_image", "{err}");
        assert!(
            err.message.contains("frame 7 ") && err.message.contains("32x32"),
            "{err}"
        );
    }
    assert_eq!(fs::read(&film).unwrap(), b"old film");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 11);
}
