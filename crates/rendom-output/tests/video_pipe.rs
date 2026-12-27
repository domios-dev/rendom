//! Tests for `VideoPipe` direct raw RGBA8/RGB24 -> ffmpeg (h264_nvenc / libx264) streaming.

use rendom_output::{
    HardwareEncoder, OutputErrorCode, RawPixelFormat, VideoPipe, VideoPipeConfig, probe_video,
};
use std::process::Command;

fn audio_stream_count(video_path: &std::path::Path) -> usize {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
        ])
        .arg(video_path)
        .output()
        .expect("ffprobe must be installed");
    assert!(out.status.success());
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count()
}

#[test]
fn video_pipe_rgba8_auto_nvenc_produces_valid_h264_with_zero_temp_files() {
    let dir = tempfile::tempdir().unwrap();
    let out_mp4 = dir.path().join("stream.mp4");
    let (w, h, n) = (320u32, 180u32, 24usize);

    let cfg = VideoPipeConfig::h264_bt709(w, h, (24, 1)).with_expected_frames(n);
    let mut pipe = VideoPipe::start(&out_mp4, cfg).expect("start VideoPipe");
    let frame_bytes = (w * h * 4) as usize;

    for f in 0..n {
        let mut buf = pipe.take_buffer();
        buf.resize(frame_bytes, 0);
        let r = ((f * 10) % 256) as u8;
        let g = (255 - (f * 8) % 256) as u8;
        let b = 96u8;
        for px in buf.chunks_exact_mut(4) {
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
        pipe.push_raw_owned(buf).expect("push frame");
    }

    let summary = pipe.finish().expect("finish VideoPipe");
    assert_eq!(summary.frames_written, n);
    assert_eq!(summary.output_path, out_mp4);
    assert!(
        summary.encoder_name == "h264_nvenc" || summary.encoder_name == "libx264",
        "unexpected encoder: {}",
        summary.encoder_name
    );

    let probed = probe_video(&out_mp4, None).expect("ffprobe stream.mp4");
    assert_eq!((probed.width, probed.height), (w, h));
    assert_eq!(probed.frame_count, n as u64);
    assert_eq!(probed.codec_name, "h264");
    assert_eq!(probed.pix_fmt, "yuv420p");
    assert_eq!(probed.color_space.as_deref(), Some("bt709"));
    assert_eq!(audio_stream_count(&out_mp4), 0);

    let files: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files, vec!["stream.mp4".to_string()]);
}

#[test]
fn video_pipe_rgb24_software_fallback_works_and_cleans_up_on_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let out_mp4 = dir.path().join("sw.mp4");
    let (w, h, n) = (128u32, 96u32, 8usize);

    let cfg = VideoPipeConfig::h264_bt709(w, h, (24, 1))
        .with_input_format(RawPixelFormat::Rgb24)
        .with_hardware(HardwareEncoder::Software)
        .with_expected_frames(n);
    let mut pipe = VideoPipe::start(&out_mp4, cfg).expect("start software VideoPipe");
    assert_eq!(pipe.encoder_name(), "libx264");
    assert!(!pipe.hardware_accelerated());

    let raw = vec![120u8; (w * h * 3) as usize];
    for _ in 0..n {
        pipe.push_raw(&raw).expect("push rgb24");
    }
    let summary = pipe.finish().expect("finish software VideoPipe");
    assert_eq!(summary.frames_written, n);
    let probed = probe_video(&out_mp4, None).expect("probe sw.mp4");
    assert_eq!(probed.frame_count, n as u64);
    assert_eq!(probed.codec_name, "h264");

    // Expected frame mismatch must fail cleanly and leave no output or temp file behind.
    let bad_mp4 = dir.path().join("short.mp4");
    let bad_cfg = VideoPipeConfig::h264_bt709(w, h, (24, 1))
        .with_input_format(RawPixelFormat::Rgb24)
        .with_hardware(HardwareEncoder::Software)
        .with_expected_frames(10);
    let mut bad_pipe = VideoPipe::start(&bad_mp4, bad_cfg).unwrap();
    bad_pipe.push_raw(&raw).unwrap();
    let err = bad_pipe.finish().unwrap_err();
    assert_eq!(err.code, OutputErrorCode::OutputInvalidImage);
    assert!(!bad_mp4.exists(), "short video must not be committed");
    let remaining: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(remaining, vec!["sw.mp4".to_string()]);
}
