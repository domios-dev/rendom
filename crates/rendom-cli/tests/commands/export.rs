use crate::{FIXTURE, run_rendom};
use rendom_image::{ColorSpace, Extent2D, Image, LayerKind, PixelFormat};
use rendom_output::{ExrWriteOptions, PngWriteOptions, probe_video, write_exr_image, write_png};
use rendom_sheet::ClipMetadata;
use std::path::Path;

/// Grey frames `f_00000.png`, ..., so that an export needs no card.
fn grey_frames(dir: &Path, count: u32, width: u32, height: u32) {
    let size = Extent2D::new(width, height).unwrap();
    let grey = vec![90; (width * height * 3) as usize];
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, grey).unwrap();
    for frame in 0..count {
        let path = dir.join(format!("f_{frame:05}.png"));
        write_png(&path, &image, PngWriteOptions::default()).unwrap();
    }
}

/// `render` cleans the folder before it opens the card, so this test hides the card from it.
#[cfg(windows)]
#[test]
fn a_film_exported_beside_an_open_player_outlives_the_next_render() {
    use std::os::windows::fs::OpenOptionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path();
    grey_frames(out, 6, 64, 64);
    let clip = out.join("clip.mp4");
    std::fs::write(&clip, b"old film").unwrap();
    let player = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(1 | 2) // others may read and write, not delete or replace
        .open(&clip)
        .unwrap();

    let scene = Path::new(FIXTURE).join("scene.json").to_string_lossy().into_owned();
    let folder = out.to_string_lossy().into_owned();
    let export = run_rendom(&["export", "clip", "--scene", &scene, "--dir", &folder]);
    assert_eq!(export.code, 5, "{}", export.envelope);
    assert_eq!(export.envelope["error"]["code"], "output.permission_denied");
    let message = export.envelope["error"]["message"].as_str().unwrap();
    let named = message.split('\'').rev().nth(1).expect("a name in quotes");
    let film = Path::new(named).to_path_buf();
    assert!(film.is_file(), "the answer names no file: {message}");

    // What a killed render leaves shows that the cleaning has run.
    let dead = {
        let mut child = std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        child.wait().unwrap();
        child.id()
    };
    let half = out.join(format!("._tmp_rendom_{dead}_0_f_00003.png"));
    std::fs::write(&half, b"half").unwrap();
    let render = std::process::Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(["render", "draft", "--scene", &scene, "--range", "0f..6f", "--out", &folder])
        .env("VK_DRIVER_FILES", out.join("no_card.json"))
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&render.stderr);
    assert_eq!(render.status.code(), Some(5), "no card, no picture: {said}");
    assert!(!half.exists(), "the cleaning did not run: {said}");

    assert_eq!(probe_video(&film, None).expect("the film is gone").frame_count, 6);
    assert_eq!(film, out.join("clip.new.mp4"));
    assert_eq!(std::fs::read(&clip).unwrap(), b"old film");
    drop(player);
}

#[test]
fn export_clip_dry_run_and_verified_mp4_with_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("seq");
    let clip = tmp.path().join("video/out.mp4");
    let sidecar = ClipMetadata::sidecar_path(&clip);
    let scene_s = Path::new(FIXTURE).join("scene.json").to_string_lossy().into_owned();
    let out_s = out.to_string_lossy().into_owned();
    let clip_s = clip.to_string_lossy().into_owned();

    // Render 6 frames.
    let rendered = run_rendom(&[
        "render", "draft", "--scene", &scene_s, "--range", "0f..6f", "--out", &out_s, "--json",
    ]);
    assert_eq!(rendered.code, 0, "{}", rendered.envelope);

    // 1. --dry-run creates neither video nor clip.json.
    let dry = run_rendom(&[
        "export", "clip", "--scene", &scene_s, "--dir", &out_s, "--out", &clip_s, "--dry-run",
        "--json",
    ]);
    assert_eq!(dry.code, 0, "{}", dry.envelope);
    assert_eq!(dry.envelope["command"], "export clip");
    assert_eq!(dry.envelope["data"]["dry_run"], true);
    assert_eq!(dry.envelope["data"]["metadata"]["frame_count"], 6);
    assert!(!clip.exists(), "--dry-run must not write clip");
    assert!(!sidecar.exists(), "--dry-run must not write clip.json");

    // 2. Real export writes mp4 + clip.json and passes ffprobe verification.
    let exported = run_rendom(&[
        "export", "clip", "--scene", &scene_s, "--dir", &out_s, "--out", &clip_s, "--json",
    ]);
    assert_eq!(exported.code, 0, "{}", exported.envelope);
    assert_eq!(exported.envelope["data"]["dry_run"], false);
    assert_eq!(exported.envelope["data"]["probe"]["frame_count"], 6);
    assert_eq!(exported.envelope["data"]["probe"]["frame_rate"], serde_json::json!([24, 1]));
    assert!(clip.is_file());
    assert!(sidecar.is_file());

    let meta = ClipMetadata::read_from_path(&sidecar).expect("read clip.json");
    assert_eq!(meta.first_frame, 0);
    assert_eq!(meta.frame_count, 6);
    assert_eq!(meta.frame_rate.parts(), (24, 1));
    assert_eq!(meta.size, [540, 960]);
    meta.verify_against_clip(&clip).expect("ffprobe must agree with clip.json");

    // 3. Missing frame refuses export with exit 6 and does not write a new clip.
    std::fs::remove_file(out.join("f_00002.png")).unwrap();
    let clip2 = tmp.path().join("video/bad.mp4");
    let clip2_s = clip2.to_string_lossy().into_owned();
    let gap = run_rendom(&[
        "export", "clip", "--scene", &scene_s, "--dir", &out_s, "--out", &clip2_s, "--json",
    ]);
    assert_eq!(gap.code, 6, "{}", gap.envelope);
    assert_eq!(gap.envelope["error"]["code"], "output.invalid_image");
    assert!(!clip2.exists());

    // 4. Bad extension returns exit 2.
    let bad_ext = run_rendom(&[
        "export", "clip", "--scene", &scene_s, "--dir", &out_s, "--out", "bad.avi", "--json",
    ]);
    assert_eq!(bad_ext.code, 2, "{}", bad_ext.envelope);
    assert_eq!(bad_ext.envelope["error"]["code"], "cli.usage");
}

#[test]
fn a_frame_of_another_size_stops_the_export_before_encoding() {
    let size = |side| Extent2D::new(side, side).unwrap();
    for ending in ["png", "exr"] {
        let tmp = tempfile::tempdir().unwrap();
        for frame in 0..5 {
            let side = if frame == 3 { 32 } else { 64 };
            let path = tmp.path().join(format!("f_{frame:05}.{ending}"));
            let values = (side * side * 3) as usize;
            if ending == "png" {
                let grey = vec![90; values];
                let image = Image::from_u8(size(side), PixelFormat::Rgb8, ColorSpace::Srgb, grey);
                write_png(&path, &image.unwrap(), PngWriteOptions::default()).unwrap();
            } else {
                let grey = vec![0.2; values];
                let image =
                    Image::from_f32(size(side), PixelFormat::Rgb32F, ColorSpace::LinearSrgb, grey);
                let (image, options) = (image.unwrap(), ExrWriteOptions::default());
                write_exr_image(&path, "color", LayerKind::Color, &image, options).unwrap();
            }
        }
        let time = Path::new(FIXTURE).join("time.json").to_string_lossy().into_owned();
        let folder = tmp.path().to_string_lossy().into_owned();
        let answer = run_rendom(&["export", "clip", "--time", &time, "--dir", &folder]);
        assert_eq!(answer.code, 6, "{}", answer.envelope);
        assert_eq!(answer.envelope["error"]["code"], "output.invalid_image");
        let message = answer.envelope["error"]["message"].as_str().unwrap();
        assert!(message.contains("frame 3 ") && message.contains("32x32"), "{message}");
        assert!(!answer.stderr.contains("encoding"), "{}", answer.stderr);
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 5);
    }
}

#[test]
fn export_clip_uses_scene_cues_without_a_flag() {
    let fixture = crate::copy_fixture();
    let folder = fixture.path();
    grey_frames(folder, 30, 64, 64);
    let sound = std::process::Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            r"aevalsrc=if(eq(n\,12000)\,0.5\,0):s=48000:d=1",
        ])
        .arg(folder.join("impulse.wav"))
        .output()
        .unwrap();
    assert!(
        sound.status.success(),
        "{}",
        String::from_utf8_lossy(&sound.stderr)
    );

    let scene = folder.join("scene.json");
    let mut authored: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&scene).unwrap()).unwrap();
    authored["sounds"] = serde_json::json!([
        {"name": "impulse", "files": ["impulse.wav"], "from": 0.5}
    ]);
    std::fs::write(&scene, serde_json::to_vec(&authored).unwrap()).unwrap();
    let args = [
        "export",
        "clip",
        "--scene",
        scene.to_str().unwrap(),
        "--dir",
        folder.to_str().unwrap(),
        "--range",
        "6f..30f",
    ];
    let dry = run_rendom(&[args.as_slice(), &["--dry-run"]].concat());
    assert_eq!(dry.code, 0, "{}", dry.envelope);
    assert_eq!(dry.envelope["data"]["sound"], true);
    assert!(!folder.join("clip.mp4").exists());

    let result = run_rendom(&args);
    assert_eq!(result.code, 0, "{}", result.envelope);
    assert_eq!(result.envelope["data"]["sound"], true);
    let clip = folder.join("clip.mp4");
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type,sample_rate,duration",
            "-of",
            "json",
        ])
        .arg(&clip)
        .output()
        .unwrap();
    assert!(probe.status.success());
    let probe: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    let streams = probe["streams"].as_array().unwrap();
    assert_eq!(streams.len(), 2);
    assert_eq!(streams[0]["codec_type"], "video");
    assert_eq!(streams[0]["duration"], "1.000000");
    assert_eq!(streams[1]["codec_name"], "aac");
    assert_eq!(streams[1]["duration"], streams[0]["duration"]);
    assert_eq!(streams[1]["sample_rate"], "48000");

    let pcm = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&clip)
        .args(["-map", "0:a", "-ac", "1", "-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(pcm.status.success());
    let (sample, peak) = pcm
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()).abs())
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(
        peak > 0.01 && sample.abs_diff(24_000) < 2_000,
        "{sample}, {peak}"
    );
}

#[test]
fn video_commands_explain_automatic_scene_sound() {
    for (command, fix) in [
        (["render", "fast"], "rendom render fast --video"),
        (["export", "clip"], "rendom export clip --scene"),
    ] {
        let answer = run_rendom(&[command[0], command[1], "--sound", "--dry-run"]);
        assert_eq!(answer.code, 2, "{}", answer.envelope);
        assert_eq!(answer.envelope["error"]["code"], "cli.usage");
        let message = answer.envelope["error"]["message"].as_str().unwrap();
        assert!(
            message.contains(fix) && message.contains("automatically"),
            "{message}"
        );
    }
}
