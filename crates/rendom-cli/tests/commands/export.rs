use crate::{FIXTURE, run_rendom};
use rendom_sheet::ClipMetadata;
use std::path::Path;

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
