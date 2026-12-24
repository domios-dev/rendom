use crate::run_rendom;

#[test]
fn doctor_reports_card_driver_ffmpeg_space_cache_and_gpu_users() {
    let ok = run_rendom(&["doctor", "--json"]);
    assert_eq!(ok.code, 0, "{}", ok.envelope);
    assert_eq!(ok.envelope["command"], "doctor");
    let data = &ok.envelope["data"];
    assert_eq!(data["card"]["ok"], true);
    assert!(!data["card"]["name"].as_str().unwrap().is_empty());
    assert!(!data["card"]["driver"].as_str().unwrap().is_empty());
    assert_eq!(data["ffmpeg"]["ok"], true);
    assert_eq!(data["free_space"]["ok"], true);
    assert!(data["free_space"]["free_gb"].as_f64().unwrap() >= 35.0);
    assert_eq!(data["shader_cache"]["ok"], true);
    assert!(data["other_gpu_users"]["processes"].is_array());

    // Impossibly high free-space requirement fails cleanly with exit 6.
    let low_space = run_rendom(&["doctor", "--min-free-gb", "999999999", "--json"]);
    assert_eq!(low_space.code, 6, "{}", low_space.envelope);
    assert_eq!(low_space.envelope["error"]["code"], "doctor.failed");

    // Unknown flag returns exit 2.
    let bad = run_rendom(&["doctor", "--unknown"]);
    assert_eq!(bad.code, 2, "{}", bad.envelope);
    assert_eq!(bad.envelope["error"]["code"], "cli.usage");
}
