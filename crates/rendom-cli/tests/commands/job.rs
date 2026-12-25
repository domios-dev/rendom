use crate::{FIXTURE, run_rendom};
use std::path::Path;

#[test]
fn job_status_reports_done_damaged_and_missing_jobs_read_only() {
    // 1. Missing required flag -> exit 2.
    let usage = run_rendom(&["job", "status", "--json"]);
    assert_eq!(usage.code, 2, "{}", usage.envelope);
    assert_eq!(usage.envelope["error"]["code"], "cli.usage");

    // 2. Non-existent job dir -> exit 3.
    let tmp = tempfile::tempdir().unwrap();
    let missing_job = tmp.path().join("does_not_exist");
    let missing_s = missing_job.to_string_lossy().into_owned();
    let missing = run_rendom(&["job", "status", "--job", &missing_s, "--json"]);
    assert_eq!(missing.code, 3, "{}", missing.envelope);
    assert_eq!(missing.envelope["error"]["code"], "job.not_found");
    assert!(
        !missing_job.exists(),
        "job status must never create directories"
    );

    // 3. Completed job reports state=done and progress.
    let out = tmp.path().join("done_job");
    let out_s = out.to_string_lossy().into_owned();
    let scene_s = Path::new(FIXTURE)
        .join("scene.json")
        .to_string_lossy()
        .into_owned();
    let rendered = run_rendom(&[
        "render", "draft", "--scene", &scene_s, "--range", "0f..3f", "--out", &out_s, "--json",
    ]);
    assert_eq!(rendered.code, 0, "{}", rendered.envelope);

    let status = run_rendom(&["job", "status", "--out", &out_s, "--json"]);
    assert_eq!(status.code, 0, "{}", status.envelope);
    assert_eq!(status.envelope["command"], "job status");
    assert_eq!(status.envelope["data"]["state"], "done");
    assert_eq!(status.envelope["data"]["progress"]["total"], 3);
    assert_eq!(status.envelope["data"]["progress"]["done"], 3);
    assert_eq!(status.envelope["data"]["progress"]["open"], 0);
    assert_eq!(status.envelope["data"]["progress"]["failed"], 0);
    assert!(
        status.envelope["data"]["manifest"]["scene"]
            .as_str()
            .is_some()
    );

    // 4. Damaged queue.state -> exit 5.
    let job_dir = rendered.envelope["data"]["job_dir"].as_str().unwrap();
    std::fs::write(
        Path::new(job_dir).join("queue.state"),
        b"corrupt_header_bytes",
    )
    .unwrap();
    let damaged = run_rendom(&["job", "status", "--job", job_dir, "--json"]);
    assert_eq!(damaged.code, 5, "{}", damaged.envelope);
    assert_eq!(damaged.envelope["error"]["code"], "job.state_damaged");
}
