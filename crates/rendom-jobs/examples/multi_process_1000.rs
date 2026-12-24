//! Example: 1,000 frames shared by three processes, with one process killed halfway by exact PID.
//!
//! Run with:
//!   cargo run -p rendom-jobs --example multi_process_1000
//! or:
//!   cargo run --release -p rendom-jobs --example multi_process_1000

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rendom_jobs::{FrameOrder, FrameSpec, JobMode, JobQueue, JobSpec};

const TOTAL_FRAMES: u32 = 1_000;
const FRAME_WORK_US: u64 = 2_000; // 2 ms per frame => ~0.7 s with 3 processes

fn build_spec() -> JobSpec {
    let frames: Vec<FrameSpec> = (0..TOTAL_FRAMES)
        .map(|f| FrameSpec::new(f, format!("example-v1:frame-{f:04}").into_bytes()))
        .collect();
    JobSpec::new(frames)
        .with_mode(JobMode::Full)
        .with_order(FrameOrder::coarse_to_fine())
}

fn precise_work(dur: Duration) {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

#[cfg(windows)]
fn kill_exact_pid(pid: u32) {
    use std::ffi::c_void;
    const PROCESS_TERMINATE: u32 = 0x0001;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> *mut c_void;
        fn TerminateProcess(hProcess: *mut c_void, uExitCode: u32) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_TERMINATE, 0, pid);
        if !h.is_null() {
            TerminateProcess(h, 9);
            CloseHandle(h);
        }
    }
}

#[cfg(not(windows))]
fn kill_exact_pid(pid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    unsafe {
        kill(pid as i32, 9);
    }
}

fn run_worker(job_dir: PathBuf, label: &str) {
    let mut queue = JobQueue::open(&job_dir, build_spec()).expect("worker failed to open queue");
    let report = queue
        .run(|_ctx| {
            precise_work(Duration::from_micros(FRAME_WORK_US));
            Ok(())
        })
        .expect("worker run failed");
    println!(
        "worker={label} pid={} worker_id={} drawn={} reclaimed_dead={} mean_overhead_ms={:.3} median_overhead_ms={:.3} p95_overhead_ms={:.3}",
        report.pid,
        report.worker_id,
        report.drawn_by_this_worker,
        report.reclaimed_from_dead,
        report.queue_timing.mean_overhead.as_secs_f64() * 1000.0,
        report.queue_timing.median_overhead.as_secs_f64() * 1000.0,
        report.queue_timing.p95_overhead.as_secs_f64() * 1000.0,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--worker") {
        let dir = PathBuf::from(&args[2]);
        let label = &args[3];
        run_worker(dir, label);
        return;
    }

    let job_dir =
        std::env::temp_dir().join(format!("rendom-jobs-example-1000-{}", std::process::id()));
    let _ = fs::remove_dir_all(&job_dir);
    fs::create_dir_all(&job_dir).expect("create temp job dir");

    // Pre-initialize the job directory so the coordinator can monitor progress.
    let monitor = JobQueue::open(&job_dir, build_spec()).expect("init job queue");

    let exe = std::env::current_exe().expect("current exe");
    let t0 = Instant::now();

    let mut child1 = Command::new(&exe)
        .args(["--worker", &job_dir.to_string_lossy(), "W1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn W1");
    let child2 = Command::new(&exe)
        .args(["--worker", &job_dir.to_string_lossy(), "W2"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn W2");
    let child3 = Command::new(&exe)
        .args(["--worker", &job_dir.to_string_lossy(), "W3"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn W3");

    let pid1 = child1.id();
    let pid2 = child2.id();
    let pid3 = child3.id();
    println!(
        "Started 3 workers on {TOTAL_FRAMES} frames: W1(pid={pid1}), W2(pid={pid2}), W3(pid={pid3})"
    );

    // Wait until ~halfway (500 frames done), then kill W1 by exact PID.
    let mut killed_at_done = None;
    loop {
        let prog = monitor.progress().expect("read progress");
        if prog.done >= 500 || prog.open == 0 {
            if child1.try_wait().expect("poll W1").is_none() {
                kill_exact_pid(pid1);
                killed_at_done = Some(prog.done);
                println!(
                    "Killed W1 (exact PID {pid1}) at {}/{TOTAL_FRAMES} frames done",
                    prog.done
                );
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    let _ = child1.wait();
    let out2 = child2.wait_with_output().expect("wait W2");
    let out3 = child3.wait_with_output().expect("wait W3");

    let elapsed = t0.elapsed();
    print!("{}", String::from_utf8_lossy(&out2.stdout));
    print!("{}", String::from_utf8_lossy(&out3.stdout));

    assert!(
        out2.status.success(),
        "W2 failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(
        out3.status.success(),
        "W3 failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(
        killed_at_done.is_some(),
        "Expected W1 to be killed halfway while still running"
    );

    let records = monitor.recorded_frames().expect("read recorded frames");
    let unique: HashSet<u32> = records.iter().map(|r| r.frame).collect();
    let final_progress = monitor.progress().expect("final progress");

    assert_eq!(
        records.len(),
        TOTAL_FRAMES as usize,
        "Expected 1,000 recorded frames"
    );
    assert_eq!(
        unique.len(),
        TOTAL_FRAMES as usize,
        "Every frame must be recorded exactly once"
    );
    assert_eq!(final_progress.done, TOTAL_FRAMES as u64);
    assert_eq!(final_progress.open, 0);
    assert_eq!(final_progress.failed, 0);

    // Confirm unchanged repeat draws nothing.
    drop(monitor);
    let mut verify_repeat = JobQueue::open(&job_dir, build_spec()).expect("reopen");
    let rep = verify_repeat
        .run(|_| panic!("repeat must draw nothing"))
        .expect("repeat run");
    assert!(rep.nothing_to_draw);
    assert_eq!(rep.drawn_by_this_worker, 0);

    println!(
        "PASS: {} frames recorded exactly once across 3 processes (1 killed halfway at {:?} done) in {:.2}s ({:.0} frames/hr).",
        records.len(),
        killed_at_done,
        elapsed.as_secs_f64(),
        final_progress.frames_per_hour
    );

    let _ = fs::remove_dir_all(&job_dir);
}
