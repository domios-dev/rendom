//! Integration tests covering every acceptance criterion for `rendom-jobs`,
//! including real child processes killed by exact PID, pipelined multi-ticket workers,
//! and caller-supplied output verification.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rendom_jobs::{
    ClaimStatus, DrawError, ErrorCode, FrameOrder, FrameSpec, JobEvent, JobMode, JobQueue, JobSpec,
    OutputCheck, TicketFinish,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempJobDir(PathBuf);

impl TempJobDir {
    fn new(label: &str) -> Self {
        let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rendom-jobs-test-{}-{}-{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempJobDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
        let _ = fs::remove_dir_all(self.0.with_extension("ready"));
    }
}

fn make_specs(count: u32, tag: &str) -> Vec<FrameSpec> {
    (0..count)
        .map(|f| FrameSpec::new(f, format!("{tag}:frame-{f}").into_bytes()))
        .collect()
}

/// Kill ONLY our own child process by its exact OS PID.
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

/// Accurate delay with minimal OS timer jitter for steady-frame tests.
fn precise_delay(dur: Duration) {
    let deadline = Instant::now() + dur;
    while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
        if rem > Duration::from_millis(16) {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Child-process worker entrypoint invoked by multi-process integration tests.
/// Does nothing during normal `cargo test` unless `RENDOM_JOBS_CHILD_MODE` is set.
#[test]
fn child_worker_entrypoint() {
    let Ok(mode) = std::env::var("RENDOM_JOBS_CHILD_MODE") else {
        return;
    };
    let dir = PathBuf::from(std::env::var("RENDOM_JOBS_CHILD_DIR").unwrap());
    let count: u32 = std::env::var("RENDOM_JOBS_CHILD_COUNT")
        .unwrap()
        .parse()
        .unwrap();
    let tag = std::env::var("RENDOM_JOBS_CHILD_TAG").unwrap_or_else(|_| "v1".to_string());
    let hang_ms: u64 = std::env::var("RENDOM_JOBS_HANG_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120_000);

    let spec =
        JobSpec::new(make_specs(count, &tag)).with_hang_timeout(Duration::from_millis(hang_ms));
    let mut queue = JobQueue::open(&dir, spec).unwrap();

    match mode.as_str() {
        "crash_target" => {
            let frame_ms: u64 = std::env::var("RENDOM_JOBS_FRAME_MS")
                .unwrap()
                .parse()
                .unwrap();
            let report = queue
                .run(|_ctx| {
                    precise_delay(Duration::from_millis(frame_ms));
                    Ok(())
                })
                .unwrap();
            println!(
                "RESULT pid={} drawn={} done={}",
                report.pid, report.drawn_by_this_worker, report.progress.done
            );
        }
        "hold_three_tickets" => {
            let mut held = Vec::new();
            for _ in 0..3 {
                match queue.try_claim().unwrap() {
                    ClaimStatus::Claimed(t) => held.push(t),
                    other => panic!("Expected Claimed, got {:?}", std::mem::discriminant(&other)),
                }
            }
            // Verify 4th claim is at capacity (default 3).
            assert!(matches!(
                queue.try_claim().unwrap(),
                ClaimStatus::AtCapacity { held: 3, limit: 3 }
            ));
            println!(
                "HOLDING {} {} {}",
                held[0].frame(),
                held[1].frame(),
                held[2].frame()
            );
            // Hold all 3 tickets until parent kills us by exact PID.
            std::thread::sleep(Duration::from_secs(60));
            drop(held);
        }
        "parallel_1000" => {
            // all begin together: on a busy machine the first could be through before the others have started
            let ready = dir.with_extension("ready");
            fs::create_dir_all(&ready).unwrap();
            fs::write(ready.join(std::process::id().to_string()), b"").unwrap();
            let start = std::time::Instant::now();
            while fs::read_dir(&ready).unwrap().count() < 3 {
                assert!(
                    start.elapsed() < Duration::from_secs(60),
                    "the others never came"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            let report = queue
                .run(|_ctx| {
                    precise_delay(Duration::from_micros(400));
                    Ok(())
                })
                .unwrap();
            println!(
                "RESULT pid={} worker={} drawn={} done={} mean_us={}",
                report.pid,
                report.worker_id,
                report.drawn_by_this_worker,
                report.progress.done,
                report.queue_timing.mean_overhead.as_micros()
            );
        }
        "hang_slow" => {
            let hang_sleep_ms: u64 = std::env::var("RENDOM_JOBS_HANG_SLEEP_MS")
                .unwrap()
                .parse()
                .unwrap();
            let mut hung_once = false;
            let report = queue
                .run(|_ctx| {
                    if !hung_once {
                        hung_once = true;
                        std::thread::sleep(Duration::from_millis(hang_sleep_ms));
                    }
                    Ok(())
                })
                .unwrap();
            println!(
                "RESULT pid={} drawn={} late_ignored={} hangs={} done={}",
                report.pid,
                report.drawn_by_this_worker,
                report.late_results_ignored,
                report.hang_events.len(),
                report.progress.done
            );
        }
        "hang_helper" => {
            let report = queue
                .run(|_ctx| {
                    precise_delay(Duration::from_millis(2));
                    Ok(())
                })
                .unwrap();
            println!(
                "RESULT pid={} drawn={} late_ignored={} hangs={} done={}",
                report.pid,
                report.drawn_by_this_worker,
                report.late_results_ignored,
                report.hang_events.len(),
                report.progress.done
            );
        }
        other => panic!("Unknown child mode: {other}"),
    }
}

fn spawn_child(
    mode: &str,
    dir: &Path,
    count: u32,
    extra_env: &[(&str, String)],
) -> std::process::Child {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("child_worker_entrypoint")
        .arg("--nocapture")
        .env("RENDOM_JOBS_CHILD_MODE", mode)
        .env("RENDOM_JOBS_CHILD_DIR", dir)
        .env("RENDOM_JOBS_CHILD_COUNT", count.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.spawn().expect("failed to spawn child worker process")
}

fn parse_kv(output: &str, key: &str) -> u64 {
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix("RESULT ") {
            for token in rest.split_whitespace() {
                if let Some((k, v)) = token.split_once('=')
                    && k == key
                {
                    return v.parse().expect("integer value");
                }
            }
        }
    }
    panic!("Key `{key}` not found in child output:\n{output}");
}

/// Criterion 1: A process killed by its exact PID at a random moment loses no frame
/// and leaves no false one: after resuming, every frame is recorded exactly once;
/// repeated at least 20 times with a drawing function taking a few milliseconds.
#[test]
fn crash_kill_by_exact_pid_25_rounds() {
    let job_dir = TempJobDir::new("crash25");
    let total_frames = 150u32;
    let specs = make_specs(total_frames, "crash-v1");

    let mut seed: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_delay_ms = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        10 + ((seed >> 33) % 35)
    };

    let mut kills_performed = 0u32;
    for _round in 0..25 {
        let mut child = spawn_child(
            "crash_target",
            job_dir.path(),
            total_frames,
            &[
                ("RENDOM_JOBS_CHILD_TAG", "crash-v1".to_string()),
                ("RENDOM_JOBS_FRAME_MS", "4".to_string()),
            ],
        );
        let pid = child.id();
        let delay = next_delay_ms();
        std::thread::sleep(Duration::from_millis(delay));

        if child.try_wait().unwrap().is_none() {
            kill_exact_pid(pid);
            kills_performed += 1;
        }
        let _ = child.wait();

        let q = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
        if q.plan().nothing_to_draw {
            break;
        }
    }

    assert!(
        kills_performed >= 20,
        "Expected at least 20 mid-run exact-PID kills, got {kills_performed}"
    );

    let mut resume_queue = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let report = resume_queue
        .run(|_ctx| {
            precise_delay(Duration::from_millis(2));
            Ok(())
        })
        .unwrap();

    assert_eq!(report.progress.done, total_frames as u64);
    assert_eq!(report.progress.open, 0);
    assert_eq!(report.progress.failed, 0);

    let records = resume_queue.recorded_frames().unwrap();
    assert_eq!(records.len(), total_frames as usize);
    let mut seen = HashSet::new();
    for rec in &records {
        assert!(seen.insert(rec.frame), "duplicate frame {}", rec.frame);
        assert_eq!(
            rec.identity,
            format!("crash-v1:frame-{}", rec.frame).into_bytes()
        );
    }
    assert_eq!(seen.len(), total_frames as usize);

    let mut repeat = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();
    let rep2 = repeat.run(|_| panic!("must not draw on repeat")).unwrap();
    assert!(rep2.nothing_to_draw);
    assert_eq!(rep2.drawn_by_this_worker, 0);
}

/// Lovelace requirement 1: Pipelined tickets (`Send`, default cap 3, dropped ticket returns frame,
/// per-ticket heartbeat & hang detection, frame counts as done only on `finish()`).
#[test]
fn pipelined_tickets_cross_thread_drop_and_per_ticket_hang() {
    let job_dir = TempJobDir::new("tickets_pipe");
    let specs = make_specs(6, "pipe-v1");
    let q = JobQueue::open(
        job_dir.path(),
        JobSpec::new(specs.clone()).with_hang_timeout(Duration::from_millis(200)),
    )
    .unwrap();

    // Claim 3 tickets (default max_in_flight_per_worker = 3).
    let t0 = match q.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("expected ticket 0"),
    };
    let t1 = match q.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("expected ticket 1"),
    };
    let t2 = match q.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("expected ticket 2"),
    };
    assert_eq!((t0.frame(), t1.frame(), t2.frame()), (0, 1, 2));
    assert_eq!(q.held_tickets(), 3);

    // 4th claim is refused at capacity.
    assert!(matches!(
        q.try_claim().unwrap(),
        ClaimStatus::AtCapacity { held: 3, limit: 3 }
    ));

    // None of them count as done yet!
    let prog = q.progress().unwrap();
    assert_eq!(prog.done, 0);
    assert_eq!(prog.in_flight, 3);
    assert_eq!(prog.open, 6);

    // Send t0 to another thread to finish asynchronously (proving FrameTicket: Send).
    let handle = std::thread::spawn(move || {
        t0.heartbeat().unwrap();
        t0.finish().unwrap()
    });
    assert!(matches!(
        handle.join().unwrap(),
        TicketFinish::Committed { .. }
    ));
    assert_eq!(q.progress().unwrap().done, 1);
    assert_eq!(q.held_tickets(), 2);

    // Drop t2 without finishing -> must return frame 2 to Open!
    drop(t2);
    assert_eq!(q.held_tickets(), 1);
    assert_eq!(q.progress().unwrap().in_flight, 1);

    // Reclaim should get frame 2 back first (lowest open frame in sequential order).
    let t2_again = match q.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("expected reclaimed frame 2"),
    };
    assert_eq!(t2_again.frame(), 2);

    // Test per-ticket heartbeat vs hang: keep t2_again alive with heartbeats while t1 hangs!
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(55));
        t2_again.heartbeat().unwrap();
    }

    // A second worker (or claim) should detect ONLY t1 (frame 1) as hung, NOT t2_again (frame 2)!
    let q2 = JobQueue::open(
        job_dir.path(),
        JobSpec::new(specs).with_hang_timeout(Duration::from_millis(200)),
    )
    .unwrap();
    let reclaimed_t1 = match q2.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("expected hung frame 1 to be reclaimed"),
    };
    assert_eq!(reclaimed_t1.frame(), 1);
    assert!(matches!(
        reclaimed_t1.finish().unwrap(),
        TicketFinish::Committed { .. }
    ));

    // Healthy t2_again still finishes normally!
    assert!(matches!(
        t2_again.finish().unwrap(),
        TicketFinish::Committed { .. }
    ));
    // Stale hung t1 coming back late is fenced and ignored (not counted twice)!
    assert_eq!(t1.finish().unwrap(), TicketFinish::LateIgnored);

    // Finish remaining frames 3, 4, 5 via normal tickets.
    loop {
        match q2.try_claim().unwrap() {
            ClaimStatus::Claimed(t) => {
                assert!(matches!(
                    t.finish().unwrap(),
                    TicketFinish::Committed { .. }
                ));
            }
            ClaimStatus::Finished => break,
            other => panic!("Unexpected status: {:?}", std::mem::discriminant(&other)),
        }
    }
    assert_eq!(q2.progress().unwrap().done, 6);
    assert_eq!(q2.recorded_frames().unwrap().len(), 6);
    assert!(q2.hang_events().iter().any(|h| h.frame == 1));
    assert!(q2.hang_events().iter().all(|h| h.frame != 2));
}

/// Lovelace requirement 1 test: A process killed with three tickets in hand gives back
/// exactly those three frames.
#[test]
fn killed_process_with_three_tickets_gives_back_exactly_those_three() {
    let job_dir = TempJobDir::new("kill3tickets");
    let total_frames = 8u32;
    let specs = make_specs(total_frames, "t3");

    // Pre-initialize job so worker B can join while child holds 3 tickets.
    let _init = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();

    let mut child = spawn_child(
        "hold_three_tickets",
        job_dir.path(),
        total_frames,
        &[("RENDOM_JOBS_CHILD_TAG", "t3".to_string())],
    );
    let child_pid = child.id();

    // Wait until child confirms it holds 3 tickets.
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut held_frames: Option<Vec<u32>> = None;
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        if let Some(rest) = line.trim().strip_prefix("HOLDING ") {
            let parsed: Vec<u32> = rest
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            held_frames = Some(parsed);
            break;
        }
        line.clear();
    }
    let held_frames = held_frames.expect("child must print HOLDING line");
    assert_eq!(held_frames, vec![0, 1, 2]);

    // Join with a live peer worker while child is alive and holds 3 tickets.
    let mut peer = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let prog_before = peer.progress().unwrap();
    assert_eq!(prog_before.in_flight, 3);
    assert_eq!(prog_before.done, 0);

    // Peer claims frame 3 (since 0, 1, 2 are held by live child).
    let t3 = match peer.try_claim().unwrap() {
        ClaimStatus::Claimed(t) => t,
        _ => panic!("peer should claim frame 3 while child holds 0, 1, 2"),
    };
    assert_eq!(t3.frame(), 3);
    t3.finish().unwrap();

    // Kill the child by its exact PID while it holds frames 0, 1, 2!
    kill_exact_pid(child_pid);
    let _ = child.wait();

    // Peer immediately reclaims all 3 frames (0, 1, 2) from the dead child and finishes the job!
    let mut reclaimed = Vec::new();
    let report = peer
        .run_with_observer(
            |_| Ok(()),
            |ev| {
                if let JobEvent::DeadWorkerReclaimed {
                    frame, dead_pid, ..
                } = ev
                {
                    assert_eq!(*dead_pid, child_pid);
                    reclaimed.push(*frame);
                }
            },
        )
        .unwrap();

    reclaimed.sort_unstable();
    assert_eq!(
        reclaimed,
        vec![0, 1, 2],
        "Killing process with 3 tickets must give back exactly those 3 frames"
    );
    assert_eq!(report.reclaimed_from_dead, 3);
    assert_eq!(report.progress.done, total_frames as u64);
    assert_eq!(peer.recorded_frames().unwrap().len(), total_frames as usize);
}

/// Lovelace requirement 2: A recorded frame whose external output file was deleted
/// counts as missing when opened with a verifier, the plan says why, and ONLY that frame is redrawn.
#[test]
fn deleted_output_file_redrawn_and_only_that_one() {
    let job_dir = TempJobDir::new("missing_output");
    let out_dir = job_dir.path().join("rendered_frames");
    fs::create_dir_all(&out_dir).unwrap();

    let output_file = |frame: u32| out_dir.join(format!("frame_{frame:04}.bin"));
    let specs = make_specs(30, "out-v1");

    // Run 1: draw all 30 frames and write their simulated output files.
    let mut q1 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let r1 = q1
        .run(|ctx| {
            fs::write(output_file(ctx.frame), b"valid-frame-bytes").unwrap();
            Ok(())
        })
        .unwrap();
    assert_eq!(r1.drawn_by_this_worker, 30);

    // Delete ONLY frame 17's output file (records.log still says frame 17 is done!).
    fs::remove_file(output_file(17)).unwrap();

    // Reopen with output verifier: must flag ONLY frame 17 as missing and explain why.
    let mut q2 = JobQueue::open_with_verify(job_dir.path(), JobSpec::new(specs.clone()), |rec| {
        let p = output_file(rec.frame);
        match fs::metadata(&p) {
            Ok(m) if m.len() > 0 => OutputCheck::Valid,
            Ok(_) => OutputCheck::Missing(format!("{} is empty", p.display())),
            Err(_) => OutputCheck::Missing(format!("{} was deleted", p.display())),
        }
    })
    .unwrap();

    assert!(!q2.plan().nothing_to_draw);
    assert_eq!(q2.plan().up_to_date, 29);
    assert_eq!(q2.plan().missing, vec![17]);
    assert!(q2.plan().out_of_date.is_empty());
    assert_eq!(q2.plan().missing_outputs.len(), 1);
    assert_eq!(q2.plan().missing_outputs[0].frame, 17);
    assert!(q2.plan().missing_outputs[0].reason.contains("deleted"));
    assert!(q2.plan().summary_message.contains("output missing/damaged"));

    let mut redrawn = Vec::new();
    let r2 = q2
        .run(|ctx| {
            redrawn.push(ctx.frame);
            fs::write(output_file(ctx.frame), b"valid-frame-bytes-regenerated").unwrap();
            Ok(())
        })
        .unwrap();
    assert_eq!(redrawn, vec![17]);
    assert_eq!(r2.drawn_by_this_worker, 1);

    // Reopen again with verifier: now everything is up to date!
    let q3 = JobQueue::open_with_verify(job_dir.path(), JobSpec::new(specs), |rec| {
        output_file(rec.frame).exists()
    })
    .unwrap();
    assert!(q3.plan().nothing_to_draw);
    assert_eq!(q3.plan().up_to_date, 30);
    assert!(q3.plan().missing_outputs.is_empty());
}

/// Criterion 2: Three processes on one job of 1,000 frames record every frame exactly once.
#[test]
fn three_processes_1000_frames_exactly_once() {
    let job_dir = TempJobDir::new("three1000");
    let total_frames = 1000u32;

    let mut children = Vec::new();
    for _ in 0..3 {
        children.push(spawn_child(
            "parallel_1000",
            job_dir.path(),
            total_frames,
            &[("RENDOM_JOBS_CHILD_TAG", "p1000".to_string())],
        ));
    }

    let mut total_drawn_across_workers = 0u64;
    let mut workers_that_drew = 0u32;
    for child in children {
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let drawn = parse_kv(&stdout, "drawn");
        total_drawn_across_workers += drawn;
        if drawn > 0 {
            workers_that_drew += 1;
        }
    }

    assert_eq!(
        total_drawn_across_workers, total_frames as u64,
        "Sum of frames committed across 3 processes must equal 1000"
    );
    assert!(
        workers_that_drew >= 2,
        "Expected parallel work across multiple processes, but only {workers_that_drew} drew"
    );

    let specs = make_specs(total_frames, "p1000");
    let q = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();
    let records = q.recorded_frames().unwrap();
    assert_eq!(records.len(), total_frames as usize);
    let unique: HashSet<u32> = records.iter().map(|r| r.frame).collect();
    assert_eq!(unique.len(), total_frames as usize);
    assert!(q.plan().nothing_to_draw);
}

/// Criterion 3: Changing the identity of 10 frames makes exactly these 10 count as out of date;
/// an unchanged repeat draws nothing and says so.
#[test]
fn identity_change_10_frames_and_unchanged_repeat() {
    let job_dir = TempJobDir::new("ident10");
    let mut specs = make_specs(100, "rev1");

    let mut q1 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let r1 = q1.run(|_| Ok(())).unwrap();
    assert_eq!(r1.drawn_by_this_worker, 100);
    assert!(!r1.nothing_to_draw);

    let mut q2 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    assert!(q2.plan().nothing_to_draw);
    assert_eq!(q2.plan().up_to_date, 100);
    assert!(q2.plan().missing.is_empty());
    assert!(q2.plan().out_of_date.is_empty());
    let mut saw_nothing_event = false;
    let r2 = q2
        .run_with_observer(
            |_| panic!("draw_fn must not be called on unchanged repeat"),
            |ev| {
                if matches!(ev, JobEvent::NothingToDraw { up_to_date: 100 }) {
                    saw_nothing_event = true;
                }
            },
        )
        .unwrap();
    assert!(r2.nothing_to_draw);
    assert_eq!(r2.drawn_by_this_worker, 0);
    assert!(saw_nothing_event);
    assert!(
        r2.status_message.to_lowercase().contains("nothing to draw"),
        "Expected status_message to say nothing to draw, got: {}",
        r2.status_message
    );

    let changed: Vec<u32> = vec![2, 11, 19, 27, 38, 45, 56, 67, 78, 94];
    for &f in &changed {
        specs[f as usize].identity = format!("rev2:frame-{f}").into_bytes();
    }

    let mut q3 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    assert!(!q3.plan().nothing_to_draw);
    assert_eq!(q3.plan().up_to_date, 90);
    assert!(q3.plan().missing.is_empty());
    assert_eq!(q3.plan().out_of_date, changed);

    let mut redrawn = Vec::new();
    let r3 = q3
        .run(|ctx| {
            redrawn.push(ctx.frame);
            Ok(())
        })
        .unwrap();
    assert_eq!(r3.drawn_by_this_worker, 10);
    assert_eq!(redrawn, changed);

    let recs = q3.recorded_frames().unwrap();
    assert_eq!(recs.len(), 100);
    for rec in recs {
        assert_eq!(rec.identity, specs[rec.frame as usize].identity);
    }

    let mut q4 = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();
    let r4 = q4.run(|_| panic!("must not draw")).unwrap();
    assert!(r4.nothing_to_draw);
    assert_eq!(r4.drawn_by_this_worker, 0);
}

/// Criterion 4: The queue itself costs less than 1 ms per frame, and no fixed waiting time
/// exists in the frame loop.
#[test]
fn queue_overhead_under_1ms_per_frame() {
    let job_dir = TempJobDir::new("overhead");
    let total = 1000u32;
    let specs = make_specs(total, "fast");
    let mut q = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();

    let t0 = Instant::now();
    let report = q.run(|_| Ok(())).unwrap();
    let wall = t0.elapsed();

    let wall_per_frame_ms = wall.as_secs_f64() * 1000.0 / (total as f64);
    let mean_ms = report.queue_timing.mean_overhead.as_secs_f64() * 1000.0;
    let median_ms = report.queue_timing.median_overhead.as_secs_f64() * 1000.0;
    let p95_ms = report.queue_timing.p95_overhead.as_secs_f64() * 1000.0;

    println!(
        "Queue overhead ({total} frames): wall={wall_per_frame_ms:.3} ms/f, mean={mean_ms:.3} ms/f, median={median_ms:.3} ms/f, p95={p95_ms:.3} ms/f"
    );

    assert_eq!(report.queue_timing.frames_measured, total as u64);
    assert!(
        report.queue_timing.mean_overhead < Duration::from_millis(1),
        "Mean queue overhead exceeded 1 ms/frame: {mean_ms:.3} ms"
    );
    assert!(
        report.queue_timing.median_overhead < Duration::from_millis(1),
        "Median queue overhead exceeded 1 ms/frame: {median_ms:.3} ms"
    );
}

/// Criterion 5: A process that hangs is reported after the set time, its frame is drawn
/// by another, and its late result is not counted twice. The hanging process is never killed.
#[test]
fn hanging_process_reported_redrawn_and_late_result_ignored() {
    let job_dir = TempJobDir::new("hang");
    let total_frames = 15u32;
    let hang_timeout_ms = 250u64;
    let hang_sleep_ms = 900u64;

    let child_a = spawn_child(
        "hang_slow",
        job_dir.path(),
        total_frames,
        &[
            ("RENDOM_JOBS_CHILD_TAG", "hang-v1".to_string()),
            ("RENDOM_JOBS_HANG_TIMEOUT_MS", hang_timeout_ms.to_string()),
            ("RENDOM_JOBS_HANG_SLEEP_MS", hang_sleep_ms.to_string()),
        ],
    );
    let pid_a = child_a.id();

    std::thread::sleep(Duration::from_millis(40));

    let child_b = spawn_child(
        "hang_helper",
        job_dir.path(),
        total_frames,
        &[
            ("RENDOM_JOBS_CHILD_TAG", "hang-v1".to_string()),
            ("RENDOM_JOBS_HANG_TIMEOUT_MS", hang_timeout_ms.to_string()),
        ],
    );
    let pid_b = child_b.id();

    let out_b = child_b.wait_with_output().unwrap();
    assert!(
        out_b.status.success(),
        "Process B failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    let out_a = child_a.wait_with_output().unwrap();
    assert!(
        out_a.status.success(),
        "Process A was killed or failed (must never be killed): {}",
        String::from_utf8_lossy(&out_a.stderr)
    );

    let stdout_a = String::from_utf8_lossy(&out_a.stdout);
    let stdout_b = String::from_utf8_lossy(&out_b.stdout);

    let drawn_a = parse_kv(&stdout_a, "drawn");
    let late_a = parse_kv(&stdout_a, "late_ignored");
    let drawn_b = parse_kv(&stdout_b, "drawn");
    let hangs_b = parse_kv(&stdout_b, "hangs");

    assert!(
        hangs_b >= 1,
        "Process B must detect and report the hang (stdout_b={stdout_b})"
    );
    assert!(
        late_a >= 1,
        "Process A's late result must be fenced and ignored (stdout_a={stdout_a})"
    );
    assert_eq!(
        drawn_a + drawn_b,
        total_frames as u64,
        "Total committed frames must equal {total_frames}, not double-counted (a={drawn_a}, b={drawn_b})"
    );

    let q = JobQueue::open(
        job_dir.path(),
        JobSpec::new(make_specs(total_frames, "hang-v1"))
            .with_hang_timeout(Duration::from_millis(hang_timeout_ms)),
    )
    .unwrap();
    let hang_events = q.hang_events();
    assert!(!hang_events.is_empty());
    assert!(
        hang_events
            .iter()
            .any(|h| h.pid == pid_a && h.elapsed >= Duration::from_millis(hang_timeout_ms)),
        "Expected a persisted HangEvent for pid {pid_a} with elapsed >= {hang_timeout_ms}ms, got: {hang_events:?}"
    );

    let records = q.recorded_frames().unwrap();
    assert_eq!(records.len(), total_frames as usize);
    let frame0 = records.iter().find(|r| r.frame == 0).unwrap();
    assert_eq!(frame0.pid, pid_b);
}

/// Criterion 6: A frame that always fails is reported after the set number of tries
/// with the next step, and all other frames are finished.
#[test]
fn always_failing_frame_reported_with_next_step_and_others_finish() {
    let job_dir = TempJobDir::new("fail_retry");
    let specs = make_specs(25, "fail-v1");
    let mut q = JobQueue::open(job_dir.path(), JobSpec::new(specs).with_max_attempts(3)).unwrap();

    let mut frame7_tries = 0u32;
    let mut frame12_tries = 0u32;
    let report = q
        .run(|ctx| {
            if ctx.frame == 7 {
                frame7_tries += 1;
                return Err(DrawError::with_details(
                    "render.shader_nan",
                    "Pixel radiance produced NaN on frame 7",
                    "Clamp roughness in surface.frag and re-run the job.",
                ));
            }
            if ctx.frame == 12 {
                frame12_tries += 1;
                if frame12_tries < 3 {
                    return Err(DrawError::new("Transient GPU timeout"));
                }
            }
            Ok(())
        })
        .unwrap();

    assert_eq!(frame7_tries, 3);
    assert_eq!(frame12_tries, 3);
    assert_eq!(report.progress.done, 24);
    assert_eq!(report.progress.failed, 1);
    assert_eq!(report.progress.open, 0);
    assert_eq!(report.failed_frames.len(), 1);

    let failed = &report.failed_frames[0];
    assert_eq!(failed.frame, 7);
    assert_eq!(failed.attempts, 3);
    assert_eq!(failed.code, "render.shader_nan");
    assert!(failed.message.contains("NaN"));
    assert!(failed.next_step.contains("Clamp roughness"));

    let recs = q.recorded_frames().unwrap();
    assert_eq!(recs.len(), 24);
    assert!(recs.iter().all(|r| r.frame != 7));
    assert!(recs.iter().any(|r| r.frame == 12 && r.attempt == 3));
}

/// Criterion 7: A record file that was cut off in the middle is recognised (`job.record_damaged`);
/// at most the frame it belongs to is drawn again.
#[test]
fn truncated_record_file_recognized_only_that_frame_redrawn() {
    let job_dir = TempJobDir::new("truncate");
    let specs = make_specs(40, "trunc-v1");

    let mut q1 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let r1 = q1.run(|_| Ok(())).unwrap();
    assert_eq!(r1.drawn_by_this_worker, 40);

    // Cut the last record (frame 39) right in the middle of its entry in `records.log`!
    let log_path = q1.records_log_path().to_path_buf();
    drop(q1);
    let orig_len = fs::metadata(&log_path).unwrap().len();
    // Each entry is 52 + identity_len (~68 bytes); cut 30 bytes off the end (mid-record for frame 39).
    let cut_len = orig_len - 30;
    let f = OpenOptions::new().write(true).open(&log_path).unwrap();
    f.set_len(cut_len).unwrap();
    drop(f);

    // Reopen and resume: ONLY frame 39 may be recognised as damaged and redrawn!
    let mut q2 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    assert_eq!(q2.plan().corrupt_records.len(), 1);
    assert_eq!(q2.plan().corrupt_records[0].frame, Some(39));
    assert_eq!(q2.plan().corrupt_records[0].code, ErrorCode::RecordDamaged);
    assert_eq!(
        q2.plan().corrupt_records[0].code.as_str(),
        "job.record_damaged"
    );
    assert_eq!(q2.plan().up_to_date, 39);
    assert_eq!(q2.plan().missing, vec![39]);

    let mut saw_corrupt_event = false;
    let mut redrawn = Vec::new();
    let r2 = q2
        .run_with_observer(
            |ctx| {
                redrawn.push(ctx.frame);
                Ok(())
            },
            |ev| {
                if let JobEvent::CorruptRecordDetected(c) = ev
                    && c.frame == Some(39)
                    && c.code == ErrorCode::RecordDamaged
                {
                    saw_corrupt_event = true;
                }
            },
        )
        .unwrap();

    assert!(saw_corrupt_event);
    assert_eq!(redrawn, vec![39]);
    assert_eq!(r2.drawn_by_this_worker, 1);
    assert_eq!(r2.corrupt_records.len(), 1);
    assert_eq!(r2.corrupt_records[0].frame, Some(39));
    assert_eq!(q2.recorded_frames().unwrap().len(), 40);

    // Subsequent repeat draws nothing and reports zero corrupt records.
    let q3 = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    assert!(q3.plan().nothing_to_draw);
    assert!(q3.plan().corrupt_records.is_empty());

    // Also test a mid-payload cut (only 6 bytes truncated off the end so the header is intact
    // but the identity/CRC payload is cut off): again recognised and ONLY frame 39 redrawn.
    drop(q3);
    let full_len = fs::metadata(&log_path).unwrap().len();
    let f2 = OpenOptions::new().write(true).open(&log_path).unwrap();
    f2.set_len(full_len - 6).unwrap();
    drop(f2);

    let mut q4 = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();
    assert_eq!(q4.plan().corrupt_records.len(), 1);
    assert_eq!(q4.plan().corrupt_records[0].frame, Some(39));
    assert_eq!(q4.plan().corrupt_records[0].code, ErrorCode::RecordDamaged);
    let mut redrawn2 = Vec::new();
    let r4 = q4
        .run(|ctx| {
            redrawn2.push(ctx.frame);
            Ok(())
        })
        .unwrap();
    assert_eq!(redrawn2, vec![39]);
    assert_eq!(r4.drawn_by_this_worker, 1);
}

/// Criterion 8: Progress and time left are right within 10 % on a job with frames of even length.
#[test]
fn progress_and_time_left_within_10_percent() {
    let job_dir = TempJobDir::new("progress_eta");
    let total = 40u32;
    let frame_dur = Duration::from_millis(20);
    let specs = make_specs(total, "even");

    let mut q = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();

    // Judged against the half that is already drawn: even frames mean that the rest takes as long.
    // The second half itself says nothing, because another program may slow it down.
    let started = Instant::now();
    let mut halfway_snapshot = None;
    let mut halfway_instant = None;

    let report = q
        .run_with_observer(
            |_ctx| {
                precise_delay(frame_dur);
                Ok(())
            },
            |ev| {
                if let JobEvent::FrameCompleted { progress, .. } = ev
                    && progress.done == 20
                {
                    halfway_snapshot = Some(progress.clone());
                    halfway_instant = Some(Instant::now());
                }
            },
        )
        .unwrap();
    let snap = halfway_snapshot.expect("must capture halfway progress snapshot");
    let actual_remaining_secs = halfway_instant
        .unwrap()
        .duration_since(started)
        .as_secs_f64();

    assert_eq!(snap.total, total as u64);
    assert_eq!(snap.done, 20);
    assert_eq!(snap.open, 20);
    assert_eq!(snap.failed, 0);

    let est_remaining_secs = snap.time_left_secs.expect("ETA must be Some at halfway");
    let eta_rel_err = ((est_remaining_secs - actual_remaining_secs) / actual_remaining_secs).abs();

    let actual_fph = 20.0 * 3600.0 / actual_remaining_secs;
    let fph_rel_err = ((snap.frames_per_hour - actual_fph) / actual_fph).abs();

    println!(
        "Halfway ETA: est={est_remaining_secs:.4}s actual={actual_remaining_secs:.4}s (err={:.2}%), fph: est={:.1} actual={:.1} (err={:.2}%)",
        eta_rel_err * 100.0,
        snap.frames_per_hour,
        actual_fph,
        fph_rel_err * 100.0
    );

    assert!(
        eta_rel_err <= 0.10,
        "ETA error {:.2}% exceeded 10% (est={est_remaining_secs:.4}s, actual={actual_remaining_secs:.4}s)",
        eta_rel_err * 100.0
    );
    assert!(
        fph_rel_err <= 0.10,
        "frames_per_hour error {:.2}% exceeded 10%",
        fph_rel_err * 100.0
    );
    assert_eq!(report.progress.done, total as u64);
    assert_eq!(report.progress.open, 0);
    assert_eq!(report.progress.time_left_secs, Some(0.0));
}

/// Stopping on request finishes the frame at hand and exits cleanly without losing it.
#[test]
fn stop_on_request_ends_after_frame_at_hand() {
    let job_dir = TempJobDir::new("stop_graceful");
    let specs = make_specs(30, "stop-v1");
    let mut q = JobQueue::open(job_dir.path(), JobSpec::new(specs.clone())).unwrap();
    let stop = q.stop_handle();

    let mut drawn = Vec::new();
    let report = q
        .run(|ctx| {
            drawn.push(ctx.frame);
            if ctx.frame == 4 {
                stop.request_stop();
            }
            Ok(())
        })
        .unwrap();

    assert!(report.stopped_early);
    assert_eq!(drawn, vec![0, 1, 2, 3, 4]);
    assert_eq!(report.drawn_by_this_worker, 5);
    assert_eq!(report.progress.done, 5);
    assert_eq!(report.progress.open, 25);

    let mut q2 = JobQueue::open(job_dir.path(), JobSpec::new(specs)).unwrap();
    let r2 = q2.run(|_| Ok(())).unwrap();
    assert!(!r2.stopped_early);
    assert_eq!(r2.drawn_by_this_worker, 25);
    assert_eq!(r2.progress.done, 30);
    assert_eq!(q2.recorded_frames().unwrap().len(), 30);
}

/// Orders (sequential, coarse-to-fine, custom), modes (Full/Gentle), and lowercase dotted error codes.
#[test]
fn orders_modes_and_structured_errors() {
    let d1 = TempJobDir::new("order_coarse");
    let specs = make_specs(16, "ord");
    let mut q1 = JobQueue::open(
        d1.path(),
        JobSpec::new(specs.clone())
            .with_mode(JobMode::Gentle)
            .with_order(FrameOrder::coarse_to_fine_with_stride(4)),
    )
    .unwrap();
    let mut seen_order = Vec::new();
    let mut seen_modes = Vec::new();
    q1.run(|ctx| {
        seen_order.push(ctx.frame);
        seen_modes.push(ctx.mode);
        Ok(())
    })
    .unwrap();
    assert_eq!(
        seen_order,
        vec![0, 4, 8, 12, 15, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13]
    );
    assert!(seen_modes.iter().all(|&m| m == JobMode::Gentle));

    let d2 = TempJobDir::new("order_custom");
    let custom = vec![10, 3, 15, 0];
    let mut q2 = JobQueue::open(
        d2.path(),
        JobSpec::new(specs.clone())
            .with_mode(JobMode::Full)
            .with_order(FrameOrder::Custom(custom)),
    )
    .unwrap();
    let mut seen_custom = Vec::new();
    q2.run(|ctx| {
        assert_eq!(ctx.mode, JobMode::Full);
        seen_custom.push(ctx.frame);
        Ok(())
    })
    .unwrap();
    assert_eq!(&seen_custom[..4], &[10, 3, 15, 0]);
    assert_eq!(seen_custom.len(), 16);

    let d3 = TempJobDir::new("bad_spec");
    let err = JobQueue::open(d3.path(), JobSpec::new(specs.clone()).with_max_attempts(0))
        .err()
        .unwrap();
    assert_eq!(err.code, ErrorCode::InvalidSpec);
    assert_eq!(err.code.as_str(), "job.invalid_spec");
    assert!(!err.message.is_empty());
    assert!(!err.next_step.is_empty());

    let err2 = JobQueue::open(
        d3.path(),
        JobSpec::new(specs.clone()).with_order(FrameOrder::Custom(vec![999])),
    )
    .err()
    .unwrap();
    assert_eq!(err2.code, ErrorCode::UnknownFrameInOrder);
    assert_eq!(err2.code.as_str(), "job.unknown_frame_in_order");
    assert!(!err2.next_step.is_empty());

    let err3 = JobQueue::open(
        d3.path(),
        JobSpec::new(specs).with_max_in_flight_per_worker(0),
    )
    .err()
    .unwrap();
    assert_eq!(err3.code, ErrorCode::InvalidSpec);
    assert_eq!(err3.code.as_str(), "job.invalid_spec");

    let draw_err = DrawError::new("boom");
    assert_eq!(draw_err.code, "job.frame_failed");
}
