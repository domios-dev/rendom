//! One group of tests for each finding of the review of 24 December 2026: 1, 10, 11 and 12.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use rendom_jobs::{
    ClaimStatus, DrawError, FrameSpec, FrameTicket, JobQueue, JobSpec, TicketFail, TicketFinish,
};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("rendom-jobs-review-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn spec(frames: u32) -> JobSpec {
    JobSpec::new(
        (0..frames)
            .map(|f| FrameSpec::new(f, f.to_le_bytes().to_vec()))
            .collect(),
    )
}

fn open(dir: &Dir, spec: JobSpec) -> JobQueue {
    JobQueue::open(&dir.0, spec).unwrap()
}

fn claim(queue: &JobQueue) -> FrameTicket {
    match queue.try_claim().unwrap() {
        ClaimStatus::Claimed(ticket) => ticket,
        _ => panic!("no frame"),
    }
}

fn finish(ticket: FrameTicket) {
    let done = ticket.finish().unwrap();
    assert!(matches!(done, TicketFinish::Committed { .. }), "{done:?}");
}

// Finding 1: a living worker is taken for dead.

#[test]
fn a_worker_between_two_tickets_is_not_dead() {
    let dir = Dir::new("alive");
    let (a, b) = (open(&dir, spec(10)), open(&dir, spec(10)));
    let a0 = claim(&a);
    let b1 = claim(&b); // b has looked at a
    finish(a0);
    let a2 = claim(&a);
    finish(b1);
    let b3 = claim(&b);
    assert_ne!(a2.frame(), b3.frame());
    finish(a2);
    finish(b3);
}

#[test]
fn a_worker_stays_alive_when_another_opens_the_job_between_its_tickets() {
    let dir = Dir::new("opened");
    let a = open(&dir, spec(10));
    finish(claim(&a));
    let b = open(&dir, spec(10)); // cleans up the files of workers without a ticket
    let a1 = claim(&a);
    let b2 = claim(&b);
    assert_ne!(a1.frame(), b2.frame());
    // A third one must see the job as running, or it would rebuild the state.
    let c = open(&dir, spec(10));
    assert_ne!(claim(&c).frame(), a1.frame());
    finish(a1);
    finish(b2);
}

/// One of the two processes. Does nothing in a normal test run.
#[test]
fn child() {
    let Ok(dir) = std::env::var("RENDOM_REVIEW_DIR") else {
        return;
    };
    let draw: u64 = std::env::var("RENDOM_REVIEW_DRAW_US")
        .unwrap()
        .parse()
        .unwrap();
    let queue = JobQueue::open(Path::new(&dir), spec(400)).unwrap();
    let mut late = 0;
    let mut drawn = Vec::new();
    loop {
        match queue.claim().unwrap() {
            ClaimStatus::Claimed(ticket) => {
                drawn.push(ticket.frame().to_string());
                std::thread::sleep(Duration::from_micros(draw));
                if ticket.finish().unwrap() == TicketFinish::LateIgnored {
                    late += 1;
                }
            }
            ClaimStatus::Finished => break,
            _ => panic!("neither a frame nor finished"),
        }
    }
    fs::write(
        Path::new(&dir).join(format!("child-{draw}.txt")),
        format!("{late}\n{}", drawn.join(" ")),
    )
    .unwrap();
}

#[test]
fn two_processes_with_one_ticket_each_draw_each_frame_once() {
    let one_run = |run: u32| {
        let dir = Dir::new(&format!("two-{run}"));
        let mut watcher = open(&dir, spec(400));
        let draws = [1000, 1700];
        let children = draws.map(|draw: u32| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "child"])
                .env("RENDOM_REVIEW_DIR", &dir.0)
                .env("RENDOM_REVIEW_DRAW_US", draw.to_string())
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        });
        for mut child in children {
            assert!(child.wait().unwrap().success());
        }
        let mut drawn: Vec<u32> = Vec::new();
        for draw in draws {
            let text = fs::read_to_string(dir.0.join(format!("child-{draw}.txt"))).unwrap();
            let (late, frames) = text.split_once('\n').unwrap();
            assert_eq!(late, "0", "run {run}: results thrown away");
            let frames: Vec<u32> = frames
                .split_whitespace()
                .map(|f| f.parse().unwrap())
                .collect();
            assert!(!frames.is_empty(), "run {run}: only one process worked");
            drawn.extend(frames);
        }
        drawn.sort_unstable();
        assert_eq!(drawn, (0..400).collect::<Vec<_>>(), "run {run}");
        let report = watcher.run(|_| panic!("a frame was left out")).unwrap();
        assert_eq!(report.reclaimed_from_dead, 0, "run {run}: taken for dead");
        assert_eq!(report.progress.done, 400);
    };
    // Four at a time; all of them mostly sleep.
    std::thread::scope(|s| {
        for lane in 0..4 {
            let one_run = &one_run;
            s.spawn(move || (0..5).for_each(|i| one_run(lane * 5 + i)));
        }
    });
}

// Finding 10: one damaged record costs all records after it.

/// Finishes `count` frames and returns the log.
fn draw(queue: &JobQueue, count: u32) -> Vec<u8> {
    (0..count).for_each(|_| finish(claim(queue)));
    fs::read(queue.records_log_path()).unwrap()
}

#[test]
fn half_a_record_in_the_middle_costs_nothing_else() {
    let dir = Dir::new("half");
    {
        let queue = open(&dir, spec(100));
        let mut log = draw(&queue, 10);
        log.extend_from_within(..40);
        fs::write(queue.records_log_path(), log).unwrap();
        draw(&queue, 90);
    }
    let queue = open(&dir, spec(100));
    assert_eq!(queue.plan().up_to_date, 100);
    assert_eq!(queue.plan().corrupt_records.len(), 1);
}

#[test]
fn a_damaged_record_in_the_middle_is_the_only_one_drawn_again() {
    // Each record is 56 bytes: magic at 0, version at 4, frame at 8, length at 44, identity
    // at 48, checksum at 52.
    for byte in [0, 4, 8, 20, 44, 47, 48, 55] {
        let dir = Dir::new(&format!("byte-{byte}"));
        let mut log = {
            let queue = open(&dir, spec(30));
            draw(&queue, 30)
        };
        assert_eq!(log.len(), 30 * 56);
        log[12 * 56 + byte] ^= 0x15;
        fs::write(dir.0.join("records.log"), &log).unwrap();

        let mut queue = open(&dir, spec(30));
        assert_eq!(queue.plan().missing, [12], "byte {byte}");
        assert_eq!(queue.plan().corrupt_records.len(), 1, "byte {byte}");
        let mut drawn = Vec::new();
        queue
            .run(|frame| {
                drawn.push(frame.frame);
                Ok(())
            })
            .unwrap();
        assert_eq!(drawn, [12], "byte {byte}");
        drop(queue);
        assert!(open(&dir, spec(30)).plan().nothing_to_draw);
    }
}

#[test]
fn a_record_cut_off_at_the_end_is_cut_from_the_file() {
    let dir = Dir::new("tail");
    let log = {
        let queue = open(&dir, spec(30));
        draw(&queue, 30)
    };
    for cut in 1..56 {
        let path = dir.0.join("records.log");
        fs::write(&path, &log[..log.len() - cut]).unwrap();
        let queue = open(&dir, spec(30));
        assert_eq!(queue.plan().missing, [29], "{cut} bytes cut off");
        assert_eq!(fs::metadata(&path).unwrap().len(), 29 * 56);
    }
}

// Finding 11: frames that take longer than the limit are never finished.

#[test]
fn frames_longer_than_the_limit_are_drawn_at_most_twice() {
    // The second time is longer than twice the limit, with a worker left to take it again.
    for (name, ms) in [("slow", 250), ("slower", 700)] {
        let dir = Dir::new(name);
        let start = Instant::now();
        let draws = Mutex::new([0u32; 4]);
        std::thread::scope(|s| {
            let mut stops = Vec::new();
            let mut workers = Vec::new();
            for _ in 0..3 {
                let mut queue = open(&dir, spec(4).with_hang_timeout(Duration::from_millis(150)));
                stops.push(queue.stop_handle());
                let draws = &draws;
                workers.push(s.spawn(move || {
                    let report = queue.run(|frame| {
                        draws.lock().unwrap()[frame.frame as usize] += 1;
                        std::thread::sleep(Duration::from_millis(ms));
                        Ok(())
                    });
                    report.unwrap()
                }));
            }
            while !workers.iter().all(|w| w.is_finished()) {
                if start.elapsed() > Duration::from_secs(8) {
                    stops.iter().for_each(|stop| stop.request_stop());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            for worker in workers {
                let report = worker.join().unwrap();
                assert!(!report.stopped_early, "{name}: the job did not end");
                assert_eq!(report.progress.done, 4);
            }
        });
        let draws = draws.into_inner().unwrap();
        assert!(draws.iter().all(|n| (1..=2).contains(n)), "{draws:?}");
        assert_eq!(open(&dir, spec(4)).recorded_frames().unwrap().len(), 4);
    }
}

#[test]
fn the_first_result_counts_and_the_second_is_ignored() {
    let dir = Dir::new("first");
    let spec = || spec(1).with_hang_timeout(Duration::from_millis(50));
    let (a, b) = (open(&dir, spec()), open(&dir, spec()));
    let slow = claim(&a);
    std::thread::sleep(Duration::from_millis(60));
    let second = claim(&b);
    finish(slow);
    assert_eq!(second.finish().unwrap(), TicketFinish::LateIgnored);
    let progress = a.progress().unwrap();
    assert_eq!((progress.done, progress.in_flight), (1, 0));
    assert_eq!(fs::metadata(a.records_log_path()).unwrap().len(), 56);
}

#[test]
fn a_late_result_repairs_a_frame_that_failed_meanwhile() {
    let dir = Dir::new("failed");
    let spec = || {
        spec(1)
            .with_hang_timeout(Duration::from_millis(50))
            .with_max_attempts(1)
    };
    let (a, b) = (open(&dir, spec()), open(&dir, spec()));
    let slow = claim(&a);
    std::thread::sleep(Duration::from_millis(60));
    let failed = claim(&b).fail(DrawError::new("no")).unwrap();
    assert!(matches!(failed, TicketFail::PermanentlyFailed(_)));
    assert_eq!(b.failed_frames().unwrap().len(), 1);
    finish(slow);
    let progress = a.progress().unwrap();
    assert_eq!((progress.done, progress.failed), (1, 0));
    assert!(a.failed_frames().unwrap().is_empty());
}

// Finding 12: a crash during a claim lets the others stop with a frame missing.
// `src/crash_tests.rs` stops real processes at each write; this is the state of the review.

#[test]
fn a_claimed_slot_the_header_does_not_know_is_not_left_out() {
    let dir = Dir::new("torn");
    let mut survivor = open(&dir, spec(5));
    let state = dir.0.join("queue.state");
    let header = fs::read(&state).unwrap()[..160].to_vec();
    let died = open(&dir, spec(5));
    let ticket = claim(&died);
    let mut bytes = fs::read(&state).unwrap();
    bytes[..160].copy_from_slice(&header);
    fs::write(&state, bytes).unwrap();
    // The locks of a dead process are free: here the file goes with them.
    let lock = dir.0.join(format!("workers/w{}.lock", died.worker_id()));
    fs::remove_file(lock).unwrap();

    let report = survivor.run(|_| Ok(())).unwrap();
    assert_eq!(
        report.status_message,
        "Finished 5/5 frames (this worker drew 5)."
    );
    assert_eq!(ticket.finish().unwrap(), TicketFinish::LateIgnored);
}

#[test]
fn two_living_stuck_workers_do_not_hold_a_third_for_ever() {
    let dir = Dir::new("stuck");
    let limit = Duration::from_millis(100);
    let spec = || spec(3).with_hang_timeout(limit);
    let (a, b, mut c) = (open(&dir, spec()), open(&dir, spec()), open(&dir, spec()));
    let first = claim(&a);
    std::thread::sleep(limit + limit / 5);
    let second = claim(&b);
    assert_eq!((first.frame(), second.frame()), (0, 0));

    let (stop, workers) = (c.stop_handle(), [a.worker_id(), b.worker_id()]);
    let start = Instant::now();
    let report = std::thread::scope(|s| {
        let third = s.spawn(|| c.run(|_| Ok(())).unwrap());
        while !third.is_finished() {
            if start.elapsed() > 30 * limit {
                stop.request_stop();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        third.join().unwrap()
    });
    assert!(!report.stopped_early, "the third worker waits without end");
    assert_eq!((report.progress.done, report.progress.failed), (2, 1));
    let [failed] = &report.failed_frames[..] else {
        panic!("{:?}", report.failed_frames);
    };
    assert_eq!((failed.frame, &failed.code[..]), (0, "job.frame_stuck"));
    for worker in workers {
        let name = format!("worker {worker} (process {})", std::process::id());
        assert!(failed.message.contains(&name), "{name}: {}", failed.message);
    }

    // The two were only very slow after all: the first result counts, the frame is not lost.
    finish(first);
    assert_eq!(second.finish().unwrap(), TicketFinish::LateIgnored);
    let progress = c.progress().unwrap();
    assert_eq!((progress.done, progress.failed), (3, 0));
}
