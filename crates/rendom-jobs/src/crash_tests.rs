//! Stops a process at each write inside claim, finish and fail, and lets a worker that was
//! already running finish the job.

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::state::{count_slots, open_state_rw, read_raw_state};
use crate::{
    ClaimStatus, DrawError, FrameSpec, FrameTicket, JobQueue, JobSpec, OutputCheck, TicketFinish,
};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Stop {
    /// The process ends before the write.
    Before,
    /// The process ends with half of the bytes written.
    Half,
    /// The write fails with half of the bytes written, as on a full disk.
    Fail,
}

const STOPPED: i32 = 77;
const FRAMES: u32 = 6;

thread_local! {
    /// Writes left until the stop, and its kind.
    static PLAN: Cell<Option<(usize, Stop)>> = const { Cell::new(None) };
}

pub(crate) fn before_write(file: &mut File, buf: &[u8]) -> io::Result<()> {
    let Some((left, stop)) = PLAN.get() else {
        return Ok(());
    };
    if left > 0 {
        PLAN.set(Some((left - 1, stop)));
        return Ok(());
    }
    PLAN.set(None);
    if stop != Stop::Before {
        file.write_all(&buf[..buf.len() / 2])?;
    }
    match stop {
        Stop::Fail => Err(io::Error::from(io::ErrorKind::StorageFull)),
        // The OS lets go of the locks, and no destructor of the queue runs, as after a kill.
        Stop::Before | Stop::Half => std::process::exit(STOPPED),
    }
}

pub(crate) fn before_rename() -> io::Result<()> {
    match PLAN.get() {
        Some((0, _)) => std::process::exit(STOPPED),
        Some((left, stop)) => PLAN.set(Some((left - 1, stop))),
        None => {}
    }
    Ok(())
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rendom-jobs-{name}-{}", std::process::id()));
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

fn spec(what: &str) -> JobSpec {
    let frames = (0..FRAMES).map(|f| FrameSpec::new(f, vec![f as u8; 32]));
    let spec = JobSpec::new(frames.collect());
    match what {
        "late" => spec.with_hang_timeout(Duration::from_millis(40)),
        "fail" => spec.with_max_attempts(1),
        _ => spec,
    }
}

fn claim(queue: &JobQueue) -> FrameTicket {
    match queue.try_claim().unwrap() {
        ClaimStatus::Claimed(ticket) => ticket,
        _ => panic!("no frame"),
    }
}

/// The process that is stopped. Does nothing in a normal test run.
#[test]
fn child() {
    let Ok(dir) = std::env::var("RENDOM_CRASH_DIR") else {
        return;
    };
    let what = std::env::var("RENDOM_CRASH_WHAT").unwrap();
    let at: usize = std::env::var("RENDOM_CRASH_AT").unwrap().parse().unwrap();
    let stop = match std::env::var("RENDOM_CRASH_STOP").unwrap().as_str() {
        "Half" => Stop::Half,
        _ => Stop::Before,
    };
    let queue = JobQueue::open(&dir, spec(&what)).unwrap();
    let arm = || PLAN.set(Some((at, stop)));
    match what.as_str() {
        "finish" => {
            arm();
            claim(&queue).finish().unwrap();
        }
        "fail" | "retry" => {
            arm();
            claim(&queue).fail(DrawError::new("no")).unwrap();
        }
        "late" => {
            let other = JobQueue::open(&dir, spec(&what)).unwrap();
            let slow = claim(&queue);
            std::thread::sleep(Duration::from_millis(60));
            arm();
            let second = claim(&other);
            assert_eq!(second.frame(), slow.frame());
            assert!(matches!(
                slow.finish().unwrap(),
                TicketFinish::Committed { .. }
            ));
            assert_eq!(second.finish().unwrap(), TicketFinish::LateIgnored);
        }
        _ => unreachable!(),
    }
    PLAN.set(None);
}

/// Runs the child; true if it was stopped, false if it had no write number `at` any more.
fn run_child(dir: &Path, what: &str, at: usize, stop: Stop) -> bool {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "crash_tests::child", "--nocapture"])
        .env("RENDOM_CRASH_DIR", dir)
        .env("RENDOM_CRASH_WHAT", what)
        .env("RENDOM_CRASH_AT", at.to_string())
        .env("RENDOM_CRASH_STOP", format!("{stop:?}"))
        .output()
        .unwrap();
    match out.status.code() {
        Some(0) => false,
        Some(STOPPED) => true,
        code => panic!("child ended with {code:?}: {out:?}"),
    }
}

/// Draws what is left and returns how often each frame was drawn.
fn finish_job(queue: &JobQueue) -> HashMap<u32, u32> {
    let mut draws = HashMap::new();
    loop {
        match queue.claim().unwrap() {
            ClaimStatus::Claimed(ticket) => {
                *draws.entry(ticket.frame()).or_default() += 1;
                let done = ticket.finish().unwrap();
                assert!(matches!(done, TicketFinish::Committed { .. }));
            }
            ClaimStatus::Finished => return draws,
            _ => panic!("neither a frame nor finished"),
        }
    }
}

/// `busy`: the other worker has a frame in hand meanwhile, so that the general path is taken.
fn stop_at_each_write(what: &str, busy: bool, expected_writes: usize) {
    for stop in [Stop::Before, Stop::Half] {
        let mut at = 0;
        loop {
            let case = format!("{what}, busy {busy}, {stop:?} write {at}");
            let dir = Dir::new(&format!("crash-{what}-{busy}-{stop:?}-{at}"));
            let survivor = JobQueue::open(&dir.0, spec(what)).unwrap();
            let in_hand = busy.then(|| claim(&survivor));

            let stopped = run_child(&dir.0, what, at, stop);
            let recorded = survivor.recorded_frames().unwrap();

            if let Some(ticket) = in_hand {
                ticket.finish().unwrap();
            }
            let draws = finish_job(&survivor);
            for (frame, n) in &draws {
                assert_eq!(*n, 1, "{case}: frame {frame}");
            }
            for record in &recorded {
                assert!(
                    !draws.contains_key(&record.frame),
                    "{case}: frame {} was finished and drawn again",
                    record.frame
                );
            }

            let progress = survivor.progress().unwrap();
            let failed = survivor.failed_frames().unwrap();
            assert_eq!(progress.done + progress.failed, FRAMES as u64, "{case}");
            assert_eq!(progress.failed, failed.len() as u64, "{case}");
            assert!(failed.is_empty() || what == "fail", "{case}");
            assert_eq!(
                survivor.recorded_frames().unwrap().len() as u64,
                progress.done,
                "{case}"
            );
            // The header agrees with the slots again.
            let mut state = open_state_rw(&dir.0.join("queue.state")).unwrap();
            let (header, bytes) = read_raw_state(&mut state).unwrap().unwrap();
            assert_eq!(
                (
                    header.done_count,
                    header.failed_count,
                    header.in_flight_count
                ),
                count_slots(&bytes),
                "{case}"
            );

            if !stopped {
                assert_eq!(at, expected_writes, "writes in {what}, busy {busy}");
                break;
            }
            at += 1;
        }
    }
}

// claim: slot, header. finish: record, slot, header.
#[test]
fn stopped_in_claim_and_finish() {
    stop_at_each_write("finish", false, 5);
}

#[test]
fn stopped_in_claim_and_finish_beside_a_busy_worker() {
    stop_at_each_write("finish", true, 5);
}

// fail for good: report, its rename, slot, header.
#[test]
fn stopped_in_the_last_failed_attempt() {
    stop_at_each_write("fail", false, 6);
}

#[test]
fn stopped_in_the_last_failed_attempt_beside_a_busy_worker() {
    stop_at_each_write("fail", true, 6);
}

#[test]
fn stopped_in_a_failed_attempt_that_is_tried_again() {
    stop_at_each_write("retry", false, 4);
    stop_at_each_write("retry", true, 4);
}

// taking over a hung frame: event, slot, header. Late finish: slot, record, slot, header.
// Result of the second worker: header, event.
#[test]
fn stopped_in_taking_over_and_in_a_late_finish() {
    stop_at_each_write("late", false, 9);
}

#[test]
fn an_old_record_does_not_stand_for_a_missing_output() {
    let dir = Dir::new("old-record");
    finish_job(&JobQueue::open(&dir.0, spec("finish")).unwrap());

    let queue = JobQueue::open_with_verify(&dir.0, spec("finish"), |record| {
        if record.frame < 2 {
            OutputCheck::Missing("deleted".into())
        } else {
            OutputCheck::Valid
        }
    })
    .unwrap();
    let first = claim(&queue);
    // Stopped in finish, before the new record of frame 1.
    assert!(run_child(&dir.0, "finish", 2, Stop::Before));
    first.finish().unwrap();
    assert_eq!(finish_job(&queue), HashMap::from([(1, 1)]));
}

#[test]
fn a_full_disk_costs_one_drawing_and_no_other_record() {
    let dir = Dir::new("full-disk");
    let queue = JobQueue::open(&dir.0, spec("finish")).unwrap();
    claim(&queue).finish().unwrap();
    let whole = fs::metadata(queue.records_log_path()).unwrap().len();

    let ticket = claim(&queue);
    let frame = ticket.frame();
    PLAN.set(Some((0, Stop::Fail)));
    assert!(ticket.finish().is_err());
    assert_eq!(
        fs::metadata(queue.records_log_path()).unwrap().len(),
        whole,
        "the half record is still there"
    );
    assert_eq!(queue.progress().unwrap().in_flight, 0);

    assert_eq!(finish_job(&queue).get(&frame), Some(&1));
    drop(queue);
    let again = JobQueue::open(&dir.0, spec("finish")).unwrap();
    assert!(again.plan().nothing_to_draw);
    assert!(again.plan().corrupt_records.is_empty());
}
