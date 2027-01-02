//! Optional exclusive wall and thread-CPU timings during a foreground frame start.

use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Phase {
    Other,
    State,
    Layout,
    Foliage,
    Upload,
    Recording,
    Submit,
    CardWait,
    Pace,
}

const NAMES: [&str; 9] = [
    "other", "state", "layout", "foliage", "upload", "recording", "submit", "card_wait", "pace",
];

struct Times {
    frame: u32,
    phase: Phase,
    since: Instant,
    cpu_since: Option<Duration>,
    cycle_since: Option<u64>,
    wall: [Duration; NAMES.len()],
    cpu: [Duration; NAMES.len()],
    cycles: [u64; NAMES.len()],
}

thread_local! {
    static ACTIVE: RefCell<Option<Times>> = const { RefCell::new(None) };
}

impl Times {
    fn change(&mut self, phase: Phase) -> Phase {
        let now = Instant::now();
        let cpu_now = thread_cpu();
        let cycle_now = thread_cycles();
        self.wall[self.phase as usize] += now - self.since;
        if let Some((before, after)) = self.cpu_since.zip(cpu_now) {
            self.cpu[self.phase as usize] += after.saturating_sub(before);
        }
        if let Some((before, after)) = self.cycle_since.zip(cycle_now) {
            self.cycles[self.phase as usize] += after.saturating_sub(before);
        }
        self.since = now;
        self.cpu_since = cpu_now;
        self.cycle_since = cycle_now;
        std::mem::replace(&mut self.phase, phase)
    }
}

pub struct Start;

pub fn start(frame: u32) -> Start {
    ACTIVE.with_borrow_mut(|active| {
        *active = Some(Times {
            frame,
            phase: Phase::Other,
            since: Instant::now(),
            cpu_since: thread_cpu(),
            cycle_since: thread_cycles(),
            wall: [Duration::ZERO; NAMES.len()],
            cpu: [Duration::ZERO; NAMES.len()],
            cycles: [0; NAMES.len()],
        });
    });
    Start
}

impl Drop for Start {
    fn drop(&mut self) {
        if let Some(mut trace) = ACTIVE.with_borrow_mut(Option::take) {
            trace.change(Phase::Other);
            let mut line = format!("play-start-trace {}", trace.frame);
            use std::fmt::Write;
            for (index, name) in NAMES.iter().enumerate() {
                let wall = trace.wall[index].as_secs_f64() * 1000.0;
                let _ = write!(line, " {name}_wall_ms={wall:.3}");
                if trace.cpu_since.is_some() {
                    let cpu = trace.cpu[index].as_secs_f64() * 1000.0;
                    let _ = write!(line, " {name}_cpu_ms={cpu:.3}");
                }
                if trace.cycle_since.is_some() {
                    let _ = write!(line, " {name}_cpu_cycles={}", trace.cycles[index]);
                }
            }
            eprintln!("{line}");
        }
    }
}

pub struct Scope(Option<Phase>);

pub fn scope(phase: Phase) -> Scope {
    Scope(ACTIVE.with_borrow_mut(|active| active.as_mut().map(|t| t.change(phase))))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(phase) = self.0 {
            ACTIVE.with_borrow_mut(|active| {
                if let Some(trace) = active {
                    trace.change(phase);
                }
            });
        }
    }
}

#[cfg(windows)]
fn thread_cpu() -> Option<Duration> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(
            thread: isize,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = Default::default();
    let ok = unsafe {
        GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user)
    };
    let ticks = |value: FileTime| (u64::from(value.high) << 32) | u64::from(value.low);
    (ok != 0).then(|| Duration::from_nanos((ticks(kernel) + ticks(user)) * 100))
}

#[cfg(not(windows))]
fn thread_cpu() -> Option<Duration> {
    None
}

#[cfg(windows)]
fn thread_cycles() -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    (ok != 0).then_some(cycles)
}

#[cfg(not(windows))]
fn thread_cycles() -> Option<u64> {
    None
}
