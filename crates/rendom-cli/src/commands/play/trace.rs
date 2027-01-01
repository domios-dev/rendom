//! Opt-in intervals for play diagnostics.
use std::fmt;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RENDOM_PLAY_TRACE").is_some())
}

pub(super) fn start_profile(frame: u32) -> Option<rendom_graph::start_trace::Start> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    ENABLED.get_or_init(|| std::env::var_os("RENDOM_PLAY_START_TRACE").is_some())
        .then(|| rendom_graph::start_trace::start(frame))
}

pub(super) fn event(name: &str, values: fmt::Arguments<'_>) {
    if enabled() {
        static FIRST: OnceLock<Instant> = OnceLock::new();
        let ms = FIRST.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0;
        eprintln!("play-trace {ms:.3} {name} {values}");
    }
}

pub(super) fn close<T>(component: &str, work: impl FnOnce() -> T) -> T {
    event("close-begin", format_args!("{component}"));
    let now = Instant::now();
    let result = work();
    event(
        "close-end",
        format_args!("{component} ms={:.3}", millis(now.elapsed())),
    );
    result
}

pub(super) fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub(super) fn close_plant() -> Duration {
    planted("RENDOM_PLAY_TEST_CLOSE_MS")
}

pub(super) fn present_plant() -> Duration {
    planted("RENDOM_PLAY_TEST_PRESENT_MS")
}

fn planted(setting: &str) -> Duration {
    if std::env::var_os("RENDOM_SOUND_NULL").is_some() && enabled() {
        Duration::from_millis(
            std::env::var(setting)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or_default()
                .min(5000),
        )
    } else {
        Duration::ZERO
    }
}
