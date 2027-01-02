use super::player::Picture;
use super::sound::{PictureTime, Reading, Status};
use super::style::look::BACKGROUND;
use super::trace;
use rendom_core::{Error, Failure};
use rendom_gpu::{PresentOutcome, Swapchain, Viewport};
use std::cell::Cell;
use std::io;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(super) const AGE_LIMIT_MS: f64 = 41.7;
const SUBMISSION_ALLOWANCE: Duration = Duration::from_millis(5);

type Monitor = Arc<Mutex<Status>>;
type Transport = (Instant, bool, u64);

pub(super) struct Present {
    pub submitted: Option<Instant>,
    pub picture: Picture,
    pub quality: String,
    pub size: (u32, u32),
    pub viewport: Viewport,
    pub bottom_space: u32,
}

pub(super) struct Shown {
    pub picture: Picture,
    pub quality: String,
    pub at: Instant,
    pub elapsed_ms: f64,
    pub dropped: bool,
    pub age_ms: Option<f64>,
}

pub(super) enum Output {
    Window(Swapchain),
    Software(SoftwareBeat),
}

impl Output {
    fn present<G>(
        &mut self,
        job: &Present,
        timed: bool,
        accept: impl FnOnce() -> Option<(Instant, G)>,
    ) -> rendom_gpu::Result<PresentOutcome> {
        match self {
            Self::Window(swapchain) => swapchain.present_if_current(
                &job.picture.image, job.size, job.viewport, job.bottom_space,
                BACKGROUND, timed, accept,
            ),
            Self::Software(beat) => {
                let now = Instant::now();
                let at = beat.next_at(now);
                thread::sleep(at.saturating_duration_since(Instant::now()));
                Ok(match accept() {
                    Some((at, _guard)) => PresentOutcome::Submitted(at),
                    None => PresentOutcome::Refused,
                })
            }
        }
    }
}

/// A fixed presentation rhythm for tests, free of swapchain and desktop composition waits.
pub(super) struct SoftwareBeat {
    hz: u32,
    interval: Duration,
    next: Option<Instant>,
}

impl SoftwareBeat {
    pub fn from_env() -> Result<Option<Self>, Error> {
        let Some(value) = std::env::var_os("RENDOM_PLAY_SOFTWARE_HZ") else {
            return Ok(None);
        };
        let hz = match value.to_str() {
            Some("60") => 60,
            Some("120") => 120,
            _ => return Err(Error::new(
                Failure::Usage,
                "play.software_hz",
                "RENDOM_PLAY_SOFTWARE_HZ must be 60 or 120",
                "Unset it for window playback.",
            )),
        };
        Ok(Some(Self::new(hz)))
    }

    fn new(hz: u32) -> Self {
        Self { hz, interval: Duration::from_secs_f64(1.0 / f64::from(hz)), next: None }
    }

    pub fn hz(&self) -> u32 {
        self.hz
    }

    fn next_at(&mut self, now: Instant) -> Instant {
        let next = self.next.unwrap_or(now);
        let interval = self.interval.as_nanos();
        let overdue = now.saturating_duration_since(next).as_nanos();
        let wait_ns = (interval - overdue % interval) % interval;
        let at = next.max(now) + Duration::from_nanos(wait_ns as u64);
        self.next = Some(at + self.interval);
        at
    }
}

#[derive(Default)]
struct Mailbox {
    next: Option<Present>,
    closing: bool,
}

pub(super) struct Presenter {
    mail: Arc<(Mutex<Mailbox>, Condvar)>,
    pub shown: mpsc::Receiver<Result<Shown, Error>>,
    thread: Option<JoinHandle<()>>,
    transport: Arc<Mutex<Option<Transport>>>,
    applied: Cell<Option<Transport>>,
}

impl Presenter {
    pub fn new(mut output: Output, monitor: Option<Monitor>) -> Result<Self, Error> {
        let mail = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let mailbox = Arc::clone(&mail);
        let (sender, shown) = mpsc::channel();
        let transport = Arc::new(Mutex::new(None));
        let gate = transport.clone();
        let thread = thread::Builder::new()
            .name("play present".to_owned())
            .spawn(move || {
                super::window::prepare();
                let (lock, wake) = &*mailbox;
                let mut present_plant = trace::present_plant();
                loop {
                    let mut inbox = wake
                        .wait_while(lock.lock().expect("present mailbox"), |state| {
                            !state.closing && state.next.is_none()
                        })
                        .expect("present mailbox");
                    if inbox.closing {
                        break;
                    }
                    let job = inbox.next.take().expect("picture to present");
                    drop(inbox);
                    let start = Instant::now();
                    let current = *gate.lock().expect("play transport");
                    let read = || monitor.as_ref().and_then(|monitor| {
                        monitor.lock().expect("sound position").reading()
                    });
                    let reading = read();
                    if let Some((epoch, paused, revision)) = current
                        && (job.picture.revision != revision || !matches_time(
                                job.picture.timing,
                                reading,
                                epoch,
                                paused,
                                start,
                                start + SUBMISSION_ALLOWANCE,
                            ))
                        {
                            let result = Shown {
                                picture: job.picture,
                                quality: job.quality,
                                at: start,
                                elapsed_ms: 0.0,
                                dropped: true,
                                age_ms: None,
                            };
                            if sender.send(Ok(result)).is_err() {
                                break;
                            }
                            continue;
                    }
                    let mut checked_age = None;
                    let timed = job.picture.timing.is_some_and(|timing| timing.slot.is_some() && timing.generation.is_some())
                        && current.is_some_and(|(_, paused, _)| !paused);
                    let presented = output.present(
                        &job, timed,
                        || {
                            if timed && !present_plant.is_zero() {
                                trace::event("present-plant", format_args!("waiting before the last age check"));
                                std::thread::sleep(std::mem::take(&mut present_plant));
                            }
                            // Acquisition and fence waits must not delay publication of a seek or reload.
                            let current = gate.lock().expect("play transport");
                            let reading = read();
                            let at = Instant::now();
                            if super::play_stop_requested() || current.is_some_and(|(epoch, paused, revision)| {
                                job.picture.revision != revision
                                    || !matches_time(job.picture.timing, reading, epoch, paused, at, at + SUBMISSION_ALLOWANCE)
                            }) {
                                trace::event("present-refused", format_args!("picture was replaced or missed its time"));
                                return None;
                            }
                            checked_age = reading.zip(job.picture.timing)
                                .and_then(|(reading, timing)| age(timing, reading, at));
                            Some((at, current))
                        },
                    );
                    match presented {
                        Ok(PresentOutcome::Hidden) => {}
                        Ok(PresentOutcome::Refused) => {
                            let _ = sender.send(Ok(Shown {
                                picture: job.picture,
                                quality: job.quality,
                                at: Instant::now(),
                                elapsed_ms: 0.0,
                                dropped: true,
                                age_ms: None,
                            }));
                        }
                        Ok(PresentOutcome::Submitted(at)) => {
                            let elapsed = at - start;
                            if let Some(submitted) = job.submitted {
                                trace::event("present", format_args!("queue_ms={:.3} call_ms={:.3}",
                                    trace::millis(start - submitted), trace::millis(start.elapsed())));
                            }
                            let age_ms = checked_age;
                            let result = Shown {
                                picture: job.picture,
                                quality: job.quality,
                                at,
                                elapsed_ms: elapsed.as_secs_f64() * 1000.0,
                                dropped: false,
                                age_ms,
                            };
                            if sender.send(Ok(result)).is_err() {
                                break;
                            }
                        }
                        Err(error) => {
                            let _ = sender.send(Err(rendom_render::error::of_card(error)));
                            break;
                        }
                    }
                }
                super::release_on_exit(output);
            })
            .map_err(thread_error)?;
        Ok(Self {
            mail,
            shown,
            thread: Some(thread),
            transport,
            applied: Cell::new(None),
        })
    }

    pub fn submit(&self, job: Present) {
        let (lock, wake) = &*self.mail;
        lock.lock().expect("present mailbox").next = Some(job);
        wake.notify_one();
    }

    pub fn request_stop(&self) {
        let (lock, wake) = &*self.mail;
        let mut state = lock.lock().expect("present mailbox");
        state.closing = true;
        super::release_on_exit(state.next.take());
        wake.notify_one();
    }

    pub fn finish_for_exit(mut self) -> Result<(), Error> {
        self.request_stop();
        let result = self.thread.take().map_or(Ok(()), |thread| {
            thread.join().map_err(|_| super::player::shutdown_error("The presenter panicked"))
        });
        super::release_on_exit(self);
        result
    }

    pub fn transport(&self, epoch: Instant, paused: bool, revision: u64) {
        let next = Some((epoch, paused, revision));
        if self.applied.get() != next {
            *self.transport.lock().unwrap_or_else(|error| error.into_inner()) = next;
            self.applied.set(next);
        }
    }
}

#[cfg(test)]
#[test]
fn software_beat_skips_elapsed_refreshes_without_resetting_phase() {
    for hz in [60, 120] {
        let mut beat = SoftwareBeat::new(hz);
        let base = Instant::now();
        let interval = beat.interval;
        assert_eq!(beat.next_at(base), base);
        assert_eq!(beat.next_at(base + interval / 2), base + interval);
        assert_eq!(beat.next_at(base + interval * 5 + interval / 2), base + interval * 6);
        assert_eq!(beat.next_at(base + interval * 7), base + interval * 7);
    }
}

fn age(timing: PictureTime, reading: Reading, at: Instant) -> Option<f64> {
    if timing.slot.is_none()
        || reading.epoch != timing.epoch
        || !reading.heard.ready
        || reading.heard.failed
        || Some(reading.heard.generation) != timing.generation
    {
        return None;
    }
    let slot = reading.slot_at(at);
    if timing
        .loop_len
        .is_some_and(|len| (slot / len as f64).floor() != (timing.phase / len as f64).floor())
    {
        return None;
    }
    Some((slot - timing.phase) * 1000.0 / timing.fps)
}

pub(super) fn matches_time(
    timing: Option<PictureTime>,
    reading: Option<Reading>,
    epoch: Instant,
    paused: bool,
    earliest: Instant,
    latest: Instant,
) -> bool {
    if timing.is_some_and(|timing| timing.epoch != epoch) {
        return false;
    }
    let reading = reading.filter(|reading| reading.epoch == epoch && reading.heard.ready && !reading.heard.failed);
    if let Some(generation) = timing.and_then(|timing| timing.generation)
        && reading.is_none_or(|reading| reading.heard.generation != generation)
    {
        return false;
    }
    let Some(reading) = reading else {
        return true;
    };
    if paused {
        return true;
    }
    timing.is_some_and(|timing| {
        age(timing, reading, earliest).is_some_and(|ms| ms >= -AGE_LIMIT_MS)
            && age(timing, reading, latest).is_some_and(|ms| ms <= AGE_LIMIT_MS)
    })
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.request_stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn thread_error(error: io::Error) -> Error {
    Error::new(
        Failure::Engine,
        "play.presenter",
        format!("Could not start film presentation: {error}"),
        "Close an unused playback window and retry.",
    )
}
