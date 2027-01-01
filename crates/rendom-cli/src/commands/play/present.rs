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
    pub fn new(mut swapchain: Swapchain, monitor: Option<Monitor>) -> Result<Self, Error> {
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
                    let current = gate.lock().expect("play transport");
                    let read = || monitor.as_ref().and_then(|monitor| {
                        monitor.lock().expect("sound position").reading()
                    });
                    let reading = read();
                    if let Some((epoch, paused, revision)) = *current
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
                    let presented = if monitor.is_some() {
                        swapchain.present_if_current(
                            &job.picture.image, job.size, job.viewport, job.bottom_space, BACKGROUND,
                            || {
                                if job.picture.timing.is_some_and(|timing| timing.slot.is_some())
                                    && reading.is_some_and(|reading| reading.heard.ready)
                                    && !present_plant.is_zero()
                                {
                                    trace::event("present-plant", format_args!("waiting before the last age check"));
                                    std::thread::sleep(std::mem::take(&mut present_plant));
                                }
                                let reading = read();
                                let at = Instant::now();
                                if super::play_stop_requested() || current.is_some_and(|(epoch, paused, _)| {
                                    !matches_time(job.picture.timing, reading, epoch, paused, at, at + SUBMISSION_ALLOWANCE)
                                }) {
                                    trace::event("present-refused", format_args!("picture was replaced or missed its time"));
                                    return None;
                                }
                                checked_age = reading.zip(job.picture.timing)
                                    .and_then(|(reading, timing)| age(timing, reading, at));
                                Some(at)
                            },
                        )
                    } else {
                        swapchain.present_view_with_background(
                            &job.picture.image, job.size, &[], job.viewport, job.bottom_space, BACKGROUND,
                        ).map(|shown| if shown { PresentOutcome::Submitted(Instant::now()) } else { PresentOutcome::Hidden })
                    };
                    // A scene swap cannot pass a presentation already being handed to the card.
                    drop(current);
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
                super::release_on_exit(swapchain);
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
    let Some(reading) = reading.filter(|reading| reading.heard.ready && !reading.heard.failed) else {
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
