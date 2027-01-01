use super::player::Picture;
use super::sound::{PictureTime, Reading};
use super::style::look::BACKGROUND;
use super::trace;
use rendom_core::{Error, Failure};
use rendom_gpu::{Swapchain, Viewport};
use std::io;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(super) const AGE_LIMIT_MS: f64 = 41.7;
const SUBMISSION_ALLOWANCE: Duration = Duration::from_millis(5);

type Monitor = Arc<Mutex<Option<Reading>>>;
type Transport = Arc<Mutex<Option<(Instant, bool)>>>;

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
    presenting: bool,
}

struct Presenting<'a>(Option<&'a Mutex<Mailbox>>);

impl Drop for Presenting<'_> {
    fn drop(&mut self) {
        if let Some(mail) = self.0 {
            mail.lock().expect("present mailbox").presenting = false;
        }
    }
}

pub(super) struct Presenter {
    mail: Arc<(Mutex<Mailbox>, Condvar)>,
    pub shown: mpsc::Receiver<Result<Shown, Error>>,
    thread: Option<JoinHandle<()>>,
    transport: Option<Transport>,
}

impl Presenter {
    pub fn new(mut swapchain: Swapchain, monitor: Option<Monitor>) -> Result<Self, Error> {
        let mail = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let mailbox = Arc::clone(&mail);
        let (sender, shown) = mpsc::channel();
        let transport = monitor.as_ref().map(|_| Arc::new(Mutex::new(None)));
        let gate = transport.clone();
        let thread = thread::Builder::new()
            .name("play present".to_owned())
            .spawn(move || {
                super::window::prepare();
                let (lock, wake) = &*mailbox;
                let mut present_time = Duration::from_millis(2);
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
                    inbox.presenting = gate.is_some();
                    drop(inbox);
                    let _presenting = Presenting(gate.as_ref().map(|_| lock));
                    let start = Instant::now();
                    let mut reading = None;
                    if let Some((gate, monitor)) = gate.as_ref().zip(monitor.as_ref()) {
                        let current = *gate.lock().expect("play transport");
                        reading = *monitor.lock().expect("sound position");
                        if let Some((epoch, paused)) = current
                            && !matches_time(
                                job.picture.timing,
                                reading,
                                epoch,
                                paused,
                                start,
                                start + present_time + SUBMISSION_ALLOWANCE,
                            )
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
                    }
                    match swapchain.present_view_with_background(
                        &job.picture.image,
                        job.size,
                        &[],
                        job.viewport,
                        job.bottom_space,
                        BACKGROUND,
                    ) {
                        Ok(false) => {}
                        Ok(true) => {
                            let at = Instant::now();
                            let elapsed = at - start;
                            if let Some(submitted) = job.submitted {
                                trace::event(
                                    "present",
                                    format_args!(
                                        "queue_ms={:.3} call_ms={:.3}",
                                        trace::millis(start - submitted),
                                        trace::millis(elapsed)
                                    ),
                                );
                            }
                            if gate.is_some() {
                                present_time = (present_time * 7 + elapsed) / 8;
                            }
                            let age_ms = reading
                                .zip(job.picture.timing)
                                .and_then(|(reading, timing)| age(timing, reading, at));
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
            })
            .map_err(thread_error)?;
        Ok(Self {
            mail,
            shown,
            thread: Some(thread),
            transport,
        })
    }

    pub fn submit(&self, job: Present) {
        let (lock, wake) = &*self.mail;
        lock.lock().expect("present mailbox").next = Some(job);
        wake.notify_one();
    }

    pub fn busy(&self) -> bool {
        let mail = self.mail.0.lock().expect("present mailbox");
        mail.presenting || mail.next.is_some()
    }

    pub fn request_stop(&self) {
        let (lock, wake) = &*self.mail;
        let mut state = lock.lock().expect("present mailbox");
        state.closing = true;
        state.next = None;
        wake.notify_one();
    }

    pub fn transport(&self, epoch: Instant, paused: bool) {
        if let Some(clock) = &self.transport {
            *clock.lock().expect("play transport") = Some((epoch, paused));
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

fn matches_time(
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
    let Some(reading) = reading.filter(|reading| !reading.heard.failed) else {
        return true;
    };
    if paused {
        return timing.is_some();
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
