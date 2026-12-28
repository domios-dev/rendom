use super::player::Picture;
use super::style::look::BACKGROUND;
use rendom_core::{Error, Failure};
use rendom_gpu::{Swapchain, Viewport};
use std::io;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub(super) struct Present {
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
}

impl Presenter {
    pub fn new(mut swapchain: Swapchain) -> Result<Self, Error> {
        let mail = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let mailbox = Arc::clone(&mail);
        let (sender, shown) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("play present".to_owned())
            .spawn(move || {
                super::window::prepare();
                let (lock, wake) = &*mailbox;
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
                            let result = Shown {
                                picture: job.picture,
                                quality: job.quality,
                                at,
                                elapsed_ms: (at - start).as_secs_f64() * 1000.0,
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
        })
    }

    pub fn submit(&self, job: Present) {
        let (lock, wake) = &*self.mail;
        lock.lock().expect("present mailbox").next = Some(job);
        wake.notify_one();
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        let (lock, wake) = &*self.mail;
        lock.lock().expect("present mailbox").closing = true;
        wake.notify_one();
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
