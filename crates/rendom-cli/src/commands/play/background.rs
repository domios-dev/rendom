use super::frame_store::{Location, Picture, THUMB_WIDTH, Thumbnail};
use rendom_core::{Error, Failure, FilmTime};
use rendom_gpu::{Device, Format, Image, ImageDesc};
use rendom_render::{Film, PictureOut, Quality, Renderer, View, Way};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

#[derive(Clone)]
pub(super) struct Setup {
    pub source: Arc<rendom_scene::Scene>,
    pub time: FilmTime,
    pub folder: PathBuf,
    pub quality: Quality,
    pub quality_name: String,
    pub view: View,
}

pub(super) enum Work {
    Thumbnail,
    Keep {
        in_memory: bool,
    },
    Upload {
        size: [u32; 2],
        rgba: Arc<[u8]>,
        quality: String,
        final_ready: bool,
    },
}

impl Work {
    fn kind(&self) -> Kind {
        match self {
            Self::Thumbnail => Kind::Thumbnail,
            Self::Keep { .. } => Kind::Keep,
            Self::Upload { .. } => Kind::Upload,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Thumbnail,
    Keep,
    Upload,
}

pub(super) enum Ready {
    Thumbnail(Thumbnail),
    Kept(Picture),
    Uploaded(Picture),
}

struct Request {
    frame: u32,
    work: Work,
    stop: Arc<AtomicBool>,
}

pub(super) struct Completed {
    pub frame: u32,
    pub kind: Kind,
    pub result: Result<Ready, Error>,
    pub elapsed_ms: f64,
}

pub(super) struct Background {
    work: mpsc::SyncSender<Request>,
    complete: mpsc::Receiver<Completed>,
    thread: Option<JoinHandle<()>>,
    current: Option<(u32, Kind, Arc<AtomicBool>)>,
}

impl Background {
    pub fn new(gpu: Device, setup: Setup) -> Result<Self, Error> {
        let (work, requests) = mpsc::sync_channel::<Request>(1);
        let (send, complete) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("play frame cache".to_owned())
            .spawn(move || {
                let film = Film {
                    scene: &setup.source,
                    time: &setup.time,
                    folder: &setup.folder,
                };
                let mut thumb = Quality::named(if setup.quality.way == Way::Fast {
                    Quality::FAST_HALF
                } else {
                    Quality::DEFAULT
                })
                .expect("play thumbnail quality");
                let [w, h] = setup.quality.size;
                let fit = f64::from(THUMB_WIDTH) / f64::from(w.max(h));
                thumb.size = [w, h].map(|side| (f64::from(side) * fit).round().max(1.0) as u32);
                thumb.samples = 1;
                // Quality validation requires an exact ratio. Pixel rounding for an odd
                // source size changes the thumbnail's raster only, never the film scene.
                let thumbnail_scene = (u64::from(w) * u64::from(thumb.size[1])
                    != u64::from(h) * u64::from(thumb.size[0]))
                .then(|| {
                    let mut scene = (*setup.source).clone();
                    scene.frame = thumb.size;
                    scene
                });
                let thumbnail_film = Film {
                    scene: thumbnail_scene.as_ref().unwrap_or(&setup.source),
                    ..film
                };
                let mut thumb_renderer = None;
                let mut keep_renderer = None;
                while let Ok(request) = requests.recv() {
                    let kind = request.work.kind();
                    let began = Instant::now();
                    let result = (|| {
                        if cancelled(&request.stop) {
                            return Err(interrupted());
                        }
                        match request.work {
                            Work::Thumbnail => {
                                let renderer = open(
                                    &mut thumb_renderer,
                                    &gpu,
                                    thumbnail_film,
                                    &thumb,
                                    setup.view,
                                )?;
                                let image =
                                    render(renderer, request.frame, &request.stop, thumb.way)?;
                                let rgb = super::player::read_picture(&gpu, &image)?.into();
                                Ok(Ready::Thumbnail(Thumbnail {
                                    frame: request.frame,
                                    size: thumb.size,
                                    rgb,
                                }))
                            }
                            Work::Keep { in_memory } => {
                                let renderer = open(
                                    &mut keep_renderer,
                                    &gpu,
                                    film,
                                    &setup.quality,
                                    setup.view,
                                )?;
                                let image = render(
                                    renderer,
                                    request.frame,
                                    &request.stop,
                                    setup.quality.way,
                                )?;
                                let (used, budget) = gpu.memory_use();
                                let image = if in_memory
                                    || budget.saturating_sub(used) < image.desc().bytes() * 4
                                {
                                    let rgb = super::player::read_picture(&gpu, &image)?;
                                    let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
                                    for &[r, g, b] in rgb.as_chunks::<3>().0 {
                                        rgba.extend_from_slice(&[r, g, b, 255]);
                                    }
                                    Location::Memory {
                                        size: setup.quality.size,
                                        rgba: rgba.into(),
                                    }
                                } else {
                                    Location::Card(image)
                                };
                                Ok(Ready::Kept(Picture {
                                    image,
                                    quality: setup.quality_name.clone(),
                                    final_ready: setup.quality_name == Quality::FILM,
                                }))
                            }
                            Work::Upload {
                                size,
                                rgba,
                                quality,
                                final_ready,
                            } => {
                                let image = upload(&gpu, size, &rgba)?;
                                Ok(Ready::Uploaded(Picture {
                                    image: Location::Card(image),
                                    quality,
                                    final_ready,
                                }))
                            }
                        }
                    })();
                    let result = if cancelled(&request.stop) {
                        Err(interrupted())
                    } else {
                        result
                    };
                    if send
                        .send(Completed {
                            frame: request.frame,
                            kind,
                            result,
                            elapsed_ms: began.elapsed().as_secs_f64() * 1000.0,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .map_err(|error| {
                Error::new(
                    Failure::Engine,
                    "play.cache",
                    error.to_string(),
                    "reopen play",
                )
            })?;
        Ok(Self {
            work,
            complete,
            thread: Some(thread),
            current: None,
        })
    }

    pub fn current(&self) -> Option<(u32, Kind)> {
        self.current
            .as_ref()
            .map(|(frame, kind, _)| (*frame, *kind))
    }

    pub fn cancel(&self) {
        if let Some((_, _, stop)) = &self.current {
            stop.store(true, Ordering::Release);
        }
    }

    pub fn try_start(&mut self, frame: u32, work: Work) -> bool {
        if self.current.is_some() {
            return false;
        }
        let kind = work.kind();
        let stop = Arc::new(AtomicBool::new(false));
        if self
            .work
            .try_send(Request {
                frame,
                work,
                stop: stop.clone(),
            })
            .is_err()
        {
            return false;
        }
        self.current = Some((frame, kind, stop));
        true
    }

    pub fn poll(&mut self) -> Option<Completed> {
        let complete = self.complete.try_recv().ok()?;
        self.current = None;
        Some(complete)
    }

    pub fn shutdown(mut self) {
        self.cancel();
        if let Some(thread) = self.thread.take() {
            // Release the sender before waiting for a worker that is between requests.
            let (closed, _) = mpsc::sync_channel(0);
            drop(std::mem::replace(&mut self.work, closed));
            let _ = thread.join();
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn open<'a, 'b>(
    slot: &'b mut Option<Renderer<'a>>,
    gpu: &Device,
    film: Film<'a>,
    quality: &'a Quality,
    view: View,
) -> Result<&'b mut Renderer<'a>, Error> {
    if slot.is_none() {
        let mut renderer = Renderer::new(gpu, film, quality)?;
        renderer.set_picture_out(PictureOut::GpuImage)?;
        renderer.set_view(view)?;
        renderer.set_live_pace();
        *slot = Some(renderer);
    }
    Ok(slot.as_mut().expect("frame cache renderer"))
}

fn cancelled(stop: &AtomicBool) -> bool {
    stop.load(Ordering::Acquire)
}

fn interrupted() -> Error {
    Error::new(
        Failure::Refused,
        "render.cancelled",
        "The background drawing was interrupted",
        "Resume when the player is idle.",
    )
}

fn render(
    renderer: &mut Renderer<'_>,
    frame: u32,
    stop: &AtomicBool,
    way: Way,
) -> Result<Image, Error> {
    if cancelled(stop) {
        return Err(interrupted());
    }
    let started = if way == Way::Full {
        renderer.start_progressive(frame, |_| !cancelled(stop))?
    } else {
        renderer.start(frame)?
    };
    renderer.finish_gpu_image(started).map(|(image, _)| image)
}

fn upload(gpu: &Device, [w, h]: [u32; 2], rgba: &[u8]) -> Result<Image, Error> {
    let card = rendom_render::error::of_card;
    let image = gpu
        .image("kept play picture", ImageDesc::new(w, h, Format::Rgba8))
        .map_err(card)?;
    let pixels = gpu.upload("kept play pixels", rgba).map_err(card)?;
    let mut commands = gpu.commands().map_err(card)?;
    commands
        .copy_buffer_to_image(&pixels, &image)
        .map_err(card)?;
    let ticket = gpu.submit(commands).map_err(card)?;
    gpu.wait(&ticket, "kept play picture").map_err(card)?;
    Ok(image)
}
