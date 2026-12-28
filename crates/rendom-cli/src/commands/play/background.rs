use super::frame_store::{Location, Picture, THUMB_WIDTH, Thumbnail};
use crate::commands::cache::disk::{Inventory, Kind as DiskKind};
use crate::commands::cache::raster::{Pixels, Raster, for_view};
use crate::commands::cache::settings::{Settings, disk_for_scene};
use crate::commands::cache::writer::Writer;
use rendom_core::{Digest, Error, Failure, FilmTime};
use rendom_gpu::{Buffer, Device, Format, Image, ImageDesc, Memory};
use rendom_render::{Film, PictureOut, Quality, Renderer, View, Way};
use std::collections::BTreeMap;
use std::ops::Range;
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
    pub scene_file: PathBuf,
    pub frames: Range<u32>,
    pub foreground: Option<Inputs>,
    pub quality: Quality,
    pub quality_name: String,
    pub view: View,
}

#[derive(Clone)]
pub(super) struct Inputs {
    shaders: Vec<(String, Digest)>,
    caches: Vec<rendom_sim::Bake>,
    pictures: Arc<rendom_render::Pictures>,
}

impl Inputs {
    pub fn from_renderer(renderer: &Renderer<'_>) -> Self {
        Self {
            shaders: renderer.shaders().to_vec(),
            caches: renderer.caches().to_vec(),
            pictures: renderer.pictures(),
        }
    }

    fn keys(&self, setup: &Setup) -> Result<BTreeMap<u32, Digest>, Error> {
        let keys = crate::commands::drawn::identities(
            &setup.source,
            &setup.time,
            &self.shaders,
            &self.caches,
            &self.pictures,
            &setup.quality,
            setup.frames.clone(),
        )?;
        Ok(setup
            .frames
            .clone()
            .zip(keys.into_iter().map(|key| for_view(key, setup.view)))
            .collect())
    }
}

pub(super) enum Work {
    Thumbnail,
    Keep,
    Capture(Image),
    Stage,
    Load { raster: Option<Raster>, ahead: bool },
}

impl Work {
    fn kind(&self) -> Kind {
        match self {
            Self::Thumbnail => Kind::Thumbnail,
            Self::Keep => Kind::Keep,
            Self::Capture(_) => Kind::Capture,
            Self::Stage => Kind::Stage,
            Self::Load { ahead: true, .. } => Kind::Ahead,
            Self::Load { ahead: false, .. } => Kind::Upload,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Thumbnail,
    Keep,
    Capture,
    Stage,
    Ahead,
    Upload,
}

pub(super) enum Ready {
    Thumbnail(Thumbnail),
    Kept {
        picture: Picture,
        card: Option<Picture>,
        preview: Thumbnail,
    },
    Staged {
        picture: Picture,
        preview: Option<Thumbnail>,
    },
    Uploaded {
        picture: Picture,
        raster: Raster,
        preview: Option<Thumbnail>,
    },
    Miss,
}

pub(super) enum Update {
    Initialized {
        keys: BTreeMap<u32, Digest>,
        disk: Inventory,
        disk_limit: u64,
        memory_limit: u64,
        final_ready: bool,
    },
    Disk(Inventory),
    Card(u64),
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
    updates: mpsc::Receiver<Update>,
    thread: Option<JoinHandle<()>>,
    current: Option<(u32, Kind, Arc<AtomicBool>)>,
}

impl Background {
    pub fn new(gpu: Device, setup: Setup) -> Result<Self, Error> {
        let (work, requests) = mpsc::sync_channel::<Request>(1);
        let (send, complete) = mpsc::channel();
        let (update, updates) = mpsc::channel();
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
                let _ = update.send(Update::Card(card_limit(&gpu)));
                let mut thumb_renderer = None;
                let mut keep_renderer = None;
                let mut render_keys = None;
                let mut upload_staging: Option<Buffer> = None;
                let mut readback_staging: Option<Buffer> = None;
                // The engine override can affect the packing shader outside the resume shader list.
                let keys = if std::env::var_os("RENDOM_SHADERS").is_some() {
                    BTreeMap::new()
                } else if let Some(inputs) = &setup.foreground {
                    inputs.keys(&setup).unwrap_or_default()
                } else {
                    open_kept(&mut keep_renderer, &gpu, film, &setup)
                        .and_then(|renderer| Inputs::from_renderer(renderer).keys(&setup))
                        .unwrap_or_default()
                };
                let settings = Settings::read().unwrap_or_default();
                let memory_limit = settings.memory_limit();
                let disk = disk_for_scene(settings.disk(), &setup.scene_file);
                let mut inventory = disk
                    .as_ref()
                    .and_then(|(disk, scene)| disk.inventory(*scene).ok())
                    .unwrap_or_default();
                let final_ready = setup.quality_name == Quality::FILM;
                let disk_kind = if final_ready {
                    DiskKind::Final
                } else {
                    DiskKind::Quick
                };
                let writer = disk
                    .as_ref()
                    .and_then(|(disk, scene)| Writer::start(disk.clone(), *scene, memory_limit));
                if update
                    .send(Update::Initialized {
                        keys: keys.clone(),
                        disk: inventory.clone(),
                        disk_limit: disk.as_ref().map_or(0, |(disk, _)| disk.limit),
                        memory_limit,
                        final_ready,
                    })
                    .is_err()
                {
                    return;
                }
                loop {
                    if let Some(latest) = writer.as_ref().and_then(Writer::inventory) {
                        inventory = latest;
                        if update.send(Update::Disk(inventory.clone())).is_err() {
                            break;
                        }
                    }
                    let request = match requests.recv_timeout(std::time::Duration::from_millis(20))
                    {
                        Ok(request) => request,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    };
                    let kind = request.work.kind();
                    let began = Instant::now();
                    let key = keys.get(&request.frame).copied();
                    let read = |key, kind| {
                        disk.as_ref()
                            .and_then(|(disk, scene)| disk.read(*scene, key, kind))
                    };
                    let as_picture = |image| Picture {
                        image,
                        quality: setup.quality_name.clone(),
                        final_ready,
                    };
                    let keep = |key, image: Image, readback_staging: &mut Option<Buffer>| {
                        let raster = read_native(&gpu, &image, readback_staging)?;
                        let preview = raster.preview(THUMB_WIDTH);
                        if let Some(writer) = &writer {
                            writer.push(key, disk_kind, raster.clone(), preview.clone());
                        }
                        let card = card_limit(&gpu);
                        Ok(Ready::Kept {
                            picture: as_picture(Location::Memory(raster)),
                            card: (image.desc().bytes() <= card)
                                .then(|| as_picture(Location::Card(image))),
                            preview: thumbnail(request.frame, preview),
                        })
                    };
                    let expected_pixels = if setup.quality.way == Way::Full
                        && setup.quality.file == rendom_render::FileFormat::Png16Small
                    {
                        Pixels::Rgba16
                    } else {
                        Pixels::Rgba8
                    };
                    let result = (|| {
                        if cancelled(&request.stop) {
                            return Err(interrupted());
                        }
                        match request.work {
                            Work::Thumbnail => {
                                if let Some(preview) =
                                    key.and_then(|key| read(key, DiskKind::Preview))
                                {
                                    return Ok(Ready::Thumbnail(thumbnail(request.frame, preview)));
                                }
                                let renderer = open(
                                    &mut thumb_renderer,
                                    &gpu,
                                    thumbnail_film,
                                    &thumb,
                                    setup.view,
                                )?;
                                let image =
                                    render(renderer, request.frame, &request.stop, thumb.way)?;
                                let rgb = super::player::read_picture(&gpu, &image)?;
                                let preview = Raster::new(thumb.size, Pixels::Rgb8, rgb)
                                    .map_err(crate::commands::cache::of_io)?;
                                if let (Some(key), Some(writer)) = (key, &writer) {
                                    writer.preview(key, preview.clone());
                                }
                                Ok(Ready::Thumbnail(thumbnail(request.frame, preview)))
                            }
                            Work::Keep => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let renderer = open_kept(&mut keep_renderer, &gpu, film, &setup)?;
                                if render_keys.is_none() {
                                    render_keys =
                                        Some(Inputs::from_renderer(renderer).keys(&setup)?);
                                }
                                if render_keys
                                    .as_ref()
                                    .and_then(|keys| keys.get(&request.frame))
                                    != Some(&key)
                                {
                                    return Ok(Ready::Miss);
                                }
                                let image = render(
                                    renderer,
                                    request.frame,
                                    &request.stop,
                                    setup.quality.way,
                                )?;
                                keep(key, image, &mut readback_staging)
                            }
                            Work::Capture(image) => {
                                let Some(key) = key.filter(|_| setup.foreground.is_some()) else {
                                    return Ok(Ready::Miss);
                                };
                                keep(key, image, &mut readback_staging)
                            }
                            Work::Stage => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let Some(raster) = read(key, disk_kind) else {
                                    inventory.remove(key, disk_kind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                };
                                if raster.size != setup.quality.size
                                    || raster.pixels != expected_pixels
                                {
                                    inventory.remove(key, disk_kind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                }
                                let preview = Some(thumbnail(
                                    request.frame,
                                    raster.preview(THUMB_WIDTH),
                                ));
                                Ok(Ready::Staged {
                                    picture: as_picture(Location::Memory(raster)),
                                    preview,
                                })
                            }
                            Work::Load { raster, .. } => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let on_disk = raster.is_none();
                                let Some(raster) = raster.or_else(|| read(key, disk_kind)) else {
                                    inventory.remove(key, disk_kind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                };
                                if raster.size != setup.quality.size
                                    || raster.pixels != expected_pixels
                                {
                                    inventory.remove(key, disk_kind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                }
                                let image = upload(&gpu, &raster, &mut upload_staging)?;
                                let preview = on_disk
                                    .then(|| thumbnail(request.frame, raster.preview(THUMB_WIDTH)));
                                Ok(Ready::Uploaded {
                                    picture: as_picture(Location::Card(image)),
                                    raster,
                                    preview,
                                })
                            }
                        }
                    })();
                    let _ = update.send(Update::Card(card_limit(&gpu)));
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
                // On an edit the receiver can disappear. Keep completed writes unless the
                // entire process is exiting, in which case shutdown waits off the window loop.
                if let Some(writer) = writer {
                    writer.finish();
                }
                if let Some((disk, scene)) = disk
                    && let Ok(inventory) = disk.inventory(scene)
                {
                    let _ = update.send(Update::Disk(inventory));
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
            updates,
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

    pub fn updates(&self) -> impl Iterator<Item = Update> + '_ {
        self.updates.try_iter()
    }

    pub fn poll(&mut self) -> Option<Completed> {
        let complete = self.complete.try_recv().ok()?;
        self.current = None;
        Some(complete)
    }

    pub fn shutdown(mut self) -> Option<Inventory> {
        self.cancel();
        if let Some(thread) = self.thread.take() {
            // Release the sender before waiting for a worker that is between requests.
            let (closed, _) = mpsc::sync_channel(0);
            drop(std::mem::replace(&mut self.work, closed));
            let _ = thread.join();
        }
        self.updates
            .try_iter()
            .filter_map(|update| match update {
                Update::Disk(disk) => Some(disk),
                Update::Initialized { disk, .. } => Some(disk),
                Update::Card(_) => None,
            })
            .last()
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

fn open_kept<'a, 'b>(
    slot: &'b mut Option<Renderer<'a>>,
    gpu: &Device,
    film: Film<'a>,
    setup: &'a Setup,
) -> Result<&'b mut Renderer<'a>, Error> {
    if slot.is_none() {
        let intervals =
            crate::load::frame_tick_intervals(&setup.source, &setup.time, setup.frames.clone());
        rendom_render::with_moment_ticks(&intervals, || {
            open(slot, gpu, film, &setup.quality, setup.view)
        })
    } else {
        Ok(slot.as_mut().expect("opened renderer"))
    }
}

pub(super) fn card_limit(gpu: &Device) -> u64 {
    let (used, budget) = gpu.memory_use();
    // Reserve room for foreground scene allocations and upload staging.
    (budget
        .saturating_sub(used)
        .saturating_sub(1024 * 1024 * 1024)
        / 8)
    .min(super::frame_store::MAX_CARD_BYTES)
}

fn thumbnail(frame: u32, raster: Raster) -> Thumbnail {
    Thumbnail {
        frame,
        size: raster.size,
        rgb: raster.data.as_slice().into(),
    }
}

fn staging_buffer<'a>(
    slot: &'a mut Option<Buffer>,
    gpu: &Device,
    name: &str,
    bytes: u64,
    memory: Memory,
) -> Result<&'a Buffer, Error> {
    let card = rendom_render::error::of_card;
    let reuse = slot
        .as_ref()
        .is_some_and(|buf| buf.size() >= bytes && !buf.is_shared());
    if !reuse {
        *slot = Some(gpu.buffer(name, bytes, memory).map_err(card)?);
    }
    Ok(slot.as_ref().expect("staging buffer"))
}

fn read_native(
    gpu: &Device,
    image: &Image,
    staging: &mut Option<Buffer>,
) -> Result<Raster, Error> {
    let card = rendom_render::error::of_card;
    let desc = image.desc();
    let pixels = match desc.format {
        Format::Rgba8 => Pixels::Rgba8,
        Format::Rgba16Unorm => Pixels::Rgba16,
        _ => {
            return Err(crate::commands::cache::of_io(std::io::Error::other(
                "unsupported frame format",
            )));
        }
    };
    let len = desc.bytes() as usize;
    let buffer = staging_buffer(staging, gpu, "play kept pixels", desc.bytes(), Memory::Readback)?;
    let mut commands = gpu.commands().map_err(card)?;
    commands
        .copy_image_to_buffer(image, buffer)
        .map_err(card)?;
    let ticket = gpu.submit(commands).map_err(card)?;
    gpu.wait(&ticket, "play kept pixels").map_err(card)?;
    let bytes = buffer.read().map_err(card)?;
    Raster::new([desc.width, desc.height], pixels, bytes[..len].to_vec())
        .map_err(crate::commands::cache::of_io)
}

fn upload(gpu: &Device, raster: &Raster, staging: &mut Option<Buffer>) -> Result<Image, Error> {
    let card = rendom_render::error::of_card;
    let [w, h] = raster.size;
    let format = raster.pixels.image_format().expect("full cache raster");
    let image = gpu
        .image("kept play picture", ImageDesc::new(w, h, format))
        .map_err(card)?;
    let bytes = raster.data.len() as u64;
    let pixels = staging_buffer(staging, gpu, "kept play pixels", bytes, Memory::Upload)?;
    pixels.write(0, raster.data.as_slice()).map_err(card)?;
    let mut commands = gpu.commands().map_err(card)?;
    commands
        .copy_buffer_to_image(pixels, &image)
        .map_err(card)?;
    let ticket = gpu.submit(commands).map_err(card)?;
    gpu.wait(&ticket, "kept play picture").map_err(card)?;
    Ok(image)
}
