use super::frame_store::{Location, Picture, THUMB_WIDTH, Thumbnail};
use crate::commands::cache::disk::{Inventory, Kind as DiskKind};
use crate::commands::cache::raster::{Form, Pixels, Raster, for_view, showing_size};
use crate::commands::cache::settings::{Settings, disk_for_scene};
use crate::commands::cache::writer::{Pending, Writer};
use rendom_core::{Digest, Error, Failure};
use rendom_gpu::{Buffer, Device, Format, Image, ImageDesc, Memory};
use rendom_render::{Cache, Film, PictureOut, Quality, Renderer, View, Way};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

#[derive(Clone)]
pub(super) struct Setup {
    pub snapshot: rendom_scene::Snapshot,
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
        let keys = crate::commands::drawn::film_identities(
            setup.snapshot.film(),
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
    Keep {
        showing_size: [u32; 2],
    },
    Capture {
        image: Image,
        showing_size: [u32; 2],
    },
    Stage {
        form: Form,
    },
    RebuildShowing {
        full: Option<Raster>,
        showing_size: [u32; 2],
    },
    Load {
        form: Form,
        raster: Option<Raster>,
        ahead: bool,
        showing_size: [u32; 2],
    },
}

impl Work {
    fn kind(&self) -> Kind {
        match self {
            Self::Thumbnail => Kind::Thumbnail,
            Self::Keep { .. } => Kind::Keep,
            Self::Capture { .. } => Kind::Capture,
            Self::Stage { .. } => Kind::Stage,
            Self::RebuildShowing { .. } => Kind::RebuildShowing,
            Self::Load { ahead: true, .. } => Kind::Ahead,
            Self::Load { ahead: false, .. } => Kind::Upload,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Thumbnail,
    Keep,
    Capture,
    Stage,
    RebuildShowing,
    Ahead,
    Upload,
}

pub(super) enum Ready {
    Thumbnail(Thumbnail),
    Kept {
        full: Picture,
        showing: Picture,
        card_full: Option<Picture>,
        card_showing: Option<Picture>,
        preview: Thumbnail,
    },
    Staged {
        picture: Picture,
        preview: Option<Thumbnail>,
    },
    RebuiltShowing {
        picture: Picture,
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
    shutdown: Arc<AtomicBool>,
}

impl Background {
    pub fn new(
        gpu: Device,
        cache: Arc<Mutex<Cache>>,
        setup: Setup,
        disk_pending: Arc<Mutex<Pending>>,
    ) -> Result<Self, Error> {
        let (work, requests) = mpsc::sync_channel::<Request>(1);
        let (send, complete) = mpsc::channel();
        let (update, updates) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop_all = Arc::clone(&shutdown);
        let thread = thread::Builder::new()
            .name("play frame cache".to_owned())
            .spawn(move || {
                let film = setup.snapshot.film();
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
                    let mut scene = film.scene.clone();
                    scene.frame = thumb.size;
                    scene
                });
                let thumbnail_film = Film {
                    scene: thumbnail_scene.as_ref().unwrap_or(film.scene),
                    ..film
                };
                let _ = update.send(Update::Card(card_limit(&gpu)));
                let mut thumb_renderer = None;
                let mut keep_renderer = None;
                let mut render_keys = None;
                let mut upload_staging: Option<Buffer> = None;
                let mut readback_full: Option<Buffer> = None;
                let mut readback_showing: Option<Buffer> = None;
                // The engine override can affect the packing shader outside the resume shader list.
                let keys = if std::env::var_os("RENDOM_SHADERS").is_some() {
                    BTreeMap::new()
                } else if let Some(inputs) = &setup.foreground {
                    inputs.keys(&setup).unwrap_or_default()
                } else {
                    open_kept(&mut keep_renderer, &gpu, &cache, &stop_all, None, film, &setup)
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
                let full_disk_kind = DiskKind::full(final_ready);
                let showing_disk_kind = DiskKind::showing(final_ready);
                let writer = disk.as_ref().and_then(|(disk, scene)| {
                    Writer::start_interactive(disk.clone(), *scene, memory_limit, disk_pending)
                });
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
                let expected_full_pixels = if setup.quality.way == Way::Full
                    && setup.quality.file == rendom_render::FileFormat::Png16Small
                {
                    Pixels::Rgba16
                } else {
                    Pixels::Rgba8
                };
                let close_plant = super::trace::close_plant();
                while !stop_all.load(Ordering::Acquire) && !super::play_stop_requested() {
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
                    if !close_plant.is_zero() {
                        super::trace::event("plant-start", format_args!("frame={} kind={kind:?}", request.frame));
                        let end = Instant::now() + close_plant;
                        while !cancelled(&request.stop) && !stop_all.load(Ordering::Acquire) {
                            let remaining = end.saturating_duration_since(Instant::now());
                            if remaining.is_zero() {
                                break;
                            }
                            std::thread::sleep(remaining.min(std::time::Duration::from_millis(5)));
                        }
                    }
                    let key = keys.get(&request.frame).copied();
                    let read = |key, kind| {
                        disk.as_ref()
                            .and_then(|(disk, scene)| disk.read(*scene, key, kind))
                    };
                    let quality_label = |form: Form| match form {
                        Form::Full => setup.quality_name.clone(),
                        // Never label a Showing form as bare Final.
                        Form::Showing => format!("{} (showing)", setup.quality_name),
                    };
                    let as_picture = |image, form| Picture {
                        image,
                        quality: quality_label(form),
                        final_ready,
                        form,
                    };
                    let keep = |key,
                                full_image: Image,
                                target_show: [u32; 2],
                                rb_full: &mut Option<Buffer>,
                                rb_show: &mut Option<Buffer>| {
                        let target = showing_size(setup.quality.size, target_show);
                        let (full_raster, showing_raster, showing_image) = read_full_and_showing(
                            &gpu,
                            &full_image,
                            target,
                            rb_full,
                            rb_show,
                        )?;
                        let preview = showing_raster.preview(THUMB_WIDTH);
                        if let Some(writer) = &writer {
                            writer.push(
                                key,
                                full_disk_kind,
                                full_raster.clone(),
                                showing_disk_kind,
                                showing_raster.clone(),
                                preview.clone(),
                            );
                        }
                        let card = card_limit(&gpu);
                        let card_showing = (showing_image.desc().bytes() <= card)
                            .then(|| as_picture(Location::Card(showing_image), Form::Showing));
                        let card_full = (full_image.desc().bytes() <= card)
                            .then(|| as_picture(Location::Card(full_image), Form::Full));
                        Ok(Ready::Kept {
                            full: as_picture(Location::Memory(full_raster), Form::Full),
                            showing: as_picture(Location::Memory(showing_raster), Form::Showing),
                            card_full,
                            card_showing,
                            preview: thumbnail(request.frame, preview),
                        })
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
                                    &cache,
                                    &stop_all,
                                    Some(&request.stop),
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
                            Work::Keep { showing_size } => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let renderer = open_kept(
                                    &mut keep_renderer,
                                    &gpu,
                                    &cache,
                                    &stop_all,
                                    Some(&request.stop),
                                    film,
                                    &setup,
                                )?;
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
                                keep(key, image, showing_size, &mut readback_full, &mut readback_showing)
                            }
                            Work::Capture {
                                image,
                                showing_size,
                            } => {
                                let Some(key) = key.filter(|_| setup.foreground.is_some()) else {
                                    return Ok(Ready::Miss);
                                };
                                keep(key, image, showing_size, &mut readback_full, &mut readback_showing)
                            }
                            Work::Stage { form } => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let dkind = match form {
                                    Form::Full => full_disk_kind,
                                    Form::Showing => showing_disk_kind,
                                };
                                let Some(raster) = read(key, dkind) else {
                                    inventory.remove(key, dkind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                };
                                let valid = match form {
                                    Form::Full => {
                                        raster.size == setup.quality.size
                                            && raster.pixels == expected_full_pixels
                                    }
                                    Form::Showing => {
                                        raster.pixels == Pixels::Rgba8
                                            && raster.size[0] <= setup.quality.size[0]
                                            && raster.size[1] <= setup.quality.size[1]
                                    }
                                };
                                if !valid {
                                    inventory.remove(key, dkind);
                                    let _ = update.send(Update::Disk(inventory.clone()));
                                    return Ok(Ready::Miss);
                                }
                                let preview = Some(thumbnail(
                                    request.frame,
                                    raster.preview(THUMB_WIDTH),
                                ));
                                Ok(Ready::Staged {
                                    picture: as_picture(Location::Memory(raster), form),
                                    preview,
                                })
                            }
                            Work::RebuildShowing {
                                full,
                                showing_size: target_show,
                            } => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let Some(full_raster) =
                                    full.or_else(|| read(key, full_disk_kind))
                                else {
                                    return Ok(Ready::Miss);
                                };
                                if full_raster.size != setup.quality.size
                                    || full_raster.pixels != expected_full_pixels
                                {
                                    return Ok(Ready::Miss);
                                }
                                let target = showing_size(setup.quality.size, target_show);
                                let full_img = upload(&gpu, &full_raster, &mut upload_staging)?;
                                let (showing_raster, _) = make_showing(
                                    &gpu,
                                    &full_img,
                                    target,
                                    &mut readback_showing,
                                )?;
                                if let Some(writer) = &writer {
                                    writer.showing(key, showing_disk_kind, showing_raster.clone());
                                }
                                Ok(Ready::RebuiltShowing {
                                    picture: as_picture(
                                        Location::Memory(showing_raster),
                                        Form::Showing,
                                    ),
                                })
                            }
                            Work::Load {
                                form,
                                raster,
                                showing_size: target_show,
                                ..
                            } => {
                                let Some(key) = key else {
                                    return Ok(Ready::Miss);
                                };
                                let dkind = match form {
                                    Form::Full => full_disk_kind,
                                    Form::Showing => showing_disk_kind,
                                };
                                let on_disk = raster.is_none();
                                let loaded = raster.or_else(|| read(key, dkind));
                                // If Showing is requested and only Full exists on disk (e.g. from
                                // `rendom render final`), derive Showing on the GPU via the window's
                                // exact blit path and persist it.
                                let (actual_form, raster, image) = match loaded {
                                    Some(raster) => {
                                        let valid = match form {
                                            Form::Full => {
                                                raster.size == setup.quality.size
                                                    && raster.pixels == expected_full_pixels
                                            }
                                            Form::Showing => {
                                                raster.pixels == Pixels::Rgba8
                                                    && raster.size[0] <= setup.quality.size[0]
                                                    && raster.size[1] <= setup.quality.size[1]
                                            }
                                        };
                                        if !valid {
                                            inventory.remove(key, dkind);
                                            let _ = update.send(Update::Disk(inventory.clone()));
                                            return Ok(Ready::Miss);
                                        }
                                        let image = upload(&gpu, &raster, &mut upload_staging)?;
                                        (form, raster, image)
                                    }
                                    None if form == Form::Showing => {
                                        let Some(full_raster) = read(key, full_disk_kind) else {
                                            inventory.remove(key, showing_disk_kind);
                                            let _ = update.send(Update::Disk(inventory.clone()));
                                            return Ok(Ready::Miss);
                                        };
                                        if full_raster.size != setup.quality.size
                                            || full_raster.pixels != expected_full_pixels
                                        {
                                            inventory.remove(key, full_disk_kind);
                                            let _ = update.send(Update::Disk(inventory.clone()));
                                            return Ok(Ready::Miss);
                                        }
                                        let target = showing_size(setup.quality.size, target_show);
                                        let full_img =
                                            upload(&gpu, &full_raster, &mut upload_staging)?;
                                        let (showing_raster, showing_img) = make_showing(
                                            &gpu,
                                            &full_img,
                                            target,
                                            &mut readback_showing,
                                        )?;
                                        if let Some(writer) = &writer {
                                            writer.showing(
                                                key,
                                                showing_disk_kind,
                                                showing_raster.clone(),
                                            );
                                        }
                                        (Form::Showing, showing_raster, showing_img)
                                    }
                                    None => {
                                        inventory.remove(key, dkind);
                                        let _ = update.send(Update::Disk(inventory.clone()));
                                        return Ok(Ready::Miss);
                                    }
                                };
                                let preview = on_disk
                                    .then(|| thumbnail(request.frame, raster.preview(THUMB_WIDTH)));
                                Ok(Ready::Uploaded {
                                    picture: as_picture(Location::Card(image), actual_form),
                                    raster,
                                    preview,
                                })
                            }
                        }
                    })();
                    super::trace::event("background-work", format_args!("frame={} kind={kind:?} ms={:.3}",
                        request.frame, super::trace::millis(began.elapsed())));
                    let _ = update.send(Update::Card(card_limit(&gpu)));
                    if super::play_exiting() {
                        super::release_on_exit(result);
                        break;
                    }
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
                super::release_on_exit((
                    thumb_renderer,
                    keep_renderer,
                    upload_staging,
                    readback_full,
                    readback_showing,
                ));
                if !super::play_exiting() {
                    gpu.collect_completed();
                }
                // Finish accepted cache writes even if the window or receiver has gone.
                if let Some(writer) = writer {
                    super::trace::close("frame-cache disk writer", || writer.finish());
                }
                if !super::play_exiting()
                    && let Some((disk, scene)) = disk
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
            shutdown,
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

    pub fn request_stop(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.cancel();
    }

    pub fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    pub fn shutdown(mut self) -> Result<Option<Inventory>, Error> {
        self.request_stop();
        if let Some(thread) = self.thread.take() {
            // Release the sender before waiting for a worker that is between requests.
            let (closed, _) = mpsc::sync_channel(0);
            drop(std::mem::replace(&mut self.work, closed));
            thread.join().map_err(|_| super::player::shutdown_error("The frame-cache worker panicked"))?;
        }
        let inventory = self.updates
            .try_iter()
            .filter_map(|update| match update {
                Update::Disk(disk) => Some(disk),
                Update::Initialized { disk, .. } => Some(disk),
                Update::Card(_) => None,
            })
            .last();
        super::release_on_exit(self);
        Ok(inventory)
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.cancel();
    }
}

#[allow(clippy::too_many_arguments)]
fn open<'a, 'b>(
    slot: &'b mut Option<Renderer<'a>>,
    gpu: &Device,
    cache: &Mutex<Cache>,
    shutdown: &AtomicBool,
    stop: Option<&AtomicBool>,
    film: Film<'a>,
    quality: &'a Quality,
    view: View,
) -> Result<&'b mut Renderer<'a>, Error> {
    if slot.is_none() {
        let mut renderer = {
            let mut kept = cache.lock().unwrap_or_else(|e| e.into_inner());
            if shutdown.load(Ordering::Acquire) || stop.is_some_and(cancelled) {
                return Err(interrupted());
            }
            Renderer::new_with_cache(gpu, film, quality, &mut kept)?
        };
        renderer.set_picture_out(PictureOut::GpuImage)?;
        renderer.set_view(view)?;
        renderer.set_live_pace();
        *slot = Some(renderer);
    }
    Ok(slot.as_mut().expect("frame cache renderer"))
}

fn cancelled(stop: &AtomicBool) -> bool {
    super::play_stop_requested() || stop.load(Ordering::Acquire)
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
    cache: &Mutex<Cache>,
    shutdown: &AtomicBool,
    stop: Option<&AtomicBool>,
    film: Film<'a>,
    setup: &'a Setup,
) -> Result<&'b mut Renderer<'a>, Error> {
    if slot.is_none() {
        let intervals =
            crate::load::frame_tick_intervals(film.scene, film.time, setup.frames.clone());
        rendom_render::with_moment_ticks(&intervals, || {
            open(slot, gpu, cache, shutdown, stop, film, &setup.quality, setup.view)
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

/// Derives the 8-bit Showing image on the card using the exact same linear blit as the window
/// swapchain, returning both the host raster and the card image.
fn make_showing(
    gpu: &Device,
    full: &Image,
    target: [u32; 2],
    rb_show: &mut Option<Buffer>,
) -> Result<(Raster, Image), Error> {
    let card = rendom_render::error::of_card;
    let desc = full.desc();
    let showing_img = if desc.format == Format::Rgba8 && [desc.width, desc.height] == target {
        full.clone()
    } else {
        gpu.image(
            "kept showing picture",
            ImageDesc::new(target[0], target[1], Format::Rgba8),
        )
        .map_err(card)?
    };
    let show_bytes = showing_img.desc().bytes();
    let show_buf = staging_buffer(rb_show, gpu, "play showing pixels", show_bytes, Memory::Readback)?;
    let mut commands = gpu.commands().map_err(card)?;
    if desc.format != Format::Rgba8 || [desc.width, desc.height] != target {
        commands.blit_image(full, &showing_img).map_err(card)?;
    }
    commands
        .copy_image_to_buffer(&showing_img, show_buf)
        .map_err(card)?;
    let ticket = gpu.submit(commands).map_err(card)?;
    gpu.wait(&ticket, "play showing pixels").map_err(card)?;
    let bytes = show_buf.read().map_err(card)?;
    let raster = Raster::new(target, Pixels::Rgba8, bytes[..show_bytes as usize].to_vec())
        .map_err(crate::commands::cache::of_io)?;
    Ok((raster, showing_img))
}

/// Reads back native Full pixels and derives the 8-bit Showing image on the card in a single
/// GPU submission using the same hardware linear blit as the window swapchain.
fn read_full_and_showing(
    gpu: &Device,
    full: &Image,
    target: [u32; 2],
    rb_full: &mut Option<Buffer>,
    rb_show: &mut Option<Buffer>,
) -> Result<(Raster, Raster, Image), Error> {
    let card = rendom_render::error::of_card;
    let desc = full.desc();
    let pixels = match desc.format {
        Format::Rgba8 => Pixels::Rgba8,
        Format::Rgba16Unorm => Pixels::Rgba16,
        _ => {
            return Err(crate::commands::cache::of_io(std::io::Error::other(
                "unsupported frame format",
            )));
        }
    };
    let same_as_showing = pixels == Pixels::Rgba8 && [desc.width, desc.height] == target;
    let full_len = desc.bytes() as usize;
    let full_buf = staging_buffer(rb_full, gpu, "play kept pixels", desc.bytes(), Memory::Readback)?;
    let mut commands = gpu.commands().map_err(card)?;
    commands
        .copy_image_to_buffer(full, full_buf)
        .map_err(card)?;
    if same_as_showing {
        let ticket = gpu.submit(commands).map_err(card)?;
        gpu.wait(&ticket, "play kept pixels").map_err(card)?;
        let bytes = full_buf.read().map_err(card)?;
        let raster = Raster::new([desc.width, desc.height], pixels, bytes[..full_len].to_vec())
            .map_err(crate::commands::cache::of_io)?;
        return Ok((raster.clone(), raster, full.clone()));
    }
    let showing_img = gpu
        .image(
            "kept showing picture",
            ImageDesc::new(target[0], target[1], Format::Rgba8),
        )
        .map_err(card)?;
    let show_len = showing_img.desc().bytes() as usize;
    let show_buf = staging_buffer(
        rb_show,
        gpu,
        "play showing pixels",
        showing_img.desc().bytes(),
        Memory::Readback,
    )?;
    commands.blit_image(full, &showing_img).map_err(card)?;
    commands
        .copy_image_to_buffer(&showing_img, show_buf)
        .map_err(card)?;
    let ticket = gpu.submit(commands).map_err(card)?;
    gpu.wait(&ticket, "play kept + showing pixels")
        .map_err(card)?;
    let full_bytes = full_buf.read().map_err(card)?;
    let show_bytes = show_buf.read().map_err(card)?;
    let full_raster = Raster::new(
        [desc.width, desc.height],
        pixels,
        full_bytes[..full_len].to_vec(),
    )
    .map_err(crate::commands::cache::of_io)?;
    let show_raster = Raster::new(target, Pixels::Rgba8, show_bytes[..show_len].to_vec())
        .map_err(crate::commands::cache::of_io)?;
    Ok((full_raster, show_raster, showing_img))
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
