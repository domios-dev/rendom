#[path = "session.rs"]
mod session;

pub(super) use session::read_picture;
use session::*;

pub(super) fn available_view(view: RenderView, way: Way) -> bool {
    view_enabled(view, way)
}
use super::background;
use super::camera::{self, FreeCamera};
use super::control::{self, KeyEditRequest, ObjectEditRequest, Server};
use super::edit::{self, Action as EditAction, CameraField};
use super::together::{GizmoHold, ShotCameraSlots, TogetherEvent, TogetherWorker};
use super::frame_store::Location;
use super::gizmo::{Event as GizmoEvent, Gizmo};
use super::jobs_feed::{JobsEvent, JobsFeed, JobsView, local_play_job};
use super::jobs_ui::{JobsPopover, JobsUiAction, WorkBar};
use super::path::{CameraPath, KeyPart, ObjectPath};
use super::prefetch::Prefetch;
use super::track::{KeyTrack, KeyTrackData, TRACK_HEIGHT, TrackKey, TrackTarget};
use super::trace;
use super::transport::NextAction;
use crate::commands::cache::raster::Form;

use super::panels::Panels;
use super::present::{AGE_LIMIT_MS, Output, Present, Presenter, SoftwareBeat};
use super::sound::{PictureTime, Sound};
use super::style::look::INFORMATION_MS;
use super::timeline::{
    Choice, Controls, DirtyBar, Inspector, KeyInspector, Layout, Panel, SupersededAction,
    SupersededBar, Timeline, View, same_shape,
};

use super::window::{self, CameraAction, Input, LensEvent, RulerAction, TrackAction};
use super::{
    Asked, FAST_NEEDS_MODELS, LiveScene, PlayClock, PlayStopGuard, Selection, ShotSpan, WAIT_STEP,
    initial_window_size, load_live, log, resolve_moment, shown,
};
use minifb::{ScaleMode, Window, WindowOptions};
use rendom_core::{Camera, Error, Failure, FilmTime};
use rendom_gpu::{Device, DeviceOptions, Image};
use rendom_render::{Cache, Film, PictureOut, Quality, Renderer, View as RenderView, Way};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

struct SceneInfo {
    revision: u64,
    snapshot: rendom_scene::Snapshot,
    made: Arc<BTreeMap<String, rendom_parts::Origin>>,
    span: ShotSpan,
    time_path: PathBuf,
    quality: Quality,
    quality_name: String,
    has_distance: bool,
    shaders: Vec<PathBuf>,
    cache_inputs: background::Inputs,
    final_samples: u32,
    has_cloth: bool,
    pose_preview: bool,
    missing_edits: Option<String>,
    legacy_edits_note: Option<String>,
    camera_slots: ShotCameraSlots,
}

impl SceneInfo {
    fn watch_paths(&self) -> Vec<PathBuf> {
        self.shaders.iter().chain(self.snapshot.inputs()).cloned().collect()
    }

    fn source(&self) -> &rendom_scene::Scene {
        self.snapshot.film().scene
    }

    fn time(&self) -> &FilmTime {
        self.snapshot.film().time
    }
}

#[derive(Clone, Copy)]
struct Job {
    frame: u32,
    samples: Option<u32>,
    camera: Option<Camera>,
    moving: bool,
    view: RenderView,
}

#[derive(Clone)]
pub(super) struct Picture {
    pub(super) image: Image,
    pub(super) revision: u64,
    pub timing: Option<PictureTime>,
    job: Job,
    draw_ms: f64,
    gpu_ms: f64,
    marker: Option<Marker>,
    showing: bool,
}

impl Picture {
    fn belongs_to(&self, revision: u64, epoch: Instant) -> bool {
        picture_stamp_matches(self.revision, self.timing, revision, epoch)
    }
}

fn picture_stamp_matches(saved_revision: u64, timing: Option<PictureTime>, revision: u64, epoch: Instant) -> bool {
    saved_revision == revision && timing.is_none_or(|timing| timing.epoch == epoch)
}

#[cfg(test)]
#[test]
fn a_picture_from_a_previous_revision_is_stale_even_without_sound() {
    let epoch = Instant::now();
    assert!(picture_stamp_matches(2, None, 2, epoch));
    assert!(!picture_stamp_matches(1, None, 2, epoch));
    assert!(!picture_stamp_matches(2, Some(PictureTime {
        epoch: epoch - Duration::from_millis(1), generation: None, slot: None,
        phase: 0.0, fps: 24.0, speed: 1.0, loop_len: None,
    }), 2, epoch));
}

#[derive(Clone)]
struct Marker {
    name: Arc<str>,
    bounds: rendom_scene::WorldBox,
    camera: Camera,
}

struct Opened {
    scene: SceneInfo,
    picture: Picture,
}

enum Message {
    Preview(Picture),
    Done(Result<Picture, Error>),
}

struct Request {
    job: Job,
    cancel: Option<Arc<AtomicBool>>,
    mark: Option<Arc<str>>,
}

struct Worker {
    work: mpsc::SyncSender<Request>,
    opened: mpsc::Receiver<Result<Opened, Error>>,
    pictures: mpsc::Receiver<Message>,
    thread: std::thread::JoinHandle<()>,
    stop: Arc<AtomicBool>,
}

fn keep_error(failure: &mut Option<Error>, result: Result<(), Error>) {
    if let Err(error) = result {
        if failure.is_none() {
            *failure = Some(error);
        }
    }
}

fn join_play_work(
    work: &mut Vec<std::thread::JoinHandle<Result<(), Error>>>,
    wait: bool,
) -> Result<(), Error> {
    let mut failure = None;
    let mut index = 0;
    while index < work.len() {
        if wait || work[index].is_finished() {
            let result = work.swap_remove(index).join()
                .unwrap_or_else(|_| Err(shutdown_error("A playback worker panicked")));
            keep_error(&mut failure, result);
        } else {
            index += 1;
        }
    }
    failure.map_or(Ok(()), Err)
}

fn run_window(run: impl FnOnce() -> Result<(), Error>) -> Result<(), Error> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|panic| {
        let error = panic.downcast_ref::<String>().map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("The playback window panicked");
        Err(shutdown_error(error))
    })
}

#[cfg(test)]
#[test]
fn shutdown_does_not_detach_an_accepted_write_after_a_failure() {
    let (writer, finished) = mpsc::channel();
    let mut work = vec![
        std::thread::spawn(|| Err(shutdown_error("failed write"))),
        std::thread::spawn(move || { writer.send(()).unwrap(); Ok(()) }),
    ];
    let mut failure = run_window(|| panic!("window failed while writes were queued")).err();
    assert!(failure.is_some());
    let writes = join_play_work(&mut work, true);
    assert!(writes.is_err());
    keep_error(&mut failure, writes);
    assert!(finished.try_recv().is_ok());
    assert!(work.is_empty());
}

fn stopped() -> Error {
    Error::new(
        Failure::Engine,
        "play.render",
        "the playback renderer stopped",
        "reopen play",
    )
}

pub(super) fn shutdown_error(error: impl std::fmt::Display) -> Error {
    Error::new(Failure::Engine, "play.shutdown", error.to_string(), "check the playback log")
}

impl Worker {
    fn start(
        gpu: Arc<Device>,
        cache: Arc<Mutex<Cache>>,
        asked: Arc<Asked>,
        selection: Selection,
        placement: StartAt,
        camera: Option<Camera>,
        initial_mark: Option<Arc<str>>,
        simulation_reference: Option<Arc<rendom_scene::Scene>>,
        loaded: Option<LiveScene>,
    ) -> Result<Self, Error> {
        let (work, requests) = mpsc::sync_channel::<Request>(1);
        let (opening, opened) = mpsc::sync_channel(1);
        let (send, pictures) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        static REVISION: AtomicU64 = AtomicU64::new(1);
        let revision = REVISION.fetch_add(1, Ordering::Relaxed);
        let stopping = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("rendom play render".into())
            .spawn(move || {
                let beginning = || -> Result<(), Error> {
                    let loading = Instant::now();
                    let live = loaded.map_or_else(|| load_live(&asked, &selection), Ok)?;
                    let prepared = Instant::now();
                    if stopping.load(Ordering::Acquire) || super::play_stop_requested() {
                        return Ok(());
                    }
                    let film = live.snapshot.film();
                    let folder = film.folder;
                    let quality = &live.quality;
                    let mut final_quality =
                        Quality::named(Quality::FILM)?.for_frame(film.scene.frame);
                    if let Some(size) = selection
                        .size
                        .filter(|&size| same_shape(size, film.scene.frame))
                    {
                        final_quality.size = size;
                    }
                    let mut renderer = open(&gpu, &cache, film, quality)?;
                    if stopping.load(Ordering::Acquire) || super::play_stop_requested() {
                        super::release_on_exit(renderer);
                        return Ok(());
                    }
                    renderer.set_view(selection.view)?;
                    let mut actual_view = selection.view;
                    let moving_quality = {
                        let name = if live.has_distance {
                            Quality::DEFAULT
                        } else {
                            Quality::FAST_HALF
                        };
                        let mut q = Quality::named(name)?.for_frame(film.scene.frame);
                        if live.has_distance {
                            q.size = q.size.map(|side| side / 2);
                            q.samples = 1;
                        }
                        q
                    };
                    let mut moving_renderer = None;
                    let mut moving_view = RenderView::Film;

                    let frame = match placement {
                        StartAt::Initial => asked
                            .at
                            .as_deref()
                            .map(|at| resolve_moment(at, film.time))
                            .transpose()?
                            .unwrap_or(live.span.start_frame),
                        StartAt::Reload(frame) => frame,
                    };
                    let frame = live.span.playable(frame, true);
                    let drawing = Instant::now();
                    let mut picture = draw(
                        &mut renderer,
                        Job {
                            frame,
                            samples: None,
                            camera,
                            moving: false,
                            view: selection.view,
                        },
                    )?;
                    let rendered = Instant::now();
                    picture.revision = revision;
                    // Drop cached CPU/GPU meshes, BLASes, meshlets, bundles, and skins replaced
                    // or removed by this scene while keeping unchanged meshes resident.
                    if let Ok(mut kept) = cache.lock() {
                        renderer.retain_in_cache(&mut kept);
                    }
                    picture.marker =
                        initial_mark.and_then(|name| locate_marker(film, picture.job, name));
                    let shaders = renderer
                        .shaders()
                        .iter()
                        .filter_map(|(path, _)| path.strip_prefix("film/"))
                        .map(|path| folder.join(path))
                        .collect();
                    let first_picture_ms = picture.draw_ms;
                    let gpu_ms = picture.gpu_ms;
                    let ready = Opened {
                        scene: SceneInfo {
                            revision,
                            snapshot: live.snapshot.clone(),
                            made: Arc::new(live.made),
                            span: live.span,
                            time_path: live.time_path,
                            quality: quality.clone(),
                            quality_name: live.quality_name,
                            has_distance: live.has_distance,
                            shaders,
                            cache_inputs: background::Inputs::from_renderer(&renderer),
                            final_samples: final_quality.samples,
                            pose_preview: selection.pose_preview,
                            missing_edits: (!live.missing_edits.is_empty()).then(|| {
                                format!("not applied: {}", live.missing_edits.join(", "))
                            }),
                            legacy_edits_note: live.legacy_edits_note,
                            camera_slots: live.camera_slots,
                            has_cloth: film.scene.objects.iter().any(|object| {
                                matches!(
                                    &object.build,
                                    rendom_scene::Build::Mesh {
                                        cloth_setup: Some(_),
                                        ..
                                    } | rendom_scene::Build::Mesh { hang: Some(_), .. }
                                        | rendom_scene::Build::Copies { hang: Some(_), .. }
                                ) || matches!(
                                    &object.build,
                                    rendom_scene::Build::Mesh { cloth, .. }
                                        if !cloth.is_empty()
                                )
                            }),
                        },
                        picture,
                    };
                    if matches!(placement, StartAt::Reload(_)) {
                        trace::event("reload-phases", format_args!(
                            "revision={revision} prepare_ms={:.3} renderer_ms={:.3} first_picture_ms={first_picture_ms:.3} gpu_ms={gpu_ms:.3} handover_ms={:.3}",
                            trace::millis(prepared - loading),
                            trace::millis(drawing - prepared),
                            trace::millis(rendered.elapsed()),
                        ));
                    }
                    if opening.send(Ok(ready)).is_err() {
                        return Ok(());
                    }
                    while let Ok(Request { job, cancel, mark }) = requests.recv() {
                        if stopping.load(Ordering::Acquire) || super::play_stop_requested() {
                            break;
                        }
                        let marker = mark.and_then(|name| locate_marker(film, job, name));
                        let result = if let Some(cancel) = cancel {
                            (|| {
                                let intervals = crate::load::frame_tick_intervals(
                                    film.scene,
                                    film.time,
                                    [job.frame],
                                );
                                let mut renderer =
                                    rendom_render::with_moment_ticks(&intervals, || {
                                        open(&gpu, &cache, film, &final_quality)
                                    })?;
                                renderer.remember(0);
                                renderer.set_view(job.view)?;
                                let now = Instant::now();
                                let mut start = || {
                                    renderer.start_progressive(job.frame, |preview| {
                                        if cancel.load(Ordering::Acquire) || stopping.load(Ordering::Acquire) || super::play_stop_requested() {
                                            return false;
                                        }
                                        if let Some((samples, image)) = preview {
                                            return send
                                                .send(Message::Preview(Picture {
                                                    revision,
                                                    timing: None,
                                                    image,
                                                    job: Job {
                                                        frame: job.frame,
                                                        samples: Some(samples),
                                                        ..job
                                                    },
                                                    draw_ms: now.elapsed().as_secs_f64() * 1e3,
                                                    gpu_ms: 0.0,
                                                    marker: marker.clone(),
                                                    showing: false,
                                                }))
                                                .is_ok();
                                        }
                                        true
                                    })
                                };
                                let started = if let Some(camera) = job.camera {
                                    rendom_scene::with_view_camera(camera, start)
                                } else {
                                    start()
                                };
                                let result = started
                                    .and_then(|started| finish(&mut renderer, started, job, now));
                                if super::play_exiting() {
                                    super::release_on_exit(renderer);
                                } else if let Ok(mut kept) = cache.lock() {
                                    renderer.recycle(&gpu, &mut kept);
                                }
                                result
                            })()
                        } else if job.moving {
                            (|| {
                                if moving_renderer.is_none() {
                                    moving_renderer =
                                        Some(open(&gpu, &cache, film, &moving_quality)?);
                                }
                                let renderer =
                                    moving_renderer.as_mut().expect("camera preview renderer");
                                if job.view != moving_view && renderer.set_view(job.view).is_ok() {
                                    moving_view = job.view;
                                }
                                draw(
                                    renderer,
                                    Job {
                                        view: moving_view,
                                        ..job
                                    },
                                )
                            })()
                        } else {
                            (|| {
                                if job.view != actual_view {
                                    renderer.set_view(job.view)?;
                                    actual_view = job.view;
                                }
                                draw(&mut renderer, job)
                            })()
                        };
                        let result = result.map(|mut picture| {
                            picture.revision = revision;
                            picture.marker = marker;
                            picture
                        });
                        if super::play_exiting() {
                            super::release_on_exit(result);
                            break;
                        }
                        if send.send(Message::Done(result)).is_err() {
                            break;
                        }
                    }
                    if super::play_exiting() {
                        super::release_on_exit((renderer, moving_renderer));
                    } else if let Ok(mut kept) = cache.lock() {
                        renderer.recycle(&gpu, &mut kept);
                    }
                    Ok(())
                };
                if let Err(error) =
                    rendom_render::with_simulation_reference(simulation_reference, beginning)
                {
                    let _ = opening.send(Err(error));
                }
            })
            .map_err(|error| {
                Error::new(
                    Failure::Engine,
                    "play.render",
                    error.to_string(),
                    "reopen play",
                )
            })?;
        Ok(Self {
            work,
            opened,
            pictures,
            thread,
            stop,
        })
    }

    fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    fn shutdown(self) -> Result<(), Error> {
        self.request_stop();
        let Self {
            work,
            opened,
            pictures,
            thread,
            ..
        } = self;
        drop(work);
        if super::play_exiting() {
            for picture in pictures {
                super::release_on_exit(picture);
            }
            super::release_on_exit(opened);
        } else {
            drop(opened);
            drop(pictures);
        }
        thread.join().map_err(|_| shutdown_error("The render worker panicked"))
    }
}

enum StartAt {
    Initial,
    Reload(u32),
}

fn open<'a>(
    gpu: &Device,
    kept: &Mutex<Cache>,
    film: Film<'a>,
    quality: &'a Quality,
) -> Result<Renderer<'a>, Error> {
    let mut renderer = {
        let mut cache = kept.lock().map_err(|_| stopped())?;
        Renderer::new_with_cache(gpu, film, quality, &mut cache)?
    };
    renderer.set_picture_out(PictureOut::GpuImage)?;
    renderer.set_live_pace();
    Ok(renderer)
}

fn locate_marker(film: Film, job: Job, name: Arc<str>) -> Option<Marker> {
    let state = camera::frame_state(film, job.frame).ok()?;
    let bounds = camera::named_box(&state, &name).ok()?;
    Some(Marker {
        name,
        bounds,
        camera: job.camera.unwrap_or(state.camera),
    })
}

fn draw(renderer: &mut Renderer, job: Job) -> Result<Picture, Error> {
    let now = Instant::now();
    let start_trace = trace::start_profile(job.frame);
    let started = if let Some(camera) = job.camera {
        renderer.remember(0);
        rendom_scene::with_view_camera(camera, || renderer.start(job.frame))
    } else {
        renderer.start(job.frame)
    }?;
    drop(start_trace);
    let submitted = Instant::now();
    let picture = finish(renderer, started, job, now)?;
    trace::event("draw", format_args!("frame={} start_ms={:.3} finish_ms={:.3} gpu_ms={:.3}",
        job.frame, trace::millis(submitted - now), trace::millis(submitted.elapsed()), picture.gpu_ms));
    Ok(picture)
}

fn finish(
    renderer: &mut Renderer,
    started: rendom_render::Started,
    job: Job,
    now: Instant,
) -> Result<Picture, Error> {
    let (image, report) = renderer.finish_gpu_image(started)?;
    Ok(Picture {
        revision: 0,
                                                    timing: None,
        image,
        job,
        draw_ms: now.elapsed().as_secs_f64() * 1e3,
        gpu_ms: report.gpu_ms,
        marker: None,
        showing: false,
    })
}

struct Candidate {
    settings: bool,
    worker: Worker,
    changed: Vec<String>,
    stale: bool,
    window_started: Instant,
    edits: Arc<rendom_store::LiveEdits>,
    pose_preview: bool,
}

struct Pending {
    cancel: Option<Arc<AtomicBool>>,
    scheduled: Option<(u64, Instant)>,
    timing: Option<PictureTime>,
    late_until: Option<Instant>,
    delay: Duration,
    job: Job,
    cancelled: bool,
    cached_quality: Option<String>,
    uploading: bool,
    result: Option<Result<Picture, Error>>,
    began: Instant,
}

impl Pending {
    fn ready(&mut self, now: Instant) -> bool {
        if self.result.is_none() {
            return false;
        }
        let release = self.late_until.get_or_insert(now + self.delay);
        let lead = self.timing.map_or(Duration::ZERO, |timing| {
            let at_wrap = timing.slot.zip(timing.loop_len).is_some_and(|(slot, len)| slot % len == 0);
            if at_wrap { Duration::ZERO } else { Duration::from_secs_f64(0.018 / timing.speed) }
        });
        let ready = self.cancelled || (now >= *release && self.scheduled.is_none_or(|(_, date)| now + lead >= date));
        if ready && trace::enabled() && !self.cancelled {
            let finished_at = *release - self.delay;
            trace::event("ready", format_args!("frame={} request_to_ready_ms={:.3} hold_ms={:.3}",
                self.job.frame, trace::millis(finished_at - self.began), trace::millis(now - finished_at)));
        }
        ready
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.store(true, Ordering::Release);
        }
    }
}

#[derive(Default)]
struct Stats {
    draw_ms: f64,
    gpu_ms: f64,
    present_ms: f64,
    presented: u64,
    last_present: Option<Instant>,
    max_present_gap_ms: f64,
    sound_age_ms: Option<f64>,
    age_violations: u64,
    rejected: u64,
    draw_ahead_ms: f64,
    max_loop_stall_ms: f64,
    recent_stalls: std::collections::VecDeque<(Instant, f64)>,
    first_frame_ms: f64,
    reloads: u64,
    reload_errors: u64,
}

impl Stats {
    fn draw_ahead(&self) -> Duration {
        Duration::from_secs_f64(self.draw_ahead_ms.clamp(8.0, 150.0) / 1000.0)
    }

    fn observe_draw(&mut self, picture: &Picture) {
        let measure = picture.draw_ms + self.present_ms / self.presented.max(1) as f64;
        self.draw_ahead_ms = 0.85 * self.draw_ahead_ms.max(8.0) + 0.15 * measure;
    }

    fn sound_presentation(&mut self, shown: &super::present::Shown, clock: &mut PlayClock, revision: u64) -> bool {
        if shown.dropped || !shown.picture.belongs_to(revision, clock.transport_epoch) {
            self.rejected += 1;
            self.draw_ahead_ms = (self.draw_ahead_ms + 12.0).min(150.0);
            return false;
        }
        self.sound_age_ms = shown.age_ms.or(self.sound_age_ms);
        self.age_violations += u64::from(shown.age_ms.is_some_and(|age| age.abs() > AGE_LIMIT_MS));
        if let Some(timing) = shown.picture.timing
            && timing.epoch == clock.transport_epoch
            && let Some(slot) = timing.slot
        {
            clock.record_presented(slot, shown.picture.job.frame);
        }
        true
    }

    fn sound_state(&self, sound: &Sound, clock: &PlayClock, now: Instant) -> Value {
        let current_freeze = self.last_present
            .filter(|_| !clock.is_paused())
            .map_or(0.0, |last| now.saturating_duration_since(last).as_secs_f64() * 1000.0);
        let heard = sound.reading().map(|reading| reading.heard);
        let (volume, muted) = clock.monitor.unwrap_or((sound.volume, false));
        json!({
            "age_ms": self.sound_age_ms,
            "age_violations": self.age_violations,
            "freeze_ms": self.max_present_gap_ms.max(current_freeze),
            "drops": clock.dropped(),
            "volume": volume,
            "muted": muted,
            "speed": clock.speed,
            "status": sound.status().label(),
            "refused_presentations": self.rejected,
            "gaps": heard.map_or(0, |heard| heard.gaps),
            "longest_device_turn_ms": heard.map_or(0.0, |heard| heard.longest_turn.as_secs_f64() * 1000.0),
        })
    }

    fn record_loop_stall(&mut self, now: Instant, ms: f64) {
        self.max_loop_stall_ms = self.max_loop_stall_ms.max(ms);
        self.recent_stalls.push_back((now, ms));
        let cutoff = now.checked_sub(Duration::from_secs(2)).unwrap_or(now);
        while self
            .recent_stalls
            .front()
            .is_some_and(|(t, _)| *t < cutoff)
        {
            self.recent_stalls.pop_front();
        }
    }

    fn recent_max_loop_stall_ms(&self, now: Instant) -> f64 {
        let cutoff = now.checked_sub(Duration::from_secs(2)).unwrap_or(now);
        self.recent_stalls
            .iter()
            .filter(|(t, _)| *t >= cutoff)
            .map(|(_, ms)| *ms)
            .fold(0.0, f64::max)
    }
}

struct Displayed {
    picture: Picture,
    latest: Picture,
    latest_quality: String,
    queued_at: Option<(Image, (usize, usize), rendom_gpu::Viewport, u32)>,
    scene_path: String,
    size: (usize, usize),
    scale: f32,
    title: String,
    layers: Vec<Panel>,
    path: Option<CameraPath>,
    object_path: Option<ObjectPath>,
    key_track_data: Option<KeyTrackData>,
    key_track: Option<KeyTrack>,
    gizmo: Option<Gizmo>,
    inspector: Option<Inspector>,
    key_inspector: Option<KeyInspector>,
    dirty_bar: Option<DirtyBar>,
    superseded_bar: Option<SupersededBar>,
    work_bar: Option<WorkBar>,
    jobs_popover: Option<JobsPopover>,
    viewport: rendom_gpu::Viewport,
    bottom_space: u32,
    opacity: u8,
    status: Option<String>,
    quality_name: String,
}

fn build_key_track_data(
    scene: &SceneInfo,
    chosen: Option<&str>,
    selected_key: Option<usize>,
) -> Option<KeyTrackData> {
    let fps = scene.span.fps.max(1.0);
    if let Some(name) = chosen
        && let Some(obj) = scene.source().objects.iter().find(|o| o.name.as_str() == name)
    {
        let keys = obj
            .keys
            .iter()
            .enumerate()
            .map(|(index, k)| {
                let tick = k.at.resolve(&scene.time().strikes).unwrap_or(rendom_core::Tick(0));
                let frame = tick.0 as f64 * fps / rendom_core::TICKS_PER_SECOND as f64;
                TrackKey {
                    index,
                    tick,
                    frame,
                    corner: k.corner,
                }
            })
            .collect();
        return Some(KeyTrackData {
            target: TrackTarget::Object,
            name: name.to_owned(),
            keys,
        });
    }
    if selected_key.is_some()
        && let Some(shot) = scene
            .source()
            .shots
            .iter()
            .find(|s| s.name.as_str() == scene.span.name.as_str())
    {
        let keys = shot
            .camera
            .iter()
            .enumerate()
            .map(|(index, k)| {
                let tick = k.at.resolve(&scene.time().strikes).unwrap_or(rendom_core::Tick(0));
                let frame = tick.0 as f64 * fps / rendom_core::TICKS_PER_SECOND as f64;
                TrackKey {
                    index,
                    tick,
                    frame,
                    corner: k.corner,
                }
            })
            .collect();
        return Some(KeyTrackData {
            target: TrackTarget::Camera,
            name: "Camera".to_owned(),
            keys,
        });
    }
    None
}

fn object_pose_now(
    scene: &SceneInfo,
    object: &rendom_scene::Object,
    frame: u32,
) -> rendom_scene::ObjectPose {
    let tick = scene.time().rate.frame_to_tick(i64::from(frame));
    rendom_scene::authored_key_at(object, &scene.time().strikes, tick)
        .ok()
        .flatten()
        .unwrap_or(rendom_scene::ObjectPose {
            pos: object.at,
            yaw: object.yaw,
            pitch: object.pitch,
            roll: object.roll,
            scale: [1.0, 1.0, 1.0],
        })
}

impl Displayed {
    fn show(
        &mut self,
        hwnd: Option<window::Hwnd>,
        native: &mut Panels,
        presenter: &Presenter,
        timeline: &mut Timeline,
        cache: &mut Prefetch,
        scene: &SceneInfo,
        clock: &PlayClock,
        input: &mut Input,
        selection: &Selection,
        chosen: Option<&str>,
        selected_key: Option<usize>,
        dirty: bool,
        can_undo: bool,
        superseded_label: Option<&str>,
        jobs_view: &JobsView,
        jobs_open: bool,
        work_opacity: u8,
        free_badge: Option<&str>,
        mark: Option<&str>,
        status: Option<&str>,
        refining: bool,
        error: bool,
        now: Instant,
    ) -> Result<(), Error> {
        presenter.transport(clock.transport_epoch, clock.is_paused(), scene.revision);
        let size = hwnd.map_or(self.size, window::client_size_hwnd);
        if size.0 == 0 || size.1 == 0 {
            return Ok(());
        }
        self.size = size;
        let scale = hwnd.map_or(self.scale, window::scale_hwnd);
        self.scale = scale;
        self.opacity = input.opacity(
            clock.is_paused(),
            error || free_badge.is_some() || dirty || input.track_busy() || jobs_open,
            now,
        );
        self.status = status.map(str::to_owned);
        let frame = self.picture.job.frame;
        let cut = scene
            .span
            .cut_at(frame)
            .map_or(scene.span.name.as_str(), |cut| cut.name.as_str());
        let title = format!(
            "RENDOM play{} — {cut} | {frame}f | {}",
            match clock.sound_status {
                Some("loading") => " · Loading sound",
                Some("unavailable") => " · Sound unavailable",
                Some(_) => " · Sound",
                None => "",
            },
            if clock.is_paused() {
                "paused"
            } else {
                "playing"
            },
        );
        if self.title != title {
            if let Some(hwnd) = hwnd {
                window::set_title_hwnd(hwnd, &title);
            }
            self.title = title;
        }
        let quality = match self.picture.job.samples {
            Some(samples) if samples < scene.final_samples => {
                format!("final {samples}/{}", scene.final_samples)
            }
            Some(_) => Quality::FILM.into(),
            None => self.quality_name.clone(),
        };
        let selected = if selection.quality == Quality::FILM {
            selection.quality.as_str()
        } else {
            &scene.quality_name
        };
        let resolution = selection
            .size
            .filter(|&size| same_shape(size, scene.quality.size))
            .unwrap_or(scene.quality.size);
        let row_frame = if clock.is_paused() {
            clock.current_frame()
        } else {
            frame
        };
        let row_metrics =
            timeline.measure_row(scale, row_frame, scene.span.fps, selected, resolution);
        let layout = input.resolve_layout(self.size, scale, row_metrics, scene.has_distance);
        let viewport = input.viewport();
        let bottom_space = if input.fullscreen() {
            0
        } else {
            Layout::reserved(self.size, scale)
        };
        let desc = self.picture.image.desc();
        let active_mark = mark.or(chosen);
        let computed_marker = active_mark
            .filter(|name| {
                self.picture
                    .marker
                    .as_ref()
                    .is_none_or(|marker| marker.name.as_ref() != *name)
            })
            .and_then(|name| {
                locate_marker(
                    scene.snapshot.film(),
                    self.picture.job,
                    Arc::from(name),
                )
            });
        let marker_ref = computed_marker.as_ref().or(self.picture.marker.as_ref());
        let outline = marker_ref
            .filter(|marker| mark == Some(marker.name.as_ref()))
            .and_then(|marker| {
                camera::box_on_screen(
                    marker.camera,
                    marker.bounds,
                    [desc.width, desc.height],
                    (
                        self.size.0,
                        self.size.1.saturating_sub(bottom_space as usize),
                    ),
                    viewport,
                )
                .map(|bounds| (bounds, marker.name.as_ref()))
            });
        let area = (
            self.size.0,
            self.size.1.saturating_sub(bottom_space as usize),
        );
        let img_rect = camera::image_rect([desc.width, desc.height], area, viewport);
        let aspect = desc.width as f32 / desc.height as f32;
        let viewer_camera = self
            .picture
            .job
            .camera
            .or_else(|| camera::film_camera(scene.source(), scene.time(), frame).ok());
        self.path = input
            .path_visible()
            .then(|| {
                viewer_camera.and_then(|viewer| {
                    CameraPath::project(
                        scene.source(),
                        scene.time(),
                        &scene.span.name,
                        viewer,
                        img_rect,
                        aspect,
                        scale,
                    )
                })
            })
            .flatten();
        self.key_track_data = build_key_track_data(scene, chosen, selected_key);
        self.key_track = layout.zip(self.key_track_data.as_ref()).map(|(l, d)| {
            KeyTrack::build(
                l,
                input.visible_range(&scene.span),
                d,
                input.selected_track_keys(),
            )
        });
        let track_h = if self.opacity != 0 && self.key_track.is_some() {
            layout.map_or(0, |l| l.px(TRACK_HEIGHT))
        } else {
            0
        };
        self.object_path = chosen
            .and_then(|name| {
                let obj = scene.source().objects.iter().find(|o| o.name.as_str() == name)?;
                let viewer = viewer_camera?;
                ObjectPath::project(obj, scene.time(), viewer, img_rect, aspect, scale)
            });
        let mut chosen_pose = None;
        if let Some(chosen_name) = chosen {
            let object = scene
                .source()
                .objects
                .iter()
                .find(|object| object.name.as_str() == chosen_name);
            let live_pose = object.map(|obj| object_pose_now(scene, obj, frame));
            self.gizmo = object.zip(live_pose).zip(viewer_camera).and_then(
                |((obj, pose), viewer)| {
                    let selected_dot = input
                        .selected_object_key()
                        .and_then(|idx| self.object_path.as_ref().and_then(|p| p.keys.get(idx)))
                        .filter(|k| input.gizmo_mode() == super::gizmo::Mode::Move && k.frame != frame);
                    let (pivot_pos, angles, box_size) = if let Some(k) = selected_dot {
                        (
                            k.pos,
                            [k.pitch, k.roll, k.yaw],
                            [0.3, 0.3, 0.3],
                        )
                    } else {
                        (
                            pose.pos,
                            [pose.pitch, pose.roll, pose.yaw],
                            [
                                obj.size[0] * pose.scale[0],
                                obj.size[1] * pose.scale[1],
                                obj.size[2] * pose.scale[2],
                            ],
                        )
                    };
                    chosen_pose = Some((pose.pos, [pose.pitch, pose.roll, pose.yaw]));
                    let bounds = rendom_scene::WorldBox {
                        middle: pivot_pos,
                        size: box_size,
                        turn: rendom_scene::turn_from_angles(angles[2], angles[0], angles[1]),
                    };
                    Gizmo::project(
                        viewer,
                        bounds,
                        img_rect,
                        aspect,
                        scale,
                        input.gizmo_mode(),
                        angles,
                    )
                },
            );
            let show_three_axes = input.gizmo_mode() == super::gizmo::Mode::Rotate
                || chosen_pose.is_some_and(|(_, [pitch, roll, _])| pitch != 0.0 || roll != 0.0);
            let subject_rect = outline.map(|(b, _)| b).or_else(|| {
                marker_ref.and_then(|marker| {
                    camera::box_on_screen(
                        marker.camera,
                        marker.bounds,
                        [desc.width, desc.height],
                        area,
                        viewport,
                    )
                })
            });
            self.inspector = layout.map(|layout| {
                Inspector::new(
                    layout,
                    self.gizmo.as_ref().map(|gizmo| gizmo.centre),
                    subject_rect,
                    dirty,
                    can_undo,
                    show_three_axes,
                    track_h,
                    input.inspector_expanded(),
                )
            });
            self.key_inspector = None;
            self.dirty_bar = if dirty && self.inspector.is_some_and(|i| i.compact) {
                layout.map(|layout| DirtyBar::new(layout, can_undo, track_h))
            } else {
                None
            };
        } else if let Some((path, key_idx)) = self.path.as_ref().zip(selected_key)
            && let Some(key) = path.keys.get(key_idx)
        {
            let pivot = match input.key_part() {
                KeyPart::Pos => key.pos,
                KeyPart::Target => key.target,
            };
            let key_box = rendom_scene::WorldBox {
                middle: pivot,
                size: [0.3, 0.3, 0.3],
                turn: rendom_core::math::UPRIGHT,
            };
            self.gizmo = viewer_camera.and_then(|viewer| {
                Gizmo::project(
                    viewer,
                    key_box,
                    img_rect,
                    aspect,
                    scale,
                    super::gizmo::Mode::Move,
                    [0.0; 3],
                )
            });
            self.inspector = None;
            self.key_inspector = layout.map(|layout| {
                KeyInspector::new(
                    layout,
                    path,
                    self.gizmo.as_ref().map(|gizmo| gizmo.centre),
                    dirty,
                    can_undo,
                    track_h,
                )
            });
            self.dirty_bar = None;
        } else {
            self.gizmo = None;
            self.inspector = None;
            self.key_inspector = None;
            self.dirty_bar = if dirty {
                layout.map(|layout| DirtyBar::new(layout, can_undo, track_h))
            } else {
                None
            };
        }
        let has_note_below = status.is_some() || input.help || input.details;
        let avoid_right = self
            .inspector
            .map(|i| i.bounds)
            .or_else(|| self.key_inspector.map(|k| k.bounds));
        self.superseded_bar = superseded_label.and_then(|label| {
            layout.map(|l| SupersededBar::new(l, label, has_note_below, avoid_right, track_h))
        });
        let show_work = work_opacity > 0 || jobs_open;
        let work_stack_y = layout.map_or(0, |l| {
            let line_step = l.px(30.0) + l.px(6.0);
            let mut s = 0;
            if has_note_below {
                s += line_step;
            }
            if self.superseded_bar.is_some() {
                s += line_step;
            }
            s
        });
        self.work_bar = if show_work {
            layout.map(|l| {
                WorkBar::new(
                    l,
                    jobs_view.snapshot.summary_line.as_deref(),
                    jobs_view.snapshot.fault_line.as_deref(),
                    jobs_open,
                    work_stack_y,
                    track_h,
                    avoid_right,
                )
            })
        } else {
            None
        };
        self.jobs_popover = if jobs_open {
            layout.zip(self.work_bar).map(|(l, wb)| {
                let pop = JobsPopover::new(
                    l,
                    wb,
                    jobs_view,
                    input.jobs_scroll,
                    input.jobs_frozen_order(),
                );
                input.jobs_scroll = pop.scroll;
                if let Some(focused) = input.jobs_focused.as_deref()
                    && !pop.rows.iter().any(|r| r.job_id == focused)
                {
                    input.jobs_focused = None;
                }
                pop
            })
        } else {
            None
        };
        let work_bar_view = self.work_bar.map(|wb| {
            (
                wb,
                jobs_view.snapshot.summary_line.as_deref(),
                jobs_view.snapshot.fault_line.as_deref(),
                if jobs_open { 255 } else { work_opacity },
            )
        });
        let selected_key_data = self
            .path
            .as_ref()
            .zip(selected_key)
            .and_then(|(path, idx)| path.keys.get(idx));
        let bands = cache.store.bands(input.visible_range(&scene.span));
        let preview = cache.preview(scene.span.fps, now);
        let overlays = timeline.draw(
            self.size,
            scale,
            View {
                monitor: clock.monitor.map(|(v, m)| (v, m, clock.speed)),
                span: &scene.span,
                frame: if clock.is_paused() {
                    clock.current_frame()
                } else {
                    frame
                },
                cursor_frame: if clock.is_paused() {
                    clock.current_frame()
                } else {
                    frame
                },
                quality: &quality,
                draw_ms: self.picture.draw_ms,
                paused: clock.is_paused(),
                refining,
                opacity: self.opacity,
                error,
                range: input.visible_range(&scene.span),
                loop_drag: input.loop_drag(),
                pointer: input.pointer(),
                render_bands: &bands,
                preview,
                loop_range: clock.has_loop().then(|| clock.range()),
                help: input.help.then_some(window::HELP),
                status,
                details: input.details,
                free_badge,
                outline,
                camera_path: self
                    .path
                    .as_ref()
                    .map(|p| (p, selected_key, input.hovered_path_key())),
                object_path: self.object_path.as_ref().map(|p| {
                    (
                        p,
                        input.selected_object_key(),
                        input.hovered_object_key(),
                    )
                }),
                key_track: self
                    .key_track
                    .as_ref()
                    .zip(self.key_track_data.as_ref())
                    .map(|(t, d)| {
                        (
                            t,
                            d,
                            input.selected_track_keys(),
                            input.track_box(),
                            input.track_stretch(),
                            input.track_snap_x(),
                            input.track_pressed(),
                            scene.time(),
                        )
                    }),
                auto_key: input.auto_key(),
                gizmo: self
                    .gizmo
                    .as_ref()
                    .map(|gizmo| (gizmo, input.gizmo_active(gizmo))),
                inspector: self.inspector,
                key_inspector: self.key_inspector,
                dirty_bar: self.dirty_bar,
                superseded_bar: self.superseded_bar.zip(superseded_label),
                work_bar: work_bar_view,
                jobs_popover: self.jobs_popover.as_ref(),
                jobs_focused: input.jobs_focused.as_deref(),
                jobs_pressed: input.jobs_pressed(),
                selected_key: selected_key_data,
                key_part: input.key_part(),
                path_visible: input.path_visible(),
                chosen,
                chosen_pose,
                edit_mode: input.gizmo_mode(),
                dirty,
                can_undo,
                controls: Controls {
                    selected,
                    resolution,
                    pixels: input.pixels(),
                    fullscreen: input.fullscreen(),
                    view: selection.view,
                    way: scene.quality.way,
                    fluid: scene.has_distance,
                    menu: input.menu,
                    menu_scroll: input.menu_scroll,
                    hovered: input.hovered,
                    pressed: input.pressed,
                    layout,
                },
            },
        )?;
        self.layers = overlays;
        if let Some(hwnd) = hwnd {
            native.show(hwnd, &self.layers)?;
        }
        self.viewport = viewport;
        self.bottom_space = bottom_space;
        let placement = (self.size, self.viewport, self.bottom_space);
        if self
            .queued_at
            .as_ref()
            .is_none_or(|(picture, size, viewport, bottom_space)| {
                !picture.is(&self.latest.image) || (*size, *viewport, *bottom_space) != placement
            })
        {
            self.queued_at = Some((
                self.latest.image.clone(),
                self.size,
                self.viewport,
                self.bottom_space,
            ));
            presenter.submit(Present {
                submitted: trace::enabled().then(Instant::now),
                picture: self.latest.clone(),
                quality: self.latest_quality.clone(),
                size: (self.size.0 as u32, self.size.1 as u32),
                viewport: self.viewport,
                bottom_space: self.bottom_space,
            });
        }
        Ok(())
    }
}

fn script_error(error: &Error, scene: &rendom_scene::Scene, changed: &[String]) -> bool {
    error.code.starts_with("script.")
        || error.place.as_ref().is_some_and(|place| place.file.ends_with(".luau"))
        || scene.scripts.iter().any(|script| {
            error.place.as_ref().is_some_and(|place| place.file == script.file())
                || changed.iter().any(|path| Path::new(path).ends_with(script.file()))
        })
}

fn save_error(error: &Error, path: &str) -> String {
    let place = error.place.as_ref().map_or_else(
        || path.to_owned(),
        |place| format!("{}:{}", place.file, place.line),
    );
    let message = error
        .message
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    format!("{place} · {message}")
}

pub(super) fn placement_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|dir| PathBuf::from(dir).join("rendom").join("play-window.json"))
}

fn read_size(path: &Path) -> Option<(usize, usize)> {
    let size: (usize, usize) = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let (w, h, _) = window::screen();
    ((320..=w).contains(&size.0) && (180..=h).contains(&size.1)).then_some(size)
}

fn save_size(path: &Path, size: (usize, usize)) -> Result<(), Error> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(shutdown_error)?;
    }
    rendom_store::atomic_write(path, format!("[{},{}]", size.0, size.1).as_bytes())
        .map_err(shutdown_error)
}

fn cache_setup(scene: &SceneInfo, selection: &Selection, asked: &Asked) -> background::Setup {
    let (quality, quality_name) = if selection.quality == Quality::FILM {
        let mut quality = Quality::named(Quality::FILM)
            .expect("final cache quality")
            .for_frame(scene.source().frame);
        if asked.samples_explicit {
            quality.samples = asked.samples;
        }
        if let Some(size) = selection
            .size
            .filter(|&size| same_shape(size, scene.source().frame))
        {
            quality.size = size;
        }
        (quality, Quality::FILM.to_owned())
    } else {
        (scene.quality.clone(), scene.quality_name.clone())
    };
    background::Setup {
        scene_file: asked.scene.clone(),
        frames: scene.span.start_frame..scene.span.end_frame,
        foreground: (quality == scene.quality).then(|| scene.cache_inputs.clone()),
        snapshot: scene.snapshot.clone(),
        quality,
        quality_name,
        view: selection.view,
    }
}

fn selected_name(scene: &SceneInfo, name: &str) -> Result<Arc<str>, Error> {
    scene
        .source()
        .objects
        .iter()
        .any(|object| object.name.as_str() == name)
        .then(|| Arc::from(name))
        .ok_or_else(|| edit::refused(format!("No object named {name}")))
}

fn pick_on_card(
    gpu: &Device,
    cache: &Mutex<Cache>,
    film: Film<'_>,
    made: &BTreeMap<String, rendom_parts::Origin>,
    job: Job,
    point: [f32; 2],
) -> Result<Option<Arc<str>>, Error> {
    let quality = Quality {
        size: crate::commands::probe::size_of(film.scene.frame),
        samples: 1,
        ..Quality::named(Quality::DEFAULT)?
    };
    let mut renderer = {
        let mut kept = cache.lock().map_err(|_| stopped())?;
        if super::play_stop_requested() {
            return Err(stopped());
        }
        Renderer::new_with_cache(gpu, film, &quality, &mut kept)?
    };
    if super::play_exiting() {
        super::release_on_exit(renderer);
        return Err(stopped());
    }
    let started = if let Some(camera) = job.camera {
        rendom_scene::with_view_camera(camera, || renderer.start(job.frame))
    } else {
        renderer.start(job.frame)
    }?;
    let drawn = renderer.finish(started)?;
    if super::play_exiting() {
        super::release_on_exit(renderer);
    } else if let Ok(mut kept) = cache.lock() {
        renderer.recycle(gpu, &mut kept);
    }
    let cell = |value: f32, size: u32| ((value * size as f32) as u32).min(size - 1);
    let [width, height] = quality.size;
    let index = (cell(point[1], height) * width + cell(point[0], width)) as usize;
    let [id, _] = crate::commands::probe::pick_id(&drawn.frame, index)?;
    if id == 0 {
        return Ok(None);
    }
    let Some(object) = film.scene.objects.iter().find(|object| object.id().0 == id) else {
        return Ok(None);
    };
    let name = object.name.as_str();
    Ok(Some(Arc::from(made.get(name).map_or(name, |origin| &origin.object))))
}

struct ResolvedObjectEdit {
    action: Option<EditAction>,
    next_choice: Option<Option<Arc<str>>>,
    notice: Option<String>,
}

fn describe_superseded_action(entry: &rendom_store::SupersededEdit) -> String {
    let by = entry.their_by.as_str();
    let (entity, rest) = match entry.field.split_once('.') {
        Some((e, r)) => (e, Some(r)),
        None => (entry.field.as_str(), None),
    };
    if entry.their_value.is_none() && rest.is_none() {
        return format!("{by} deleted {entity}");
    }
    match rest {
        None => format!("{by} changed {entity}"),
        Some("at" | "pos") => format!("{by} moved {entity}"),
        Some("yaw" | "pitch" | "roll" | "turn") => format!("{by} turned {entity}"),
        Some("size" | "scale") => format!("{by} scaled {entity}"),
        Some("look") => format!("{by} coloured {entity}"),
        Some(r) if r.contains("colour") || r.contains("color") => format!("{by} coloured {entity}"),
        Some("hidden") => {
            if entry.their_value.as_ref().and_then(Value::as_bool) == Some(false) {
                format!("{by} showed {entity}")
            } else {
                format!("{by} hid {entity}")
            }
        }
        Some(r) if r == "keys" || r.starts_with("keys@") => {
            if entry.mine_value.is_none() {
                format!("{by} added keys to {entity}")
            } else {
                format!("{by} changed keys on {entity}")
            }
        }
        Some(r) if r.starts_with("camera") => format!("{by} moved camera"),
        Some(_) => format!("{by} changed {entity}"),
    }
}

fn superseded_bar_label(superseded: &[rendom_store::SupersededEdit]) -> Option<String> {
    let first = superseded.first()?;
    let primary = describe_superseded_action(first);
    if superseded.len() == 1 {
        Some(primary)
    } else {
        Some(format!("{primary} (+{})", superseded.len() - 1))
    }
}

fn resolve_object_edit(
    req: &ObjectEditRequest,
    scene: &SceneInfo,
    chosen: Option<&str>,
) -> Result<ResolvedObjectEdit, Error> {
    match req {
        ObjectEditRequest::Drop => {
            let name = chosen.ok_or_else(|| edit::refused("Choose a thing first"))?;
            let dz = edit::ground_snap_dz(scene.source(), name)?;
            if dz.abs() < 1e-4 {
                Ok(ResolvedObjectEdit {
                    action: None,
                    next_choice: None,
                    notice: Some(format!("{name} is already on ground")),
                })
            } else {
                Ok(ResolvedObjectEdit {
                    action: Some(EditAction::Move([0.0, 0.0, dz])),
                    next_choice: None,
                    notice: None,
                })
            }
        }
        ObjectEditRequest::Duplicate(custom) => {
            let source = chosen.ok_or_else(|| edit::refused("Choose a thing first"))?;
            let new_name = custom
                .clone()
                .unwrap_or_else(|| edit::next_copy_name(scene.source(), source));
            let dx = scene
                .source()
                .objects
                .iter()
                .find(|o| o.name.as_str() == source)
                .map_or(0.6, |o| f64::from(o.size[0]).max(0.4) * 1.25);
            let action = EditAction::Duplicate {
                source: source.to_owned(),
                new_name: new_name.clone(),
                offset: Some([dx, 0.0, 0.0]),
            };
            Ok(ResolvedObjectEdit {
                action: Some(action),
                next_choice: Some(Some(Arc::from(new_name.as_str()))),
                notice: None,
            })
        }
        ObjectEditRequest::Hide => {
            let name = chosen.ok_or_else(|| edit::refused("Choose a thing first"))?;
            Ok(ResolvedObjectEdit {
                action: Some(EditAction::Hide {
                    name: name.to_owned(),
                    hidden: true,
                }),
                next_choice: Some(None),
                notice: Some(format!("Hid {name} · Alt+H shows all")),
            })
        }
        ObjectEditRequest::Unhide(name) => {
            if !scene.source().objects.iter().any(|o| o.name.as_str() == name) {
                return Err(edit::refused(format!("No object named {name}")));
            }
            Ok(ResolvedObjectEdit {
                action: Some(EditAction::Hide {
                    name: name.clone(),
                    hidden: false,
                }),
                next_choice: Some(Some(Arc::from(name.as_str()))),
                notice: Some(format!("Showed {name}")),
            })
        }
        ObjectEditRequest::UnhideAll => {
            let names: Vec<String> = scene
                .source()
                .objects
                .iter()
                .filter(|o| o.hidden)
                .map(|o| o.name.as_str().to_owned())
                .collect();
            if names.is_empty() {
                Ok(ResolvedObjectEdit {
                    action: None,
                    next_choice: None,
                    notice: Some("No hidden objects".into()),
                })
            } else {
                let msg = if names.len() == 1 {
                    format!("Showed {}", names[0])
                } else {
                    format!("Showed {} hidden", names.len())
                };
                Ok(ResolvedObjectEdit {
                    action: Some(EditAction::UnhideAll(names)),
                    next_choice: None,
                    notice: Some(msg),
                })
            }
        }
        ObjectEditRequest::Delete => {
            let name = chosen.ok_or_else(|| edit::refused("Choose a thing first"))?;
            Ok(ResolvedObjectEdit {
                action: Some(EditAction::Delete(name.to_owned())),
                next_choice: Some(None),
                notice: Some(format!("Deleted {name} · Ctrl+Z to undo")),
            })
        }
    }
}

fn from_kept(image: Image, job: Job, form: Form, revision: u64) -> Picture {
    Picture {
        revision,
        image,
        timing: None,
        job,
        draw_ms: 0.0,
        gpu_ms: 0.0,
        marker: None,
        showing: form == Form::Showing,
    }
}

pub(super) fn execute(asked: Asked) -> Result<(Value, Vec<String>), Error> {
    let _stop = PlayStopGuard::install();
    let software = SoftwareBeat::from_env()?;
    let software_hz = software.as_ref().map(SoftwareBeat::hz);
    let composition_before = (software.is_none()
        && std::env::var_os("RENDOM_PLAY_REQUIRE_COMPOSITION").is_some())
        .then(|| window::check_composition("before"))
        .transpose()?;
    rendom_scene::keep_tables();
    let (mut together, initial_json) =
        TogetherWorker::start(asked.scene.clone(), asked.time.clone())?;
    let mut confirmed_edits = together.view.edits.clone();
    let mut gizmo_hold = GizmoHold::new(asked.scene.clone());
    let mut selection = Selection {
        quality: asked.quality.clone(),
        size: None,
        paused: asked.paused,
        view: RenderView::Film,
        edits: edit::Commands::default(),
        live_edits: together.view.edits.clone(),
        overlaid_json: initial_json,
        required_edit: None,
        pose_preview: false,
    };
    let mut chosen: Option<Arc<str>> = None;
    let mut deferred_choice = None;
    let mut pick = None;
    let live = load_live(&asked, &selection)?;
    if let Some(at) = &asked.at {
        resolve_moment(at, live.snapshot.film().time)?;
    }
    let mut sound = Sound::open(&asked);
    let mut port_note = None;
    let mut control = match Server::bind(asked.port) {
        Ok(server) => Some(server),
        Err(error) => {
            log("play", error.message);
            port_note = Some(format!(
                "Port {} is unavailable · open with rendom play --port {}",
                asked.port,
                if asked.port == u16::MAX {
                    super::control::DEFAULT_PORT
                } else {
                    asked.port + 1
                }
            ));
            None
        }
    };
    let [width, height] = live.quality.size;
    window::prepare();
    let window_config = (software.is_none() && !asked.once && asked.seconds.is_none())
        .then(placement_path)
        .flatten();
    let (win_w, win_h) = window_config
        .as_deref()
        .and_then(read_size)
        .unwrap_or_else(|| initial_window_size([width, height]));
    let gpu = Arc::new(
        Device::new(DeviceOptions {
            present: software.is_none(),
            ..Default::default()
        })
        .map_err(rendom_render::error::of_card)?,
    );
    let card_info = gpu.info().clone();
    log(
        "gpu",
        format!("{}, driver {}", card_info.name, card_info.driver),
    );
    let (mut window, _live_hook, output, present_mode_name) = if let Some(beat) = software {
        (None, None, Output::Software(beat), "software")
    } else {
        let mut opened = Window::new(
            "RENDOM play",
            win_w,
            win_h,
            WindowOptions {
                resize: true,
                scale_mode: ScaleMode::AspectRatioStretch,
                ..WindowOptions::default()
            },
        )
        .map_err(|error| Error::new(
            Failure::Engine,
            "play.window",
            format!("could not open playback window: {error}"),
            "run in an interactive desktop session",
        ))?;
        opened.set_target_fps(0);
        opened.set_key_repeat_delay(0.3);
        opened.set_key_repeat_rate(1.0 / 24.0);
        let hook = window::LiveSubclass::install(&opened);
        let (w, h) = window::client_size(&opened);
        let swapchain = gpu
            .swapchain(&opened, w as u32, h as u32, asked.uncapped)
            .map_err(rendom_render::error::of_card)?;
        let mode = swapchain.present_mode_name();
        (Some(opened), Some(hook), Output::Window(swapchain), mode)
    };
    let hwnd = window.as_ref().map(window::hwnd);
    let (w, h) = window.as_ref().map_or((win_w, win_h), window::client_size);
    let presenter = Presenter::new(output, sound.as_ref().map(|s| Arc::clone(&s.monitor)))?;
    let cache = Arc::new(Mutex::new(Cache::new()));
    let asked = Arc::new(asked);
    let mut worker = Worker::start(
        gpu.clone(),
        cache.clone(),
        asked.clone(),
        selection.clone(),
        StartAt::Initial,
        None,
        None,
        None,
        Some(live),
    )?;
    let opened = loop {
        if let Some(window) = &mut window {
            window.update();
        }
        if window.as_ref().is_some_and(|window| !window.is_open()) || super::play_stop_requested() {
            presenter.request_stop();
            worker.shutdown()?;
            return Ok((json!({"shown": 0, "dropped": 0}), vec![]));
        }
        match worker.opened.recv_timeout(WAIT_STEP) {
            Ok(result) => break result?,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(stopped()),
            Err(mpsc::RecvTimeoutError::Timeout) => (),
        }
    };
    let mut scene = opened.scene;
    let asked_for_fast = asked.quality_explicit
        && matches!(asked.quality.as_str(), Quality::FAST | Quality::FAST_HALF);
    if scene.has_distance
        && scene.quality_name == Quality::DEFAULT
        && selection.quality != Quality::DEFAULT
    {
        log("play", FAST_NEEDS_MODELS);
    }
    together.follow_files(scene.watch_paths());
    let mut displayed = Displayed {
        picture: opened.picture.clone(),
        latest: opened.picture,
        latest_quality: scene.quality_name.clone(),
        queued_at: None,
        scene_path: shown(&asked.scene),
        layers: Vec::new(),
        path: None,
        object_path: None,
        key_track_data: None,
        key_track: None,
        gizmo: None,
        inspector: None,
        key_inspector: None,
        dirty_bar: None,
        superseded_bar: None,
        work_bar: None,
        jobs_popover: None,
        viewport: rendom_gpu::Viewport::Fit,
        bottom_space: 0,
        size: (w, h),
        scale: window.as_ref().map_or(1.0, window::scale),
        title: String::new(),
        opacity: 0,
        status: None,
        quality_name: scene.quality_name.clone(),
    };
    let now = Instant::now();
    let mut clock = PlayClock::new(
        scene.span.start_frame,
        scene.span.len(),
        scene.span.fps,
        !asked.once,
        asked.seconds.map(Duration::from_secs_f64),
        now,
    );
    clock.seek(displayed.picture.job.frame, now);
    clock.set_paused(asked.paused, now);
    clock.monitor = sound.as_ref().map(|s| (s.volume, false));
    clock.sound_status = sound.as_ref().map(|s| s.status().label());
    let mut input = Input::new(now);
    let mut windowed_size = (w, h);
    let mut timeline = Timeline::default();
    let mut prefetch = Prefetch::new(now);
    prefetch.setup(cache_setup(&scene, &selection, &asked), false, now);
    if displayed.picture.job.camera.is_none()
        && displayed.picture.draw_ms > 0.0
        && prefetch.allows_samples(displayed.picture.job.samples)
    {
        prefetch.capture(
            displayed.picture.job.frame,
            displayed.picture.image.clone(),
        );
    }
    let mut cache_hits = 0u64;
    let mut native = Panels::default();
    let mut stats = Stats::default();
    let planted_late = std::env::var_os("RENDOM_SOUND_NULL").is_some()
        && std::env::var_os("RENDOM_SOUND_TEST_LATE").is_some();
    let delay = |slot: Option<u64>| {
        if planted_late && slot.is_some_and(|slot| slot % 10 == 9) {
            Duration::from_millis(80)
        } else {
            Duration::ZERO
        }
    };
    let mut candidate: Option<Candidate> = None;
    let mut reload_names = Vec::new();
    let mut settings_pending = false;
    let mut status = None;
    let mut script_status = None;
    let mut save_failed: Option<String> = None;
    let mut pending: Option<Pending> = None;
    let mut draining = Vec::new();
    let mut drain_error = None;
    let mut seek = false;
    let mut clean = false;
    let mut replies: Vec<Reply> = Vec::new();
    let mut next_control_id: u64 = 1;
    let mut pending_control: BTreeMap<u64, Reply> = BTreeMap::new();
    let mut free: Option<FreeCamera> = None;
    let mut mark: Option<Arc<str>> = None;
    let mut note: Option<Note> = None;
    let mut play_end = None;
    let mut last_input = now;
    let mut was_moving = false;
    let mut scrub_until = None;
    let mut drag_edit = false;
    let mut selected_key: Option<usize> = None;
    let mut drag_key_origin: Option<([f32; 3], [f32; 3])> = None;
    let mut drag_obj_key_origin: Option<(rendom_core::Tick, rendom_scene::ObjectPose, bool)> = None;
    let mut simulation_reference = None;
    let mut jobs_feed = JobsFeed::start(&asked.scene);
    let mut jobs_open = false;
    let mut work_was_visible = !jobs_feed.view.snapshot.is_healthy_idle();
    let mut work_idle_since: Option<Instant> = None;
    let mut local_render_job_active = false;
    let mut local_reload_job_active = false;
    let fast_note = (asked_for_fast && scene.has_distance).then_some(FAST_NEEDS_MODELS);
    let mut camera_notice =
        fast_note.map(|note| (note.to_owned(), now + Duration::from_millis(INFORMATION_MS)));

    let window_result = run_window(|| {
    displayed.show(
        hwnd,
        &mut native,
        &presenter,
        &mut timeline,
        &mut prefetch,
        &scene,
        &clock,
        &mut input,
        &selection,
        chosen.as_deref(),
        selected_key,
        together.view.dirty,
        together.view.can_undo,
        superseded_bar_label(&together.view.superseded).as_deref(),
        &jobs_feed.view,
        jobs_open,
        if work_was_visible { 255 } else { 0 },
        None,
        None,
        fast_note,
        false,
        false,
        now,
    )?;
    stats.first_frame_ms = displayed.picture.draw_ms;
    stats.draw_ms = displayed.picture.draw_ms;
    stats.gpu_ms = displayed.picture.gpu_ms;
    loop {
        keep_error(&mut drain_error, join_play_work(&mut draining, false));
        let loop_began = Instant::now();
        let previous_sound_status = clock.sound_status;
        presenter.transport(clock.transport_epoch, clock.is_paused(), scene.revision);
        if stats.presented != 0
            && let Some(sound) = &mut sound
        {
            sound.sync(&mut clock);
        }
        let mut live_error: Option<Error> = None;
        let mut live_window_event = |resized| {
            let Some(hwnd) = hwnd else { return };
            if live_error.is_some() || super::play_stop_requested() {
                return;
            }
            let now = Instant::now();
            let mut picture_changed = false;
            while let Ok(result) = presenter.shown.try_recv() {
                match result {
                    Ok(shown) => {
                        if !stats.sound_presentation(&shown, &mut clock, scene.revision) {
                            continue;
                        }
                        stats.present_ms += shown.elapsed_ms;
                        stats.presented += 1;
                        if let Some(last) = stats.last_present.replace(shown.at) {
                            if !clock.is_paused() {
                                stats.max_present_gap_ms = stats
                                    .max_present_gap_ms
                                    .max((shown.at - last).as_secs_f64() * 1000.0);
                            }
                        } else {
                            clock.mark_first_shown(shown.at);
                        }
                        if let Some(sound) = &sound {
                            sound.shown(shown.picture.job.frame, shown.picture.timing, shown.age_ms);
                        }
                        displayed.picture = shown.picture;
                        displayed.quality_name = shown.quality;
                        picture_changed = true;
                    }
                    Err(error) => {
                        live_error = Some(error);
                        return;
                    }
                }
            }
            if let Some(wait) = &mut pending {
                if wait.result.is_none() && !wait.uploading {
                    match worker.pictures.try_recv() {
                        Ok(Message::Preview(picture)) if !wait.cancelled => {
                            displayed.latest = picture;
                            displayed.latest_quality = Quality::FILM.into();
                        }
                        Ok(Message::Preview(_)) | Err(mpsc::TryRecvError::Empty) => (),
                        Ok(Message::Done(result)) => wait.result = Some(result),
                        Err(mpsc::TryRecvError::Disconnected) => {
                            wait.result = Some(Err(stopped()))
                        }
                    }
                }
                if wait.ready(now) {
                    let mut past = pending.take().expect("frame request");
                    let result = past.result.take().expect("rendered frame");
                    if !past.cancelled {
                        if let Ok(mut picture) = result {
                            picture.timing = past.timing;
                            if picture.timing.is_some() { stats.observe_draw(&picture); }
                            stats.draw_ms += picture.draw_ms;
                            stats.gpu_ms += picture.gpu_ms;
                            if let Some((slot, _)) = past.scheduled
                                && past.timing.is_none()
                            {
                                clock.record_shown(slot, picture.job.frame);
                            }
                            displayed.latest_quality =
                                past.cached_quality.take().unwrap_or_else(|| {
                                    if picture.job.samples.is_some() {
                                        Quality::FILM.into()
                                    } else {
                                        scene.quality_name.clone()
                                    }
                                });
                            displayed.latest = picture;
                            picture_changed = true;
                        }
                    }
                }
            }
            if pending.is_none() && stats.presented != 0 && !clock.is_paused() && status.is_none() {
                if let NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    ..
                } = if sound.is_some() {
                    clock.next_action_at(now, now + stats.draw_ahead())
                } else {
                    clock.next_action(now)
                }
                {
                    let frame = scene.span.playable(frame, false);
                    let job = Job {
                        frame,
                        samples: None,
                        camera: free.as_ref().map(FreeCamera::view),
                        moving: false,
                        view: selection.view,
                    };
                    if worker
                        .work
                        .send(Request {
                            job,
                            cancel: None,
                            mark: mark.clone(),
                        })
                        .is_ok()
                    {
                        if sound.is_some() {
                            clock.requested(slot);
                        }
                        pending = Some(Pending {
                            cancel: None,
                            scheduled: Some((slot, present_at)),
                            timing: sound.as_ref().map(|sound| sound.picture_time(&clock, Some(slot), job.frame)),
                            late_until: None,
                            delay: delay(Some(slot)),
                            job,
                            cancelled: false,
                            cached_quality: None,
                            uploading: false,
                            result: None,
                            began: now,
                        });
                    }
                }
            }
            let live_size = window::client_size_hwnd(hwnd);
            let live_scale = window::scale_hwnd(hwnd);
            if live_size.0 > 0
                && live_size.1 > 0
                && (resized
                    || picture_changed
                    || live_size != displayed.size
                    || (live_scale - displayed.scale).abs() > 0.001)
            {
                let has_error = status.is_some()
                    || script_status.is_some()
                    || save_failed.is_some()
                    || port_note.is_some()
                    || scene.missing_edits.is_some();
                let line = status
                    .as_deref()
                    .or(script_status.as_deref())
                    .or(save_failed.as_deref())
                    .or(port_note.as_deref())
                    .or(scene.missing_edits.as_deref())
                    .or(note.as_ref().map(|note| note.text.as_str()));
                if let Err(error) = displayed.show(
                    Some(hwnd),
                    &mut native,
                    &presenter,
                    &mut timeline,
                    &mut prefetch,
                    &scene,
                    &clock,
                    &mut input,
                    &selection,
                    chosen.as_deref(),
                    selected_key,
                    together.view.dirty,
                    together.view.can_undo,
                    superseded_bar_label(&together.view.superseded).as_deref(),
                    &jobs_feed.view,
                    jobs_open,
                    if !jobs_feed.view.snapshot.is_healthy_idle() || jobs_open {
                        255
                    } else {
                        0
                    },
                    free.as_ref().map(|camera| camera.speed_feedback(now)).as_deref(),
                    mark.as_deref(),
                    line,
                    clean,
                    has_error,
                    now,
                ) {
                    live_error = Some(error);
                }
            }
        };
        if let Some(window) = &mut window {
            window::poll_events(window, &mut live_window_event);
        }
        if let Some(error) = live_error {
            return Err(error);
        }
        let now = Instant::now();
        let mut picture_changed = false;
        while let Ok(result) = presenter.shown.try_recv() {
            let shown = result?;
            if !stats.sound_presentation(&shown, &mut clock, scene.revision) {
                continue;
            }
            stats.present_ms += shown.elapsed_ms;
            stats.presented += 1;
            if let Some(last) = stats.last_present.replace(shown.at) {
                if !clock.is_paused() {
                    stats.max_present_gap_ms = stats
                        .max_present_gap_ms
                        .max((shown.at - last).as_secs_f64() * 1000.0);
                }
            } else {
                clock.mark_first_shown(shown.at);
                log(
                    "play",
                    format!(
                        "first frame {} in {:.1} ms (gpu {:.1} ms, present {:.2} ms)",
                        shown.picture.job.frame,
                        shown.picture.draw_ms,
                        shown.picture.gpu_ms,
                        shown.elapsed_ms
                    ),
                );
            }
            if let Some(sound) = &sound {
                sound.shown(shown.picture.job.frame, shown.picture.timing, shown.age_ms);
            }
            displayed.picture = shown.picture;
            displayed.quality_name = shown.quality;
            picture_changed = true;
        }
        let was_paused = clock.is_paused();
        let selected_quality = if scene.has_distance && selection.quality == Quality::FAST {
            Quality::DEFAULT
        } else {
            selection.quality.as_str()
        };
        let resolution = selection
            .size
            .filter(|&size| same_shape(size, scene.quality.size))
            .unwrap_or(scene.quality.size);
        let row_frame = if clock.is_paused() {
            clock.current_frame()
        } else {
            displayed.picture.job.frame
        };
        let scale = window.as_ref().map_or(1.0, window::scale);
        let row_metrics = timeline.measure_row(
            scale,
            row_frame,
            scene.span.fps,
            selected_quality,
            resolution,
        );
        let selected_key_vfov = displayed
            .path
            .as_ref()
            .zip(selected_key)
            .and_then(|(path, idx)| path.keys.get(idx))
            .map(|k| k.vfov);
        let change = input.poll(
            window.as_mut(),
            &mut clock,
            &scene.span,
            scene.quality.size,
            scene.has_distance,
            status.is_some()
                || script_status.is_some()
                || save_failed.is_some()
                || port_note.is_some()
                || scene.missing_edits.is_some()
                || together.view.dirty
                || drag_edit
                || selected_key.is_some()
                || input.track_busy(),
            displayed.picture.job.frame,
            [
                displayed.picture.image.desc().width,
                displayed.picture.image.desc().height,
            ],
            displayed.gizmo.as_ref(),
            displayed.inspector,
            displayed.path.as_ref(),
            displayed.object_path.as_ref(),
            displayed
                .key_track
                .as_ref()
                .zip(displayed.key_track_data.as_ref()),
            displayed.key_inspector,
            displayed.dirty_bar,
            displayed.superseded_bar,
            displayed.work_bar,
            displayed.jobs_popover.as_ref(),
            selected_key_vfov,
            row_metrics,
            scene.time(),
            free.is_some(),
            now,
        );
        let client = window.as_ref().map_or((w, h), window::client_size);
        if !input.fullscreen() && client.0 >= 320 && client.1 >= 180 {
            windowed_size = client;
        }
        if change.quit {
            break;
        }
        let mut repaint = change.redraw || picture_changed || previous_sound_status != clock.sound_status;
        if let Some(job_act) = change.jobs_action {
            match job_act {
                JobsUiAction::TogglePopover => {
                    jobs_open = !jobs_open;
                    input.jobs_scroll = 0;
                    if !jobs_open {
                        input.jobs_focused = None;
                    }
                    repaint = true;
                }
                JobsUiAction::ClosePopover => {
                    if jobs_open {
                        jobs_open = false;
                        input.jobs_scroll = 0;
                        input.jobs_focused = None;
                        repaint = true;
                    }
                }
                JobsUiAction::First(id) => {
                    jobs_feed.first_job(id, None);
                    repaint = true;
                }
                JobsUiAction::Stop(id) => {
                    jobs_feed.stop_job(id, None);
                    repaint = true;
                }
            }
        }
        let layout = input.layout();
        prefetch.set_showing_size(
            scene.quality.size,
            [
                client.0 as u32,
                (client.1 as u32).saturating_sub(displayed.bottom_space).max(1),
            ],
        );
        presenter.transport(clock.transport_epoch, clock.is_paused(), scene.revision);
        if let Some(sound) = &mut sound {
            sound.sync(&mut clock);
        }
        if change.owner || change.seek {
            prefetch.activity(now, change.scrubbing || change.seek || !clock.is_paused());
        }
        repaint |= prefetch.hover(input.timeline_hover(&scene.span, layout), now);
        let (ready, uploaded) = prefetch.poll(clock.current_frame());
        repaint |= ready;
        if let Some((frame, result)) = uploaded
            && let Some(wait) = &mut pending
            && wait.uploading
            && wait.job.frame == frame
        {
            wait.uploading = false;
            if result.is_err() && !wait.cancelled {
                // A stale inventory, corrupt file, or failed upload falls back to the renderer.
                cache_hits = cache_hits.saturating_sub(1);
                worker.work.send(Request {
                    job: wait.job,
                    cancel: wait.cancel.clone(),
                    mark: mark.clone(),
                }).map_err(|_| stopped())?;
            } else {
                wait.result = Some(result.and_then(|picture| {
                    wait.cached_quality = Some(picture.quality);
                    match picture.image {
                        Location::Card(image) => Ok(from_kept(image, wait.job, picture.form, scene.revision)),
                        Location::Memory(_) => Err(stopped()),
                    }
                }));
            }
        }
        if picture_changed && !clock.is_paused() {
            repaint |= input.ruler_action(
                RulerAction::Follow(displayed.picture.job.frame),
                &scene.span,
                layout,
            );
        }
        let mut cancel = change.cancel_clean;
        let mut supersede = change.seek && !change.scrubbing;
        if change.scrubbing && change.seek {
            scrub_until = Some(now + Duration::from_millis(150));
        } else if scrub_until.is_some_and(|until| now >= until) {
            scrub_until = None;
            if clock.is_paused() {
                seek = true;
            }
        }
        let scrubbing = scrub_until.is_some();
        seek |= change.seek;
        if change.owner {
            if let Some(camera) = &mut free {
                camera.interrupt();
            }
            note = None;
        }
        if change.gizmo.is_some() {
            pick = None;
        }
        if let Some(point) = change.pick
            && displayed.picture.belongs_to(scene.revision, clock.transport_epoch)
        {
            let snapshot = scene.snapshot.clone();
            let made = scene.made.clone();
            let gpu = gpu.clone();
            let cache = cache.clone();
            let job = displayed.picture.job;
            let (send, receive) = mpsc::sync_channel(1);
            draining.push(std::thread::spawn(move || {
                let _ = send.send(pick_on_card(
                    &gpu, &cache, snapshot.film(), &made, job, point,
                ));
                super::release_on_exit(snapshot);
                Ok(())
            }));
            pick = Some((scene.revision, clock.transport_epoch, job.frame, receive));
        }
        if let Some(next_key) = change.select_key {
            selected_key = next_key;
            if selected_key.is_some() {
                chosen = None;
                mark = None;
            }
            repaint = true;
        }
        if pick.as_ref().is_some_and(|(revision, epoch, frame, _)| {
            *revision != scene.revision || *epoch != clock.transport_epoch
                || *frame != displayed.picture.job.frame
                || !displayed.picture.belongs_to(*revision, *epoch)
        }) {
            pick = None;
        }
        if let Some(result) = pick.as_ref().and_then(|(_, _, _, pending)| pending.try_recv().ok()) {
            pick = None;
            match result {
                Ok(name) => {
                    if chosen != name {
                        input.set_selected_object_key(None);
                        input.set_selected_track_keys(Vec::new());
                        input.set_inspector_expanded(false);
                    }
                    chosen = name.clone();
                    mark = name;
                    selected_key = None;
                    repaint = true;
                }
                Err(error) => {
                    camera_notice =
                        Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                }
            }
        }
        if let Some(event) = change.lens_edit
            && let Some(key_idx) = selected_key
        {
            let (preview, vfov) = match event {
                LensEvent::Preview(v) => (true, v),
                LensEvent::Commit(v) => (false, v),
            };
            match scene.camera_slots.resolve(&scene.span.name, key_idx) {
                Ok(slot) => {
                    let action = EditAction::CameraKey {
                        shot: scene.span.name.clone(),
                        index: slot,
                        field: CameraField::Vfov(vfov),
                    };
                    if preview {
                        if !drag_edit {
                            simulation_reference = Some(scene.snapshot.shared_scene());
                            prefetch.stale(now);
                        }
                        drag_edit = true;
                        together.queue_preview(None, action, None);
                    } else {
                        together.clear_preview();
                        drag_edit = false;
                        simulation_reference = None;
                        save_failed = None;
                        together.send_action(None, action, None, None, None, None);
                    }
                    repaint = true;
                    cancel = true;
                }
                Err(error) => {
                    camera_notice =
                        Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                }
            }
        }
        if let Some(event) = change.gizmo {
            let (preview, action) = match event {
                GizmoEvent::Preview(action) => (true, action),
                GizmoEvent::Commit(action) => (false, action),
            };
            let mut key_recorded_toast: Option<String> = None;
            let resolved_action: Result<Option<EditAction>, Error> =
                if chosen.is_none() && let Some(key_idx) = selected_key {
                    match action {
                        Some(EditAction::Move([dx, dy, dz])) => {
                            let origin = drag_key_origin.or_else(|| {
                                displayed
                                    .path
                                    .as_ref()
                                    .and_then(|p| p.keys.get(key_idx))
                                    .map(|k| (k.pos, k.target))
                            });
                            if preview && drag_key_origin.is_none() {
                                drag_key_origin = origin;
                            }
                            if let Some((pos, target)) = origin {
                                scene.camera_slots.resolve(&scene.span.name, key_idx).map(
                                    |slot| {
                                        let field = match input.key_part() {
                                            KeyPart::Pos => CameraField::Pos([
                                                f64::from(pos[0]) + dx,
                                                f64::from(pos[1]) + dy,
                                                f64::from(pos[2]) + dz,
                                            ]),
                                            KeyPart::Target => CameraField::Target([
                                                f64::from(target[0]) + dx,
                                                f64::from(target[1]) + dy,
                                                f64::from(target[2]) + dz,
                                            ]),
                                        };
                                        Some(EditAction::CameraKey {
                                            shot: scene.span.name.clone(),
                                            index: slot,
                                            field,
                                        })
                                    },
                                )
                            } else {
                                Ok(None)
                            }
                        }
                        _ => Ok(None),
                    }
                } else if let Some(obj_name) = chosen.as_deref()
                    && let Some(obj) = scene.source().objects.iter().find(|o| o.name.as_str() == obj_name)
                    && (input.auto_key()
                        || input
                            .selected_object_key()
                            .and_then(|idx| displayed.object_path.as_ref().and_then(|p| p.keys.get(idx)))
                            .is_some_and(|k| {
                                input.gizmo_mode() == super::gizmo::Mode::Move
                                    && k.frame != displayed.picture.job.frame
                            }))
                {
                    let origin = drag_obj_key_origin.unwrap_or_else(|| {
                        let dot_key = input
                            .selected_object_key()
                            .and_then(|idx| displayed.object_path.as_ref().and_then(|p| p.keys.get(idx)))
                            .filter(|k| {
                                input.gizmo_mode() == super::gizmo::Mode::Move
                                    && k.frame != displayed.picture.job.frame
                            });
                        if let Some(k) = dot_key {
                            (
                                k.tick,
                                rendom_scene::ObjectPose {
                                    pos: k.pos,
                                    yaw: k.yaw,
                                    pitch: k.pitch,
                                    roll: k.roll,
                                    scale: k.scale,
                                },
                                true,
                            )
                        } else {
                            let cur_frame = displayed.picture.job.frame;
                            let tick = scene.time().rate.frame_to_tick(i64::from(cur_frame));
                            let existed = obj.keys.iter().any(|k| {
                                k.at.resolve(&scene.time().strikes)
                                    .is_ok_and(|t| (t.0 - tick.0).abs() <= 1)
                            });
                            (tick, object_pose_now(&scene, obj, cur_frame), existed)
                        }
                    });
                    if preview && drag_obj_key_origin.is_none() {
                        drag_obj_key_origin = Some(origin);
                    }
                    let (target_tick, mut pose, existed) = origin;
                    let applied = match action {
                        Some(EditAction::Move([dx, dy, dz])) => {
                            pose.pos[0] += dx as f32;
                            pose.pos[1] += dy as f32;
                            pose.pos[2] += dz as f32;
                            true
                        }
                        Some(EditAction::Turn { degrees, axis }) => {
                            match axis {
                                0 => pose.pitch = degrees as f32,
                                1 => pose.roll = degrees as f32,
                                _ => pose.yaw = degrees as f32,
                            }
                            true
                        }
                        Some(EditAction::Size { factor, axis }) => {
                            let f = factor as f32;
                            match axis {
                                Some(i) if i < 3 => pose.scale[i] = (pose.scale[i] * f).max(0.05),
                                _ => {
                                    for s in &mut pose.scale {
                                        *s = (*s * f).max(0.05);
                                    }
                                }
                            }
                            true
                        }
                        _ => false,
                    };
                    if applied {
                        let start_tick =
                            scene.time().rate.frame_to_tick(i64::from(scene.span.start_frame));
                        let fnum = scene.time().rate.tick_to_frame(target_tick).max(0);
                        if !preview {
                            key_recorded_toast = Some(if existed {
                                format!("Key updated · F {fnum:05}")
                            } else {
                                format!("Key added · F {fnum:05}")
                            });
                        }
                        edit::upsert_object_key(
                            obj,
                            &scene.time().strikes,
                            start_tick,
                            target_tick,
                            pose,
                            None,
                            None,
                        )
                        .map(|keys| {
                            Some(EditAction::ObjectKeys {
                                name: obj_name.to_owned(),
                                keys,
                            })
                        })
                    } else {
                        Ok(None)
                    }
                } else {
                    Ok(action)
                };
            if !preview {
                drag_key_origin = None;
                drag_obj_key_origin = None;
            }
            match resolved_action {
                Ok(Some(action)) if preview => {
                    if !drag_edit {
                        simulation_reference = Some(scene.snapshot.shared_scene());
                        prefetch.stale(now);
                        if let Some(target) = chosen.as_deref() {
                            gizmo_hold.begin(target);
                        }
                    }
                    drag_edit = true;
                    together.queue_preview(
                        chosen.as_deref().map(str::to_owned),
                        action,
                        chosen.as_deref().map(str::to_owned),
                    );
                    repaint = true;
                    cancel = true;
                }
                Ok(Some(action)) => {
                    together.clear_preview();
                    drag_edit = false;
                    gizmo_hold.end();
                    simulation_reference = None;
                    save_failed = None;
                    together.send_action(
                        chosen.as_deref().map(str::to_owned),
                        action,
                        chosen.as_deref().map(str::to_owned),
                        key_recorded_toast,
                        None,
                        None,
                    );
                    repaint = true;
                    cancel = true;
                }
                Ok(None) => {
                    if drag_edit && !preview {
                        together.clear_preview();
                        drag_edit = false;
                        gizmo_hold.end();
                        simulation_reference = None;
                        selection.live_edits = together.view.edits.clone();
                        together.recycle_json(selection.overlaid_json.take());
                        selection.pose_preview = false;
                        settings_pending = true;
                        repaint = true;
                    }
                }
                Err(error) => {
                    if drag_edit && !preview {
                        together.clear_preview();
                        drag_edit = false;
                        gizmo_hold.end();
                        simulation_reference = None;
                    }
                    camera_notice =
                        Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                }
            }
        }
        if let Some(action) = change.superseded {
            match action {
                SupersededAction::MineAgain => together.send_reclaim(None, None),
                SupersededAction::Dismiss => together.send_dismiss_superseded(None, None),
            }
            repaint = true;
        }
        let mut pending_key_action: Option<EditAction> = None;
        if change.key_toggle_corner
            && let Some(key_idx) = selected_key
            && let Some(path) = displayed.path.as_ref()
            && let Some(key) = path.keys.get(key_idx)
        {
            if !path.spline {
                pending_key_action = Some(EditAction::ShotPath {
                    shot: scene.span.name.clone(),
                    spline: true,
                });
            } else {
                match scene.camera_slots.resolve(&scene.span.name, key_idx) {
                    Ok(slot) => {
                        pending_key_action = Some(EditAction::CameraKey {
                            shot: scene.span.name.clone(),
                            index: slot,
                            field: CameraField::Corner(!key.corner),
                        });
                    }
                    Err(error) => {
                        camera_notice =
                            Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                    }
                }
            }
        } else if change.key_cycle_ease
            && let Some(key_idx) = selected_key
            && let Some(key) = displayed
                .path
                .as_ref()
                .and_then(|p| p.keys.get(key_idx))
        {
            match scene.camera_slots.resolve(&scene.span.name, key_idx) {
                Ok(slot) => {
                    let next_ease = match key.ease {
                        rendom_scene::Ease::Line | rendom_scene::Ease::Spline => {
                            rendom_scene::Ease::Smooth
                        }
                        rendom_scene::Ease::Smooth => rendom_scene::Ease::In,
                        rendom_scene::Ease::In => rendom_scene::Ease::Out,
                        rendom_scene::Ease::Out | rendom_scene::Ease::Hold => {
                            rendom_scene::Ease::Line
                        }
                    };
                    pending_key_action = Some(EditAction::CameraKey {
                        shot: scene.span.name.clone(),
                        index: slot,
                        field: CameraField::Ease(next_ease),
                    });
                }
                Err(error) => {
                    camera_notice =
                        Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                }
            }
        }
        let mut ui_next_choice: Option<Option<Arc<str>>> = None;
        let mut ui_object_notice: Option<String> = None;
        if let Some(track_act) = &change.track_action
            && !drag_edit
        {
            match track_act {
                TrackAction::JumpToKey(idx) => {
                    if let Some(k) = displayed
                        .key_track_data
                        .as_ref()
                        .and_then(|d| d.keys.get(*idx))
                    {
                        let target_f = scene.span.playable(k.frame.round().max(0.0) as u32, true);
                        clock.set_paused(true, now);
                        clock.seek(target_f, now);
                        seek = true;
                        supersede = true;
                        repaint = true;
                    }
                }
                other => {
                    if let Some(obj_name) = chosen.as_deref()
                        && let Some(obj) =
                            scene.source().objects.iter().find(|o| o.name.as_str() == obj_name)
                    {
                        let start_tick =
                            scene.time().rate.frame_to_tick(i64::from(scene.span.start_frame));
                        let end_tick =
                            scene.time().rate.frame_to_tick(i64::from(scene.span.end_frame));
                        let res: Result<(Vec<rendom_scene::ObjectKey>, Option<String>), Error> =
                            match other {
                                TrackAction::MoveKeys {
                                    indices,
                                    delta_ticks,
                                } => edit::move_object_keys(
                                    &obj.keys,
                                    &scene.time().strikes,
                                    indices,
                                    *delta_ticks,
                                    (start_tick.0, end_tick.0),
                                )
                                .map(|k| (k, Some("Moved key".into()))),
                                TrackAction::CopyKeys(indices) => {
                                    let base_dest = scene
                                        .time()
                                        .rate
                                        .frame_to_tick(i64::from(clock.current_frame()));
                                    let candidates = [
                                        base_dest,
                                        scene.time().rate.frame_to_tick(
                                            (i64::from(clock.current_frame()) + 12)
                                                .min(i64::from(scene.span.end_frame)),
                                        ),
                                        scene.time().rate.frame_to_tick(
                                            (i64::from(clock.current_frame()) + 6)
                                                .min(i64::from(scene.span.end_frame)),
                                        ),
                                    ];
                                    let mut result = Err(edit::refused(
                                        "A key already exists at the destination time",
                                    ));
                                    let mut used_dest = base_dest;
                                    for cand in candidates {
                                        match edit::copy_object_keys(
                                            &obj.keys,
                                            &scene.time().strikes,
                                            indices,
                                            cand,
                                        ) {
                                            Ok(k) => {
                                                used_dest = cand;
                                                result = Ok(k);
                                                break;
                                            }
                                            Err(e) => result = Err(e),
                                        }
                                    }
                                    result.map(|k| {
                                        let f = scene.time().rate.tick_to_frame(used_dest).max(0);
                                        let msg = if indices.len() == 1 {
                                            format!("Copied key to F {f:05}")
                                        } else {
                                            format!("Copied {} keys to F {f:05}", indices.len())
                                        };
                                        (k, Some(msg))
                                    })
                                }
                                TrackAction::DeleteKeys(indices) => {
                                    let next_keys = edit::delete_object_keys(&obj.keys, indices);
                                    input.set_selected_track_keys(Vec::new());
                                    input.set_selected_object_key(None);
                                    Ok((
                                        next_keys,
                                        Some(if indices.len() == 1 {
                                            "Deleted key · Ctrl+Z to undo".into()
                                        } else {
                                            format!(
                                                "Deleted {} keys · Ctrl+Z to undo",
                                                indices.len()
                                            )
                                        }),
                                    ))
                                }
                                TrackAction::StretchKeys { from, to, factor } => {
                                    edit::stretch_object_keys(
                                        &obj.keys,
                                        &scene.time().strikes,
                                        *from,
                                        *to,
                                        *factor,
                                        end_tick.0,
                                    )
                                    .map(|k| {
                                        (k, Some(format!("Stretched keys {:.2}×", factor)))
                                    })
                                }
                                TrackAction::ToggleCorner(idx) => {
                                    let mut next = obj.keys.clone();
                                    if let Some(k) = next.get_mut(*idx) {
                                        k.corner = !k.corner;
                                        let lbl = if k.corner { "Corner" } else { "Smooth" };
                                        Ok((next, Some(format!("Key {:02} · {lbl}", idx + 1))))
                                    } else {
                                        Err(edit::refused(format!("No key {idx}")))
                                    }
                                }
                                TrackAction::CycleEase(idx) => {
                                    let mut next = obj.keys.clone();
                                    if let Some(k) = next.get_mut(*idx) {
                                        k.ease = match k.ease {
                                            rendom_scene::Ease::Line
                                            | rendom_scene::Ease::Spline => {
                                                rendom_scene::Ease::Smooth
                                            }
                                            rendom_scene::Ease::Smooth => rendom_scene::Ease::In,
                                            rendom_scene::Ease::In => rendom_scene::Ease::Out,
                                            rendom_scene::Ease::Out
                                            | rendom_scene::Ease::Hold => {
                                                rendom_scene::Ease::Line
                                            }
                                        };
                                        let name = edit::ease_name(k.ease);
                                        Ok((next, Some(format!("Key {:02} · {name}", idx + 1))))
                                    } else {
                                        Err(edit::refused(format!("No key {idx}")))
                                    }
                                }
                                TrackAction::JumpToKey(_) => unreachable!(),
                            };
                        match res {
                            Ok((keys, msg)) => {
                                pending_key_action = Some(EditAction::ObjectKeys {
                                    name: obj_name.to_owned(),
                                    keys,
                                });
                                ui_object_notice = msg;
                            }
                            Err(error) => {
                                camera_notice = Some((
                                    error.message,
                                    now + Duration::from_millis(INFORMATION_MS),
                                ));
                                repaint = true;
                            }
                        }
                    }
                }
            }
        }
        if let Some(req) = &change.object_edit
            && !drag_edit
        {
            match resolve_object_edit(req, &scene, chosen.as_deref()) {
                Ok(resolved) => {
                    pending_key_action = resolved.action;
                    ui_next_choice = resolved.next_choice;
                    ui_object_notice = resolved.notice;
                }
                Err(error) => {
                    camera_notice =
                        Some((error.message, now + Duration::from_millis(INFORMATION_MS)));
                    repaint = true;
                }
            }
        }
        if pending_key_action.is_none()
            && let Some(msg) = ui_object_notice.take()
        {
            camera_notice = Some((msg, now + Duration::from_millis(INFORMATION_MS)));
            repaint = true;
        }
        let ui_edit_action = change.edit.as_ref().or(pending_key_action.as_ref());
        if let Some(action) = ui_edit_action
            && !drag_edit
        {
            save_failed = None;
            together.send_action(
                chosen.as_deref().map(str::to_owned),
                action.clone(),
                None,
                ui_object_notice,
                ui_next_choice,
                None,
            );
            repaint = true;
        }
        let mut visual_change = false;
        match change.camera {
            Some(CameraAction::Film) => {
                if free.take().is_some() {
                    seek = true;
                    supersede = true;
                }
            }
            Some(CameraAction::Toggle | CameraAction::Free) => {
                let toggle = matches!(change.camera, Some(CameraAction::Toggle));
                if free.is_none() {
                    if let Ok(lens) =
                        camera::film_camera(scene.source(), scene.time(), displayed.picture.job.frame)
                    {
                        free = Some(FreeCamera::new(lens, now));
                        seek = true;
                        supersede = true;
                    }
                } else if toggle {
                    free = None;
                    seek = true;
                    supersede = true;
                }
            }
            Some(CameraAction::Focus(screen)) | Some(CameraAction::Orbit(screen)) => {
                let frame = displayed.picture.job.frame;
                let hunt = || -> Result<(Camera, [f32; 3]), Error> {
                    let state = camera::frame_state(scene.snapshot.film(), frame)?;
                    let lens = free.as_ref().map_or(state.camera, FreeCamera::view);
                    let point = camera::hit(
                        &state,
                        lens,
                        lens.direction(screen, aspect_of(scene.quality.size)),
                    );
                    Ok((lens, point))
                };
                match hunt() {
                    Ok((lens, point)) => {
                        let camera = free.get_or_insert_with(|| FreeCamera::new(lens, now));
                        if matches!(change.camera, Some(CameraAction::Orbit(_))) {
                            camera.set_pivot(point);
                        } else if let Err(error) = camera.look_at(point, now) {
                            camera_notice = Some((error.message, now + Duration::from_secs(3)));
                        }
                        seek = true;
                    }
                    Err(error) => {
                        camera_notice = Some((error.message, now + Duration::from_secs(3)))
                    }
                }
            }
            Some(CameraAction::Copy) => match copy_camera(window.as_ref(), &scene, &displayed) {
                Ok((path, _)) => {
                    camera_notice = Some((
                        format!("Camera copied · {}", shown(&path)),
                        now + Duration::from_secs(3),
                    ))
                }
                Err(error) => camera_notice = Some((error.message, now + Duration::from_secs(3))),
            },
            None => (),
        }
        let interval = now - last_input;
        last_input = now;
        if let Some(camera) = &mut free {
            let motion = camera.tick(change.motion, interval, now);
            let moving = camera.flying(now);
            if clock.is_paused() && (motion || moving != was_moving) {
                seek = true;
            }
            visual_change |= motion || moving != was_moving;
            was_moving = moving;
        } else {
            was_moving = false;
        }

        let mut settings_from_agent = false;
        if let Some((socket, request)) = control.as_mut().and_then(|server| server.poll(now)) {
            let result = request.and_then(|request| {
                if drag_edit
                    && (request.edit.is_some()
                        || request.choose.is_some()
                        || request.tool.is_some())
                {
                    return Err(edit::refused("The window owner is dragging a handle"));
                }
                let next_chosen = request
                    .choose
                    .as_ref()
                    .map(|name| {
                        name.as_deref()
                            .map(|name| selected_name(&scene, name))
                            .transpose()
                    })
                    .transpose()?
                    .unwrap_or_else(|| chosen.clone());
                let next_key = if let Some(req_key) = request.path_key {
                    if let Some(idx) = req_key {
                        let count = scene
                            .source()
                            .shots
                            .iter()
                            .find(|s| s.name.as_str() == scene.span.name.as_str())
                            .map_or(0, |s| s.camera.len());
                        if idx >= count {
                            return Err(edit::refused(format!(
                                "Shot {} has no camera key {idx}",
                                scene.span.name
                            )));
                        }
                    }
                    req_key
                } else {
                    selected_key
                };
                let mut prepared = prepare_request(
                    request,
                    &scene,
                    &displayed,
                    &clock,
                    &selection,
                    free.as_ref(),
                    mark.as_deref(),
                    now,
                )?;
                if let Some(jump_idx) = prepared.request.jump_key {
                    let target_tick = if let Some(name) = next_chosen.as_deref() {
                        let obj = scene
                            .source()
                            .objects
                            .iter()
                            .find(|o| o.name.as_str() == name)
                            .ok_or_else(|| edit::refused(format!("No object named {name}")))?;
                        let k = obj
                            .keys
                            .get(jump_idx)
                            .ok_or_else(|| edit::refused(format!("{name} has no key {jump_idx}")))?;
                        k.at.resolve(&scene.time().strikes)?
                    } else {
                        let shot = scene
                            .source()
                            .shots
                            .iter()
                            .find(|s| s.name.as_str() == scene.span.name.as_str())
                            .ok_or_else(|| edit::refused("No active shot"))?;
                        let k = shot
                            .camera
                            .get(jump_idx)
                            .ok_or_else(|| edit::refused(format!("No camera key {jump_idx}")))?;
                        k.at.resolve(&scene.time().strikes)?
                    };
                    let target_f = scene.span.playable(
                        scene.time().rate.tick_to_frame(target_tick).max(0) as u32,
                        true,
                    );
                    prepared.new_clock.set_paused(true, now);
                    prepared.new_clock.seek(target_f, now);
                    prepared.temporal = true;
                }
                let mut req_next_choice: Option<Option<Arc<str>>> = None;
                let mut req_notice: Option<String> = None;
                let effective_edit = if let Some(spline) = prepared.request.path_curve {
                    Some(EditAction::ShotPath {
                        shot: scene.span.name.clone(),
                        spline,
                    })
                } else if let Some(key_req) = &prepared.request.key_edit {
                    let obj_name = next_chosen
                        .as_deref()
                        .ok_or_else(|| edit::refused("Choose a thing first"))?;
                    let obj = scene
                        .source()
                        .objects
                        .iter()
                        .find(|o| o.name.as_str() == obj_name)
                        .ok_or_else(|| edit::refused(format!("No object named {obj_name}")))?;
                    let start_tick =
                        scene.time().rate.frame_to_tick(i64::from(scene.span.start_frame));
                    let end_tick = scene.time().rate.frame_to_tick(i64::from(scene.span.end_frame));
                    let next_keys = match key_req {
                        KeyEditRequest::Set {
                            at,
                            pos,
                            yaw,
                            pitch,
                            roll,
                            scale,
                            corner,
                            ease,
                        } => {
                            let target_tick = if let Some(m) = at.as_deref() {
                                let w = crate::commands::moment(m, Some(scene.time()))?;
                                w.resolve(&scene.time().strikes)?
                            } else {
                                scene
                                    .time()
                                    .rate
                                    .frame_to_tick(i64::from(prepared.new_clock.current_frame()))
                            };
                            let mut pose = rendom_scene::authored_key_at(
                                obj,
                                &scene.time().strikes,
                                target_tick,
                            )?
                            .unwrap_or(rendom_scene::ObjectPose {
                                pos: obj.at,
                                yaw: obj.yaw,
                                pitch: obj.pitch,
                                roll: obj.roll,
                                scale: [1.0, 1.0, 1.0],
                            });
                            if let Some(p) = pos {
                                pose.pos = *p;
                            }
                            if let Some(y) = yaw {
                                pose.yaw = *y;
                            }
                            if let Some(p) = pitch {
                                pose.pitch = *p;
                            }
                            if let Some(r) = roll {
                                pose.roll = *r;
                            }
                            if let Some(s) = scale {
                                pose.scale = *s;
                            }
                            edit::upsert_object_key(
                                obj,
                                &scene.time().strikes,
                                start_tick,
                                target_tick,
                                pose,
                                *corner,
                                *ease,
                            )?
                        }
                        KeyEditRequest::Move {
                            indices,
                            to,
                            delta_frames,
                            delta_seconds,
                        } => {
                            let delta_ticks = if let Some(m) = to.as_deref() {
                                let dest = crate::commands::moment(m, Some(scene.time()))?
                                    .resolve(&scene.time().strikes)?;
                                let first_idx = *indices
                                    .first()
                                    .ok_or_else(|| edit::refused("No key index"))?;
                                let src = obj
                                    .keys
                                    .get(first_idx)
                                    .ok_or_else(|| edit::refused(format!("No key {first_idx}")))?
                                    .at
                                    .resolve(&scene.time().strikes)?;
                                dest.0 - src.0
                            } else if let Some(df) = delta_frames {
                                scene.time().rate.frame_to_tick(i64::from(*df)).0
                            } else if let Some(ds) = delta_seconds {
                                (*ds * rendom_core::TICKS_PER_SECOND as f64).round() as i64
                            } else {
                                return Err(edit::refused(
                                    "key_edit.move needs at, delta_frames or delta_seconds",
                                ));
                            };
                            edit::move_object_keys(
                                &obj.keys,
                                &scene.time().strikes,
                                indices,
                                delta_ticks,
                                (start_tick.0, end_tick.0),
                            )?
                        }
                        KeyEditRequest::Delete(indices) => {
                            edit::delete_object_keys(&obj.keys, indices)
                        }
                        KeyEditRequest::Copy { indices, at } => {
                            let dest = crate::commands::moment(at, Some(scene.time()))?
                                .resolve(&scene.time().strikes)?;
                            edit::copy_object_keys(&obj.keys, &scene.time().strikes, indices, dest)?
                        }
                        KeyEditRequest::Stretch { from, to, factor } => {
                            edit::stretch_object_keys(
                                &obj.keys,
                                &scene.time().strikes,
                                *from,
                                *to,
                                *factor,
                                end_tick.0,
                            )?
                        }
                        KeyEditRequest::Corner { index, on } => {
                            let mut next = obj.keys.clone();
                            let k = next
                                .get_mut(*index)
                                .ok_or_else(|| edit::refused(format!("No key {index}")))?;
                            k.corner = *on;
                            next
                        }
                        KeyEditRequest::Ease { index, ease } => {
                            let mut next = obj.keys.clone();
                            let k = next
                                .get_mut(*index)
                                .ok_or_else(|| edit::refused(format!("No key {index}")))?;
                            k.ease = *ease;
                            next
                        }
                    };
                    Some(EditAction::ObjectKeys {
                        name: obj_name.to_owned(),
                        keys: next_keys,
                    })
                } else if let Some(obj_req) = &prepared.request.object_edit {
                    let resolved = resolve_object_edit(
                        obj_req,
                        &scene,
                        next_chosen.as_deref(),
                    )?;
                    req_next_choice = resolved.next_choice;
                    req_notice = resolved.notice;
                    resolved.action
                } else if let Some(ck) = &prepared.request.camera_key_edit {
                    let key_idx = ck
                        .key
                        .or(next_key)
                        .ok_or_else(|| edit::refused("Choose a camera key first"))?;
                    let slot = scene.camera_slots.resolve(&scene.span.name, key_idx)?;
                    let aspect = scene.source().frame[0] as f32 / scene.source().frame[1].max(1) as f32;
                    Some(control::resolve_camera_key_edit(
                        ck,
                        &scene.span.name,
                        slot,
                        aspect,
                    ))
                } else {
                    prepared.request.edit.clone()
                };
                Ok((
                    prepared,
                    next_chosen,
                    next_key,
                    effective_edit,
                    req_next_choice,
                    req_notice,
                ))
            });
            match result {
                Ok((
                    prepared,
                    next_chosen,
                    next_key,
                    effective_edit,
                    req_next_choice,
                    req_notice,
                )) => {
                    let Prepared {
                        request,
                        selected,
                        new_clock,
                        camera,
                        next_mark,
                        temporal,
                        settings,
                        once,
                        view_changed,
                        ruler,
                    } = prepared;
                    let async_together = request.reclaim.is_some()
                        || request.dismiss_superseded.is_some()
                        || request.apply_legacy
                        || effective_edit.is_some();
                    if temporal
                        || settings
                        || request.camera.is_some()
                        || request.focus.is_some()
                        || view_changed
                    {
                        clock = new_clock;
                        presenter.transport(clock.transport_epoch, clock.is_paused(), scene.revision);
                        if let Some(sound) = &mut sound {
                            sound.sync(&mut clock);
                        }
                        selection = selected;
                        free = camera;
                        mark = next_mark.map(Arc::from);
                        seek = true;
                        supersede = true;
                        cancel = true;
                        repaint = true;
                    }
                    if request.choose.is_some() {
                        selected_key = None;
                        input.set_selected_object_key(None);
                        input.set_selected_track_keys(Vec::new());
                        input.set_inspector_expanded(false);
                        if effective_edit.is_some() {
                            deferred_choice =
                                Some(req_next_choice.clone().unwrap_or_else(|| next_chosen.clone()));
                        } else {
                            chosen = next_chosen.clone();
                            mark = next_chosen.clone();
                            repaint = true;
                        }
                    } else if effective_edit.is_some()
                        && let Some(choice_override) = req_next_choice.clone()
                    {
                        selected_key = None;
                        input.set_selected_object_key(None);
                        input.set_selected_track_keys(Vec::new());
                        deferred_choice = Some(choice_override);
                    }
                    if let Some(rec) = request.record {
                        input.set_auto_key(rec);
                        repaint = true;
                    }
                    if let Some(msg) = req_notice.as_ref() {
                        camera_notice = Some((msg.clone(), now + Duration::from_millis(INFORMATION_MS)));
                        repaint = true;
                    } else if effective_edit.is_some()
                        && matches!(
                            request.edit,
                            Some(EditAction::Undo | EditAction::Redo)
                        )
                    {
                        camera_notice = None;
                        repaint = true;
                    }
                    if let Some(show_path) = request.path {
                        input.set_path_visible(show_path);
                        if !show_path {
                            selected_key = None;
                        }
                        repaint = true;
                    }
                    if request.path_key.is_some() {
                        selected_key = next_key;
                        if selected_key.is_some() {
                            input.set_path_visible(true);
                            chosen = None;
                            mark = None;
                        }
                        repaint = true;
                    }
                    if let Some(part) = request.key_part {
                        input.set_key_part(part);
                        repaint = true;
                    }
                    if temporal && ruler.is_none() {
                        repaint |= input.ruler_action(
                            RulerAction::Follow(clock.current_frame()),
                            &scene.span,
                            layout,
                        );
                    }
                    if let Some(action) = ruler {
                        repaint |= input.ruler_action(action, &scene.span, layout);
                    }
                    if temporal
                        || settings
                        || view_changed
                        || request.camera.is_some()
                        || request.focus.is_some()
                    {
                        prefetch.activity(now, true);
                    }
                    settings_from_agent = settings;
                    if view_changed && !settings {
                        prefetch.setup(cache_setup(&scene, &selection, &asked), false, now);
                    }
                    if let Some(enabled) = request.cache {
                        prefetch.set_enabled(enabled, now);
                        repaint = true;
                    }
                    if once.is_some() {
                        play_end = once;
                    }
                    if let Some(mode) = request.tool {
                        input.set_gizmo_mode(mode);
                        repaint = true;
                    }
                    if let Some(full) = request.fullscreen && let Some(window) = window.as_ref() {
                        input.full(window, full);
                        repaint = true;
                    }
                    if let Some(pixels) = request.pixels {
                        input.set_pixels(pixels);
                        repaint = true;
                    }
                    if let Some(message) = request.note {
                        note = message.map(|(text, expires)| Note {
                            text,
                            until: expires.map(|t| now + t),
                        });
                        repaint = true;
                    }
                    if let Some(open) = request.jobs_open {
                        jobs_open = open;
                        if !open {
                            input.jobs_scroll = 0;
                            input.jobs_focused = None;
                        }
                        repaint = true;
                    }
                    let async_job_ctrl = request.job_stop.is_some() || request.job_first.is_some();
                    if async_job_ctrl {
                        let cid = next_control_id;
                        next_control_id += 1;
                        pending_control.insert(
                            cid,
                            Reply {
                                socket,
                                epoch: None,
                                frame: clock.is_paused().then(|| clock.current_frame()),
                                camera: free.as_ref().map(FreeCamera::view),
                                picture: request.picture,
                                copy: request.copy_camera,
                                view: selection.view,
                            },
                        );
                        if let Some(id) = request.job_stop {
                            jobs_feed.stop_job(id, Some(cid));
                        } else if let Some(id) = request.job_first {
                            jobs_feed.first_job(id, Some(cid));
                        }
                        repaint = true;
                    } else if async_together {
                        let cid = next_control_id;
                        next_control_id += 1;
                        pending_control.insert(
                            cid,
                            Reply {
                                socket,
                                epoch: None,
                                frame: clock.is_paused().then(|| clock.current_frame()),
                                camera: free.as_ref().map(FreeCamera::view),
                                picture: request.picture,
                                copy: request.copy_camera,
                                view: selection.view,
                            },
                        );
                        if let Some(field) = request.reclaim {
                            together.send_reclaim(field, Some(cid));
                        } else if let Some(field) = request.dismiss_superseded {
                            together.send_dismiss_superseded(field, Some(cid));
                        } else if request.apply_legacy {
                            together.send_apply_legacy(Some(cid));
                        } else if let Some(action) = effective_edit {
                            let req_edit = match request.edit {
                                Some(
                                    EditAction::Move(_)
                                    | EditAction::Turn { .. }
                                    | EditAction::Size { .. },
                                ) => next_chosen.as_deref().map(str::to_owned),
                                _ => None,
                            };
                            together.send_action(
                                next_chosen.as_deref().map(str::to_owned),
                                action,
                                req_edit,
                                req_notice,
                                req_next_choice,
                                Some(cid),
                            );
                        }
                        repaint = true;
                    } else if temporal
                        || settings
                        || request.camera.is_some()
                        || request.focus.is_some()
                        || request.picture.is_some()
                        || request.copy_camera
                        || request.choose.is_some()
                        || view_changed
                    {
                        replies.push(Reply {
                            socket,
                            epoch: temporal.then_some(clock.transport_epoch),
                            frame: clock.is_paused().then(|| clock.current_frame()),
                            camera: free.as_ref().map(FreeCamera::view),
                            picture: request.picture,
                            copy: request.copy_camera,
                            view: selection.view,
                        });
                    } else {
                        let mut state = tell_position(
                            &clock,
                            &displayed,
                            &scene,
                            mark.as_deref(),
                            note.as_ref(),
                            &input,
                            &prefetch,
                            chosen.as_deref(),
                            selected_key,
                            &together.view,
                            &jobs_feed.view,
                        );
                        state["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                        if let Some(sound) = &sound {
                            state["sound"] = stats.sound_state(sound, &clock, now);
                        }
                        state["recent_loop_stall_ms"] = json!(stats.recent_max_loop_stall_ms(now));
                        control::reply(socket, Ok(state));
                    }
                }
                Err(error) => {
                    if error.message == FAST_NEEDS_MODELS {
                        camera_notice = Some((
                            error.message.clone(),
                            now + Duration::from_millis(INFORMATION_MS),
                        ));
                    }
                    control::reply(socket, Err(error));
                }
            }
        }
        repaint |= visual_change;

        let selection_changed = match change.selection {
            Some(Choice::Quality(quality)) if !scene.has_distance || quality != Quality::FAST => {
                if selection.quality == quality {
                    false
                } else {
                    selection.quality = quality.into();
                    true
                }
            }
            Some(Choice::Quality(_)) => {
                camera_notice = Some((
                    FAST_NEEDS_MODELS.to_owned(),
                    now + Duration::from_millis(INFORMATION_MS),
                ));
                false
            }
            Some(Choice::Resolution(size)) => {
                selection.size = Some(size);
                size != scene.quality.size
            }
            Some(Choice::View(view)) if view != selection.view => {
                if view_enabled(view, scene.quality.way) {
                    selection.view = view;
                    prefetch.setup(cache_setup(&scene, &selection, &asked), false, now);
                    seek = true;
                    supersede = true;
                } else {
                    camera_notice = Some((
                        format!("{} is unavailable at this quality", view.name()),
                        now + Duration::from_secs(3),
                    ));
                }
                false
            }
            _ => false,
        };
        if settings_from_agent || selection_changed {
            prefetch.stale(now);
            repaint = true;
        }
        if settings_from_agent
            || selection_changed
            || (selection.quality == Quality::FILM && was_paused != clock.is_paused())
        {
            selection.paused = clock.is_paused();
            settings_pending = true;
            cancel = true;
            if let Some(candidate) = &mut candidate {
                candidate.stale = true;
            }
        }

        // Drain off-thread together/file-watch/save replies (< 0.01 ms on window thread).
        for event in together.drain_events() {
            match event {
                TogetherEvent::PreviewReady {
                    preview_edits,
                    scene_json,
                    required_edit,
                    ..
                } => {
                    if drag_edit {
                        selection.live_edits = preview_edits;
                        together.recycle_json(selection.overlaid_json.replace(scene_json));
                        selection.required_edit = required_edit;
                        selection.pose_preview = true;
                        settings_pending = true;
                        repaint = true;
                        cancel = true;
                    } else {
                        together.recycle_json(Some(scene_json));
                    }
                }
                TogetherEvent::Updated {
                    scene_json,
                    reload,
                    required_edit,
                    notice,
                    choice_override,
                    control_id,
                    ..
                } => {
                    save_failed = None;
                    if let Some(msg) = notice {
                        camera_notice = Some((msg, now + Duration::from_millis(INFORMATION_MS)));
                    }
                    if reload {
                        if let Some(choice) = choice_override {
                            deferred_choice = Some(choice);
                        }
                        selection.live_edits = together.view.edits.clone();
                        together.recycle_json(selection.overlaid_json.replace(scene_json));
                        selection.required_edit = required_edit;
                        selection.pose_preview = false;
                        settings_pending = true;
                        prefetch.stale(now);
                        cancel = true;
                        if let Some(candidate) = &mut candidate {
                            candidate.stale = true;
                        }
                        if let Some(cid) = control_id
                            && let Some(reply) = pending_control.remove(&cid)
                        {
                            replies.push(reply);
                        }
                    } else {
                        together.recycle_json(Some(scene_json));
                        if let Some(cid) = control_id
                            && let Some(reply) = pending_control.remove(&cid)
                        {
                            let mut answer = tell_position(
                                &clock,
                                &displayed,
                                &scene,
                                mark.as_deref(),
                                note.as_ref(),
                                &input,
                                &prefetch,
                                chosen.as_deref(),
                                selected_key,
                                &together.view,
                                &jobs_feed.view,
                            );
                            answer["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                            control::reply(reply.socket, Ok(answer));
                        }
                    }
                    repaint = true;
                }
                TogetherEvent::Saved {
                    rev,
                    noop,
                    notice,
                    control_id,
                    ..
                } => {
                    save_failed = None;
                    confirmed_edits = together.view.edits.clone();
                    selection.live_edits = together.view.edits.clone();
                    selection.required_edit = None;
                    camera_notice =
                        Some((notice.clone(), now + Duration::from_millis(INFORMATION_MS)));
                    if let Some(cid) = control_id
                        && let Some(reply) = pending_control.remove(&cid)
                    {
                        let mut answer = tell_position(
                            &clock,
                            &displayed,
                            &scene,
                            mark.as_deref(),
                            note.as_ref(),
                            &input,
                            &prefetch,
                            chosen.as_deref(),
                            selected_key,
                            &together.view,
                            &jobs_feed.view,
                        );
                        answer["saved"] = json!({
                            "rev": rev,
                            "noop": noop,
                            "author": together.view.author,
                            "message": notice,
                        });
                        answer["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                        control::reply(reply.socket, Ok(answer));
                    }
                    repaint = true;
                }
                TogetherEvent::StateOnly { control_id, .. } => {
                    if let Some(cid) = control_id
                        && let Some(reply) = pending_control.remove(&cid)
                    {
                        let mut answer = tell_position(
                            &clock,
                            &displayed,
                            &scene,
                            mark.as_deref(),
                            note.as_ref(),
                            &input,
                            &prefetch,
                            chosen.as_deref(),
                            selected_key,
                            &together.view,
                            &jobs_feed.view,
                        );
                        answer["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                        control::reply(reply.socket, Ok(answer));
                    }
                    repaint = true;
                }
                TogetherEvent::ExternalReload {
                    scene_json,
                    changed_files,
                    ..
                } => {
                    cancel = true;
                    prefetch.stale(now);
                    repaint = true;
                    reload_names = changed_files;
                    selection.live_edits = together.view.edits.clone();
                    together.recycle_json(std::mem::replace(&mut selection.overlaid_json, scene_json));
                    if let Some(candidate) = &mut candidate {
                        candidate.stale = true;
                    }
                }
                TogetherEvent::Failed {
                    is_save,
                    error,
                    control_id,
                    ..
                } => {
                    if is_save {
                        save_failed = Some(error.message.clone());
                    } else {
                        camera_notice =
                            Some((error.message.clone(), now + Duration::from_millis(INFORMATION_MS)));
                    }
                    if let Some(cid) = control_id
                        && let Some(reply) = pending_control.remove(&cid)
                    {
                        control::reply(reply.socket, Err(error));
                    }
                    repaint = true;
                }
            }
        }
        // Drain off-thread unified jobs feed (local + external .job.json + farm status).
        for event in jobs_feed.drain_events() {
            match event {
                JobsEvent::Snapshot(_) => {
                    repaint = true;
                }
                JobsEvent::ReadyReload { what } => {
                    // What is ready appears in the picture by itself!
                    cancel = true;
                    prefetch.stale(now);
                    if !reload_names.contains(&what) {
                        reload_names.push(what);
                    }
                    if let Some(candidate) = &mut candidate {
                        candidate.stale = true;
                    }
                    repaint = true;
                }
                JobsEvent::CancelLocal(id) => {
                    if id == "local:render" {
                        clean = false;
                        cancel = true;
                        if let Some(wait) = &mut pending {
                            wait.cancelled = true;
                            if let Some(stop) = &wait.cancel {
                                stop.store(true, Ordering::Release);
                            }
                        }
                    } else if id == "local:frame_cache" {
                        prefetch.set_enabled(false, now);
                    }
                    repaint = true;
                }
                JobsEvent::ControlDone {
                    message,
                    ok,
                    control_id,
                    ..
                } => {
                    if let Some(cid) = control_id
                        && let Some(reply) = pending_control.remove(&cid)
                    {
                        if ok {
                            let mut answer = tell_position(
                                &clock,
                                &displayed,
                                &scene,
                                mark.as_deref(),
                                note.as_ref(),
                                &input,
                                &prefetch,
                                chosen.as_deref(),
                                selected_key,
                                &together.view,
                                &jobs_feed.view,
                            );
                            answer["job_action"] = json!({"ok": true, "message": message});
                            answer["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                            control::reply(reply.socket, Ok(answer));
                        } else {
                            control::reply(reply.socket, Err(edit::refused(message)));
                        }
                    }
                    repaint = true;
                }
            }
        }
        if let Some(opening) = &candidate {
            let result = match opening.worker.opened.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err(stopped())),
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(result) = result {
                let opening = candidate.take().expect("reload in progress");
                if !opening.stale {
                    match result {
                        Ok(mut opened) => {
                            stats.reloads += u64::from(!opening.changed.is_empty());
                            status = None;
                            script_status = None;
                            let old_scene = std::mem::replace(&mut scene, opened.scene);
                            let edited = opening.edits.steps != confirmed_edits.steps;
                            if !opening.pose_preview
                                && opening.edits.steps == together.view.edits.steps
                            {
                                confirmed_edits = together.view.edits.clone();
                                selection.required_edit = None;
                                if let Some(name) = deferred_choice.take() {
                                    chosen = name.clone();
                                    mark = name;
                                }
                            }
                            if !opening.pose_preview && !selection.pose_preview {
                                prefetch.setup(
                                    cache_setup(&scene, &selection, &asked),
                                    edited || !opening.changed.is_empty(),
                                    now,
                                );
                            }
                            together.follow_files(scene.watch_paths());
                            if let Some(wait) = pending.take()
                                && let Some(ref stop) = wait.cancel
                            {
                                stop.store(true, Ordering::Release);
                            }
                            let old_worker = std::mem::replace(&mut worker, opening.worker);
                            old_worker.request_stop();
                            let gpu_collect = gpu.clone();
                            if let Ok(handle) = std::thread::Builder::new()
                                .name("play drop old scene".into())
                                .spawn(move || {
                                    old_worker.shutdown()?;
                                    if super::play_exiting() {
                                        super::release_on_exit(old_scene);
                                    } else {
                                        drop(old_scene);
                                        gpu_collect.collect_completed();
                                    }
                                    Ok(())
                                })
                            {
                                draining.push(handle);
                            }
                            clock.update_span(
                                scene.span.start_frame,
                                scene.span.len(),
                                scene.span.fps,
                                now,
                            );
                            let frame = scene.span.playable(clock.current_frame(), true);
                            if frame != clock.current_frame() {
                                clock.seek(frame, now);
                            }
                            presenter.transport(clock.transport_epoch, clock.is_paused(), scene.revision);
                            if let Some(sound) = &mut sound {
                                sound.sync(&mut clock);
                            }
                            pick = None;
                            if opened.picture.job.frame == clock.current_frame() {
                                opened.picture.timing = sound.as_ref().map(|sound| {
                                    sound.picture_time(&clock, None, opened.picture.job.frame)
                                });
                                displayed.latest = opened.picture;
                                displayed.latest_quality = scene.quality_name.clone();
                                repaint = true;
                                seek = mark.as_deref()
                                    != displayed
                                        .latest
                                        .marker
                                        .as_ref()
                                        .map(|marker| marker.name.as_ref());
                            } else {
                                seek = true;
                            }
                            if !opening.settings
                                && clock.is_paused()
                                && scene.quality_name != Quality::FILM
                            {
                                clean = true;
                            }
                            log(
                                "play",
                                format!(
                                    "{} ready in {:.1} ms",
                                    if opening.changed.is_empty() {
                                        format!(
                                            "{} at {}×{}",
                                            scene.quality_name,
                                            scene.quality.size[0],
                                            scene.quality.size[1]
                                        )
                                    } else {
                                        format!("reload {}", opening.changed.join(", "))
                                    },
                                    opening.window_started.elapsed().as_secs_f64() * 1e3
                                ),
                            );
                        }
                        Err(error) => {
                            let preview = opening.pose_preview;
                            let edited = together.view.edits.steps != confirmed_edits.steps;
                            if !preview && edited && opening.changed.is_empty() {
                                deferred_choice = None;
                                selection.live_edits = confirmed_edits.clone();
                                together.recycle_json(selection.overlaid_json.take());
                                selection.required_edit = None;
                                if scene.pose_preview {
                                    settings_pending = true;
                                }
                            }
                            if !preview {
                                for reply in replies.drain(..) {
                                    control::reply(reply.socket, Err(error.clone()));
                                }
                            }
                            if preview || edited {
                                camera_notice = Some((
                                    error.message,
                                    now + Duration::from_millis(INFORMATION_MS),
                                ));
                            } else {
                                stats.reload_errors += u64::from(!opening.changed.is_empty());
                                let line = save_error(
                                    &error,
                                    opening.changed.first().map_or("scene", String::as_str),
                                );
                                log("play", format!("save error [{}]: {line}", error.code));
                                if script_error(&error, scene.source(), &opening.changed) {
                                    script_status = Some(line);
                                } else {
                                    status = Some(line);
                                }
                            }
                            repaint = true;
                        }
                    }
                }
            }
        }
        if candidate.is_none() && (settings_pending || !reload_names.is_empty()) {
            selection.paused = clock.is_paused();
            candidate = Some(Candidate {
                settings: std::mem::take(&mut settings_pending),
                worker: Worker::start(
                    gpu.clone(),
                    cache.clone(),
                    asked.clone(),
                    selection.clone(),
                    StartAt::Reload(clock.current_frame()),
                    free.as_ref().map(FreeCamera::view),
                    deferred_choice.clone().unwrap_or_else(|| mark.clone()),
                    selection
                        .pose_preview
                        .then(|| simulation_reference.clone())
                        .flatten(),
                    None,
                )?,
                edits: selection.live_edits.clone(),
                pose_preview: selection.pose_preview,
                changed: std::mem::take(&mut reload_names),
                stale: false,
                window_started: now,
            });
        }
        if cancel {
            repaint |= clean;
            clean = false;
        }
        if play_end.is_some_and(|last| !clock.is_paused() && clock.current_frame() >= last) {
            let last = play_end.take().expect("range end");
            clock.set_paused(true, now);
            clock.seek(last, now);
            seek = true;
            supersede = true;
        }
        if let Some(wait) = &mut pending
            && wait.uploading
            && !prefetch.uploading(wait.job.frame)
        {
            wait.uploading = false;
            wait.cancelled = true;
            wait.result = Some(Err(stopped()));
            seek |= clock.is_paused();
        }
        if let Some(wait) = &mut pending {
            // Keep at most the current drag target and one already running render.
            let seek_invalidates = seek
                && (supersede
                    || wait.scheduled.is_some()
                    || wait.cancel.is_some()
                    || (scrubbing && wait.job.frame != clock.current_frame())
                    || (!scrubbing && wait.job.moving && free.is_none()));
            wait.cancelled |=
                seek_invalidates || (cancel && wait.cancel.is_some()) || status.is_some();
            if wait.cancelled
                && let Some(stop) = &wait.cancel
            {
                stop.store(true, Ordering::Release);
            }
            if wait.result.is_none() && !wait.uploading {
                match worker.pictures.try_recv() {
                    Ok(Message::Preview(picture)) if !wait.cancelled => {
                        displayed.latest = picture;
                        displayed.latest_quality = Quality::FILM.into();
                        repaint = true;
                    }
                    Ok(Message::Preview(_)) | Err(mpsc::TryRecvError::Empty) => (),
                    Ok(Message::Done(result)) => wait.result = Some(result),
                    Err(mpsc::TryRecvError::Disconnected) => wait.result = Some(Err(stopped())),
                }
            }
            if wait.ready(now) {
                let mut past = pending.take().expect("frame request");
                let result = past.result.take().expect("rendered frame");
                if !past.cancelled {
                    match result {
                        Ok(mut picture) => {
                            picture.timing = past.timing;
                            if picture.timing.is_some() { stats.observe_draw(&picture); }
                            stats.draw_ms += picture.draw_ms;
                            stats.gpu_ms += picture.gpu_ms;
                            if let Some((slot, _)) = past.scheduled
                                && past.timing.is_none()
                            {
                                clock.record_shown(slot, picture.job.frame);
                            }
                            if picture.job.samples == Some(scene.final_samples) {
                                clean = false;
                            }
                            displayed.latest_quality =
                                if let Some(quality) = past.cached_quality.take() {
                                    quality
                                } else if picture.job.samples.is_some() {
                                    Quality::FILM.into()
                                } else if picture.job.moving {
                                    if scene.source().film.distance.is_some() {
                                        "draft preview".into()
                                    } else {
                                        "fast preview".into()
                                    }
                                } else {
                                    scene.quality_name.clone()
                                };
                            if picture.job.camera.is_none()
                                && picture.job.view == selection.view
                                && !picture.job.moving
                                && prefetch.allows_samples(picture.job.samples)
                                && picture.marker.is_none()
                                && candidate.is_none()
                                && !scene.pose_preview
                                && !drag_edit
                                && prefetch.store.enabled
                                && picture.draw_ms > 0.0
                            {
                                prefetch.capture(picture.job.frame, picture.image.clone());
                            }
                            displayed.latest = picture;
                            repaint = true;
                        }
                        Err(error) => {
                            for reply in replies.drain(..) {
                                control::reply(reply.socket, Err(error.clone()));
                            }
                            let line = save_error(&error, &shown(&asked.scene));
                            log("play", format!("frame error [{}]: {line}", error.code));
                            status = Some(line);
                            clean = false;
                            repaint = true;
                        }
                    }
                }
            }
        }

        let cloth_wait = scene.has_cloth
            && (candidate.as_ref().is_some_and(|candidate| {
                now - candidate.window_started >= Duration::from_millis(100)
            }) || pending
                .as_ref()
                .is_some_and(|pending| now - pending.began >= Duration::from_millis(100)));
        if note
            .as_ref()
            .is_some_and(|note| note.until.is_some_and(|until| now >= until))
        {
            note = None;
            repaint = true;
        }
        let free_badge = free.as_ref().map(|camera| camera.speed_feedback(now));
        let camera_line = camera_notice
            .as_ref()
            .filter(|(_, deadline)| now < *deadline)
            .map(|(message, _)| message.as_str());

        let setting_wait = candidate
            .as_ref()
            .is_some_and(|candidate| candidate.settings);
        let track_drag_line = input.track_drag_status().map(str::to_owned);
        let line = status
            .as_deref()
            .or(script_status.as_deref())
            .or(save_failed.as_deref())
            .or(port_note.as_deref())
            .or(scene.missing_edits.as_deref())
            .or(scene.legacy_edits_note.as_deref())
            .or(track_drag_line.as_deref())
            .or(camera_line)
            .or(note.as_ref().map(|note| note.text.as_str()))
            .or((setting_wait && scene.has_cloth && !drag_edit).then_some("Catching up…"))
            .or((setting_wait
                || (clock.is_paused() && displayed.picture.job.frame != clock.current_frame()))
            .then_some("Drawing…"))
            .or((!clock.is_paused() && selection.quality == Quality::FILM)
                .then_some("Playing a preview of final"))
            .or(cloth_wait.then_some("Catching up…"));
        // Report in-process local Play work (final progressive render + scene/shader reload) into
        // the unified JobsFeed without blocking.
        let render_running = pending
            .as_ref()
            .is_some_and(|w| w.cancel.is_some() && !w.cancelled && w.result.is_none());
        if render_running {
            let samples_done = displayed.latest.job.samples.unwrap_or(0) as u64;
            let samples_total = scene.final_samples as u64;
            if !local_render_job_active {
                let entry = local_play_job(
                    "local:render",
                    "final preview",
                    rendom_jobs::JobKind::Other("render".into()),
                    samples_done,
                    samples_total,
                    rendom_jobs::now_unix_ms(),
                    None,
                );
                jobs_feed.upsert_local(entry);
                if let Some(flag) = pending.as_ref().and_then(|w| w.cancel.clone()) {
                    jobs_feed.register_cancel("local:render", flag);
                }
                local_render_job_active = true;
            } else {
                jobs_feed.update_progress(
                    "local:render",
                    samples_done,
                    samples_total,
                    None,
                    None,
                );
            }
        } else if local_render_job_active {
            jobs_feed.remove_local("local:render");
            local_render_job_active = false;
        }

        let reload_running = candidate.as_ref().is_some_and(|c| !c.pose_preview);
        if reload_running && !local_reload_job_active {
            let entry = local_play_job(
                "local:reload",
                "scene update",
                rendom_jobs::JobKind::ShaderBuild,
                0,
                0,
                rendom_jobs::now_unix_ms(),
                None,
            );
            jobs_feed.upsert_local(entry);
            local_reload_job_active = true;
        } else if !reload_running && local_reload_job_active {
            jobs_feed.remove_local("local:reload");
            local_reload_job_active = false;
        }

        // 180 ms healthy-idle fade-out for the quiet work line (leaves zero placeholder when idle).
        let work_active_or_fault = !jobs_feed.view.snapshot.is_healthy_idle() || jobs_open;
        let work_opacity: u8 = if work_active_or_fault {
            work_was_visible = true;
            work_idle_since = None;
            255
        } else if work_was_visible {
            let began = *work_idle_since.get_or_insert(now);
            let elapsed_ms = now.saturating_duration_since(began).as_secs_f32() * 1000.0;
            if elapsed_ms >= 180.0 {
                work_was_visible = false;
                work_idle_since = None;
                repaint = true;
                0
            } else {
                repaint = true;
                let t = (1.0 - elapsed_ms / 180.0).clamp(0.0, 1.0);
                (255.0 * t).round() as u8
            }
        } else {
            0
        };

        let has_error = status.is_some()
            || script_status.is_some()
            || save_failed.is_some()
            || port_note.is_some()
            || scene.missing_edits.is_some();
        let pinned = has_error
            || free.is_some()
            || together.view.dirty
            || drag_edit
            || selected_key.is_some()
            || input.track_busy()
            || jobs_open;
        if repaint
            || displayed.status.as_deref() != line
            || displayed.size != client
            || (displayed.scale - scale).abs() > 0.001
            || displayed.opacity != input.opacity(clock.is_paused(), pinned, now)
        {
            displayed.show(
                hwnd,
                &mut native,
                &presenter,
                &mut timeline,
                &mut prefetch,
                &scene,
                &clock,
                &mut input,
                &selection,
                chosen.as_deref(),
                selected_key,
                together.view.dirty,
                together.view.can_undo,
                superseded_bar_label(&together.view.superseded).as_deref(),
                &jobs_feed.view,
                jobs_open,
                work_opacity,
                free_badge.as_deref(),
                mark.as_deref(),
                line,
                clean || setting_wait,
                has_error,
                now,
            )?;
        } else if let Some(hwnd) = hwnd {
            native.show(hwnd, &displayed.layers)?;
        }
        if pending.is_none() && stats.presented != 0 {
            let picture_job = |frame, samples| Job {
                frame,
                samples,
                camera: free.as_ref().map(FreeCamera::view),
                moving: samples.is_none()
                    && (scrubbing || free.as_ref().is_some_and(|camera| camera.flying(now))),
                view: selection.view,
            };
            let waiting_for_preview =
                setting_wait && !clock.is_paused() && scene.quality_name == Quality::FILM;
            if seek && sound.is_some() && !clock.is_paused() {
                seek = false;
            }
            let job = if seek && status.is_none() {
                seek = false;
                Some((picture_job(clock.current_frame(), None), None))
            } else if ((clock.is_paused() && !scrubbing) || input.pixels())
                && displayed.latest.showing
                && displayed.latest.job.frame == clock.current_frame()
                && candidate.is_none()
                && status.is_none()
            {
                // Replace the playing/scrubbing Showing form with the exact Full form without a jump.
                Some((picture_job(clock.current_frame(), None), None))
            } else if clock.is_paused() && candidate.is_none() && status.is_none() && clean {
                Some((
                    picture_job(clock.current_frame(), Some(scene.final_samples)),
                    None,
                ))
            } else if !clock.is_paused() && status.is_none() {
                let action = if asked.uncapped && sound.is_none() {
                    clock.next_uncapped(now, asked.seconds, asked.once)
                } else if sound.is_some() {
                    clock.next_action_at(now, now + stats.draw_ahead())
                } else {
                    clock.next_action(now)
                };
                match action {
                    NextAction::Done => break,
                    NextAction::FinishAt(_) => None,
                    NextAction::Draw {
                        slot,
                        frame,
                        present_at,
                        ..
                    } => {
                        let frame = scene.span.playable(frame, false);
                        Some((picture_job(frame, None), Some((slot, present_at))))
                    }
                }
            } else {
                None
            };
            if let Some((job, scheduled)) = job {
                let cancel = job.samples.map(|_| Arc::new(AtomicBool::new(false)));
                let eligible = prefetch.store.enabled
                    && job.camera.is_none() && !job.moving
                    && mark.is_none()
                    && !drag_edit
                    && !scene.pose_preview
                    && prefetch.allows_samples(job.samples)
                    && (candidate.is_none() || prefetch.same_scene_setup_active());
                let need_full =
                    (clock.is_paused() && !scrubbing) || input.pixels() || job.samples.is_some();
                let mut cached_quality = None;
                let cached = if eligible {
                    prefetch
                        .store
                        .picture_for(job.frame, need_full)
                        .and_then(|picture| match &picture.image {
                            Location::Card(image) => {
                                cached_quality = Some(picture.quality.clone());
                                Some(Ok(from_kept(image.clone(), job, picture.form, scene.revision)))
                            }
                            Location::Memory(_) => None,
                        })
                } else {
                    None
                };
                let uploading =
                    cached.is_none() && eligible && prefetch.upload_form(job.frame, need_full);
                if waiting_for_preview && cached.is_none() && !uploading {
                    seek |= scheduled.is_none();
                } else {
                    if sound.is_some() && let Some((slot, _)) = scheduled {
                        clock.requested(slot);
                    }
                    if cached.is_some() || uploading {
                        cache_hits += 1;
                    } else {
                        worker
                            .work
                            .send(Request {
                                job,
                                cancel: cancel.clone(),
                                mark: mark.clone(),
                            })
                            .map_err(|_| stopped())?;
                    }
                    pending = Some(Pending {
                        cancel,
                        scheduled,
                        timing: sound.as_ref().map(|sound| sound.picture_time(&clock, scheduled.map(|(slot, _)| slot), job.frame)),
                        late_until: None,
                        delay: delay(scheduled.map(|(slot, _)| slot)),
                        job,
                        cancelled: false,
                        cached_quality,
                        uploading,
                        result: cached,
                        began: now,
                    });
                }
            }
        }

        prefetch.warm(
            &gpu,
            &cache,
            &scene.span,
            input.visible_range(&scene.span),
            clock.has_loop().then(|| clock.range()),
            clock.current_frame(),
            now,
            clock.is_paused(),
            input.pixels(),
            pending.is_none()
                && candidate.is_none()
                && status.is_none()
                && !drag_edit
                && !scene.pose_preview,
        );

        if !replies.is_empty()
            && candidate.is_none()
            && !scene.pose_preview
            && !seek
            && displayed.picture.image.is(&displayed.latest.image)
            && status.is_none()
            && !free.as_ref().is_some_and(|camera| camera.flying(now))
        {
            let mut retained = Vec::new();
            for reply in replies.drain(..) {
                if clock.superseded(reply.epoch) {
                    control::reply(
                        reply.socket,
                        Err(request_error(
                            "The playhead changed before the requested picture appeared",
                        )),
                    );
                    continue;
                }
                if reply
                    .frame
                    .is_some_and(|frame| frame != displayed.picture.job.frame)
                    || !displayed.picture.belongs_to(scene.revision, clock.transport_epoch)
                    || reply.view != displayed.picture.job.view
                    || reply.camera.is_some() != displayed.picture.job.camera.is_some()
                {
                    retained.push(reply);
                    continue;
                }
                let mut answer = tell_position(
                    &clock,
                    &displayed,
                    &scene,
                    mark.as_deref(),
                    note.as_ref(),
                    &input,
                    &prefetch,
                    chosen.as_deref(),
                    selected_key,
                    &together.view,
                    &jobs_feed.view,
                );
                answer["max_loop_stall_ms"] = json!(stats.max_loop_stall_ms);
                if let Some(sound) = &sound {
                    answer["sound"] = stats.sound_state(sound, &clock, now);
                }
                let result: Result<Value, Error> = (|| {
                    if reply.copy {
                        let (path, key) = copy_camera(window.as_ref(), &scene, &displayed)?;
                        answer["camera_key"] = key;
                        answer["camera_file"] = json!(shown(&path));
                    }
                    Ok(answer)
                })();
                if reply.copy
                    && let Err(error) = &result
                {
                    keep_error(&mut drain_error, Err(error.clone()));
                }
                match (result, reply.picture) {
                    (Ok(mut answer), Some((path, controls))) => {
                        let snapshot = Snapshot::from(&displayed);
                        let gpu = gpu.clone();
                        draining.push(std::thread::spawn(move || {
                            let result =
                                trace::close("picture file", || snapshot.save(&gpu, &path, controls))
                                    .map(|()| {
                                        answer["file"] = json!(shown(&path));
                                        answer
                                    });
                            let failed = result.as_ref().err().cloned();
                            control::reply(reply.socket, result);
                            super::release_on_exit(snapshot);
                            failed.map_or(Ok(()), Err)
                        }));
                    }
                    (result, _) => control::reply(reply.socket, result),
                }
            }
            replies = retained;
        }
        let iter_ms = loop_began.elapsed().as_secs_f64() * 1000.0;
        if stats.presented > 0 {
            stats.record_loop_stall(Instant::now(), iter_ms);
        }
        std::thread::sleep(WAIT_STEP);
    }

        Ok(())
    });
    let mut failure = window_result.err().or(drain_error);
    let wall_s = clock.elapsed(Instant::now()).as_secs_f64();
    if let Some(window) = &window {
        window::hide(window);
    }
    super::begin_play_exit();
    trace::event("close", format_args!("window loop exited"));
    worker.request_stop();
    if let Some(candidate) = &candidate {
        candidate.worker.request_stop();
    }
    prefetch.request_stop();
    presenter.request_stop();
    jobs_feed.request_stop();
    keep_error(&mut failure, trace::close("gizmo hold", || gizmo_hold.finish()));
    super::release_on_exit(pending);
    for reply in replies.into_iter().chain(pending_control.into_values()) {
        control::reply(reply.socket, Err(stopped()));
    }
    let sound_state = sound.as_ref().map(|s| stats.sound_state(s, &clock, Instant::now()));
    if let Some(sound) = sound {
        keep_error(&mut failure, trace::close("sound", || sound.finish(&clock)));
    }
    if let Some(path) = window_config {
        keep_error(&mut failure, save_size(&path, windowed_size));
    }
    if let Some(candidate) = candidate {
        keep_error(&mut failure, trace::close("candidate", || candidate.worker.shutdown()));
    }
    keep_error(&mut failure, trace::close("foreground", || worker.shutdown()));
    let thumb_ms = prefetch.thumbnail_ms.clone();
    let hover_ms = prefetch.hover_ms.clone();
    let cache_state = match trace::close("background", || prefetch.shutdown()) {
        Ok(state) => state,
        Err(error) => {
            keep_error(&mut failure, Err(error));
            Value::Null
        }
    };
    keep_error(&mut failure, trace::close("retired work and picture files", || join_play_work(&mut draining, true)));
    keep_error(&mut failure, trace::close("presenter", || presenter.finish_for_exit()));
    keep_error(&mut failure, trace::close("jobs feed", || jobs_feed.finish()));
    keep_error(&mut failure, trace::close("scene writes", || together.finish()));
    keep_error(&mut failure, trace::close("card idle", || gpu.wait_for_exit().and_then(|()| gpu.check()))
        .map_err(rendom_render::error::of_card));
    if let Some(error) = failure {
        super::exit_play(Err(error));
    }
    let shown_count = clock.shown();
    let dropped_count = clock.dropped();
    let frames = shown_count.max(1) as f64;
    let mut data = json!({
        "shot": scene.span.name, "scene": shown(&asked.scene), "time": shown(&scene.time_path),
        "quality": scene.quality_name, "size": scene.quality.size, "samples": scene.quality.samples,
        "range": [scene.span.start_frame, scene.span.end_frame], "film_fps": scene.span.fps,
        "uncapped": asked.uncapped, "swapchain": software_hz.is_none(), "present_mode": present_mode_name,
        "shown": shown_count, "dropped": dropped_count, "shown_fps": shown_count as f64 / wall_s,
        "effective_fps": (shown_count + dropped_count) as f64 / wall_s, "wall_ms": wall_s * 1e3,
        "first_frame_ms": stats.first_frame_ms, "avg_draw_ms": stats.draw_ms / frames,
        "avg_gpu_ms": stats.gpu_ms / frames, "avg_present_ms": stats.present_ms / stats.presented.max(1) as f64,
        "max_present_gap_ms": stats.max_present_gap_ms,
        "max_loop_stall_ms": stats.max_loop_stall_ms,
        "cache": cache_state, "cache_hits": cache_hits, "thumbnail_draw_ms": thumb_ms, "hover_to_exact_ms": hover_ms,
        "reloads": stats.reloads, "reload_errors": stats.reload_errors,
        "card": {"name": card_info.name, "driver": card_info.driver},
    });
    if let Some(hz) = software_hz {
        data["software_present_hz"] = json!(hz);
    }
    if let Some(before) = composition_before {
        let after = match window::check_composition("after") {
            Ok(after) => after,
            Err(error) => super::exit_play(Err(error)),
        };
        data["composition_hz"] = json!({ "before": before, "after": after });
    }
    if let Some(sound) = sound_state {
        data["sound"] = sound;
    }
    super::exit_play(Ok((data, vec![])))
}
