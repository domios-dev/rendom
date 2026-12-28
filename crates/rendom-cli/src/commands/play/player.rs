use super::control::{self, Server};
use super::timeline::{Choice, Controls, Layout, Timeline, View, same_shape};
use super::window::{self, Input};
use super::{
    Asked, LiveScene, NextAction, PlayClock, PlayStopGuard, SAVE_POLL, Selection, ShotSpan,
    WAIT_STEP, initial_window_size, load_live, log, resolve_moment, shown,
};
use crate::commands::watch::Files;
use minifb::{ScaleMode, Window, WindowOptions};
use rendom_core::{Error, Failure, FilmTime};
use rendom_gpu::{Device, DeviceOptions, Image, Swapchain};
use rendom_render::{Cache, Film, PictureOut, Quality, Renderer};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

struct SceneInfo {
    span: ShotSpan,
    time: FilmTime,
    time_path: PathBuf,
    quality: Quality,
    quality_name: String,
    quality_note: Option<&'static str>,
    shaders: Vec<PathBuf>,
    final_samples: u32,
    has_cloth: bool,
}

#[derive(Clone, Copy)]
struct Job {
    frame: u32,
    samples: Option<u32>,
}

struct Picture {
    image: Image,
    job: Job,
    draw_ms: f64,
    gpu_ms: f64,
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
}

struct Worker {
    work: mpsc::SyncSender<Request>,
    opened: mpsc::Receiver<Result<Opened, Error>>,
    pictures: mpsc::Receiver<Message>,
}

fn stopped() -> Error {
    Error::new(
        Failure::Engine,
        "play.render",
        "the playback renderer stopped",
        "reopen play",
    )
}

impl Worker {
    fn start(
        gpu: Arc<Device>,
        cache: Arc<Mutex<Cache>>,
        asked: Arc<Asked>,
        selection: Selection,
        placement: StartAt,
        loaded: Option<LiveScene>,
    ) -> Result<Self, Error> {
        let (work, requests) = mpsc::sync_channel::<Request>(1);
        let (opening, opened) = mpsc::sync_channel(1);
        let (send, pictures) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("rendom play render".into())
            .spawn(move || {
                let beginning = || -> Result<(), Error> {
                    let live = loaded.map_or_else(|| load_live(&asked, &selection), Ok)?;
                    let folder = asked
                        .scene
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new("."));
                    let film = Film {
                        scene: &live.loaded.scene,
                        time: &live.time.time,
                        folder,
                    };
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
                    let picture = draw(
                        &mut renderer,
                        Job {
                            frame,
                            samples: None,
                        },
                    )?;
                    let shaders = renderer
                        .shaders()
                        .iter()
                        .filter_map(|(path, _)| path.strip_prefix("film/"))
                        .map(|path| folder.join(path))
                        .collect();
                    if opening
                        .send(Ok(Opened {
                            scene: SceneInfo {
                                span: live.span,
                                time: live.time.time.clone(),
                                time_path: live.time.path,
                                quality: quality.clone(),
                                quality_name: live.quality_name,
                                quality_note: live.quality_note,
                                shaders,
                                final_samples: final_quality.samples,
                                has_cloth: film.scene.objects.iter().any(|object| {
                                    matches!(
                                        &object.build,
                                        rendom_scene::Build::Mesh {
                                            cloth_setup: Some(_),
                                            ..
                                        }
                                    )
                                }),
                            },
                            picture,
                        }))
                        .is_err()
                    {
                        return Ok(());
                    }
                    while let Ok(Request { job, cancel }) = requests.recv() {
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
                                let now = Instant::now();
                                let started = renderer.start_progressive(job.frame, |preview| {
                                    if cancel.load(Ordering::Acquire) {
                                        return false;
                                    }
                                    if let Some((samples, image)) = preview {
                                        return send
                                            .send(Message::Preview(Picture {
                                                image,
                                                job: Job {
                                                    frame: job.frame,
                                                    samples: Some(samples),
                                                },
                                                draw_ms: now.elapsed().as_secs_f64() * 1e3,
                                                gpu_ms: 0.0,
                                            }))
                                            .is_ok();
                                    }
                                    true
                                });
                                let result = started
                                    .and_then(|started| finish(&mut renderer, started, job, now));
                                if let Ok(mut kept) = cache.lock() {
                                    renderer.recycle(&gpu, &mut kept);
                                }
                                result
                            })()
                        } else {
                            draw(&mut renderer, job)
                        };
                        if send.send(Message::Done(result)).is_err() {
                            break;
                        }
                    }
                    if let Ok(mut kept) = cache.lock() {
                        renderer.recycle(&gpu, &mut kept);
                    }
                    Ok(())
                };
                if let Err(error) = beginning() {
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
        })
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
    Ok(renderer)
}

fn draw(renderer: &mut Renderer, job: Job) -> Result<Picture, Error> {
    let now = Instant::now();
    let started = renderer.start(job.frame)?;
    finish(renderer, started, job, now)
}

fn finish(
    renderer: &mut Renderer,
    started: rendom_render::Started,
    job: Job,
    now: Instant,
) -> Result<Picture, Error> {
    let (image, report) = renderer.finish_gpu_image(started)?;
    Ok(Picture {
        image,
        job,
        draw_ms: now.elapsed().as_secs_f64() * 1e3,
        gpu_ms: report.gpu_ms,
    })
}

struct Candidate {
    settings: bool,
    worker: Worker,
    changed: Vec<String>,
    stale: bool,
    window_started: Instant,
}

struct Pending {
    cancel: Option<Arc<AtomicBool>>,
    scheduled: Option<(u64, Instant)>,
    cancelled: bool,
    result: Option<Result<Picture, Error>>,
    began: Instant,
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
    first_frame_ms: f64,
    reloads: u64,
    reload_errors: u64,
}

struct Displayed {
    picture: Picture,
    size: (usize, usize),
    visible: bool,
    status: Option<String>,
    quality_name: String,
}

impl Displayed {
    fn show(
        &mut self,
        window: &mut Window,
        gpu: &Device,
        swapchain: &mut Swapchain,
        timeline: &mut Timeline,
        scene: &SceneInfo,
        clock: &PlayClock,
        input: &Input,
        selection: &Selection,
        status: Option<&str>,
        refining: bool,
        now: Instant,
    ) -> Result<f64, Error> {
        self.size = window.get_size();
        self.visible = input.visible(clock.is_paused(), now);
        self.status = status.map(str::to_owned);
        let frame = self.picture.job.frame;
        let cut = scene
            .span
            .cut_at(frame)
            .map_or(scene.span.name.as_str(), |cut| cut.name.as_str());
        let title = format!(
            "RENDOM play — {cut} | {frame}f | {}",
            if clock.is_paused() {
                "paused"
            } else {
                "playing"
            },
        );
        window.set_title(&title);
        let quality = match self.picture.job.samples {
            Some(samples) if samples < scene.final_samples => {
                format!("final {samples}/{}", scene.final_samples)
            }
            Some(_) => Quality::FILM.into(),
            None => self.quality_name.clone(),
        };
        let start = Instant::now();
        let scale = window::scale(window);
        let selected = if selection.manual_quality || selection.quality == Quality::FILM {
            selection.quality.as_str()
        } else {
            &scene.quality_name
        };
        let resolution = selection
            .size
            .filter(|&size| same_shape(size, scene.quality.size))
            .unwrap_or(scene.quality.size);
        let overlays = timeline.draw(
            gpu,
            self.size,
            scale,
            View {
                span: &scene.span,
                frame,
                cursor_frame: if clock.is_paused() {
                    clock.current_frame()
                } else {
                    frame
                },
                quality: &quality,
                draw_ms: self.picture.draw_ms,
                paused: clock.is_paused(),
                refining,
                visible: self.visible,
                loop_range: clock.has_loop().then(|| clock.range()),
                help: input.help.then_some(window::HELP),
                status,
                details: input.details,
                controls: Controls {
                    selected,
                    resolution,
                    pixels: input.pixels(),
                    fullscreen: input.fullscreen(),
                    menu: input.menu,
                    hovered: input.hovered,
                    pressed: input.pressed,
                },
            },
        )?;
        swapchain
            .present_view(
                &self.picture.image,
                (self.size.0 as u32, self.size.1 as u32),
                &overlays,
                input.viewport(),
                Layout::reserved(self.size, scale),
            )
            .map_err(rendom_render::error::of_card)?;
        Ok(start.elapsed().as_secs_f64() * 1e3)
    }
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

fn tell_position(clock: &PlayClock, displayed: &Displayed, scene: &SceneInfo) -> Value {
    let frame = displayed.picture.job.frame;
    json!({
        "frame": frame,
        "requested_frame": clock.current_frame(),
        "seconds": f64::from(frame) / scene.span.fps,
        "cut": scene.span.cut_at(frame).map(|cut| cut.name.as_str()),
        "paused": clock.is_paused(),
        "quality": displayed.quality_name,
        "size": [displayed.picture.image.desc().width, displayed.picture.image.desc().height],
        "range": clock.full_range(),
        "loop": clock.has_loop().then(|| clock.range()),
    })
}

fn placement_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(|dir| PathBuf::from(dir).join("rendom").join("play-window.json"))
}

fn read_size(path: &Path) -> Option<(usize, usize)> {
    let size: (usize, usize) = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let (w, h, _) = window::screen();
    ((320..=w).contains(&size.0) && (180..=h).contains(&size.1)).then_some(size)
}

fn save_size(path: &Path, size: (usize, usize)) {
    if let Some(folder) = path.parent() {
        let _ = std::fs::create_dir_all(folder);
    }
    let scratch = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&scratch, format!("[{},{}]", size.0, size.1)).is_ok()
        && std::fs::rename(&scratch, path).is_err()
    {
        let _ = std::fs::remove_file(scratch);
    }
}

pub(super) fn execute(asked: Asked) -> Result<(Value, Vec<String>), Error> {
    let _stop = PlayStopGuard::install();
    rendom_scene::keep_tables();
    let mut selection = Selection {
        quality: asked.quality.clone(),
        size: None,
        manual_quality: asked.quality_explicit,
        paused: asked.paused,
    };
    let live = load_live(&asked, &selection)?;
    if let Some(at) = &asked.at {
        resolve_moment(at, &live.time.time)?;
    }
    let mut control = match Server::bind(asked.port) {
        Ok(server) => Some(server),
        Err(error) if asked.port_explicit => return Err(error),
        Err(error) => {
            log("play", error.message);
            None
        }
    };
    let [width, height] = live.quality.size;
    window::prepare();
    let window_config = (!asked.once && asked.seconds.is_none())
        .then(placement_path)
        .flatten();
    let (win_w, win_h) = window_config
        .as_deref()
        .and_then(read_size)
        .unwrap_or_else(|| initial_window_size([width, height]));
    let gpu = Arc::new(
        Device::new(DeviceOptions {
            present: true,
            ..Default::default()
        })
        .map_err(rendom_render::error::of_card)?,
    );
    let card_info = gpu.info().clone();
    log(
        "gpu",
        format!("{}, driver {}", card_info.name, card_info.driver),
    );
    let mut window = Window::new(
        "RENDOM play",
        win_w,
        win_h,
        WindowOptions {
            resize: true,
            scale_mode: ScaleMode::AspectRatioStretch,
            ..WindowOptions::default()
        },
    )
    .map_err(|error| {
        Error::new(
            Failure::Engine,
            "play.window",
            format!("could not open playback window: {error}"),
            "run in an interactive desktop session",
        )
    })?;
    window.set_target_fps(0);
    window.set_key_repeat_delay(0.3);
    window.set_key_repeat_rate(1.0 / 24.0);
    let (w, h) = window.get_size();
    let mut swapchain = gpu
        .swapchain(&window, w as u32, h as u32, asked.uncapped)
        .map_err(rendom_render::error::of_card)?;
    let present_mode_name = swapchain.present_mode_name();
    let cache = Arc::new(Mutex::new(Cache::new()));
    let asked = Arc::new(asked);
    let mut files = Files::for_film(&asked.scene, asked.time.as_deref(), &[]);
    let mut worker = Worker::start(
        gpu.clone(),
        cache.clone(),
        asked.clone(),
        selection.clone(),
        StartAt::Initial,
        Some(live),
    )?;
    let opened = loop {
        window.update();
        if !window.is_open() || super::play_stop_requested() {
            return Ok((json!({"shown": 0, "dropped": 0}), vec![]));
        }
        match worker.opened.recv_timeout(WAIT_STEP) {
            Ok(result) => break result?,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(stopped()),
            Err(mpsc::RecvTimeoutError::Timeout) => (),
        }
    };
    let mut scene = opened.scene;
    if let Some(note) = scene.quality_note {
        log("play", note);
    }
    files.follow_shaders(&scene.shaders);
    let mut displayed = Displayed {
        picture: opened.picture,
        size: (w, h),
        visible: false,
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
    let mut input = Input::new(now);
    let mut windowed_size = (w, h);
    let mut timeline = Timeline::default();
    let mut stats = Stats::default();
    let mut candidate: Option<Candidate> = None;
    let mut reload_names = Vec::new();
    let mut settings_pending = false;
    let mut status = None;
    let mut pending: Option<Pending> = None;
    let mut seek = false;
    let mut clean = false;
    let mut last_poll = now;
    let mut replies = Vec::new();

    let present = displayed.show(
        &mut window,
        &gpu,
        &mut swapchain,
        &mut timeline,
        &scene,
        &clock,
        &input,
        &selection,
        scene.quality_note,
        false,
        now,
    )?;
    stats.first_frame_ms = displayed.picture.draw_ms;
    stats.draw_ms = displayed.picture.draw_ms;
    stats.gpu_ms = displayed.picture.gpu_ms;
    stats.present_ms = present;
    stats.presented = 1;
    clock.mark_first_shown(Instant::now());
    log(
        "play",
        format!(
            "first frame {} in {:.1} ms (gpu {:.1} ms, present {:.2} ms)",
            displayed.picture.job.frame,
            displayed.picture.draw_ms,
            displayed.picture.gpu_ms,
            present
        ),
    );

    loop {
        window.update();
        let now = Instant::now();
        let was_paused = clock.is_paused();
        let change = input.poll(
            &mut window,
            &mut clock,
            &scene.span,
            scene.quality.size,
            displayed.picture.job.frame,
            now,
        );
        let client = window.get_size();
        if !input.fullscreen() && client.0 >= 320 && client.1 >= 180 {
            windowed_size = client;
        }
        if change.quit {
            break;
        }
        let mut repaint = change.redraw;
        let mut cancel = change.cancel_clean;
        let mut supersede = change.seek && !change.scrubbing;
        seek |= change.seek;
        if let Some((socket, request)) = control.as_mut().and_then(|server| server.poll(now)) {
            match request
                .and_then(|request| request.apply(&mut clock, &scene.span, &scene.time, now))
            {
                Ok(true) => {
                    cancel = true;
                    supersede = true;
                    seek = true;
                    repaint = true;
                    // Reply after presentation so a client can use the returned frame as proof.
                    replies.push(socket);
                }
                Ok(false) => control::reply(socket, Ok(tell_position(&clock, &displayed, &scene))),
                Err(error) => control::reply(socket, Err(error)),
            }
        }

        let selection_changed = match change.selection {
            Some(Choice::Quality(quality)) => {
                selection.quality = quality.into();
                selection.manual_quality = true;
                true
            }
            Some(Choice::Resolution(size)) => {
                selection.size = Some(size);
                true
            }
            _ => false,
        };
        if selection_changed
            || (selection.quality == Quality::FILM && was_paused != clock.is_paused())
        {
            selection.paused = clock.is_paused();
            settings_pending = true;
            cancel = true;
            if let Some(candidate) = &mut candidate {
                candidate.stale = true;
            }
        }

        if last_poll.elapsed() >= SAVE_POLL {
            last_poll = now;
            let changed = files.changed();
            if !changed.is_empty() {
                cancel = true;
                reload_names = changed.iter().map(|(path, _)| shown(path)).collect();
                files = Files::for_film(&asked.scene, asked.time.as_deref(), &scene.shaders);
                if let Some(candidate) = &mut candidate {
                    candidate.stale = true;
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
                        Ok(opened) => {
                            stats.reloads += u64::from(!opening.changed.is_empty());
                            status = None;
                            scene = opened.scene;
                            files.follow_shaders(&scene.shaders);
                            worker = opening.worker;
                            pending = None;
                            clock.update_span(
                                scene.span.start_frame,
                                scene.span.len(),
                                scene.span.fps,
                                now,
                            );
                            clock.seek(scene.span.playable(clock.current_frame(), true), now);
                            if opened.picture.job.frame == clock.current_frame() {
                                displayed.picture = opened.picture;
                                displayed.quality_name = scene.quality_name.clone();
                                repaint = true;
                                seek = false;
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
                            stats.reload_errors += u64::from(!opening.changed.is_empty());
                            let line = save_error(
                                &error,
                                opening.changed.first().map_or("scene", String::as_str),
                            );
                            log("play", format!("save error [{}]: {line}", error.code));
                            status = Some(line);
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
                    None,
                )?,
                changed: std::mem::take(&mut reload_names),
                stale: false,
                window_started: now,
            });
        }
        if cancel {
            repaint |= clean;
            clean = false;
        }
        if let Some(wait) = &mut pending {
            // A scrub may be faster than drawing. Show completed scrub pictures in
            // order while keeping only the latest requested destination queued.
            let seek_invalidates =
                seek && (supersede || wait.scheduled.is_some() || wait.cancel.is_some());
            wait.cancelled |=
                seek_invalidates || (cancel && wait.cancel.is_some()) || status.is_some();
            if wait.cancelled
                && let Some(stop) = &wait.cancel
            {
                stop.store(true, Ordering::Release);
            }
            if wait.result.is_none() {
                match worker.pictures.try_recv() {
                    Ok(Message::Preview(picture)) if !wait.cancelled => {
                        displayed.picture = picture;
                        displayed.quality_name = Quality::FILM.into();
                        repaint = true;
                    }
                    Ok(Message::Preview(_)) | Err(mpsc::TryRecvError::Empty) => (),
                    Ok(Message::Done(result)) => wait.result = Some(result),
                    Err(mpsc::TryRecvError::Disconnected) => wait.result = Some(Err(stopped())),
                }
            }
            if wait.result.is_some()
                && (wait.cancelled || wait.scheduled.is_none_or(|(_, date)| now >= date))
            {
                let mut past = pending.take().expect("frame request");
                let result = past.result.take().expect("rendered frame");
                if !past.cancelled {
                    match result {
                        Ok(picture) => {
                            stats.draw_ms += picture.draw_ms;
                            stats.gpu_ms += picture.gpu_ms;
                            if let Some((slot, _)) = past.scheduled {
                                clock.record_shown(slot, picture.job.frame);
                            }
                            if picture.job.samples == Some(scene.final_samples) {
                                clean = false;
                            }
                            displayed.quality_name = if picture.job.samples.is_some() {
                                Quality::FILM.into()
                            } else {
                                scene.quality_name.clone()
                            };
                            displayed.picture = picture;
                            repaint = true;
                        }
                        Err(error) => {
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
        let setting_wait = candidate
            .as_ref()
            .is_some_and(|candidate| candidate.settings);
        let line = status
            .as_deref()
            .or(setting_wait.then_some("Drawing the selected picture"))
            .or((!clock.is_paused() && selection.quality == Quality::FILM)
                .then_some("Playing a preview of final"))
            .or(cloth_wait.then_some("Updating the cloth scene in the background"))
            .or(scene
                .quality_note
                .filter(|_| clock.elapsed(now) < Duration::from_secs(5)));
        if repaint
            || displayed.status.as_deref() != line
            || displayed.size != window.get_size()
            || displayed.visible != input.visible(clock.is_paused(), now)
        {
            let present = displayed.show(
                &mut window,
                &gpu,
                &mut swapchain,
                &mut timeline,
                &scene,
                &clock,
                &input,
                &selection,
                line,
                clean || setting_wait,
                now,
            )?;
            stats.present_ms += present;
            stats.presented += 1;
        }
        if pending.is_none() {
            let waiting_for_preview =
                setting_wait && !clock.is_paused() && scene.quality_name == Quality::FILM;
            let job = if waiting_for_preview {
                None
            } else if seek && status.is_none() {
                seek = false;
                Some((
                    Job {
                        frame: clock.current_frame(),
                        samples: None,
                    },
                    None,
                ))
            } else if clock.is_paused() && candidate.is_none() && status.is_none() && clean {
                Some((
                    Job {
                        frame: clock.current_frame(),
                        samples: Some(scene.final_samples),
                    },
                    None,
                ))
            } else if !clock.is_paused() && status.is_none() {
                let action = if asked.uncapped {
                    let slot = clock.last_shown_slot.map_or(0, |slot| slot + 1);
                    if asked
                        .seconds
                        .is_some_and(|s| clock.elapsed(now).as_secs_f64() >= s)
                        || (asked.once && slot >= clock.playback_len())
                    {
                        NextAction::Done
                    } else {
                        NextAction::Draw {
                            slot,
                            frame: clock.frame_for_slot(slot),
                            present_at: now,
                            skipped_before: 0,
                        }
                    }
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
                        Some((
                            Job {
                                frame,
                                samples: None,
                            },
                            Some((slot, present_at)),
                        ))
                    }
                }
            } else {
                None
            };
            if let Some((job, scheduled)) = job {
                let cancel = job.samples.map(|_| Arc::new(AtomicBool::new(false)));
                worker
                    .work
                    .send(Request {
                        job,
                        cancel: cancel.clone(),
                    })
                    .map_err(|_| stopped())?;
                pending = Some(Pending {
                    cancel,
                    scheduled,
                    cancelled: false,
                    result: None,
                    began: now,
                });
            }
        }

        if !replies.is_empty()
            && ((!seek
                && displayed.picture.job.frame == clock.current_frame()
                && pending.as_ref().is_none_or(|wait| wait.scheduled.is_some()))
                || status.is_some())
        {
            let answer = tell_position(&clock, &displayed, &scene);
            for socket in replies.drain(..) {
                control::reply(socket, Ok(answer.clone()));
            }
        }
        std::thread::sleep(WAIT_STEP);
    }

    if let Some(path) = window_config {
        save_size(&path, windowed_size);
    }
    drop(candidate);
    drop(worker);
    drop(swapchain);
    drop(window);
    gpu.check().map_err(rendom_render::error::of_card)?;
    let wall_s = clock.elapsed(Instant::now()).as_secs_f64();
    let shown_count = clock.shown();
    let dropped_count = clock.dropped();
    let frames = shown_count.max(1) as f64;
    let data = json!({
        "shot": scene.span.name, "scene": shown(&asked.scene), "time": shown(&scene.time_path),
        "quality": scene.quality_name, "size": scene.quality.size, "samples": scene.quality.samples,
        "range": [scene.span.start_frame, scene.span.end_frame], "film_fps": scene.span.fps,
        "uncapped": asked.uncapped, "swapchain": true, "present_mode": present_mode_name,
        "shown": shown_count, "dropped": dropped_count, "shown_fps": shown_count as f64 / wall_s,
        "effective_fps": (shown_count + dropped_count) as f64 / wall_s, "wall_ms": wall_s * 1e3,
        "first_frame_ms": stats.first_frame_ms, "avg_draw_ms": stats.draw_ms / frames,
        "avg_gpu_ms": stats.gpu_ms / frames, "avg_present_ms": stats.present_ms / stats.presented.max(1) as f64,
        "reloads": stats.reloads, "reload_errors": stats.reload_errors,
        "card": {"name": card_info.name, "driver": card_info.driver},
    });
    Ok((data, vec![]))
}
