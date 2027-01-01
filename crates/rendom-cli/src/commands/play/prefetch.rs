use super::ShotSpan;
use super::background::{Background, Kind, Ready, Setup, Update, Work};
use super::frame_store::{Hover, Location, Picture, Store};
use super::range::Range;
use super::timeline::Preview;
use crate::commands::cache::raster::{Form, showing_needs_rebuild, showing_size};
use rendom_core::{Error, Failure};
use rendom_gpu::{Device, Image};
use rendom_render::Cache;
use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const QUIET: Duration = Duration::from_millis(220);
const SCHEDULE: Duration = Duration::from_millis(48);
const MAX_PENDING_CAPTURES: usize = 4;

pub(super) struct Prefetch {
    pub store: Store,
    worker: Option<Background>,
    retiring: Vec<Background>,
    setup: Option<Setup>,
    hover: Option<Hover>,
    hover_visible: bool,
    quiet_since: Instant,
    next_work: Instant,
    thumb_turn: bool,
    enabled_since: Instant,
    pub thumbnail_ms: Vec<f64>,
    pub hover_ms: Vec<f64>,
    hover_reported: bool,
    warmed_failed: bool,
    showing_size: [u32; 2],
    attempted: BTreeSet<u32>,
    staged_showing_attempted: BTreeSet<u32>,
    staged_full_attempted: BTreeSet<u32>,
    rebuild_attempted: BTreeSet<u32>,
    pending_captures: VecDeque<(u32, Image)>,
}

impl Prefetch {
    pub fn new(now: Instant) -> Self {
        Self {
            store: Store::default(),
            worker: None,
            retiring: Vec::new(),
            setup: None,
            hover: None,
            hover_visible: false,
            quiet_since: now,
            next_work: now,
            thumb_turn: true,
            enabled_since: now,
            thumbnail_ms: Vec::new(),
            hover_ms: Vec::new(),
            hover_reported: false,
            warmed_failed: false,
            showing_size: [0, 0],
            attempted: BTreeSet::new(),
            staged_showing_attempted: BTreeSet::new(),
            staged_full_attempted: BTreeSet::new(),
            rebuild_attempted: BTreeSet::new(),
            pending_captures: VecDeque::new(),
        }
    }

    pub fn setup(&mut self, setup: Setup, keep_old: bool, now: Instant) {
        self.retire_worker();
        if self.showing_size == [0, 0] {
            self.showing_size = showing_size(setup.quality.size, [0, 0]);
        } else {
            self.showing_size = showing_size(setup.quality.size, self.showing_size);
        }
        self.store.showing_target = self.showing_size;
        if let Some(old_setup) = self.setup.replace(setup) {
            let _ = std::thread::Builder::new()
                .name("play drop old prefetch".into())
                .spawn(move || drop(old_setup));
        }
        self.store.invalidate(keep_old);
        self.next_work = now;
        self.warmed_failed = false;
        self.attempted.clear();
        self.staged_showing_attempted.clear();
        self.staged_full_attempted.clear();
        self.rebuild_attempted.clear();
        self.pending_captures.clear();
    }

    pub fn set_showing_size(&mut self, full_size: [u32; 2], viewport: [u32; 2]) {
        let desired = showing_size(full_size, viewport);
        if showing_needs_rebuild(self.showing_size, desired) {
            self.rebuild_attempted.clear();
        }
        self.showing_size = desired;
        self.store.showing_target = desired;
    }

    pub fn same_scene_setup_active(&self) -> bool {
        self.setup.is_some()
    }

    pub fn stale(&mut self, now: Instant) {
        self.retire_worker();
        self.setup = None;
        self.store.invalidate(true);
        self.quiet_since = now;
        self.staged_showing_attempted.clear();
        self.staged_full_attempted.clear();
        self.rebuild_attempted.clear();
        self.pending_captures.clear();
    }

    pub fn activity(&mut self, now: Instant, priority: bool) {
        self.quiet_since = now;
        if let Some(worker) = &self.worker
            && let Some((frame, kind)) = worker.current()
            && matches!(
                kind,
                Kind::Keep | Kind::Thumbnail | Kind::Stage | Kind::RebuildShowing
            )
            && (priority
                || matches!(kind, Kind::Keep | Kind::Stage | Kind::RebuildShowing)
                || self.hover.as_ref().is_none_or(|hover| hover.frame != frame))
        {
            worker.cancel();
        }
    }

    pub fn hover(&mut self, at: Option<(u32, f32)>, now: Instant) -> bool {
        let Some((frame, x)) = at else {
            self.hover = None;
            self.hover_reported = false;
            return std::mem::take(&mut self.hover_visible);
        };
        let old = self
            .hover
            .as_ref()
            .map(|hover| (hover.frame, hover.x.round()));
        let changed = old.is_none_or(|(prior, _)| prior != frame);
        if changed {
            self.store.retry_hover(frame);
            self.hover = Some(Hover::new(frame, x, now));
            self.hover_reported = false;
            if let Some(worker) = &self.worker
                && worker.current().is_some_and(|(active, kind)| {
                    active != frame
                        && matches!(
                            kind,
                            Kind::Keep | Kind::Thumbnail | Kind::Stage | Kind::RebuildShowing
                        )
                })
            {
                worker.cancel();
            }
        } else if let Some(hover) = &mut self.hover {
            hover.x = x;
        }
        let visible =
            self.hover_visible || self.hover.as_ref().is_some_and(|hover| hover.ready(now));
        let repaint = visible && (!self.hover_visible || old != Some((frame, x.round())));
        self.hover_visible = visible;
        repaint
    }

    pub fn preview(&mut self, fps: f64, now: Instant) -> Option<Preview> {
        let hover = self.hover.as_ref().filter(|_| self.hover_visible)?;
        let image = self.store.hover(hover.frame, fps);
        if !self.hover_reported && matches!(image, super::frame_store::HoverImage::Ready(_)) {
            if self.hover_ms.len() < 512 {
                self.hover_ms
                    .push(now.saturating_duration_since(hover.since).as_secs_f64() * 1000.0);
            }
            self.hover_reported = true;
        }
        Some(Preview {
            frame: hover.frame,
            x: hover.x,
            image,
        })
    }

    pub fn set_enabled(&mut self, enabled: bool, now: Instant) {
        self.store.enabled = enabled;
        self.enabled_since = now;
        if !enabled
            && let Some(worker) = &self.worker
            && worker.current().is_some_and(|(_, kind)| {
                matches!(
                    kind,
                    Kind::Keep | Kind::Thumbnail | Kind::Stage | Kind::RebuildShowing
                )
            })
        {
            worker.cancel();
        }
    }

    pub fn poll(&mut self, centre: u32) -> (bool, Option<(u32, Result<Picture, Error>)>) {
        let Some(worker) = &mut self.worker else {
            return (false, None);
        };
        let mut changed = false;
        for update in worker.updates() {
            changed = true;
            match update {
                Update::Initialized {
                    keys,
                    disk,
                    disk_limit,
                    memory_limit,
                    final_ready,
                } => {
                    self.store.activate(keys, disk, final_ready);
                    self.store.disk_limit = disk_limit;
                    self.store.memory_limit = memory_limit;
                    self.store.trim_memory(centre);
                }
                Update::Disk(disk) => self.store.disk = disk,
                Update::Card(limit) => {
                    self.store.card_limit = limit;
                    self.store.trim_card(centre);
                }
            }
        }
        let Some(done) = worker.poll() else {
            return (changed, None);
        };
        let revision = self.store.revision;
        let frame = done.frame;
        match done.result {
            Ok(Ready::Thumbnail(thumb)) => {
                if self.thumbnail_ms.len() < 512 {
                    self.thumbnail_ms.push(done.elapsed_ms);
                }
                self.store.insert_thumb(revision, thumb, centre);
                (true, None)
            }
            Ok(Ready::Kept {
                full,
                showing,
                card_full,
                card_showing,
                preview,
            }) => {
                // Insert Showing first so even under tight memory it stays ahead of Full.
                self.store.insert_picture(revision, frame, showing, centre);
                self.store.insert_picture(revision, frame, full, centre);
                if let Some(card_showing) = card_showing {
                    self.store
                        .insert_picture(revision, frame, card_showing, centre);
                }
                if let Some(card_full) = card_full {
                    self.store
                        .insert_picture(revision, frame, card_full, centre);
                }
                self.store.insert_thumb(revision, preview, centre);
                (true, None)
            }
            Ok(Ready::Staged { picture, preview }) => {
                self.store.insert_picture(revision, frame, picture, centre);
                if let Some(preview) = preview {
                    self.store.insert_thumb(revision, preview, centre);
                }
                (true, None)
            }
            Ok(Ready::RebuiltShowing { picture }) => {
                self.store.insert_picture(revision, frame, picture, centre);
                (true, None)
            }
            Ok(Ready::Uploaded {
                picture,
                raster,
                preview,
            }) => {
                self.store.insert_picture(
                    revision,
                    frame,
                    Picture {
                        image: Location::Memory(raster),
                        quality: picture.quality.clone(),
                        final_ready: picture.final_ready,
                        form: picture.form,
                    },
                    centre,
                );
                if let Some(preview) = preview {
                    self.store.insert_thumb(revision, preview, centre);
                }
                if let Location::Card(image) = &picture.image {
                    self.store.insert_picture(
                        revision,
                        frame,
                        Picture {
                            image: Location::Card(image.clone()),
                            quality: picture.quality.clone(),
                            final_ready: picture.final_ready,
                            form: picture.form,
                        },
                        centre,
                    );
                }
                (true, Some((frame, Ok(picture))))
            }
            Ok(Ready::Miss) if matches!(done.kind, Kind::Upload | Kind::Ahead) => {
                let miss = Error::new(
                    Failure::NotFound,
                    "play.cache_miss",
                    "Frame cache miss",
                    "draw the frame",
                );
                (true, Some((frame, Err(miss))))
            }
            Err(error) if matches!(done.kind, Kind::Upload | Kind::Ahead) => {
                (changed, Some((frame, Err(error))))
            }
            Err(error) if error.code == "render.cancelled" => {
                if done.kind == Kind::Keep {
                    self.attempted.remove(&frame);
                }
                if done.kind == Kind::Stage {
                    self.staged_showing_attempted.remove(&frame);
                    self.staged_full_attempted.remove(&frame);
                }
                if done.kind == Kind::RebuildShowing {
                    self.rebuild_attempted.remove(&frame);
                }
                (changed, None)
            }
            Err(_) if done.kind == Kind::Thumbnail => {
                self.store.fail_thumb(revision, frame);
                (true, None)
            }
            Ok(Ready::Miss) | Err(_) => {
                self.warmed_failed |= done.kind == Kind::Keep;
                (changed, None)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn warm(
        &mut self,
        gpu: &Device,
        cache: &Arc<Mutex<Cache>>,
        span: &ShotSpan,
        visible: Range,
        loop_range: Option<(u32, u32)>,
        centre: u32,
        now: Instant,
        paused: bool,
        pixels: bool,
        foreground_clear: bool,
    ) {
        let Some(setup) = self.setup.as_ref() else {
            return;
        };
        if !self.store.enabled && !self.hover_visible {
            return;
        }
        if self.worker.is_none() {
            self.worker = Background::new(gpu.clone(), Arc::clone(cache), setup.clone()).ok();
        }
        let Some(worker) = &mut self.worker else {
            return;
        };
        if worker.current().is_some() {
            return;
        }

        let playback_range = loop_range.unwrap_or((span.start_frame, span.end_frame - 1));
        self.store.play_range = (!paused).then_some(playback_range);
        let full_bytes = u64::from(setup.quality.size[0])
            * u64::from(setup.quality.size[1])
            * if setup.quality.way == rendom_render::Way::Full
                && setup.quality.file == rendom_render::FileFormat::Png16Small
            {
                8
            } else {
                4
            };
        let show_target = showing_size(setup.quality.size, self.showing_size);
        let showing_bytes = u64::from(show_target[0]) * u64::from(show_target[1]) * 4;
        let ahead_form = if pixels { Form::Full } else { Form::Showing };
        let ahead_bytes = match ahead_form {
            Form::Full => full_bytes,
            Form::Showing => showing_bytes,
        };

        // Get the next display images ahead of the clock. Showing forms are ~8 MB at 1080p
        // so the card holds a generous forward window without pushing the scene out.
        if self.store.enabled && self.store.card_limit > 0 {
            let (first, last) = playback_range;
            let count = u64::from(last - first) + 1;
            let position = u64::from(centre.clamp(first, last) - first);
            let ahead = (self.store.card_limit / ahead_bytes.max(1))
                .saturating_sub(1)
                .min(if paused { 2 } else { 8 });
            for step in 1..=count.saturating_sub(1).min(ahead) {
                let frame = first + ((position + step) % count) as u32;
                if self.store.has_card_form(frame, ahead_form) {
                    continue;
                }
                let raster = self.store.raster_form(frame, ahead_form);
                let available = raster.is_some()
                    || self.store.has_disk_form(frame, ahead_form)
                    || (ahead_form == Form::Showing && self.store.has_disk_form(frame, Form::Full));
                if available {
                    worker.try_start(
                        frame,
                        Work::Load {
                            form: ahead_form,
                            raster,
                            ahead: true,
                            showing_size: show_target,
                        },
                    );
                    return;
                }
            }
        }
        if self.store.enabled {
            while let Some((frame, _)) = self.pending_captures.front() {
                let frame = *frame;
                if self.store.key(frame).is_none() {
                    // Keys arrive with Update::Initialized shortly after worker start.
                    break;
                }
                let (_, image) = self.pending_captures.pop_front().expect("queued capture");
                if self.store.raster_form(frame, Form::Showing).is_some()
                    && self.store.has_disk_form(frame, Form::Showing)
                    && self.store.has_disk_form(frame, Form::Full)
                {
                    continue;
                }
                if worker.try_start(
                    frame,
                    Work::Capture {
                        image,
                        showing_size: show_target,
                    },
                ) {
                    return;
                }
                break;
            }
        }
        // Background cold-start staging of Showing forms from disk (playhead first) runs
        // even while paused or once the playhead read-ahead window is full.
        if self.store.enabled
            && !paused
            && self.store.memory_room_for_showing(showing_bytes)
            && let Some(frame) = self.store.disk_warm_candidate(
                span,
                loop_range,
                centre,
                Form::Showing,
                &self.staged_showing_attempted,
            )
            && worker.try_start(frame, Work::Stage { form: Form::Showing })
        {
            self.staged_showing_attempted.insert(frame);
            return;
        }
        if !paused || now < self.next_work || !foreground_clear {
            return;
        }
        let exact = self
            .hover
            .as_ref()
            .filter(|_| self.hover_visible)
            .map(|hover| hover.frame)
            .filter(|&frame| !self.store.has_thumb(frame));
        if exact.is_none()
            && (!self.store.enabled
                || now - self.quiet_since < QUIET
                || now - self.enabled_since < QUIET)
        {
            return;
        }
        self.next_work = now + SCHEDULE;
        if exact.is_none() && self.store.enabled {
            // 1. Stage all Showing forms from disk into RAM first (playhead first, ~1.9 GB total).
            if self.store.memory_room_for_showing(showing_bytes)
                && let Some(frame) = self.store.disk_warm_candidate(
                    span,
                    loop_range,
                    centre,
                    Form::Showing,
                    &self.staged_showing_attempted,
                )
                && worker.try_start(frame, Work::Stage { form: Form::Showing })
            {
                self.staged_showing_attempted.insert(frame);
                return;
            }
            // 2. If the window grew significantly, rebuild Showing forms from Full on the card.
            if let Some(frame) = self.store.showing_rebuild_candidate(
                span,
                loop_range,
                centre,
                &self.rebuild_attempted,
            ) {
                let full = self.store.raster_form(frame, Form::Full);
                if worker.try_start(
                    frame,
                    Work::RebuildShowing {
                        full,
                        showing_size: show_target,
                    },
                ) {
                    self.rebuild_attempted.insert(frame);
                    return;
                }
            }
            // 3. Stage nearby Full forms from disk into remaining RAM headroom.
            if self.store.memory_room(full_bytes)
                && let Some(frame) = self.store.disk_warm_candidate(
                    span,
                    loop_range,
                    centre,
                    Form::Full,
                    &self.staged_full_attempted,
                )
                && worker.try_start(frame, Work::Stage { form: Form::Full })
            {
                self.staged_full_attempted.insert(frame);
                return;
            }
        }
        let coarse = exact.or_else(|| self.store.thumbnail_candidate(span, visible, centre, true));
        let thumb = coarse
            .or_else(|| self.store.thumbnail_candidate(span, visible, centre, false))
            .or_else(|| {
                let whole_shot =
                    Range::new(f64::from(span.start_frame), f64::from(span.end_frame - 1));
                self.store
                    .thumbnail_candidate(span, whole_shot, centre, false)
            });
        let can_keep = !self.warmed_failed
            && self.store.key(centre).is_some()
            && (self.store.memory_limit > 0 || self.store.disk_limit > 0);
        let kept = if can_keep && (thumb.is_none() || coarse.is_none() && !self.thumb_turn) {
            self.store.picture_candidate(
                span,
                loop_range,
                centre,
                self.store.final_ready,
                &self.attempted,
            )
        } else {
            None
        };
        let job = kept
            .map(|frame| {
                (
                    frame,
                    Work::Keep {
                        showing_size: show_target,
                    },
                )
            })
            .or_else(|| thumb.map(|frame| (frame, Work::Thumbnail)));
        if let Some((frame, work)) = job {
            self.thumb_turn = matches!(work, Work::Keep { .. });
            if worker.try_start(frame, work) && self.thumb_turn {
                self.attempted.insert(frame);
            }
        }
    }

    pub fn allows_samples(&self, samples: Option<u32>) -> bool {
        samples.is_none_or(|samples| {
            self.setup.as_ref().is_some_and(|setup| {
                setup.quality_name == rendom_render::Quality::FILM
                    && setup.quality.samples == samples
            })
        })
    }

    pub fn capture(&mut self, frame: u32, image: Image) {
        if !self.store.enabled
            || !self
                .setup
                .as_ref()
                .is_some_and(|setup| setup.foreground.is_some())
        {
            return;
        }
        if self.store.key(frame).is_some()
            && self.store.raster_form(frame, Form::Showing).is_some()
            && self.store.has_disk_form(frame, Form::Showing)
            && self.store.has_disk_form(frame, Form::Full)
        {
            return;
        }
        let target = self
            .setup
            .as_ref()
            .map_or(self.showing_size, |setup| {
                showing_size(setup.quality.size, self.showing_size)
            });
        if self.store.key(frame).is_some()
            && self.pending_captures.is_empty()
            && let Some(worker) = &mut self.worker
            && worker.try_start(
                frame,
                Work::Capture {
                    image: image.clone(),
                    showing_size: target,
                },
            )
        {
            return;
        }
        self.pending_captures.retain(|(queued, _)| *queued != frame);
        while self.pending_captures.len() >= MAX_PENDING_CAPTURES {
            self.pending_captures.pop_front();
        }
        self.pending_captures.push_back((frame, image));
    }

    /// Keep a live picture on the card without starting a competing readback.
    pub fn keep_live_card(&mut self, frame: u32, image: Image, quality: String, centre: u32) {
        if self.store.enabled && self.store.key(frame).is_some() {
            self.store.insert_picture(
                self.store.revision,
                frame,
                Picture {
                    image: Location::Card(image),
                    final_ready: quality == rendom_render::Quality::FILM,
                    quality,
                    form: Form::Full,
                },
                centre,
            );
        }
    }

    pub fn uploading(&self, frame: u32) -> bool {
        self.worker
            .as_ref()
            .and_then(Background::current)
            .is_some_and(|(active, kind)| {
                active == frame && matches!(kind, Kind::Ahead | Kind::Upload)
            })
    }

    #[allow(dead_code)]
    pub fn upload(&mut self, frame: u32) -> bool {
        self.upload_form(frame, true)
    }

    pub fn upload_form(&mut self, frame: u32, need_full: bool) -> bool {
        if !self.store.enabled {
            return false;
        }
        if self.uploading(frame) {
            return true;
        }
        let form = if need_full { Form::Full } else { Form::Showing };
        let raster = self.store.raster_form(frame, form);
        let available = raster.is_some()
            || self.store.has_disk_form(frame, form)
            || (form == Form::Showing && self.store.has_disk_form(frame, Form::Full));
        if !available {
            return false;
        }
        let target = self
            .setup
            .as_ref()
            .map_or(self.showing_size, |setup| {
                showing_size(setup.quality.size, self.showing_size)
            });
        self.worker.as_mut().is_some_and(|worker| {
            worker.try_start(
                frame,
                Work::Load {
                    form,
                    raster,
                    ahead: false,
                    showing_size: target,
                },
            )
        })
    }

    fn retire_worker(&mut self) {
        self.retiring.retain(|worker| !worker.is_finished());
        if let Some(worker) = self.worker.take() {
            worker.request_stop();
            self.retiring.push(worker);
        }
    }

    pub fn request_stop(&mut self) {
        if let Some(worker) = &self.worker {
            worker.request_stop();
        }
        self.pending_captures.clear();
    }

    pub fn shutdown(mut self) -> serde_json::Value {
        self.request_stop();
        for worker in self.retiring.drain(..) {
            worker.shutdown();
        }
        if let Some(worker) = self.worker.take() {
            if let Some(disk) = worker.shutdown() {
                self.store.disk = disk;
            }
        }
        self.store.state()
    }
}
