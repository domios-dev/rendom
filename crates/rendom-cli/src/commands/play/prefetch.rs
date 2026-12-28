use super::ShotSpan;
use super::background::{Background, Kind, Ready, Setup, Work};
use super::frame_store::{GPU_BYTES, Hover, Location, Picture, SYSTEM_BYTES, Store, THUMB_BYTES};
use super::range::Range;
use super::timeline::Preview;
use rendom_core::Error;
use rendom_gpu::Device;
use std::time::{Duration, Instant};

const QUIET: Duration = Duration::from_millis(220);
const SCHEDULE: Duration = Duration::from_millis(48);

pub(super) struct Prefetch {
    pub store: Store,
    worker: Option<Background>,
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
}

impl Prefetch {
    pub fn new(now: Instant) -> Self {
        Self {
            store: Store::default(),
            worker: None,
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
        }
    }

    pub fn setup(&mut self, setup: Setup, keep_old: bool, now: Instant) {
        self.worker.take();
        self.setup = Some(setup);
        self.store.invalidate(keep_old);
        self.next_work = now;
        self.warmed_failed = false;
    }

    pub fn same_scene_setup_active(&self) -> bool {
        self.setup.is_some()
    }

    pub fn stale(&mut self, now: Instant) {
        self.worker.take();
        self.setup = None;
        self.store.invalidate(true);
        self.quiet_since = now;
    }

    pub fn activity(&mut self, now: Instant, priority: bool) {
        self.quiet_since = now;
        if let Some(worker) = &self.worker
            && let Some((frame, kind)) = worker.current()
            && kind != Kind::Upload
            && (priority
                || kind == Kind::Keep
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
                && worker
                    .current()
                    .is_some_and(|(active, kind)| active != frame && kind != Kind::Upload)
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
            && worker
                .current()
                .is_some_and(|(_, kind)| kind != Kind::Upload)
        {
            worker.cancel();
        }
    }

    pub fn poll(&mut self, centre: u32) -> (bool, Option<(u32, Result<Picture, Error>)>) {
        let Some(done) = self.worker.as_mut().and_then(Background::poll) else {
            return (false, None);
        };
        match done.result {
            Ok(Ready::Thumbnail(thumb)) => {
                if self.thumbnail_ms.len() < 512 {
                    self.thumbnail_ms.push(done.elapsed_ms);
                }
                self.store.insert_thumb(self.store.revision, thumb, centre);
                (true, None)
            }
            Ok(Ready::Kept(picture)) => {
                self.store
                    .insert_picture(self.store.revision, done.frame, picture, centre);
                (true, None)
            }
            Ok(Ready::Uploaded(picture)) => (false, Some((done.frame, Ok(picture)))),
            Err(error) if done.kind == Kind::Upload => (false, Some((done.frame, Err(error)))),
            Err(error) if error.code == "render.cancelled" => (false, None),
            Err(_) if done.kind == Kind::Thumbnail => {
                self.store.fail_thumb(self.store.revision, done.frame);
                (true, None)
            }
            Err(_) => {
                self.warmed_failed = true;
                (false, None)
            }
        }
    }

    pub fn warm(
        &mut self,
        gpu: &Device,
        span: &ShotSpan,
        visible: Range,
        loop_range: Option<(u32, u32)>,
        centre: u32,
        now: Instant,
        paused: bool,
        foreground_clear: bool,
    ) {
        if !paused
            || now < self.next_work
            || !foreground_clear
            || self
                .worker
                .as_ref()
                .is_some_and(|worker| worker.current().is_some())
        {
            return;
        }
        let Some(setup) = self.setup.as_ref() else {
            return;
        };
        let hover = self
            .hover
            .as_ref()
            .filter(|_| self.hover_visible)
            .map(|h| h.frame);
        let exact = hover.filter(|&frame| !self.store.has_thumb(frame));
        if exact.is_none()
            && (!self.store.enabled
                || now - self.quiet_since < QUIET
                || now - self.enabled_since < QUIET)
        {
            return;
        }
        self.next_work = now + SCHEDULE;
        let coarse = exact.or_else(|| self.store.thumbnail_candidate(span, visible, centre, true));
        let thumb = coarse.or_else(|| self.store.thumbnail_candidate(span, visible, centre, false));
        let frame_bytes = setup
            .quality
            .size
            .map(u64::from)
            .into_iter()
            .product::<u64>()
            * 8;
        let in_memory = self.store.card_bytes + frame_bytes > GPU_BYTES;
        let can_keep = !self.warmed_failed
            && (!in_memory
                || self.store.host_bytes + frame_bytes <= SYSTEM_BYTES - THUMB_BYTES as u64);
        let final_ready = setup.quality_name == rendom_render::Quality::FILM;
        let kept = if can_keep && (thumb.is_none() || coarse.is_none() && !self.thumb_turn) {
            self.store
                .picture_candidate(span, loop_range, centre, final_ready)
        } else {
            None
        };
        let job = kept
            .map(|frame| (frame, Work::Keep { in_memory }))
            .or_else(|| thumb.map(|frame| (frame, Work::Thumbnail)));
        if let Some((frame, work)) = job {
            self.thumb_turn = matches!(work, Work::Keep { .. });
            if self.worker.is_none()
                && let Some(setup) = self.setup.clone()
            {
                self.worker = Background::new(gpu.clone(), setup).ok();
            }
            if let Some(worker) = &mut self.worker {
                worker.try_start(frame, work);
            }
        }
    }

    pub fn uploading(&self, frame: u32) -> bool {
        self.worker.as_ref().and_then(Background::current) == Some((frame, Kind::Upload))
    }

    pub fn upload(&mut self, frame: u32) -> bool {
        let Some(picture) = self.store.picture(frame) else {
            return false;
        };
        let Location::Memory { size, rgba } = &picture.image else {
            return false;
        };
        let Some(worker) = &mut self.worker else {
            return false;
        };
        worker.try_start(
            frame,
            Work::Upload {
                size: *size,
                rgba: rgba.clone(),
                quality: picture.quality.clone(),
                final_ready: picture.final_ready,
            },
        )
    }

    pub fn shutdown(mut self) {
        if let Some(worker) = self.worker.take() {
            worker.shutdown();
        }
    }
}
