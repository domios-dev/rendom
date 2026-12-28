use super::ShotSpan;
use super::range::Range;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) const THUMB_WIDTH: u32 = 192;
pub(super) const THUMB_BYTES: usize = 96 * 1024 * 1024;
pub(super) const GPU_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub(super) const SYSTEM_BYTES: u64 = 6 * 1024 * 1024 * 1024;
const HOVER_DELAY: Duration = Duration::from_millis(180);
const NEAR_SECONDS: f64 = 2.0;

#[derive(Clone)]
pub(super) struct Thumbnail {
    pub frame: u32,
    pub size: [u32; 2],
    pub rgb: Arc<[u8]>,
}

#[derive(Clone)]
pub(super) enum HoverImage {
    Ready(Thumbnail),
    Drawing(Option<Thumbnail>),
    Old(Thumbnail),
    Failed,
}

#[derive(Clone)]
pub(super) struct Hover {
    pub frame: u32,
    pub x: f32,
    pub since: Instant,
}

impl Hover {
    pub fn new(frame: u32, x: f32, now: Instant) -> Self {
        Self {
            frame,
            x,
            since: now,
        }
    }

    pub fn ready(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.since) >= HOVER_DELAY
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Readiness {
    Final,
    Quick,
    Old,
}

#[derive(Clone, Copy)]
pub(super) struct Band {
    pub first: u32,
    pub last: u32,
    pub state: Readiness,
}

#[derive(Default)]
struct Entry {
    thumb: Option<(u64, Thumbnail)>,
    failed_thumb: Option<u64>,
    picture: Option<Picture>,
    old: bool,
    touched: u64,
}

pub(super) enum Location {
    Card(rendom_gpu::Image),
    Memory { size: [u32; 2], rgba: Arc<[u8]> },
}

impl Location {
    fn bytes(&self) -> (u64, u64) {
        match self {
            Self::Card(image) => (image.desc().bytes(), 0),
            Self::Memory { rgba, .. } => (0, rgba.len() as u64),
        }
    }
}

pub(super) struct Picture {
    pub image: Location,
    pub quality: String,
    pub final_ready: bool,
}

pub(super) struct Store {
    entries: BTreeMap<u32, Entry>,
    pub revision: u64,
    pub enabled: bool,
    touched: u64,
    pub card_bytes: u64,
    pub host_bytes: u64,
    thumb_bytes: usize,
}

impl Default for Store {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            revision: 1,
            enabled: true,
            touched: 0,
            card_bytes: 0,
            host_bytes: 0,
            thumb_bytes: 0,
        }
    }
}

impl Store {
    pub fn invalidate(&mut self, keep_old: bool) {
        self.revision += 1;
        if keep_old {
            self.entries.retain(|_, entry| {
                entry.old |= entry.picture.take().is_some();
                entry.old || entry.thumb.is_some()
            });
        } else {
            self.entries.clear();
            self.thumb_bytes = 0;
        }
        self.card_bytes = 0;
        self.host_bytes = 0;
    }

    pub fn state(&self) -> serde_json::Value {
        serde_json::json!({
            "enabled": self.enabled,
            "thumbnails": self.entries.values().filter(|e| e.thumb.as_ref()
                .is_some_and(|(rev, _)| *rev == self.revision)).count(),
            "pictures": self.entries.values().filter(|entry| entry.picture.is_some()).count(),
            "graphics_bytes": self.card_bytes,
            "memory_bytes": self.host_bytes + self.thumb_bytes as u64,
        })
    }

    pub fn has_thumb(&self, frame: u32) -> bool {
        self.entries.get(&frame).is_some_and(|entry| {
            entry.failed_thumb == Some(self.revision)
                || entry
                    .thumb
                    .as_ref()
                    .is_some_and(|(rev, _)| *rev == self.revision)
        })
    }

    pub fn retry_hover(&mut self, frame: u32) {
        if let Some(entry) = self.entries.get_mut(&frame) {
            entry.failed_thumb = None;
        }
    }

    pub fn fail_thumb(&mut self, revision: u64, frame: u32) {
        if revision == self.revision {
            self.entries.entry(frame).or_default().failed_thumb = Some(revision);
        }
    }

    pub fn insert_thumb(&mut self, revision: u64, thumb: Thumbnail, centre: u32) {
        if revision != self.revision {
            return;
        }
        let length = thumb.rgb.len();
        self.touched += 1;
        let entry = self.entries.entry(thumb.frame).or_default();
        entry.failed_thumb = None;
        entry.touched = self.touched;
        self.thumb_bytes += length;
        if let Some((_, prior)) = entry.thumb.replace((revision, thumb)) {
            self.thumb_bytes -= prior.rgb.len();
        }
        while self.thumb_bytes > THUMB_BYTES {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.thumb.is_some())
                .max_by_key(|(frame, e)| (frame.abs_diff(centre), u64::MAX - e.touched))
                .map(|(&frame, _)| frame)
                .expect("thumb memory has a thumbnail");
            let entry = self.entries.get_mut(&victim).expect("indexed thumbnail");
            self.thumb_bytes -= entry.thumb.take().expect("marked thumbnail").1.rgb.len();
            if entry.picture.is_none() && !entry.old {
                self.entries.remove(&victim);
            }
        }
    }

    pub fn hover(&self, frame: u32, fps: f64) -> HoverImage {
        if let Some(entry) = self.entries.get(&frame) {
            if let Some((revision, thumb)) = &entry.thumb
                && *revision == self.revision
            {
                return HoverImage::Ready(thumb.clone());
            }
            if entry.failed_thumb == Some(self.revision) {
                return HoverImage::Failed;
            }
            if let Some((_, thumb)) = &entry.thumb {
                return HoverImage::Old(thumb.clone());
            }
        }
        let distance = (fps * NEAR_SECONDS).ceil() as u32;
        let nearest = self
            .entries
            .range(frame.saturating_sub(distance)..=frame.saturating_add(distance))
            .filter_map(|(&seen, e)| {
                e.thumb
                    .as_ref()
                    .map(|(rev, thumb)| (*rev == self.revision, seen, thumb))
            })
            .min_by_key(|(current, seen, _)| (!current, seen.abs_diff(frame)));
        match nearest {
            Some((true, _, thumb)) => HoverImage::Drawing(Some(thumb.clone())),
            Some((false, _, thumb)) => HoverImage::Old(thumb.clone()),
            None => HoverImage::Drawing(None),
        }
    }

    pub fn thumbnail_candidate(
        &self,
        span: &ShotSpan,
        visible: Range,
        near: u32,
        coarse: bool,
    ) -> Option<u32> {
        let [first, last] = visible.frames();
        let stride = span.fps.round().max(1.0) as usize;
        let start = span.start_frame + (first - span.start_frame) / stride as u32 * stride as u32;
        (start..=last)
            .step_by(stride)
            .chain(std::iter::once(last))
            .filter(|&frame| !self.has_thumb(frame))
            .min_by_key(|frame| frame.abs_diff(near))
            .or_else(|| {
                (!coarse)
                    .then(|| nearest_missing(first, last, near, |frame| self.has_thumb(frame)))
                    .flatten()
            })
    }

    pub fn picture_candidate(
        &self,
        span: &ShotSpan,
        range: Option<(u32, u32)>,
        centre: u32,
        final_ready: bool,
    ) -> Option<u32> {
        let done = |frame| {
            self.entries
                .get(&frame)
                .and_then(|entry| entry.picture.as_ref())
                .is_some_and(|picture| !final_ready || picture.final_ready)
        };
        range
            .and_then(|(first, last)| nearest_missing(first, last, centre, done))
            .or_else(|| nearest_missing(span.start_frame, span.end_frame - 1, centre, done))
    }

    pub fn picture(&mut self, frame: u32) -> Option<&Picture> {
        let entry = self.entries.get_mut(&frame)?;
        self.touched += 1;
        entry.touched = self.touched;
        entry.picture.as_ref()
    }

    pub fn insert_picture(&mut self, revision: u64, frame: u32, picture: Picture, centre: u32) {
        if revision != self.revision {
            return;
        }
        self.touched += 1;
        let entry = self.entries.entry(frame).or_default();
        if entry
            .picture
            .as_ref()
            .is_some_and(|prior| prior.final_ready && !picture.final_ready)
        {
            return;
        }
        entry.touched = self.touched;
        entry.old = false;
        let (card, host) = picture.image.bytes();
        self.card_bytes += card;
        self.host_bytes += host;
        if let Some(prior) = entry.picture.replace(picture) {
            let (card, host) = prior.image.bytes();
            self.card_bytes -= card;
            self.host_bytes -= host;
        }
        while self.card_bytes > GPU_BYTES
            || self.host_bytes > SYSTEM_BYTES.saturating_sub(THUMB_BYTES as u64)
        {
            let need_card = self.card_bytes > GPU_BYTES;
            let victim = self
                .entries
                .iter()
                .filter(|(_, entry)| {
                    entry
                        .picture
                        .as_ref()
                        .is_some_and(|p| matches!(p.image, Location::Card(_)) == need_card)
                })
                .max_by_key(|(frame, entry)| (frame.abs_diff(centre), u64::MAX - entry.touched))
                .map(|(&frame, _)| frame)
                .expect("picture memory has a picture");
            let entry = self.entries.get_mut(&victim).expect("indexed picture");
            let (card, host) = entry.picture.take().expect("marked picture").image.bytes();
            self.card_bytes -= card;
            self.host_bytes -= host;
            if entry.thumb.is_none() && !entry.old {
                self.entries.remove(&victim);
            }
        }
    }

    pub fn bands(&self, range: Range) -> Vec<Band> {
        let mut bands = Vec::<Band>::new();
        for (&frame, entry) in self
            .entries
            .range(range.first.floor() as u32..=range.last.ceil() as u32)
        {
            let state = match &entry.picture {
                Some(picture) if picture.final_ready => Readiness::Final,
                Some(_) => Readiness::Quick,
                None if entry.old => Readiness::Old,
                _ => continue,
            };
            if let Some(previous) = bands.last_mut()
                && previous.last.checked_add(1) == Some(frame)
                && previous.state == state
            {
                previous.last = frame;
            } else {
                bands.push(Band {
                    first: frame,
                    last: frame,
                    state,
                });
            }
        }
        bands
    }
}

fn nearest_missing(first: u32, last: u32, centre: u32, done: impl Fn(u32) -> bool) -> Option<u32> {
    let centre = centre.clamp(first, last);
    let far = centre.abs_diff(first).max(centre.abs_diff(last));
    for gap in 0..=far {
        if let Some(frame) = centre.checked_add(gap)
            && frame <= last
            && !done(frame)
        {
            return Some(frame);
        }
        if gap != 0
            && let Some(frame) = centre.checked_sub(gap)
            && frame >= first
            && !done(frame)
        {
            return Some(frame);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thumb(frame: u32) -> Thumbnail {
        Thumbnail {
            frame,
            size: [1, 1],
            rgb: Arc::from([0, 0, 0]),
        }
    }

    #[test]
    fn a_save_keeps_dimmable_thumbnails_and_rejects_late_work() {
        let mut store = Store::default();
        let original = store.revision;
        store.insert_thumb(original, thumb(300), 300);
        store.insert_picture(
            original,
            300,
            Picture {
                image: Location::Memory {
                    size: [1, 1],
                    rgba: Arc::from([1, 2, 3, 255]),
                },
                final_ready: true,
                quality: rendom_render::Quality::FILM.into(),
            },
            300,
        );
        assert!(matches!(store.hover(302,24.0),HoverImage::Drawing(Some(t)) if t.frame==300));
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Final);
        store.invalidate(true);
        assert!(matches!(store.hover(300,24.0),HoverImage::Old(t) if t.frame==300));
        assert!(store.picture(300).is_none());
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Old);
        store.fail_thumb(store.revision, 300);
        assert!(matches!(store.hover(300, 24.0), HoverImage::Failed));
        store.retry_hover(300);
        assert!(matches!(store.hover(300,24.0),HoverImage::Old(t) if t.frame==300));
        store.insert_thumb(original, thumb(301), 300);
        assert!(!store.has_thumb(301));
        store.insert_thumb(store.revision, thumb(301), 300);
        assert!(matches!(store.hover(301,24.0),HoverImage::Ready(t) if t.frame==301));
    }
}
