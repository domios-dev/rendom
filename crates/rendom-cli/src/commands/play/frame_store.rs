use super::ShotSpan;
use super::range::Range;
use crate::commands::cache::disk::{Inventory, Kind};
use crate::commands::cache::raster::{Form, Raster, showing_needs_rebuild};
use rendom_core::Digest;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) const THUMB_WIDTH: u32 = 192;
pub(super) const THUMB_BYTES: usize = 96 * 1024 * 1024;
pub(super) const MAX_CARD_BYTES: u64 = 512 * 1024 * 1024;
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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
    card_full: Option<Picture>,
    card_showing: Option<Picture>,
    old: bool,
    touched: u64,
}

pub(super) enum Location {
    Card(rendom_gpu::Image),
    Memory(Raster),
}

impl Location {
    fn bytes(&self) -> (u64, u64) {
        match self {
            Self::Card(image) => (image.desc().bytes(), 0),
            Self::Memory(raster) => (0, raster.data.len() as u64),
        }
    }
}

pub(super) struct Picture {
    pub image: Location,
    pub quality: String,
    pub final_ready: bool,
    pub form: Form,
}

struct Resident {
    frame: u32,
    picture: Picture,
    touched: u64,
}

pub(super) struct Store {
    keys: BTreeMap<u32, Digest>,
    memory: BTreeMap<(Digest, Form), Resident>,
    pub disk: Inventory,
    pub disk_limit: u64,
    pub card_limit: u64,
    pub memory_limit: u64,
    pub final_ready: bool,
    pub showing_target: [u32; 2],
    pub play_range: Option<(u32, u32)>,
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
            keys: BTreeMap::new(),
            memory: BTreeMap::new(),
            disk: Inventory::default(),
            disk_limit: 0,
            card_limit: 0,
            memory_limit: 0,
            final_ready: false,
            showing_target: [0, 0],
            play_range: None,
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
            let keys = &self.keys;
            let memory = &self.memory;
            let disk = &self.disk;
            let full_kind = Kind::full(self.final_ready);
            let show_kind = Kind::showing(self.final_ready);
            self.entries.retain(|frame, entry| {
                let present = keys.get(frame).is_some_and(|key| {
                    memory.contains_key(&(*key, Form::Full))
                        || memory.contains_key(&(*key, Form::Showing))
                        || disk.contains(*key, full_kind)
                        || disk.contains(*key, show_kind)
                });
                let had_card = entry.card_full.take().is_some() | entry.card_showing.take().is_some();
                entry.old |= had_card || present;
                entry.old || entry.thumb.is_some()
            });
        } else {
            self.entries.clear();
            self.thumb_bytes = 0;
        }
        self.keys.clear();
        self.disk = Inventory::default();
        self.card_bytes = 0;
    }

    pub fn activate(&mut self, keys: BTreeMap<u32, Digest>, disk: Inventory, final_ready: bool) {
        self.keys = keys;
        self.disk = disk;
        self.final_ready = final_ready;
        for &frame in self.keys.keys() {
            self.entries.entry(frame).or_default();
        }
    }

    pub fn key(&self, frame: u32) -> Option<Digest> {
        self.keys.get(&frame).copied()
    }

    pub fn disk_kind(&self, form: Form) -> Kind {
        match form {
            Form::Full => Kind::full(self.final_ready),
            Form::Showing => Kind::showing(self.final_ready),
        }
    }

    pub fn has_disk_form(&self, frame: u32, form: Form) -> bool {
        self.key(frame)
            .is_some_and(|key| self.disk.contains(key, self.disk_kind(form)))
    }

    pub fn has_card_form(&self, frame: u32, form: Form) -> bool {
        self.entries.get(&frame).is_some_and(|entry| match form {
            Form::Full => entry.card_full.is_some(),
            Form::Showing => entry.card_showing.is_some(),
        })
    }

    #[cfg(test)]
    pub fn raster(&self, frame: u32) -> Option<Raster> {
        self.raster_form(frame, Form::Full)
    }

    pub fn raster_form(&self, frame: u32, form: Form) -> Option<Raster> {
        let resident = self.memory.get(&(self.key(frame)?, form))?;
        match &resident.picture.image {
            Location::Memory(raster) => Some(raster.clone()),
            Location::Card(_) => None,
        }
    }

    pub fn state(&self) -> serde_json::Value {
        let mut card_full_frames = 0u64;
        let mut card_full_bytes = 0u64;
        let mut card_showing_frames = 0u64;
        let mut card_showing_bytes = 0u64;
        let mut card_unique = 0u64;
        for entry in self.entries.values() {
            if entry.card_full.is_some() || entry.card_showing.is_some() {
                card_unique += 1;
            }
            if let Some(pic) = &entry.card_full {
                card_full_frames += 1;
                card_full_bytes += pic.image.bytes().0;
            }
            if let Some(pic) = &entry.card_showing {
                card_showing_frames += 1;
                card_showing_bytes += pic.image.bytes().0;
            }
        }
        let mut mem_full_frames = 0u64;
        let mut mem_full_bytes = 0u64;
        let mut mem_showing_frames = 0u64;
        let mut mem_showing_bytes = 0u64;
        let mut mem_unique = BTreeSet::new();
        for ((key, form), resident) in &self.memory {
            mem_unique.insert(*key);
            let bytes = resident.picture.image.bytes().1;
            match form {
                Form::Full => {
                    mem_full_frames += 1;
                    mem_full_bytes += bytes;
                }
                Form::Showing => {
                    mem_showing_frames += 1;
                    mem_showing_bytes += bytes;
                }
            }
        }
        let thumbnails = self
            .entries
            .values()
            .filter(|e| {
                e.thumb
                    .as_ref()
                    .is_some_and(|(rev, _)| *rev == self.revision)
            })
            .count();
        let pictures = self
            .entries
            .iter()
            .filter(|&(&frame, entry)| {
                self.readiness(frame, entry)
                    .is_some_and(|state| state != Readiness::Old)
            })
            .count();
        serde_json::json!({
            "enabled": self.enabled,
            "thumbnails": thumbnails,
            "pictures": pictures,
            "graphics_bytes": self.card_bytes,
            "memory_bytes": self.host_bytes + self.thumb_bytes as u64,
            "card": {
                "frames": card_unique,
                "bytes": self.card_bytes,
                "limit_bytes": self.card_limit,
                "showing_frames": card_showing_frames,
                "showing_bytes": card_showing_bytes,
                "full_frames": card_full_frames,
                "full_bytes": card_full_bytes,
            },
            "memory": {
                "frames": mem_unique.len(),
                "bytes": self.host_bytes,
                "limit_bytes": self.memory_limit,
                "showing_frames": mem_showing_frames,
                "showing_bytes": mem_showing_bytes,
                "full_frames": mem_full_frames,
                "full_bytes": mem_full_bytes,
            },
            "disk": self.disk.level(false, self.disk_limit),
            "previews": {
                "memory": {
                    "frames": self.entries.values().filter(|entry| entry.thumb.is_some()).count(),
                    "bytes": self.thumb_bytes,
                    "limit_bytes": THUMB_BYTES,
                },
                "disk": self.disk.level(true, self.disk_limit),
            },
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
                .max_by_key(|(frame, e)| {
                    (
                        e.thumb
                            .as_ref()
                            .is_some_and(|(rev, _)| *rev != self.revision),
                        frame.abs_diff(centre),
                        u64::MAX - e.touched,
                    )
                })
                .map(|(&frame, _)| frame)
                .expect("thumb memory has a thumbnail");
            let entry = self.entries.get_mut(&victim).expect("indexed thumbnail");
            self.thumb_bytes -= entry.thumb.take().expect("marked thumbnail").1.rgb.len();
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

    pub fn memory_room(&self, bytes: u64) -> bool {
        bytes <= self.memory_limit && self.host_bytes.saturating_add(bytes) <= self.memory_limit
    }

    /// True if inserting a `Showing` raster of `bytes` fits without evicting any other `Showing`
    /// raster (evicting `Full` frames far from playhead is allowed).
    pub fn memory_room_for_showing(&self, bytes: u64) -> bool {
        if bytes > self.memory_limit {
            return false;
        }
        let showing_bytes: u64 = self
            .memory
            .iter()
            .filter(|((_, form), _)| *form == Form::Showing)
            .map(|(_, resident)| resident.picture.image.bytes().1)
            .sum();
        showing_bytes.saturating_add(bytes) <= self.memory_limit
    }

    /// Next frame on disk to warm into memory: playhead first, wrapping forward through the
    /// active loop or whole shot so HDD reads stay sequential.
    pub fn disk_warm_candidate(
        &self,
        span: &ShotSpan,
        range: Option<(u32, u32)>,
        centre: u32,
        form: Form,
        attempted: &BTreeSet<u32>,
    ) -> Option<u32> {
        let skip = |frame| {
            attempted.contains(&frame)
                || !self.has_disk_form(frame, form)
                || self.raster_form(frame, form).is_some()
        };
        range
            .and_then(|(first, last)| forward_missing(first, last, centre, skip))
            .or_else(|| forward_missing(span.start_frame, span.end_frame - 1, centre, skip))
    }

    /// Next frame whose Showing raster is noticeably smaller than the enlarged window target
    /// and has a Full form in memory or on disk to regenerate from.
    pub fn showing_rebuild_candidate(
        &self,
        span: &ShotSpan,
        range: Option<(u32, u32)>,
        centre: u32,
        attempted: &BTreeSet<u32>,
    ) -> Option<u32> {
        if self.showing_target[0] == 0 || self.showing_target[1] == 0 {
            return None;
        }
        let skip = |frame| {
            if attempted.contains(&frame) {
                return true;
            }
            let Some(showing) = self.raster_form(frame, Form::Showing) else {
                return true;
            };
            if !showing_needs_rebuild(showing.size, self.showing_target) {
                return true;
            }
            self.raster_form(frame, Form::Full).is_none() && !self.has_disk_form(frame, Form::Full)
        };
        range
            .and_then(|(first, last)| nearest_missing(first, last, centre, skip))
            .or_else(|| nearest_missing(span.start_frame, span.end_frame - 1, centre, skip))
    }

    pub fn picture_candidate(
        &self,
        span: &ShotSpan,
        range: Option<(u32, u32)>,
        centre: u32,
        final_ready: bool,
        attempted: &BTreeSet<u32>,
    ) -> Option<u32> {
        let done = |frame| {
            attempted.contains(&frame)
                || self
                    .entries
                    .get(&frame)
                    .and_then(|entry| self.readiness(frame, entry))
                    .is_some_and(|ready| {
                        ready == Readiness::Final || !final_ready && ready == Readiness::Quick
                    })
        };
        range
            .and_then(|(first, last)| nearest_missing(first, last, centre, done))
            .or_else(|| nearest_missing(span.start_frame, span.end_frame - 1, centre, done))
    }

    /// Window-facing default lookup: prefers Full when present, else Showing.
    #[allow(dead_code)]
    pub fn picture(&mut self, frame: u32) -> Option<&Picture> {
        let entry = self.entries.get_mut(&frame)?;
        self.touched += 1;
        entry.touched = self.touched;
        entry.card_full.as_ref().or(entry.card_showing.as_ref())
    }

    /// Lookup distinguishing standing still / 1:1 (`need_full = true`) from playing/scrubbing
    /// in Fit (`need_full = false`).
    pub fn picture_for(&mut self, frame: u32, need_full: bool) -> Option<&Picture> {
        let entry = self.entries.get_mut(&frame)?;
        self.touched += 1;
        entry.touched = self.touched;
        if need_full {
            entry.card_full.as_ref()
        } else {
            entry.card_showing.as_ref().or(entry.card_full.as_ref())
        }
    }

    pub fn insert_picture(&mut self, revision: u64, frame: u32, picture: Picture, centre: u32) {
        if revision != self.revision {
            return;
        }
        self.touched += 1;
        let entry = self.entries.entry(frame).or_default();
        entry.touched = self.touched;
        let form = picture.form;
        let (card, host) = picture.image.bytes();
        match &picture.image {
            Location::Card(_) => {
                if card > self.card_limit {
                    return;
                }
                entry.old = false;
                self.card_bytes += card;
                let slot = match form {
                    Form::Full => &mut entry.card_full,
                    Form::Showing => &mut entry.card_showing,
                };
                if let Some(prior) = slot.replace(picture) {
                    self.card_bytes -= prior.image.bytes().0;
                }
                self.trim_card(centre);
            }
            Location::Memory(_) => {
                if host > self.memory_limit {
                    return;
                }
                let Some(&key) = self.keys.get(&frame) else {
                    return;
                };
                entry.old = false;
                self.host_bytes += host;
                if let Some(prior) = self.memory.insert(
                    (key, form),
                    Resident {
                        frame,
                        picture,
                        touched: self.touched,
                    },
                ) {
                    self.host_bytes -= prior.picture.image.bytes().1;
                }
                self.trim_memory(centre);
            }
        }
    }

    pub fn trim_card(&mut self, centre: u32) {
        let play_range = self.play_range;
        while self.card_bytes > self.card_limit {
            let victim = self
                .entries
                .iter()
                .flat_map(|(&frame, entry)| {
                    entry
                        .card_full
                        .as_ref()
                        .map(|p| (frame, Form::Full, p, entry.touched))
                        .into_iter()
                        .chain(
                            entry
                                .card_showing
                                .as_ref()
                                .map(|p| (frame, Form::Showing, p, entry.touched)),
                        )
                })
                .max_by_key(|(frame, form, picture, touched)| {
                    (
                        *form == Form::Full,
                        !picture.final_ready,
                        distance(*frame, centre, play_range),
                        u64::MAX - *touched,
                    )
                })
                .map(|(frame, form, _, _)| (frame, form))
                .expect("accounted card bytes");
            let entry = self.entries.get_mut(&victim.0).expect("card entry");
            let removed = match victim.1 {
                Form::Full => entry.card_full.take(),
                Form::Showing => entry.card_showing.take(),
            }
            .expect("card image");
            self.card_bytes -= removed.image.bytes().0;
        }
    }

    pub fn trim_memory(&mut self, centre: u32) {
        let play_range = self.play_range;
        while self.host_bytes > self.memory_limit {
            let key = self
                .memory
                .iter()
                .max_by_key(|((digest, form), resident)| {
                    (
                        self.keys.get(&resident.frame) != Some(digest),
                        *form == Form::Full,
                        !resident.picture.final_ready,
                        distance(resident.frame, centre, play_range),
                        u64::MAX - resident.touched,
                    )
                })
                .map(|(key, _)| *key)
                .expect("accounted memory bytes");
            self.host_bytes -= self
                .memory
                .remove(&key)
                .expect("memory picture")
                .picture
                .image
                .bytes()
                .1;
        }
    }

    fn has_full(&self, frame: u32, entry: &Entry) -> bool {
        entry.card_full.is_some()
            || self
                .key(frame)
                .is_some_and(|key| self.memory.contains_key(&(key, Form::Full)))
            || self.has_disk_form(frame, Form::Full)
    }

    fn has_showing(&self, frame: u32, entry: &Entry) -> bool {
        entry.card_showing.is_some()
            || self
                .key(frame)
                .is_some_and(|key| self.memory.contains_key(&(key, Form::Showing)))
            || self.has_disk_form(frame, Form::Showing)
    }

    fn readiness(&self, frame: u32, entry: &Entry) -> Option<Readiness> {
        if self.has_full(frame, entry) {
            return Some(if self.final_ready {
                Readiness::Final
            } else {
                Readiness::Quick
            });
        }
        // Never mark a showing-only frame as Final on the render line.
        if self.has_showing(frame, entry) {
            return Some(Readiness::Quick);
        }
        entry.old.then_some(Readiness::Old)
    }

    pub fn bands(&self, range: Range) -> Vec<Band> {
        let mut bands = Vec::<Band>::new();
        for (&frame, entry) in self
            .entries
            .range(range.first.floor() as u32..=range.last.ceil() as u32)
        {
            let Some(state) = self.readiness(frame, entry) else {
                continue;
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

fn distance(frame: u32, centre: u32, range: Option<(u32, u32)>) -> u64 {
    match range {
        Some((first, last))
            if (first..=last).contains(&frame) && (first..=last).contains(&centre) =>
        {
            if frame >= centre {
                u64::from(frame - centre)
            } else {
                u64::from(last - centre) + 1 + u64::from(frame - first)
            }
        }
        Some(_) => u64::from(u32::MAX) + u64::from(frame.abs_diff(centre)),
        None => u64::from(frame.abs_diff(centre)),
    }
}

fn forward_missing(first: u32, last: u32, centre: u32, done: impl Fn(u32) -> bool) -> Option<u32> {
    let centre = centre.clamp(first, last);
    let count = u64::from(last - first) + 1;
    let start = u64::from(centre - first);
    for step in 0..count {
        let frame = first + ((start + step) % count) as u32;
        if !done(frame) {
            return Some(frame);
        }
    }
    None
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
    use crate::commands::cache::disk::Disk;
    use crate::commands::cache::raster::{Pixels, showing_size};

    fn thumb(frame: u32) -> Thumbnail {
        Thumbnail {
            frame,
            size: [1, 1],
            rgb: Arc::from([0, 0, 0]),
        }
    }

    #[test]
    fn cache_evicts_full_far_from_playhead_before_any_showing_and_never_calls_showing_final() {
        let mut store = Store::default();
        // Room for 3 showing frames (4 bytes each = 12) + 1 full frame (8 bytes) = 20 bytes.
        store.memory_limit = 20;
        let keys = BTreeMap::from([
            (10, Digest::of(b"10")),
            (11, Digest::of(b"11")),
            (12, Digest::of(b"12")),
        ]);
        store.activate(keys.clone(), Inventory::default(), true);
        let showing = |store: &mut Store, frame| {
            let raster = Raster::new([1, 1], Pixels::Rgba8, vec![1, 2, 3, 255]).unwrap();
            store.insert_picture(
                store.revision,
                frame,
                Picture {
                    image: Location::Memory(raster),
                    final_ready: true,
                    quality: format!("{} (showing)", rendom_render::Quality::FILM),
                    form: Form::Showing,
                },
                10,
            );
        };
        let full = |store: &mut Store, frame| {
            let raster =
                Raster::new([1, 1], Pixels::Rgba16, vec![1, 0, 2, 0, 3, 0, 255, 255]).unwrap();
            store.insert_picture(
                store.revision,
                frame,
                Picture {
                    image: Location::Memory(raster),
                    final_ready: true,
                    quality: rendom_render::Quality::FILM.into(),
                    form: Form::Full,
                },
                10,
            );
        };
        // Insert showing forms for all 3 frames (12 bytes) and full forms for 10 & 12.
        showing(&mut store, 10);
        showing(&mut store, 11);
        showing(&mut store, 12);
        full(&mut store, 10);
        full(&mut store, 12);
        // Full frame 12 (far from playhead 10) must be dropped BEFORE any showing form!
        assert!(store.raster_form(10, Form::Showing).is_some());
        assert!(store.raster_form(11, Form::Showing).is_some());
        assert!(store.raster_form(12, Form::Showing).is_some());
        assert!(store.raster_form(10, Form::Full).is_some());
        assert!(store.raster_form(12, Form::Full).is_none());
        // Render line: frame 10 (has Full Final) is Final; frames 11 & 12 (Showing only) are Quick!
        let bands = store.bands(Range::new(10.0, 12.0));
        assert_eq!(bands.len(), 2);
        assert_eq!((bands[0].first, bands[0].last, bands[0].state), (10, 10, Readiness::Final));
        assert_eq!((bands[1].first, bands[1].last, bands[1].state), (11, 12, Readiness::Quick));
        assert!(distance(10, 18, Some((10, 18))) < distance(17, 18, Some((10, 18))));
    }

    #[test]
    fn cache_evicts_old_then_quick_then_far_and_prefers_forward_loop_frames() {
        let mut store = Store::default();
        store.memory_limit = 12;
        let keys = BTreeMap::from([
            (10, Digest::of(b"10")),
            (11, Digest::of(b"11")),
            (12, Digest::of(b"12")),
            (18, Digest::of(b"18")),
        ]);
        store.activate(keys.clone(), Inventory::default(), true);
        let insert = |store: &mut Store, frame, final_ready| {
            let raster = Raster::new([1, 1], Pixels::Rgba8, vec![1, 2, 3, 255]).unwrap();
            store.insert_picture(
                store.revision,
                frame,
                Picture {
                    image: Location::Memory(raster),
                    final_ready,
                    quality: String::new(),
                    form: Form::Full,
                },
                10,
            );
        };
        insert(&mut store, 10, true);
        insert(&mut store, 11, false);
        insert(&mut store, 12, true);
        insert(&mut store, 18, true);
        assert!(store.raster(11).is_none());
        let mut current = keys;
        current.insert(10, Digest::of(b"edit"));
        store.invalidate(true);
        store.activate(current, Inventory::default(), true);
        insert(&mut store, 11, false);
        assert!(!store.memory.contains_key(&(Digest::of(b"10"), Form::Full)));
        insert(&mut store, 10, true);
        assert!(store.raster(11).is_none());
        store.memory_limit = 8;
        store.trim_memory(10);
        assert!(store.raster(18).is_none());
        assert_eq!(store.host_bytes, 8);
    }

    #[test]
    fn cache_save_keeps_old_previews_and_undo_recovers_native_pixels() {
        let mut store = Store::default();
        let original = store.revision;
        let key = Digest::of(b"first render");
        store.memory_limit = 4;
        store.activate(BTreeMap::from([(300, key)]), Inventory::default(), true);
        store.insert_thumb(original, thumb(300), 300);
        store.insert_picture(
            original,
            300,
            Picture {
                image: Location::Memory(
                    Raster::new([1, 1], Pixels::Rgba8, vec![1, 2, 3, 255]).unwrap(),
                ),
                final_ready: true,
                quality: rendom_render::Quality::FILM.into(),
                form: Form::Full,
            },
            300,
        );
        assert!(matches!(store.hover(302, 24.0), HoverImage::Drawing(Some(t)) if t.frame == 300));
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Final);
        store.invalidate(true);
        assert!(matches!(store.hover(300, 24.0), HoverImage::Old(t) if t.frame == 300));
        assert!(store.raster(300).is_none());
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Old);
        store.fail_thumb(store.revision, 300);
        assert!(matches!(store.hover(300, 24.0), HoverImage::Failed));
        store.retry_hover(300);
        assert!(matches!(store.hover(300, 24.0), HoverImage::Old(t) if t.frame == 300));
        store.insert_thumb(original, thumb(301), 300);
        assert!(!store.has_thumb(301));
        store.insert_thumb(store.revision, thumb(301), 300);
        assert!(matches!(store.hover(301, 24.0), HoverImage::Ready(t) if t.frame == 301));
        store.activate(
            BTreeMap::from([(300, Digest::of(b"edit"))]),
            Inventory::default(),
            true,
        );
        assert!(store.raster(300).is_none());
        store.invalidate(true);
        store.activate(BTreeMap::from([(300, key)]), Inventory::default(), true);
        assert_eq!(&*store.raster(300).unwrap().data, &[1, 2, 3, 255]);
    }

    #[test]
    fn cache_showing_size_and_window_growth_rebuild_policy() {
        assert_eq!(showing_size([3840, 2160], [1920, 1080]), [1920, 1080]);
        assert_eq!(showing_size([3840, 2160], [1920, 1000]), [1778, 1000]);
        assert_eq!(showing_size([3840, 2160], [5120, 2880]), [3840, 2160]);
        assert!(!showing_needs_rebuild([1920, 1080], [2000, 1125]));
        assert!(showing_needs_rebuild([1280, 720], [1920, 1080]));
        assert!(!showing_needs_rebuild([3840, 2160], [3840, 2160]));
    }

    /// Headless 227-frame 4K `look` (16-bit Full + 8-bit 1920x1080 Showing + Preview) proof:
    /// Pass 1 (insert all 227 Full+Showing+Preview with 1/4 RAM limit + 20 GB disk limit),
    /// ordered playback from memory, standing-still Full check, then cold restart (empty RAM)
    /// measuring time until all 227 Showing frames are staged from disk (playhead first) and
    /// ordered playback from memory after cold start. Uses real GPU linear blit for Showing.
    #[test]
    #[ignore]
    fn cache_bench_227_4k_look_two_forms() {
        use rendom_gpu::{Device, DeviceOptions, Format, ImageDesc, Memory};
        use std::path::PathBuf;

        const COUNT: u32 = 227;
        const FULL_SIZE: [u32; 2] = [3840, 2160];
        const VIEWPORT: [u32; 2] = [1920, 1080];
        const SHOW_SIZE: [u32; 2] = [1920, 1080];
        // Realistic 1/4 free RAM budget (~9.3 GB on this 64 GB host) and 20 GB disk limit.
        const MEM_LIMIT: u64 = 9_350_000_000;
        const DISK_LIMIT: u64 = 20_000_000_000;

        let bench_root = std::env::var_os("RENDOM_BENCH_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("rendom-two-forms-4k"));
        let _ = std::fs::remove_dir_all(&bench_root);
        std::fs::create_dir_all(&bench_root).unwrap();

        let gpu = Device::new(DeviceOptions::default()).expect("GPU device for hardware blit");
        let full_bytes = Pixels::Rgba16.length(FULL_SIZE).unwrap();
        let show_bytes = Pixels::Rgba8.length(SHOW_SIZE).unwrap();
        assert_eq!(showing_size(FULL_SIZE, VIEWPORT), SHOW_SIZE);

        // Generate 4 distinct 4K 16-bit patterns and convert them through the EXACT GPU blit path.
        let mut full_patterns = Vec::with_capacity(4);
        let mut show_patterns = Vec::with_capacity(4);
        let full_img = gpu
            .image(
                "bench full 4k16",
                ImageDesc::new(FULL_SIZE[0], FULL_SIZE[1], Format::Rgba16Unorm),
            )
            .unwrap();
        let show_img = gpu
            .image(
                "bench show 1080p8",
                ImageDesc::new(SHOW_SIZE[0], SHOW_SIZE[1], Format::Rgba8),
            )
            .unwrap();
        let up_full = gpu
            .buffer("bench upload full", full_bytes as u64, Memory::Upload)
            .unwrap();
        let rb_show = gpu
            .buffer("bench readback show", show_bytes as u64, Memory::Readback)
            .unwrap();
        let mut blit_ms = Vec::new();
        for p in 0..4u16 {
            let mut raw = vec![0u8; full_bytes];
            for (i, chunk) in raw.chunks_exact_mut(8).enumerate() {
                let r = ((i as u32 * 17 + u32::from(p) * 9001) & 0xFFFF) as u16;
                let g = ((i as u32 * 31 + u32::from(p) * 4003) & 0xFFFF) as u16;
                let b = ((i as u32 * 7 + u32::from(p) * 12007) & 0xFFFF) as u16;
                chunk[0..2].copy_from_slice(&r.to_le_bytes());
                chunk[2..4].copy_from_slice(&g.to_le_bytes());
                chunk[4..6].copy_from_slice(&b.to_le_bytes());
                chunk[6..8].copy_from_slice(&u16::MAX.to_le_bytes());
            }
            let t = Instant::now();
            up_full.write(0, &raw).unwrap();
            let mut cmd = gpu.commands().unwrap();
            cmd.copy_buffer_to_image(&up_full, &full_img).unwrap();
            cmd.blit_image(&full_img, &show_img).unwrap();
            cmd.copy_image_to_buffer(&show_img, &rb_show).unwrap();
            let ticket = gpu.submit(cmd).unwrap();
            gpu.wait(&ticket, "bench gpu blit").unwrap();
            let shown = rb_show.read().unwrap()[..show_bytes].to_vec();
            blit_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            full_patterns.push(raw);
            show_patterns.push(shown);
        }
        println!(
            "GPU 4K16->1080p8 linear blit + readback (4 samples): {:?}",
            blit_ms
                .iter()
                .map(|m| format!("{m:.2} ms"))
                .collect::<Vec<_>>()
        );

        let report = |name: &str, mut times_ms: Vec<f64>, total_s: f64, bytes: u64| {
            times_ms.sort_by(f64::total_cmp);
            let n = times_ms.len();
            let med = times_ms[n / 2];
            let p95 = times_ms[(n * 95 - 1) / 100];
            println!(
                "{name}: {n} frames, {bytes} bytes, {total_s:.3} s, {:.2} fps, median {med:.2} ms, p95 {p95:.2} ms",
                n as f64 / total_s
            );
        };

        let keys: BTreeMap<u32, Digest> = (0..COUNT)
            .map(|f| (f, Digest::of(&f.to_le_bytes())))
            .collect();
        let disk = Disk {
            root: bench_root.clone(),
            limit: DISK_LIMIT,
        };
        let scene = Digest::of(b"bench-scene-4k-look");

        // === PASS 1: One pass of 227 4K look frames (Full 66.36 MB + Showing 8.29 MB + Preview) ===
        let mut store = Store::default();
        store.memory_limit = MEM_LIMIT;
        store.disk_limit = DISK_LIMIT;
        store.showing_target = SHOW_SIZE;
        store.activate(keys.clone(), Inventory::default(), false);

        let mut pass1_mem_times = Vec::with_capacity(COUNT as usize);
        let t_pass1 = Instant::now();
        for f in 0..COUNT {
            let step = Instant::now();
            let full =
                Raster::new(FULL_SIZE, Pixels::Rgba16, full_patterns[(f as usize) % 4].clone())
                    .unwrap();
            let showing =
                Raster::new(SHOW_SIZE, Pixels::Rgba8, show_patterns[(f as usize) % 4].clone())
                    .unwrap();
            let preview = showing.preview(THUMB_WIDTH);
            store.insert_picture(
                store.revision,
                f,
                Picture {
                    image: Location::Memory(showing.clone()),
                    quality: "look (showing)".into(),
                    final_ready: false,
                    form: Form::Showing,
                },
                f,
            );
            store.insert_picture(
                store.revision,
                f,
                Picture {
                    image: Location::Memory(full.clone()),
                    quality: "look".into(),
                    final_ready: false,
                    form: Form::Full,
                },
                f,
            );
            store.insert_thumb(
                store.revision,
                Thumbnail {
                    frame: f,
                    size: preview.size,
                    rgb: preview.data.as_slice().into(),
                },
                f,
            );
            pass1_mem_times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "Pass 1 RAM populate (227 Full 4K16 + 227 Showing 1080p8 + 227 Previews, 9.35 GB limit)",
            pass1_mem_times,
            t_pass1.elapsed().as_secs_f64(),
            store.host_bytes,
        );
        let state_after_pass1 = store.state();
        println!("State after Pass 1 RAM: {state_after_pass1}");
        // ALL 227 Showing frames must remain resident in memory!
        assert_eq!(state_after_pass1["memory"]["showing_frames"], COUNT);
        assert!(state_after_pass1["memory"]["bytes"].as_u64().unwrap() <= MEM_LIMIT);

        // Persist all 227 Showing + Previews + Full frames to disk on B:.
        let t_disk_write = Instant::now();
        let mut disk_write_times = Vec::with_capacity(COUNT as usize);
        let mut show_disk_bytes = 0u64;
        for f in 0..COUNT {
            let step = Instant::now();
            let showing = store.raster_form(f, Form::Showing).unwrap();
            let preview = showing.preview(THUMB_WIDTH);
            let full = store.raster_form(f, Form::Full).unwrap_or_else(|| {
                Raster::new(FULL_SIZE, Pixels::Rgba16, full_patterns[(f as usize) % 4].clone())
                    .unwrap()
            });
            disk.write(scene, keys[&f], Kind::ShowingQuick, &showing).unwrap();
            disk.write(scene, keys[&f], Kind::Preview, &preview).unwrap();
            disk.write(scene, keys[&f], Kind::Quick, &full).unwrap();
            show_disk_bytes += showing.data.len() as u64 + 53;
            disk_write_times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        let disk_inv = disk.inventory(scene).unwrap();
        let disk_state = disk_inv.level(false, DISK_LIMIT);
        println!(
            "Pass 1 Disk persist (Showing + Preview + Full on B:, 20 GB limit): {:.3} s | {disk_state}",
            t_disk_write.elapsed().as_secs_f64()
        );
        assert_eq!(disk_state["showing_frames"], COUNT);
        assert_eq!(disk_state["full_frames"], COUNT);
        assert!(disk_state["bytes"].as_u64().unwrap() <= DISK_LIMIT);

        // === PASS 1 ORDERED PLAY FROM MEMORY (227 frames Showing + GPU Upload!) ===
        let up_show = gpu
            .buffer("bench play upload show", show_bytes as u64, Memory::Upload)
            .unwrap();
        let mut play_times = Vec::with_capacity(COUNT as usize);
        let t_play1 = Instant::now();
        let mut play_bytes = 0u64;
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = store
                .raster_form(f, Form::Showing)
                .expect("all 227 showing frames in memory");
            up_show.write(0, &raster.data).unwrap();
            let mut cmd = gpu.commands().unwrap();
            cmd.copy_buffer_to_image(&up_show, &show_img).unwrap();
            let ticket = gpu.submit(cmd).unwrap();
            gpu.wait(&ticket, "bench play show upload").unwrap();
            play_bytes += raster.data.len() as u64;
            play_times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "Pass 1 ordered play (227 Showing from Memory -> GPU upload)",
            play_times,
            t_play1.elapsed().as_secs_f64(),
            play_bytes,
        );

        // Standing still check: load Full 4K16 frame 0 (evicted from RAM earlier -> fetch from Disk!)
        // and verify byte-for-byte identity.
        let t_still = Instant::now();
        let recovered_full = disk
            .read(scene, keys[&0], Kind::Quick)
            .expect("Full 4K16 on disk");
        assert_eq!(&*recovered_full.data, &full_patterns[0]);
        up_full.write(0, &recovered_full.data).unwrap();
        let mut cmd = gpu.commands().unwrap();
        cmd.copy_buffer_to_image(&up_full, &full_img).unwrap();
        let ticket = gpu.submit(cmd).unwrap();
        gpu.wait(&ticket, "bench still full upload").unwrap();
        println!(
            "Standing still Full 4K16 restore from disk + GPU upload (byte-identical): {:.2} ms",
            t_still.elapsed().as_secs_f64() * 1000.0
        );

        // === COLD START (reopened window: empty RAM, warm Disk on B:) ===
        drop(store);
        let mut cold = Store::default();
        cold.memory_limit = MEM_LIMIT;
        cold.disk_limit = DISK_LIMIT;
        cold.showing_target = SHOW_SIZE;
        let inv = disk.inventory(scene).unwrap();
        cold.activate(keys.clone(), inv, false);

        // Flush OS file cache for our showing files via FILE_FLAG_NO_BUFFERING read first?
        // Measure BOTH realistic reopen (OS-buffered Disk::read) AND unbuffered cold-platter time!
        let span = ShotSpan {
            name: "main".into(),
            start_frame: 0,
            end_frame: COUNT,
            fps: 24.0,
            cuts: Vec::new(),
            strikes: Vec::new(),
        };
        let mut attempted = BTreeSet::new();
        let mut warm_times = Vec::with_capacity(COUNT as usize);
        let t_cold_warm = Instant::now();
        while let Some(frame) =
            cold.disk_warm_candidate(&span, None, 0, Form::Showing, &attempted)
        {
            attempted.insert(frame);
            let step = Instant::now();
            let raster = disk
                .read(scene, keys[&frame], Kind::ShowingQuick)
                .expect("showing on disk");
            cold.insert_picture(
                cold.revision,
                frame,
                Picture {
                    image: Location::Memory(raster),
                    quality: "look (showing)".into(),
                    final_ready: false,
                    form: Form::Showing,
                },
                0,
            );
            warm_times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "Cold start Disk->Memory warm (227 Showing, playhead first, Disk::read + CRC32)",
            warm_times,
            t_cold_warm.elapsed().as_secs_f64(),
            show_disk_bytes,
        );
        assert_eq!(cold.state()["memory"]["showing_frames"], COUNT);

        // Also measure true unbuffered cold-platter sequential read of all 227 Showing files on B:
        // (bypassing Windows standby cache) to give the worst-case cold-boot warm time on HDD.
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            const GENERIC_READ: u32 = 0x8000_0000;
            const FILE_SHARE_READ: u32 = 1;
            const OPEN_EXISTING: u32 = 3;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
            const MEM_COMMIT_RESERVE: u32 = 0x3000;
            const PAGE_READWRITE: u32 = 0x04;
            const MEM_RELEASE: u32 = 0x8000;
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreateFileW(
                    name: *const u16,
                    access: u32,
                    share: u32,
                    sec: *mut std::ffi::c_void,
                    disp: u32,
                    flags: u32,
                    tmpl: isize,
                ) -> isize;
                fn ReadFile(
                    file: isize,
                    buf: *mut u8,
                    len: u32,
                    got: *mut u32,
                    ov: *mut std::ffi::c_void,
                ) -> i32;
                fn CloseHandle(h: isize) -> i32;
                fn VirtualAlloc(
                    addr: *mut std::ffi::c_void,
                    size: usize,
                    ty: u32,
                    prot: u32,
                ) -> *mut u8;
                fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, ty: u32) -> i32;
            }
            const CHUNK: usize = 4 * 1024 * 1024;
            let buf = unsafe { VirtualAlloc(std::ptr::null_mut(), CHUNK, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
            assert!(!buf.is_null());
            let mut unbuf_times = Vec::with_capacity(COUNT as usize);
            let t_unbuf = Instant::now();
            let mut unbuf_bytes = 0u64;
            for f in 0..COUNT {
                let step = Instant::now();
                let path = bench_root
                    .join(scene.to_string())
                    .join(format!("{}.show", keys[&f]));
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                let handle = unsafe {
                    CreateFileW(
                        wide.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
                        0,
                    )
                };
                assert!(handle != -1);
                loop {
                    let mut got = 0u32;
                    let ok = unsafe { ReadFile(handle, buf, CHUNK as u32, &mut got, std::ptr::null_mut()) };
                    assert!(ok != 0);
                    if got == 0 {
                        break;
                    }
                    unbuf_bytes += u64::from(got);
                }
                unsafe { CloseHandle(handle) };
                unbuf_times.push(step.elapsed().as_secs_f64() * 1000.0);
            }
            unsafe { VirtualFree(buf as *mut std::ffi::c_void, 0, MEM_RELEASE) };
            report(
                "Cold start unbuffered B: platter read (227 Showing, worst-case time until all in memory)",
                unbuf_times,
                t_unbuf.elapsed().as_secs_f64(),
                unbuf_bytes,
            );
        }

        // === COLD START ORDERED PLAY FROM MEMORY (227 frames Showing -> GPU upload) ===
        let mut play2_times = Vec::with_capacity(COUNT as usize);
        let t_play2 = Instant::now();
        let mut play2_bytes = 0u64;
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = cold
                .raster_form(f, Form::Showing)
                .expect("all 227 showing frames warmed from disk");
            assert_eq!(raster.data[0], show_patterns[(f as usize) % 4][0]);
            up_show.write(0, &raster.data).unwrap();
            let mut cmd = gpu.commands().unwrap();
            cmd.copy_buffer_to_image(&up_show, &show_img).unwrap();
            let ticket = gpu.submit(cmd).unwrap();
            gpu.wait(&ticket, "bench cold play upload").unwrap();
            play2_bytes += raster.data.len() as u64;
            play2_times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "Cold start ordered play (227 Showing from Memory -> GPU upload)",
            play2_times,
            t_play2.elapsed().as_secs_f64(),
            play2_bytes,
        );

        let _ = std::fs::remove_dir_all(&bench_root);
    }
}
