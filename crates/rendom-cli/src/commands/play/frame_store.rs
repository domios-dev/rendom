use super::ShotSpan;
use super::range::Range;
use crate::commands::cache::disk::{Inventory, Kind};
use crate::commands::cache::raster::Raster;
use rendom_core::Digest;
use std::collections::BTreeMap;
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
    card: Option<Picture>,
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
}

struct Resident {
    frame: u32,
    picture: Picture,
    touched: u64,
}

pub(super) struct Store {
    keys: BTreeMap<u32, Digest>,
    memory: BTreeMap<Digest, Resident>,
    pub disk: Inventory,
    pub disk_limit: u64,
    pub card_limit: u64,
    pub memory_limit: u64,
    pub final_ready: bool,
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
            let kind = if self.final_ready {
                Kind::Final
            } else {
                Kind::Quick
            };
            self.entries.retain(|frame, entry| {
                let present = keys
                    .get(frame)
                    .is_some_and(|key| memory.contains_key(key) || disk.contains(*key, kind));
                entry.old |= entry.card.take().is_some() || present;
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

    pub fn kind(&self) -> Kind {
        if self.final_ready {
            Kind::Final
        } else {
            Kind::Quick
        }
    }

    pub fn has_disk(&self, frame: u32) -> bool {
        self.key(frame)
            .is_some_and(|key| self.disk.contains(key, self.kind()))
    }

    pub fn has_card(&self, frame: u32) -> bool {
        self.entries
            .get(&frame)
            .is_some_and(|entry| entry.card.is_some())
    }

    pub fn raster(&self, frame: u32) -> Option<Raster> {
        let resident = self.memory.get(&self.key(frame)?)?;
        match &resident.picture.image {
            Location::Memory(raster) => Some(raster.clone()),
            Location::Card(_) => None,
        }
    }

    pub fn state(&self) -> serde_json::Value {
        let cards = self
            .entries
            .values()
            .filter(|entry| entry.card.is_some())
            .count();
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
            "card": {"frames": cards, "bytes": self.card_bytes, "limit_bytes": self.card_limit},
            "memory": {"frames": self.memory.len(), "bytes": self.host_bytes, "limit_bytes": self.memory_limit},
            "disk": self.disk.level(false, self.disk_limit),
            "previews": {
                "memory": {"frames": self.entries.values().filter(|entry| entry.thumb.is_some()).count(),
                    "bytes": self.thumb_bytes, "limit_bytes": THUMB_BYTES},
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

    pub fn disk_warm_candidate(
        &self,
        span: &ShotSpan,
        range: Option<(u32, u32)>,
        centre: u32,
        attempted: &std::collections::BTreeSet<u32>,
    ) -> Option<u32> {
        let skip = |frame| {
            attempted.contains(&frame)
                || !self.has_disk(frame)
                || self.raster(frame).is_some()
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
        attempted: &std::collections::BTreeSet<u32>,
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

    pub fn picture(&mut self, frame: u32) -> Option<&Picture> {
        let entry = self.entries.get_mut(&frame)?;
        self.touched += 1;
        entry.touched = self.touched;
        entry.card.as_ref()
    }

    pub fn insert_picture(&mut self, revision: u64, frame: u32, picture: Picture, centre: u32) {
        if revision != self.revision {
            return;
        }
        self.touched += 1;
        let entry = self.entries.entry(frame).or_default();
        entry.touched = self.touched;
        let (card, host) = picture.image.bytes();
        match &picture.image {
            Location::Card(_) => {
                if card > self.card_limit {
                    return;
                }
                entry.old = false;
                self.card_bytes += card;
                if let Some(prior) = entry.card.replace(picture) {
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
                    key,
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
            let entry = self
                .entries
                .iter_mut()
                .filter(|(_, entry)| entry.card.is_some())
                .max_by_key(|(frame, entry)| {
                    (
                        entry.card.as_ref().is_some_and(|p| !p.final_ready),
                        distance(**frame, centre, play_range),
                        u64::MAX - entry.touched,
                    )
                })
                .map(|(_, entry)| entry)
                .expect("accounted card bytes");
            self.card_bytes -= entry.card.take().expect("card image").image.bytes().0;
        }
    }

    pub fn trim_memory(&mut self, centre: u32) {
        let play_range = self.play_range;
        while self.host_bytes > self.memory_limit {
            let key = self
                .memory
                .iter()
                .max_by_key(|(key, resident)| {
                    (
                        self.keys.get(&resident.frame) != Some(*key),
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

    fn readiness(&self, frame: u32, entry: &Entry) -> Option<Readiness> {
        if let Some(picture) = &entry.card {
            return Some(if picture.final_ready {
                Readiness::Final
            } else {
                Readiness::Quick
            });
        }
        if self
            .key(frame)
            .is_some_and(|key| self.memory.contains_key(&key))
            || self.has_disk(frame)
        {
            return Some(if self.final_ready {
                Readiness::Final
            } else {
                Readiness::Quick
            });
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
            let raster = Raster::new(
                [1, 1],
                crate::commands::cache::raster::Pixels::Rgba8,
                vec![1, 2, 3, 255],
            )
            .unwrap();
            store.insert_picture(
                store.revision,
                frame,
                Picture {
                    image: Location::Memory(raster),
                    final_ready,
                    quality: String::new(),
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
        assert!(!store.memory.contains_key(&Digest::of(b"10")));
        insert(&mut store, 10, true);
        assert!(store.raster(11).is_none());
        store.memory_limit = 8;
        store.trim_memory(10);
        assert!(store.raster(18).is_none());
        assert_eq!(store.host_bytes, 8);
        assert!(distance(10, 18, Some((10, 18))) < distance(17, 18, Some((10, 18))));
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
                    Raster::new(
                        [1, 1],
                        crate::commands::cache::raster::Pixels::Rgba8,
                        vec![1, 2, 3, 255],
                    )
                    .unwrap(),
                ),
                final_ready: true,
                quality: rendom_render::Quality::FILM.into(),
            },
            300,
        );
        assert!(matches!(store.hover(302,24.0),HoverImage::Drawing(Some(t)) if t.frame==300));
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Final);
        store.invalidate(true);
        assert!(matches!(store.hover(300,24.0),HoverImage::Old(t) if t.frame==300));
        assert!(store.raster(300).is_none());
        assert!(store.bands(Range::new(288.0, 330.0))[0].state == Readiness::Old);
        store.fail_thumb(store.revision, 300);
        assert!(matches!(store.hover(300, 24.0), HoverImage::Failed));
        store.retry_hover(300);
        assert!(matches!(store.hover(300,24.0),HoverImage::Old(t) if t.frame==300));
        store.insert_thumb(original, thumb(301), 300);
        assert!(!store.has_thumb(301));
        store.insert_thumb(store.revision, thumb(301), 300);
        assert!(matches!(store.hover(301,24.0),HoverImage::Ready(t) if t.frame==301));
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
    #[ignore]
    fn cache_bench_227_4k_levels() {
        use crate::commands::cache::disk::Disk;
        use crate::commands::cache::raster::Pixels;
        use std::path::PathBuf;

        const COUNT: u32 = 227;
        const SIZE: [u32; 2] = [3840, 2160];
        let bench_root = std::env::var_os("RENDOM_BENCH_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("B:/rendom-lane-results/cache/rust-levels-bench"));
        let _ = std::fs::remove_dir_all(&bench_root);
        std::fs::create_dir_all(&bench_root).unwrap();

        let frame_bytes = Pixels::Rgba8.length(SIZE).unwrap();
        let mut patterns = Vec::with_capacity(4);
        for p in 0..4u8 {
            let mut buf = vec![0u8; frame_bytes];
            for (i, byte) in buf.iter_mut().enumerate() {
                *byte = ((i as u32).wrapping_mul(31).wrapping_add(u32::from(p) * 53) & 0xFF) as u8;
            }
            patterns.push(buf);
        }

        let keys: BTreeMap<u32, Digest> = (0..COUNT)
            .map(|f| (f, Digest::of(&f.to_le_bytes())))
            .collect();
        let mut store = Store::default();
        store.memory_limit = (COUNT as u64 + 1) * frame_bytes as u64;
        store.activate(keys.clone(), Inventory::default(), false);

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

        // Level 2 (Memory): 227 independent 4K RGBA8 frames in.
        let mut times = Vec::with_capacity(COUNT as usize);
        let t0 = Instant::now();
        for f in 0..COUNT {
            let step = Instant::now();
            let raster =
                Raster::new(SIZE, Pixels::Rgba8, patterns[(f as usize) % 4].clone()).unwrap();
            store.insert_picture(
                store.revision,
                f,
                Picture {
                    image: Location::Memory(raster),
                    quality: rendom_render::Quality::FAST.into(),
                    final_ready: false,
                },
                f,
            );
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L2 Memory insert (Store)",
            times,
            t0.elapsed().as_secs_f64(),
            store.host_bytes,
        );
        assert_eq!(store.host_bytes, COUNT as u64 * frame_bytes as u64);

        // Level 2 (Memory): 227 frames out in order (lookup + host buffer copy as upload staging does).
        let mut staging = vec![0u8; frame_bytes];
        let mut times = Vec::with_capacity(COUNT as usize);
        let t0 = Instant::now();
        let mut read_bytes = 0u64;
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = store.raster(f).expect("resident in memory");
            staging.copy_from_slice(&raster.data);
            assert_eq!(staging[0], patterns[(f as usize) % 4][0]);
            read_bytes += raster.data.len() as u64;
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L2 Memory ordered read (Store + staging copy)",
            times,
            t0.elapsed().as_secs_f64(),
            read_bytes,
        );

        // Level 4 (Previews): 227 previews built and inserted into Store + Disk.
        let disk = Disk {
            root: bench_root.clone(),
            limit: 20_000_000_000,
        };
        let scene = Digest::of(b"bench-scene-4k");
        let mut preview_bytes = 0u64;
        let mut times = Vec::with_capacity(COUNT as usize);
        let t0 = Instant::now();
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = store.raster(f).unwrap();
            let preview = raster.preview(THUMB_WIDTH);
            preview_bytes += preview.data.len() as u64;
            store.insert_thumb(
                store.revision,
                Thumbnail {
                    frame: f,
                    size: preview.size,
                    rgb: preview.data.as_slice().into(),
                },
                f,
            );
            disk.write(scene, keys[&f], Kind::Preview, &preview)
                .unwrap();
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L4 Previews build + memory + disk",
            times,
            t0.elapsed().as_secs_f64(),
            preview_bytes,
        );

        let mut times = Vec::with_capacity(COUNT as usize);
        let t0 = Instant::now();
        let mut p_read = 0u64;
        for f in 0..COUNT {
            let step = Instant::now();
            let preview = disk
                .read(scene, keys[&f], Kind::Preview)
                .expect("preview on disk");
            p_read += preview.data.len() as u64;
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L4 Previews ordered disk read + CRC",
            times,
            t0.elapsed().as_secs_f64(),
            p_read,
        );

        // Level 3 (Disk): 227 4K RGBA8 frames written atomically, then read in order with CRC verification.
        let mut times = Vec::with_capacity(COUNT as usize);
        let mut disk_bytes = 0u64;
        let t0 = Instant::now();
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = store.raster(f).unwrap();
            disk.write(scene, keys[&f], Kind::Quick, &raster).unwrap();
            disk_bytes += raster.data.len() as u64 + 53;
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L3 Disk write (CRC32 + sync + rename)",
            times,
            t0.elapsed().as_secs_f64(),
            disk_bytes,
        );

        // Drop memory copy so reads test cold/OS-buffered disk path into fresh Raster allocations.
        drop(store);
        let mut times = Vec::with_capacity(COUNT as usize);
        let mut verify_bytes = 0u64;
        let t0 = Instant::now();
        for f in 0..COUNT {
            let step = Instant::now();
            let raster = disk
                .read(scene, keys[&f], Kind::Quick)
                .expect("frame on disk");
            assert_eq!(raster.size, SIZE);
            assert_eq!(raster.data[0], patterns[(f as usize) % 4][0]);
            assert_eq!(
                raster.data[frame_bytes - 1],
                patterns[(f as usize) % 4][frame_bytes - 1]
            );
            verify_bytes += raster.data.len() as u64;
            times.push(step.elapsed().as_secs_f64() * 1000.0);
        }
        report(
            "L3 Disk ordered read + CRC32 + verify",
            times,
            t0.elapsed().as_secs_f64(),
            verify_bytes,
        );

        let _ = std::fs::remove_dir_all(&bench_root);
    }
}
