//! Pictures that a scene takes out of files: which one is seen when, its content, and its dots with smaller versions.
//!
//! A source is one PNG, or a folder with `000001.png`, `000002.png` and so on and [`LIST`] beside them. Nothing here
//! knows what the picture lies on.
//!
//! **Which picture a frame shows is decided in one place**, [`Pictures::shown`], from the tick at which its shutter
//! opens: all samples of a frame show the same one. The renderer, the identity of a frame, the memory of light and the
//! bake all ask it.

use crate::cache::{PictureCache, file_stamp};
use rayon::prelude::*;
use rendom_core::{Digest, Error, Failure, FilmTime, Name, Strikes, TICKS_PER_SECOND, Tick};
use rendom_image::{linear_to_srgb, srgb_to_linear};
use rendom_look::PictureAt;
use rendom_scene::{End, Picture, Scene};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::thread::JoinHandle;

/// The file beside the frames of a folder.
pub const LIST: &str = "pictures.json";
/// Its first words.
pub const LIST_SCHEMA: &str = "rendom.pictures/1";
/// So many pictures of a video are read ahead, each on a thread of its own.
const AHEAD: u32 = 3;
/// So many pictures are kept ready: those of two frames under way, before and after a cut, and those read ahead.
const KEPT: usize = 4 + AHEAD as usize;
/// The largest side.
pub const MOST_DOTS: u32 = 8192;

/// What [`LIST`] says about the frames of a folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct List {
    /// [`LIST_SCHEMA`].
    pub schema: String,
    /// Frames in so many seconds.
    pub rate: [u32; 2],
    /// Width and height of each frame.
    pub size: [u32; 2],
    /// Number of frames.
    pub count: u32,
}

impl List {
    /// The name of a frame in its folder; the first one is number 0 here and `000001.png` there.
    pub fn file(frame: u32) -> String {
        format!("{:06}.png", frame + 1)
    }
}

/// What is seen at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shown<'a> {
    /// Its picture in the look, and the frame of its source. `None`: there is no picture now.
    pub frame: Option<(&'a Picture, u32)>,
    /// It is another one soon, or was another just now, because it runs.
    pub runs: bool,
}

/// The dots of a picture with all its smaller versions, as [`rendom_look::Pictures`] wants them.
#[derive(Debug)]
pub struct Dots {
    /// Width and height.
    pub size: [u32; 2],
    /// How many versions.
    pub levels: u32,
    /// One behind the other, the largest first.
    pub texels: Vec<u32>,
}

struct Source {
    files: Vec<PathBuf>,
    rate: [u32; 2],
    size: Option<[u32; 2]>,
    /// Content of each file, once somebody has asked.
    digests: Vec<Mutex<Option<Digest>>>,
    cache: Option<Arc<PictureCache>>,
}

type Ready = VecDeque<((String, u32), Arc<Dots>)>;
type Coming = BTreeMap<(String, u32), JoinHandle<Result<Arc<Dots>, Error>>>;

/// The pictures of a film. No card is needed.
#[derive(Default)]
pub struct Pictures {
    pub(crate) film_folder: Option<PathBuf>,
    sources: BTreeMap<String, Arc<Source>>,
    ready: Mutex<Ready>,
    /// Pictures that a thread is reading. They count for nothing until somebody asks for them.
    coming: Mutex<Coming>,
    cache: Option<Arc<PictureCache>>,
}

static NONE: LazyLock<Pictures> = LazyLock::new(Pictures::default);

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|broken| broken.into_inner())
}

/// The looks with pictures that something visible is made of, in the order of their names.
fn looks(scene: &Scene) -> impl Iterator<Item = (&Name, &[Picture])> {
    let needed_models: std::collections::BTreeSet<&Name> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden)
        .filter_map(|o| match &o.build {
            rendom_scene::Build::Copies { of, .. } => Some(of.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    let looks = scene.looks.iter();
    let made = move |name: &Name| {
        scene
            .objects
            .iter()
            .filter(|o| !o.hidden)
            .chain(
                scene
                    .models
                    .iter()
                    .filter(|(m, _)| needed_models.contains(m))
                    .flat_map(|(_, objs)| objs.iter()),
            )
            .any(|object| object.looks().any(|look| look == name))
    };
    looks
        .filter(move |(name, look)| !look.picture.is_empty() && made(name))
        .map(|(name, look)| (name, look.picture.as_slice()))
}

const NEXT: &str = "rendom screen THING FILE unpacks a video or takes pictures over, and writes the path into the scene";

impl Source {
    fn open(source: &str, folder: &Path, cache: Option<Arc<PictureCache>>) -> Result<Self, Error> {
        let path = folder.join(source);
        let missing = |what: String| Error::new(Failure::NotFound, "picture.missing", what, NEXT);
        let (files, rate, size) = if path.is_dir() {
            let bad = |what: String| Error::new(Failure::Refused, "picture.list", what, NEXT);
            let text = std::fs::read_to_string(path.join(LIST))
                .map_err(|e| missing(format!("the folder \"{source}\" has no {LIST}: {e}")))?;
            let list: List = serde_json::from_str(&text)
                .map_err(|e| bad(format!("\"{source}/{LIST}\" cannot be read: {e}")))?;
            if list.schema != LIST_SCHEMA || list.count == 0 || list.rate.contains(&0) {
                return Err(bad(format!(
                    "\"{source}/{LIST}\" needs the schema {LIST_SCHEMA}, a rate and at least one frame"
                )));
            }
            let files: Vec<_> = (0..list.count).map(|n| path.join(List::file(n))).collect();
            if let Some(gone) = (0..list.count).find(|n| !files[*n as usize].is_file()) {
                return Err(missing(format!(
                    "the picture \"{source}/{}\" is not there; {LIST} counts {}",
                    List::file(gone),
                    list.count
                )));
            }
            (files, list.rate, Some(list.size))
        } else if path.is_file() {
            (vec![path], [1, 1], None)
        } else {
            return Err(missing(format!("the picture \"{source}\" is not there")));
        };
        let digests = files.iter().map(|_| Mutex::new(None)).collect();
        Ok(Self {
            files,
            rate,
            size,
            digests,
            cache,
        })
    }

    fn read(&self, frame: u32) -> Result<(Vec<u8>, Digest), Error> {
        let path = &self.files[frame as usize];
        let bytes = std::fs::read(path).map_err(|e| {
            let what = format!("the picture {} cannot be read: {e}", path.display());
            Error::new(Failure::NotFound, "picture.missing", what, NEXT)
        })?;
        let digest = Digest::of(&bytes);
        Ok((bytes, digest))
    }

    fn digest(&self, frame: u32) -> Result<Digest, Error> {
        let mut known = lock(&self.digests[frame as usize]);
        if let Some(digest) = *known {
            return Ok(digest);
        }
        if let Some(cache) = &self.cache
            && let Some(digest) = cache.get_digest(&self.files[frame as usize])
        {
            *known = Some(digest);
            return Ok(digest);
        }
        let (_, digest) = self.read(frame)?;
        *known = Some(digest);
        Ok(digest)
    }

    fn dots(&self, frame: u32) -> Result<Arc<Dots>, Error> {
        let path = &self.files[frame as usize];
        if let Some(cache) = &self.cache
            && let Some((digest, dots)) = cache.get_dots(path)
        {
            let known = *lock(&self.digests[frame as usize]).get_or_insert(digest);
            if known != digest {
                return Err(Error::new(
                    Failure::Refused,
                    "picture.changed",
                    format!("the picture {} has changed while the film was drawn", path.display()),
                    "start the command again; only the frames that show it are drawn anew",
                ));
            }
            if self.size.is_some_and(|wanted| wanted != dots.size) {
                let what = format!(
                    "the picture {} is {}x{}; {LIST} says {:?}",
                    path.display(),
                    dots.size[0],
                    dots.size[1],
                    self.size.unwrap_or(dots.size)
                );
                return Err(Error::new(Failure::Refused, "picture.unreadable", what, NEXT));
            }
            return Ok(dots);
        }
        let stamp = file_stamp(path);
        let (bytes, digest) = self.read(frame)?;
        let known = *lock(&self.digests[frame as usize]).get_or_insert(digest);
        // the identity of the frame names the content that was there before
        if known != digest {
            return Err(Error::new(
                Failure::Refused,
                "picture.changed",
                format!("the picture {} has changed while the film was drawn", path.display()),
                "start the command again; only the frames that show it are drawn anew",
            ));
        }
        let bad = |what: String| {
            let what = format!("the picture {} {what}", path.display());
            Error::new(Failure::Refused, "picture.unreadable", what, NEXT)
        };
        let image = rendom_output::read_png_from_reader(bytes.as_slice(), Some(path))
            .map_err(|e| bad(format!("cannot be read: {e}")))?;
        let size = [image.width(), image.height()];
        if self.size.is_some_and(|wanted| wanted != size) {
            return Err(bad(format!("is {}x{}; {LIST} says {:?}", size[0], size[1], self.size.unwrap_or(size))));
        }
        if size.iter().any(|side| *side > MOST_DOTS) {
            return Err(bad(format!("is {}x{}; the largest side is {MOST_DOTS}", size[0], size[1])));
        }
        let each = image.format().channels() as usize;
        let pixels = image.pixels();
        let dot = |at: usize, channel: usize| -> u32 {
            let at = at * each + if each < 3 { 0 } else { channel };
            match pixels {
                rendom_image::PixelBuffer::U8(all) => all[at].into(),
                rendom_image::PixelBuffer::U16(all) => (u32::from(all[at]) + 128) / 257,
                _ => 0,
            }
        };
        if !matches!(pixels, rendom_image::PixelBuffer::U8(_) | rendom_image::PixelBuffer::U16(_)) {
            return Err(bad("has neither 8 nor 16 bits".into()));
        }
        let count = size[0] as usize * size[1] as usize;
        let first = (0..count).map(|at| dot(at, 0) | dot(at, 1) << 8 | dot(at, 2) << 16);
        let dots = Arc::new(smaller(size, first.collect(), true));
        if let (Some(cache), Some(stamp)) = (&self.cache, stamp) {
            cache.insert(path, stamp, digest, dots.clone());
        }
        Ok(dots)
    }
}

/// Adds the smaller versions. Each dot is the mean of the light that falls on it, so far away a picture is as bright
/// as near by.
///
/// `light`: the numbers are those of a screen. Else they are plain ones, such as how rough a place is.
pub(crate) fn smaller(size: [u32; 2], first: Vec<u32>, light: bool) -> Dots {
    static LIGHT: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));
    // where a byte gives way to the next one
    static STEPS: LazyLock<[f32; 255]> =
        LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear((i as f32 + 0.5) / 255.0)));
    let is_light = light;
    let coded = |x: f32| match is_light {
        true => STEPS.partition_point(|step| *step <= x) as u32,
        false => (x * 255.0 + 0.5) as u32,
    };
    debug_assert!(!light || coded(srgb_to_linear(0.5)) == (linear_to_srgb(srgb_to_linear(0.5)) * 255.0).round() as u32);

    let mut light: Vec<[f32; 3]> = first
        .iter()
        .map(|c| [0, 8, 16].map(|by| match is_light {
            true => LIGHT[(c >> by & 255) as usize],
            false => (c >> by & 255) as f32 / 255.0,
        }))
        .collect();
    let mut texels = first;
    let ([mut wide, mut high], mut levels) = (size.map(|side| side as usize), 1);
    while wide > 1 || high > 1 {
        let (w, h) = ((wide / 2).max(1), (high / 2).max(1));
        let across = shares(wide, w);
        let down = shares(high, h);
        let mut next = vec![[0.0f32; 3]; w * h];
        for (y, rows) in down.iter().enumerate() {
            for (from, row) in rows {
                for (x, columns) in across.iter().enumerate() {
                    for (at, column) in columns {
                        let c = light[from * wide + at];
                        let to = &mut next[y * w + x];
                        for i in 0..3 {
                            to[i] += c[i] * row * column;
                        }
                    }
                }
            }
        }
        texels.extend(next.iter().map(|c| coded(c[0]) | coded(c[1]) << 8 | coded(c[2]) << 16));
        (light, wide, high) = (next, w, h);
        levels += 1;
    }
    Dots {
        size,
        levels,
        texels,
    }
}

/// Premultiplied-alpha mipmap pyramid for straight sRGB RGBA8 overpaint textures (`[r, g, b, a]` packed in `u32`).
/// Alpha-weighting RGB in linear light prevents dark/coloured halos around soft brush borders at every mip level.
pub(crate) fn smaller_rgba(size: [u32; 2], first: Vec<u32>) -> Dots {
    static LIGHT: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));
    static STEPS: LazyLock<[f32; 255]> =
        LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear((i as f32 + 0.5) / 255.0)));
    let coded = |x: f32| STEPS.partition_point(|step| *step <= x) as u32;

    let mut pm: Vec<[f32; 4]> = first
        .iter()
        .map(|&c| {
            let a = ((c >> 24) & 255) as f32 / 255.0;
            [
                LIGHT[(c & 255) as usize] * a,
                LIGHT[((c >> 8) & 255) as usize] * a,
                LIGHT[((c >> 16) & 255) as usize] * a,
                a,
            ]
        })
        .collect();
    let mut texels = first;
    let ([mut wide, mut high], mut levels) = (size.map(|side| side as usize), 1);
    while wide > 1 || high > 1 {
        let (w, h) = ((wide / 2).max(1), (high / 2).max(1));
        let across = shares(wide, w);
        let down = shares(high, h);
        let mut next = vec![[0.0f32; 4]; w * h];
        for (y, rows) in down.iter().enumerate() {
            for (from, row) in rows {
                for (x, columns) in across.iter().enumerate() {
                    for (at, column) in columns {
                        let c = pm[from * wide + at];
                        let weight = row * column;
                        let to = &mut next[y * w + x];
                        for i in 0..4 {
                            to[i] += c[i] * weight;
                        }
                    }
                }
            }
        }
        texels.extend(next.iter().map(|c| {
            let a = c[3].clamp(0.0, 1.0);
            let au = (a * 255.0 + 0.5).min(255.0) as u32;
            if a > 1e-6 {
                let inv = 1.0 / a;
                coded(c[0] * inv)
                    | (coded(c[1] * inv) << 8)
                    | (coded(c[2] * inv) << 16)
                    | (au << 24)
            } else {
                0u32
            }
        }));
        (pm, wide, high) = (next, w, h);
        levels += 1;
    }
    Dots {
        size,
        levels,
        texels,
    }
}

/// For each of `to` dots which of `from` it covers and how much each one counts. An odd side loses nothing.
fn shares(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
    let step = from as f64 / to as f64;
    let of = |dot: usize| {
        let (low, high) = (dot as f64 * step, (dot + 1) as f64 * step);
        let covers = low as usize..(high.ceil() as usize).min(from);
        let part = move |at: usize| (high.min(at as f64 + 1.0) - low.max(at as f64)) / step;
        covers
            .map(|at| (at, part(at) as f32))
            .filter(|(_, part)| *part > 1e-6)
            .collect()
    };
    (0..to).map(of).collect()
}

impl Pictures {
    /// For a film without pictures.
    pub fn none() -> &'static Self {
        &NONE
    }

    /// Finds the sources of everything that shows a picture. What is missing is refused by name; what is there is read
    /// when it is needed.
    pub fn open(scene: &Scene, folder: &Path) -> Result<Self, Error> {
        Self::open_with_cache(scene, folder, None)
    }

    /// As [`Pictures::open`], reusing decoded pictures from `cache` across scene edits when unchanged on disk.
    pub(crate) fn open_with_cache(
        scene: &Scene,
        folder: &Path,
        cache: Option<Arc<PictureCache>>,
    ) -> Result<Self, Error> {
        if let Some(c) = &cache {
            c.reset_counts();
        }
        let mut sources = BTreeMap::new();
        let mut errors = Vec::new();
        for (name, pictures) in looks(scene) {
            for picture in pictures {
                if sources.contains_key(&picture.source) {
                    continue;
                }
                match Source::open(&picture.source, folder, cache.clone()) {
                    Ok(source) => {
                        sources.insert(picture.source.clone(), Arc::new(source));
                    }
                    Err(mut error) => {
                        error.message = format!("look \"{name}\": {}", error.message);
                        errors.push(error);
                    }
                }
            }
        }
        Error::all(errors).map_or(
            Ok(Self {
                film_folder: Some(folder.to_owned()),
                sources,
                coming: Mutex::default(),
                ready: Mutex::default(),
                cache,
            }),
            Err,
        )
    }

    /// `(pictures_cached, pictures_loaded)` since this [`Pictures`] was opened.
    pub(crate) fn cache_counts(&self) -> (usize, usize) {
        self.cache.as_ref().map_or((0, 0), |c| c.counts())
    }

    fn source(&self, picture: &Picture) -> Result<&Source, Error> {
        self.sources.get(&picture.source).map(Arc::as_ref).ok_or_else(|| {
            let what = format!("nobody has opened the picture \"{}\"", picture.source);
            Error::new(Failure::Engine, "picture.missing", what, NEXT)
        })
    }

    /// What is seen while a shutter is open that opens at `open`: of the pictures that have begun the one that began
    /// last. Whole numbers all the way, so that a film of 24 frames shows each frame of a source of 24 once.
    pub fn shown<'a>(
        &self,
        pictures: &'a [Picture],
        strikes: &Strikes,
        open: Tick,
    ) -> Result<Shown<'a>, Error> {
        let mut last: Option<(&Picture, Tick)> = None;
        for picture in pictures {
            let start = picture.start.as_ref().map(|start| start.resolve(strikes));
            let start = start.transpose()?;
            // without a start it has always been there
            let start = start.unwrap_or(Tick(0).min(open));
            if start <= open && last.is_none_or(|(_, before)| before <= start) {
                last = Some((picture, start));
            }
        }
        let Some((picture, start)) = last else {
            return Ok(Shown {
                frame: None,
                runs: false,
            });
        };
        let source = self.source(picture)?;
        let count = source.files.len() as i128;
        // in thousandths, so that no rounding decides which frame it is
        let speed = (f64::from(picture.speed) * 1000.0).round() as i128;
        let [rate, seconds] = source.rate.map(i128::from);
        let at = i128::from((open - start).0) * rate * speed
            / (i128::from(TICKS_PER_SECOND) * seconds * 1000);
        let over = at >= count;
        let frame = match picture.end {
            _ if count == 1 && !(over && picture.end == End::Black && speed > 0) => Some(0),
            _ if !over => Some(at),
            End::Hold => Some(count - 1),
            End::Loop => Some(at % count),
            End::Black => None,
        };
        let runs = count > 1 && speed > 0 && (!over || picture.end == End::Loop);
        Ok(Shown {
            frame: frame.map(|frame| (picture, frame as u32)),
            runs,
        })
    }

    /// The content of what is seen, for the identity of a frame. No picture is a content as well.
    pub fn digest(&self, pictures: &[Picture], strikes: &Strikes, open: Tick) -> Result<Digest, Error> {
        match self.shown(pictures, strikes, open)?.frame {
            Some((picture, frame)) => {
                let content = self.source(picture)?.digest(frame)?;
                Ok(Digest::of_parts([
                    ("picture", content.0.as_slice()),
                    ("fit", &crate::identity::json(&picture.fit)),
                ]))
            }
            None => Ok(Digest::of(b"no picture")),
        }
    }

    /// The contents of everything that shows a picture, for whatever keeps light from frame to frame.
    pub(crate) fn all(&self, scene: &Scene, strikes: &Strikes, open: Tick) -> Result<Option<Digest>, Error> {
        let mut all = Vec::new();
        for (name, pictures) in looks(scene) {
            all.push((name.as_str(), self.digest(pictures, strikes, open)?));
        }
        let parts = all.iter().map(|(name, digest)| (*name, digest.0.as_slice()));
        Ok((!all.is_empty()).then(|| Digest::of_parts(parts)))
    }

    /// Does everything show the same from the frame before this one to the frame after it, and nothing runs? While a
    /// video plays, nobody makes a bake for each of its frames.
    pub(crate) fn stand(&self, scene: &Scene, time: &FilmTime, frame: u32) -> Result<bool, Error> {
        for (_, pictures) in looks(scene) {
            let at = |by: i64| {
                let tick = time.rate.frame_to_tick((i64::from(frame) + by).max(0));
                self.shown(pictures, &time.strikes, tick)
            };
            let now = at(0)?;
            if now.runs || at(-1)? != now || at(1)? != now {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The dots of everything that is seen now, one picture behind the other, and where each look finds its own.
    pub(crate) fn dots(
        &self,
        scene: &Scene,
        strikes: &Strikes,
        open: Tick,
    ) -> Result<(Vec<Arc<Dots>>, Vec<(Name, PictureAt)>), Error> {
        let mut active: Vec<(Name, &Picture, (String, u32))> = Vec::new();
        let mut unique_keys: Vec<(&Picture, (String, u32))> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (name, pictures) in looks(scene) {
            let Some((picture, frame)) = self.shown(pictures, strikes, open)?.frame else {
                continue;
            };
            let key = (picture.source.clone(), frame);
            if seen.insert(key.clone()) {
                unique_keys.push((picture, key.clone()));
            }
            active.push((name.clone(), picture, key));
        }

        // Decode any uncached unique frames in parallel (critical for multi-screen walls).
        let missing: Vec<(&Picture, (String, u32))> = {
            let ready = lock(&self.ready);
            let coming = lock(&self.coming);
            unique_keys
                .iter()
                .filter(|(_, key)| {
                    !ready.iter().any(|(of, _)| of == key) && !coming.contains_key(key)
                })
                .cloned()
                .collect()
        };
        if missing.len() > 1 {
            let decoded: Vec<Result<((String, u32), Arc<Dots>), Error>> = missing
                .par_iter()
                .map(|(picture, key)| Ok((key.clone(), self.source(picture)?.dots(key.1)?)))
                .collect();
            let cap = KEPT.max(unique_keys.len().saturating_mul(2));
            let mut ready = lock(&self.ready);
            for item in decoded {
                let (key, dots) = item?;
                if !ready.iter().any(|(of, _)| *of == key) {
                    ready.push_back((key, dots));
                }
            }
            while ready.len() > cap {
                ready.pop_front();
            }
        }

        let keep_cap = KEPT.max(unique_keys.len().saturating_mul(2));
        let (mut all, mut shown) = (Vec::<Arc<Dots>>::new(), Vec::new());
        let mut known = BTreeMap::new();
        let mut first = 0u32;
        for (name, picture, key) in active {
            let at = match known.get(&key) {
                Some(at) => *at,
                None => {
                    let dots = self.ready_with_cap(picture, &key, keep_cap)?;
                    let at = (first, dots.levels, dots.size);
                    first = first.checked_add(dots.texels.len() as u32).ok_or_else(|| {
                        let what = "the pictures of one frame have more than four billion dots";
                        Error::new(Failure::Refused, "picture.too_large", what, "take smaller ones")
                    })?;
                    all.push(dots);
                    known.insert(key, at);
                    at
                }
            };
            let (first, levels, size) = at;
            shown.push((
                name,
                PictureAt {
                    first,
                    levels,
                    size,
                    fit: picture.fit,
                },
            ));
        }
        Ok((all, shown))
    }

    /// Reads the pictures of the frames that are asked for next, beside whatever else is done: `frame` is the last one
    /// that was asked for, and `step` goes to the one after it. It changes no picture, only when it is ready, and a mistake
    /// is told by [`Pictures::dots`] to whoever needs the picture.
    pub(crate) fn ahead(&self, scene: &Scene, time: &FilmTime, frame: u32, step: u32) {
        let mut wanted = Vec::new();
        for by in 1..=AHEAD {
            let Some(next) = step.checked_mul(by).and_then(|by| frame.checked_add(by)) else {
                break;
            };
            let open = time.rate.frame_to_tick(i64::from(next));
            if open >= time.end {
                break;
            }
            for (_, pictures) in looks(scene) {
                let shown = self.shown(pictures, &time.strikes, open).ok().and_then(|shown| shown.frame);
                wanted.extend(shown.map(|(picture, frame)| (picture.source.clone(), frame)));
            }
        }
        let mut coming = lock(&self.coming);
        // nobody asks for what lies behind a jump
        coming.retain(|key, thread| wanted.contains(key) || !thread.is_finished());
        for key in wanted {
            let there = lock(&self.ready).iter().any(|(of, _)| *of == key);
            if there || coming.contains_key(&key) || coming.len() >= AHEAD as usize {
                continue;
            }
            let Some(source) = self.sources.get(&key.0).cloned() else {
                continue;
            };
            let number = key.1;
            let thread = std::thread::Builder::new().name("rendom-picture".into());
            if let Ok(thread) = thread.spawn(move || source.dots(number)) {
                coming.insert(key, thread);
            }
        }
    }

    fn ready_with_cap(&self, picture: &Picture, key: &(String, u32), cap: usize) -> Result<Arc<Dots>, Error> {
        if let Some((_, dots)) = lock(&self.ready).iter().find(|(of, _)| of == key) {
            return Ok(dots.clone());
        }
        let coming = lock(&self.coming).remove(key);
        // a thread that broke has read nothing; what it stumbled over is found again here
        let read = coming.and_then(|thread| thread.join().ok());
        let dots = read.unwrap_or_else(|| self.source(picture)?.dots(key.1))?;
        let mut ready = lock(&self.ready);
        ready.push_back((key.clone(), dots.clone()));
        while ready.len() > cap {
            ready.pop_front();
        }
        Ok(dots)
    }
}
