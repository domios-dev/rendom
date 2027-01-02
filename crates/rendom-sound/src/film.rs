//! A mixer for resolved film cues. Time is measured in 48 kHz sample frames.
use crate::Sample;
#[path = "film_dynamics.rs"]
mod dynamics;
pub use dynamics::Loudness;
use dynamics::{DUCK_AHEAD, HISTORY, LIMIT_AHEAD, Meter, Peaks, duck, limit, peak};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, TryLockError};

pub const RATE: usize = 48_000;
pub const CACHE_LIMIT: usize = 512 * 1024 * 1024;

/// Gain automation on the film clock. Values are in decibels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gain {
    pub keys: Vec<(i64, f32)>,
    pub steps: bool,
}

impl Gain {
    fn at(&self, tick: i64) -> f32 {
        let next = self.keys.partition_point(|&(time, _)| time <= tick);
        match (next.checked_sub(1), self.keys.get(next)) {
            (None, Some(&(_, value))) => value,
            (Some(i), Some(&(end, to))) if !self.steps => {
                let (start, from) = self.keys[i];
                let share = ((tick as i128 - start as i128) as f64
                    / (end as i128 - start as i128) as f64) as f32;
                from + (to - from) * share
            }
            (Some(i), _) => self.keys[i].1,
            _ => 0.0,
        }
    }
}

/// One occurrence of a cue, with the selected source and start already resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub samples: Arc<[Sample]>,
    pub from: i64,
    pub bus: String,
    /// Half-open source excerpt, in samples.
    pub trim: std::ops::Range<usize>,
    pub fades: [usize; 2],
    pub looped: bool,
    pub gain: f32,
    pub gain_keys: Gain,
    pub pan: f32,
}

impl Clip {
    pub fn new(samples: Arc<[Sample]>, from: i64, bus: impl Into<String>) -> Self {
        Self {
            trim: 0..samples.len(),
            samples,
            from,
            bus: bus.into(),
            fades: [0; 2],
            looped: false,
            gain: 0.0,
            gain_keys: Gain::default(),
            pan: 0.0,
        }
    }

    fn end(&self, end: Option<i64>) -> i64 {
        if self.looped {
            end.unwrap_or(i64::MAX)
        } else {
            self.from.saturating_add(self.trim.len() as i64)
        }
    }

    fn at(&self, tick: i64, end: i64) -> Sample {
        let age = tick.saturating_sub(self.from) as usize;
        let remaining = end.saturating_sub(tick) as usize;
        let fade_in = edge(age, self.fades[0]);
        let fade_out = edge(remaining - 1, self.fades[1]);
        let gain = amplitude(self.gain + self.gain_keys.at(tick)) * fade_in * fade_out;
        let pan = [1.0 - self.pan.max(0.0), 1.0 + self.pan.min(0.0)];
        let value = self.samples[self.trim.start + age % self.trim.len()];
        std::array::from_fn(|channel| value[channel] * gain * pan[channel])
    }
}

fn edge(distance: usize, fade: usize) -> f32 {
    if distance >= fade {
        1.0
    } else {
        distance as f32 / fade as f32
    }
}

fn amplitude(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Under {
    pub bus: String,
    pub gain: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bus {
    pub name: String,
    pub into: Option<String>,
    pub gain: f32,
    pub under: Option<Under>,
}

impl Bus {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            into: None,
            gain: 0.0,
            under: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    Samples(usize),
    Pending,
    Over,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl Error {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

#[derive(Clone, PartialEq)]
struct State {
    duck: Vec<f32>,
    limiter: f32,
    history: [f32; HISTORY],
}

struct MixedBlock {
    samples: Box<[Sample]>,
    after: State,
    limited: bool,
}

impl MixedBlock {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(&*self.samples)
            + std::mem::size_of_val(&*self.after.duck)
    }
}

#[derive(Default)]
struct Cache {
    blocks: BTreeMap<i64, MixedBlock>,
    bytes: usize,
}

impl Cache {
    fn keep(&mut self, index: i64, block: MixedBlock, limit: usize) {
        self.bytes += block.bytes();
        self.blocks.insert(index, block);
        while self.bytes > limit {
            let first = *self.blocks.first_key_value().unwrap().0;
            let last = *self.blocks.last_key_value().unwrap().0;
            let farthest = if index - first > last - index {
                first
            } else {
                last
            };
            self.bytes -= self.blocks.remove(&farthest).unwrap().bytes();
        }
    }
}

pub struct Mix {
    end: Option<i64>,
    clips: Vec<(Clip, usize)>,
    buses: Vec<(f32, Option<usize>)>,
    order: Vec<usize>,
    ducks: Vec<(usize, usize, f32)>,
    look_ahead: bool,
    cache: Mutex<Cache>,
    limit: usize,
}

impl Mix {
    /// Build a mix from decoded assets. Omit the end for an open-ended clock.
    ///
    /// ```
    /// use rendom_sound::film::{Clip, Mix, Read};
    /// let cue = Clip::new(vec![[0.25, 0.125]; 12].into(), 5, "effects");
    /// let mix = Mix::prepare(Some(17), vec![cue], vec![])?;
    /// let mut out = [[0.0; 2]; 4];
    /// assert_eq!(mix.read(3, &mut out)?, Read::Samples(4));
    /// assert_eq!(out, [[0.0; 2], [0.0; 2], [0.25, 0.125], [0.25, 0.125]]);
    /// # Ok::<(), rendom_sound::film::Error>(())
    /// ```
    pub fn prepare(end: Option<i64>, clips: Vec<Clip>, mut buses: Vec<Bus>) -> Result<Self, Error> {
        if end.is_some_and(|end| end < 0) {
            return Err(Error::new("sound.bad_time", "Film end cannot precede zero"));
        }
        for builtin in ["voice", "effects", "world", "music"] {
            if !buses.iter().any(|bus| bus.name == builtin) {
                let mut bus = Bus::new(builtin);
                if builtin == "music" {
                    bus.under = Some(Under {
                        bus: "voice".into(),
                        gain: -8.0,
                    });
                }
                buses.push(bus);
            }
        }
        let mut names = HashMap::new();
        for (index, bus) in buses.iter().enumerate() {
            if names.insert(bus.name.as_str(), index).is_some() {
                return Err(Error::new("sound.duplicate_bus", &bus.name));
            }
            if !valid_db(bus.gain) {
                return Err(Error::new("sound.bad_gain", &bus.name));
            }
        }
        let lookup = |name: &str| {
            names
                .get(name)
                .copied()
                .ok_or_else(|| Error::new("sound.unknown_bus", name))
        };
        let routes = buses
            .iter()
            .map(|bus| {
                Ok((
                    amplitude(bus.gain),
                    bus.into.as_deref().map(lookup).transpose()?,
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut children = vec![0; buses.len()];
        for &(_, parent) in &routes {
            if let Some(parent) = parent {
                children[parent] += 1;
            }
        }
        let mut order: Vec<_> = (0..buses.len()).filter(|&i| children[i] == 0).collect();
        let mut next = 0;
        while let Some(&index) = order.get(next) {
            if let Some(parent) = routes[index].1 {
                children[parent] -= 1;
                if children[parent] == 0 {
                    order.push(parent);
                }
            }
            next += 1;
        }
        if order.len() != buses.len() {
            return Err(Error::new("sound.bus_cycle", "Bus routes contain a cycle"));
        }
        let mut ducks = Vec::new();
        for (index, bus) in buses.iter().enumerate() {
            if let Some(under) = &bus.under {
                if !valid_db(under.gain) || under.gain > 0.0 {
                    return Err(Error::new("sound.bad_gain", &bus.name));
                }
                ducks.push((index, lookup(&under.bus)?, amplitude(under.gain)));
            }
        }
        let clips = clips
            .into_iter()
            .map(|clip| {
                let bus = lookup(&clip.bus)?;
                if clip.trim.is_empty() || clip.trim.end > clip.samples.len() {
                    return Err(Error::new(
                        "sound.bad_trim",
                        "Source excerpt is empty or outside its file",
                    ));
                }
                let keys = &clip.gain_keys.keys;
                if !valid_db(clip.gain)
                    || keys.iter().any(|&(_, db)| !valid_db(db))
                    || keys.windows(2).any(|pair| pair[0].0 >= pair[1].0)
                    || !(-1.0..=1.0).contains(&clip.pan)
                {
                    return Err(Error::new(
                        "sound.bad_gain",
                        "Invalid gain, key order or pan",
                    ));
                }
                Ok((clip, bus))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            end,
            clips,
            buses: routes,
            order,
            ducks,
            look_ahead: true,
            cache: Mutex::default(),
            limit: CACHE_LIMIT,
        })
    }

    pub fn with_cache_limit(mut self, bytes: usize) -> Self {
        self.limit = bytes.min(CACHE_LIMIT);
        self.cache = Mutex::default();
        self
    }

    /// Disable preview on an open-ended clock when future inputs are unknown.
    pub fn without_look_ahead(mut self) -> Self {
        self.look_ahead = false;
        self.cache = Mutex::default();
        self
    }

    pub fn kept_bytes(&self) -> usize {
        self.cache.lock().unwrap().bytes
    }

    /// Fill a continuous span. A concurrent reader can return Pending while a block is made.
    pub fn read(&self, from: i64, out: &mut [Sample]) -> Result<Read, Error> {
        if self.end.is_some_and(|end| from >= end) {
            return Ok(Read::Over);
        }
        let mut cache = match self.cache.try_lock() {
            Ok(cache) => cache,
            Err(TryLockError::WouldBlock) => return Ok(Read::Pending),
            Err(TryLockError::Poisoned(_)) => {
                return Err(Error::new("sound.cache", "Mix cache failed"));
            }
        };
        let end = self.end.unwrap_or(i64::MAX);
        let count = out.len().min(end.saturating_sub(from).max(0) as usize);
        let silence = count.min(from.saturating_neg().max(0) as usize);
        out[..silence].fill([0.0; 2]);
        let mut written = silence;
        while written < count {
            let tick = from + written as i64;
            let index = tick / RATE as i64;
            let offset = tick as usize % RATE;
            let take = (count - written).min(RATE - offset);
            let dest = &mut out[written..written + take];
            self.in_block(&mut cache, index, |block| {
                dest.copy_from_slice(&block.samples[offset..offset + take]);
            });
            written += take;
        }
        Ok(Read::Samples(written))
    }

    /// Scan the finite film in order, preserving K-weighting and measurement
    /// windows across mix blocks.
    pub fn measure(&self) -> Result<Loudness, Error> {
        let end = self
            .end
            .ok_or_else(|| Error::new("sound.bad_time", "Measurement needs a film end"))?;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| Error::new("sound.cache", "Mix cache failed"))?;
        let mut meter = Meter::default();
        let mut limited = false;
        for index in 0..(end / RATE as i64 + i64::from(end % RATE as i64 != 0)) {
            self.in_block(&mut cache, index, |block| {
                limited |= block.limited;
                for &sample in &block.samples {
                    meter.push(sample);
                }
            });
        }
        Ok(meter.finish(limited))
    }

    fn start_state(&self) -> State {
        State {
            duck: vec![1.0; self.ducks.len()],
            limiter: 1.0,
            history: [0.0; HISTORY],
        }
    }

    fn in_block(&self, cache: &mut Cache, index: i64, run: impl FnOnce(&MixedBlock)) {
        if let Some(block) = cache.blocks.get(&index) {
            run(block);
            return;
        }
        let (first, mut state) = cache.blocks.range(..index).next_back().map_or_else(
            || (0, self.start_state()),
            |(&i, block)| (i + 1, block.after.clone()),
        );
        for current in first..index {
            let block = self.make_block(current, state);
            state = block.after.clone();
            cache.keep(current, block, self.limit);
        }
        let block = self.make_block(index, state);
        run(&block);
        cache.keep(index, block, self.limit);
    }

    fn raw(&self, from: i64, count: usize) -> Vec<Sample> {
        let mut rows = vec![[0.0; 2]; count * self.buses.len()];
        for (clip, bus) in &self.clips {
            let stop = clip.end(self.end);
            let first = clip.from.max(from);
            let last = stop
                .min(from.saturating_add(count as i64))
                .min(self.end.unwrap_or(i64::MAX));
            for tick in first..last {
                let sample = clip.at(tick, stop);
                add(
                    &mut rows[(tick - from) as usize * self.buses.len() + bus],
                    sample,
                );
            }
        }
        rows
    }

    fn make_block(&self, index: i64, mut state: State) -> MixedBlock {
        let from = index * RATE as i64;
        let count = RATE.min(self.end.unwrap_or(i64::MAX).saturating_sub(from) as usize);
        let duck_ahead = if self.look_ahead && !self.ducks.is_empty() {
            DUCK_AHEAD
        } else {
            0
        };
        // Even without preview, include the reconstruction support of the peak filter.
        let limit_ahead = if self.look_ahead {
            LIMIT_AHEAD
        } else {
            HISTORY
        };
        let mixed_count = count + limit_ahead;
        let width = self.buses.len();
        let rows = self.raw(from, mixed_count + duck_ahead);

        // Detection uses the routed buses before attenuation. A bus's detector
        // does not change just because some other bus runs a ducking envelope.
        let mut side = vec![0.0; mixed_count * self.ducks.len()];
        let mut detectors: Vec<_> = (0..self.ducks.len())
            .map(|_| Peaks::new(duck_ahead + 1))
            .collect();
        if !self.ducks.is_empty() {
            let mut routed = vec![[0.0; 2]; width];
            for (i, row) in rows.chunks_exact(width).enumerate() {
                routed.copy_from_slice(row);
                for &bus in &self.order {
                    let (gain, parent) = self.buses[bus];
                    routed[bus] = routed[bus].map(|value| value * gain);
                    if let Some(parent) = parent {
                        let sample = routed[bus];
                        add(&mut routed[parent], sample);
                    }
                }
                for (j, &(_, key, _)) in self.ducks.iter().enumerate() {
                    let level = detectors[j].push(peak(routed[key]));
                    if i >= duck_ahead {
                        side[(i - duck_ahead) * self.ducks.len() + j] = level;
                    }
                }
            }
        }

        let mut gains = vec![1.0; width];
        let mut preview = state.duck.clone();
        let mut raw_peaks = Peaks::new(HISTORY + limit_ahead + 1);
        for &level in &state.history {
            raw_peaks.push(level);
        }
        let mut film = Vec::with_capacity(mixed_count);
        let mut levels = Vec::with_capacity(count);
        let mut row = vec![[0.0; 2]; width];
        for i in 0..mixed_count {
            row.copy_from_slice(&rows[i * width..(i + 1) * width]);
            for (j, &(bus, _, floor)) in self.ducks.iter().enumerate() {
                gains[bus] = duck(side[i * self.ducks.len() + j], floor, &mut preview[j]);
            }
            let mut sum = [0.0; 2];
            for &bus in &self.order {
                let (gain, parent) = self.buses[bus];
                let sample = row[bus].map(|value| value * gain * gains[bus]);
                add(parent.map_or(&mut sum, |parent| &mut row[parent]), sample);
            }
            film.push(sum);
            let level = raw_peaks.push(peak(sum));
            if i >= limit_ahead {
                levels.push(level);
            }
            if i < count {
                state.history[i % HISTORY] = peak(sum);
            }
            if i + 1 == count {
                state.duck.copy_from_slice(&preview);
            }
        }
        // A short final block can contain fewer frames than HISTORY.
        if count >= HISTORY {
            state.history.rotate_left(count % HISTORY);
        }
        film.truncate(count);
        let mut limited = false;
        for (sample, level) in film.iter_mut().zip(levels) {
            let gain = limit(level, &mut state.limiter);
            limited |= gain < 1.0;
            *sample = sample.map(|value| value * gain);
        }
        MixedBlock {
            samples: film.into_boxed_slice(),
            after: state,
            limited,
        }
    }
}

fn valid_db(db: f32) -> bool {
    (-160.0..=60.0).contains(&db)
}

fn add(to: &mut Sample, sample: Sample) {
    to[0] += sample[0];
    to[1] += sample[1];
}
