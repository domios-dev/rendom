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

    /// Replace the resolved cues and retain cache entries whose samples are
    /// still valid. The replacement is prepared separately so failed edits
    /// leave the playing mix intact.
    pub fn replace(&mut self, mut replacement: Self) {
        replacement.limit = self.limit;
        let old_cache = self.cache.get_mut().unwrap();
        if self.end != replacement.end
            || self.buses != replacement.buses
            || self.order != replacement.order
            || self.ducks != replacement.ducks
            || self.look_ahead != replacement.look_ahead
        {
            *self = replacement;
            return;
        }

        let equal = |a: &(Clip, usize), b: &(Clip, usize)| {
            a.1 == b.1 && Arc::ptr_eq(&a.0.samples, &b.0.samples) && a.0 == b.0
        };
        let prefix = self
            .clips
            .iter()
            .zip(&replacement.clips)
            .take_while(|(a, b)| equal(a, b))
            .count();
        let old = &self.clips[prefix..];
        let new = &replacement.clips[prefix..];
        let suffix = old
            .iter()
            .rev()
            .zip(new.iter().rev())
            .take_while(|(a, b)| equal(a, b))
            .count();
        let changed = old[..old.len() - suffix]
            .iter()
            .chain(&new[..new.len() - suffix]);
        let Some(first) = changed.clone().map(|(clip, _)| clip.from).min() else {
            *replacement.cache.get_mut().unwrap() = std::mem::take(old_cache);
            *self = replacement;
            return;
        };
        let last = changed.map(|(clip, _)| clip.end(self.end)).max().unwrap();
        let preview = if self.look_ahead {
            DUCK_AHEAD + LIMIT_AHEAD
        } else {
            HISTORY
        };
        let first = first.saturating_sub(preview as i64).max(0) / RATE as i64;
        let stale = old_cache.blocks.split_off(&first);
        old_cache.bytes -= stale.values().map(MixedBlock::bytes).sum::<usize>();

        // If a dirty block has been evicted, rebuild from the nearest retained
        // checkpoint before it. The state must agree exactly before we reuse
        // any old suffix, and only after all changed inputs have passed.
        if let Some((&last_kept, _)) = stale.last_key_value() {
            let (start, mut state) = old_cache.blocks.last_key_value().map_or_else(
                || (0, replacement.start_state()),
                |(&i, block)| (i + 1, block.after.clone()),
            );
            let end = self.end.map_or(last_kept + 1, |end| {
                end / RATE as i64 + i64::from(end % RATE as i64 != 0)
            });
            let mut stale = stale.into_iter().peekable();
            for index in start..end {
                let block = replacement.make_block(index, state);
                state = block.after.clone();
                let previous = stale.next_if(|(i, _)| *i == index);
                let converged = (index + 1).saturating_mul(RATE as i64) >= last
                    && previous.is_some_and(|(_, old)| old.after == state);
                old_cache.keep(index, block, self.limit);
                if converged {
                    for (i, block) in stale {
                        old_cache.keep(i, block, self.limit);
                    }
                    break;
                }
            }
        }
        *replacement.cache.get_mut().unwrap() = std::mem::take(old_cache);
        *self = replacement;
    }

    /// Scan the finite film in order, preserving K-weighting and measurement
    /// windows across mix blocks.
    pub fn measure(&self) -> Result<Loudness, Error> {
        let end = self
            .end
            .ok_or_else(|| Error::new("sound.bad_time", "Measurement needs a film end"))?;
        let mut meter = Meter::default();
        let mut limited = false;
        let mut state = self.start_state();
        for index in 0..(end / RATE as i64 + i64::from(end % RATE as i64 != 0)) {
            let block = self.make_block(index, state);
            state = block.after;
            limited |= block.limited;
            for sample in block.samples {
                meter.push(sample);
            }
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
            if i + 1 == count {
                state.duck.copy_from_slice(&preview);
            }
        }
        let retained = count.min(HISTORY);
        state.history.rotate_left(retained % HISTORY);
        for (next, &sample) in state.history[HISTORY - retained..]
            .iter_mut()
            .zip(&film[count - retained..count])
        {
            *next = peak(sample);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn read(mix: &Mix, from: usize, count: usize) -> Vec<[u32; 2]> {
        let mut samples = vec![[0.0; 2]; count];
        assert_eq!(
            mix.read(from as i64, &mut samples),
            Ok(Read::Samples(count))
        );
        samples
            .into_iter()
            .map(|sample| sample.map(f32::to_bits))
            .collect()
    }

    fn tone(frames: usize, hz: f32, volume: f32) -> Arc<[Sample]> {
        (0..frames)
            .map(|i| [(i as f32 * hz * std::f32::consts::TAU / RATE as f32).sin() * volume; 2])
            .collect()
    }

    #[test]
    fn fade_trim_bus_and_gain_automation_on_the_sample_clock() {
        let mut cue = Clip::new(vec![[0.5; 2]; 8].into(), 5, "cue");
        cue.trim = 1..5;
        cue.fades = [2, 2];
        cue.gain_keys = Gain {
            keys: vec![(5, 0.0), (7, -6.0)],
            steps: true,
        };
        let mut bus = Bus::new("cue");
        bus.into = Some("effects".into());
        bus.gain = -6.0;
        let mix = Mix::prepare(Some(9), vec![cue], vec![bus]).unwrap();
        let mut samples = [[1.0; 2]; 5];
        assert_eq!(mix.read(5, &mut samples), Ok(Read::Samples(4)));
        let bus_gain = amplitude(-6.0);
        assert_eq!(
            samples,
            [
                [0.0; 2],
                [0.25 * bus_gain; 2],
                [0.25 * bus_gain * bus_gain; 2],
                [0.0; 2],
                [1.0; 2],
            ]
        );
        assert_eq!(mix.read(9, &mut samples), Ok(Read::Over));
    }

    #[test]
    fn voice_ducks_music_before_it_starts_and_loud_tone_is_limited() {
        let mut bed = Clip::new(tone(RATE * 2, 500.0, 0.2), 0, "music");
        let voice = Clip::new(tone(RATE / 4, 713.0, 0.35), RATE as i64, "voice");
        let clean = Mix::prepare(Some(2 * RATE as i64), vec![bed.clone()], vec![]).unwrap();
        let ducked = Mix::prepare(Some(2 * RATE as i64), vec![bed.clone(), voice], vec![]).unwrap();
        let before = RATE - RATE / 10 + 24;
        let plain = f32::from_bits(read(&clean, before, 1)[0][0]);
        let lowered = f32::from_bits(read(&ducked, before, 1)[0][0]);
        assert!((lowered / plain - amplitude(-8.0)).abs() < 1e-6);
        assert_eq!(
            read(&clean, RATE * 9 / 5, 100),
            read(&ducked, RATE * 9 / 5, 100)
        );

        bed.samples = tone(RATE * 2, 12_000.0, 1.5);
        let loud = Mix::prepare(Some(2 * RATE as i64), vec![bed], vec![]).unwrap();
        let meter = loud.measure().unwrap();
        assert!(meter.limited && meter.whole.is_finite());
        assert!(meter.true_peak <= -1.0, "{} dBTP", meter.true_peak);
    }

    #[test]
    fn edits_at_a_block_border_and_seeks_under_twenty_mb_are_sample_exact() {
        let end = RATE * 63 + 13;
        let mut bed = Clip::new(tone(RATE / 10, 241.0, 0.18), 0, "music");
        bed.looped = true;
        let voice = Clip::new(tone(RATE / 5, 579.0, 0.5), 2 * RATE as i64, "voice");
        let prepare =
            |voice: Clip| Mix::prepare(Some(end as i64), vec![bed.clone(), voice], vec![]).unwrap();
        let mut edited = prepare(voice.clone()).with_cache_limit(20 * 1024 * 1024);
        let old_late = read(&edited, 62 * RATE, 200);
        let old_edge = read(&edited, 2 * RATE - 1200, 2400);
        assert!(edited.kept_bytes() <= 20 * 1024 * 1024);
        let changed = Clip {
            gain: -14.0,
            ..voice
        };
        let fresh = prepare(changed.clone());
        edited.replace(prepare(changed));
        let whole = read(&fresh, 0, end);
        for index in (0..=63).rev() {
            let from = index * RATE;
            let to = end.min(from + RATE);
            assert_eq!(
                read(&edited, from, to - from),
                whole[from..to],
                "block {index}"
            );
            assert!(edited.kept_bytes() <= 20 * 1024 * 1024);
        }
        assert_eq!(read(&edited, 62 * RATE, 200), old_late);
        assert_ne!(read(&edited, 2 * RATE - 1200, 2400), old_edge);
    }
}
