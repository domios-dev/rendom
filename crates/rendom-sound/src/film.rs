//! A mixer for resolved film cues. Time is measured in 48 kHz sample frames.
use crate::ear::{LowPass, Placement};
use crate::place;
use crate::room::{ReverbState, RoomSpec};
use crate::settings::Settings;
use crate::stage::{PlacedClipInfo, Stage};
use crate::{Block, BlockSource, Sample};
#[path = "film_dynamics.rs"]
mod dynamics;
pub use dynamics::Loudness;
use dynamics::{
    DUCK_AHEAD, HISTORY, LIMIT_AHEAD, Meter, Peaks, causal_target, duck, envelope, limit, peak,
};
use rendom_scene::Snapshot;
use rendom_solid::Solid;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, TryLockError};

pub const RATE: usize = 48_000;
pub const CACHE_LIMIT: usize = 512_000_000;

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
    /// Optional authored cue name (used when reporting voices omitted beyond the cap).
    pub name: String,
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
    /// Linear event impact strength (1.0 for normal clock-started cues).
    pub strength: f32,
    /// Spatial emitter in the world, or `None` for a cue that lies directly on the film.
    pub place: Option<Placement>,
}

impl Clip {
    pub fn new(samples: Arc<[Sample]>, from: i64, bus: impl Into<String>) -> Self {
        Self {
            name: String::new(),
            trim: 0..samples.len(),
            samples,
            from,
            bus: bus.into(),
            fades: [0; 2],
            looped: false,
            gain: 0.0,
            gain_keys: Gain::default(),
            pan: 0.0,
            strength: 1.0,
            place: None,
        }
    }

    fn end(&self, end: Option<i64>) -> i64 {
        if self.looped {
            end.unwrap_or(i64::MAX)
        } else {
            self.from.saturating_add(self.trim.len() as i64)
        }
    }

    fn at(&self, tick: i64, end: i64, strength_scale: f32) -> Sample {
        let age = tick.saturating_sub(self.from) as usize;
        let remaining = end.saturating_sub(tick) as usize;
        let fade_in = edge(age, self.fades[0]);
        let fade_out = edge(remaining - 1, self.fades[1]);
        let mut gain = amplitude(self.gain + self.gain_keys.at(tick)) * fade_in * fade_out;
        if strength_scale != 1.0 {
            gain *= strength_scale;
        }
        let pan = [1.0 - self.pan.max(0.0), 1.0 + self.pan.min(0.0)];
        let value = self.samples[self.trim.start + age % self.trim.len()];
        std::array::from_fn(|channel| value[channel] * gain * pan[channel])
    }

    #[inline]
    fn mono_at_base(&self, tick: i64, end: i64, base_gain: f32) -> f32 {
        let age = tick.saturating_sub(self.from) as usize;
        let remaining = end.saturating_sub(tick) as usize;
        let fade_in = edge(age, self.fades[0]);
        let fade_out = edge(remaining - 1, self.fades[1]);
        let gain = if self.gain_keys.keys.is_empty() {
            base_gain * fade_in * fade_out
        } else {
            amplitude(self.gain + self.gain_keys.at(tick))
                * (base_gain / amplitude(self.gain).max(1.0e-30))
                * fade_in
                * fade_out
        };
        let value = self.samples[self.trim.start + age % self.trim.len()];
        0.5 * (value[0] + value[1]) * gain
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
    filters: Vec<LowPass>,
    room_sends: Vec<f32>,
    room_out_gains: Vec<f32>,
    rooms: Vec<ReverbState>,
    kept_voices: Vec<bool>,
    limiter: f32,
    history: [Sample; HISTORY],
}

impl State {
    fn converged_to(&self, other: &Self) -> bool {
        let eps = 1.0e-6;
        self.duck == other.duck
            && self.filters == other.filters
            && self.room_sends == other.room_sends
            && self.room_out_gains == other.room_out_gains
            && self.kept_voices == other.kept_voices
            && (self.limiter - other.limiter).abs() <= eps
            && self
                .history
                .iter()
                .zip(&other.history)
                .all(|(a, b)| (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps)
            && self.rooms.len() == other.rooms.len()
            && self
                .rooms
                .iter()
                .zip(&other.rooms)
                .all(|(a, b)| a.approx_eq(b, eps))
    }
}

#[derive(Clone)]
struct MixedBlock {
    samples: Arc<[Sample]>,
    after: State,
    limited: bool,
}

impl MixedBlock {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(&*self.samples)
            + std::mem::size_of_val(&*self.after.duck)
            + std::mem::size_of_val(&*self.after.filters)
            + std::mem::size_of_val(&*self.after.room_sends)
            + std::mem::size_of_val(&*self.after.room_out_gains)
            + std::mem::size_of_val(&*self.after.kept_voices)
            + self.after.rooms.iter().map(ReverbState::bytes).sum::<usize>()
    }
}

#[derive(Clone, Default)]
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
    clip_base_gains: Vec<f32>,
    placed: Vec<PlacedClipInfo>,
    placed_buses: Vec<usize>,
    stage: Option<Stage>,
    settings: Settings,
    buses: Vec<(f32, Option<usize>)>,
    order: Vec<usize>,
    ducks: Vec<(usize, usize, f32)>,
    active_ducks: bool,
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
    pub fn prepare(end: Option<i64>, clips: Vec<Clip>, buses: Vec<Bus>) -> Result<Self, Error> {
        Self::prepare_in(end, clips, buses, None, None, Vec::new(), Settings::default())
    }

    /// Build a mix with optional scene placement, rigid wall geometry, rooms, and explicit settings.
    pub fn prepare_in(
        end: Option<i64>,
        clips: Vec<Clip>,
        mut buses: Vec<Bus>,
        snapshot: Option<Snapshot>,
        solid: Option<Arc<Solid>>,
        rooms: Vec<RoomSpec>,
        settings: Settings,
    ) -> Result<Self, Error> {
        settings
            .validate()
            .map_err(|why| Error::new("sound.bad_setting", why.message))?;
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
        // Effective static gain of each bus through its parent chain (used for voice-cap ranking).
        let bus_chain_gain = |mut bus: usize| -> f32 {
            let mut g = 1.0_f32;
            loop {
                let (gain, parent) = routes[bus];
                g *= gain;
                match parent {
                    Some(p) => bus = p,
                    None => return g,
                }
            }
        };
        let has_placed = clips.iter().any(|clip| clip.place.is_some());
        let stage = if has_placed {
            let snapshot = snapshot.ok_or_else(|| {
                Error::new("sound.no_place", "Placed sound requires a scene snapshot")
            })?;
            Some(
                Stage::new(snapshot, solid, &rooms)
                    .map_err(|(code, why)| Error::new(code, why))?,
            )
        } else {
            None
        };
        let mut placed = Vec::new();
        let mut placed_bus_set = BTreeSet::new();
        let clips = clips
            .into_iter()
            .enumerate()
            .map(|(index, clip)| {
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
                    || !clip.strength.is_finite()
                    || clip.strength < 0.0
                {
                    return Err(Error::new(
                        "sound.bad_gain",
                        "Invalid gain, key order, strength or pan",
                    ));
                }
                if let Some(placement) = &clip.place {
                    if !placement.near.is_finite()
                        || !placement.far.is_finite()
                        || placement.near <= 0.0
                        || placement.far <= placement.near
                    {
                        return Err(Error::new(
                            "sound.bad_range",
                            "Listening range requires 0 < near < far",
                        ));
                    }
                    if placement
                        .in_scene
                        .keys
                        .iter()
                        .any(|&(_, v)| !v.is_finite() || !(0.0..=1.0).contains(&v))
                        || placement
                            .in_scene
                            .keys
                            .windows(2)
                            .any(|pair| pair[0].0 >= pair[1].0)
                    {
                        return Err(Error::new(
                            "sound.bad_in_scene",
                            "in_scene track values must lie in 0..=1 with increasing ticks",
                        ));
                    }
                    let resolved = stage
                        .as_ref()
                        .expect("stage prepared for placed clips")
                        .resolve(placement)
                        .map_err(|why| Error::new("sound.no_place", why))?;
                    placed_bus_set.insert(bus);
                    let placed_index = placed.len();
                    placed.push(PlacedClipInfo {
                        placed_index,
                        clip_index: index,
                        bus_slot: bus,
                        bus_gain: bus_chain_gain(bus),
                        from: clip.from,
                        stop: clip.end(end),
                        place: resolved,
                        in_scene: placement.in_scene.clone(),
                    });
                }
                Ok((clip, bus))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let placed_buses: Vec<usize> = placed_bus_set.into_iter().collect();
        for info in &mut placed {
            info.bus_slot = placed_buses
                .binary_search(&info.bus_slot)
                .expect("placed clip bus recorded");
        }
        let power = settings.step_strength_power;
        let clip_base_gains: Vec<f32> = clips
            .iter()
            .map(|(clip, _)| {
                let s = place::strength_gain(clip.strength, power);
                let mut g = amplitude(clip.gain);
                if s != 1.0 {
                    g *= s;
                }
                g
            })
            .collect();
        // Detect whether any clip routes into a ducking key bus (directly or via parent bus).
        let mut key_reachable = vec![false; routes.len()];
        for &(_, clip_bus_idx) in &clips {
            let mut cur = Some(clip_bus_idx);
            while let Some(b) = cur {
                key_reachable[b] = true;
                cur = routes[b].1;
            }
        }
        let active_ducks = ducks.iter().any(|&(_, key, _)| key_reachable[key]);
        Ok(Self {
            end,
            clips,
            clip_base_gains,
            placed,
            placed_buses,
            stage,
            settings,
            buses: routes,
            order,
            ducks,
            active_ducks,
            look_ahead: true,
            cache: Mutex::default(),
            limit: CACHE_LIMIT,
        })
    }

    /// Acoustic placement settings active in this mix.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Names of placed cues omitted at any moment because more than `max_voices` played at once.
    pub fn omitted(&self) -> Vec<String> {
        let (Some(stage), Some(end)) = (&self.stage, self.end) else {
            return Vec::new();
        };
        let power = self.settings.step_strength_power;
        let dropped = stage.find_omitted(end, self.settings, &self.placed, |clip_index, tick| {
            let (clip, _) = &self.clips[clip_index];
            amplitude(clip.gain + clip.gain_keys.at(tick))
                * place::strength_gain(clip.strength, power)
        });
        let mut names = BTreeSet::new();
        for index in dropped {
            let name = &self.clips[index].0.name;
            if name.is_empty() {
                names.insert(format!("clip_{index}"));
            } else {
                names.insert(name.clone());
            }
        }
        names.into_iter().collect()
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

    /// Read only resident samples. A missing block leaves the destination
    /// untouched and lets the caller play its current generation meanwhile.
    pub fn read_kept(&self, from: i64, out: &mut [Sample]) -> Result<Read, Error> {
        let end = self.end.unwrap_or(i64::MAX);
        if from >= end {
            return Ok(Read::Over);
        }
        let cache = match self.cache.try_lock() {
            Ok(cache) => cache,
            Err(TryLockError::WouldBlock) => return Ok(Read::Pending),
            Err(TryLockError::Poisoned(_)) => {
                return Err(Error::new("sound.cache", "Mix cache failed"));
            }
        };
        let count = out.len().min(end.saturating_sub(from) as usize);
        let silence = count.min(from.saturating_neg().max(0) as usize);
        if silence != count {
            let first = (from + silence as i64) / RATE as i64;
            let last = (from + (count - 1) as i64) / RATE as i64;
            if (first..=last).any(|index| !cache.blocks.contains_key(&index)) {
                return Ok(Read::Pending);
            }
        }
        out[..silence].fill([0.0; 2]);
        let mut written = silence;
        while written < count {
            let tick = from + written as i64;
            let index = tick / RATE as i64;
            let offset = tick as usize % RATE;
            let take = (count - written).min(RATE - offset);
            out[written..written + take]
                .copy_from_slice(&cache.blocks[&index].samples[offset..offset + take]);
            written += take;
        }
        Ok(Read::Samples(count))
    }

    /// Build a requested block and its successor without holding the cache
    /// lock across DSP. Superseded seeks stop at the next block boundary.
    pub fn warm(&self, tick: i64, mut keep: impl FnMut() -> bool) {
        let index = tick.max(0) / RATE as i64;
        for target in index..=index + 1 {
            if target * RATE as i64 >= self.end.unwrap_or(i64::MAX) {
                break;
            }
            let (start, mut state) = {
                let cache = self.cache.lock().unwrap();
                if cache.blocks.contains_key(&target) {
                    continue;
                }
                cache.blocks.range(..target).next_back().map_or_else(
                    || (self.first_audible_block().min(target), self.start_state()),
                    |(&i, block)| (i + 1, block.after.clone()),
                )
            };
            for current in start..=target {
                if !keep() {
                    return;
                }
                let block = self.make_block(current, state);
                state = block.after.clone();
                if current == target {
                    let mut cache = self.cache.lock().unwrap();
                    if !cache.blocks.contains_key(&target) {
                        cache.keep(target, block, self.limit);
                    }
                }
            }
        }
    }

    fn first_audible_block(&self) -> i64 {
        let preview = if self.look_ahead {
            DUCK_AHEAD + LIMIT_AHEAD
        } else {
            0
        };
        self.clips
            .iter()
            .map(|(clip, _)| clip.from)
            .min()
            .unwrap_or(i64::MAX)
            .saturating_sub(preview as i64)
            .max(0)
            / RATE as i64
    }

    /// Reuse a playing revision's checkpoints while making the replacement
    /// elsewhere. The block samples are shared until the old mix is released.
    pub fn after_edit(self, previous: &Self) -> Self {
        let mut next = Self {
            end: previous.end,
            clips: previous.clips.clone(),
            clip_base_gains: previous.clip_base_gains.clone(),
            placed: previous.placed.clone(),
            placed_buses: previous.placed_buses.clone(),
            stage: previous.stage.clone(),
            settings: previous.settings,
            buses: previous.buses.clone(),
            order: previous.order.clone(),
            ducks: previous.ducks.clone(),
            active_ducks: previous.active_ducks,
            look_ahead: previous.look_ahead,
            cache: Mutex::new(previous.cache.lock().unwrap().clone()),
            limit: previous.limit,
        };
        next.replace(self);
        next
    }

    /// Replace the resolved cues and retain cache entries whose samples are
    /// still valid. The replacement is prepared separately so failed edits
    /// leave the playing mix intact.
    pub fn replace(&mut self, mut replacement: Self) {
        replacement.limit = self.limit;
        let old_cache = self.cache.get_mut().unwrap();
        let n_rooms = self.stage.as_ref().map_or(0, Stage::room_count);
        let cap = self.settings.max_voices_count();
        if self.end != replacement.end
            || self.buses != replacement.buses
            || self.order != replacement.order
            || self.ducks != replacement.ducks
            || self.look_ahead != replacement.look_ahead
            || self.settings != replacement.settings
            || self.stage.as_ref().map(Stage::identity)
                != replacement.stage.as_ref().map(Stage::identity)
            || (n_rooms > 0 && self.placed_buses != replacement.placed_buses)
            || (self.placed.len() > cap) != (replacement.placed.len() > cap)
        {
            *self = replacement;
            return;
        }

        let equal = |a: &(Clip, usize), b: &(Clip, usize)| {
            let (left, bus) = a;
            let (right, other_bus) = b;
            bus == other_bus
                && Arc::ptr_eq(&left.samples, &right.samples)
                && left.from == right.from
                && left.trim == right.trim
                && left.fades == right.fades
                && left.looped == right.looped
                && left.gain == right.gain
                && left.gain_keys == right.gain_keys
                && left.pan == right.pan
                && left.strength == right.strength
                && left.place == right.place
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

        // Map unchanged placed clips from `self` into `replacement`'s layout so adding,
        // removing or reordering placed cues never panics or misaligns per-clip filter/send state.
        let old_len = self.clips.len();
        let new_len = replacement.clips.len();
        let mut old_placed_by_clip = vec![None; old_len];
        for info in &self.placed {
            old_placed_by_clip[info.clip_index] = Some(info.placed_index);
        }
        let remap_placed: Vec<Option<usize>> = replacement
            .placed
            .iter()
            .map(|info| {
                if info.clip_index < prefix {
                    old_placed_by_clip[info.clip_index]
                } else if info.clip_index >= new_len - suffix {
                    let tail_offset = new_len - info.clip_index;
                    old_placed_by_clip[old_len - tail_offset]
                } else {
                    None
                }
            })
            .collect();
        let needs_remap = self.placed.len() != replacement.placed.len()
            || remap_placed
                .iter()
                .enumerate()
                .any(|(i, &src)| src != Some(i));
        let track_kept = replacement.placed.len() > cap;
        let remap_state = |state: &State| -> State {
            if !needs_remap {
                return state.clone();
            }
            let new_placed = remap_placed.len();
            let mut filters = vec![LowPass::default(); new_placed];
            let mut room_sends = vec![0.0; new_placed * n_rooms];
            let mut kept_voices = if track_kept {
                vec![false; new_placed]
            } else {
                Vec::new()
            };
            for (dst, &src) in remap_placed.iter().enumerate() {
                if let Some(src) = src {
                    filters[dst] = state.filters[src];
                    if n_rooms > 0 {
                        room_sends[dst * n_rooms..(dst + 1) * n_rooms]
                            .copy_from_slice(&state.room_sends[src * n_rooms..(src + 1) * n_rooms]);
                    }
                    if track_kept {
                        kept_voices[dst] = state.kept_voices[src];
                    }
                }
            }
            State {
                duck: state.duck.clone(),
                filters,
                room_sends,
                room_out_gains: state.room_out_gains.clone(),
                rooms: state.rooms.clone(),
                kept_voices,
                limiter: state.limiter,
                history: state.history,
            }
        };

        let last = changed.map(|(clip, _)| clip.end(self.end)).max().unwrap();
        let preview = if self.look_ahead {
            DUCK_AHEAD + LIMIT_AHEAD
        } else {
            0
        };
        let first = first.saturating_sub(preview as i64).max(0) / RATE as i64;
        let stale = old_cache.blocks.split_off(&first);
        old_cache.bytes -= stale.values().map(MixedBlock::bytes).sum::<usize>();
        if needs_remap {
            let mut new_bytes = 0;
            for block in old_cache.blocks.values_mut() {
                block.after = remap_state(&block.after);
                new_bytes += block.bytes();
            }
            old_cache.bytes = new_bytes;
        }

        // If a dirty block has been evicted, rebuild from the nearest retained
        // checkpoint before it. The state must agree exactly before we reuse
        // any old suffix, and only after all changed inputs have passed.
        if let Some((&last_kept, _)) = stale.last_key_value() {
            let (start, mut state) = old_cache.blocks.last_key_value().map_or_else(
                || (0, replacement.start_state()),
                |(&i, block)| (i + 1, block.after.clone()),
            );
            let end = last_kept + 1;
            let mut stale = stale.into_iter().peekable();
            for index in start..end {
                let block = replacement.make_block(index, state);
                state = block.after.clone();
                let previous = stale.next_if(|(i, _)| *i == index);
                let converged = (index + 1).saturating_mul(RATE as i64) >= last
                    && previous.is_some_and(|(_, old)| remap_state(&old.after).converged_to(&state));
                old_cache.keep(index, block, self.limit);
                if converged {
                    for (i, mut block) in stale {
                        if needs_remap {
                            block.after = remap_state(&block.after);
                        }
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
            for &sample in block.samples.iter() {
                meter.push(sample);
            }
        }
        Ok(meter.finish(limited))
    }

    fn start_state(&self) -> State {
        let n_rooms = self.stage.as_ref().map_or(0, Stage::room_count);
        let n_bus_slots = self.placed_buses.len();
        let cap = self.settings.max_voices_count();
        let room_out_gains = self
            .stage
            .as_ref()
            .map_or_else(Vec::new, |stage| stage.room_out_gains_at(0, self.settings));
        State {
            duck: vec![1.0; self.ducks.len()],
            filters: vec![LowPass::default(); self.placed.len()],
            room_sends: vec![0.0; self.placed.len() * n_rooms],
            room_out_gains,
            rooms: (0..n_rooms * n_bus_slots)
                .map(|_| ReverbState::new())
                .collect(),
            kept_voices: if self.placed.len() > cap {
                vec![false; self.placed.len()]
            } else {
                Vec::new()
            },
            limiter: 1.0,
            history: [[0.0; 2]; HISTORY],
        }
    }

    fn in_block(&self, cache: &mut Cache, index: i64, run: impl FnOnce(&MixedBlock)) {
        if let Some(block) = cache.blocks.get(&index) {
            run(block);
            return;
        }
        let (first, mut state) = cache.blocks.range(..index).next_back().map_or_else(
            || (self.first_audible_block().min(index), self.start_state()),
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

    fn raw(
        &self,
        from: i64,
        count: usize,
        checkpoint_tick: i64,
        state: &mut State,
    ) -> Vec<Sample> {
        let width = self.buses.len();
        let mut rows = vec![[0.0; 2]; count * width];
        let power = self.settings.step_strength_power;
        for (clip, bus) in &self.clips {
            if clip.place.is_some() {
                continue;
            }
            let stop = clip.end(self.end);
            let first = clip.from.max(from);
            let last = stop
                .min(from.saturating_add(count as i64))
                .min(self.end.unwrap_or(i64::MAX));
            let strength_scale = place::strength_gain(clip.strength, power);
            for tick in first..last {
                let sample = clip.at(tick, stop, strength_scale);
                add(&mut rows[(tick - from) as usize * width + bus], sample);
            }
        }
        if let Some(stage) = &self.stage {
            let limit = self
                .end
                .unwrap_or(i64::MAX)
                .saturating_sub(from)
                .max(0) as usize;
            let placed_count = count.min(limit);
            let clip_base_gains = &self.clip_base_gains;
            place::mix_into(
                stage,
                from,
                placed_count,
                checkpoint_tick,
                self.settings,
                &self.placed,
                &self.placed_buses,
                &mut state.filters,
                &mut state.room_sends,
                &mut state.room_out_gains,
                &mut state.rooms,
                &mut state.kept_voices,
                |clip_index, tick| {
                    let (clip, _) = &self.clips[clip_index];
                    if clip.gain_keys.keys.is_empty() {
                        clip_base_gains[clip_index]
                    } else {
                        amplitude(clip.gain + clip.gain_keys.at(tick))
                            * place::strength_gain(clip.strength, power)
                    }
                },
                |clip_index, tick, out_mono: &mut [f32]| {
                    let (clip, _) = &self.clips[clip_index];
                    let base_gain = clip_base_gains[clip_index];
                    if clip.gain_keys.keys.is_empty() && clip.fades == [0, 0] {
                        let trim_start = clip.trim.start;
                        let trim_len = clip.trim.len();
                        let samples = &clip.samples[trim_start..trim_start + trim_len];
                        let mut idx = (tick.saturating_sub(clip.from) as usize) % trim_len;
                        let scale = 0.5 * base_gain;
                        for dst in out_mono.iter_mut() {
                            let s = samples[idx];
                            *dst = (s[0] + s[1]) * scale;
                            idx += 1;
                            if idx == trim_len {
                                idx = 0;
                            }
                        }
                    } else {
                        let stop = clip.end(self.end);
                        for (i, dst) in out_mono.iter_mut().enumerate() {
                            *dst = clip.mono_at_base(tick + i as i64, stop, base_gain);
                        }
                    }
                },
                |clip_index, tick| {
                    let (clip, _) = &self.clips[clip_index];
                    let stop = clip.end(self.end);
                    let strength_scale = place::strength_gain(clip.strength, power);
                    clip.at(tick, stop, strength_scale)
                },
                |bus, tick, stereo| {
                    add(&mut rows[(tick - from) as usize * width + bus], stereo);
                },
            );
        }
        rows
    }

    fn make_block(&self, index: i64, mut state: State) -> MixedBlock {
        let from = index * RATE as i64;
        let count = RATE.min(self.end.unwrap_or(i64::MAX).saturating_sub(from) as usize);
        let duck_ahead = if self.look_ahead && self.active_ducks {
            DUCK_AHEAD
        } else {
            0
        };
        let limit_ahead = if self.look_ahead { LIMIT_AHEAD } else { 0 };
        let mixed_count = count + limit_ahead;
        let through = from.saturating_add((mixed_count + duck_ahead) as i64);
        let checkpoint_tick = from.saturating_add(count as i64);
        if state.limiter == 1.0
            && state.duck.iter().all(|&gain| gain == 1.0)
            && state.history.iter().all(|&sample| sample == [0.0; 2])
            && state.filters.iter().all(LowPass::is_silent)
            && state.rooms.iter().all(ReverbState::is_silent)
            && !self
                .clips
                .iter()
                .any(|(clip, _)| clip.from < through && clip.end(self.end) > from)
        {
            if let Some(stage) = &self.stage
                && !state.room_out_gains.is_empty()
            {
                state.room_out_gains = stage.room_out_gains_at(checkpoint_tick, self.settings);
            }
            return MixedBlock {
                samples: vec![[0.0; 2]; count].into(),
                after: state,
                limited: false,
            };
        }
        let width = self.buses.len();
        let rows = self.raw(from, mixed_count + duck_ahead, checkpoint_tick, &mut state);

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
        let mut film = Vec::with_capacity(HISTORY + mixed_count);
        film.extend_from_slice(&state.history);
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
            if i + 1 == count {
                state.duck.copy_from_slice(&preview);
            }
        }
        state.history.copy_from_slice(&film[count..count + HISTORY]);
        let levels = if self.look_ahead {
            envelope(&film, count)
        } else {
            film[HISTORY..].iter().copied().map(causal_target).collect()
        };
        let mut output = Vec::with_capacity(count);
        let mut limited = false;
        for (&sample, level) in film[HISTORY..].iter().zip(levels) {
            let gain = limit(level, &mut state.limiter);
            limited |= gain < 1.0;
            output.push(sample.map(|value| value * gain));
        }
        MixedBlock {
            samples: output.into(),
            after: state,
            limited,
        }
    }
}

impl BlockSource for Mix {
    fn block(&self, out: &mut [Sample], block: Block) -> usize {
        read_block(out, block, |tick, dest| self.read(tick, dest))
    }
}

/// Apply transport range, loop and scrub to a continuous sample reader.
pub fn read_block(
    out: &mut [Sample],
    block: Block,
    mut read: impl FnMut(i64, &mut [Sample]) -> Result<Read, Error>,
) -> usize {
    let count = if block.looping.is_some() {
        out.len()
    } else {
        block
            .end
            .saturating_add(block.tail)
            .saturating_sub(block.from)
            .clamp(0, out.len() as i64) as usize
    };
    let mut written = 0;
    while written < count {
        let time = block.from.saturating_add(written as i64);
        let (position, stop) = match block.looping {
            Some((first, last)) if first < last => {
                let pos = if time >= last {
                    first + (time - last) % (last - first)
                } else {
                    time
                };
                (pos, last)
            }
            _ => (time, block.end),
        };
        if position >= stop {
            out[written..count].fill([0.0; 2]);
            return count;
        }
        let take = (count - written).min(stop.saturating_sub(position) as usize);
        let dest = &mut out[written..written + take];
        let length = match read(position, dest) {
            Ok(Read::Samples(length)) => length,
            Ok(Read::Over) => 0,
            _ => return written,
        };
        dest[length..].fill([0.0; 2]);
        if let Some((start, len, fade)) = block.scrub.filter(|&(_, _, fade)| fade > 0) {
            for (offset, sample) in dest[..length].iter_mut().enumerate() {
                let age = position + offset as i64 - start;
                let gain = age.min(len - age).clamp(0, fade) as f32 / fade as f32;
                *sample = sample.map(|value| value * gain);
            }
        }
        written += take;
    }
    count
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
    fn permitted_true_peak_passes_and_the_limiter_attack_is_smooth_across_blocks() {
        let signal = tone(2 * RATE, 1000.0, amplitude(-1.5));
        let cue = Clip::new(Arc::clone(&signal), 0, "effects");
        let mix = Mix::prepare(Some(2 * RATE as i64), vec![cue], vec![]).unwrap();
        let meter = mix.measure().unwrap();
        assert!(
            !meter.limited && (meter.true_peak + 1.5).abs() < 0.04,
            "{meter:?}"
        );
        assert_eq!(
            read(&mix, RATE - 20, 40),
            signal[RATE - 20..RATE + 20]
                .iter()
                .map(|frame| frame.map(f32::to_bits))
                .collect::<Vec<_>>()
        );

        let bed = Clip::new(tone(2 * RATE, 50.0, 0.3), 0, "effects");
        let edge = RATE + 80;
        let hit = Clip::new(vec![[1.3; 2]; 200].into(), edge as i64, "effects");
        let mix = Mix::prepare(Some(2 * RATE as i64), vec![bed, hit], vec![]).unwrap();
        let attack = read(&mix, edge - 800, 799);
        let step = attack
            .windows(2)
            .map(|pair| (f32::from_bits(pair[1][0]) - f32::from_bits(pair[0][0])).abs())
            .fold(0.0_f32, f32::max);
        assert!(step < 0.0035, "attack moved {step} in one sample");
        let meter = mix.measure().unwrap();
        assert!(meter.true_peak <= -1.0 && meter.limited, "{meter:?}");
    }

    #[test]
    fn a_single_stale_block_does_not_eagerly_rebuild_an_hour() {
        let clip = Clip::new(tone(RATE, 440.0, 0.3), RATE as i64, "voice");
        let make = |clip| Mix::prepare(Some(3600 * RATE as i64), vec![clip], vec![]).unwrap();
        let mut mix = make(clip.clone());
        read(&mix, RATE, 12);
        // Keep only block one, as if earlier samples had been evicted.
        let cache = mix.cache.get_mut().unwrap();
        cache.bytes -= cache.blocks.remove(&0).unwrap().bytes();
        mix.replace(make(Clip { gain: -3.0, ..clip }));
        assert!(mix.kept_bytes() < RATE * 8 * 4);
        let mut out = [[0.0; 2]; 10];
        let far = 3590 * RATE as i64;
        assert_eq!(mix.read_kept(far, &mut out), Ok(Read::Pending));
        let mut turns = 0;
        mix.warm(far, || {
            turns += 1;
            turns < 2
        });
        assert_eq!(mix.read_kept(far, &mut out), Ok(Read::Pending));
    }

    #[test]
    fn edits_at_a_block_border_and_seeks_under_twenty_mb_are_sample_exact() {
        let end = RATE * 63 + 13;
        let mut bed = Clip::new(tone(RATE / 10, 241.0, 0.18), 0, "music");
        bed.looped = true;
        let voice = Clip::new(tone(RATE / 5, 579.0, 0.5), 2 * RATE as i64, "voice");
        let prepare =
            |voice: Clip| Mix::prepare(Some(end as i64), vec![bed.clone(), voice], vec![]).unwrap();
        let mut edited = prepare(voice.clone()).with_cache_limit(20_000_000);
        let old_late = read(&edited, 62 * RATE, 200);
        let old_edge = read(&edited, 2 * RATE - 1200, 2400);
        assert!(edited.kept_bytes() <= 20_000_000);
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
            assert!(edited.kept_bytes() <= 20_000_000);
        }
        assert_eq!(read(&edited, 62 * RATE, 200), old_late);
        assert_ne!(read(&edited, 2 * RATE - 1200, 2400), old_edge);
    }
}
