//! Place-to-ear acoustics: distance attenuation, equal-power direction panning,
//! wall occlusion rays, low-pass dullness, voice cap, cut smoothing, and named settings.

use crate::Sample;
use crate::room::{ReverbState, RoomSpec};
use rendom_core::math::{Vec3, dot, rotate_back, sub};
use rendom_core::{Camera, Error, Failure, Knob, Name, ObjectId, Setting, Tick};
use rendom_scene::{Build, Ease, Film, FrameState, Snapshot};
use rendom_solid::{Enclosure, Here, Solid, What};
use std::collections::BTreeSet;
use std::f32::consts::{FRAC_PI_4, PI, TAU};
use std::sync::Arc;

/// Sample rate shared with the film mixer.
const RATE: i64 = 48_000;
/// Substep size in samples for equal-power pan & filter linearization (0.33 ms, divides 480, 960, 2400, 48_000).
const SUBSTEP: i64 = 16;

/// Named knobs controlling spatial placement so tools and agents can list, set and read them back.
pub const KNOBS: &[Knob] = &[
    Knob::number(
        "step_ms",
        "ms",
        [1.0, 50.0],
        10.0,
        "how often sound distance and direction are sampled and smoothed between",
    ),
    Knob::number(
        "cut_smooth_ms",
        "ms",
        [1.0, 100.0],
        20.0,
        "how long placed sounds take to settle on a new camera after a hard cut",
    ),
    Knob::number(
        "step_strength_power",
        "",
        [0.1, 3.0],
        1.0,
        "how strongly an event's impact strength scales loudness; 1 is linear",
    ),
    Knob::number(
        "wall_step_ms",
        "ms",
        [10.0, 200.0],
        50.0,
        "how often wall blocking rays are cast for audible sounds",
    ),
    Knob::number(
        "wall_gain_db",
        "dB",
        [-36.0, 0.0],
        -10.0,
        "loudness drop when a solid wall stands between sound and ear",
    ),
    Knob::number(
        "wall_cutoff_hz",
        "Hz",
        [150.0, 6000.0],
        750.0,
        "low-pass cutoff when a solid wall blocks the sound",
    ),
    Knob::number(
        "far_cutoff_hz",
        "Hz",
        [1000.0, 20000.0],
        4500.0,
        "gentle high-frequency air rolloff near far distance",
    ),
    Knob::number(
        "max_voices",
        "",
        [1.0, 256.0],
        64.0,
        "maximum placed sounds mixed at once; softest beyond this are omitted",
    ),
    Knob::number(
        "room_smooth_ms",
        "ms",
        [10.0, 1000.0],
        150.0,
        "how long room reverberation takes to crossfade through a doorway",
    ),
    Knob::number(
        "room_damp_hz",
        "Hz",
        [500.0, 16000.0],
        3500.0,
        "high-frequency damping inside reverberant rooms",
    ),
];

/// Tunable acoustic placement settings, all backed by [`KNOBS`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub step_ms: f32,
    pub cut_smooth_ms: f32,
    pub step_strength_power: f32,
    pub wall_step_ms: f32,
    pub wall_gain_db: f32,
    pub wall_cutoff_hz: f32,
    pub far_cutoff_hz: f32,
    pub max_voices: f32,
    pub room_smooth_ms: f32,
    pub room_damp_hz: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step_ms: 10.0,
            cut_smooth_ms: 20.0,
            step_strength_power: 1.0,
            wall_step_ms: 50.0,
            wall_gain_db: -10.0,
            wall_cutoff_hz: 750.0,
            far_cutoff_hz: 4500.0,
            max_voices: 64.0,
            room_smooth_ms: 150.0,
            room_damp_hz: 3500.0,
        }
    }
}

impl Settings {
    /// All placement knobs, with ranges, units and defaults.
    pub fn knobs() -> &'static [Knob] {
        KNOBS
    }

    /// List every setting name with its current value.
    pub fn list(&self) -> Vec<(&'static str, f32)> {
        vec![
            ("step_ms", self.step_ms),
            ("cut_smooth_ms", self.cut_smooth_ms),
            ("step_strength_power", self.step_strength_power),
            ("wall_step_ms", self.wall_step_ms),
            ("wall_gain_db", self.wall_gain_db),
            ("wall_cutoff_hz", self.wall_cutoff_hz),
            ("far_cutoff_hz", self.far_cutoff_hz),
            ("max_voices", self.max_voices),
            ("room_smooth_ms", self.room_smooth_ms),
            ("room_damp_hz", self.room_damp_hz),
        ]
    }

    /// Read a setting back by name.
    pub fn get(&self, name: &str) -> Option<f32> {
        match name {
            "step_ms" => Some(self.step_ms),
            "cut_smooth_ms" => Some(self.cut_smooth_ms),
            "step_strength_power" => Some(self.step_strength_power),
            "wall_step_ms" => Some(self.wall_step_ms),
            "wall_gain_db" => Some(self.wall_gain_db),
            "wall_cutoff_hz" => Some(self.wall_cutoff_hz),
            "far_cutoff_hz" => Some(self.far_cutoff_hz),
            "max_voices" => Some(self.max_voices),
            "room_smooth_ms" => Some(self.room_smooth_ms),
            "room_damp_hz" => Some(self.room_damp_hz),
            _ => None,
        }
    }

    /// Validate and set one setting by name.
    pub fn set(&mut self, name: &str, value: f32) -> Result<(), Error> {
        let knob = KNOBS
            .iter()
            .find(|knob| knob.name == name)
            .ok_or_else(|| {
                let known: Vec<_> = KNOBS.iter().map(|k| k.name.as_ref()).collect();
                Error::new(
                    Failure::NotFound,
                    "sound.unknown_setting",
                    format!("no sound setting \"{name}\"; known: {}", known.join(", ")),
                    "use one of the listed sound settings",
                )
            })?;
        let Setting::Number(checked) = knob.setting(Some(Setting::Number(value)))? else {
            unreachable!("placement knobs are numeric");
        };
        match name {
            "step_ms" => self.step_ms = checked,
            "cut_smooth_ms" => self.cut_smooth_ms = checked,
            "step_strength_power" => self.step_strength_power = checked,
            "wall_step_ms" => self.wall_step_ms = checked,
            "wall_gain_db" => self.wall_gain_db = checked,
            "wall_cutoff_hz" => self.wall_cutoff_hz = checked,
            "far_cutoff_hz" => self.far_cutoff_hz = checked,
            "max_voices" => self.max_voices = checked,
            "room_smooth_ms" => self.room_smooth_ms = checked,
            "room_damp_hz" => self.room_damp_hz = checked,
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Validate all fields against their knob bounds.
    pub fn validate(&self) -> Result<(), Error> {
        let mut checked = *self;
        for (name, value) in self.list() {
            checked.set(name, value)?;
        }
        Ok(())
    }

    pub(crate) fn step_ticks(&self) -> i64 {
        ((f64::from(self.step_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn cut_smooth_ticks(&self) -> i64 {
        ((f64::from(self.cut_smooth_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn wall_step_ticks(&self) -> i64 {
        ((f64::from(self.wall_step_ms) * RATE as f64 / 1000.0).round() as i64).max(1)
    }

    pub(crate) fn max_voices_count(&self) -> usize {
        (self.max_voices.round() as usize).max(1)
    }

    pub(crate) fn room_slew_per_sample(&self) -> f32 {
        let samples = (f64::from(self.room_smooth_ms) * RATE as f64 / 1000.0).max(1.0);
        (1.0 / samples) as f32
    }
}

/// Where a placed cue emits its sound from.
#[derive(Clone, Debug, PartialEq)]
pub enum SourcePlace {
    /// Follows a named scene object over time.
    Object(Name),
    /// Fixed world position in metres (for example where a foot struck the ground).
    Point(Vec3),
}

/// Spatial placement parameters of one cue occurrence.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub source: SourcePlace,
    /// Full-volume listening radius in metres.
    pub near: f32,
    /// Distance in metres where the sound reaches silence.
    pub far: f32,
}

impl Placement {
    pub fn object(name: Name, near: f32, far: f32) -> Self {
        Self {
            source: SourcePlace::Object(name),
            near,
            far,
        }
    }

    pub fn point(at: Vec3, near: f32, far: f32) -> Self {
        Self {
            source: SourcePlace::Point(at),
            near,
            far,
        }
    }
}

/// Smooth inverse-distance rolloff: 1 up to `near`, 0 at and beyond `far`.
pub fn distance_gain(distance: f32, near: f32, far: f32) -> f32 {
    if !distance.is_finite() || distance >= far {
        return 0.0;
    }
    if distance <= near {
        return 1.0;
    }
    let u = (distance - near) / (far - near);
    let tail = 1.0 - u * u;
    (near / distance) * tail * tail
}

/// Distance in metres and horizontal pan in `[-1, 1]` (-1 left, +1 right) relative to the camera.
pub fn direction_pan(ear: &Camera, source: Vec3) -> (f32, f32) {
    let delta = sub(source, ear.pos);
    let dist = dot(delta, delta).sqrt();
    if !dist.is_finite() || dist <= 1.0e-6 {
        return (0.0, 0.0);
    }
    let [right, _, _] = ear.axes();
    let pan = (dot(delta, right) / dist).clamp(-1.0, 1.0);
    (dist, pan)
}

/// Equal-power stereo gains `[left, right]` with `left^2 + right^2 == 1`.
pub fn equal_power(pan: f32) -> [f32; 2] {
    let angle = (pan.clamp(-1.0, 1.0) + 1.0) * FRAC_PI_4;
    let (right, left) = angle.sin_cos();
    [left, right]
}

/// Amplitude factor from an event's impact strength.
pub fn strength_gain(strength: f32, power: f32) -> f32 {
    if !strength.is_finite() || strength <= 0.0 {
        return 0.0;
    }
    if strength == 1.0 {
        return 1.0;
    }
    strength.clamp(0.0, 4.0).powf(power)
}

/// Raised-cosine ease in `[0, 1]` with zero slope at both ends.
pub fn smooth_step(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    0.5 - 0.5 * (PI * u).cos()
}

/// Effective low-pass cutoff (Hz) from wall occlusion `occ` in `[0, 1]` and normalized distance `far_share`.
pub fn dullness_cutoff(occ: f32, far_share: f32, settings: &Settings) -> f32 {
    let occ = occ.clamp(0.0, 1.0);
    let u = far_share.clamp(0.0, 1.0);
    if occ <= 0.0 && u <= 0.0 {
        return 20_000.0;
    }
    let air = 20_000.0 * (settings.far_cutoff_hz / 20_000.0).powf(u);
    if occ <= 0.0 {
        return air;
    }
    let target = settings.wall_cutoff_hz.min(air);
    air * (target / air).powf(occ)
}

/// Linear loudness factor for wall occlusion `occ` in `[0, 1]`.
pub fn wall_attenuation(occ: f32, wall_gain_db: f32) -> f32 {
    if occ <= 0.0 {
        return 1.0;
    }
    10.0_f32.powf((wall_gain_db * occ.clamp(0.0, 1.0)) / 20.0)
}

/// Unconditionally stable 2-stage 1-pole low-pass filter (12 dB/oct) for wall and air dullness.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LowPass {
    y1: f32,
    y2: f32,
}

impl LowPass {
    #[inline]
    pub(crate) fn alpha(cutoff_hz: f32) -> f32 {
        if cutoff_hz >= 19_500.0 {
            1.0
        } else {
            let w = TAU * cutoff_hz.clamp(20.0, 19_500.0) / RATE as f32;
            (1.0 - (-w).exp()).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, x: f32, alpha: f32) -> f32 {
        if alpha >= 1.0 {
            self.y1 = x;
            self.y2 = x;
            return x;
        }
        let mut y1 = self.y1 + alpha * (x - self.y1);
        let mut y2 = self.y2 + alpha * (y1 - self.y2);
        if y1.abs() < 1.0e-20 {
            y1 = 0.0;
        }
        if y2.abs() < 1.0e-20 {
            y2 = 0.0;
        }
        self.y1 = y1;
        self.y2 = y2;
        y2
    }

    pub(crate) fn is_silent(&self) -> bool {
        self.y1 == 0.0 && self.y2 == 0.0
    }
}

/// Deterministic seeded file picker that never chooses the same index twice in a row
/// when at least two files are available.
#[derive(Clone, Debug)]
pub struct FilePicker {
    seed: u64,
    previous: Option<usize>,
    count: usize,
}

impl FilePicker {
    pub fn new(scene_seed: u64, cue_id: u32, count: usize) -> Self {
        Self {
            seed: scene_seed ^ u64::from(cue_id),
            previous: None,
            count,
        }
    }

    pub fn next_index(&mut self) -> usize {
        debug_assert!(self.count > 0);
        // SplitMix64 mixing; excludes the previous choice before indexing.
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut hash = self.seed;
        hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        hash ^= hash >> 31;
        let alternatives = self.previous.filter(|_| self.count > 1);
        let mut index =
            (hash % (self.count - usize::from(alternatives.is_some())) as u64) as usize;
        if alternatives.is_some_and(|last| index >= last) {
            index += 1;
        }
        self.previous = Some(index);
        index
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ControlPoint {
    pub gain: f32,
    pub pan: f32,
    pub far_share: f32,
}

impl ControlPoint {
    const SILENT: Self = Self {
        gain: 0.0,
        pan: 0.0,
        far_share: 0.0,
    };

    fn lerp(self, other: Self, share: f32) -> Self {
        Self {
            gain: self.gain + (other.gain - self.gain) * share,
            pan: self.pan + (other.pan - self.pan) * share,
            far_share: self.far_share + (other.far_share - self.far_share) * share,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub start: i64,
    pub end: i64,
    pub has_pre_cut: bool,
}

impl Segment {
    fn knot_count(self, step: i64) -> i64 {
        let last_offset = (self.end - 1) - self.start;
        let full = last_offset / step;
        if full * step < last_offset {
            full + 2
        } else {
            full + 1
        }
    }

    fn knot_tick(self, index: i64, step: i64) -> i64 {
        (self.start + index * step).min(self.end - 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ResolvedSource {
    Object(usize, ObjectId),
    Point(Vec3),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedPlace {
    pub source: ResolvedSource,
    pub near: f32,
    pub far: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlacedClipInfo {
    pub placed_index: usize,
    pub clip_index: usize,
    pub from: i64,
    pub stop: i64,
    pub place: ResolvedPlace,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedRoom {
    pub object_index: usize,
    pub inside: Name,
    pub use_mesh_ray: bool,
    pub gains: [f32; 4],
    pub wet: f32,
}

impl ResolvedRoom {
    fn contains(&self, frame: &FrameState, here: Option<&Here<'_>>, point: Vec3) -> bool {
        let Some(space) = frame
            .objects
            .get(self.object_index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
        else {
            return false;
        };
        let rel = rotate_back(space.turn, sub(point, space.middle));
        if (rel[0] / space.size[0]).abs() > 0.5
            || (rel[1] / space.size[1]).abs() > 0.5
            || (rel[2] / space.size[2]).abs() > 0.5
        {
            return false;
        }
        if !self.use_mesh_ray {
            return true;
        }
        let Some(here) = here else {
            return true;
        };
        let span = space.size[0].hypot(space.size[1]).hypot(space.size[2]) * 2.0 + 1.0;
        let far = [point[0], point[1], point[2] + span];
        here.between(point, far, What::Only(&self.inside))
            .ok()
            .flatten()
            .is_some_and(|touch| touch.up[2] > 0.0)
    }
}

/// Scene snapshot, optional rigid solid world, rooms, and precomputed camera-cut segments.
#[derive(Clone)]
pub(crate) struct Stage {
    snapshot: Snapshot,
    solid: Option<Arc<Solid>>,
    rooms: Vec<ResolvedRoom>,
    segments: Vec<Segment>,
}

impl Stage {
    pub(crate) fn new(
        snapshot: Snapshot,
        solid: Option<Arc<Solid>>,
        rooms: &[RoomSpec],
    ) -> Result<Self, (&'static str, String)> {
        let film = snapshot.film();
        let strikes = &film.time.strikes;
        let mut resolved_rooms = Vec::with_capacity(rooms.len());
        for room in rooms {
            if !room.decay.is_finite() || !(0.05..=20.0).contains(&room.decay) {
                return Err((
                    "sound.bad_room",
                    format!("room {} decay {} must lie in 0.05..=20 s", room.name, room.decay),
                ));
            }
            if !room.wet.is_finite() || !(0.0..=1.0).contains(&room.wet) {
                return Err((
                    "sound.bad_room",
                    format!("room {} wet {} must lie in 0..=1", room.name, room.wet),
                ));
            }
            let Some((object_index, object)) = film
                .scene
                .objects
                .iter()
                .enumerate()
                .find(|(_, object)| object.name == room.inside)
            else {
                return Err((
                    "sound.no_place",
                    format!("room {} references unknown object \"{}\"", room.name, room.inside),
                ));
            };
            let use_mesh_ray = match &object.build {
                Build::Solid { .. } => false,
                Build::Mesh { .. } => {
                    if let Some(solid) = &solid {
                        match solid.enclosure(&room.inside) {
                            Ok(Enclosure::Closed | Enclosure::Reversed) => true,
                            Ok(Enclosure::Open | Enclosure::Cut) => {
                                return Err((
                                    "sound.room_open",
                                    format!(
                                        "room {} inside \"{}\" is not a closed volume",
                                        room.name, room.inside
                                    ),
                                ));
                            }
                            Err(_) => {
                                return Err((
                                    "sound.room_open",
                                    format!(
                                        "room {} inside \"{}\" has no closed rigid volume",
                                        room.name, room.inside
                                    ),
                                ));
                            }
                        }
                    } else {
                        false
                    }
                }
                _ => {
                    return Err((
                        "sound.room_open",
                        format!(
                            "room {} inside \"{}\" must be a solid box or closed mesh",
                            room.name, room.inside
                        ),
                    ));
                }
            };
            resolved_rooms.push(ResolvedRoom {
                object_index,
                inside: room.inside.clone(),
                use_mesh_ray,
                gains: room.feedback_gains(),
                wet: room.wet,
            });
        }
        let mut segments = Vec::<Segment>::new();
        for shot in &film.scene.shots {
            let shot_from = shot
                .from
                .resolve(strikes)
                .map_err(|e| ("sound.no_place", e.message))?
                .0;
            let shot_to = shot
                .to
                .resolve(strikes)
                .map_err(|e| ("sound.no_place", e.message))?
                .0;
            if shot_to <= shot_from {
                continue;
            }
            let mut cuts = Vec::new();
            for pair in shot.camera.windows(2) {
                if pair[0].ease == Ease::Hold && pair[0].camera != pair[1].camera {
                    let at = pair[1]
                        .at
                        .resolve(strikes)
                        .map_err(|e| ("sound.no_place", e.message))?
                        .0;
                    if at > shot_from && at < shot_to {
                        cuts.push(at);
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut start = shot_from;
            for cut in cuts.into_iter().chain(std::iter::once(shot_to)) {
                let has_pre_cut = segments.last().is_some_and(|prev| prev.end == start);
                segments.push(Segment {
                    start,
                    end: cut,
                    has_pre_cut,
                });
                start = cut;
            }
        }
        Ok(Self {
            snapshot,
            solid,
            rooms: resolved_rooms,
            segments,
        })
    }

    pub(crate) fn room_count(&self) -> usize {
        self.rooms.len()
    }

    pub(crate) fn identity(&self) -> (rendom_scene::SceneId, bool, &[ResolvedRoom]) {
        (self.snapshot.id(), self.solid.is_some(), &self.rooms)
    }

    pub(crate) fn resolve(&self, placement: &Placement) -> Result<ResolvedPlace, String> {
        let source = match &placement.source {
            SourcePlace::Object(name) => {
                let (index, object) = self
                    .snapshot
                    .film()
                    .scene
                    .objects
                    .iter()
                    .enumerate()
                    .find(|(_, object)| object.name == *name)
                    .ok_or_else(|| format!("no object named \"{name}\" in the scene"))?;
                ResolvedSource::Object(index, object.id())
            }
            SourcePlace::Point(at) => ResolvedSource::Point(*at),
        };
        Ok(ResolvedPlace {
            source,
            near: placement.near,
            far: placement.far,
        })
    }

    /// Scan the control grid to find which clip indices are ever dropped beyond `max_voices`.
    pub(crate) fn find_omitted<G>(
        &self,
        end: i64,
        settings: Settings,
        clips: &[PlacedClipInfo],
        clip_level: G,
    ) -> BTreeSet<usize>
    where
        G: Fn(usize, i64) -> f32,
    {
        let mut omitted = BTreeSet::new();
        let cap = settings.max_voices_count();
        if clips.len() <= cap {
            return omitted;
        }
        let step = settings.step_ticks();
        let film = self.snapshot.film();
        let mut state: Option<FrameState> = None;
        let mut active = Vec::new();
        let mut ranked = Vec::new();

        for &seg in &self.segments {
            if seg.start >= end {
                break;
            }
            let win_end = seg.end.min(end);
            active.clear();
            for &info in clips {
                if info.from < win_end && info.stop > seg.start {
                    active.push(info);
                }
            }
            if active.len() <= cap {
                continue;
            }
            let knot_total = seg.knot_count(step);
            let k_last = (((win_end - 1 - seg.start) / step) + 1).min(knot_total - 1);
            for k in 0..=k_last {
                let tick = seg.knot_tick(k, step);
                let Some(frame) = eval_state(film, &mut state, tick) else {
                    continue;
                };
                ranked.clear();
                for &info in &active {
                    if tick < info.from || tick >= info.stop {
                        continue;
                    }
                    let cp = eval_point(frame, info.place);
                    if cp.gain > 0.0 {
                        let score = cp.gain * clip_level(info.clip_index, tick);
                        if score > 0.0 {
                            ranked.push((score, info.clip_index));
                        }
                    }
                }
                if ranked.len() > cap {
                    ranked.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    for &(_, clip_index) in &ranked[cap..] {
                        omitted.insert(clip_index);
                    }
                }
            }
        }
        omitted
    }

    /// Mix all placed clips active in `[from, from + count)`, updating `filters`,
    /// `room_sends` and `room_states` to their exact state at `checkpoint_tick` (`from + block_count`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mix_into<G, S, E>(
        &self,
        from: i64,
        count: usize,
        checkpoint_tick: i64,
        settings: Settings,
        clips: &[PlacedClipInfo],
        filters: &mut [LowPass],
        room_sends: &mut [f32],
        room_states: &mut [ReverbState],
        clip_level: G,
        mut sample_mono: S,
        mut emit: E,
    ) where
        G: Fn(usize, i64) -> f32,
        S: FnMut(usize, i64) -> f32,
        E: FnMut(Option<usize>, i64, [f32; 2]),
    {
        if count == 0 {
            return;
        }
        let n_rooms = self.rooms.len();
        let has_rooms = n_rooms > 0;
        if clips.is_empty() && room_states.iter().all(ReverbState::is_silent) {
            return;
        }
        let to = from.saturating_add(count as i64);
        let step = settings.step_ticks();
        let cut_smooth = settings.cut_smooth_ticks();
        let wall_step = settings.wall_step_ticks();
        let cap = settings.max_voices_count();
        let room_slew = settings.room_slew_per_sample();
        let cut_slew = 1.0 / cut_smooth as f32;
        let film = self.snapshot.film();
        let mut state: Option<FrameState> = None;

        // Track working DSP state across segments, and save exact checkpoint at `checkpoint_tick`.
        let mut working_filters = filters.to_vec();
        let mut saved_filters = filters.to_vec();
        let mut working_sends = room_sends.to_vec();
        let mut saved_sends = room_sends.to_vec();
        let mut room_inputs: Vec<Vec<Sample>> = if has_rooms {
            (0..n_rooms).map(|_| vec![[0.0; 2]; count]).collect()
        } else {
            Vec::new()
        };

        let mut active = Vec::new();
        let mut pre_cut = Vec::new();
        let mut pre_cut_occ = Vec::new();
        let mut grid = Vec::new();
        let mut wall_grid = Vec::new();
        let mut room_grid = Vec::new();
        let mut ranked = Vec::new();
        let mut ear_in = vec![false; n_rooms];

        for &seg in &self.segments {
            if seg.end <= from || seg.start >= to {
                continue;
            }
            let win_start = from.max(seg.start);
            let win_end = to.min(seg.end);
            active.clear();
            for &info in clips {
                if info.from < win_end && info.stop > win_start {
                    active.push(info);
                }
            }
            if active.is_empty() {
                continue;
            }

            let ramp = if seg.has_pre_cut {
                cut_smooth.min(seg.end - seg.start)
            } else {
                0
            };
            let need_pre_cut = ramp > 0
                && win_start < seg.start + ramp
                && active.iter().any(|info| info.from < seg.start);

            let stride = active.len();
            pre_cut.clear();
            pre_cut_occ.clear();
            if need_pre_cut {
                if let Some(frame) = eval_state(film, &mut state, seg.start - 1) {
                    pre_cut.extend(active.iter().map(|info| eval_point(frame, info.place)));
                    apply_voice_cap(&active, &mut pre_cut, seg.start - 1, cap, &clip_level, &mut ranked);
                    if let Some(solid) = &self.solid {
                        if pre_cut.iter().any(|cp| cp.gain > 0.0)
                            && let Ok(here) = solid.at(film, frame)
                        {
                            pre_cut_occ.extend(active.iter().zip(&pre_cut).map(|(info, cp)| {
                                if cp.gain > 0.0 {
                                    eval_occlusion(&here, frame, info.place)
                                } else {
                                    0.0
                                }
                            }));
                        } else {
                            pre_cut_occ.resize(stride, 0.0);
                        }
                    } else {
                        pre_cut_occ.resize(stride, 0.0);
                    }
                } else {
                    pre_cut.resize(stride, ControlPoint::SILENT);
                    pre_cut_occ.resize(stride, 0.0);
                }
            }

            let first_eval = (win_start - win_start.rem_euclid(SUBSTEP)).max(seg.start);
            let last_tick = win_end - 1;
            let last_eval =
                ((last_tick - last_tick.rem_euclid(SUBSTEP)) + SUBSTEP).min(seg.end - 1);

            // 10 ms distance & pan control grid.
            let knot_total = seg.knot_count(step);
            let k_first = ((first_eval - seg.start) / step).min(knot_total - 1);
            let k_last = (((last_eval - seg.start) / step) + 1).min(knot_total - 1);
            let knot_len = (k_last - k_first + 1) as usize;
            grid.clear();
            grid.resize(knot_len * stride, ControlPoint::SILENT);
            for k in k_first..=k_last {
                let tick = seg.knot_tick(k, step);
                if let Some(frame) = eval_state(film, &mut state, tick) {
                    let row_start = (k - k_first) as usize * stride;
                    let row = &mut grid[row_start..row_start + stride];
                    for (slot, info) in active.iter().enumerate() {
                        row[slot] = eval_point(frame, info.place);
                    }
                    apply_voice_cap(&active, row, tick, cap, &clip_level, &mut ranked);
                }
            }

            // 50 ms wall occlusion & room membership grid (only when Solid or rooms exist).
            let need_slow = self.solid.is_some() || has_rooms;
            let (w_first, w_last) = if need_slow {
                let w_total = seg.knot_count(wall_step);
                let wf = ((first_eval - seg.start) / wall_step).min(w_total - 1);
                let wl = (((last_eval - seg.start) / wall_step) + 1).min(w_total - 1);
                let w_len = (wl - wf + 1) as usize;
                wall_grid.clear();
                if self.solid.is_some() {
                    wall_grid.resize(w_len * stride, 0.0_f32);
                }
                room_grid.clear();
                if has_rooms {
                    room_grid.resize(w_len * stride * n_rooms, 0.0_f32);
                }
                let mut temp_cps = vec![ControlPoint::SILENT; stride];
                for w in wf..=wl {
                    let wtick = seg.knot_tick(w, wall_step);
                    let Some(frame) = eval_state(film, &mut state, wtick) else {
                        continue;
                    };
                    for (slot, info) in active.iter().enumerate() {
                        temp_cps[slot] = eval_point(frame, info.place);
                    }
                    apply_voice_cap(&active, &mut temp_cps, wtick, cap, &clip_level, &mut ranked);
                    if !temp_cps.iter().any(|cp| cp.gain > 0.0) {
                        continue;
                    }
                    let here = self
                        .solid
                        .as_ref()
                        .and_then(|solid| solid.at(film, frame).ok());
                    if let Some(here_ref) = &here {
                        let row_start = (w - wf) as usize * stride;
                        for (slot, info) in active.iter().enumerate() {
                            if temp_cps[slot].gain > 0.0 {
                                wall_grid[row_start + slot] =
                                    eval_occlusion(here_ref, frame, info.place);
                            }
                        }
                    }
                    if has_rooms {
                        for (r, room) in self.rooms.iter().enumerate() {
                            ear_in[r] = room.contains(frame, here.as_ref(), frame.camera.pos);
                        }
                        let base = (w - wf) as usize * stride * n_rooms;
                        for (slot, info) in active.iter().enumerate() {
                            if temp_cps[slot].gain <= 0.0 {
                                continue;
                            }
                            let src_pos = source_position(frame, info.place).map(|(p, _)| p);
                            for (r, room) in self.rooms.iter().enumerate() {
                                let src_in = src_pos.is_some_and(|p| {
                                    room.contains(frame, here.as_ref(), p)
                                });
                                let send = match (src_in, ear_in[r]) {
                                    (true, true) => 1.0_f32,
                                    (true, false) | (false, true) => 0.65_f32,
                                    (false, false) => 0.0_f32,
                                };
                                room_grid[base + slot * n_rooms + r] = send;
                            }
                        }
                    }
                }
                (wf, wl)
            } else {
                wall_grid.clear();
                room_grid.clear();
                (0, 0)
            };

            let has_walls = self.solid.is_some();
            let ramp_end = seg.start + ramp;
            for (slot, info) in active.iter().enumerate() {
                let clip_start = win_start.max(info.from);
                let clip_end = win_end.min(info.stop);
                let use_pre_cut = need_pre_cut && info.from < seg.start;
                let mut filter = if clip_start == info.from {
                    LowPass::default()
                } else {
                    working_filters[info.placed_index]
                };

                let sample_cp_occ = |tick: i64| -> (ControlPoint, f32) {
                    let tick = tick.clamp(seg.start, seg.end - 1);
                    let k = ((tick - seg.start) / step).clamp(k_first, k_last);
                    let t0 = seg.knot_tick(k, step);
                    let p0 = grid[(k - k_first) as usize * stride + slot];
                    let post_cp = if k < k_last {
                        let t1 = seg.knot_tick(k + 1, step);
                        let p1 = grid[(k + 1 - k_first) as usize * stride + slot];
                        if t1 > t0 {
                            p0.lerp(p1, (tick - t0) as f32 / (t1 - t0) as f32)
                        } else {
                            p0
                        }
                    } else {
                        p0
                    };
                    let post_occ = if has_walls {
                        let w = ((tick - seg.start) / wall_step).clamp(w_first, w_last);
                        let wt0 = seg.knot_tick(w, wall_step);
                        let o0 = wall_grid[(w - w_first) as usize * stride + slot];
                        if w < w_last {
                            let wt1 = seg.knot_tick(w + 1, wall_step);
                            let o1 = wall_grid[(w + 1 - w_first) as usize * stride + slot];
                            if wt1 > wt0 {
                                o0 + (o1 - o0) * ((tick - wt0) as f32 / (wt1 - wt0) as f32)
                            } else {
                                o0
                            }
                        } else {
                            o0
                        }
                    } else {
                        0.0
                    };
                    if use_pre_cut && tick < ramp_end {
                        let u = (tick - seg.start) as f32 / ramp as f32;
                        let s = smooth_step(u);
                        let occ = pre_cut_occ[slot] + (post_occ - pre_cut_occ[slot]) * s;
                        (pre_cut[slot].lerp(post_cp, s), occ)
                    } else {
                        (post_cp, post_occ)
                    }
                };

                let sample_room_target = |tick: i64, r: usize| -> f32 {
                    let tick = tick.clamp(seg.start, seg.end - 1);
                    let w = ((tick - seg.start) / wall_step).clamp(w_first, w_last);
                    let wt0 = seg.knot_tick(w, wall_step);
                    let s0 = room_grid[((w - w_first) as usize * stride + slot) * n_rooms + r];
                    if w < w_last {
                        let wt1 = seg.knot_tick(w + 1, wall_step);
                        let s1 =
                            room_grid[((w + 1 - w_first) as usize * stride + slot) * n_rooms + r];
                        if wt1 > wt0 {
                            s0 + (s1 - s0) * ((tick - wt0) as f32 / (wt1 - wt0) as f32)
                        } else {
                            s0
                        }
                    } else {
                        s0
                    }
                };

                // Initialize room sends on a clip's birth tick so short events (footsteps)
                // born inside a room excite that room immediately from sample 0.
                let send_base = info.placed_index * n_rooms;
                if has_rooms && clip_start == info.from {
                    for r in 0..n_rooms {
                        working_sends[send_base + r] = sample_room_target(clip_start, r);
                    }
                }

                let mut cursor = clip_start;
                while cursor < clip_end {
                    let base = cursor - cursor.rem_euclid(SUBSTEP);
                    let raw_start = base.max(seg.start);
                    let raw_end = (base + SUBSTEP).min(seg.end);
                    let (b_start, b_end) =
                        if use_pre_cut && raw_start < ramp_end && ramp_end < raw_end {
                            if cursor < ramp_end {
                                (raw_start, ramp_end)
                            } else {
                                (ramp_end, raw_end)
                            }
                        } else {
                            (raw_start, raw_end)
                        };
                    let sub_start = cursor;
                    let sub_end = clip_end.min(b_end);
                    let eval_end = if b_end == seg.end {
                        (seg.end - 1).max(b_start)
                    } else {
                        b_end
                    };
                    let (cp0, occ0) = sample_cp_occ(b_start);
                    let (cp1, occ1) = sample_cp_occ(eval_end);

                    let active_audio = cp0.gain > 0.0 || cp1.gain > 0.0 || !filter.is_silent();
                    if active_audio {
                        let wg0 = wall_attenuation(occ0, settings.wall_gain_db);
                        let wg1 = wall_attenuation(occ1, settings.wall_gain_db);
                        let [l0, r0] = equal_power(cp0.pan).map(|g| g * cp0.gain * wg0);
                        let [l1, r1] = equal_power(cp1.pan).map(|g| g * cp1.gain * wg1);
                        let alpha = if has_walls {
                            let fc = dullness_cutoff(
                                0.5 * (occ0 + occ1),
                                0.5 * (cp0.far_share + cp1.far_share),
                                &settings,
                            );
                            LowPass::alpha(fc)
                        } else {
                            1.0
                        };
                        let span = (eval_end - b_start) as f32;
                        let slew = if use_pre_cut && b_start < ramp_end {
                            cut_slew.max(room_slew)
                        } else {
                            room_slew
                        };
                        for tick in sub_start..sub_end {
                            let mono = sample_mono(info.clip_index, tick);
                            let filtered = filter.push(mono, alpha);
                            let (l, r) = if span > 0.0 {
                                let frac = (tick - b_start) as f32 / span;
                                (l0 + (l1 - l0) * frac, r0 + (r1 - r0) * frac)
                            } else {
                                (l0, r0)
                            };
                            let dry = [filtered * l, filtered * r];
                            if has_rooms {
                                let offset = (tick - from) as usize;
                                let mut max_wet = 0.0_f32;
                                for r_idx in 0..n_rooms {
                                    let target = sample_room_target(tick, r_idx);
                                    let cur = &mut working_sends[send_base + r_idx];
                                    *cur = target.clamp(*cur - slew, *cur + slew);
                                    let wet_share = *cur * self.rooms[r_idx].wet;
                                    if wet_share > 0.0 {
                                        room_inputs[r_idx][offset][0] += dry[0] * wet_share;
                                        room_inputs[r_idx][offset][1] += dry[1] * wet_share;
                                        max_wet = max_wet.max(wet_share);
                                    }
                                }
                                let dry_scale = (1.0 - max_wet * 0.45).clamp(0.35, 1.0);
                                emit(
                                    Some(info.clip_index),
                                    tick,
                                    [dry[0] * dry_scale, dry[1] * dry_scale],
                                );
                            } else {
                                emit(Some(info.clip_index), tick, dry);
                            }
                            if tick + 1 == checkpoint_tick {
                                saved_filters[info.placed_index] = filter;
                                if has_rooms {
                                    saved_sends[send_base..send_base + n_rooms]
                                        .copy_from_slice(&working_sends[send_base..send_base + n_rooms]);
                                }
                            }
                        }
                    } else if sub_start < checkpoint_tick && sub_end >= checkpoint_tick {
                        saved_filters[info.placed_index] = filter;
                        if has_rooms {
                            saved_sends[send_base..send_base + n_rooms]
                                .copy_from_slice(&working_sends[send_base..send_base + n_rooms]);
                        }
                    }
                    cursor = sub_end;
                }
                working_filters[info.placed_index] = filter;
                if clip_end < checkpoint_tick {
                    saved_filters[info.placed_index] = filter;
                    if has_rooms {
                        saved_sends[send_base..send_base + n_rooms]
                            .copy_from_slice(&working_sends[send_base..send_base + n_rooms]);
                    }
                }
            }
        }
        filters.copy_from_slice(&saved_filters);
        if has_rooms {
            room_sends.copy_from_slice(&saved_sends);
            let split = checkpoint_tick.saturating_sub(from).clamp(0, count as i64) as usize;
            let mut wet_out = vec![[0.0; 2]; count];
            for (r_idx, room) in self.rooms.iter().enumerate() {
                let input = &room_inputs[r_idx];
                room_states[r_idx].process_buffer(
                    &input[..split],
                    &mut wet_out[..split],
                    room.gains,
                    settings.room_damp_hz,
                );
                if count > split {
                    let mut lookahead = room_states[r_idx].clone();
                    lookahead.process_buffer(
                        &input[split..],
                        &mut wet_out[split..],
                        room.gains,
                        settings.room_damp_hz,
                    );
                }
            }
            for (offset, sample) in wet_out.into_iter().enumerate() {
                if sample[0] != 0.0 || sample[1] != 0.0 {
                    emit(None, from + offset as i64, sample);
                }
            }
        }
    }
}

fn apply_voice_cap<G>(
    active: &[PlacedClipInfo],
    row: &mut [ControlPoint],
    tick: i64,
    cap: usize,
    clip_level: &G,
    ranked: &mut Vec<(f32, usize)>,
) where
    G: Fn(usize, i64) -> f32,
{
    if active.len() <= cap {
        return;
    }
    ranked.clear();
    for (slot, (info, cp)) in active.iter().zip(row.iter()).enumerate() {
        if tick >= info.from && tick < info.stop && cp.gain > 0.0 {
            let score = cp.gain * clip_level(info.clip_index, tick);
            if score > 0.0 {
                ranked.push((score, slot));
            }
        }
    }
    if ranked.len() <= cap {
        return;
    }
    ranked.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| active[a.1].clip_index.cmp(&active[b.1].clip_index))
    });
    for &(_, slot) in &ranked[cap..] {
        row[slot].gain = 0.0;
    }
}

fn eval_state<'a>(
    film: Film<'_>,
    state: &'a mut Option<FrameState>,
    tick: i64,
) -> Option<&'a FrameState> {
    let tick = Tick(tick);
    if let Some(existing) = state.as_mut()
        && film.update_state_at(tick, existing).is_ok()
    {
        return state.as_ref();
    }
    *state = film.state_at(tick).ok();
    state.as_ref()
}

fn source_position(frame: &FrameState, place: ResolvedPlace) -> Option<(Vec3, Option<ObjectId>)> {
    match place.source {
        ResolvedSource::Point(at) => Some((at, None)),
        ResolvedSource::Object(index, id) => frame
            .objects
            .get(index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
            .map(|space| (space.middle, Some(id))),
    }
}

fn eval_point(frame: &FrameState, place: ResolvedPlace) -> ControlPoint {
    let Some((pos, _)) = source_position(frame, place) else {
        return ControlPoint::SILENT;
    };
    let (distance, pan) = direction_pan(&frame.camera, pos);
    let gain = distance_gain(distance, place.near, place.far);
    let far_share = if distance <= place.near {
        0.0
    } else {
        ((distance - place.near) / (place.far - place.near)).clamp(0.0, 1.0)
    };
    ControlPoint {
        gain,
        pan,
        far_share,
    }
}

fn eval_occlusion(here: &Here<'_>, frame: &FrameState, place: ResolvedPlace) -> f32 {
    let Some((source, emitter_id)) = source_position(frame, place) else {
        return 0.0;
    };
    let ear = frame.camera.pos;
    let delta = sub(source, ear);
    let dist = dot(delta, delta).sqrt();
    if !dist.is_finite() || dist <= 0.04 {
        return 0.0;
    }
    // For fixed ground points (footsteps), lift 2 cm and stop 2 cm short so the
    // supporting floor does not falsely self-occlude the step.
    let target = if emitter_id.is_none() {
        let shrink = (dist - 0.02) / dist;
        [
            ear[0] + delta[0] * shrink,
            ear[1] + delta[1] * shrink,
            ear[2] + delta[2] * shrink + 0.02,
        ]
    } else {
        source
    };
    let Ok(Some(touch)) = here.between(ear, target, What::Walls) else {
        return 0.0;
    };
    if touch.distance_m <= 0.005 || touch.distance_m >= dist - 0.01 {
        return 0.0;
    }
    if emitter_id.is_some_and(|id| touch.thing == id) {
        return 0.0;
    }
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_knobs_are_valid_and_round_trip() {
        for knob in Settings::knobs() {
            assert!(knob.check().is_empty(), "{knob:?}");
        }
        let mut settings = Settings::default();
        assert_eq!(settings.get("step_ms"), Some(10.0));
        assert_eq!(settings.get("cut_smooth_ms"), Some(20.0));
        assert_eq!(settings.get("step_strength_power"), Some(1.0));
        assert_eq!(settings.get("wall_step_ms"), Some(50.0));
        assert_eq!(settings.get("wall_gain_db"), Some(-10.0));
        assert_eq!(settings.get("wall_cutoff_hz"), Some(750.0));
        assert_eq!(settings.get("far_cutoff_hz"), Some(4500.0));
        assert_eq!(settings.get("max_voices"), Some(64.0));
        settings.set("cut_smooth_ms", 15.0).unwrap();
        settings.set("wall_step_ms", 100.0).unwrap();
        assert_eq!(settings.get("cut_smooth_ms"), Some(15.0));
        assert_eq!(settings.get("wall_step_ms"), Some(100.0));
        assert!(settings.set("cut_smooth_ms", 0.0).is_err());
        assert_eq!(
            settings.set("unknown", 1.0).unwrap_err().code,
            "sound.unknown_setting"
        );
        assert_eq!(settings.list().len(), Settings::knobs().len());
    }

    #[test]
    fn distance_and_equal_power_laws_behave_smoothly() {
        assert_eq!(distance_gain(0.0, 1.0, 20.0), 1.0);
        assert_eq!(distance_gain(1.0, 1.0, 20.0), 1.0);
        assert_eq!(distance_gain(20.0, 1.0, 20.0), 0.0);
        assert_eq!(distance_gain(50.0, 1.0, 20.0), 0.0);
        let mut prev = 1.0;
        for step in 1..200 {
            let d = 1.0 + step as f32 * 0.095;
            let g = distance_gain(d, 1.0, 20.0);
            assert!(g < prev && g > 0.0, "d={d} g={g} prev={prev}");
            prev = g;
        }
        for i in -100..=100 {
            let pan = i as f32 / 100.0;
            let [l, r] = equal_power(pan);
            assert!((l * l + r * r - 1.0).abs() < 1e-6, "pan={pan} [{l}, {r}]");
        }
        assert_eq!(equal_power(-1.0), [1.0, 0.0]);
        assert!((equal_power(1.0)[0]).abs() < 1e-6);
        assert!((equal_power(1.0)[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn wall_low_pass_attenuates_highs_far_more_than_lows() {
        let alpha = LowPass::alpha(750.0);
        let measure = |hz: f32| {
            let mut lp = LowPass::default();
            let mut energy = 0.0_f64;
            for i in 0..4800 {
                let x = (i as f32 * hz * TAU / RATE as f32).sin();
                let y = lp.push(x, alpha);
                if i >= 1200 {
                    energy += f64::from(y * y);
                }
            }
            (energy / 3600.0).sqrt()
        };
        let low = measure(200.0);
        let high = measure(4000.0);
        assert!(low > 0.55, "200 Hz should pass well: {low}");
        assert!(high < 0.06, "4000 Hz should be dull behind a wall: {high}");
    }
}
