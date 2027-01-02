//! Place-to-ear acoustics: distance attenuation, equal-power direction panning,
//! cut smoothing, and named placement settings.

use rendom_core::math::{Vec3, dot, sub};
use rendom_core::{Camera, Error, Failure, Knob, Name, Setting, Tick};
use rendom_scene::{Ease, Film, FrameState, Snapshot};
use std::f32::consts::{FRAC_PI_4, PI};

/// Sample rate shared with the film mixer.
const RATE: i64 = 48_000;
/// Substep size in samples for equal-power pan linearization (0.33 ms, divides 480, 960, 48_000).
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
];

/// Tunable acoustic placement settings, all backed by [`KNOBS`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub step_ms: f32,
    pub cut_smooth_ms: f32,
    pub step_strength_power: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            step_ms: 10.0,
            cut_smooth_ms: 20.0,
            step_strength_power: 1.0,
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
        ]
    }

    /// Read a setting back by name.
    pub fn get(&self, name: &str) -> Option<f32> {
        match name {
            "step_ms" => Some(self.step_ms),
            "cut_smooth_ms" => Some(self.cut_smooth_ms),
            "step_strength_power" => Some(self.step_strength_power),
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
}

impl ControlPoint {
    const SILENT: Self = Self {
        gain: 0.0,
        pan: 0.0,
    };

    fn lerp(self, other: Self, share: f32) -> Self {
        Self {
            gain: self.gain + (other.gain - self.gain) * share,
            pan: self.pan + (other.pan - self.pan) * share,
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
    Object(usize),
    Point(Vec3),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedPlace {
    pub source: ResolvedSource,
    pub near: f32,
    pub far: f32,
}

/// Scene snapshot and precomputed camera-cut segments for spatial evaluation.
#[derive(Clone)]
pub(crate) struct Stage {
    snapshot: Snapshot,
    segments: Vec<Segment>,
}

impl Stage {
    pub(crate) fn new(snapshot: Snapshot) -> Result<Self, String> {
        let film = snapshot.film();
        let strikes = &film.time.strikes;
        let mut segments = Vec::<Segment>::new();
        for shot in &film.scene.shots {
            let shot_from = shot
                .from
                .resolve(strikes)
                .map_err(|e| e.message)?
                .0;
            let shot_to = shot
                .to
                .resolve(strikes)
                .map_err(|e| e.message)?
                .0;
            if shot_to <= shot_from {
                continue;
            }
            let mut cuts = Vec::new();
            for pair in shot.camera.windows(2) {
                if pair[0].ease == Ease::Hold && pair[0].camera != pair[1].camera {
                    let at = pair[1].at.resolve(strikes).map_err(|e| e.message)?.0;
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
        Ok(Self { snapshot, segments })
    }

    pub(crate) fn identity(&self) -> rendom_scene::SceneId {
        self.snapshot.id()
    }

    pub(crate) fn resolve(&self, placement: &Placement) -> Result<ResolvedPlace, String> {
        let source = match &placement.source {
            SourcePlace::Object(name) => {
                let index = self
                    .snapshot
                    .film()
                    .scene
                    .objects
                    .iter()
                    .position(|object| object.name == *name)
                    .ok_or_else(|| format!("no object named \"{name}\" in the scene"))?;
                ResolvedSource::Object(index)
            }
            SourcePlace::Point(at) => ResolvedSource::Point(*at),
        };
        Ok(ResolvedPlace {
            source,
            near: placement.near,
            far: placement.far,
        })
    }

    /// Mix all placed clips active in `[from, from + count)` into `rows`,
    /// evaluating the scene at most once per 10 ms grid tick across all clips.
    pub(crate) fn mix_into<F>(
        &self,
        from: i64,
        count: usize,
        settings: Settings,
        clips: &[(usize, i64, i64, ResolvedPlace)],
        mut emit: F,
    ) where
        F: FnMut(usize, i64, [f32; 2]),
    {
        if count == 0 || clips.is_empty() {
            return;
        }
        let to = from.saturating_add(count as i64);
        let step = settings.step_ticks();
        let cut_smooth = settings.cut_smooth_ticks();
        let film = self.snapshot.film();
        let mut state: Option<FrameState> = None;

        let mut active = Vec::new();
        let mut pre_cut = Vec::new();
        let mut grid = Vec::new();

        for &seg in &self.segments {
            if seg.end <= from || seg.start >= to {
                continue;
            }
            let win_start = from.max(seg.start);
            let win_end = to.min(seg.end);
            active.clear();
            for &(clip_index, clip_from, clip_stop, place) in clips {
                if clip_from < win_end && clip_stop > win_start {
                    active.push((clip_index, clip_from, clip_stop, place));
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
                && active.iter().any(|&(_, clip_from, _, _)| clip_from < seg.start);

            pre_cut.clear();
            if need_pre_cut {
                if let Some(frame) = eval_state(film, &mut state, seg.start - 1) {
                    pre_cut.extend(active.iter().map(|&(_, _, _, place)| eval_point(frame, place)));
                } else {
                    pre_cut.resize(active.len(), ControlPoint::SILENT);
                }
            }

            let knot_total = seg.knot_count(step);
            let first_eval = (win_start - win_start.rem_euclid(SUBSTEP)).max(seg.start);
            let last_tick = win_end - 1;
            let last_eval = ((last_tick - last_tick.rem_euclid(SUBSTEP)) + SUBSTEP).min(seg.end - 1);
            let k_first = ((first_eval - seg.start) / step).min(knot_total - 1);
            let k_last = (((last_eval - seg.start) / step) + 1).min(knot_total - 1);
            let knot_len = (k_last - k_first + 1) as usize;
            let stride = active.len();
            grid.clear();
            grid.resize(knot_len * stride, ControlPoint::SILENT);
            for k in k_first..=k_last {
                let tick = seg.knot_tick(k, step);
                if let Some(frame) = eval_state(film, &mut state, tick) {
                    let row = (k - k_first) as usize * stride;
                    for (slot, &(_, _, _, place)) in active.iter().enumerate() {
                        grid[row + slot] = eval_point(frame, place);
                    }
                }
            }

            let ramp_end = seg.start + ramp;
            for (slot, &(clip_index, clip_from, clip_stop, _)) in active.iter().enumerate() {
                let clip_start = win_start.max(clip_from);
                let clip_end = win_end.min(clip_stop);
                let use_pre_cut = need_pre_cut && clip_from < seg.start;

                let sample_cp = |tick: i64| -> ControlPoint {
                    let tick = tick.clamp(seg.start, seg.end - 1);
                    let k = ((tick - seg.start) / step).clamp(k_first, k_last);
                    let t0 = seg.knot_tick(k, step);
                    let p0 = grid[(k - k_first) as usize * stride + slot];
                    let post = if k < k_last {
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
                    if use_pre_cut && tick < ramp_end {
                        let u = (tick - seg.start) as f32 / ramp as f32;
                        pre_cut[slot].lerp(post, smooth_step(u))
                    } else {
                        post
                    }
                };

                // Walk global SUBSTEP-aligned buckets, splitting at ramp_end if needed,
                // so every tick's gains are bit-identical regardless of block boundaries.
                let mut cursor = clip_start;
                while cursor < clip_end {
                    let base = cursor - cursor.rem_euclid(SUBSTEP);
                    let raw_start = base.max(seg.start);
                    let raw_end = (base + SUBSTEP).min(seg.end);
                    let (b_start, b_end) = if use_pre_cut && raw_start < ramp_end && ramp_end < raw_end
                    {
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
                    let cp0 = sample_cp(b_start);
                    let cp1 = sample_cp(eval_end);
                    if cp0.gain > 0.0 || cp1.gain > 0.0 {
                        let [l0, r0] = equal_power(cp0.pan).map(|g| g * cp0.gain);
                        let [l1, r1] = equal_power(cp1.pan).map(|g| g * cp1.gain);
                        let span = (eval_end - b_start) as f32;
                        if span > 0.0 {
                            for tick in sub_start..sub_end {
                                let frac = (tick - b_start) as f32 / span;
                                emit(
                                    clip_index,
                                    tick,
                                    [l0 + (l1 - l0) * frac, r0 + (r1 - r0) * frac],
                                );
                            }
                        } else {
                            for tick in sub_start..sub_end {
                                emit(clip_index, tick, [l0, r0]);
                            }
                        }
                    }
                    cursor = sub_end;
                }
            }
        }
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

fn eval_point(frame: &FrameState, place: ResolvedPlace) -> ControlPoint {
    let source = match place.source {
        ResolvedSource::Point(at) => Some(at),
        ResolvedSource::Object(index) => frame
            .objects
            .get(index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
            .map(|space| space.middle),
    };
    let Some(pos) = source else {
        return ControlPoint::SILENT;
    };
    let (distance, pan) = direction_pan(&frame.camera, pos);
    ControlPoint {
        gain: distance_gain(distance, place.near, place.far),
        pan,
    }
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
        settings.set("cut_smooth_ms", 15.0).unwrap();
        assert_eq!(settings.get("cut_smooth_ms"), Some(15.0));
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
}
