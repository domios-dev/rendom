//! Pure place-to-ear acoustic laws, per-voice low-pass filter, file picker, and
//! in-scene/film share tracks.

use crate::settings::{RATE, Settings};
use rendom_core::math::{Vec3, dot, sub};
use rendom_core::{Camera, Name};
use std::f32::consts::{FRAC_PI_4, PI, TAU};

/// Where a placed cue emits its sound from.
#[derive(Clone, Debug, PartialEq)]
pub enum SourcePlace {
    /// Follows a named scene object over time.
    Object(Name),
    /// Fixed world position in metres (for example where a foot struck the ground).
    Point(Vec3),
}

/// Share of a placed sound heard in the scene (1) versus directly on the film (0).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InScene {
    pub keys: Vec<(i64, f32)>,
    pub steps: bool,
}

impl InScene {
    pub fn constant(value: f32) -> Self {
        let v = value.clamp(0.0, 1.0);
        if v == 1.0 {
            Self::default()
        } else {
            Self {
                keys: vec![(0, v)],
                steps: true,
            }
        }
    }

    pub fn is_always_in_scene(&self) -> bool {
        self.keys.is_empty() || self.keys.iter().all(|&(_, v)| v >= 1.0)
    }

    /// Evaluate the share in `[0, 1]` at `tick`. Stepped hold keys crossfade over
    /// `cut_smooth` starting from the actual value reached at the key tick, so
    /// even keys closer together than `cut_smooth` never jump.
    pub fn at(&self, tick: i64, cut_smooth: i64) -> f32 {
        if self.keys.is_empty() {
            return 1.0;
        }
        let next = self.keys.partition_point(|&(time, _)| time <= tick);
        match (next.checked_sub(1), self.keys.get(next)) {
            (None, Some(&(_, value))) => value.clamp(0.0, 1.0),
            (Some(i), Some(&(end, to))) if !self.steps => {
                let (start, from) = self.keys[i];
                let share = ((tick as i128 - start as i128) as f64
                    / (end as i128 - start as i128) as f64) as f32;
                (from + (to - from) * share).clamp(0.0, 1.0)
            }
            (Some(i), _) if self.steps => eval_step_at(&self.keys, i, tick, cut_smooth.max(1)),
            (Some(i), _) => self.keys[i].1.clamp(0.0, 1.0),
            _ => 1.0,
        }
    }
}

fn eval_step_at(keys: &[(i64, f32)], index: usize, tick: i64, cut_smooth: i64) -> f32 {
    let (start, cur) = keys[index];
    let cur = cur.clamp(0.0, 1.0);
    if index == 0 || tick >= start.saturating_add(cut_smooth) {
        return cur;
    }
    let prev = eval_step_at(keys, index - 1, start, cut_smooth);
    let u = (tick - start).max(0) as f32 / cut_smooth as f32;
    (prev + (cur - prev) * smooth_step(u)).clamp(0.0, 1.0)
}

/// Spatial placement parameters of one cue occurrence.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub source: SourcePlace,
    /// Full-volume listening radius in metres.
    pub near: f32,
    /// Distance in metres where the sound reaches silence.
    pub far: f32,
    /// Share heard in the scene (1) versus directly on the film (0).
    pub in_scene: InScene,
}

impl Placement {
    pub fn object(name: Name, near: f32, far: f32) -> Self {
        Self {
            source: SourcePlace::Object(name),
            near,
            far,
            in_scene: InScene::default(),
        }
    }

    pub fn point(at: Vec3, near: f32, far: f32) -> Self {
        Self {
            source: SourcePlace::Point(at),
            near,
            far,
            in_scene: InScene::default(),
        }
    }

    pub fn with_in_scene(mut self, in_scene: InScene) -> Self {
        self.in_scene = in_scene;
        self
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
    pub(crate) fn push_fast(&mut self, x: f32, alpha: f32) -> f32 {
        let y1 = self.y1 + alpha * (x - self.y1);
        let y2 = self.y2 + alpha * (y1 - self.y2);
        self.y1 = y1;
        self.y2 = y2;
        y2
    }

    #[inline]
    pub(crate) fn flush(&mut self) {
        if self.y1.abs() < 1.0e-20 {
            self.y1 = 0.0;
        }
        if self.y2.abs() < 1.0e-20 {
            self.y2 = 0.0;
        }
    }

    #[inline]
    pub(crate) fn track(&mut self, x: f32) {
        self.y1 = x;
        self.y2 = x;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_power_and_distance_laws_behave_smoothly() {
        for i in -10..=10 {
            let pan = i as f32 / 10.0;
            let [l, r] = equal_power(pan);
            assert!((l * l + r * r - 1.0).abs() < 1.0e-5, "pan={pan}");
        }
        assert_eq!(distance_gain(0.5, 1.0, 20.0), 1.0);
        assert_eq!(distance_gain(1.0, 1.0, 20.0), 1.0);
        assert_eq!(distance_gain(20.0, 1.0, 20.0), 0.0);
        assert_eq!(distance_gain(25.0, 1.0, 20.0), 0.0);
        assert!(distance_gain(2.0, 1.0, 20.0) > distance_gain(6.0, 1.0, 20.0));
    }

    #[test]
    fn file_picker_is_deterministic_and_never_repeats_consecutively() {
        let mut a = FilePicker::new(42, 7, 3);
        let mut b = FilePicker::new(42, 7, 3);
        let mut last = None;
        for _ in 0..64 {
            let pick = a.next_index();
            assert_eq!(pick, b.next_index());
            assert_ne!(Some(pick), last);
            last = Some(pick);
        }
    }

    #[test]
    fn in_scene_steps_closer_than_cut_smooth_turn_around_without_jumping() {
        let track = InScene {
            keys: vec![(0, 1.0), (20_000, 0.0), (20_240, 1.0)],
            steps: true,
        };
        let mut prev = track.at(19_990, 960);
        let mut max_step = 0.0_f32;
        for tick in 19_991..21_500 {
            let cur = track.at(tick, 960);
            max_step = max_step.max((cur - prev).abs());
            prev = cur;
        }
        assert!(max_step < 0.005, "close steps jumped by {max_step}");
    }
}
