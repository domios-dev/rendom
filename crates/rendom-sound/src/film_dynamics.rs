use super::{RATE, amplitude};
use crate::Sample;
use std::collections::VecDeque;
use std::sync::LazyLock;

pub(super) const DUCK_AHEAD: usize = RATE * 3 / 10;
const ATTACK: usize = RATE * 5 / 1000;
const RADIUS: usize = 6;
const TAPS: usize = RADIUS * 2 + 1;
// Raw support of reconstruction, the minimum window and its smoothing window.
pub(super) const LIMIT_AHEAD: usize = ATTACK - 1 + 2 * RADIUS;
pub(super) const HISTORY: usize = LIMIT_AHEAD;
const UNITY: u32 = 1 << 24;
const CEILING: f32 = 0.891_250_8;

/// 4x windowed-sinc reconstruction, retaining the original phase unchanged.
static PHASES: LazyLock<[[f64; TAPS]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|phase| {
        let delay = (phase + 1) as f64 / 4.0;
        let mut kernel: [f64; TAPS] = std::array::from_fn(|tap| {
            let time = tap as f64 - RADIUS as f64 - delay;
            if time.abs() > RADIUS as f64 {
                return 0.0;
            }
            let angle = std::f64::consts::PI * time;
            angle.sin() / angle * (0.5 + 0.5 * (angle / RADIUS as f64).cos())
        });
        let sum: f64 = kernel.iter().sum();
        for coefficient in &mut kernel {
            *coefficient /= sum;
        }
        kernel
    })
});

fn reconstructed(window: &[Sample]) -> f64 {
    let mut level = f64::from(peak(window[RADIUS]));
    if window.iter().all(|&sample| sample == [0.0; 2]) {
        return 0.0;
    }
    for phase in PHASES.iter() {
        let mut sample = [0.0_f64; 2];
        for (frame, &coefficient) in window.iter().zip(phase) {
            sample[0] += f64::from(frame[0]) * coefficient;
            sample[1] += f64::from(frame[1]) * coefficient;
        }
        level = level.max(sample[0].abs()).max(sample[1].abs());
    }
    level
}

static SLOPE_BOUND: LazyLock<f64> = LazyLock::new(|| {
    PHASES
        .iter()
        .map(|phase| {
            phase
                .iter()
                .enumerate()
                .map(|(i, h)| h.abs() * i.abs_diff(RADIUS) as f64)
                .sum()
        })
        .fold(0.0_f64, f64::max)
        / ATTACK as f64
});

/// Required gains from the reconstructed four-times peak. Near the ceiling,
/// allow for the change in gain across the reconstruction taps: a moving
/// average can change by at most 1/ATTACK per sample.
fn target(window: &[Sample]) -> u32 {
    let level = reconstructed(window);
    let absolute = window.iter().copied().map(peak).fold(0.0_f32, f32::max);
    let margin = f64::from(absolute) * *SLOPE_BOUND;
    if level + margin <= f64::from(CEILING) {
        UNITY
    } else {
        (f64::from(UNITY) * ((f64::from(CEILING) - margin) / level).clamp(0.0, 1.0)) as u32
    }
}

/// Sliding minimum followed by a same-attack-length average. The minimum
/// also covers the reconstruction radius on both sides, so all samples in
/// a reconstructed point respect that point's gain requirement.
pub(super) fn envelope(raw: &[Sample], count: usize) -> Vec<f32> {
    let width = ATTACK + 2 * RADIUS;
    let mut minimum = VecDeque::<(usize, u32)>::new();
    let mut average = [0; ATTACK];
    let mut sum = 0_u64;
    let mut output = Vec::with_capacity(count);
    for (i, window) in raw.windows(TAPS).enumerate() {
        let gain = target(window);
        while minimum.back().is_some_and(|&(_, old)| old >= gain) {
            minimum.pop_back();
        }
        if minimum.front().is_some_and(|&(j, _)| j + width <= i) {
            minimum.pop_front();
        }
        minimum.push_back((i, gain));
        if i + 1 >= width {
            let j = i + 1 - width;
            let slot = &mut average[j % ATTACK];
            sum -= u64::from(*slot);
            *slot = minimum[0].1;
            sum += u64::from(*slot);
            if j + 1 >= ATTACK {
                output.push((sum as f64 / (f64::from(UNITY) * ATTACK as f64)) as f32);
            }
        }
    }
    debug_assert_eq!(output.len(), count);
    output
}

pub(super) fn peak(sample: Sample) -> f32 {
    sample[0].abs().max(sample[1].abs())
}

/// Maxima of successive inclusive windows, amortized constant work per frame.
pub(super) struct Peaks {
    width: usize,
    index: usize,
    queue: VecDeque<(usize, f32)>,
}

impl Peaks {
    pub(super) fn new(width: usize) -> Self {
        Self {
            width,
            index: 0,
            queue: VecDeque::new(),
        }
    }

    pub(super) fn push(&mut self, value: f32) -> f32 {
        let index = self.index;
        self.index += 1;
        if self
            .queue
            .front()
            .is_some_and(|&(old, _)| old + self.width <= index)
        {
            self.queue.pop_front();
        }
        while self.queue.back().is_some_and(|&(_, old)| old <= value) {
            self.queue.pop_back();
        }
        self.queue.push_back((index, value));
        self.queue[0].1
    }
}

pub(super) fn duck(level: f32, floor: f32, gain: &mut f32) -> f32 {
    // Smooth the response from -54 dBFS to -36 dBFS. Preview lets the attack
    // finish before the voice reaches the listener.
    let share = ((level - 0.002) / 0.014).clamp(0.0, 1.0);
    let target = 1.0 - share * (1.0 - floor);
    let attack = 1.0 / (RATE as f32 * 0.08);
    let release = 1.0 / (RATE as f32 * 0.25);
    *gain = target.clamp(*gain - attack, *gain + release);
    *gain
}

pub(super) fn limit(target: f32, gain: &mut f32) -> f32 {
    let release = 1.0 / (RATE as f32 * 0.05);
    *gain = target.min(*gain + release);
    *gain
}

pub(super) fn causal_target(sample: Sample) -> f32 {
    (CEILING / peak(sample)).min(1.0)
}

#[derive(Clone, Copy, Debug, Default)]
struct Biquad {
    x: [f64; 2],
    y: [f64; 2],
}

impl Biquad {
    fn next(&mut self, x: f64, b: [f64; 3], a: [f64; 2]) -> f64 {
        let y =
            b[0] * x + b[1] * self.x[0] + b[2] * self.x[1] - a[0] * self.y[0] - a[1] * self.y[1];
        let y = if y.is_subnormal() { 0.0 } else { y };
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// Integrated K-weighted loudness and reconstructed four-times true peak.
#[derive(Clone, Copy, Debug)]
pub struct Loudness {
    pub whole: f64,
    pub true_peak: f64,
    pub limited: bool,
}

#[derive(Default)]
pub(super) struct Meter {
    shelf: [Biquad; 2],
    high_pass: [Biquad; 2],
    partial: f64,
    quarters: [f64; 4],
    frames: usize,
    energies: Vec<f64>,
    history: VecDeque<Sample>,
    peak: f64,
    zeros: usize,
}

impl Meter {
    pub(super) fn push(&mut self, sample: Sample) {
        self.zeros = if sample == [0.0; 2] {
            self.zeros.saturating_add(1)
        } else {
            0
        };
        if self.zeros > TAPS
            && self
                .shelf
                .iter()
                .chain(&self.high_pass)
                .all(|filter| filter.y == [0.0; 2] && filter.x == [0.0; 2])
        {
            self.advance();
            return;
        }
        for (c, value) in sample.into_iter().enumerate() {
            let weighted = self.shelf[c].next(
                f64::from(value),
                [1.53512485958697, -2.69169618940638, 1.19839281085285],
                [-1.69065929318241, 0.73248077421585],
            );
            let filtered = self.high_pass[c].next(
                weighted,
                [1.0, -2.0, 1.0],
                [-1.99004745483398, 0.99007225036621],
            );
            self.partial += filtered * filtered;
        }
        self.advance();
        self.push_peak(sample);
    }

    fn advance(&mut self) {
        self.frames += 1;
        let hop = RATE / 10;
        if self.frames % hop == 0 {
            self.quarters.rotate_left(1);
            self.quarters[3] = std::mem::take(&mut self.partial);
            if self.frames >= 4 * hop {
                self.energies
                    .push(self.quarters.iter().sum::<f64>() / (4 * hop) as f64);
            }
        }
    }

    fn push_peak(&mut self, sample: Sample) {
        self.peak = self.peak.max(f64::from(peak(sample)));
        if self.history.is_empty() {
            self.history.extend([[0.0; 2]; RADIUS]);
        }
        self.history.push_back(sample);
        if self.history.len() < TAPS {
            return;
        }
        let window: [Sample; TAPS] = std::array::from_fn(|i| self.history[i]);
        self.peak = self.peak.max(reconstructed(&window));
        self.history.pop_front();
    }

    pub(super) fn finish(mut self, limited: bool) -> Loudness {
        for _ in 0..RADIUS {
            self.push_peak([0.0; 2]);
        }
        let absolute = f64::from(amplitude((-70.0 + 0.691) as f32)).powi(2);
        let mean = |floor| {
            let (sum, count) = self
                .energies
                .iter()
                .copied()
                .filter(|&x| x >= floor)
                .fold((0.0, 0), |(sum, n), x| (sum + x, n + 1));
            if count == 0 {
                0.0
            } else {
                sum / f64::from(count)
            }
        };
        let relative = mean(absolute) / 10.0;
        Loudness {
            whole: -0.691 + 10.0 * mean(relative.max(absolute)).log10(),
            true_peak: 20.0 * self.peak.log10(),
            limited,
        }
    }
}
