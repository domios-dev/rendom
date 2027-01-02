use super::{RATE, amplitude};
use crate::Sample;
use std::collections::VecDeque;
use std::sync::LazyLock;

pub(super) const DUCK_AHEAD: usize = RATE * 3 / 10;
pub(super) const LIMIT_AHEAD: usize = RATE * 5 / 1000;
const RADIUS: usize = 6;
pub(super) const HISTORY: usize = RADIUS * 2;
const TAPS: usize = HISTORY + 1;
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

static INTERSAMPLE_BOUND: LazyLock<f32> = LazyLock::new(|| {
    PHASES
        .iter()
        .map(|kernel| kernel.iter().map(|x| x.abs()).sum::<f64>())
        .fold(1.0, f64::max) as f32
});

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

pub(super) fn limit(level: f32, gain: &mut f32) -> f32 {
    // Any samples contributing to the same reconstructed point are within
    // HISTORY frames of one another. The caller includes all of them in the
    // peak window. The kernel's L1 norm bounds their sum even as gain changes.
    let target = (CEILING / (level * *INTERSAMPLE_BOUND)).min(1.0);
    let release = 1.0 / (RATE as f32 * 0.05);
    *gain = target.min(*gain + release);
    *gain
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
}

impl Meter {
    pub(super) fn push(&mut self, sample: Sample) {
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
        self.push_peak(sample);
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
        for phase in PHASES.iter() {
            let mut upsampled = [0.0_f64; 2];
            for (sample, &weight) in self.history.iter().zip(phase) {
                for channel in 0..2 {
                    upsampled[channel] += f64::from(sample[channel]) * weight;
                }
            }
            self.peak = self.peak.max(upsampled[0].abs()).max(upsampled[1].abs());
        }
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
