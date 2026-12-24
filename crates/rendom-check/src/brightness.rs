use crate::{CheckFinding, CheckResult, FrameStatsConfig, Verdict, compute_frame_stats};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

/// One frame's average brightness at its exact RENDOM tick (`48_000` ticks/second).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessSample {
    pub frame_index: u32,
    pub tick: i64,
    pub mean_brightness: f64,
}

/// Configuration for [`check_brightness_jumps`].
///
/// By default (`adaptive = true`), each step `|b[i] - b[i-1]|` is judged against the local
/// median step of the surrounding non-strike transitions multiplied by `relative_multiplier`,
/// clamped below by `min_step_floor` so dark films are judged at their own scale rather than
/// by a fixed bright-film threshold. When fewer than `min_window_samples` surrounding steps
/// exist (e.g. a 2-frame sequence), `fallback_max_step_delta` is used.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessJumpConfig {
    /// If `true` (default), adapt the per-step limit to the local typical step of surrounding frames.
    pub adaptive: bool,
    /// Small absolute floor for the adaptive limit (default `0.010`, ~2.55/255).
    pub min_step_floor: f64,
    /// Multiplier on the local median surrounding step (default `8.0`).
    pub relative_multiplier: f64,
    /// Half-width (in transitions) of the rolling window around each transition (default `12`).
    pub rolling_window_radius: usize,
    /// Minimum surrounding non-strike transitions required before using the adaptive limit (default `3`).
    pub min_window_samples: usize,
    /// Fallback fixed limit used when `adaptive == false` or on very short sequences (default `0.08`).
    pub fallback_max_step_delta: f64,
}

impl Default for BrightnessJumpConfig {
    fn default() -> Self {
        Self {
            adaptive: true,
            min_step_floor: 0.010,
            relative_multiplier: 8.0,
            rolling_window_radius: 12,
            min_window_samples: 3,
            fallback_max_step_delta: 0.08,
        }
    }
}

impl BrightnessJumpConfig {
    /// Builds an adaptive configuration with a custom fallback limit for short sequences.
    pub fn for_frame_rate(fallback_max_step_delta: f64, _frame_rate: (u32, u32)) -> Self {
        Self {
            fallback_max_step_delta,
            ..Self::default()
        }
    }

    /// Builds a fixed-threshold (non-adaptive) configuration.
    pub fn fixed(max_step_delta: f64) -> Self {
        Self {
            adaptive: false,
            fallback_max_step_delta: max_step_delta,
            ..Self::default()
        }
    }
}

/// One detected brightness transition exceeding its limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessJumpRecord {
    pub from_frame: u32,
    pub to_frame: u32,
    pub from_tick: i64,
    pub to_tick: i64,
    pub delta: f64,
    pub limit: f64,
    pub local_typical_step: Option<f64>,
    pub suppressed_by_tick: Option<i64>,
}

/// Metrics returned by [`check_brightness_jumps`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrightnessJumpMetrics {
    pub frames_checked: usize,
    pub max_unallowed_delta: f64,
    pub reported_jumps: Vec<BrightnessJumpRecord>,
    pub suppressed_jumps: Vec<BrightnessJumpRecord>,
}

/// Checks consecutive brightness samples for sudden jumps, ignoring transitions into listed
/// strike/cut `allowed_event_ticks` (plain `i64` ticks, 48,000 per second).
///
/// Strike rule: an event tick `ev` belongs strictly to the **first frame at or after `ev`**,
/// allowing only the jump **into** that frame (`prev.tick < ev && ev <= curr.tick`).
/// A jump right after that frame is never suppressed, so post-strike flickers are still caught.
pub fn check_brightness_jumps(
    samples: &[BrightnessSample],
    allowed_event_ticks: &[i64],
    config: BrightnessJumpConfig,
) -> CheckResult<BrightnessJumpMetrics> {
    if samples.len() < 2 {
        return CheckResult {
            check: "brightness_jump".to_string(),
            verdict: Verdict::Pass,
            metrics: BrightnessJumpMetrics {
                frames_checked: samples.len(),
                max_unallowed_delta: 0.0,
                reported_jumps: Vec::new(),
                suppressed_jumps: Vec::new(),
            },
            findings: Vec::new(),
        };
    }

    let trans_count = samples.len() - 1;
    let mut deltas = Vec::with_capacity(trans_count);
    let mut matched_events: Vec<Option<i64>> = Vec::with_capacity(trans_count);

    for k in 0..trans_count {
        let prev = samples[k];
        let curr = samples[k + 1];
        deltas.push((curr.mean_brightness - prev.mean_brightness).abs());
        // An event belongs strictly to the first frame at or after its tick:
        // allow the jump ONLY into `curr` (i.e. `prev.tick < ev && ev <= curr.tick`).
        let matched = allowed_event_ticks
            .iter()
            .copied()
            .find(|&ev| prev.tick < ev && ev <= curr.tick);
        matched_events.push(matched);
    }

    let mut reported_jumps = Vec::new();
    let mut suppressed_jumps = Vec::new();
    let mut findings = Vec::new();
    let mut max_unallowed_delta = 0.0f64;

    for k in 0..trans_count {
        let prev = samples[k];
        let curr = samples[k + 1];
        let delta = deltas[k];
        let matched = matched_events[k];

        let (limit, local_typical) = if config.adaptive {
            let lo = k.saturating_sub(config.rolling_window_radius);
            let hi = (k + config.rolling_window_radius + 1).min(trans_count);
            let mut neigh: Vec<f64> = Vec::with_capacity(hi - lo);
            for j in lo..hi {
                if j == k || matched_events[j].is_some() {
                    continue;
                }
                neigh.push(deltas[j]);
            }
            if neigh.len() >= config.min_window_samples {
                let med = median_in_place(&mut neigh);
                let lim = config
                    .min_step_floor
                    .max(med * config.relative_multiplier);
                (lim, Some(med))
            } else {
                (config.fallback_max_step_delta, None)
            }
        } else {
            (config.fallback_max_step_delta, None)
        };

        if matched.is_none() && delta > max_unallowed_delta {
            max_unallowed_delta = delta;
        }

        if delta > limit {
            let record = BrightnessJumpRecord {
                from_frame: prev.frame_index,
                to_frame: curr.frame_index,
                from_tick: prev.tick,
                to_tick: curr.tick,
                delta,
                limit,
                local_typical_step: local_typical,
                suppressed_by_tick: matched,
            };
            if matched.is_some() {
                suppressed_jumps.push(record);
            } else {
                let baseline_note = match local_typical {
                    Some(med) => format!(" (local typical step {med:.5}, adaptive limit {limit:.5})"),
                    None => format!(" (limit {limit:.5})"),
                };
                findings.push(CheckFinding {
                    check: "brightness_jump".to_string(),
                    code: "check.brightness_jump".to_string(),
                    frame_index: Some(curr.frame_index),
                    tick: Some(curr.tick),
                    message: format!(
                        "brightness jumped by {:.5} from frame {} (tick {}) to frame {} (tick {}){baseline_note}",
                        delta, prev.frame_index, prev.tick, curr.frame_index, curr.tick
                    ),
                    next_step: "Inspect lighting/exposure continuity or add an intentional strike/cut tick to allowed_event_ticks.".to_string(),
                    measured: Some(delta),
                    limit: Some(limit),
                });
                reported_jumps.push(record);
            }
        }
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "brightness_jump".to_string(),
        verdict,
        metrics: BrightnessJumpMetrics {
            frames_checked: samples.len(),
            max_unallowed_delta,
            reported_jumps,
            suppressed_jumps,
        },
        findings,
    }
}

/// Convenience helper computing mean brightness for each `(frame_index, tick, &Image)` and running [`check_brightness_jumps`].
pub fn check_images_brightness_jumps(
    frames: &[(u32, i64, &Image)],
    allowed_event_ticks: &[i64],
    config: BrightnessJumpConfig,
) -> Result<CheckResult<BrightnessJumpMetrics>, String> {
    let mut samples = Vec::with_capacity(frames.len());
    for &(frame_index, tick, img) in frames {
        let stats = compute_frame_stats(img, FrameStatsConfig::default())?;
        samples.push(BrightnessSample {
            frame_index,
            tick,
            mean_brightness: stats.mean_brightness,
        });
    }
    Ok(check_brightness_jumps(&samples, allowed_event_ticks, config))
}

fn median_in_place(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 0 {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    } else {
        values[n / 2]
    }
}
