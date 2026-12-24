use crate::{CheckFinding, CheckResult, FrameStatsConfig, Verdict, compute_frame_stats};
use rendom_image::{Image, TICKS_PER_SECOND};
use serde::{Deserialize, Serialize};

/// One frame's average brightness at its exact RENDOM tick (`48_000` ticks/second).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessSample {
    pub frame_index: u32,
    pub tick: i64,
    pub mean_brightness: f64,
}

/// Configuration for [`check_brightness_jumps`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessJumpConfig {
    /// Maximum permitted absolute brightness step `|b[i] - b[i-1]|` between consecutive frames
    /// in `[0.0, 1.0]` scale (default `0.08`).
    pub max_step_delta: f64,
    /// Tolerance in whole ticks around each listed strike/cut tick (default `1_000` ticks = half a frame at 24 fps).
    pub event_tolerance_ticks: i64,
}

impl Default for BrightnessJumpConfig {
    fn default() -> Self {
        Self {
            max_step_delta: 0.08,
            event_tolerance_ticks: 1_000,
        }
    }
}

impl BrightnessJumpConfig {
    /// Builds a config whose event tolerance is half of one frame period for `frame_rate = (num, den)`.
    pub fn for_frame_rate(max_step_delta: f64, frame_rate: (u32, u32)) -> Self {
        let tol = if frame_rate.0 > 0 && frame_rate.1 > 0 {
            let ticks_per_frame =
                ((TICKS_PER_SECOND as i128 * frame_rate.1 as i128) / frame_rate.0 as i128) as i64;
            (ticks_per_frame / 2).max(1)
        } else {
            1_000
        };
        Self {
            max_step_delta,
            event_tolerance_ticks: tol,
        }
    }
}

/// One detected brightness transition exceeding `max_step_delta`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrightnessJumpRecord {
    pub from_frame: u32,
    pub to_frame: u32,
    pub from_tick: i64,
    pub to_tick: i64,
    pub delta: f64,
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

/// Checks consecutive brightness samples for sudden jumps, ignoring transitions at listed
/// strike/cut `allowed_event_ticks` (plain `i64` ticks, 48,000 per second).
pub fn check_brightness_jumps(
    samples: &[BrightnessSample],
    allowed_event_ticks: &[i64],
    config: BrightnessJumpConfig,
) -> CheckResult<BrightnessJumpMetrics> {
    let mut reported_jumps = Vec::new();
    let mut suppressed_jumps = Vec::new();
    let mut findings = Vec::new();
    let mut max_unallowed_delta = 0.0f64;

    let find_matching_event = |from_tick: i64, to_tick: i64| -> Option<i64> {
        allowed_event_ticks.iter().copied().find(|&ev| {
            (ev - to_tick).abs() <= config.event_tolerance_ticks
                || (ev - from_tick).abs() <= config.event_tolerance_ticks
        })
    };

    for pair in samples.windows(2) {
        let prev = pair[0];
        let curr = pair[1];
        let delta = (curr.mean_brightness - prev.mean_brightness).abs();
        let matched = find_matching_event(prev.tick, curr.tick);

        if matched.is_none() && delta > max_unallowed_delta {
            max_unallowed_delta = delta;
        }

        if delta > config.max_step_delta {
            let record = BrightnessJumpRecord {
                from_frame: prev.frame_index,
                to_frame: curr.frame_index,
                from_tick: prev.tick,
                to_tick: curr.tick,
                delta,
                suppressed_by_tick: matched,
            };
            if matched.is_some() {
                suppressed_jumps.push(record);
            } else {
                findings.push(CheckFinding {
                    check: "brightness_jump".to_string(),
                    code: "check.brightness_jump".to_string(),
                    frame_index: Some(curr.frame_index),
                    tick: Some(curr.tick),
                    message: format!(
                        "brightness jumped by {:.5} from frame {} (tick {}) to frame {} (tick {}), limit {:.5}",
                        delta, prev.frame_index, prev.tick, curr.frame_index, curr.tick, config.max_step_delta
                    ),
                    next_step: "Inspect lighting/exposure continuity or add an intentional strike/cut tick to allowed_event_ticks.".to_string(),
                    measured: Some(delta),
                    limit: Some(config.max_step_delta),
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
