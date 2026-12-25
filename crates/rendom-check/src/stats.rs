use crate::{CheckFinding, CheckResult, Verdict};
use rendom_image::{ColorSpace, Image, PixelBuffer};
use serde::{Deserialize, Serialize};

/// Thresholds defining black and burnt-out pixels when computing frame statistics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameStatsConfig {
    /// Display-sRGB luma at or below this value counts as black (default `4.0 / 255.0`).
    pub black_threshold: f64,
    /// Display-sRGB max channel at or above this value counts as burnt out (default `250.0 / 255.0`).
    pub burnt_out_threshold: f64,
}

impl Default for FrameStatsConfig {
    fn default() -> Self {
        Self {
            black_threshold: 4.0 / 255.0,
            burnt_out_threshold: 250.0 / 255.0,
        }
    }
}

/// Optional numeric limits enforced by [`check_frame_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameStatsLimits {
    pub min_mean_brightness: Option<f64>,
    pub max_mean_brightness: Option<f64>,
    pub max_black_share: Option<f64>,
    pub max_burnt_out_share: Option<f64>,
}

/// Plain per-frame exposure and contrast numbers in display-sRGB `[0.0, 1.0]` space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameStats {
    pub width: u32,
    pub height: u32,
    pub mean_brightness: f64,
    pub black_share: f64,
    pub burnt_out_share: f64,
    pub min_luma: f64,
    pub max_luma: f64,
    pub luma_stddev: f64,
    pub max_channel_stddev: f64,
    pub nan_count: usize,
    pub inf_count: usize,
}

/// Rec.709 display luma weights.
#[inline]
pub(crate) fn rgb_luma(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Computes plain exposure statistics for a colour [`Image`].
pub fn compute_frame_stats(image: &Image, config: FrameStatsConfig) -> Result<FrameStats, String> {
    let (nan_count, inf_count) = image.count_non_finite();

    // Zero-allocation fast path for 8-bit sRGB images (e.g. decoded PNG frames).
    // Uses exact `(u8 as f32 / 255.0) as f64` LUT values so results match `to_srgb_rgb_f32()` bit-for-bit.
    if image.color_space() == ColorSpace::Srgb
        && let PixelBuffer::U8(buf) = image.pixels()
        && image.format().channels() >= 3
    {
        let ch = image.format().channels();
        let n = buf.len() / ch;
        if n == 0 {
            return Err("image has zero pixels".to_string());
        }

        let lut: [f64; 256] = std::array::from_fn(|v| (v as f32 / 255.0) as f64);
        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let mut sum_c = [0.0f64; 3];
        let mut sum_c2 = [0.0f64; 3];
        let mut min_luma = f64::INFINITY;
        let mut max_luma = f64::NEG_INFINITY;
        let mut black_count = 0usize;
        let mut burnt_count = 0usize;

        for px in buf.chunks_exact(ch) {
            let r = lut[px[0] as usize];
            let g = lut[px[1] as usize];
            let b = lut[px[2] as usize];
            let y = rgb_luma(r, g, b);
            sum_y += y;
            sum_y2 += y * y;
            if y < min_luma {
                min_luma = y;
            }
            if y > max_luma {
                max_luma = y;
            }
            sum_c[0] += r;
            sum_c2[0] += r * r;
            sum_c[1] += g;
            sum_c2[1] += g * g;
            sum_c[2] += b;
            sum_c2[2] += b * b;

            if y <= config.black_threshold {
                black_count += 1;
            }
            if r.max(g).max(b) >= config.burnt_out_threshold {
                burnt_count += 1;
            }
        }

        let denom = n as f64;
        let mean_y = sum_y / denom;
        let var_y = (sum_y2 / denom - mean_y * mean_y).max(0.0);
        let luma_stddev = var_y.sqrt();

        let mut max_channel_stddev = 0.0f64;
        for c in 0..3 {
            let mean_c = sum_c[c] / denom;
            let var_c = (sum_c2[c] / denom - mean_c * mean_c).max(0.0);
            max_channel_stddev = max_channel_stddev.max(var_c.sqrt());
        }

        return Ok(FrameStats {
            width: image.width(),
            height: image.height(),
            mean_brightness: mean_y,
            black_share: black_count as f64 / denom,
            burnt_out_share: burnt_count as f64 / denom,
            min_luma,
            max_luma,
            luma_stddev,
            max_channel_stddev,
            nan_count,
            inf_count,
        });
    }

    let rgb = image.to_srgb_rgb_f32().map_err(|e| e.to_string())?;
    let n = rgb.len();
    if n == 0 {
        return Err("image has zero pixels".to_string());
    }

    let mut sum_y = 0.0f64;
    let mut sum_y2 = 0.0f64;
    let mut sum_c = [0.0f64; 3];
    let mut sum_c2 = [0.0f64; 3];
    let mut min_luma = f64::INFINITY;
    let mut max_luma = f64::NEG_INFINITY;
    let mut black_count = 0usize;
    let mut burnt_count = 0usize;
    let mut finite_pixels = 0usize;

    for &[r32, g32, b32] in &rgb {
        let r = r32 as f64;
        let g = g32 as f64;
        let b = b32 as f64;
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            continue;
        }
        finite_pixels += 1;
        let y = rgb_luma(r, g, b);
        sum_y += y;
        sum_y2 += y * y;
        if y < min_luma {
            min_luma = y;
        }
        if y > max_luma {
            max_luma = y;
        }

        let vals = [r, g, b];
        for c in 0..3 {
            sum_c[c] += vals[c];
            sum_c2[c] += vals[c] * vals[c];
        }

        if y <= config.black_threshold {
            black_count += 1;
        }
        if r.max(g).max(b) >= config.burnt_out_threshold {
            burnt_count += 1;
        }
    }

    let denom = finite_pixels.max(1) as f64;
    let mean_y = sum_y / denom;
    let var_y = (sum_y2 / denom - mean_y * mean_y).max(0.0);
    let luma_stddev = var_y.sqrt();

    let mut max_channel_stddev = 0.0f64;
    for c in 0..3 {
        let mean_c = sum_c[c] / denom;
        let var_c = (sum_c2[c] / denom - mean_c * mean_c).max(0.0);
        max_channel_stddev = max_channel_stddev.max(var_c.sqrt());
    }

    if finite_pixels == 0 {
        min_luma = 0.0;
        max_luma = 0.0;
    }

    Ok(FrameStats {
        width: image.width(),
        height: image.height(),
        mean_brightness: mean_y,
        black_share: black_count as f64 / n as f64,
        burnt_out_share: burnt_count as f64 / n as f64,
        min_luma,
        max_luma,
        luma_stddev,
        max_channel_stddev,
        nan_count,
        inf_count,
    })
}

/// Evaluates [`FrameStats`] against optional exposure limits and returns a JSON-serializable verdict.
pub fn check_frame_stats(
    image: &Image,
    config: FrameStatsConfig,
    limits: FrameStatsLimits,
) -> CheckResult<FrameStats> {
    let stats = match compute_frame_stats(image, config) {
        Ok(s) => s,
        Err(reason) => {
            return CheckResult {
                check: "frame_stats".to_string(),
                verdict: Verdict::Fail,
                metrics: FrameStats {
                    width: image.width(),
                    height: image.height(),
                    mean_brightness: 0.0,
                    black_share: 0.0,
                    burnt_out_share: 0.0,
                    min_luma: 0.0,
                    max_luma: 0.0,
                    luma_stddev: 0.0,
                    max_channel_stddev: 0.0,
                    nan_count: 0,
                    inf_count: 0,
                },
                findings: vec![CheckFinding {
                    check: "frame_stats".to_string(),
                    code: "check.stats_unsupported_image".to_string(),
                    frame_index: None,
                    tick: None,
                    message: format!("cannot compute frame stats: {reason}"),
                    next_step: "Pass a colour RGB/RGBA image to check_frame_stats.".to_string(),
                    measured: None,
                    limit: None,
                }],
            };
        }
    };

    let mut findings = Vec::new();
    if stats.nan_count > 0 || stats.inf_count > 0 {
        findings.push(CheckFinding {
            check: "frame_stats".to_string(),
            code: "check.frame_nan_or_inf".to_string(),
            frame_index: None,
            tick: None,
            message: format!(
                "frame contains non-finite values: {} NaN, {} Inf",
                stats.nan_count, stats.inf_count
            ),
            next_step: "Inspect shader/raymarch math for division by zero or invalid sqrt/pow and re-render.".to_string(),
            measured: Some((stats.nan_count + stats.inf_count) as f64),
            limit: Some(0.0),
        });
    }
    if let Some(min_b) = limits.min_mean_brightness {
        if !(stats.mean_brightness >= min_b) {
            findings.push(CheckFinding {
                check: "frame_stats".to_string(),
                code: "check.stats_too_dark".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "mean brightness {:.5} is below minimum {:.5}",
                    stats.mean_brightness, min_b
                ),
                next_step: "Inspect lighting/exposure for the shot and re-render.".to_string(),
                measured: Some(stats.mean_brightness),
                limit: Some(min_b),
            });
        }
    }
    if let Some(max_b) = limits.max_mean_brightness {
        if !(stats.mean_brightness <= max_b) {
            findings.push(CheckFinding {
                check: "frame_stats".to_string(),
                code: "check.stats_too_bright".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "mean brightness {:.5} exceeds maximum {:.5}",
                    stats.mean_brightness, max_b
                ),
                next_step: "Reduce exposure or light intensity and re-render.".to_string(),
                measured: Some(stats.mean_brightness),
                limit: Some(max_b),
            });
        }
    }
    if let Some(max_black) = limits.max_black_share {
        if !(stats.black_share <= max_black) {
            findings.push(CheckFinding {
                check: "frame_stats".to_string(),
                code: "check.stats_excess_black".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "black pixel share {:.5} exceeds limit {:.5}",
                    stats.black_share, max_black
                ),
                next_step: "Check camera framing, light occlusion, and exposure.".to_string(),
                measured: Some(stats.black_share),
                limit: Some(max_black),
            });
        }
    }
    if let Some(max_burnt) = limits.max_burnt_out_share {
        if !(stats.burnt_out_share <= max_burnt) {
            findings.push(CheckFinding {
                check: "frame_stats".to_string(),
                code: "check.stats_burnt_out".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "burnt-out pixel share {:.5} exceeds limit {:.5}",
                    stats.burnt_out_share, max_burnt
                ),
                next_step:
                    "Lower highlight intensity or adjust tone curve so highlights do not clip."
                        .to_string(),
                measured: Some(stats.burnt_out_share),
                limit: Some(max_burnt),
            });
        }
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "frame_stats".to_string(),
        verdict,
        metrics: stats,
        findings,
    }
}
