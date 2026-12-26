use crate::{CheckFinding, CheckResult, Verdict};
use rendom_image::{ColorSpace, Image, PixelBuffer, linear_to_srgb};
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

#[derive(Default)]
struct StatsAccum {
    sum_y: f64,
    sum_y2: f64,
    sum_c: [f64; 3],
    sum_c2: [f64; 3],
    min_luma: f64,
    max_luma: f64,
    black_count: usize,
    burnt_count: usize,
    finite_pixels: usize,
    nan_count: usize,
    inf_count: usize,
}

impl StatsAccum {
    fn new() -> Self {
        Self {
            min_luma: f64::INFINITY,
            max_luma: f64::NEG_INFINITY,
            ..Default::default()
        }
    }

    fn merge(&mut self, other: Self) {
        self.sum_y += other.sum_y;
        self.sum_y2 += other.sum_y2;
        for c in 0..3 {
            self.sum_c[c] += other.sum_c[c];
            self.sum_c2[c] += other.sum_c2[c];
        }
        self.min_luma = self.min_luma.min(other.min_luma);
        self.max_luma = self.max_luma.max(other.max_luma);
        self.black_count += other.black_count;
        self.burnt_count += other.burnt_count;
        self.finite_pixels += other.finite_pixels;
        self.nan_count += other.nan_count;
        self.inf_count += other.inf_count;
    }

    fn finish(self, width: u32, height: u32, total_pixels: usize) -> FrameStats {
        let denom = self.finite_pixels.max(1) as f64;
        let mean_y = self.sum_y / denom;
        let var_y = (self.sum_y2 / denom - mean_y * mean_y).max(0.0);
        let luma_stddev = var_y.sqrt();

        let mut max_channel_stddev = 0.0f64;
        for c in 0..3 {
            let mean_c = self.sum_c[c] / denom;
            let var_c = (self.sum_c2[c] / denom - mean_c * mean_c).max(0.0);
            max_channel_stddev = max_channel_stddev.max(var_c.sqrt());
        }

        let (min_luma, max_luma) = if self.finite_pixels == 0 {
            (0.0, 0.0)
        } else {
            (self.min_luma, self.max_luma)
        };

        FrameStats {
            width,
            height,
            mean_brightness: mean_y,
            black_share: self.black_count as f64 / total_pixels as f64,
            burnt_out_share: self.burnt_count as f64 / total_pixels as f64,
            min_luma,
            max_luma,
            luma_stddev,
            max_channel_stddev,
            nan_count: self.nan_count,
            inf_count: self.inf_count,
        }
    }
}

fn stats_threads(pixels: usize) -> usize {
    if pixels < 200_000 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
}

/// Computes plain exposure statistics for a colour [`Image`].
pub fn compute_frame_stats(
    image: &Image,
    config: FrameStatsConfig,
) -> Result<FrameStats, String> {
    // Zero-allocation parallel fast path for 16-bit sRGB images (e.g. decoded 16-bit final PNGs).
    if image.color_space() == ColorSpace::Srgb
        && let PixelBuffer::U16(buf) = image.pixels()
        && image.format().channels() >= 3
    {
        let ch = image.format().channels();
        let n = buf.len() / ch;
        if n == 0 {
            return Err("image has zero pixels".to_string());
        }
        let threads = stats_threads(n);
        let chunk_px = n.div_ceil(threads);
        let chunk_elems = chunk_px * ch;
        let total = std::thread::scope(|scope| {
            let handles: Vec<_> = buf
                .chunks(chunk_elems)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut acc = StatsAccum::new();
                        for px in slice.chunks_exact(ch) {
                            let r = (px[0] as f32 / 65535.0) as f64;
                            let g = (px[1] as f32 / 65535.0) as f64;
                            let b = (px[2] as f32 / 65535.0) as f64;
                            let y = rgb_luma(r, g, b);
                            acc.sum_y += y;
                            acc.sum_y2 += y * y;
                            if y < acc.min_luma {
                                acc.min_luma = y;
                            }
                            if y > acc.max_luma {
                                acc.max_luma = y;
                            }
                            acc.sum_c[0] += r;
                            acc.sum_c2[0] += r * r;
                            acc.sum_c[1] += g;
                            acc.sum_c2[1] += g * g;
                            acc.sum_c[2] += b;
                            acc.sum_c2[2] += b * b;
                            if y <= config.black_threshold {
                                acc.black_count += 1;
                            }
                            if r.max(g).max(b) >= config.burnt_out_threshold {
                                acc.burnt_count += 1;
                            }
                            acc.finite_pixels += 1;
                        }
                        acc
                    })
                })
                .collect();
            let mut acc = StatsAccum::new();
            for h in handles {
                acc.merge(h.join().expect("stats worker panicked"));
            }
            acc
        });
        return Ok(total.finish(image.width(), image.height(), n));
    }

    // Zero-allocation parallel fast path for F32 linear/sRGB images (avoids 25 MB temp copy and double scan).
    if matches!(
        image.color_space(),
        ColorSpace::Srgb | ColorSpace::LinearSrgb | ColorSpace::LinearRec2020
    ) && let PixelBuffer::F32(buf) = image.pixels()
        && image.format().channels() >= 3
    {
        let ch = image.format().channels();
        let n = buf.len() / ch;
        if n == 0 {
            return Err("image has zero pixels".to_string());
        }
        let is_linear = matches!(
            image.color_space(),
            ColorSpace::LinearSrgb | ColorSpace::LinearRec2020
        );
        let threads = stats_threads(n);
        let chunk_px = n.div_ceil(threads);
        let chunk_elems = chunk_px * ch;
        let total = std::thread::scope(|scope| {
            let handles: Vec<_> = buf
                .chunks(chunk_elems)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut acc = StatsAccum::new();
                        for px in slice.chunks_exact(ch) {
                            for &v in px {
                                if v.is_nan() {
                                    acc.nan_count += 1;
                                } else if v.is_infinite() {
                                    acc.inf_count += 1;
                                }
                            }
                            let r32 = if is_linear { linear_to_srgb(px[0]) } else { px[0] };
                            let g32 = if is_linear { linear_to_srgb(px[1]) } else { px[1] };
                            let b32 = if is_linear { linear_to_srgb(px[2]) } else { px[2] };
                            let r = r32 as f64;
                            let g = g32 as f64;
                            let b = b32 as f64;
                            if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                                continue;
                            }
                            acc.finite_pixels += 1;
                            let y = rgb_luma(r, g, b);
                            acc.sum_y += y;
                            acc.sum_y2 += y * y;
                            if y < acc.min_luma {
                                acc.min_luma = y;
                            }
                            if y > acc.max_luma {
                                acc.max_luma = y;
                            }
                            acc.sum_c[0] += r;
                            acc.sum_c2[0] += r * r;
                            acc.sum_c[1] += g;
                            acc.sum_c2[1] += g * g;
                            acc.sum_c[2] += b;
                            acc.sum_c2[2] += b * b;
                            if y <= config.black_threshold {
                                acc.black_count += 1;
                            }
                            if r.max(g).max(b) >= config.burnt_out_threshold {
                                acc.burnt_count += 1;
                            }
                        }
                        acc
                    })
                })
                .collect();
            let mut acc = StatsAccum::new();
            for h in handles {
                acc.merge(h.join().expect("stats worker panicked"));
            }
            acc
        });
        return Ok(total.finish(image.width(), image.height(), n));
    }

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
                next_step: "Lower highlight intensity or adjust tone curve so highlights do not clip.".to_string(),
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
