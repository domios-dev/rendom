use crate::{CheckFinding, CheckResult, Verdict, preview_final::box_downsample_rgb};
use rendom_image::{Extent2D, Image};
use serde::{Deserialize, Serialize};

/// Configuration for [`check_reference_diff`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReferenceDiffConfig {
    /// Maximum allowed mean absolute RGB channel difference in `[0.0, 1.0]` scale (default `0.02`).
    pub max_mean_abs_diff: f64,
    /// Optional 99th-percentile per-pixel channel difference limit in `[0.0, 1.0]`.
    pub max_p99_abs_diff: Option<f64>,
    /// Optional maximum single-pixel channel difference limit in `[0.0, 1.0]`.
    pub max_pixel_abs_diff: Option<f64>,
    /// If `true`, candidate and reference must have identical pixel dimensions.
    /// If `false` (default), images of different sizes (such as draft vs final) are area-downsampled
    /// to their smaller common resolution before comparison.
    pub require_same_size: bool,
}

impl Default for ReferenceDiffConfig {
    fn default() -> Self {
        Self {
            max_mean_abs_diff: 0.02,
            max_p99_abs_diff: None,
            max_pixel_abs_diff: None,
            require_same_size: false,
        }
    }
}

/// Metrics returned by [`check_reference_diff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceDiffMetrics {
    pub compared_size: Extent2D,
    pub mean_abs_diff: f64,
    pub rmse: f64,
    pub p99_abs_diff: f64,
    pub max_abs_diff: f64,
    pub psnr_db: Option<f64>,
}

/// Compares `candidate` against an approved draft or stored `reference` image.
pub fn check_reference_diff(
    candidate: &Image,
    reference: &Image,
    config: ReferenceDiffConfig,
) -> CheckResult<ReferenceDiffMetrics> {
    let (cand_nan, cand_inf) = candidate.count_non_finite();
    let (ref_nan, ref_inf) = reference.count_non_finite();
    if cand_nan > 0 || cand_inf > 0 || ref_nan > 0 || ref_inf > 0 {
        return CheckResult {
            check: "reference_diff".to_string(),
            verdict: Verdict::Fail,
            metrics: ReferenceDiffMetrics {
                compared_size: candidate.size(),
                mean_abs_diff: 0.0,
                rmse: 0.0,
                p99_abs_diff: 0.0,
                max_abs_diff: 0.0,
                psnr_db: None,
            },
            findings: vec![CheckFinding {
                check: "reference_diff".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "image contains non-finite values: candidate ({cand_nan} NaN, {cand_inf} Inf), reference ({ref_nan} NaN, {ref_inf} Inf)"
                ),
                next_step:
                    "Inspect shader/raymarch math for NaN/Inf and re-render before comparing."
                        .to_string(),
                measured: Some((cand_nan + cand_inf + ref_nan + ref_inf) as f64),
                limit: Some(0.0),
            }],
        };
    }

    if config.require_same_size && candidate.size() != reference.size() {
        return CheckResult {
            check: "reference_diff".to_string(),
            verdict: Verdict::Fail,
            metrics: ReferenceDiffMetrics {
                compared_size: candidate.size(),
                mean_abs_diff: 0.0,
                rmse: 0.0,
                p99_abs_diff: 0.0,
                max_abs_diff: 0.0,
                psnr_db: None,
            },
            findings: vec![CheckFinding {
                check: "reference_diff".to_string(),
                code: "check.frame_wrong_size".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "candidate size {} does not match reference size {}",
                    candidate.size(),
                    reference.size()
                ),
                next_step: "Render at the reference resolution or disable require_same_size for draft comparison.".to_string(),
                measured: Some(candidate.width() as f64),
                limit: Some(reference.width() as f64),
            }],
        };
    }

    let cand_rgb = match candidate.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => {
            return unsupported_diff_result(candidate.size(), &e.to_string());
        }
    };
    let ref_rgb = match reference.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => {
            return unsupported_diff_result(candidate.size(), &e.to_string());
        }
    };

    let (compared_size, a, b) = if candidate.size() == reference.size() {
        let a: Vec<[f64; 3]> = cand_rgb
            .iter()
            .map(|&[r, g, b]| [r as f64, g as f64, b as f64])
            .collect();
        let b: Vec<[f64; 3]> = ref_rgb
            .iter()
            .map(|&[r, g, b]| [r as f64, g as f64, b as f64])
            .collect();
        (candidate.size(), a, b)
    } else {
        let w = candidate.width().min(reference.width());
        let h = candidate.height().min(reference.height());
        let size = Extent2D::new(w, h).unwrap();
        let a = box_downsample_rgb(&cand_rgb, candidate.width(), candidate.height(), w, h);
        let b = box_downsample_rgb(&ref_rgb, reference.width(), reference.height(), w, h);
        (size, a, b)
    };

    let n_pixels = a.len();
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut pixel_diffs = Vec::with_capacity(n_pixels);

    for i in 0..n_pixels {
        let dr = (a[i][0] - b[i][0]).abs();
        let dg = (a[i][1] - b[i][1]).abs();
        let db = (a[i][2] - b[i][2]).abs();
        sum_abs += dr + dg + db;
        sum_sq += dr * dr + dg * dg + db * db;
        let px_max = dr.max(dg).max(db);
        if px_max > max_abs {
            max_abs = px_max;
        }
        pixel_diffs.push((dr + dg + db) / 3.0);
    }

    let n_channels = (n_pixels * 3) as f64;
    let mean_abs_diff = sum_abs / n_channels;
    let mse = sum_sq / n_channels;
    let rmse = mse.sqrt();
    let psnr_db = if mse > 0.0 {
        Some(-10.0 * mse.log10())
    } else {
        None
    };

    pixel_diffs.sort_by(|x, y| x.total_cmp(y));
    let p99_idx = ((pixel_diffs.len().saturating_sub(1)) as f64 * 0.99).round() as usize;
    let p99_abs_diff = pixel_diffs.get(p99_idx).copied().unwrap_or(0.0);

    let mut findings = Vec::new();
    if !(mean_abs_diff <= config.max_mean_abs_diff) {
        findings.push(CheckFinding {
            check: "reference_diff".to_string(),
            code: "check.reference_diff".to_string(),
            frame_index: None,
            tick: None,
            message: format!(
                "mean absolute difference {:.5} exceeds limit {:.5}",
                mean_abs_diff, config.max_mean_abs_diff
            ),
            next_step: "Inspect visual diff against the approved draft/reference and verify scene, lighting, or shader changes.".to_string(),
            measured: Some(mean_abs_diff),
            limit: Some(config.max_mean_abs_diff),
        });
    }
    if let Some(lim) = config.max_p99_abs_diff {
        if !(p99_abs_diff <= lim) {
            findings.push(CheckFinding {
                check: "reference_diff".to_string(),
                code: "check.reference_diff_p99".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "99th-percentile pixel difference {:.5} exceeds limit {:.5}",
                    p99_abs_diff, lim
                ),
                next_step: "Inspect localized differences against the approved reference."
                    .to_string(),
                measured: Some(p99_abs_diff),
                limit: Some(lim),
            });
        }
    }
    if let Some(lim) = config.max_pixel_abs_diff {
        if !(max_abs <= lim) {
            findings.push(CheckFinding {
                check: "reference_diff".to_string(),
                code: "check.reference_diff_max".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "maximum pixel difference {:.5} exceeds limit {:.5}",
                    max_abs, lim
                ),
                next_step:
                    "Inspect peak-error pixels (fireflies, missing pieces, or shifted edges)."
                        .to_string(),
                measured: Some(max_abs),
                limit: Some(lim),
            });
        }
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "reference_diff".to_string(),
        verdict,
        metrics: ReferenceDiffMetrics {
            compared_size,
            mean_abs_diff,
            rmse,
            p99_abs_diff,
            max_abs_diff: max_abs,
            psnr_db,
        },
        findings,
    }
}

fn unsupported_diff_result(size: Extent2D, reason: &str) -> CheckResult<ReferenceDiffMetrics> {
    CheckResult {
        check: "reference_diff".to_string(),
        verdict: Verdict::Fail,
        metrics: ReferenceDiffMetrics {
            compared_size: size,
            mean_abs_diff: 0.0,
            rmse: 0.0,
            p99_abs_diff: 0.0,
            max_abs_diff: 0.0,
            psnr_db: None,
        },
        findings: vec![CheckFinding {
            check: "reference_diff".to_string(),
            code: "check.reference_unsupported_image".to_string(),
            frame_index: None,
            tick: None,
            message: format!("cannot decode image for reference diff: {reason}"),
            next_step: "Pass colour RGB/RGBA images to check_reference_diff.".to_string(),
            measured: None,
            limit: None,
        }],
    }
}
