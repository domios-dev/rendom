use crate::{CheckFinding, CheckResult, Verdict, stats::rgb_luma};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

/// Configuration for [`check_fine_detail`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FineDetailConfig {
    /// Minimum ratio `candidate_detail_rms / reference_detail_rms` required to pass (default `0.75`).
    pub min_detail_ratio: f64,
    /// Minimum reference Laplacian RMS below which the reference itself has no measurable fine detail.
    pub min_reference_energy: f64,
}

impl Default for FineDetailConfig {
    fn default() -> Self {
        Self {
            min_detail_ratio: 0.75,
            min_reference_energy: 1e-5,
        }
    }
}

/// Metrics returned by [`check_fine_detail`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FineDetailMetrics {
    pub reference_detail_rms: f64,
    pub candidate_detail_rms: f64,
    pub detail_ratio: f64,
    pub mean_abs_laplacian_diff: f64,
}

/// Checks whether `candidate` lost fine high-frequency detail compared with `reference`
/// using the 3x3 discrete Laplacian energy on display-sRGB luminance.
pub fn check_fine_detail(
    candidate: &Image,
    reference: &Image,
    config: FineDetailConfig,
) -> CheckResult<FineDetailMetrics> {
    let (cand_nan, cand_inf) = candidate.count_non_finite();
    let (ref_nan, ref_inf) = reference.count_non_finite();
    if cand_nan > 0 || cand_inf > 0 || ref_nan > 0 || ref_inf > 0 {
        return CheckResult {
            check: "fine_detail".to_string(),
            verdict: Verdict::Fail,
            metrics: FineDetailMetrics {
                reference_detail_rms: 0.0,
                candidate_detail_rms: 0.0,
                detail_ratio: 0.0,
                mean_abs_laplacian_diff: 0.0,
            },
            findings: vec![CheckFinding {
                check: "fine_detail".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "image contains non-finite values: candidate ({cand_nan} NaN, {cand_inf} Inf), reference ({ref_nan} NaN, {ref_inf} Inf)"
                ),
                next_step: "Inspect shader/raymarch math for NaN/Inf and re-render before comparing fine detail.".to_string(),
                measured: Some((cand_nan + cand_inf + ref_nan + ref_inf) as f64),
                limit: Some(0.0),
            }],
        };
    }

    if candidate.size() != reference.size() {
        return CheckResult {
            check: "fine_detail".to_string(),
            verdict: Verdict::Fail,
            metrics: FineDetailMetrics {
                reference_detail_rms: 0.0,
                candidate_detail_rms: 0.0,
                detail_ratio: 0.0,
                mean_abs_laplacian_diff: 0.0,
            },
            findings: vec![CheckFinding {
                check: "fine_detail".to_string(),
                code: "check.frame_wrong_size".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "candidate size {} does not match reference size {}",
                    candidate.size(),
                    reference.size()
                ),
                next_step:
                    "Compare candidate and reference images rendered at the same resolution."
                        .to_string(),
                measured: Some(candidate.width() as f64),
                limit: Some(reference.width() as f64),
            }],
        };
    }

    let w = candidate.width() as usize;
    let h = candidate.height() as usize;
    if w < 3 || h < 3 {
        return CheckResult {
            check: "fine_detail".to_string(),
            verdict: Verdict::Fail,
            metrics: FineDetailMetrics {
                reference_detail_rms: 0.0,
                candidate_detail_rms: 0.0,
                detail_ratio: 0.0,
                mean_abs_laplacian_diff: 0.0,
            },
            findings: vec![CheckFinding {
                check: "fine_detail".to_string(),
                code: "check.detail_image_too_small".to_string(),
                frame_index: None,
                tick: None,
                message: format!("image {}x{} is smaller than 3x3 Laplacian kernel", w, h),
                next_step: "Provide images at least 3x3 pixels for fine detail checks.".to_string(),
                measured: None,
                limit: Some(3.0),
            }],
        };
    }

    let cand_rgb = match candidate.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => {
            return CheckResult {
                check: "fine_detail".to_string(),
                verdict: Verdict::Fail,
                metrics: FineDetailMetrics {
                    reference_detail_rms: 0.0,
                    candidate_detail_rms: 0.0,
                    detail_ratio: 0.0,
                    mean_abs_laplacian_diff: 0.0,
                },
                findings: vec![CheckFinding {
                    check: "fine_detail".to_string(),
                    code: "check.detail_unsupported_image".to_string(),
                    frame_index: None,
                    tick: None,
                    message: format!("cannot decode candidate colour: {e}"),
                    next_step: "Pass colour RGB/RGBA images to check_fine_detail.".to_string(),
                    measured: None,
                    limit: None,
                }],
            };
        }
    };
    let ref_rgb = match reference.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => {
            return CheckResult {
                check: "fine_detail".to_string(),
                verdict: Verdict::Fail,
                metrics: FineDetailMetrics {
                    reference_detail_rms: 0.0,
                    candidate_detail_rms: 0.0,
                    detail_ratio: 0.0,
                    mean_abs_laplacian_diff: 0.0,
                },
                findings: vec![CheckFinding {
                    check: "fine_detail".to_string(),
                    code: "check.detail_unsupported_image".to_string(),
                    frame_index: None,
                    tick: None,
                    message: format!("cannot decode reference colour: {e}"),
                    next_step: "Pass colour RGB/RGBA images to check_fine_detail.".to_string(),
                    measured: None,
                    limit: None,
                }],
            };
        }
    };

    let cand_y: Vec<f64> = cand_rgb
        .iter()
        .map(|&[r, g, b]| rgb_luma(r as f64, g as f64, b as f64))
        .collect();
    let ref_y: Vec<f64> = ref_rgb
        .iter()
        .map(|&[r, g, b]| rgb_luma(r as f64, g as f64, b as f64))
        .collect();

    let mut sum_ref2 = 0.0f64;
    let mut sum_cand2 = 0.0f64;
    let mut sum_diff = 0.0f64;
    let count = ((w - 2) * (h - 2)) as f64;

    for y in 1..(h - 1) {
        let row = y * w;
        let up = (y - 1) * w;
        let dn = (y + 1) * w;
        for x in 1..(w - 1) {
            let lr = 4.0 * ref_y[row + x]
                - ref_y[row + x - 1]
                - ref_y[row + x + 1]
                - ref_y[up + x]
                - ref_y[dn + x];
            let lc = 4.0 * cand_y[row + x]
                - cand_y[row + x - 1]
                - cand_y[row + x + 1]
                - cand_y[up + x]
                - cand_y[dn + x];
            sum_ref2 += lr * lr;
            sum_cand2 += lc * lc;
            sum_diff += (lc - lr).abs();
        }
    }

    let reference_detail_rms = (sum_ref2 / count).sqrt();
    let candidate_detail_rms = (sum_cand2 / count).sqrt();
    let mean_abs_laplacian_diff = sum_diff / count;
    let detail_ratio = if reference_detail_rms <= config.min_reference_energy {
        1.0
    } else {
        candidate_detail_rms / reference_detail_rms
    };

    let mut findings = Vec::new();
    if !detail_ratio.is_finite()
        || (reference_detail_rms > config.min_reference_energy
            && !(detail_ratio >= config.min_detail_ratio))
    {
        findings.push(CheckFinding {
            check: "fine_detail".to_string(),
            code: "check.detail_loss".to_string(),
            frame_index: None,
            tick: None,
            message: format!(
                "fine detail ratio {:.4} is below minimum {:.4} (cand RMS {:.5} vs ref RMS {:.5})",
                detail_ratio, config.min_detail_ratio, candidate_detail_rms, reference_detail_rms
            ),
            next_step: "Check denoiser strength, half-res upscaling, or mip/texture sharpness and re-render.".to_string(),
            measured: Some(detail_ratio),
            limit: Some(config.min_detail_ratio),
        });
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "fine_detail".to_string(),
        verdict,
        metrics: FineDetailMetrics {
            reference_detail_rms,
            candidate_detail_rms,
            detail_ratio,
            mean_abs_laplacian_diff,
        },
        findings,
    }
}
