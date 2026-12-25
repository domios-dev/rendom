use crate::{CheckFinding, CheckResult, Verdict};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

/// Configuration for [`check_preview_vs_final`].
///
/// Defaults match the specification: blocks of `1/60` of the picture width,
/// mean difference at most `2/255`, and no single block above `8/255`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreviewFinalConfig {
    /// Number of square-proportioned blocks across the picture width (default `60`, i.e. 1/60 of width).
    pub blocks_across_width: u32,
    /// Maximum allowed mean difference across all blocks in `[0.0, 1.0]` scale (default `2.0 / 255.0`).
    pub max_mean_diff: f64,
    /// Maximum allowed difference for any single block in `[0.0, 1.0]` scale (default `8.0 / 255.0`).
    pub max_block_diff: f64,
    /// Maximum allowed relative aspect-ratio discrepancy between preview and final (default `0.02`).
    pub max_aspect_ratio_diff: f64,
}

impl Default for PreviewFinalConfig {
    fn default() -> Self {
        Self {
            blocks_across_width: 60,
            max_mean_diff: 2.0 / 255.0,
            max_block_diff: 8.0 / 255.0,
            max_aspect_ratio_diff: 0.02,
        }
    }
}

/// Metrics returned by [`check_preview_vs_final`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreviewFinalMetrics {
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub mean_diff: f64,
    pub mean_diff_255: f64,
    pub max_block_diff: f64,
    pub max_block_diff_255: f64,
    pub worst_block: (u32, u32),
}

/// Checks that a preview render matches its final render after reducing both to square-proportioned
/// blocks of `1 / blocks_across_width` (default `1/60`) of the picture width.
pub fn check_preview_vs_final(
    preview: &Image,
    final_img: &Image,
    config: PreviewFinalConfig,
) -> CheckResult<PreviewFinalMetrics> {
    let cols = config.blocks_across_width.max(1);
    let aspect_p = preview.size().aspect_ratio();
    let aspect_f = final_img.size().aspect_ratio();
    let aspect_rel_diff = (aspect_p - aspect_f).abs() / aspect_f.max(1e-9);

    let rows = ((cols as f64) * (final_img.height() as f64) / (final_img.width() as f64))
        .round()
        .max(1.0) as u32;

    let (p_nan, p_inf) = preview.count_non_finite();
    let (f_nan, f_inf) = final_img.count_non_finite();
    if p_nan > 0 || p_inf > 0 || f_nan > 0 || f_inf > 0 {
        return CheckResult {
            check: "preview_vs_final".to_string(),
            verdict: Verdict::Fail,
            metrics: PreviewFinalMetrics {
                grid_cols: cols,
                grid_rows: rows,
                mean_diff: 0.0,
                mean_diff_255: 0.0,
                max_block_diff: 0.0,
                max_block_diff_255: 0.0,
                worst_block: (0, 0),
            },
            findings: vec![CheckFinding {
                check: "preview_vs_final".to_string(),
                code: "check.frame_nan_or_inf".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "image contains non-finite values: preview ({p_nan} NaN, {p_inf} Inf), final ({f_nan} NaN, {f_inf} Inf)"
                ),
                next_step:
                    "Inspect shader/raymarch math for NaN/Inf and re-render before comparing."
                        .to_string(),
                measured: Some((p_nan + p_inf + f_nan + f_inf) as f64),
                limit: Some(0.0),
            }],
        };
    }

    if aspect_rel_diff > config.max_aspect_ratio_diff {
        return CheckResult {
            check: "preview_vs_final".to_string(),
            verdict: Verdict::Fail,
            metrics: PreviewFinalMetrics {
                grid_cols: cols,
                grid_rows: rows,
                mean_diff: 0.0,
                mean_diff_255: 0.0,
                max_block_diff: 0.0,
                max_block_diff_255: 0.0,
                worst_block: (0, 0),
            },
            findings: vec![CheckFinding {
                check: "preview_vs_final".to_string(),
                code: "check.preview_final_aspect_mismatch".to_string(),
                frame_index: None,
                tick: None,
                message: format!(
                    "preview size {} (aspect {:.4}) does not match final size {} (aspect {:.4})",
                    preview.size(),
                    aspect_p,
                    final_img.size(),
                    aspect_f
                ),
                next_step: "Render preview and final with the same aspect ratio (e.g. 540x960 and 1080x1920).".to_string(),
                measured: Some(aspect_rel_diff),
                limit: Some(config.max_aspect_ratio_diff),
            }],
        };
    }

    let p_rgb = match preview.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => return unsupported_preview_result(cols, rows, &e.to_string()),
    };
    let f_rgb = match final_img.to_srgb_rgb_f32() {
        Ok(v) => v,
        Err(e) => return unsupported_preview_result(cols, rows, &e.to_string()),
    };

    let p_blocks = box_downsample_rgb(&p_rgb, preview.width(), preview.height(), cols, rows);
    let f_blocks = box_downsample_rgb(&f_rgb, final_img.width(), final_img.height(), cols, rows);

    let total_blocks = p_blocks.len();
    let mut sum_abs = 0.0f64;
    let mut max_block_diff = 0.0f64;
    let mut worst_block = (0u32, 0u32);

    for by in 0..rows {
        for bx in 0..cols {
            let idx = (by * cols + bx) as usize;
            let dr = (p_blocks[idx][0] - f_blocks[idx][0]).abs();
            let dg = (p_blocks[idx][1] - f_blocks[idx][1]).abs();
            let db = (p_blocks[idx][2] - f_blocks[idx][2]).abs();
            sum_abs += (dr + dg + db) / 3.0;
            let block_diff = dr.max(dg).max(db);
            if block_diff > max_block_diff {
                max_block_diff = block_diff;
                worst_block = (bx, by);
            }
        }
    }

    let mean_diff = sum_abs / total_blocks.max(1) as f64;
    let mean_diff_255 = mean_diff * 255.0;
    let max_block_diff_255 = max_block_diff * 255.0;

    let mut findings = Vec::new();
    if !(mean_diff <= config.max_mean_diff) {
        findings.push(CheckFinding {
            check: "preview_vs_final".to_string(),
            code: "check.preview_final_mean".to_string(),
            frame_index: None,
            tick: None,
            message: format!(
                "preview vs final mean block difference {:.3}/255 exceeds limit {:.3}/255",
                mean_diff_255,
                config.max_mean_diff * 255.0
            ),
            next_step: "Ensure preview and final share the same scene, lighting, and tone curve."
                .to_string(),
            measured: Some(mean_diff),
            limit: Some(config.max_mean_diff),
        });
    }
    if !(max_block_diff <= config.max_block_diff) {
        findings.push(CheckFinding {
            check: "preview_vs_final".to_string(),
            code: "check.preview_final_max_block".to_string(),
            frame_index: None,
            tick: None,
            message: format!(
                "preview vs final worst block ({},{}) differs by {:.3}/255, exceeding limit {:.3}/255",
                worst_block.0,
                worst_block.1,
                max_block_diff_255,
                config.max_block_diff * 255.0
            ),
            next_step: "Inspect the highlighted region where preview diverges from final (missing object, shadow, or shader branch).".to_string(),
            measured: Some(max_block_diff),
            limit: Some(config.max_block_diff),
        });
    }

    let verdict = if findings.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    CheckResult {
        check: "preview_vs_final".to_string(),
        verdict,
        metrics: PreviewFinalMetrics {
            grid_cols: cols,
            grid_rows: rows,
            mean_diff,
            mean_diff_255,
            max_block_diff,
            max_block_diff_255,
            worst_block,
        },
        findings,
    }
}

fn unsupported_preview_result(
    cols: u32,
    rows: u32,
    reason: &str,
) -> CheckResult<PreviewFinalMetrics> {
    CheckResult {
        check: "preview_vs_final".to_string(),
        verdict: Verdict::Fail,
        metrics: PreviewFinalMetrics {
            grid_cols: cols,
            grid_rows: rows,
            mean_diff: 0.0,
            mean_diff_255: 0.0,
            max_block_diff: 0.0,
            max_block_diff_255: 0.0,
            worst_block: (0, 0),
        },
        findings: vec![CheckFinding {
            check: "preview_vs_final".to_string(),
            code: "check.preview_final_unsupported_image".to_string(),
            frame_index: None,
            tick: None,
            message: format!("cannot decode image for preview_vs_final: {reason}"),
            next_step: "Pass colour RGB/RGBA images to check_preview_vs_final.".to_string(),
            measured: None,
            limit: None,
        }],
    }
}

/// Exact fractional area-averaging downsampler from `src_w x src_h` onto a `dst_w x dst_h` block grid.
///
/// Works cleanly even when `src_w` is not an exact multiple of `dst_w` (e.g. 1920 / 107 rows) and
/// guarantees zero error when a preview is an exact box downsample of the final.
pub(crate) fn box_downsample_rgb(
    src: &[[f32; 3]],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<[f64; 3]> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;

    let mut out = vec![[0.0f64; 3]; dw * dh];

    for by in 0..dh {
        let y0 = by as f64 * scale_y;
        let y1 = (by + 1) as f64 * scale_y;
        let iy0 = (y0.floor() as usize).min(sh - 1);
        let iy1 = (y1.ceil() as usize).min(sh);

        for bx in 0..dw {
            let x0 = bx as f64 * scale_x;
            let x1 = (bx + 1) as f64 * scale_x;
            let ix0 = (x0.floor() as usize).min(sw - 1);
            let ix1 = (x1.ceil() as usize).min(sw);

            let mut acc = [0.0f64; 3];
            let mut weight_sum = 0.0f64;

            for sy in iy0..iy1 {
                let wy = ((sy + 1) as f64).min(y1) - (sy as f64).max(y0);
                if wy <= 0.0 {
                    continue;
                }
                let row = sy * sw;
                for sx in ix0..ix1 {
                    let wx = ((sx + 1) as f64).min(x1) - (sx as f64).max(x0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let w = wx * wy;
                    let px = src[row + sx];
                    acc[0] += px[0] as f64 * w;
                    acc[1] += px[1] as f64 * w;
                    acc[2] += px[2] as f64 * w;
                    weight_sum += w;
                }
            }

            if weight_sum > 0.0 {
                out[by * dw + bx] = [
                    acc[0] / weight_sum,
                    acc[1] / weight_sum,
                    acc[2] / weight_sum,
                ];
            }
        }
    }

    out
}
