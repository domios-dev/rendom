//! Side-by-side sequence comparison (`OLD | NEW`): height-fitted layout without stretching,
//! smoothed fixed-size `--follow` crop track, per-frame difference scoring, video frame
//! composition, and numbered readable contact sheets (every side >= 320 px).

use crate::canvas::{Canvas, Rgb};
use crate::font::{draw_text, draw_text_pill, draw_text_right, measure_text};
use rendom_core::{Error, Failure};
use rendom_image::Image;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const COLOR_BG: Rgb = [18, 21, 27];
const COLOR_HEADER_BG: Rgb = [12, 15, 20];
const COLOR_DIVIDER: Rgb = [52, 60, 74];
const COLOR_TILE_BG: Rgb = [26, 31, 40];
const COLOR_TILE_BORDER: Rgb = [62, 72, 88];
const COLOR_PEAK_BORDER: Rgb = [245, 184, 65];
const COLOR_TEXT_MAIN: Rgb = [240, 244, 250];
const COLOR_TEXT_MUTED: Rgb = [164, 176, 194];
const COLOR_TAG_OLD_BG: Rgb = [64, 74, 92];
const COLOR_TAG_NEW_BG: Rgb = [42, 118, 96];
const COLOR_ACCENT: Rgb = [245, 184, 65];

/// Minimum width in pixels for each side (`OLD` and `NEW`) on every sheet tile.
pub const MIN_TILE_SIDE_PX: u32 = 320;
const MAX_SHEET_WIDTH: u32 = 3840;
const MAX_SHEET_HEIGHT: u32 = 2400;

/// Floating-point pixel crop rectangle inside a source image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropRectF {
    pub x0: f64,
    pub y0: f64,
    pub width: f64,
    pub height: f64,
}

/// Smoothed, constant-magnification crop trajectory following a named scene object.
///
/// Coordinates are stored in height-normalized units relative to the frame centre
/// (`cx_h = (cx - 0.5) * aspect`, `cy_h = cy - 0.5`, `crop_h_frac` = crop height / frame height)
/// so the exact same world crop applies cleanly across sides with different resolutions or
/// aspect ratios without stretching.
#[derive(Debug, Clone, PartialEq)]
pub struct FollowCropTrack {
    pub target: String,
    /// Constant vertical fraction of the frame height occupied by the crop (`0.22..=0.88`).
    pub crop_h_frac: f64,
    /// Per-frame smoothed centre `(cx_h, cy_h)` in height-normalized units from frame centre.
    pub centers_h: Vec<[f64; 2]>,
}

impl FollowCropTrack {
    /// Computes a smoothed, constant-size crop track from per-frame normalized `[x0, y0, x1, y1]`
    /// screen boxes (in `0..1` coordinates) measured in a frame of size `ref_size`.
    pub fn from_screen_boxes(
        target: impl Into<String>,
        raw_boxes: &[Option<[f64; 4]>],
        ref_size: [u32; 2],
        air_factor: f64,
        sigma_frames: f64,
    ) -> Self {
        let target = target.into();
        let n = raw_boxes.len();
        if n == 0 {
            return Self {
                target,
                crop_h_frac: 0.5,
                centers_h: Vec::new(),
            };
        }
        let ref_aspect = (ref_size[0].max(1) as f64) / (ref_size[1].max(1) as f64);
        let air = air_factor.clamp(1.1, 3.0);

        // Extract clamped boxes in height-normalized coordinates relative to centre.
        let mut parsed: Vec<Option<[f64; 4]>> = Vec::with_capacity(n);
        for b in raw_boxes {
            let entry = b.and_then(|[x0, y0, x1, y1]| {
                if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                    return None;
                }
                let lx = x0.min(x1).clamp(0.0, 1.0);
                let rx = x0.max(x1).clamp(0.0, 1.0);
                let ty = y0.min(y1).clamp(0.0, 1.0);
                let by = y0.max(y1).clamp(0.0, 1.0);
                if rx <= lx || by <= ty {
                    return None;
                }
                let cx_h = (0.5 * (lx + rx) - 0.5) * ref_aspect;
                let cy_h = 0.5 * (ty + by) - 0.5;
                let bw_h = (rx - lx) * ref_aspect;
                let bh_h = by - ty;
                Some([cx_h, cy_h, bw_h, bh_h])
            });
            parsed.push(entry);
        }

        // Fill gaps by linear interpolation between nearest visible frames (or edge hold).
        let mut filled: Vec<[f64; 4]> = vec![[0.0, 0.0, 0.35 * ref_aspect, 0.35]; n];
        let visible_indices: Vec<usize> = parsed
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_some().then_some(i))
            .collect();

        if !visible_indices.is_empty() {
            for i in 0..n {
                if let Some(v) = parsed[i] {
                    filled[i] = v;
                } else {
                    let pos = visible_indices.partition_point(|&idx| idx < i);
                    filled[i] = if pos == 0 {
                        parsed[visible_indices[0]].unwrap()
                    } else if pos >= visible_indices.len() {
                        parsed[*visible_indices.last().unwrap()].unwrap()
                    } else {
                        let i0 = visible_indices[pos - 1];
                        let i1 = visible_indices[pos];
                        let t = (i - i0) as f64 / (i1 - i0) as f64;
                        let a = parsed[i0].unwrap();
                        let b = parsed[i1].unwrap();
                        [
                            a[0] + (b[0] - a[0]) * t,
                            a[1] + (b[1] - a[1]) * t,
                            a[2] + (b[2] - a[2]) * t,
                            a[3] + (b[3] - a[3]) * t,
                        ]
                    };
                }
            }
        }

        // Constant crop size across the whole range, with air round the object.
        let mut max_bw_h = 0.0_f64;
        let mut max_bh_h = 0.0_f64;
        for f in &filled {
            max_bw_h = max_bw_h.max(f[2]);
            max_bh_h = max_bh_h.max(f[3]);
        }
        let need_h = (max_bh_h * air).max((max_bw_h * air) / ref_aspect);
        let mut crop_h_frac = need_h.clamp(0.22, 0.88);

        // Zero-phase Gaussian smoothing of centre trajectory (eliminates tremble with zero lag).
        let raw_cx: Vec<f64> = filled.iter().map(|f| f[0]).collect();
        let raw_cy: Vec<f64> = filled.iter().map(|f| f[1]).collect();
        let mut smooth_cx = gaussian_smooth_1d(&raw_cx, sigma_frames);
        let mut smooth_cy = gaussian_smooth_1d(&raw_cy, sigma_frames);

        // Verify the smoothed window never clips the raw object box; gently nudge or widen if needed.
        let pad_margin = 0.04;
        for (i, &vis) in parsed.iter().enumerate() {
            let Some([rcx, rcy, rbw, rbh]) = vis else {
                continue;
            };
            let half_h = 0.5 * crop_h_frac;
            let half_w = 0.5 * crop_h_frac * ref_aspect;
            let req_half_h = 0.5 * rbh + pad_margin * crop_h_frac;
            let req_half_w = 0.5 * rbw + pad_margin * crop_h_frac * ref_aspect;
            if req_half_h > half_h || req_half_w > half_w {
                let extra = (req_half_h * 2.0).max((req_half_w * 2.0) / ref_aspect);
                crop_h_frac = crop_h_frac.max(extra).min(0.95);
            }
            let allow_dy = (0.5 * crop_h_frac - 0.5 * rbh).max(0.0);
            let allow_dx = (0.5 * crop_h_frac * ref_aspect - 0.5 * rbw).max(0.0);
            smooth_cx[i] = smooth_cx[i].clamp(rcx - allow_dx, rcx + allow_dx);
            smooth_cy[i] = smooth_cy[i].clamp(rcy - allow_dy, rcy + allow_dy);
        }

        // Re-smooth lightly once if any hard clamp occurred so motion stays velvet smooth.
        if n >= 3 {
            smooth_cx = gaussian_smooth_1d(&smooth_cx, (sigma_frames * 0.35).max(1.0));
            smooth_cy = gaussian_smooth_1d(&smooth_cy, (sigma_frames * 0.35).max(1.0));
        }

        let centers_h = smooth_cx
            .into_iter()
            .zip(smooth_cy)
            .map(|(x, y)| [x, y])
            .collect();

        Self {
            target,
            crop_h_frac,
            centers_h,
        }
    }

    /// Maps frame `index`'s crop to floating-point pixel coordinates in a source image of size
    /// `(src_w, src_h)` to fill a crop panel of aspect ratio `panel_aspect` (`panel_w / panel_h`)
    /// with zero stretching.
    pub fn rect_for(&self, index: usize, src_w: u32, src_h: u32, panel_aspect: f64) -> CropRectF {
        let sw = src_w.max(1) as f64;
        let sh = src_h.max(1) as f64;
        let [cx_h, cy_h] = self
            .centers_h
            .get(index)
            .or_else(|| self.centers_h.last())
            .copied()
            .unwrap_or([0.0, 0.0]);

        let mut ch = self.crop_h_frac * sh;
        let mut cw = ch * panel_aspect;
        if cw > sw {
            let s = sw / cw;
            cw = sw;
            ch *= s;
        }
        if ch > sh {
            let s = sh / ch;
            ch = sh;
            cw *= s;
        }
        let cx = sw * 0.5 + cx_h * sh;
        let cy = sh * 0.5 + cy_h * sh;
        let x0 = (cx - 0.5 * cw).clamp(0.0, (sw - cw).max(0.0));
        let y0 = (cy - 0.5 * ch).clamp(0.0, (sh - ch).max(0.0));
        CropRectF {
            x0,
            y0,
            width: cw.max(1.0),
            height: ch.max(1.0),
        }
    }
}

fn gaussian_smooth_1d(values: &[f64], sigma: f64) -> Vec<f64> {
    let n = values.len();
    if n <= 1 || sigma <= 0.05 {
        return values.to_vec();
    }
    let radius = (sigma * 3.0).ceil() as isize;
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut weights = Vec::with_capacity((2 * radius + 1) as usize);
    for d in -radius..=radius {
        weights.push((-(d as f64 * d as f64) * inv_2s2).exp());
    }
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = 0.0;
        let mut wsum = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            let offset = k as isize - radius;
            let mut idx = i as isize + offset;
            // Reflect at endpoints so boundary frames do not bias toward the endpoint sample.
            if idx < 0 {
                idx = (-idx).min(n as isize - 1);
            } else if idx >= n as isize {
                idx = (2 * (n as isize - 1) - idx).max(0);
            }
            sum += values[idx as usize] * w;
            wsum += w;
        }
        out[i] = sum / wsum;
    }
    out
}

/// Complete pixel geometry for both the A/B comparison video and its numbered contact sheets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbLayout {
    pub follow: bool,
    // Video frame layout (even dimensions for yuv420p)
    pub video_width: u32,
    pub video_height: u32,
    pub video_header_h: u32,
    pub video_divider: u32,
    pub video_follow_bar_h: u32,
    pub video_old_w: u32,
    pub video_new_w: u32,
    pub video_panel_h: u32,
    // Sheet tile layout (every side >= 320 px)
    pub tile_old_w: u32,
    pub tile_new_w: u32,
    pub tile_panel_h: u32,
    pub tile_divider: u32,
    pub tile_row_gap: u32,
    pub tile_caption_h: u32,
    pub tile_border: u32,
    pub sheet_cols: u32,
    pub sheet_rows: u32,
    pub tiles_per_sheet: usize,
}

impl AbLayout {
    /// Computes height-fitted, aspect-preserving geometry for `old_size` beside `new_size`.
    pub fn compute(old_size: [u32; 2], new_size: [u32; 2], follow: bool) -> Result<Self, Error> {
        if old_size[0] == 0 || old_size[1] == 0 || new_size[0] == 0 || new_size[1] == 0 {
            return Err(Error::new(
                Failure::Refused,
                "compare.invalid_image",
                format!(
                    "comparison dimensions must be non-zero (old {}x{}, new {}x{})",
                    old_size[0], old_size[1], new_size[0], new_size[1]
                ),
                "provide non-empty inputs for OLD and NEW",
            ));
        }

        // Fit by height, never stretched.
        let h_full = old_size[1].min(new_size[1]).max(64);
        let w_old_full = (old_size[0] as f64) * (h_full as f64) / (old_size[1] as f64);
        let w_new_full = (new_size[0] as f64) * (h_full as f64) / (new_size[1] as f64);

        let max_content_w = if follow { 1920.0 } else { 2560.0 };
        let max_panel_h = if follow { 540.0 } else { 1080.0 };
        let scale = 1.0_f64
            .min(max_content_w / (w_old_full + w_new_full))
            .min(max_panel_h / (h_full as f64));

        let mut video_panel_h = ((h_full as f64 * scale).round() as u32).max(64);
        if video_panel_h % 2 != 0 {
            video_panel_h += 1;
        }
        let video_old_w = ((w_old_full * scale).round() as u32).max(64);
        let video_new_w = ((w_new_full * scale).round() as u32).max(64);

        let video_header_h = 32;
        let video_follow_bar_h = if follow { 24 } else { 0 };
        // Adjust centre divider (4 or 5) so video_width is strictly even for yuv420p.
        let mut video_divider = 4;
        if (video_old_w + video_divider + video_new_w) % 2 != 0 {
            video_divider += 1;
        }
        let video_width = video_old_w + video_divider + video_new_w;
        let video_height = if follow {
            video_header_h + video_panel_h + video_follow_bar_h + video_panel_h
        } else {
            video_header_h + video_panel_h
        };

        // Sheet tile geometry: fit by height, each side >= 320 px, pack as many readable tiles
        // as fit within MAX_SHEET_WIDTH x MAX_SHEET_HEIGHT.
        let ratio_old = old_size[0] as f64 / old_size[1] as f64;
        let ratio_new = new_size[0] as f64 / new_size[1] as f64;
        let min_ratio = ratio_old.min(ratio_new);

        // Prefer 360 px on the narrower side when it allows a nice grid, never below 320 px.
        let tile_divider = 2;
        let tile_row_gap = 2;
        let tile_border = 3;
        let tile_caption_h = 28;
        let sheet_pad = 12;
        let sheet_header_h = 54;

        let pick_dims = |min_side_w: u32| -> (u32, u32, u32, u32, u32) {
            let panel_h = ((min_side_w as f64) / min_ratio).round().max(80.0) as u32;
            let ow = ((panel_h as f64 * ratio_old).round() as u32).max(MIN_TILE_SIDE_PX);
            let nw = ((panel_h as f64 * ratio_new).round() as u32).max(MIN_TILE_SIDE_PX);
            let tw = ow + tile_divider + nw + 2 * tile_border;
            let th = if follow {
                panel_h * 2 + tile_row_gap + tile_caption_h + 2 * tile_border
            } else {
                panel_h + tile_caption_h + 2 * tile_border
            };
            let cols = ((MAX_SHEET_WIDTH.saturating_sub(sheet_pad)) / (tw + sheet_pad)).max(1);
            let rows = ((MAX_SHEET_HEIGHT.saturating_sub(sheet_header_h + sheet_pad))
                / (th + sheet_pad))
                .max(1);
            (ow, nw, panel_h, cols, rows)
        };

        let (tile_old_w, tile_new_w, tile_panel_h, sheet_cols, sheet_rows) = {
            let a = pick_dims(360);
            let b = pick_dims(MIN_TILE_SIDE_PX);
            if a.3 * a.4 >= b.3 * b.4 { a } else { b }
        };
        let tiles_per_sheet = (sheet_cols as usize * sheet_rows as usize).max(1);

        Ok(Self {
            follow,
            video_width,
            video_height,
            video_header_h,
            video_divider,
            video_follow_bar_h,
            video_old_w,
            video_new_w,
            video_panel_h,
            tile_old_w,
            tile_new_w,
            tile_panel_h,
            tile_divider,
            tile_row_gap,
            tile_caption_h,
            tile_border,
            sheet_cols,
            sheet_rows,
            tiles_per_sheet,
        })
    }

    pub fn video_old_aspect(&self) -> f64 {
        self.video_old_w as f64 / self.video_panel_h as f64
    }

    pub fn video_new_aspect(&self) -> f64 {
        self.video_new_w as f64 / self.video_panel_h as f64
    }

    pub fn tile_width(&self) -> u32 {
        self.tile_old_w + self.tile_divider + self.tile_new_w + 2 * self.tile_border
    }

    pub fn tile_height(&self) -> u32 {
        let img_h = if self.follow {
            self.tile_panel_h * 2 + self.tile_row_gap
        } else {
            self.tile_panel_h
        };
        img_h + self.tile_caption_h + 2 * self.tile_border
    }
}

/// Difference metrics measured for one compared frame moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbFrameMetric {
    pub frame: u32,
    pub second: f64,
    pub mean_difference: f64,
    pub max_difference: f32,
}

/// Returns up to `limit` moments sorted by descending `mean_difference` (tie-break by frame).
pub fn top_most_different(metrics: &[AbFrameMetric], limit: usize) -> Vec<AbFrameMetric> {
    let mut ranked = metrics.to_vec();
    ranked.sort_by(|a, b| {
        b.mean_difference
            .total_cmp(&a.mean_difference)
            .then_with(|| a.frame.cmp(&b.frame))
    });
    ranked.truncate(limit);
    ranked
}

/// Computes mean and max per-channel absolute difference in `[0.0, 1.0]` between two height-fitted
/// RGB24 panels `(old_w x h)` and `(new_w x h)`. When widths differ (different aspect ratios),
/// compares the overlapping central region `min(old_w, new_w) x h`.
pub fn measure_panel_diff(
    old_rgb: &[u8],
    old_w: u32,
    new_rgb: &[u8],
    new_w: u32,
    h: u32,
) -> (f64, f32) {
    let cmp_w = old_w.min(new_w) as usize;
    let h = h as usize;
    if cmp_w == 0 || h == 0 {
        return (0.0, 0.0);
    }
    let old_x0 = (old_w as usize - cmp_w) / 2;
    let new_x0 = (new_w as usize - cmp_w) / 2;
    let old_stride = old_w as usize * 3;
    let new_stride = new_w as usize * 3;

    let mut sum: u64 = 0;
    let mut max_d: u8 = 0;
    for y in 0..h {
        let orow = &old_rgb[y * old_stride + old_x0 * 3..y * old_stride + (old_x0 + cmp_w) * 3];
        let nrow = &new_rgb[y * new_stride + new_x0 * 3..y * new_stride + (new_x0 + cmp_w) * 3];
        for i in 0..(cmp_w * 3) {
            let d = orow[i].abs_diff(nrow[i]);
            sum += u64::from(d);
            if d > max_d {
                max_d = d;
            }
        }
    }
    let denom = (cmp_w * h * 3) as f64 * 255.0;
    (sum as f64 / denom, f32::from(max_d) / 255.0)
}

/// Fast subpixel crop and resample from a tightly-packed 3-byte (`RGB24`) or 4-byte (`RGBA8`)
/// source image into an RGB24 destination buffer of size `dst_w x dst_h`.
///
/// Uses box-area averaging when downscaling both axes and smooth bilinear interpolation otherwise
/// (so subpixel `--follow` crops glide without 1-pixel tremble).
#[allow(clippy::too_many_arguments)]
pub fn resample_crop_to_rgb24(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    channels: usize,
    crop: CropRectF,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w as usize * dst_h as usize * 3];
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || channels < 3 {
        return out;
    }

    // Fast path: full-frame 1:1 copy.
    if crop.x0.abs() < 1e-6
        && crop.y0.abs() < 1e-6
        && (crop.width - src_w as f64).abs() < 1e-6
        && (crop.height - src_h as f64).abs() < 1e-6
        && src_w == dst_w
        && src_h == dst_h
    {
        if channels == 3 {
            let n = out.len();
            out.copy_from_slice(&src[..n]);
        } else {
            for (dst_px, src_px) in out.chunks_exact_mut(3).zip(src.chunks_exact(channels)) {
                dst_px[0] = src_px[0];
                dst_px[1] = src_px[1];
                dst_px[2] = src_px[2];
            }
        }
        return out;
    }

    let scale_x = crop.width / dst_w as f64;
    let scale_y = crop.height / dst_h as f64;
    let sw = src_w as usize;
    let sh = src_h as usize;

    if scale_x >= 1.25 && scale_y >= 1.25 {
        // Precompute horizontal box intervals for fast anti-aliased downscaling.
        let mut x_spans: Vec<(usize, usize)> = Vec::with_capacity(dst_w as usize);
        for dx in 0..dst_w {
            let sx0 = (crop.x0 + dx as f64 * scale_x).clamp(0.0, (src_w - 1) as f64);
            let sx1 = (crop.x0 + (dx + 1) as f64 * scale_x).clamp(sx0 + 1.0, src_w as f64);
            let ix0 = (sx0.floor() as usize).min(sw - 1);
            let ix1 = (sx1.ceil() as usize).clamp(ix0 + 1, sw);
            x_spans.push((ix0, ix1));
        }

        for dy in 0..dst_h {
            let sy0 = (crop.y0 + dy as f64 * scale_y).clamp(0.0, (src_h - 1) as f64);
            let sy1 = (crop.y0 + (dy + 1) as f64 * scale_y).clamp(sy0 + 1.0, src_h as f64);
            let iy0 = (sy0.floor() as usize).min(sh - 1);
            let iy1 = (sy1.ceil() as usize).clamp(iy0 + 1, sh);
            let dst_row = dy as usize * dst_w as usize * 3;

            for (dx, &(ix0, ix1)) in x_spans.iter().enumerate() {
                let mut r: u32 = 0;
                let mut g: u32 = 0;
                let mut b: u32 = 0;
                let count = ((iy1 - iy0) * (ix1 - ix0)) as u32;
                for iy in iy0..iy1 {
                    let row_off = iy * sw * channels;
                    for ix in ix0..ix1 {
                        let off = row_off + ix * channels;
                        r += u32::from(src[off]);
                        g += u32::from(src[off + 1]);
                        b += u32::from(src[off + 2]);
                    }
                }
                let half = count / 2;
                let doff = dst_row + dx * 3;
                out[doff] = ((r + half) / count) as u8;
                out[doff + 1] = ((g + half) / count) as u8;
                out[doff + 2] = ((b + half) / count) as u8;
            }
        }
    } else {
        // Precompute horizontal bilinear weights (fixed-point 0..=256) for silky subpixel crops.
        let max_x = (src_w - 1) as f64;
        let max_y = (src_h - 1) as f64;
        let mut x_lut: Vec<(usize, usize, u32)> = Vec::with_capacity(dst_w as usize);
        for dx in 0..dst_w {
            let fx = (crop.x0 + (dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = ((fx - x0 as f64) * 256.0).round() as u32;
            x_lut.push((x0 * channels, x1 * channels, tx));
        }

        for dy in 0..dst_h {
            let fy = (crop.y0 + (dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = ((fy - y0 as f64) * 256.0).round() as u32;
            let ity = 256 - ty;
            let row0 = y0 * sw * channels;
            let row1 = y1 * sw * channels;
            let dst_row = dy as usize * dst_w as usize * 3;

            for (dx, &(x0c, x1c, tx)) in x_lut.iter().enumerate() {
                let itx = 256 - tx;
                let o00 = row0 + x0c;
                let o10 = row0 + x1c;
                let o01 = row1 + x0c;
                let o11 = row1 + x1c;
                let doff = dst_row + dx * 3;
                for c in 0..3 {
                    let top = u32::from(src[o00 + c]) * itx + u32::from(src[o10 + c]) * tx;
                    let bot = u32::from(src[o01 + c]) * itx + u32::from(src[o11 + c]) * tx;
                    let v = (top * ity + bot * ty + 32768) >> 16;
                    out[doff + c] = v as u8;
                }
            }
        }
    }
    out
}

/// Blits an RGB24 buffer of exact size `(w, h)` into a canvas at `(dst_x, dst_y)`.
fn blit_rgb24_exact(canvas: &mut Canvas, src: &[u8], w: u32, h: u32, dst_x: u32, dst_y: u32) {
    canvas.blit_rgb8_resized(src, w, h, dst_x as i32, dst_y as i32, w, h);
}

/// Pre-rendered text header + layout template reused across all video frames so only the
/// per-frame `fNNNN  X.XXs` stamp is rasterized per frame.
pub struct AbVideoComposer {
    layout: AbLayout,
    base_canvas: Canvas,
    stamp_right_x: i32,
    stamp_y: i32,
    stamp_bg_x: i32,
    stamp_bg_w: i32,
}

impl AbVideoComposer {
    pub fn new(
        layout: AbLayout,
        old_label: &str,
        new_label: &str,
        follow_target: Option<&str>,
    ) -> Result<Self, Error> {
        let mut canvas = Canvas::new(layout.video_width, layout.video_height, COLOR_BG)?;

        // Top header strip: OLD <old_label> | NEW <new_label>   fNNNN  X.XXs
        canvas.fill_rect(
            0,
            0,
            layout.video_width as i32,
            layout.video_header_h as i32,
            COLOR_HEADER_BG,
        );
        // Subtle vertical divider between OLD and NEW.
        let div_x = layout.video_old_w as i32;
        canvas.fill_rect(
            div_x,
            0,
            layout.video_divider as i32,
            layout.video_height as i32,
            COLOR_DIVIDER,
        );

        let font_px = 14.0_f32;
        let text_y = 8;
        draw_text_pill(
            &mut canvas,
            8,
            6,
            "OLD",
            12.0,
            COLOR_TEXT_MAIN,
            COLOR_TAG_OLD_BG,
            None,
            6,
            3,
            true,
        );
        let max_old_chars = ((layout.video_old_w.saturating_sub(70)) / 9).max(8) as usize;
        let old_short = truncate_label(old_label, max_old_chars);
        draw_text(&mut canvas, 52, text_y, &old_short, font_px, COLOR_TEXT_MAIN, false);

        let new_x = (layout.video_old_w + layout.video_divider) as i32;
        draw_text_pill(
            &mut canvas,
            new_x + 8,
            6,
            "NEW",
            12.0,
            COLOR_TEXT_MAIN,
            COLOR_TAG_NEW_BG,
            None,
            6,
            3,
            true,
        );
        let stamp_reserve = 170_u32;
        let max_new_chars =
            ((layout.video_new_w.saturating_sub(70 + stamp_reserve)) / 9).max(8) as usize;
        let new_short = truncate_label(new_label, max_new_chars);
        draw_text(
            &mut canvas,
            new_x + 52,
            text_y,
            &new_short,
            font_px,
            COLOR_TEXT_MAIN,
            false,
        );

        if layout.follow {
            let bar_y = (layout.video_header_h + layout.video_panel_h) as i32;
            canvas.fill_rect(
                0,
                bar_y,
                layout.video_width as i32,
                layout.video_follow_bar_h as i32,
                COLOR_HEADER_BG,
            );
            let follow_lbl = match follow_target {
                Some(name) => format!("FOLLOW: {name}"),
                None => "FOLLOW".to_string(),
            };
            draw_text(
                &mut canvas,
                10,
                bar_y + 5,
                &follow_lbl,
                13.0,
                COLOR_ACCENT,
                true,
            );
            draw_text(
                &mut canvas,
                new_x + 10,
                bar_y + 5,
                &follow_lbl,
                13.0,
                COLOR_ACCENT,
                true,
            );
            // Redraw centre divider across the follow bar too.
            canvas.fill_rect(
                div_x,
                bar_y,
                layout.video_divider as i32,
                layout.video_follow_bar_h as i32,
                COLOR_DIVIDER,
            );
        }

        let stamp_right_x = layout.video_width as i32 - 10;
        let stamp_bg_w = 165;
        let stamp_bg_x = (layout.video_width as i32 - stamp_bg_w).max(0);

        Ok(Self {
            layout,
            base_canvas: canvas,
            stamp_right_x,
            stamp_y: 8,
            stamp_bg_x,
            stamp_bg_w,
        })
    }

    /// Composes one RGB24 video frame into a recycled or fresh buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn compose_frame(
        &mut self,
        frame_index: u32,
        second: f64,
        old_whole: &[u8],
        new_whole: &[u8],
        old_crop: Option<&[u8]>,
        new_crop: Option<&[u8]>,
        out_buf: &mut Vec<u8>,
    ) {
        let l = &self.layout;
        // Clear & redraw only the small right-aligned frame/time stamp.
        self.base_canvas.fill_rect(
            self.stamp_bg_x,
            0,
            self.stamp_bg_w,
            l.video_header_h as i32,
            COLOR_HEADER_BG,
        );
        let stamp = format!("f{frame_index:04}  {second:.2}s");
        draw_text_right(
            &mut self.base_canvas,
            self.stamp_right_x,
            self.stamp_y,
            &stamp,
            14.0,
            COLOR_ACCENT,
            true,
        );

        let top_y = l.video_header_h;
        let right_x = l.video_old_w + l.video_divider;
        blit_rgb24_exact(&mut self.base_canvas, old_whole, l.video_old_w, l.video_panel_h, 0, top_y);
        blit_rgb24_exact(&mut self.base_canvas, new_whole, l.video_new_w, l.video_panel_h, right_x, top_y);

        if l.follow
            && let (Some(oc), Some(nc)) = (old_crop, new_crop)
        {
            let bot_y = l.video_header_h + l.video_panel_h + l.video_follow_bar_h;
            blit_rgb24_exact(&mut self.base_canvas, oc, l.video_old_w, l.video_panel_h, 0, bot_y);
            blit_rgb24_exact(&mut self.base_canvas, nc, l.video_new_w, l.video_panel_h, right_x, bot_y);
        }

        let (pixels, _) = self.base_canvas.clone().into_pixels();
        out_buf.clear();
        out_buf.extend_from_slice(&pixels);
    }
}

/// One tile queued for the numbered A/B contact sheets.
#[derive(Debug, Clone)]
pub struct AbSheetTile {
    pub frame: u32,
    pub second: f64,
    pub old_whole: Vec<u8>,
    pub new_whole: Vec<u8>,
    pub old_crop: Option<Vec<u8>>,
    pub new_crop: Option<Vec<u8>>,
    pub mean_difference: f64,
}

/// Metadata for one generated A/B contact sheet page.
#[derive(Debug, Clone)]
pub struct AbSheetPage {
    pub page_index: usize,
    pub image: Image,
    pub frames: Vec<u32>,
}

/// Builds numbered contact sheets from `tiles`, keeping every side >= 320 px and marking the
/// `peak_frames` (top differing moments) with an amber border.
pub fn build_ab_sheets(
    layout: &AbLayout,
    tiles: &[AbSheetTile],
    old_label: &str,
    new_label: &str,
    follow_target: Option<&str>,
    peak_frames: &BTreeSet<u32>,
) -> Result<Vec<AbSheetPage>, Error> {
    if tiles.is_empty() {
        return Ok(Vec::new());
    }
    let per_sheet = layout.tiles_per_sheet.max(1);
    let total_pages = tiles.len().div_ceil(per_sheet);
    let pad = 12_u32;
    let header_h = 54_u32;
    let tw = layout.tile_width();
    let th = layout.tile_height();

    let mut pages = Vec::with_capacity(total_pages);
    for (page_idx, chunk) in tiles.chunks(per_sheet).enumerate() {
        let cols = layout.sheet_cols.min(chunk.len() as u32).max(1);
        let rows = (chunk.len() as u32).div_ceil(cols);
        let canvas_w = pad + cols * (tw + pad);
        let canvas_h = header_h + pad + rows * (th + pad);
        let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;

        // Top sheet banner
        canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);
        let title = match follow_target {
            Some(t) => format!("OLD: {old_label}  |  NEW: {new_label}  (follow: {t})"),
            None => format!("OLD: {old_label}  |  NEW: {new_label}"),
        };
        let max_title_w = canvas_w.saturating_sub(260);
        let mut title_px = 18.0_f32;
        while title_px > 12.0 && measure_text(&title, title_px, true).0 > max_title_w {
            title_px -= 1.0;
        }
        draw_text(&mut canvas, pad as i32, 16, &title, title_px, COLOR_TEXT_MAIN, true);
        let page_info = format!(
            "sheet {} / {}   ({} tiles)",
            page_idx + 1,
            total_pages,
            chunk.len()
        );
        draw_text_right(
            &mut canvas,
            (canvas_w - pad) as i32,
            19,
            &page_info,
            14.0,
            COLOR_TEXT_MUTED,
            false,
        );

        let mut page_frames = Vec::with_capacity(chunk.len());
        for (i, tile) in chunk.iter().enumerate() {
            let col = (i as u32) % cols;
            let row = (i as u32) / cols;
            let tx = pad + col * (tw + pad);
            let ty = header_h + pad + row * (th + pad);
            let is_peak = peak_frames.contains(&tile.frame);

            canvas.fill_rect(tx as i32, ty as i32, tw as i32, th as i32, COLOR_TILE_BG);
            canvas.stroke_rect_inside(
                tx as i32,
                ty as i32,
                tw as i32,
                th as i32,
                if is_peak { 3 } else { 1 },
                if is_peak { COLOR_PEAK_BORDER } else { COLOR_TILE_BORDER },
            );

            let ix_old = tx + layout.tile_border;
            let ix_new = ix_old + layout.tile_old_w + layout.tile_divider;
            let iy_top = ty + layout.tile_border;

            blit_rgb24_exact(
                &mut canvas,
                &tile.old_whole,
                layout.tile_old_w,
                layout.tile_panel_h,
                ix_old,
                iy_top,
            );
            blit_rgb24_exact(
                &mut canvas,
                &tile.new_whole,
                layout.tile_new_w,
                layout.tile_panel_h,
                ix_new,
                iy_top,
            );
            // Vertical divider between OLD and NEW inside tile
            let img_h = if layout.follow {
                layout.tile_panel_h * 2 + layout.tile_row_gap
            } else {
                layout.tile_panel_h
            };
            canvas.fill_rect(
                (ix_old + layout.tile_old_w) as i32,
                iy_top as i32,
                layout.tile_divider as i32,
                img_h as i32,
                COLOR_DIVIDER,
            );

            if layout.follow
                && let (Some(oc), Some(nc)) = (&tile.old_crop, &tile.new_crop)
            {
                let iy_bot = iy_top + layout.tile_panel_h + layout.tile_row_gap;
                blit_rgb24_exact(
                    &mut canvas,
                    oc,
                    layout.tile_old_w,
                    layout.tile_panel_h,
                    ix_old,
                    iy_bot,
                );
                blit_rgb24_exact(
                    &mut canvas,
                    nc,
                    layout.tile_new_w,
                    layout.tile_panel_h,
                    ix_new,
                    iy_bot,
                );
                canvas.fill_rect(
                    ix_old as i32,
                    (iy_top + layout.tile_panel_h) as i32,
                    (layout.tile_old_w + layout.tile_divider + layout.tile_new_w) as i32,
                    layout.tile_row_gap as i32,
                    COLOR_DIVIDER,
                );
            }

            // Small caption strip below image
            let cap_y = (iy_top + img_h + 6) as i32;
            let lbl = format!("f{:04}  {:.2}s", tile.frame, tile.second);
            draw_text(
                &mut canvas,
                (ix_old + 4) as i32,
                cap_y,
                &lbl,
                13.0,
                if is_peak { COLOR_ACCENT } else { COLOR_TEXT_MAIN },
                true,
            );
            let diff_lbl = if is_peak {
                format!("OLD | NEW   DIFF {:.3} *", tile.mean_difference)
            } else {
                format!("OLD | NEW   diff {:.3}", tile.mean_difference)
            };
            draw_text_right(
                &mut canvas,
                (ix_new + layout.tile_new_w - 4) as i32,
                cap_y,
                &diff_lbl,
                12.0,
                if is_peak { COLOR_ACCENT } else { COLOR_TEXT_MUTED },
                is_peak,
            );

            page_frames.push(tile.frame);
        }

        pages.push(AbSheetPage {
            page_index: page_idx + 1,
            image: canvas.into_image()?,
            frames: page_frames,
        });
    }

    Ok(pages)
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let tail: String = chars[chars.len() - keep..].iter().collect();
    format!("...{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_fits_by_height_without_stretching_and_keeps_sides_at_least_320() {
        // Portrait 9:16 vs landscape 16:9
        let l = AbLayout::compute([1080, 1920], [1920, 1080], false).unwrap();
        assert_eq!(l.video_width % 2, 0);
        assert_eq!(l.video_height % 2, 0);
        let old_ratio = l.video_old_w as f64 / l.video_panel_h as f64;
        let new_ratio = l.video_new_w as f64 / l.video_panel_h as f64;
        assert!((old_ratio - 9.0 / 16.0).abs() < 0.02, "old_ratio={old_ratio}");
        assert!((new_ratio - 16.0 / 9.0).abs() < 0.02, "new_ratio={new_ratio}");
        assert!(l.tile_old_w >= MIN_TILE_SIDE_PX);
        assert!(l.tile_new_w >= MIN_TILE_SIDE_PX);

        // Landscape 16:9 vs 16:9 with --follow
        let lf = AbLayout::compute([1920, 1080], [1920, 1080], true).unwrap();
        assert_eq!(lf.video_width % 2, 0);
        assert_eq!(lf.video_height % 2, 0);
        assert_eq!(lf.video_old_w, lf.video_new_w);
        assert!(lf.tile_old_w >= MIN_TILE_SIDE_PX);
        assert!(lf.tile_new_w >= MIN_TILE_SIDE_PX);
    }

    #[test]
    fn follow_track_smooths_jitter_and_keeps_one_size() {
        let mut boxes = Vec::new();
        for i in 0..40 {
            let jitter = if i % 2 == 0 { 0.02 } else { -0.02 };
            let cx = 0.5 + jitter;
            let cy = 0.55;
            boxes.push(Some([cx - 0.05, cy - 0.12, cx + 0.05, cy + 0.12]));
        }
        let track = FollowCropTrack::from_screen_boxes("hero", &boxes, [1920, 1080], 1.55, 4.0);
        // Constant crop size across all frames
        let r0 = track.rect_for(0, 1920, 1080, 16.0 / 9.0);
        let r20 = track.rect_for(20, 1920, 1080, 16.0 / 9.0);
        assert!((r0.width - r20.width).abs() < 1e-6);
        assert!((r0.height - r20.height).abs() < 1e-6);
        // Jitter in centre is damped strongly
        let max_dev = track
            .centers_h
            .iter()
            .map(|c| c[0].abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dev < 0.01, "expected smooth centre, max_dev={max_dev}");
    }

    #[test]
    fn top_most_different_ranks_descending() {
        let metrics = vec![
            AbFrameMetric { frame: 0, second: 0.0, mean_difference: 0.01, max_difference: 0.1 },
            AbFrameMetric { frame: 1, second: 0.04, mean_difference: 0.25, max_difference: 0.8 },
            AbFrameMetric { frame: 2, second: 0.08, mean_difference: 0.05, max_difference: 0.2 },
            AbFrameMetric { frame: 3, second: 0.12, mean_difference: 0.40, max_difference: 0.9 },
            AbFrameMetric { frame: 4, second: 0.16, mean_difference: 0.15, max_difference: 0.5 },
            AbFrameMetric { frame: 5, second: 0.20, mean_difference: 0.30, max_difference: 0.7 },
        ];
        let top = top_most_different(&metrics, 5);
        let frames: Vec<u32> = top.iter().map(|m| m.frame).collect();
        assert_eq!(frames, vec![3, 5, 1, 4, 2]);
    }
}
