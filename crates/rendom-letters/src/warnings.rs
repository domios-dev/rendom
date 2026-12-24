//! Two legibility warnings for lettering in a scene:
//!
//! 1. [`check_framing`]: finds words or parts of words outside the camera frame or its safe edge
//!    for a given camera and moment.
//! 2. [`check_contrast`]: finds words that are too weak against their local background ground,
//!    measured from a rendered picture and the word mask.

use crate::error::refused;
use crate::setting::{LayoutText, PlacedWord};
use rendom_core::math::{Turn, Vec3, add, rotate, turn_around};
use rendom_core::{Camera, Error, Tick};
use rendom_image::{Image, PixelBuffer};
use serde::{Deserialize, Serialize};

/// Placement of a lettering object in the 3D scene (world space, metres, Z up).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LetteringPlacement {
    /// Middle of the lettering object in the world, in metres (same as `Object::at`).
    pub at: Vec3,
    /// Orientation from object space (X right, Z up, Y depth) to world space.
    pub turn: Turn,
    /// Full thickness along object Y in metres (`0.0` for a flat sign).
    pub thickness: f32,
}

impl LetteringPlacement {
    /// Upright lettering centered at `at` with yaw around Z in degrees and full `thickness` in metres.
    pub fn upright(at: Vec3, yaw_deg: f32, thickness: f32) -> Self {
        Self {
            at,
            turn: turn_around([0.0, 0.0, 1.0], yaw_deg.to_radians()),
            thickness: thickness.max(0.0),
        }
    }

    /// Transforms an object-space point `[x, y, z]` into world space.
    pub fn to_world(&self, local: Vec3) -> Vec3 {
        add(self.at, rotate(self.turn, local))
    }
}

/// Severity of a framing warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FramingSeverity {
    /// Word lies inside the frame and inside the safe edge.
    Ok,
    /// Word stays inside the frame but crosses into the unsafe outer border.
    OutsideSafeEdge,
    /// Word (or part of it) is cut off outside the frame or behind the camera.
    OutsideFrame,
}

/// Which frame edges a word violates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameEdge {
    Left,
    Right,
    Top,
    Bottom,
    BehindCamera,
}

/// One framing warning for a specific word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordFramingWarning {
    /// Word index in the laid-out text.
    pub word_index: u32,
    /// Line index (0 = top line).
    pub line: u32,
    /// Text of the word.
    pub word: String,
    /// `outside_frame` or `outside_safe_edge`.
    pub severity: FramingSeverity,
    /// Violated edges.
    pub edges: Vec<FrameEdge>,
    /// Projected screen box `[min_x, min_y, max_x, max_y]` in `[0, 1]` frame coordinates
    /// (`None` if every corner lies behind the camera).
    pub screen_box: Option<[f32; 4]>,
    /// Maximum overshoot past the violated limit, in percent of frame width/height.
    pub overshoot_percent: f32,
    /// Plain-language warning sentence.
    pub message: String,
}

/// Complete framing check answer for one camera and moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FramingReport {
    /// Moment this check applies to.
    pub tick: i64,
    /// Safe-edge margin as a fraction of frame width and height (e.g. `0.05` = 5%).
    pub safe_margin: f32,
    /// Overall worst severity across all words.
    pub severity: FramingSeverity,
    /// Overall projected screen box of the whole text block.
    pub text_screen_box: Option<[f32; 4]>,
    /// Per-word warnings (empty when every word is inside the safe edge).
    pub warnings: Vec<WordFramingWarning>,
}

impl FramingReport {
    /// `true` if any word or part of a word is cut off outside the frame.
    pub fn has_cutoff(&self) -> bool {
        self.severity == FramingSeverity::OutsideFrame
    }

    /// `true` if any word crosses the safe edge or the frame edge.
    pub fn has_warning(&self) -> bool {
        self.severity != FramingSeverity::Ok
    }
}

/// Checks whether any word (or part of a word) lies outside the camera frame or its safe edge
/// at `moment`.
///
/// Uses each word's exact ink bounding box (front and back faces for solid letters) projected
/// through [`Camera::screen`], so a word cut off at the edge is found and a word just inside
/// the edge is not falsely flagged.
pub fn check_framing(
    layout: &LayoutText,
    placement: &LetteringPlacement,
    camera: &Camera,
    frame_size: [u32; 2],
    safe_margin: f32,
    moment: Tick,
) -> FramingReport {
    let aspect = (frame_size[0] as f32 / frame_size[1].max(1) as f32).max(1e-4);
    let safe = safe_margin.clamp(0.0, 0.45);
    let half_y = 0.5 * placement.thickness;

    let mut warnings = Vec::new();
    let mut worst = FramingSeverity::Ok;
    let mut overall_box: Option<[f32; 4]> = None;

    for word in &layout.words {
        let proj = project_box(word.bounds, half_y, placement, camera, aspect);
        if let Some(sb) = proj.screen_box {
            overall_box = Some(match overall_box {
                Some(prev) => [
                    prev[0].min(sb[0]),
                    prev[1].min(sb[1]),
                    prev[2].max(sb[2]),
                    prev[3].max(sb[3]),
                ],
                None => sb,
            });
        }
        if let Some(warn) = judge_word_projection(word, &proj, safe) {
            if warn.severity == FramingSeverity::OutsideFrame
                || (warn.severity == FramingSeverity::OutsideSafeEdge
                    && worst == FramingSeverity::Ok)
            {
                worst = warn.severity;
            }
            warnings.push(warn);
        }
    }

    FramingReport {
        tick: moment.0,
        safe_margin: safe,
        severity: worst,
        text_screen_box: overall_box,
        warnings,
    }
}

struct BoxProjection {
    any_behind: bool,
    screen_box: Option<[f32; 4]>,
}

fn project_box(
    b: [f32; 4],
    half_y: f32,
    placement: &LetteringPlacement,
    camera: &Camera,
    aspect: f32,
) -> BoxProjection {
    let xs = [b[0], b[2]];
    let zs = [b[1], b[3]];
    let ys: &[f32] = if half_y > 1e-6 {
        &[-half_y, half_y]
    } else {
        &[0.0]
    };

    let mut any_behind = false;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any_visible = false;

    for &x in &xs {
        for &y in ys {
            for &z in &zs {
                let world = placement.to_world([x, y, z]);
                match camera.screen(world, aspect) {
                    Some(([sx, sy], _depth)) => {
                        min_x = min_x.min(sx);
                        min_y = min_y.min(sy);
                        max_x = max_x.max(sx);
                        max_y = max_y.max(sy);
                        any_visible = true;
                    }
                    None => any_behind = true,
                }
            }
        }
    }

    BoxProjection {
        any_behind,
        screen_box: any_visible.then_some([min_x, min_y, max_x, max_y]),
    }
}

fn judge_word_projection(
    word: &PlacedWord,
    proj: &BoxProjection,
    safe: f32,
) -> Option<WordFramingWarning> {
    let mut outside_edges = Vec::new();
    let mut safe_edges = Vec::new();
    let mut frame_overshoot = 0.0f32;
    let mut safe_overshoot = 0.0f32;

    if proj.any_behind {
        outside_edges.push(FrameEdge::BehindCamera);
        frame_overshoot = 100.0;
    }

    if let Some([min_x, min_y, max_x, max_y]) = proj.screen_box {
        // Strict frame edges [0, 1].
        if min_x < 0.0 {
            outside_edges.push(FrameEdge::Left);
            frame_overshoot = frame_overshoot.max(-min_x * 100.0);
        }
        if max_x > 1.0 {
            outside_edges.push(FrameEdge::Right);
            frame_overshoot = frame_overshoot.max((max_x - 1.0) * 100.0);
        }
        if min_y < 0.0 {
            outside_edges.push(FrameEdge::Top);
            frame_overshoot = frame_overshoot.max(-min_y * 100.0);
        }
        if max_y > 1.0 {
            outside_edges.push(FrameEdge::Bottom);
            frame_overshoot = frame_overshoot.max((max_y - 1.0) * 100.0);
        }

        // Safe-title edges [safe, 1 - safe].
        if safe > 0.0 {
            if min_x < safe {
                safe_edges.push(FrameEdge::Left);
                safe_overshoot = safe_overshoot.max((safe - min_x) * 100.0);
            }
            if max_x > 1.0 - safe {
                safe_edges.push(FrameEdge::Right);
                safe_overshoot = safe_overshoot.max((max_x - (1.0 - safe)) * 100.0);
            }
            if min_y < safe {
                safe_edges.push(FrameEdge::Top);
                safe_overshoot = safe_overshoot.max((safe - min_y) * 100.0);
            }
            if max_y > 1.0 - safe {
                safe_edges.push(FrameEdge::Bottom);
                safe_overshoot = safe_overshoot.max((max_y - (1.0 - safe)) * 100.0);
            }
        }
    }

    if !outside_edges.is_empty() {
        let edge_names = format_edges(&outside_edges);
        return Some(WordFramingWarning {
            word_index: word.index,
            line: word.line,
            word: word.text.clone(),
            severity: FramingSeverity::OutsideFrame,
            edges: outside_edges,
            screen_box: proj.screen_box,
            overshoot_percent: frame_overshoot,
            message: format!(
                "word \"{}\" on line {} is cut off past the {} frame edge ({:.1}% outside)",
                word.text,
                word.line + 1,
                edge_names,
                frame_overshoot
            ),
        });
    }

    if !safe_edges.is_empty() {
        let edge_names = format_edges(&safe_edges);
        return Some(WordFramingWarning {
            word_index: word.index,
            line: word.line,
            word: word.text.clone(),
            severity: FramingSeverity::OutsideSafeEdge,
            edges: safe_edges,
            screen_box: proj.screen_box,
            overshoot_percent: safe_overshoot,
            message: format!(
                "word \"{}\" on line {} crosses the {:.0}% {} safe edge ({:.1}% into margin)",
                word.text,
                word.line + 1,
                safe * 100.0,
                edge_names,
                safe_overshoot
            ),
        });
    }

    None
}

fn format_edges(edges: &[FrameEdge]) -> String {
    edges
        .iter()
        .map(|e| match e {
            FrameEdge::Left => "left",
            FrameEdge::Right => "right",
            FrameEdge::Top => "top",
            FrameEdge::Bottom => "bottom",
            FrameEdge::BehindCamera => "behind-camera",
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Thresholds for judging whether words are too weak against their local ground.
///
/// Calibrated on the 8-mix picture calibration sheet (`films/letters/`):
/// - Large display lettering over a clean or mildly textured ground stays comfortably legible
///   down to a WCAG luminance contrast ratio of `3.0:1` AND perceptual lightness separation
///   `|ΔL*| >= 24.0` (CIE L* on `0..=100`).
/// - When either global contrast falls below `min_contrast_ratio` / `min_lightness_delta`, or
///   when a significant share of the letters sits over a matching patch of ground (20th-percentile
///   local contrast below `min_local_contrast_ratio`), the warning fires.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContrastConfig {
    /// Minimum overall WCAG relative-luminance contrast ratio `(L_hi + 0.05) / (L_lo + 0.05)`.
    pub min_contrast_ratio: f32,
    /// Minimum perceptual CIE `L*` difference (`0..=100`) between word strokes and surrounding ground.
    pub min_lightness_delta: f32,
    /// Minimum 20th-percentile local contrast ratio across horizontal word segments (catches words
    /// partly lost against a bright cloud or dark shadow patch).
    pub min_local_contrast_ratio: f32,
    /// Inner radius in pixels to skip right beside the word mask (avoids antialiased fringe/glow).
    pub halo_skip_px: u32,
    /// Outer radius in pixels of the surrounding ground sampling ring.
    pub ground_ring_px: u32,
}

impl Default for ContrastConfig {
    fn default() -> Self {
        Self {
            min_contrast_ratio: 3.0,
            min_lightness_delta: 24.0,
            min_local_contrast_ratio: 2.2,
            halo_skip_px: 3,
            ground_ring_px: 14,
        }
    }
}

/// Quantitative contrast diagnosis for words against their ground.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContrastReport {
    /// `true` when the words are too weak against the ground.
    pub too_weak: bool,
    /// Mean relative luminance (`0..=1`, linear display Rec.709) of word core pixels.
    pub word_luminance: f32,
    /// Mean relative luminance (`0..=1`, linear display Rec.709) of the local surrounding ground.
    pub ground_luminance: f32,
    /// Overall WCAG luminance contrast ratio `(max + 0.05) / (min + 0.05)`.
    pub contrast_ratio: f32,
    /// Perceptual CIE `|ΔL*|` (`0..=100`) between word and local ground.
    pub lightness_delta: f32,
    /// 20th-percentile local tile contrast ratio (catches partial loss against clouds/highlights).
    pub local_p20_contrast_ratio: f32,
    /// Number of word core pixels measured.
    pub word_pixels: usize,
    /// Number of surrounding ground pixels measured.
    pub ground_pixels: usize,
    /// Plain-language summary of the verdict.
    pub message: String,
}

/// Judges whether words are too weak against the ground from a rendered colour picture and a
/// single-channel mask of the words (same width and height; mask values in `[0, 1]`).
pub fn check_contrast(
    picture: &Image,
    mask: &Image,
    config: ContrastConfig,
) -> Result<ContrastReport, Error> {
    if picture.size() != mask.size() {
        return Err(refused(
            "letters.invalid_mask",
            format!(
                "picture size {} does not match mask size {}",
                picture.size(),
                mask.size()
            ),
            "pass a word mask rendered at the exact same width and height as the picture",
        ));
    }
    let w = picture.width() as usize;
    let h = picture.height() as usize;
    let mask_vals = extract_mask_f32(mask)?;
    // Use display-referred sRGB converted to clamped [0, 1] linear light so both SDR PNGs and
    // HDR linear renders produce consistent perceptual contrast numbers.
    let srgb = picture.to_srgb_rgb_f32().map_err(|err| {
        refused(
            "letters.invalid_picture",
            format!("cannot read picture colour channels: {err}"),
            "pass an RGB or RGBA colour image",
        )
    })?;

    let mut lum = Vec::with_capacity(w * h);
    for [r, g, b] in srgb {
        let lr = rendom_image::srgb_to_linear(r.clamp(0.0, 1.0));
        let lg = rendom_image::srgb_to_linear(g.clamp(0.0, 1.0));
        let lb = rendom_image::srgb_to_linear(b.clamp(0.0, 1.0));
        lum.push((0.2126 * lr + 0.7152 * lg + 0.0722 * lb).clamp(0.0, 1.0));
    }

    // Build exact binary word core (`mask >= 0.5`) and dilated rings via fast 2-pass Chebyshev EDT
    // (exact L_inf distance transform in O(w*h) so large 1080x1920 frames run in milliseconds).
    let mut dist_to_word = vec![u32::MAX / 4; w * h];
    let mut word_sum = 0.0f64;
    let mut word_count = 0usize;
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if mask_vals[idx] >= 0.5 {
                dist_to_word[idx] = 0;
                word_sum += lum[idx] as f64;
                word_count += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            } else if mask_vals[idx] > 0.05 {
                // Antialiased edge: close to word, excluded from pure ground ring.
                dist_to_word[idx] = 1;
            }
        }
    }

    if word_count == 0 {
        return Err(refused(
            "letters.empty_mask",
            "word mask has no covered pixels (all values < 0.5)".to_owned(),
            "check that the words are visible in the mask before running check_contrast",
        ));
    }

    // 2-pass chessboard distance transform from word pixels.
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut d = dist_to_word[idx];
            if x > 0 {
                d = d.min(dist_to_word[idx - 1] + 1);
            }
            if y > 0 {
                d = d.min(dist_to_word[idx - w] + 1);
                if x > 0 {
                    d = d.min(dist_to_word[idx - w - 1] + 1);
                }
                if x + 1 < w {
                    d = d.min(dist_to_word[idx - w + 1] + 1);
                }
            }
            dist_to_word[idx] = d;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            let mut d = dist_to_word[idx];
            if x + 1 < w {
                d = d.min(dist_to_word[idx + 1] + 1);
            }
            if y + 1 < h {
                d = d.min(dist_to_word[idx + w] + 1);
                if x > 0 {
                    d = d.min(dist_to_word[idx + w - 1] + 1);
                }
                if x + 1 < w {
                    d = d.min(dist_to_word[idx + w + 1] + 1);
                }
            }
            dist_to_word[idx] = d;
        }
    }

    let inner = config.halo_skip_px.max(1);
    let outer = config.ground_ring_px.max(inner + 2);
    let mut ground_sum = 0.0f64;
    let mut ground_count = 0usize;
    for idx in 0..(w * h) {
        let d = dist_to_word[idx];
        if d > inner && d <= outer && mask_vals[idx] <= 0.05 {
            ground_sum += lum[idx] as f64;
            ground_count += 1;
        }
    }

    if ground_count == 0 {
        // Fallback if the mask fills the entire image: measure all non-word pixels.
        for idx in 0..(w * h) {
            if mask_vals[idx] <= 0.05 {
                ground_sum += lum[idx] as f64;
                ground_count += 1;
            }
        }
    }
    if ground_count == 0 {
        return Err(refused(
            "letters.empty_ground",
            "word mask covers the entire picture with no ground pixels left to compare".to_owned(),
            "check the word mask",
        ));
    }

    let word_lum = (word_sum / word_count as f64) as f32;
    let ground_lum = (ground_sum / ground_count as f64) as f32;
    let contrast_ratio = wcag_ratio(word_lum, ground_lum);
    let lightness_delta = (cie_l_star(word_lum) - cie_l_star(ground_lum)).abs();

    // Measure local contrast across a grid of tiles over the word's bounding box so a word partly
    // buried in a bright cloud or dark shadow patch is caught even if its other end is strong.
    let tile = ((max_y - min_y + 1).max(max_x - min_x + 1) / 6).clamp(16, 128);
    let mut local_ratios = Vec::new();
    let mut ty = min_y;
    while ty <= max_y {
        let y_end = (ty + tile).min(h);
        let mut tx = min_x;
        while tx <= max_x {
            let x_end = (tx + tile).min(w);
            let mut ws = 0.0f64;
            let mut wc = 0usize;
            let mut gs = 0.0f64;
            let mut gc = 0usize;
            for y in ty..y_end {
                for x in tx..x_end {
                    let idx = y * w + x;
                    if mask_vals[idx] >= 0.5 {
                        ws += lum[idx] as f64;
                        wc += 1;
                    } else if dist_to_word[idx] > inner
                        && dist_to_word[idx] <= outer
                        && mask_vals[idx] <= 0.05
                    {
                        gs += lum[idx] as f64;
                        gc += 1;
                    }
                }
            }
            if wc >= 12 && gc >= 12 {
                local_ratios.push(wcag_ratio((ws / wc as f64) as f32, (gs / gc as f64) as f32));
            }
            tx += tile;
        }
        ty += tile;
    }

    local_ratios.sort_by(f32::total_cmp);
    let local_p20 = if local_ratios.is_empty() {
        contrast_ratio
    } else {
        let idx = ((local_ratios.len() as f32 * 0.20).floor() as usize)
            .min(local_ratios.len() - 1);
        local_ratios[idx]
    };

    let too_weak = contrast_ratio < config.min_contrast_ratio
        || lightness_delta < config.min_lightness_delta
        || local_p20 < config.min_local_contrast_ratio;

    let message = if too_weak {
        format!(
            "words are too weak against the ground (contrast {:.2}:1, |ΔL*| {:.1}, local p20 {:.2}:1; \
             minimum {:.2}:1 / |ΔL*| {:.0} / local {:.2}:1)",
            contrast_ratio,
            lightness_delta,
            local_p20,
            config.min_contrast_ratio,
            config.min_lightness_delta,
            config.min_local_contrast_ratio,
        )
    } else {
        format!(
            "words read clearly against the ground (contrast {:.2}:1, |ΔL*| {:.1}, local p20 {:.2}:1)",
            contrast_ratio, lightness_delta, local_p20,
        )
    };

    Ok(ContrastReport {
        too_weak,
        word_luminance: word_lum,
        ground_luminance: ground_lum,
        contrast_ratio,
        lightness_delta,
        local_p20_contrast_ratio: local_p20,
        word_pixels: word_count,
        ground_pixels: ground_count,
        message,
    })
}

fn extract_mask_f32(mask: &Image) -> Result<Vec<f32>, Error> {
    if mask.format().channels() != 1 {
        return Err(refused(
            "letters.invalid_mask",
            format!(
                "word mask must have 1 channel (R8, R16, R16F, or R32F); got {:?}",
                mask.format()
            ),
            "pass a single-channel coverage mask",
        ));
    }
    Ok(match mask.pixels() {
        PixelBuffer::U8(v) => v.iter().map(|&x| x as f32 / 255.0).collect(),
        PixelBuffer::U16(v) => v.iter().map(|&x| x as f32 / 65535.0).collect(),
        PixelBuffer::F16(v) => v.iter().map(|x| x.to_f32().clamp(0.0, 1.0)).collect(),
        PixelBuffer::F32(v) => v.iter().map(|&x| x.clamp(0.0, 1.0)).collect(),
        PixelBuffer::U32(_) => {
            return Err(refused(
                "letters.invalid_mask",
                "u32 integer image is not a coverage mask".to_owned(),
                "pass an R8, R16, R16F, or R32F mask",
            ));
        }
    })
}

#[inline]
fn wcag_ratio(l1: f32, l2: f32) -> f32 {
    let hi = l1.max(l2);
    let lo = l1.min(l2);
    (hi + 0.05) / (lo + 0.05)
}

#[inline]
fn cie_l_star(y: f32) -> f32 {
    let y = y.clamp(0.0, 1.0);
    if y <= 216.0 / 24389.0 {
        y * (24389.0 / 27.0)
    } else {
        116.0 * y.cbrt() - 16.0
    }
}
