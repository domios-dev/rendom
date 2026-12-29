//! Reshaped-scene new-edge border inspection (`rendom scene check --edges`).
//!
//! When an old scene (e.g. `9:16`) is opened in a new shape (e.g. `16:9`), inspects the newly
//! exposed border strips (left/right or top/bottom) for empty flat-colour void without geometry or
//! cut edges of named set pieces, while never raising false alarms for sky that is meant.

use crate::canvas::{Canvas, RectPx, Rgb, image_to_srgb_rgb8_bytes};
use crate::font::{draw_text, draw_text_pill, draw_text_right};
use rendom_core::{Error, Failure};
use rendom_image::{Image, PixelFormat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const COLOR_BG: Rgb = [18, 21, 27];
const COLOR_HEADER_BG: Rgb = [12, 15, 20];
const COLOR_TILE_BG: Rgb = [26, 31, 40];
const COLOR_TILE_BORDER: Rgb = [68, 78, 94];
const COLOR_WARN_BORDER: Rgb = [235, 92, 72];
const COLOR_OLD_FRAME_LINE: Rgb = [245, 184, 65];
const COLOR_TEXT_MAIN: Rgb = [240, 244, 250];
const COLOR_TEXT_MUTED: Rgb = [164, 176, 194];
const COLOR_BADGE_BG: Rgb = [215, 68, 54];
const COLOR_BADGE_FG: Rgb = [250, 250, 252];

/// Picture shape aspect ratio (width : height).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AspectShape {
    pub width: f64,
    pub height: f64,
}

impl AspectShape {
    /// Parses `"9:16"`, `"16:9"`, `"4:3"`, `"1080x1920"`, or a positive decimal aspect ratio.
    pub fn parse(raw: &str) -> Result<Self, Error> {
        let trimmed = raw.trim();
        let parsed = if let Some((a, b)) = trimmed.split_once(':') {
            let w: f64 = a.trim().parse().ok().unwrap_or(0.0);
            let h: f64 = b.trim().parse().ok().unwrap_or(0.0);
            (w, h)
        } else if let Some((a, b)) = trimmed.split_once(['x', 'X']) {
            let w: f64 = a.trim().parse().ok().unwrap_or(0.0);
            let h: f64 = b.trim().parse().ok().unwrap_or(0.0);
            (w, h)
        } else {
            let r: f64 = trimmed.parse().ok().unwrap_or(0.0);
            (r, 1.0)
        };
        if !parsed.0.is_finite() || !parsed.1.is_finite() || parsed.0 <= 0.0 || parsed.1 <= 0.0 {
            return Err(Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid shape \"{raw}\""),
                "write a shape like 9:16, 16:9, 4:3, or 1080x1920",
            ));
        }
        Ok(Self {
            width: parsed.0,
            height: parsed.1,
        })
    }

    /// Infers the likely previous shape when opening a scene without an explicit `--old-shape`.
    pub fn default_old_for(new_frame: [u32; 2]) -> Self {
        if new_frame[0] > new_frame[1] {
            Self { width: 9.0, height: 16.0 }
        } else if new_frame[1] > new_frame[0] {
            Self { width: 16.0, height: 9.0 }
        } else {
            Self { width: 1.0, height: 1.0 }
        }
    }

    pub fn ratio(self) -> f64 {
        self.width / self.height
    }

    pub fn label(self) -> String {
        if (self.width - self.width.round()).abs() < 1e-6
            && (self.height - self.height.round()).abs() < 1e-6
        {
            format!("{}:{}", self.width.round() as u32, self.height.round() as u32)
        } else {
            format!("{:.2}:1", self.ratio())
        }
    }
}

/// Which new border strip of the reshaped picture was checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSide {
    Left,
    Right,
    Top,
    Bottom,
}

impl EdgeSide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }
}

/// What fault was found in a newly exposed border strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeFaultKind {
    /// Flat empty void without geometry (not meant sky).
    Empty,
    /// Geometry of a named object ends inside the newly exposed strip.
    Cut,
}

/// Pixel rectangle of one newly exposed border strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeStrip {
    pub side: EdgeSide,
    pub rect: RectPx,
}

/// Partition of a reshaped frame into its old interior and newly exposed border strips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeZones {
    pub old_interior: RectPx,
    pub strips: Vec<EdgeStrip>,
}

/// Computes the newly exposed border strips when moving from `old_shape` to `(width, height)`.
pub fn compute_edge_zones(old_shape: AspectShape, width: u32, height: u32) -> EdgeZones {
    let w = width.max(1);
    let h = height.max(1);
    let new_ratio = w as f64 / h as f64;
    let old_ratio = old_shape.ratio();

    if new_ratio > old_ratio * 1.03 {
        // Wider picture: new left and right border strips.
        let keep_frac = (old_ratio / new_ratio).clamp(0.05, 0.96);
        let strip_w = (((1.0 - keep_frac) * 0.5 * w as f64).round() as u32).clamp(2, w / 2);
        let inner_w = w.saturating_sub(2 * strip_w).max(1);
        EdgeZones {
            old_interior: RectPx::new(strip_w, 0, inner_w, h),
            strips: vec![
                EdgeStrip {
                    side: EdgeSide::Left,
                    rect: RectPx::new(0, 0, strip_w, h),
                },
                EdgeStrip {
                    side: EdgeSide::Right,
                    rect: RectPx::new(w - strip_w, 0, strip_w, h),
                },
            ],
        }
    } else if old_ratio > new_ratio * 1.03 {
        // Taller picture: new top and bottom border strips.
        let keep_frac = (new_ratio / old_ratio).clamp(0.05, 0.96);
        let strip_h = (((1.0 - keep_frac) * 0.5 * h as f64).round() as u32).clamp(2, h / 2);
        let inner_h = h.saturating_sub(2 * strip_h).max(1);
        EdgeZones {
            old_interior: RectPx::new(0, strip_h, w, inner_h),
            strips: vec![
                EdgeStrip {
                    side: EdgeSide::Top,
                    rect: RectPx::new(0, 0, w, strip_h),
                },
                EdgeStrip {
                    side: EdgeSide::Bottom,
                    rect: RectPx::new(0, h - strip_h, w, strip_h),
                },
            ],
        }
    } else {
        // Same shape: check outer 12% strips on all four sides.
        let sw = ((w as f64 * 0.12).round() as u32).clamp(2, w / 3);
        let sh = ((h as f64 * 0.12).round() as u32).clamp(2, h / 3);
        EdgeZones {
            old_interior: RectPx::new(sw, sh, w.saturating_sub(2 * sw).max(1), h.saturating_sub(2 * sh).max(1)),
            strips: vec![
                EdgeStrip { side: EdgeSide::Left, rect: RectPx::new(0, 0, sw, h) },
                EdgeStrip { side: EdgeSide::Right, rect: RectPx::new(w - sw, 0, sw, h) },
                EdgeStrip { side: EdgeSide::Top, rect: RectPx::new(0, 0, w, sh) },
                EdgeStrip { side: EdgeSide::Bottom, rect: RectPx::new(0, h - sh, w, sh) },
            ],
        }
    }
}

/// One finding detected on one border strip of a single frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeStripFinding {
    pub frame: u32,
    pub second: f64,
    pub side: EdgeSide,
    pub what: EdgeFaultKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    /// Share of the border strip that is empty/flat void (`0.0..=1.0`).
    pub empty_share: f64,
    /// Fraction of the outer picture edge touched by empty void (`0.0..=1.0`).
    pub outer_edge_empty_share: f64,
}

/// Merged consecutive range of frames sharing a border finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeRangeFinding {
    pub start_frame: u32,
    pub end_frame: u32,
    pub range: String,
    pub side: EdgeSide,
    pub what: EdgeFaultKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    pub worst_frame: u32,
    pub max_empty_share: f64,
}

/// Inputs for analyzing one rendered frame's new border strips.
pub struct EdgeFrameInput<'a> {
    pub frame: u32,
    pub second: f64,
    pub color: &'a Image,
    pub ids: Option<&'a Image>,
    pub id_names: &'a BTreeMap<u32, String>,
    /// Camera horizon row as fraction of picture height (`0.0` top .. `1.0` bottom).
    pub horizon_y_frac: Option<f64>,
    /// True when the scene defines a visible `light.sky` (above-horizon sky is intentional).
    pub has_visible_sky: bool,
}

/// Analyzes one frame's newly exposed border strips for empty void and cut set edges.
pub fn analyze_edge_frame(
    input: &EdgeFrameInput<'_>,
    zones: &EdgeZones,
) -> Result<Vec<EdgeStripFinding>, Error> {
    let (w, h, rgb) = image_to_srgb_rgb8_bytes(input.color)?;
    let obj_ids = extract_object_ids(input.ids, w, h);
    let wu = w as usize;
    let hu = h as usize;

    let horizon_row: f64 = input
        .horizon_y_frac
        .filter(|v| v.is_finite())
        .map_or(hu as f64 * 0.5, |f| f * hu as f64);

    // Measure old-interior characteristics: where sky exists and how dark the interior is.
    let inner = zones.old_interior;
    let mut inner_sky_row = vec![0.0_f64; hu];
    let mut inner_flat_dark = 0usize;
    let mut inner_total = 0usize;
    let mut inner_luma_sum = 0.0_f64;

    for y in inner.y as usize..(inner.bottom() as usize).min(hu) {
        let mut row_sky = 0usize;
        let mut row_n = 0usize;
        for x in inner.x as usize..(inner.right() as usize).min(wu) {
            let idx = y * wu + x;
            let luma = px_luma(&rgb[idx * 3..idx * 3 + 3]);
            inner_luma_sum += luma;
            if luma < 0.032 {
                inner_flat_dark += 1;
            }
            if let Some(ids) = &obj_ids
                && ids[idx] == 0
            {
                row_sky += 1;
            }
            row_n += 1;
            inner_total += 1;
        }
        if row_n > 0 {
            inner_sky_row[y] = row_sky as f64 / row_n as f64;
        }
    }

    // Smooth per-row interior sky share vertically over +/- 3 rows so slight horizon tilts match.
    let mut inner_sky_smooth = vec![0.0_f64; hu];
    for y in 0..hu {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 4).min(hu);
        let s: f64 = inner_sky_row[y0..y1].iter().sum();
        inner_sky_smooth[y] = s / (y1 - y0).max(1) as f64;
    }

    let inner_dark_share = if inner_total > 0 {
        inner_flat_dark as f64 / inner_total as f64
    } else {
        0.0
    };
    let inner_mean_luma = if inner_total > 0 {
        inner_luma_sum / inner_total as f64
    } else {
        0.0
    };
    // Skip fade-to-black frames where the interior itself is already almost entirely dark.
    let interior_is_blackout = inner_dark_share > 0.85 && inner_mean_luma < 0.025;

    let mut findings = Vec::new();
    for strip in &zones.strips {
        if let Some(finding) = analyze_one_strip(
            input,
            strip,
            w,
            h,
            &rgb,
            obj_ids.as_deref(),
            horizon_row,
            &inner_sky_smooth,
            interior_is_blackout,
        ) {
            findings.push(finding);
        }
    }
    Ok(findings)
}

#[allow(clippy::too_many_arguments)]
fn analyze_one_strip(
    input: &EdgeFrameInput<'_>,
    strip: &EdgeStrip,
    w: u32,
    h: u32,
    rgb: &[u8],
    obj_ids: Option<&[u32]>,
    horizon_row: f64,
    inner_sky_smooth: &[f64],
    interior_is_blackout: bool,
) -> Option<EdgeStripFinding> {
    let wu = w as usize;
    let hu = h as usize;
    let r = strip.rect;
    let x0 = (r.x as usize).min(wu);
    let x1 = (r.right() as usize).min(wu);
    let y0 = (r.y as usize).min(hu);
    let y1 = (r.bottom() as usize).min(hu);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    let is_horizontal = matches!(strip.side, EdgeSide::Left | EdgeSide::Right);
    let outer_len = if is_horizontal { y1 - y0 } else { x1 - x0 };
    let depth_len = if is_horizontal { x1 - x0 } else { y1 - y0 };
    if outer_len == 0 || depth_len == 0 {
        return None;
    }

    // Helper: is pixel (x, y) intentional sky?
    let is_meant_sky = |x: usize, y: usize| -> bool {
        let Some(ids) = obj_ids else {
            return false;
        };
        if ids[y * wu + x] != 0 {
            return false;
        }
        let above_horizon = (y as f64) <= horizon_row + (hu as f64 * 0.03);
        let interior_has_sky_here = inner_sky_smooth[y] >= 0.05;
        above_horizon && (input.has_visible_sky || interior_has_sky_here)
    };

    // Sample pixel at (along_idx in 0..outer_len, depth_idx in 0..depth_len from outer edge inward).
    let coords = |along: usize, depth: usize| -> (usize, usize) {
        match strip.side {
            EdgeSide::Left => (x0 + depth, y0 + along),
            EdgeSide::Right => (x1 - 1 - depth, y0 + along),
            EdgeSide::Top => (x0 + along, y0 + depth),
            EdgeSide::Bottom => (x0 + along, y1 - 1 - depth),
        }
    };

    // Estimate the outer-edge colour (for detecting flat uniform void bands touching the outer edge).
    let mut edge_r: Vec<u8> = Vec::with_capacity(outer_len);
    let mut edge_g: Vec<u8> = Vec::with_capacity(outer_len);
    let mut edge_b: Vec<u8> = Vec::with_capacity(outer_len);
    for along in 0..outer_len {
        let (x, y) = coords(along, 0);
        let p = &rgb[(y * wu + x) * 3..][..3];
        edge_r.push(p[0]);
        edge_g.push(p[1]);
        edge_b.push(p[2]);
    }
    edge_r.sort_unstable();
    edge_g.sort_unstable();
    edge_b.sort_unstable();
    let edge_med = [
        edge_r[outer_len / 2],
        edge_g[outer_len / 2],
        edge_b[outer_len / 2],
    ];
    let edge_med_luma = px_luma(&edge_med);

    let mut total_empty_px = 0usize;
    let mut total_no_geom_px = 0usize;
    let mut total_meant_sky_px = 0usize;
    let mut outer_lines_empty = 0usize;
    let mut cut_lines = 0usize;
    let mut cut_object_votes: BTreeMap<u32, usize> = BTreeMap::new();

    for along in 0..outer_len {
        // Walk inward from the outer edge (depth = 0 .. depth_len).
        let mut line_empty_run = 0usize;
        let mut line_has_geom_inward = false;
        let mut first_geom_id: Option<u32> = None;
        let mut line_is_outer_void = false;

        for depth in 0..depth_len {
            let (x, y) = coords(along, depth);
            let idx = y * wu + x;
            let px = &rgb[idx * 3..idx * 3 + 3];
            let obj_id = obj_ids.map_or(1, |ids| ids[idx]);
            let meant_sky = is_meant_sky(x, y);
            if meant_sky {
                total_meant_sky_px += 1;
            }

            let no_geom_void = obj_id == 0 && !meant_sky;
            // Flat near-black void touching outer edge (e.g. unlit outer void outside a set/arch)
            let flat_black_void = !interior_is_blackout
                && !meant_sky
                && edge_med_luma < 0.045
                && px_luma(px) < 0.045
                && px[0].abs_diff(edge_med[0]) <= 6
                && px[1].abs_diff(edge_med[1]) <= 6
                && px[2].abs_diff(edge_med[2]) <= 6;

            let is_empty_px = no_geom_void || flat_black_void;
            if no_geom_void {
                total_no_geom_px += 1;
            }
            if is_empty_px {
                total_empty_px += 1;
            }

            if depth == 0 && is_empty_px {
                line_is_outer_void = true;
            }
            if line_is_outer_void && !line_has_geom_inward {
                if is_empty_px {
                    line_empty_run += 1;
                } else {
                    line_has_geom_inward = true;
                    if obj_id != 0 {
                        first_geom_id = Some(obj_id);
                    }
                }
            }
        }

        if line_is_outer_void && line_empty_run >= 2 {
            outer_lines_empty += 1;
            // If geometry starts inward inside this border strip after a real empty outer band,
            // that geometry has a cut edge inside the newly exposed strip!
            if line_has_geom_inward && line_empty_run >= (depth_len / 12).max(2) {
                cut_lines += 1;
                if let Some(oid) = first_geom_id {
                    *cut_object_votes.entry(oid).or_default() += 1;
                }
            }
        }
    }

    let strip_pixels = (outer_len * depth_len) as f64;
    let usable_pixels = (strip_pixels - total_meant_sky_px as f64).max(1.0);
    let empty_share = total_empty_px as f64 / strip_pixels;
    let empty_share_non_sky = total_empty_px as f64 / usable_pixels;
    let outer_edge_empty_share = outer_lines_empty as f64 / outer_len as f64;
    let cut_share = cut_lines as f64 / outer_len as f64;

    // Require a clear, non-trivial outer empty band (avoid tiny 1-pixel corner slivers).
    let triggered = (empty_share >= 0.12 && outer_edge_empty_share >= 0.30)
        || (empty_share_non_sky >= 0.22 && outer_edge_empty_share >= 0.25 && total_no_geom_px > 0);
    if !triggered {
        return None;
    }

    // Decide between `cut` (a named set piece ends inside the new strip) and `empty`.
    let best_cut_object = cut_object_votes
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .and_then(|(oid, _)| input.id_names.get(&oid).cloned());

    let (what, object) = if cut_share >= 0.22 && best_cut_object.is_some() {
        (EdgeFaultKind::Cut, best_cut_object)
    } else {
        (EdgeFaultKind::Empty, None)
    };

    Some(EdgeStripFinding {
        frame: input.frame,
        second: input.second,
        side: strip.side,
        what,
        object,
        empty_share,
        outer_edge_empty_share,
    })
}

/// Merges per-frame findings with matching `(side, what, object)` across consecutive sampled
/// frames into compact frame ranges.
pub fn merge_edge_findings(
    sampled_frames: &[u32],
    findings: &[EdgeStripFinding],
) -> Vec<EdgeRangeFinding> {
    if findings.is_empty() || sampled_frames.is_empty() {
        return Vec::new();
    }
    let pos_by_frame: BTreeMap<u32, usize> = sampled_frames
        .iter()
        .enumerate()
        .map(|(i, &f)| (f, i))
        .collect();

    // Group by (side, what, object)
    let mut grouped: BTreeMap<(EdgeSide, EdgeFaultKind, Option<String>), Vec<&EdgeStripFinding>> =
        BTreeMap::new();
    for f in findings {
        grouped
            .entry((f.side, f.what, f.object.clone()))
            .or_default()
            .push(f);
    }

    let mut out = Vec::new();
    for ((side, what, object), mut list) in grouped {
        list.sort_by_key(|f| f.frame);
        let mut cur_start = list[0].frame;
        let mut cur_end = list[0].frame;
        let mut cur_pos = pos_by_frame.get(&cur_start).copied().unwrap_or(0);
        let mut worst_frame = list[0].frame;
        let mut max_empty = list[0].empty_share;

        for item in list.into_iter().skip(1) {
            let p = pos_by_frame.get(&item.frame).copied().unwrap_or(cur_pos + 2);
            if p <= cur_pos + 1 {
                cur_end = item.frame;
                cur_pos = p;
                if item.empty_share > max_empty {
                    max_empty = item.empty_share;
                    worst_frame = item.frame;
                }
            } else {
                out.push(EdgeRangeFinding {
                    start_frame: cur_start,
                    end_frame: cur_end,
                    range: format!("{}f..={}f", cur_start, cur_end),
                    side,
                    what,
                    object: object.clone(),
                    worst_frame,
                    max_empty_share: (max_empty * 1000.0).round() / 1000.0,
                });
                cur_start = item.frame;
                cur_end = item.frame;
                cur_pos = p;
                worst_frame = item.frame;
                max_empty = item.empty_share;
            }
        }
        out.push(EdgeRangeFinding {
            start_frame: cur_start,
            end_frame: cur_end,
            range: format!("{}f..={}f", cur_start, cur_end),
            side,
            what,
            object,
            worst_frame,
            max_empty_share: (max_empty * 1000.0).round() / 1000.0,
        });
    }

    out.sort_by(|a, b| a.start_frame.cmp(&b.start_frame).then_with(|| a.side.cmp(&b.side)));
    out
}

/// One frame entry rendered onto the worst-edges diagnostic sheet.
pub struct WorstEdgeTile<'a> {
    pub frame: u32,
    pub second: f64,
    pub image: &'a Image,
    pub findings: Vec<EdgeStripFinding>,
}

/// Renders one contact sheet of the worst frames showing the old-shape boundary lines and naming
/// the empty / cut border strips.
pub fn build_edge_sheet(
    tiles: &[WorstEdgeTile<'_>],
    old_shape: AspectShape,
    new_frame: [u32; 2],
    zones: &EdgeZones,
) -> Result<Image, Error> {
    if tiles.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "edge sheet requires at least one frame",
            "provide one or more frames to build an edge sheet",
        ));
    }

    let first_size = tiles[0].image.size();
    let thumb_w: u32 = 420;
    let thumb_h = ((thumb_w as f64) * (first_size.height as f64) / (first_size.width as f64))
        .round()
        .clamp(120.0, 740.0) as u32;
    let pad: u32 = 14;
    let header_h: u32 = 56;
    let caption_h: u32 = 46;
    let border: u32 = 3;
    let tile_w = thumb_w + 2 * border;
    let tile_h = thumb_h + caption_h + 2 * border;
    let cols = (tiles.len() as u32).min(4).max(1);
    let rows = (tiles.len() as u32).div_ceil(cols);
    let canvas_w = pad + cols * (tile_w + pad);
    let canvas_h = header_h + pad + rows * (tile_h + pad);

    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);
    let title = format!(
        "EDGE CHECK  ({} -> {}x{})  —  worst {} frame(s)",
        old_shape.label(),
        new_frame[0],
        new_frame[1],
        tiles.len()
    );
    draw_text(&mut canvas, pad as i32, 17, &title, 18.0, COLOR_TEXT_MAIN, true);
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        20,
        "yellow = old shape | red = empty/cut side",
        13.0,
        COLOR_TEXT_MUTED,
        false,
    );

    let sx = thumb_w as f64 / first_size.width as f64;
    let sy = thumb_h as f64 / first_size.height as f64;
    let inner_x0 = (zones.old_interior.x as f64 * sx).round() as i32;
    let inner_x1 = (zones.old_interior.right() as f64 * sx).round() as i32;
    let inner_y0 = (zones.old_interior.y as f64 * sy).round() as i32;
    let inner_y1 = (zones.old_interior.bottom() as f64 * sy).round() as i32;

    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let tx = pad + col * (tile_w + pad);
        let ty = header_h + pad + row * (tile_h + pad);
        let has_fault = !tile.findings.is_empty();

        canvas.fill_rect(tx as i32, ty as i32, tile_w as i32, tile_h as i32, COLOR_TILE_BG);
        canvas.stroke_rect_inside(
            tx as i32,
            ty as i32,
            tile_w as i32,
            tile_h as i32,
            if has_fault { 2 } else { 1 },
            if has_fault { COLOR_WARN_BORDER } else { COLOR_TILE_BORDER },
        );

        let ix = (tx + border) as i32;
        let iy = (ty + border) as i32;
        let (sw, sh, bytes) = image_to_srgb_rgb8_bytes(tile.image)?;
        canvas.blit_rgb8_resized(&bytes, sw, sh, ix, iy, thumb_w, thumb_h);

        // Draw dashed yellow lines showing where the old picture shape ended.
        if inner_x0 > 2 {
            canvas.draw_dashed_vline(ix + inner_x0, iy, iy + thumb_h as i32, 6, 4, COLOR_OLD_FRAME_LINE);
        }
        if inner_x1 < (thumb_w as i32) - 2 {
            canvas.draw_dashed_vline(ix + inner_x1, iy, iy + thumb_h as i32, 6, 4, COLOR_OLD_FRAME_LINE);
        }
        if inner_y0 > 2 {
            canvas.draw_dashed_hline(ix, ix + thumb_w as i32, iy + inner_y0, 6, 4, COLOR_OLD_FRAME_LINE);
        }
        if inner_y1 < (thumb_h as i32) - 2 {
            canvas.draw_dashed_hline(ix, ix + thumb_w as i32, iy + inner_y1, 6, 4, COLOR_OLD_FRAME_LINE);
        }

        // Highlight each faulty outer edge with a crisp 4 px red bar.
        for f in &tile.findings {
            match f.side {
                EdgeSide::Left => canvas.fill_rect(ix, iy, 4, thumb_h as i32, COLOR_WARN_BORDER),
                EdgeSide::Right => canvas.fill_rect(ix + thumb_w as i32 - 4, iy, 4, thumb_h as i32, COLOR_WARN_BORDER),
                EdgeSide::Top => canvas.fill_rect(ix, iy, thumb_w as i32, 4, COLOR_WARN_BORDER),
                EdgeSide::Bottom => canvas.fill_rect(ix, iy + thumb_h as i32 - 4, thumb_w as i32, 4, COLOR_WARN_BORDER),
            }
        }

        // Caption lines
        let cap_y = iy + thumb_h as i32 + 5;
        let header = format!("f{:04}  {:.2}s", tile.frame, tile.second);
        draw_text(&mut canvas, ix + 4, cap_y, &header, 13.0, COLOR_TEXT_MAIN, true);

        let summary = if tile.findings.is_empty() {
            "clean".to_string()
        } else {
            tile.findings
                .iter()
                .map(|f| match (&f.what, &f.object) {
                    (EdgeFaultKind::Cut, Some(obj)) => {
                        format!("{}: cut {} ({:.0}%)", f.side.as_str(), obj, f.empty_share * 100.0)
                    }
                    _ => format!("{}: empty ({:.0}%)", f.side.as_str(), f.empty_share * 100.0),
                })
                .collect::<Vec<_>>()
                .join("  |  ")
        };
        if has_fault {
            draw_text_pill(
                &mut canvas,
                ix + 4,
                cap_y + 19,
                &summary,
                11.0,
                COLOR_BADGE_FG,
                COLOR_BADGE_BG,
                None,
                5,
                2,
                true,
            );
        } else {
            draw_text(&mut canvas, ix + 4, cap_y + 20, &summary, 12.0, COLOR_TEXT_MUTED, false);
        }
    }

    canvas.into_image()
}

fn px_luma(rgb: &[u8]) -> f64 {
    (0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])) / 255.0
}

fn extract_object_ids(ids: Option<&Image>, expected_w: u32, expected_h: u32) -> Option<Vec<u32>> {
    let img = ids?;
    if img.width() != expected_w || img.height() != expected_h {
        return None;
    }
    let ch = match img.format() {
        PixelFormat::R32U => 1,
        PixelFormat::Rg32U => 2,
        _ => return None,
    };
    let raw = img.pixels().as_u32()?;
    Some(raw.chunks_exact(ch).map(|px| px[0]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_image::{ColorSpace, Extent2D, Image};

    fn make_test_frame(
        w: u32,
        h: u32,
        pixel_fn: impl Fn(u32, u32) -> ([u8; 3], u32),
    ) -> (Image, Image) {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        let mut ids = Vec::with_capacity((w * h * 2) as usize);
        for y in 0..h {
            for x in 0..w {
                let (c, id) = pixel_fn(x, y);
                rgb.extend_from_slice(&c);
                ids.push(id);
                ids.push(0);
            }
        }
        let ext = Extent2D::new(w, h).unwrap();
        let color = Image::from_u8(ext, PixelFormat::Rgb8, ColorSpace::Srgb, rgb).unwrap();
        let id_img = Image::from_u32(ext, PixelFormat::Rg32U, ColorSpace::Data, ids).unwrap();
        (color, id_img)
    }

    #[test]
    fn detects_cut_set_edge_on_black_sides() {
        let (w, h) = (320, 180);
        let zones = compute_edge_zones(AspectShape::parse("9:16").unwrap(), w, h);
        // Arch geometry covers x in 60..260; outside is empty black (id=0).
        let (color, ids) = make_test_frame(w, h, |x, _y| {
            if (60..260).contains(&x) {
                ([40, 95, 110], 7)
            } else {
                ([2, 3, 4], 0)
            }
        });
        let mut names = BTreeMap::new();
        names.insert(7, "arch".to_string());
        let findings = analyze_edge_frame(
            &EdgeFrameInput {
                frame: 10,
                second: 10.0 / 24.0,
                color: &color,
                ids: Some(&ids),
                id_names: &names,
                horizon_y_frac: Some(0.5),
                has_visible_sky: false,
            },
            &zones,
        )
        .unwrap();
        assert_eq!(findings.len(), 2);
        assert_eq!(findings[0].side, EdgeSide::Left);
        assert_eq!(findings[0].what, EdgeFaultKind::Cut);
        assert_eq!(findings[0].object.as_deref(), Some("arch"));
        assert_eq!(findings[1].side, EdgeSide::Right);
        assert_eq!(findings[1].what, EdgeFaultKind::Cut);
        assert_eq!(findings[1].object.as_deref(), Some("arch"));
    }

    #[test]
    fn no_false_alarm_for_meant_sky_above_horizon() {
        let (w, h) = (320, 180);
        let zones = compute_edge_zones(AspectShape::parse("9:16").unwrap(), w, h);
        // Upper half is blue sky (id=0), lower half is ground (id=3) extending all the way across.
        let (color, ids) = make_test_frame(w, h, |_x, y| {
            if y < 90 {
                ([95, 145, 210], 0)
            } else {
                ([80, 92, 60], 3)
            }
        });
        let mut names = BTreeMap::new();
        names.insert(3, "ground".to_string());
        let findings = analyze_edge_frame(
            &EdgeFrameInput {
                frame: 0,
                second: 0.0,
                color: &color,
                ids: Some(&ids),
                id_names: &names,
                horizon_y_frac: Some(0.5),
                has_visible_sky: true,
            },
            &zones,
        )
        .unwrap();
        assert!(findings.is_empty(), "meant sky should produce no findings: {findings:?}");
    }

    #[test]
    fn detects_cut_ground_below_horizon_even_with_meant_sky() {
        let (w, h) = (320, 180);
        let zones = compute_edge_zones(AspectShape::parse("9:16").unwrap(), w, h);
        // Upper half is meant blue sky (id=0), lower half has ground ONLY in x=70..250 (cut off at sides!).
        let (color, ids) = make_test_frame(w, h, |x, y| {
            if y < 90 {
                ([95, 145, 210], 0)
            } else if (70..250).contains(&x) {
                ([80, 92, 60], 3)
            } else {
                ([95, 145, 210], 0)
            }
        });
        let mut names = BTreeMap::new();
        names.insert(3, "ground".to_string());
        let findings = analyze_edge_frame(
            &EdgeFrameInput {
                frame: 5,
                second: 0.2,
                color: &color,
                ids: Some(&ids),
                id_names: &names,
                horizon_y_frac: Some(0.5),
                has_visible_sky: true,
            },
            &zones,
        )
        .unwrap();
        assert_eq!(findings.len(), 2, "cut ground below horizon must be caught: {findings:?}");
        assert_eq!(findings[0].what, EdgeFaultKind::Cut);
        assert_eq!(findings[0].object.as_deref(), Some("ground"));
    }
}
