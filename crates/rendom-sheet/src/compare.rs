//! Side-by-side image comparison (A, B and enlarged difference) with exact metrics and optional
//! object-ID lookup (`docs/AGENT_WORKFLOW.md`, section 7).

use crate::canvas::{Canvas, RectPx, Rgb, resize_ids_nearest, resize_rgb_f32};
use crate::font::{draw_text, draw_text_pill, draw_text_right};
use rendom_core::{Error, Failure};
use rendom_image::{Extent2D, Frame, Image, LayerKind, PixelFormat};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const COLOR_BG: Rgb = [20, 24, 31];
const COLOR_HEADER_BG: Rgb = [14, 18, 24];
const COLOR_PANEL_BG: Rgb = [30, 36, 46];
const COLOR_PANEL_BORDER: Rgb = [68, 78, 94];
const COLOR_TEXT_MAIN: Rgb = [242, 246, 252];
const COLOR_TEXT_MUTED: Rgb = [166, 179, 198];
const COLOR_ACCENT: Rgb = [245, 184, 65];
const COLOR_CROSSHAIR: Rgb = [0, 235, 210];
const COLOR_BBOX: Rgb = [255, 224, 92];

const DIFF_EPSILON: f32 = 1e-6;

/// Co-registered integer object ID layer paired with ID-to-name lookup.
#[derive(Debug, Clone)]
pub struct IdLayerMap {
    pub ids: Image,
    pub names: BTreeMap<u32, String>,
}

impl IdLayerMap {
    pub fn new(ids: Image, names: BTreeMap<u32, String>) -> Self {
        Self { ids, names }
    }
}

/// Options for [`compare_images`] and [`compare_frames`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompareOptions {
    /// Label for image A (e.g. `"rev 11"`).
    pub label_a: String,
    /// Label for image B (e.g. `"rev 12"`).
    pub label_b: String,
    /// Optional time/strike tag (e.g. `"light.on"`).
    pub at: Option<String>,
    /// When `false`, images of different size are refused with `compare.size`.
    /// When `true`, both images are brought to the smaller width and smaller height.
    pub fit_to_smaller: bool,
    /// Multiplier applied to the visual difference panel (default `8.0`).
    pub amplification: f32,
    /// Maximum rendered width of each of the 3 visual panels (default `560`).
    pub panel_max_width: u32,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            label_a: "A".to_string(),
            label_b: "B".to_string(),
            at: None,
            fit_to_smaller: false,
            amplification: 8.0,
            panel_max_width: 560,
        }
    }
}

/// Bounding box of all pixels where A and B differ.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChangedRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// `[x0, y0, x1, y1]` in 0..100 screen points.
    pub screen_box: [f64; 4],
}

/// Peak difference location, value and optional object name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LargestDifference {
    /// Peak per-channel absolute difference in `[0.0, 1.0]` (`0.0` when images are equal).
    pub value: f32,
    /// Pixel coordinate `[x, y]` of the peak difference (`None` when equal).
    pub pixel: Option<[u32; 2]>,
    /// Screen position `[x_pct, y_pct]` in 0..100 points (`None` when equal).
    pub screen: Option<[f64; 2]>,
    /// Integer object ID at the peak difference pixel when an ID layer is supplied.
    pub object_id: Option<u32>,
    /// Object name resolved from the ID layer when present.
    pub object: Option<String>,
}

/// Structured metrics matching the visual comparison sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareData {
    pub schema: String,
    pub a: String,
    pub b: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    pub size_a: [u32; 2],
    pub size_b: [u32; 2],
    pub compared_size: [u32; 2],
    pub resized_to_smaller: bool,
    pub amplification: f32,
    /// Mean absolute RGB channel difference in `[0.0, 1.0]` (`0.0` for identical images).
    pub mean_difference: f64,
    pub changed_pixels: u64,
    pub changed_region: Option<ChangedRegion>,
    pub largest_difference: LargestDifference,
    pub image_size: [u32; 2],
}

/// Combined output of [`compare_images`]: the 3-panel visual sheet and exact metrics.
#[derive(Debug, Clone)]
pub struct CompareResult {
    pub image: Image,
    pub data: CompareData,
}

/// Compares two rendered `Frame` values, automatically extracting an `Ids` layer from `frame_b`
/// (or `frame_a`) when `names` is non-empty.
pub fn compare_frames(
    frame_a: &Frame,
    frame_b: &Frame,
    id_names: Option<&BTreeMap<u32, String>>,
    options: &CompareOptions,
) -> Result<CompareResult, Error> {
    let color_a = frame_a.color().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "compare.invalid_image",
            "frame A has no colour layer",
            "provide frames containing a colour layer",
        )
    })?;
    let color_b = frame_b.color().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "compare.invalid_image",
            "frame B has no colour layer",
            "provide frames containing a colour layer",
        )
    })?;
    let id_layer = id_names.and_then(|names| {
        frame_b
            .layers_of_kind(LayerKind::Ids)
            .next()
            .or_else(|| frame_a.layers_of_kind(LayerKind::Ids).next())
            .map(|layer| IdLayerMap::new(layer.image().clone(), names.clone()))
    });
    compare_images(color_a.image(), color_b.image(), id_layer.as_ref(), options)
}

/// Compares two colour images and renders `A | B | DIFF` with numeric metrics.
///
/// Refuses mismatched dimensions with `compare.size` unless `options.fit_to_smaller` is `true`.
pub fn compare_images(
    image_a: &Image,
    image_b: &Image,
    id_layer: Option<&IdLayerMap>,
    options: &CompareOptions,
) -> Result<CompareResult, Error> {
    if !options.amplification.is_finite() || options.amplification <= 0.0 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            format!(
                "amplification must be positive and finite, got {}",
                options.amplification
            ),
            "use a positive amplification factor such as 8.0",
        ));
    }
    if options.panel_max_width < 240 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            format!("panel_max_width {} is too small", options.panel_max_width),
            "use panel_max_width >= 240 (default 560)",
        ));
    }

    let (nan_a, inf_a) = image_a.count_non_finite();
    let (nan_b, inf_b) = image_b.count_non_finite();
    if nan_a > 0 || inf_a > 0 || nan_b > 0 || inf_b > 0 {
        return Err(Error::new(
            Failure::Refused,
            "compare.non_finite",
            format!(
                "cannot compare images with non-finite values: image A ({nan_a} NaN, {inf_a} Inf), image B ({nan_b} NaN, {inf_b} Inf)"
            ),
            "fix NaN/Inf pixels in the rendered images before comparing",
        ));
    }

    let size_a = image_a.size();
    let size_b = image_b.size();
    let resized_to_smaller = if size_a != size_b {
        if !options.fit_to_smaller {
            return Err(Error::new(
                Failure::Refused,
                "compare.size",
                format!(
                    "image A is {}x{} but image B is {}x{}",
                    size_a.width, size_a.height, size_b.width, size_b.height
                ),
                "pass fit_to_smaller = true (--fit) to bring both images to the smaller size",
            ));
        }
        true
    } else {
        false
    };

    let target = Extent2D::new(
        size_a.width.min(size_b.width),
        size_a.height.min(size_b.height),
    )
    .map_err(|e| {
        Error::new(
            Failure::Engine,
            "compare.invalid_image",
            e.to_string(),
            "provide non-empty images",
        )
    })?;

    let raw_a = image_a.to_srgb_rgb_f32().map_err(|e| {
        Error::new(
            Failure::Refused,
            "compare.invalid_image",
            format!("image A cannot be converted to sRGB colour: {e}"),
            "provide RGB or RGBA colour images",
        )
    })?;
    let raw_b = image_b.to_srgb_rgb_f32().map_err(|e| {
        Error::new(
            Failure::Refused,
            "compare.invalid_image",
            format!("image B cannot be converted to sRGB colour: {e}"),
            "provide RGB or RGBA colour images",
        )
    })?;

    let pixels_a = if size_a == target {
        raw_a
    } else {
        resize_rgb_f32(
            &raw_a,
            size_a.width,
            size_a.height,
            target.width,
            target.height,
        )
    };
    let pixels_b = if size_b == target {
        raw_b
    } else {
        resize_rgb_f32(
            &raw_b,
            size_b.width,
            size_b.height,
            target.width,
            target.height,
        )
    };

    let resolved_ids = match id_layer {
        Some(layer) => Some(extract_ids(layer, size_a, size_b, target)?),
        None => None,
    };

    let w = target.width;
    let h = target.height;
    let total_px = (w as usize) * (h as usize);

    let mut sum_channel_diff = 0.0f64;
    let mut max_diff = 0.0f32;
    let mut changed_pixels = 0u64;
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;

    let mut per_pixel_diff = Vec::with_capacity(total_px);
    let mut a_rgb8 = Vec::with_capacity(total_px * 3);
    let mut b_rgb8 = Vec::with_capacity(total_px * 3);

    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let pa = pixels_a[idx];
            let pb = pixels_b[idx];

            for c in 0..3 {
                a_rgb8.push((pa[c].clamp(0.0, 1.0) * 255.0).round() as u8);
                b_rgb8.push((pb[c].clamp(0.0, 1.0) * 255.0).round() as u8);
            }

            let dr = (pa[0] - pb[0]).abs();
            let dg = (pa[1] - pb[1]).abs();
            let db = (pa[2] - pb[2]).abs();
            let ch_mean = (dr as f64 + dg as f64 + db as f64) / 3.0;
            let ch_max = dr.max(dg).max(db);

            sum_channel_diff += ch_mean;
            per_pixel_diff.push(ch_max);

            if ch_max > DIFF_EPSILON {
                changed_pixels += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            if ch_max > max_diff {
                max_diff = ch_max;
            }
        }
    }

    let mean_difference = if changed_pixels == 0 {
        0.0
    } else {
        sum_channel_diff / total_px as f64
    };

    let (changed_region, largest_difference) = if max_diff <= DIFF_EPSILON {
        (
            None,
            LargestDifference {
                value: 0.0,
                pixel: None,
                screen: None,
                object_id: None,
                object: None,
            },
        )
    } else {
        // Find the peak-difference pixel closest to the centroid of all pixels attaining max_diff.
        // For a uniform changed square this selects the exact centre pixel inside the square.
        let peak_threshold = (max_diff - DIFF_EPSILON).max(0.0);
        let mut peak_coords: Vec<(u32, u32)> = Vec::new();
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                let d = per_pixel_diff[(y as usize) * (w as usize) + (x as usize)];
                if d >= peak_threshold {
                    peak_coords.push((x, y));
                    sx += x as f64;
                    sy += y as f64;
                }
            }
        }
        let cx = sx / peak_coords.len() as f64;
        let cy = sy / peak_coords.len() as f64;
        let mut best = peak_coords[0];
        let mut best_d2 = f64::INFINITY;
        for &(x, y) in &peak_coords {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 - 1e-12 {
                best_d2 = d2;
                best = (x, y);
            }
        }

        let (px, py) = best;
        let screen = [
            ((px as f64 + 0.5) / w as f64) * 100.0,
            ((py as f64 + 0.5) / h as f64) * 100.0,
        ];
        let (object_id, object) = match (&resolved_ids, id_layer) {
            (Some(ids), Some(map)) => {
                let id = ids[(py as usize) * (w as usize) + (px as usize)];
                (Some(id), map.names.get(&id).cloned())
            }
            _ => (None, None),
        };

        let reg_w = max_x - min_x + 1;
        let reg_h = max_y - min_y + 1;
        let region = ChangedRegion {
            x: min_x,
            y: min_y,
            width: reg_w,
            height: reg_h,
            screen_box: [
                (min_x as f64 / w as f64) * 100.0,
                (min_y as f64 / h as f64) * 100.0,
                ((max_x + 1) as f64 / w as f64) * 100.0,
                ((max_y + 1) as f64 / h as f64) * 100.0,
            ],
        };

        (
            Some(region),
            LargestDifference {
                value: max_diff,
                pixel: Some([px, py]),
                screen: Some(screen),
                object_id,
                object,
            },
        )
    };

    // Build amplified difference heatmap buffer (Rgb8)
    let mut diff_rgb8 = Vec::with_capacity(total_px * 3);
    for &d in &per_pixel_diff {
        let boosted = (d * options.amplification).clamp(0.0, 1.0);
        let c = diff_heatmap_color(boosted);
        diff_rgb8.extend_from_slice(&c);
    }

    // Compose visual 3-panel comparison sheet: A | B | DIFF
    let panel_img_w = w.clamp(240, options.panel_max_width);
    let panel_img_h = ((panel_img_w as f64) * (h as f64) / (w as f64))
        .round()
        .clamp(160.0, 960.0) as u32;

    let pad: u32 = 16;
    let header_h: u32 = 64;
    let panel_title_h: u32 = 34;
    let stats_h: u32 = 96;
    let panel_w = panel_img_w + 8;
    let panel_h = panel_img_h + panel_title_h + 8;

    let canvas_w = pad + 3 * (panel_w + pad);
    let canvas_h = header_h + pad + panel_h + pad + stats_h + pad;
    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;

    // Header
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);
    let title = match &options.at {
        Some(at) => format!(
            "COMPARE  —  {} vs {}  @ {}",
            options.label_a, options.label_b, at
        ),
        None => format!("COMPARE  —  {} vs {}", options.label_a, options.label_b),
    };
    draw_text(
        &mut canvas,
        pad as i32,
        18,
        &title,
        22.0,
        COLOR_TEXT_MAIN,
        true,
    );
    let size_badge = if resized_to_smaller {
        format!(
            "FIT {}x{} (A {}x{}, B {}x{})",
            w, h, size_a.width, size_a.height, size_b.width, size_b.height
        )
    } else {
        format!("{w}x{h}")
    };
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        22,
        &size_badge,
        14.0,
        COLOR_TEXT_MUTED,
        true,
    );

    let panel_y = header_h + pad;
    let labels = [
        format!("A: {}", options.label_a),
        format!("B: {}", options.label_b),
        format!("DIFF x{:.1} (amplified)", options.amplification),
    ];
    let buffers: [&[u8]; 3] = [&a_rgb8, &b_rgb8, &diff_rgb8];

    let mut diff_img_rect = RectPx::new(0, 0, panel_img_w, panel_img_h);
    for i in 0..3 {
        let px = pad + (i as u32) * (panel_w + pad);
        canvas.fill_rect(
            px as i32,
            panel_y as i32,
            panel_w as i32,
            panel_h as i32,
            COLOR_PANEL_BG,
        );
        canvas.stroke_rect_inside(
            px as i32,
            panel_y as i32,
            panel_w as i32,
            panel_h as i32,
            1,
            COLOR_PANEL_BORDER,
        );
        draw_text(
            &mut canvas,
            px as i32 + 10,
            panel_y as i32 + 9,
            &labels[i],
            15.0,
            if i == 2 {
                COLOR_ACCENT
            } else {
                COLOR_TEXT_MAIN
            },
            true,
        );
        let ix = px + 4;
        let iy = panel_y + panel_title_h + 4;
        canvas.blit_rgb8_resized(
            buffers[i],
            w,
            h,
            ix as i32,
            iy as i32,
            panel_img_w,
            panel_img_h,
        );
        if i == 2 {
            diff_img_rect = RectPx::new(ix, iy, panel_img_w, panel_img_h);
        }
    }

    // Annotate changed bounding box & peak crosshair on the DIFF panel
    if let Some(region) = changed_region {
        let sx = panel_img_w as f64 / w as f64;
        let sy = panel_img_h as f64 / h as f64;
        let bx = diff_img_rect.x as i32 + (region.x as f64 * sx).floor() as i32;
        let by = diff_img_rect.y as i32 + (region.y as f64 * sy).floor() as i32;
        let bw = ((region.width as f64 * sx).ceil() as i32).max(2);
        let bh = ((region.height as f64 * sy).ceil() as i32).max(2);
        canvas.stroke_rect_inside(bx, by, bw, bh, 2, COLOR_BBOX);
    }
    if let Some([peak_x, peak_y]) = largest_difference.pixel {
        let sx = panel_img_w as f64 / w as f64;
        let sy = panel_img_h as f64 / h as f64;
        let cx = diff_img_rect.x as i32 + ((peak_x as f64 + 0.5) * sx).round() as i32;
        let cy = diff_img_rect.y as i32 + ((peak_y as f64 + 0.5) * sy).round() as i32;
        let arm = 12;
        canvas.draw_hline(cx - arm, cx - 3, cy, COLOR_CROSSHAIR);
        canvas.draw_hline(cx + 4, cx + arm + 1, cy, COLOR_CROSSHAIR);
        canvas.draw_vline(cx, cy - arm, cy - 3, COLOR_CROSSHAIR);
        canvas.draw_vline(cx, cy + 4, cy + arm + 1, COLOR_CROSSHAIR);
    }

    // Bottom stats strip
    let stats_y = panel_y + panel_h + pad;
    let stats_w = canvas_w - 2 * pad;
    canvas.fill_rect(
        pad as i32,
        stats_y as i32,
        stats_w as i32,
        stats_h as i32,
        COLOR_PANEL_BG,
    );
    canvas.stroke_rect_inside(
        pad as i32,
        stats_y as i32,
        stats_w as i32,
        stats_h as i32,
        1,
        COLOR_PANEL_BORDER,
    );

    let line1 = format!(
        "MEAN DIFF: {:.5}    |    LARGEST DIFF: {:.5}    |    CHANGED PIXELS: {}",
        mean_difference, largest_difference.value, changed_pixels
    );
    draw_text(
        &mut canvas,
        pad as i32 + 16,
        stats_y as i32 + 14,
        &line1,
        17.0,
        COLOR_TEXT_MAIN,
        true,
    );

    let loc_str = match (largest_difference.pixel, largest_difference.screen) {
        (Some([px, py]), Some([sx, sy])) => {
            format!("PEAK AT: ({px}, {py}) px  /  [{sx:.1}%, {sy:.1}%] screen")
        }
        _ => "IDENTICAL IMAGES (zero difference)".to_string(),
    };
    let box_str = match changed_region {
        Some(r) => format!(
            "CHANGED BOX: {}x{} px at ({}, {})",
            r.width, r.height, r.x, r.y
        ),
        None => "CHANGED BOX: none".to_string(),
    };
    draw_text(
        &mut canvas,
        pad as i32 + 16,
        stats_y as i32 + 44,
        &format!("{loc_str}    |    {box_str}"),
        15.0,
        COLOR_TEXT_MUTED,
        false,
    );

    if let Some(obj) = &largest_difference.object {
        let id_str = largest_difference
            .object_id
            .map(|id| format!("OBJECT AT PEAK: {obj} (id {id})"))
            .unwrap_or_else(|| format!("OBJECT AT PEAK: {obj}"));
        draw_text_pill(
            &mut canvas,
            pad as i32 + 16,
            stats_y as i32 + 68,
            &id_str,
            14.0,
            [20, 24, 30],
            COLOR_ACCENT,
            None,
            8,
            2,
            true,
        );
    } else if let Some(id) = largest_difference.object_id {
        draw_text(
            &mut canvas,
            pad as i32 + 16,
            stats_y as i32 + 70,
            &format!("OBJECT ID AT PEAK: {id} (unnamed)"),
            14.0,
            COLOR_TEXT_MUTED,
            false,
        );
    }

    let image = canvas.into_image()?;
    let data = CompareData {
        schema: "rendom.compare/1".to_string(),
        a: options.label_a.clone(),
        b: options.label_b.clone(),
        at: options.at.clone(),
        size_a: [size_a.width, size_a.height],
        size_b: [size_b.width, size_b.height],
        compared_size: [w, h],
        resized_to_smaller,
        amplification: options.amplification,
        mean_difference,
        changed_pixels,
        changed_region,
        largest_difference,
        image_size: [canvas_w, canvas_h],
    };

    Ok(CompareResult { image, data })
}

fn extract_ids(
    layer: &IdLayerMap,
    size_a: Extent2D,
    size_b: Extent2D,
    target: Extent2D,
) -> Result<Vec<u32>, Error> {
    let format = layer.ids.format();
    if !matches!(format, PixelFormat::R32U | PixelFormat::Rg32U) {
        return Err(Error::new(
            Failure::Refused,
            "compare.id_format",
            format!("ID layer must be R32U or Rg32U, got {format:?}"),
            "supply an integer ID layer (LayerKind::Ids)",
        ));
    }
    let id_size = layer.ids.size();
    if id_size != target && id_size != size_a && id_size != size_b {
        return Err(Error::new(
            Failure::Refused,
            "compare.id_size",
            format!(
                "ID layer size {}x{} does not match image A ({}x{}) or B ({}x{})",
                id_size.width,
                id_size.height,
                size_a.width,
                size_a.height,
                size_b.width,
                size_b.height
            ),
            "supply an ID layer matching one of the compared images",
        ));
    }
    let raw = layer.ids.pixels().as_u32().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "compare.id_format",
            "ID layer pixel buffer is not u32",
            "supply an R32U or Rg32U ID layer",
        )
    })?;
    let ch = format.channels();
    if id_size == target {
        Ok(raw.chunks_exact(ch).map(|px| px[0]).collect())
    } else {
        Ok(resize_ids_nearest(
            raw,
            ch,
            id_size.width,
            id_size.height,
            target.width,
            target.height,
        ))
    }
}

/// Deterministic perceptual-ish difference heatmap: black (0) -> blue -> cyan -> yellow -> red -> white (1).
fn diff_heatmap_color(t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return [0, 0, 0];
    }
    let stops: [(f32, [f32; 3]); 6] = [
        (0.00, [0.0, 0.0, 0.0]),
        (0.20, [28.0, 76.0, 188.0]),
        (0.45, [0.0, 200.0, 210.0]),
        (0.70, [252.0, 218.0, 56.0]),
        (0.90, [238.0, 64.0, 42.0]),
        (1.00, [255.0, 255.0, 255.0]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = (t - t0) / (t1 - t0);
            return [
                (c0[0] + (c1[0] - c0[0]) * f).round().clamp(0.0, 255.0) as u8,
                (c0[1] + (c1[1] - c0[1]) * f).round().clamp(0.0, 255.0) as u8,
                (c0[2] + (c1[2] - c0[2]) * f).round().clamp(0.0, 255.0) as u8,
            ];
        }
    }
    [255, 255, 255]
}
