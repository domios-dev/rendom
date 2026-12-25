//! Side-by-side variant sheets with each variant's differences written below
//! (`docs/AGENT_WORKFLOW.md`, section 7).

use crate::canvas::{Canvas, RectPx, Rgb, image_to_srgb_rgb8_bytes};
use crate::contact::recommended_step;
use crate::font::{draw_text, draw_text_pill, draw_text_right, measure_text, wrap_text};
use rendom_core::{Error, Failure};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

const COLOR_BG: Rgb = [22, 26, 33];
const COLOR_HEADER_BG: Rgb = [16, 20, 26];
const COLOR_CARD_BG: Rgb = [32, 38, 48];
const COLOR_CARD_BORDER: Rgb = [72, 84, 102];
const COLOR_BASE_BORDER: Rgb = [94, 152, 224];
const COLOR_TEXT_MAIN: Rgb = [242, 246, 252];
const COLOR_TEXT_MUTED: Rgb = [168, 180, 198];
const COLOR_DIFF_KEY: Rgb = [245, 194, 88];
const COLOR_BADGE_BG: Rgb = [52, 74, 104];

/// One key difference belonging to a variant relative to the base scene.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantDiff {
    pub what: String,
    pub from: String,
    pub to: String,
}

impl VariantDiff {
    pub fn new(what: impl Into<String>, from: impl Into<String>, to: impl Into<String>) -> Self {
        Self {
            what: what.into(),
            from: from.into(),
            to: to.into(),
        }
    }

    /// Formats the difference as `"what: from -> to"`.
    pub fn format_line(&self) -> String {
        format!("{}: {} -> {}", self.what, self.from, self.to)
    }
}

/// One rendered variant to display on a variant comparison sheet.
#[derive(Debug, Clone)]
pub struct VariantEntry {
    pub name: String,
    pub image: Image,
    pub diffs: Vec<VariantDiff>,
}

impl VariantEntry {
    pub fn new(name: impl Into<String>, image: Image, diffs: Vec<VariantDiff>) -> Self {
        Self {
            name: name.into(),
            image,
            diffs,
        }
    }
}

/// Maximum number of difference text lines drawn below each variant picture.
pub const DEFAULT_MAX_DIFF_LINES: usize = 6;

/// Layout options for [`build_variant_sheet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantSheetOptions {
    pub title: String,
    pub at: Option<String>,
    pub tile_width: u32,
    pub max_columns: u32,
    pub max_variants: usize,
    pub max_diff_lines: usize,
    pub padding: u32,
}

impl Default for VariantSheetOptions {
    fn default() -> Self {
        Self {
            title: "VARIANTS".to_string(),
            at: None,
            tile_width: 420,
            max_columns: 4,
            max_variants: 12,
            max_diff_lines: DEFAULT_MAX_DIFF_LINES,
            padding: 16,
        }
    }
}

/// Metadata recorded per variant card on the sheet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantCardRecord {
    pub name: String,
    pub diffs: Vec<VariantDiff>,
    pub rect: RectPx,
}

/// Machine-readable summary of a rendered variant sheet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantSheetData {
    pub schema: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    pub columns: u32,
    pub rows: u32,
    pub image_size: [u32; 2],
    pub variants: Vec<VariantCardRecord>,
}

/// Rendered variant sheet image and its structured metadata.
#[derive(Debug, Clone)]
pub struct VariantSheetResult {
    pub image: Image,
    pub data: VariantSheetData,
}

/// Draws variants side by side, listing each variant's differences below its picture.
pub fn build_variant_sheet(
    variants: &[VariantEntry],
    options: &VariantSheetOptions,
) -> Result<VariantSheetResult, Error> {
    if options.max_columns == 0 || options.max_variants == 0 || options.tile_width < 160 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            "variant sheet requires max_columns >= 1, max_variants >= 1 and tile_width >= 160",
            "use default VariantSheetOptions or positive sizes",
        ));
    }
    if variants.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "variant sheet requires at least one variant",
            "provide at least one VariantEntry",
        ));
    }
    if variants.len() > options.max_variants {
        let step = recommended_step(variants.len(), options.max_variants);
        return Err(Error::new(
            Failure::Refused,
            "sheet.too_many",
            format!(
                "{} variants exceed the maximum of {} per sheet",
                variants.len(),
                options.max_variants
            ),
            format!(
                "select at most {} variants (or step {step})",
                options.max_variants
            ),
        ));
    }

    let first_size = variants[0].image.size();
    let img_w = options.tile_width;
    let img_h = ((img_w as f64) * (first_size.height as f64) / (first_size.width as f64))
        .round()
        .clamp(120.0, 960.0) as u32;

    let text_px = 14.0f32;
    let line_h: u32 = 20;
    let text_max_w = img_w.saturating_sub(16);

    // Pre-wrap every variant's difference lines, capping each card at `max_diff_lines` (default 6)
    // so large multi-look variants never dwarf the pictures. Full diffs stay in `VariantSheetData`.
    let cap = options.max_diff_lines.max(1);
    let mut wrapped_per_variant: Vec<Vec<(String, bool)>> = Vec::with_capacity(variants.len());
    let mut max_lines: usize = 1;
    for v in variants {
        let mut lines: Vec<(String, bool)> = Vec::new();
        if v.diffs.is_empty() {
            lines.push(("(base scene — no changes)".to_string(), true));
        } else {
            let mut per_diff: Vec<Vec<String>> = Vec::with_capacity(v.diffs.len());
            for d in &v.diffs {
                per_diff.push(wrap_text(&d.format_line(), text_max_w, text_px, false));
            }
            let total_lines: usize = per_diff.iter().map(Vec::len).sum();
            if total_lines <= cap {
                for diff_lines in per_diff {
                    for l in diff_lines {
                        lines.push((l, false));
                    }
                }
            } else {
                let budget = cap.saturating_sub(1);
                let mut shown_diffs = 0usize;
                for diff_lines in &per_diff {
                    if lines.len() + diff_lines.len() <= budget {
                        for l in diff_lines {
                            lines.push((l.clone(), false));
                        }
                        shown_diffs += 1;
                    } else if lines.len() < budget && shown_diffs == 0 {
                        for l in diff_lines.iter().take(budget - lines.len()) {
                            lines.push((l.clone(), false));
                        }
                        shown_diffs += 1;
                        break;
                    } else {
                        break;
                    }
                }
                let hidden = v.diffs.len().saturating_sub(shown_diffs);
                let more_label = if hidden > 0 {
                    format!(
                        "+ {hidden} more diff(s) (all {} in JSON answer)",
                        v.diffs.len()
                    )
                } else {
                    format!("(truncated; all {} diff(s) in JSON answer)", v.diffs.len())
                };
                lines.push((more_label, true));
            }
        }
        max_lines = max_lines.max(lines.len());
        wrapped_per_variant.push(lines);
    }

    let pad = options.padding;
    let header_h: u32 = 62;
    let card_title_h: u32 = 36;
    let footer_h: u32 = 20 + (max_lines as u32) * line_h;
    let border_pad: u32 = 6;

    let card_w = img_w + 2 * border_pad;
    let card_h = card_title_h + img_h + footer_h + border_pad;

    let cols = options.max_columns.min(variants.len() as u32).max(1);
    let rows = (variants.len() as u32).div_ceil(cols);
    let canvas_w = pad + cols * (card_w + pad);
    let canvas_h = header_h + pad + rows * (card_h + pad);

    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);

    let header_title = match &options.at {
        Some(at) => format!("{}  @ {at}", options.title),
        None => options.title.clone(),
    };
    draw_text(
        &mut canvas,
        pad as i32,
        18,
        &header_title,
        22.0,
        COLOR_TEXT_MAIN,
        true,
    );
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        22,
        &format!("{} variants", variants.len()),
        14.0,
        COLOR_TEXT_MUTED,
        false,
    );

    let mut records = Vec::with_capacity(variants.len());
    for (idx, v) in variants.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let cx = pad + col * (card_w + pad);
        let cy = header_h + pad + row * (card_h + pad);

        canvas.fill_rect(
            cx as i32,
            cy as i32,
            card_w as i32,
            card_h as i32,
            COLOR_CARD_BG,
        );
        let is_base = v.diffs.is_empty();
        canvas.stroke_rect_inside(
            cx as i32,
            cy as i32,
            card_w as i32,
            card_h as i32,
            if is_base { 2 } else { 1 },
            if is_base {
                COLOR_BASE_BORDER
            } else {
                COLOR_CARD_BORDER
            },
        );

        draw_text(
            &mut canvas,
            cx as i32 + 12,
            cy as i32 + 10,
            &v.name,
            16.0,
            COLOR_TEXT_MAIN,
            true,
        );
        let count_lbl = if is_base {
            "BASE".to_string()
        } else {
            format!("{} diff(s)", v.diffs.len())
        };
        let (cw, _) = measure_text(&count_lbl, 12.0, true);
        let pill_w = cw as i32 + 12;
        draw_text_pill(
            &mut canvas,
            (cx + card_w) as i32 - pill_w - 10,
            cy as i32 + 7,
            &count_lbl,
            12.0,
            COLOR_TEXT_MAIN,
            COLOR_BADGE_BG,
            None,
            6,
            2,
            true,
        );

        let ix = (cx + border_pad) as i32;
        let iy = (cy + card_title_h) as i32;
        let (sw, sh, bytes) = image_to_srgb_rgb8_bytes(&v.image)?;
        canvas.blit_rgb8_resized(&bytes, sw, sh, ix, iy, img_w, img_h);

        let mut text_y = iy + img_h as i32 + 10;
        for (line, muted) in &wrapped_per_variant[idx] {
            let color = if *muted || is_base {
                COLOR_TEXT_MUTED
            } else {
                COLOR_DIFF_KEY
            };
            draw_text(&mut canvas, ix + 6, text_y, line, text_px, color, false);
            text_y += line_h as i32;
        }

        records.push(VariantCardRecord {
            name: v.name.clone(),
            diffs: v.diffs.clone(),
            rect: RectPx::new(cx, cy, card_w, card_h),
        });
    }

    let image = canvas.into_image()?;
    let data = VariantSheetData {
        schema: "rendom.variant_sheet/1".to_string(),
        title: options.title.clone(),
        at: options.at.clone(),
        columns: cols,
        rows,
        image_size: [canvas_w, canvas_h],
        variants: records,
    };

    Ok(VariantSheetResult { image, data })
}
