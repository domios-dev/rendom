//! Side-by-side knob preview sheet: low, default, and high values of one knob without changing
//! the scene.

use crate::canvas::{Canvas, RectPx, Rgb, image_to_srgb_rgb8_bytes};
use crate::font::{draw_text, draw_text_pill, draw_text_right, measure_text, wrap_text};
use rendom_core::{Error, Failure};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

const COLOR_BG: Rgb = [20, 24, 31];
const COLOR_HEADER_BG: Rgb = [14, 18, 24];
const COLOR_SUB_BG: Rgb = [25, 31, 41];
const COLOR_CARD_BG: Rgb = [30, 36, 46];
const COLOR_CARD_BORDER: Rgb = [72, 84, 102];
const COLOR_DEFAULT_BORDER: Rgb = [94, 152, 224];
const COLOR_TEXT_MAIN: Rgb = [242, 246, 252];
const COLOR_TEXT_MUTED: Rgb = [166, 179, 198];
const COLOR_ACCENT: Rgb = [245, 184, 65];
const COLOR_LOW_BG: Rgb = [60, 82, 110];
const COLOR_DEFAULT_BG: Rgb = [52, 108, 170];
const COLOR_HIGH_BG: Rgb = [168, 106, 36];

/// One rendered setting on a knob sheet (typically `LOW`, `DEFAULT`, `HIGH`).
#[derive(Debug, Clone)]
pub struct KnobTile {
    /// Short role tag: `"LOW"`, `"DEFAULT"`, `"HIGH"`, or a word choice.
    pub role: String,
    /// Human-readable value text, including unit where appropriate.
    pub value_label: String,
    /// Rendered colour image for this setting.
    pub image: Image,
}

impl KnobTile {
    pub fn new(
        role: impl Into<String>,
        value_label: impl Into<String>,
        image: Image,
    ) -> Self {
        Self {
            role: role.into(),
            value_label: value_label.into(),
            image,
        }
    }
}

/// Options and knob metadata shown on a knob sheet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnobSheetOptions {
    /// Target name (e.g. `"slate"`, `"wall.fly"`, `"west_tower"`).
    pub target: String,
    /// Knob name (e.g. `"wet"`, `"power"`, `"roof"`).
    pub knob: String,
    /// Unit string (may be empty for plain numbers/words).
    pub unit: String,
    /// Allowed range text (e.g. `"0 to 1 share"`).
    pub range: String,
    /// Default value label.
    pub default_label: String,
    /// One visual sentence describing what one sees when turning the knob.
    pub see: String,
    /// Optional moment tag (`--at`).
    pub at: Option<String>,
    /// Current scene value label if it differs from default.
    pub current: Option<String>,
    /// Width of each tile image in pixels (default `440`).
    pub tile_width: u32,
    /// Outer and inter-tile padding in pixels (default `16`).
    pub padding: u32,
}

impl Default for KnobSheetOptions {
    fn default() -> Self {
        Self {
            target: String::new(),
            knob: String::new(),
            unit: String::new(),
            range: String::new(),
            default_label: String::new(),
            see: String::new(),
            at: None,
            current: None,
            tile_width: 440,
            padding: 16,
        }
    }
}

/// Metadata recorded for one tile on a knob sheet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnobTileRecord {
    pub role: String,
    pub value: String,
    pub rect: RectPx,
}

/// Machine-readable summary of a rendered knob sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnobSheetData {
    pub schema: String,
    pub target: String,
    pub knob: String,
    pub unit: String,
    pub range: String,
    pub default: String,
    pub see: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current: Option<String>,
    pub mean_low_high_diff: f64,
    pub max_low_high_diff: f32,
    pub image_size: [u32; 2],
    pub tiles: Vec<KnobTileRecord>,
}

/// Rendered knob sheet image together with its structured metadata.
#[derive(Debug, Clone)]
pub struct KnobSheetResult {
    pub image: Image,
    pub data: KnobSheetData,
}

/// Draws low, default, and high settings of one knob side by side with its range and visual
/// description, and computes the exact sRGB difference between the first and last tiles.
pub fn build_knob_sheet(
    tiles: &[KnobTile],
    options: &KnobSheetOptions,
) -> Result<KnobSheetResult, Error> {
    if tiles.len() < 2 {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "knob sheet requires at least two tiles",
            "provide low, default, and high tiles",
        ));
    }
    if options.tile_width < 160 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            format!("tile_width {} is too narrow for readable labels", options.tile_width),
            "use tile_width >= 160 (default 440)",
        ));
    }

    let first_size = tiles[0].image.size();
    for (idx, tile) in tiles.iter().enumerate() {
        let (nan, inf) = tile.image.count_non_finite();
        if nan > 0 || inf > 0 {
            return Err(Error::new(
                Failure::Refused,
                "sheet.invalid_image",
                format!("knob tile {idx} ({}) contains non-finite pixels", tile.role),
                "ensure every rendered tile has finite pixel values",
            ));
        }
    }

    // Measure LOW vs HIGH difference in sRGB [0, 1] space.
    let (mean_low_high_diff, max_low_high_diff) =
        low_high_difference(&tiles[0].image, &tiles[tiles.len() - 1].image)?;

    let img_w = options.tile_width;
    let img_h = ((img_w as f64) * (first_size.height as f64) / (first_size.width as f64))
        .round()
        .clamp(120.0, 960.0) as u32;

    let pad = options.padding;
    let border_pad: u32 = 6;
    let card_w = img_w + 2 * border_pad;
    let card_title_h: u32 = 42;
    let card_footer_h: u32 = 34;
    let card_h = card_title_h + img_h + card_footer_h + border_pad;

    let cols = tiles.len() as u32;
    let canvas_w = pad + cols * (card_w + pad);

    let header_h: u32 = 60;
    let see_lines = wrap_text(
        &format!("What you see: {}", options.see),
        canvas_w.saturating_sub(2 * pad + 24),
        15.0,
        false,
    );
    let sub_h: u32 = 20 + (see_lines.len().max(1) as u32) * 20;
    let stats_h: u32 = 44;
    let canvas_h = header_h + sub_h + pad + card_h + pad + stats_h + pad;

    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;

    // Top banner
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);
    let knob_id = if options.target.is_empty() {
        options.knob.clone()
    } else {
        format!("{}.{}", options.target, options.knob)
    };
    let title = match &options.at {
        Some(at) => format!("KNOB  —  {knob_id}  @ {at}"),
        None => format!("KNOB  —  {knob_id}"),
    };
    draw_text(&mut canvas, pad as i32, 17, &title, 22.0, COLOR_TEXT_MAIN, true);
    let badge = if options.range.is_empty() {
        format!("default {}", options.default_label)
    } else {
        format!("range {}  |  default {}", options.range, options.default_label)
    };
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        21,
        &badge,
        14.0,
        COLOR_TEXT_MUTED,
        false,
    );

    // Subtitle bar with visual description
    canvas.fill_rect(0, header_h as i32, canvas_w as i32, sub_h as i32, COLOR_SUB_BG);
    let mut sy = header_h as i32 + 10;
    for line in &see_lines {
        draw_text(&mut canvas, pad as i32 + 4, sy, line, 15.0, COLOR_TEXT_MAIN, false);
        sy += 20;
    }
    if let Some(current) = &options.current {
        draw_text_right(
            &mut canvas,
            (canvas_w - pad) as i32,
            header_h as i32 + 10,
            &format!("scene now: {current}"),
            14.0,
            COLOR_ACCENT,
            true,
        );
    }

    // Tile cards
    let cards_y = header_h + sub_h + pad;
    let mut records = Vec::with_capacity(tiles.len());
    for (idx, tile) in tiles.iter().enumerate() {
        let cx = pad + (idx as u32) * (card_w + pad);
        let is_default = tile.role.eq_ignore_ascii_case("default");
        canvas.fill_rect(cx as i32, cards_y as i32, card_w as i32, card_h as i32, COLOR_CARD_BG);
        canvas.stroke_rect_inside(
            cx as i32,
            cards_y as i32,
            card_w as i32,
            card_h as i32,
            if is_default { 2 } else { 1 },
            if is_default {
                COLOR_DEFAULT_BORDER
            } else {
                COLOR_CARD_BORDER
            },
        );

        let pill_bg = if tile.role.eq_ignore_ascii_case("low") {
            COLOR_LOW_BG
        } else if is_default {
            COLOR_DEFAULT_BG
        } else {
            COLOR_HIGH_BG
        };
        draw_text_pill(
            &mut canvas,
            cx as i32 + 10,
            cards_y as i32 + 9,
            &tile.role,
            13.0,
            COLOR_TEXT_MAIN,
            pill_bg,
            None,
            8,
            3,
            true,
        );

        let mut val_px = 15.0f32;
        let max_val_w = card_w.saturating_sub(110);
        while val_px > 11.0 && measure_text(&tile.value_label, val_px, true).0 > max_val_w {
            val_px -= 1.0;
        }
        draw_text_right(
            &mut canvas,
            (cx + card_w) as i32 - 12,
            cards_y as i32 + 12,
            &tile.value_label,
            val_px,
            COLOR_TEXT_MAIN,
            true,
        );

        let ix = (cx + border_pad) as i32;
        let iy = (cards_y + card_title_h) as i32;
        let (sw, sh, bytes) = image_to_srgb_rgb8_bytes(&tile.image)?;
        canvas.blit_rgb8_resized(&bytes, sw, sh, ix, iy, img_w, img_h);

        let foot_y = iy + img_h as i32 + 8;
        let foot_text = format!("{} = {}", options.knob, tile.value_label);
        draw_text(&mut canvas, ix + 6, foot_y, &foot_text, 13.0, COLOR_TEXT_MUTED, false);

        records.push(KnobTileRecord {
            role: tile.role.clone(),
            value: tile.value_label.clone(),
            rect: RectPx::new(cx, cards_y, card_w, card_h),
        });
    }

    // Bottom stats strip
    let stats_y = cards_y + card_h + pad;
    let stats_w = canvas_w - 2 * pad;
    canvas.fill_rect(
        pad as i32,
        stats_y as i32,
        stats_w as i32,
        stats_h as i32,
        COLOR_CARD_BG,
    );
    canvas.stroke_rect_inside(
        pad as i32,
        stats_y as i32,
        stats_w as i32,
        stats_h as i32,
        1,
        COLOR_CARD_BORDER,
    );
    let summary = format!(
        "LOW vs HIGH  —  MEAN DIFF: {:.5}   |   MAX DIFF: {:.5}   |   scene unchanged",
        mean_low_high_diff, max_low_high_diff
    );
    draw_text(
        &mut canvas,
        pad as i32 + 14,
        stats_y as i32 + 13,
        &summary,
        15.0,
        if max_low_high_diff > 1e-4 {
            COLOR_TEXT_MAIN
        } else {
            COLOR_ACCENT
        },
        true,
    );

    let image = canvas.into_image()?;
    let data = KnobSheetData {
        schema: "rendom.knob_sheet/1".to_string(),
        target: options.target.clone(),
        knob: options.knob.clone(),
        unit: options.unit.clone(),
        range: options.range.clone(),
        default: options.default_label.clone(),
        see: options.see.clone(),
        at: options.at.clone(),
        current: options.current.clone(),
        mean_low_high_diff,
        max_low_high_diff,
        image_size: [canvas_w, canvas_h],
        tiles: records,
    };

    Ok(KnobSheetResult { image, data })
}

fn low_high_difference(low: &Image, high: &Image) -> Result<(f64, f32), Error> {
    let a = low.to_srgb_rgb_f32().map_err(|e| {
        Error::new(
            Failure::Refused,
            "sheet.invalid_image",
            format!("low knob image cannot be converted to sRGB: {e}"),
            "provide RGB colour images",
        )
    })?;
    let b = high.to_srgb_rgb_f32().map_err(|e| {
        Error::new(
            Failure::Refused,
            "sheet.invalid_image",
            format!("high knob image cannot be converted to sRGB: {e}"),
            "provide RGB colour images",
        )
    })?;
    if a.len() != b.len() || a.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut sum = 0.0f64;
    let mut max_d = 0.0f32;
    for (pa, pb) in a.iter().zip(&b) {
        let dr = (pa[0] - pb[0]).abs();
        let dg = (pa[1] - pb[1]).abs();
        let db = (pa[2] - pb[2]).abs();
        sum += (dr as f64 + dg as f64 + db as f64) / 3.0;
        max_d = max_d.max(dr.max(dg).max(db));
    }
    Ok((sum / a.len() as f64, max_d))
}
