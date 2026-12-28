//! Embedded DejaVu Sans Mono font rendering for crisp, deterministic sheet typography.
//!
//! Font files (`DejaVuSansMono.ttf`, `DejaVuSansMono-Bold.ttf`) and their Bitstream Vera / Arev
//! licence (`LICENSE_DEJAVU.txt`) live in `crates/rendom-sheet/assets/fonts/`.

use crate::canvas::{Canvas, Rgb};
use fontdue::{Font, FontSettings};
use std::sync::OnceLock;

static FONT_REGULAR_BYTES: &[u8] = include_bytes!("../assets/fonts/DejaVuSansMono.ttf");
static FONT_BOLD_BYTES: &[u8] = include_bytes!("../assets/fonts/DejaVuSansMono-Bold.ttf");

static FONT_REGULAR: OnceLock<Font> = OnceLock::new();
static FONT_BOLD: OnceLock<Font> = OnceLock::new();

fn font(bold: bool) -> &'static Font {
    if bold {
        FONT_BOLD.get_or_init(|| {
            Font::from_bytes(FONT_BOLD_BYTES, FontSettings::default())
                .expect("embedded DejaVuSansMono-Bold.ttf must parse")
        })
    } else {
        FONT_REGULAR.get_or_init(|| {
            Font::from_bytes(FONT_REGULAR_BYTES, FontSettings::default())
                .expect("embedded DejaVuSansMono.ttf must parse")
        })
    }
}

/// An optional operating-system typeface. Falls back to the embedded sheet font.
pub struct Typeface(Option<Font>);

impl Typeface {
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(Font::from_bytes(bytes, FontSettings::default()).ok())
    }

    pub fn measure(&self, text: &str, px: f32) -> (u32, u32) {
        measure_with(self.0.as_ref().unwrap_or_else(|| font(false)), text, px)
    }

    pub fn draw(&self, canvas: &mut Canvas, x: i32, y: i32, text: &str, px: f32, color: Rgb) {
        draw_with(self.0.as_ref().unwrap_or_else(|| font(false)), canvas, x, y, text, px, color)
    }
}

/// Returns `(width_px, line_height_px)` for a single line of text at `px` pixels.
pub fn measure_text(text: &str, px: f32, bold: bool) -> (u32, u32) {
    measure_with(font(bold), text, px)
}

fn measure_with(f: &Font, text: &str, px: f32) -> (u32, u32) {
    let line_h = f
        .horizontal_line_metrics(px)
        .map(|m| m.new_line_size.ceil().max(px))
        .unwrap_or(px * 1.2) as u32;
    let mut pen_x = 0.0f32;
    for ch in text.chars() {
        let m = f.metrics(ch, px);
        pen_x += m.advance_width;
    }
    (pen_x.ceil().max(0.0) as u32, line_h)
}

/// Draws a single line of text anchored at its top-left corner `(x, y)`.
pub fn draw_text(canvas: &mut Canvas, x: i32, y: i32, text: &str, px: f32, color: Rgb, bold: bool) {
    draw_with(font(bold), canvas, x, y, text, px, color);
}

fn draw_with(f: &Font, canvas: &mut Canvas, x: i32, y: i32, text: &str, px: f32, color: Rgb) {
    let ascent = f
        .horizontal_line_metrics(px)
        .map(|m| m.ascent)
        .unwrap_or(px * 0.8);
    let baseline_y = y as f32 + ascent;
    let mut pen_x = x as f32;

    for ch in text.chars() {
        let (metrics, bitmap) = f.rasterize(ch, px);
        if metrics.width > 0 && metrics.height > 0 {
            let gx = (pen_x + metrics.xmin as f32).round() as i32;
            let gy = (baseline_y - metrics.height as f32 - metrics.ymin as f32).round() as i32;
            for row in 0..metrics.height {
                let py = gy + row as i32;
                let row_off = row * metrics.width;
                for col in 0..metrics.width {
                    let cov = bitmap[row_off + col];
                    if cov > 0 {
                        canvas.blend_pixel(gx + col as i32, py, color, cov);
                    }
                }
            }
        }
        pen_x += metrics.advance_width;
    }
}

/// Draws text horizontally centred around `cx`, top at `y`.
pub fn draw_text_centered(
    canvas: &mut Canvas,
    cx: i32,
    y: i32,
    text: &str,
    px: f32,
    color: Rgb,
    bold: bool,
) {
    let (w, _) = measure_text(text, px, bold);
    draw_text(canvas, cx - (w as i32) / 2, y, text, px, color, bold);
}

/// Draws text right-aligned to `right_x`, top at `y`.
pub fn draw_text_right(
    canvas: &mut Canvas,
    right_x: i32,
    y: i32,
    text: &str,
    px: f32,
    color: Rgb,
    bold: bool,
) {
    let (w, _) = measure_text(text, px, bold);
    draw_text(canvas, right_x - w as i32, y, text, px, color, bold);
}

/// Draws a text pill (filled background + optional 1px border + text) anchored at top-left `(x, y)`.
/// Returns the rendered `(width, height)` of the pill.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_pill(
    canvas: &mut Canvas,
    x: i32,
    y: i32,
    text: &str,
    px: f32,
    fg: Rgb,
    bg: Rgb,
    border: Option<Rgb>,
    pad_x: i32,
    pad_y: i32,
    bold: bool,
) -> (u32, u32) {
    let (tw, th) = measure_text(text, px, bold);
    let w = tw as i32 + 2 * pad_x;
    let h = th as i32 + 2 * pad_y;
    canvas.fill_rect(x, y, w, h, bg);
    if let Some(bc) = border {
        canvas.stroke_rect_inside(x, y, w, h, 1, bc);
    }
    draw_text(canvas, x + pad_x, y + pad_y, text, px, fg, bold);
    (w.max(0) as u32, h.max(0) as u32)
}

/// Draws a text pill centred at `(cx, cy)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_pill_centered(
    canvas: &mut Canvas,
    cx: i32,
    cy: i32,
    text: &str,
    px: f32,
    fg: Rgb,
    bg: Rgb,
    border: Option<Rgb>,
    pad_x: i32,
    pad_y: i32,
    bold: bool,
) -> (u32, u32) {
    let (tw, th) = measure_text(text, px, bold);
    let w = tw as i32 + 2 * pad_x;
    let h = th as i32 + 2 * pad_y;
    let x = cx - w / 2;
    let y = cy - h / 2;
    draw_text_pill(canvas, x, y, text, px, fg, bg, border, pad_x, pad_y, bold)
}

/// Wraps `text` into lines whose rendered width fits within `max_width_px`.
pub fn wrap_text(text: &str, max_width_px: u32, px: f32, bold: bool) -> Vec<String> {
    if max_width_px == 0 {
        return vec![text.to_string()];
    }
    let mut lines = Vec::new();
    for raw_line in text.lines() {
        let mut current = String::new();
        for word in raw_line.split_whitespace() {
            let candidate = if current.is_empty() {
                word.to_string()
            } else {
                format!("{current} {word}")
            };
            if measure_text(&candidate, px, bold).0 <= max_width_px {
                current = candidate;
            } else {
                if !current.is_empty() {
                    lines.push(current);
                }
                if measure_text(word, px, bold).0 <= max_width_px {
                    current = word.to_string();
                } else {
                    // Hard-break an overly long token on character boundaries.
                    let mut chunk = String::new();
                    for ch in word.chars() {
                        let mut next = chunk.clone();
                        next.push(ch);
                        if !chunk.is_empty() && measure_text(&next, px, bold).0 > max_width_px {
                            lines.push(chunk);
                            chunk = ch.to_string();
                        } else {
                            chunk = next;
                        }
                    }
                    current = chunk;
                }
            }
        }
        if !current.is_empty() || raw_line.is_empty() {
            lines.push(current);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}
