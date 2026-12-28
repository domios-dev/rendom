//! Diagnostic overlay (3-grey squint map, focus, lines, masses, warning markers) and numbered
//! search contact sheets with large legible tile numbers.

use crate::commands::compose::metrics::FrameReport;
use rendom_core::Error;
use rendom_image::Image;
use rendom_sheet::canvas::{Canvas, Rgb, image_to_srgb_rgb8_bytes};
use rendom_sheet::font::{draw_text, draw_text_pill, draw_text_right, measure_text};

const BG: Rgb = [18, 22, 28];
const HEADER_BG: Rgb = [13, 16, 22];
const TILE_BG: Rgb = [28, 34, 44];
const TILE_BORDER: Rgb = [68, 78, 94];
const OUTSIDER_BORDER: Rgb = [86, 168, 178];
const TEXT_MAIN: Rgb = [244, 248, 252];
const TEXT_MUTED: Rgb = [168, 180, 198];

const NUM_PILL_BG: Rgb = [246, 190, 62];
const NUM_PILL_FG: Rgb = [18, 20, 26];
const OUTSIDER_BG: Rgb = [36, 98, 108];
const OUTSIDER_FG: Rgb = [232, 248, 250];

const GREY_DARK: Rgb = [28, 32, 38];
const GREY_MID: Rgb = [128, 134, 144];
const GREY_LIGHT: Rgb = [232, 236, 242];

const COL_THIRDS: Rgb = [210, 218, 230];
const COL_HORIZON: Rgb = [72, 220, 240];
const COL_FOCUS: Rgb = [90, 236, 132];
const COL_FULCRUM: Rgb = [88, 176, 255];
const COL_LINE_HIT: Rgb = [76, 228, 136];
const COL_LINE_MISS: Rgb = [244, 178, 68];
const COL_WARN: Rgb = [246, 74, 74];
const COL_SKYLINE: Rgb = [234, 112, 246];
const COL_PATH: Rgb = [252, 210, 74];

/// One candidate tile for the numbered composition search sheet.
pub struct SearchTile {
    pub number: usize,
    pub image: Image,
    pub line1: String,
    pub line2: String,
    pub is_outsider: bool,
    pub warnings: u32,
}

fn draw_thick_line(canvas: &mut Canvas, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb) {
    canvas.draw_line(x0, y0, x1, y1, color);
    canvas.draw_line(x0 + 1, y0, x1 + 1, y1, color);
    canvas.draw_line(x0, y0 + 1, x1, y1 + 1, color);
}

fn draw_circle_outline(canvas: &mut Canvas, cx: i32, cy: i32, radius: i32, color: Rgb) {
    let r2_hi = (radius + 1) * (radius + 1);
    let r2_lo = (radius - 2).max(0) * (radius - 2).max(0);
    for dy in -(radius + 1)..=(radius + 1) {
        for dx in -(radius + 1)..=(radius + 1) {
            let d2 = dx * dx + dy * dy;
            if d2 <= r2_hi && d2 >= r2_lo {
                canvas.set_pixel(cx + dx, cy + dy, color);
            }
        }
    }
}

/// Renders a diagnostic overlay plate: left = annotated picture (thirds, horizon, focus box,
/// silhouette contour, leading lines, fulcrum, warning callouts); right = 3-grey squint map.
pub fn render_diagnostic_overlay(
    rgb: &[f32],
    src_w: u32,
    src_h: u32,
    report: &FrameReport,
) -> Result<Image, Error> {
    let ov = &report.overlay;
    // Cap each panel width around 640px so the 2-panel diagnostic plate stays crisp and fast.
    let panel_w = src_w.clamp(320, 640);
    let panel_h = ((f64::from(panel_w) * f64::from(src_h) / f64::from(src_w.max(1)))
        .round()
        .max(180.0)) as u32;

    let pad = 16u32;
    let header_h = 54u32;
    let footer_h = 66u32;
    let canvas_w = pad * 3 + panel_w * 2;
    let canvas_h = header_h + pad + panel_h + footer_h;

    let mut canvas = Canvas::new(canvas_w, canvas_h, BG)?;
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, HEADER_BG);

    let title = match &report.subject {
        Some(sub) => format!("COMPOSE CHECK  |  subject: {sub}"),
        None => "COMPOSE CHECK".into(),
    };
    let summary = format!(
        "3-grey {:.0}/{:.0}/{:.0}%  |  rest {:.0}%  |  warnings: {}",
        ov.dark_share * 100.0,
        ov.mid_share * 100.0,
        ov.light_share * 100.0,
        report.features.rest_share * 100.0,
        report.warnings.len()
    );
    let summary_col = if report.warnings.is_empty() { COL_FOCUS } else { COL_WARN };
    if canvas_w < 920 {
        draw_text(&mut canvas, pad as i32, 8, &title, 16.0, TEXT_MAIN, true);
        draw_text(&mut canvas, pad as i32, 30, &summary, 13.0, summary_col, true);
    } else {
        draw_text(&mut canvas, pad as i32, 16, &title, 20.0, TEXT_MAIN, true);
        draw_text_right(
            &mut canvas,
            (canvas_w - pad) as i32,
            19,
            &summary,
            14.0,
            summary_col,
            true,
        );
    }

    // Prepare source rgb8 and 3-grey rgb8 buffers
    let mut src_rgb8 = Vec::with_capacity((src_w * src_h * 3) as usize);
    for &c in rgb {
        src_rgb8.push((c.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let mut grey_rgb8 = Vec::with_capacity((src_w * src_h * 3) as usize);
    for &g in &ov.three_greys {
        let col = match g {
            0 => GREY_DARK,
            1 => GREY_MID,
            _ => GREY_LIGHT,
        };
        grey_rgb8.extend_from_slice(&col);
    }

    let lx = pad as i32;
    let rx = (pad * 2 + panel_w) as i32;
    let py = (header_h + pad) as i32;

    canvas.blit_rgb8_resized(&src_rgb8, src_w, src_h, lx, py, panel_w, panel_h);
    canvas.blit_rgb8_resized(&grey_rgb8, src_w, src_h, rx, py, panel_w, panel_h);

    let to_lx = |pts: f64| lx + (pts / 100.0 * f64::from(panel_w)).round() as i32;
    let to_rx = |pts: f64| rx + (pts / 100.0 * f64::from(panel_w)).round() as i32;
    let to_y = |pts: f64| py + (pts / 100.0 * f64::from(panel_h)).round() as i32;

    // Subtle rule-of-thirds grid on left panel
    for frac in [1.0 / 3.0, 2.0 / 3.0] {
        let gx = lx + (frac * f64::from(panel_w)).round() as i32;
        let gy = py + (frac * f64::from(panel_h)).round() as i32;
        for y in py..(py + panel_h as i32) {
            if (y - py) % 6 < 3 {
                canvas.blend_pixel(gx, y, COL_THIRDS, 70);
            }
        }
        for x in lx..(lx + panel_w as i32) {
            if (x - lx) % 6 < 3 {
                canvas.blend_pixel(x, gy, COL_THIRDS, 70);
            }
        }
    }

    // Horizon line on both panels
    if let Some(hy) = ov.horizon_y
        && (0.0..=100.0).contains(&hy)
    {
        let y = to_y(hy);
        canvas.draw_dashed_hline(lx, lx + panel_w as i32, y, 8, 5, COL_HORIZON);
        canvas.draw_dashed_hline(lx, lx + panel_w as i32, y + 1, 8, 5, COL_HORIZON);
        canvas.draw_dashed_hline(rx, rx + panel_w as i32, y, 8, 5, COL_HORIZON);
        draw_text_pill(&mut canvas, lx + 6, (y - 18).max(py + 4), "HORIZON", 11.0, HEADER_BG, COL_HORIZON, None, 4, 2, true);
    }

    // Rest-area tint on right panel (subtle blue-grey dots on calm cells)
    if ov.rest_grid_cols > 0 && ov.rest_grid_rows > 0 {
        let cw = panel_w / ov.rest_grid_cols;
        let ch = panel_h / ov.rest_grid_rows;
        for gy in 0..ov.rest_grid_rows {
            for gx in 0..ov.rest_grid_cols {
                if ov.rest_grid[(gy * ov.rest_grid_cols + gx) as usize] {
                    let cx = rx + (gx * cw + cw / 2) as i32;
                    let cy = py + (gy * ch + ch / 2) as i32;
                    canvas.fill_rect_alpha(cx - 2, cy - 2, 4, 4, [66, 174, 210], 140);
                }
            }
        }
    }

    // Leading lines on left panel
    for seg in &ov.lines {
        let col = if seg.hits_focus { COL_LINE_HIT } else { COL_LINE_MISS };
        draw_thick_line(&mut canvas, to_lx(seg.x0), to_y(seg.y0), to_lx(seg.x1), to_y(seg.y1), col);
    }

    // Land skyline & leading path overlays
    for pair in ov.skyline_screen.windows(2) {
        draw_thick_line(&mut canvas, to_lx(pair[0][0]), to_y(pair[0][1]), to_lx(pair[1][0]), to_y(pair[1][1]), COL_SKYLINE);
        draw_thick_line(&mut canvas, to_rx(pair[0][0]), to_y(pair[0][1]), to_rx(pair[1][0]), to_y(pair[1][1]), COL_SKYLINE);
    }
    for pair in ov.leading_line_screen.windows(2) {
        draw_thick_line(&mut canvas, to_lx(pair[0][0]), to_y(pair[0][1]), to_lx(pair[1][0]), to_y(pair[1][1]), COL_PATH);
    }

    // Subject silhouette contour on left panel (mapped from source mask)
    if ov.subject_mask.len() == (src_w * src_h) as usize {
        let sw = src_w as usize;
        let sh = src_h as usize;
        for py_rel in 0..panel_h {
            let sy = ((py_rel as usize) * sh / panel_h as usize).min(sh - 1);
            for px_rel in 0..panel_w {
                let sx = ((px_rel as usize) * sw / panel_w as usize).min(sw - 1);
                if !ov.subject_mask[sy * sw + sx] {
                    continue;
                }
                let edge = (sx > 0 && !ov.subject_mask[sy * sw + sx - 1])
                    || (sx + 1 < sw && !ov.subject_mask[sy * sw + sx + 1])
                    || (sy > 0 && !ov.subject_mask[(sy - 1) * sw + sx])
                    || (sy + 1 < sh && !ov.subject_mask[(sy + 1) * sw + sx]);
                if edge {
                    canvas.set_pixel(lx + px_rel as i32, py + py_rel as i32, COL_FOCUS);
                }
            }
        }
    }

    // Subject focus box on both panels
    if let Some(sb) = ov.subject_box {
        let bx0 = to_lx(sb[0]).clamp(lx, lx + panel_w as i32 - 2);
        let by0 = to_y(sb[1]).clamp(py, py + panel_h as i32 - 2);
        let bx1 = to_lx(sb[2]).clamp(bx0 + 2, lx + panel_w as i32);
        let by1 = to_y(sb[3]).clamp(by0 + 2, py + panel_h as i32);
        canvas.stroke_rect_inside(bx0, by0, bx1 - bx0, by1 - by0, 2, COL_FOCUS);

        let rbx0 = to_rx(sb[0]).clamp(rx, rx + panel_w as i32 - 2);
        let rbx1 = to_rx(sb[2]).clamp(rbx0 + 2, rx + panel_w as i32);
        canvas.stroke_rect_inside(rbx0, by0, rbx1 - rbx0, by1 - by0, 2, COL_FOCUS);
    }

    // Visual-weight fulcrum marker on left panel
    let fx = to_lx(ov.fulcrum[0]).clamp(lx + 6, lx + panel_w as i32 - 6);
    let fy = to_y(ov.fulcrum[1]).clamp(py + 6, py + panel_h as i32 - 6);
    draw_circle_outline(&mut canvas, fx, fy, 7, COL_FULCRUM);
    canvas.fill_rect(fx - 2, fy - 2, 5, 5, COL_FULCRUM);

    // Warning markers on left panel
    for (idx, (pt, _rule)) in ov.warnings.iter().enumerate() {
        let wx = to_lx(pt[0]).clamp(lx + 14, lx + panel_w as i32 - 14);
        let wy = to_y(pt[1]).clamp(py + 14, py + panel_h as i32 - 14);
        draw_circle_outline(&mut canvas, wx, wy, 14, COL_WARN);
        draw_text_pill(
            &mut canvas,
            wx + 12,
            (wy - 10).clamp(py + 4, py + panel_h as i32 - 22),
            &format!("!{}", idx + 1),
            13.0,
            TEXT_MAIN,
            COL_WARN,
            None,
            5,
            2,
            true,
        );
    }

    // Panel borders & labels
    canvas.stroke_rect_inside(lx, py, panel_w as i32, panel_h as i32, 1, TILE_BORDER);
    canvas.stroke_rect_inside(rx, py, panel_w as i32, panel_h as i32, 1, TILE_BORDER);
    draw_text_pill(&mut canvas, lx + 8, py + 8, "FRAME + GUIDES", 12.0, TEXT_MAIN, HEADER_BG, Some(TILE_BORDER), 6, 3, true);
    draw_text_pill(&mut canvas, rx + 8, py + 8, "3-GREY SQUINT + REST", 12.0, TEXT_MAIN, HEADER_BG, Some(TILE_BORDER), 6, 3, true);

    // Footer legend
    let fy_text = py + panel_h as i32 + 12;
    draw_text(
        &mut canvas,
        lx,
        fy_text,
        "GREEN: focus & converging lines   CYAN: horizon   BLUE dot: weight fulcrum   AMBER: lines   RED !N: warnings",
        13.0,
        TEXT_MUTED,
        false,
    );
    let warn_line = if report.warnings.is_empty() {
        "No warnings.".to_owned()
    } else {
        report
            .warnings
            .iter()
            .enumerate()
            .map(|(i, w)| format!("!{} {} ({:.0},{:.0})", i + 1, w.rule, w.place[0], w.place[1]))
            .collect::<Vec<_>>()
            .join("   |   ")
    };
    draw_text(
        &mut canvas,
        lx,
        fy_text + 24,
        &warn_line,
        14.0,
        if report.warnings.is_empty() { COL_FOCUS } else { COL_WARN },
        true,
    );

    canvas.into_image()
}

/// Renders the composition search sheet (9 to 12 diverse views) with LARGE bold tile numbers.
pub fn render_search_sheet(
    tiles: &[SearchTile],
    title: &str,
    subtitle: &str,
    columns: u32,
    thumb_width: u32,
) -> Result<Image, Error> {
    let cols = columns.max(1).min(tiles.len().max(1) as u32);
    let first_size = tiles[0].image.size();
    let thumb_w = thumb_width.max(240);
    let thumb_h = ((f64::from(thumb_w) * f64::from(first_size.height) / f64::from(first_size.width.max(1)))
        .round()
        .clamp(120.0, 900.0)) as u32;

    let pad = 16u32;
    let header_h = 68u32;
    let caption_h = 52u32;
    let border_pad = 4u32;
    let tile_w = thumb_w + 2 * border_pad;
    let tile_h = thumb_h + caption_h + 2 * border_pad;

    let rows = (tiles.len() as u32).div_ceil(cols);
    let canvas_w = pad + cols * (tile_w + pad);
    let canvas_h = header_h + pad + rows * (tile_h + pad);

    let mut canvas = Canvas::new(canvas_w, canvas_h, BG)?;
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, HEADER_BG);
    draw_text(&mut canvas, pad as i32, 14, title, 24.0, TEXT_MAIN, true);
    draw_text(&mut canvas, pad as i32, 44, subtitle, 14.0, TEXT_MUTED, false);
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        24,
        &format!("{} views  |  choose N with: rendom compose choose N", tiles.len()),
        15.0,
        NUM_PILL_BG,
        true,
    );

    for (idx, tile) in tiles.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let tx = pad + col * (tile_w + pad);
        let ty = header_h + pad + row * (tile_h + pad);

        canvas.fill_rect(tx as i32, ty as i32, tile_w as i32, tile_h as i32, TILE_BG);
        let border = if tile.is_outsider { OUTSIDER_BORDER } else { TILE_BORDER };
        canvas.stroke_rect_inside(tx as i32, ty as i32, tile_w as i32, tile_h as i32, 2, border);

        let img_x = (tx + border_pad) as i32;
        let img_y = (ty + border_pad) as i32;
        let (sw, sh, bytes) = image_to_srgb_rgb8_bytes(&tile.image)?;
        canvas.blit_rgb8_resized(&bytes, sw, sh, img_x, img_y, thumb_w, thumb_h);

        // LARGE bold tile number in top-left corner so the owner/critic can read it effortlessly
        let num_str = format!("{}", tile.number);
        let num_px = (thumb_w as f32 * 0.11).clamp(32.0, 48.0);
        draw_text_pill(
            &mut canvas,
            img_x + 8,
            img_y + 8,
            &num_str,
            num_px,
            NUM_PILL_FG,
            NUM_PILL_BG,
            Some(HEADER_BG),
            12,
            5,
            true,
        );

        // Top-right badge for author's baseline (#0) or exploratory outsider
        if tile.number == 0 {
            let label = "AUTHOR";
            let (lw, _) = measure_text(label, 12.0, true);
            draw_text_pill(
                &mut canvas,
                img_x + thumb_w as i32 - lw as i32 - 20,
                img_y + 8,
                label,
                12.0,
                TEXT_MAIN,
                [56, 86, 140],
                None,
                6,
                3,
                true,
            );
        } else if tile.is_outsider {
            let label = "OUTSIDER";
            let (lw, _) = measure_text(label, 12.0, true);
            draw_text_pill(
                &mut canvas,
                img_x + thumb_w as i32 - lw as i32 - 20,
                img_y + 8,
                label,
                12.0,
                OUTSIDER_FG,
                OUTSIDER_BG,
                None,
                6,
                3,
                true,
            );
        }

        // Caption strip below tile
        let cap_y = img_y + thumb_h as i32 + 7;
        draw_text(&mut canvas, img_x + 6, cap_y, &tile.line1, 13.0, TEXT_MAIN, true);
        let line2_col = if tile.warnings > 0 { COL_LINE_MISS } else { TEXT_MUTED };
        draw_text(&mut canvas, img_x + 6, cap_y + 21, &tile.line2, 12.0, line2_col, false);
    }

    canvas.into_image()
}
