use super::range::Range;
use super::style::look::*;
use super::timeline::Layout;
use rendom_core::{FilmTime, Tick};
use rendom_sheet::{canvas::Canvas, font::Typeface};

pub(super) const TRACK_HEIGHT: f32 = 44.0;
pub(super) const AUTO_KEY_WIDTH: f32 = 84.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum TrackTarget {
    Object,
    Camera,
}

#[derive(Clone, Debug)]
pub(super) struct TrackKey {
    pub index: usize,
    pub tick: Tick,
    pub frame: f64,
    pub corner: bool,
}

#[derive(Clone, Debug)]
pub(super) struct KeyTrackData {
    pub target: TrackTarget,
    pub name: String,
    pub keys: Vec<TrackKey>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum TrackHit {
    AutoKey,
    Key(usize),
    StretchLeft,
    StretchRight,
    Rail,
    Copy,
    Delete,
    More,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BoxSelect {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

#[derive(Clone, Debug)]
pub(super) struct StretchState {
    pub from_idx: usize,
    pub to_idx: usize,
    pub dragging_right: bool,
    pub anchor_tick: i64,
    pub start_span: i64,
    pub factor: f64,
}

#[derive(Clone, Debug)]
pub(super) struct KeyTrack {
    pub bounds: [i32; 4],
    pub auto_key: [i32; 4],
    pub rail: [i32; 4],
    pub copy: Option<[i32; 4]>,
    pub delete: Option<[i32; 4]>,
    pub more: Option<[i32; 4]>,
    pub stretch: Option<([i32; 4], [i32; 4], i32, i32)>,
    pub key_x: Vec<(usize, i32, bool)>,
    pub show_left_name: bool,
    pub compact_right_name: bool,
    pub scale: f32,
}

impl KeyTrack {
    pub fn build(
        layout: Layout,
        range: Range,
        data: &KeyTrackData,
        selected: &[usize],
    ) -> Self {
        let px = |v: f32| layout.px(v);
        let scale = layout.scale;
        let h = px(TRACK_HEIGHT);
        let y = (layout.top - h).max(0);
        let w = layout.width;
        let inset = if (w as f32 / scale) < ROW_TINY_WIDTH {
            px(ROW_INSET_TINY)
        } else if (w as f32 / scale) >= 1600.0 {
            px(ROW_INSET.1)
        } else {
            px(ROW_INSET.0)
        };
        let btn = px(CONTROL_HEIGHT);
        let btn_y = y + (h - btn) / 2;
        let auto_key = [inset, btn_y, btn, btn];
        let rail_left = layout.left;
        let rail_right = layout.right;
        let rail = [rail_left, y, (rail_right - rail_left).max(1), h];

        let left_avail = rail_left - (inset + btn + px(8.0) + px(6.0));
        let show_left_name = left_avail >= px(48.0);

        let right_start = rail_right + px(8.0);
        let right_end = (w - inset).max(right_start);
        let right_avail = right_end - right_start;

        let more_w = px(MORE_WIDTH);
        let act_w = px(40.0);
        let gap = px(2.0);
        let (copy, delete, more, compact_right_name) =
            if right_avail >= px(160.0) {
                let mx = right_end - more_w;
                let dx = mx - gap - act_w;
                let cx = dx - gap - act_w;
                (
                    Some([cx, btn_y, act_w, btn]),
                    Some([dx, btn_y, act_w, btn]),
                    Some([mx, btn_y, more_w, btn]),
                    false,
                )
            } else if right_avail >= more_w {
                let mx = right_end - more_w;
                let has_name_room = !show_left_name && (mx - right_start) >= px(44.0);
                (None, None, Some([mx, btn_y, more_w, btn]), has_name_room)
            } else {
                (None, None, None, false)
            };

        let x_of = |frame: f64| -> i32 {
            rail_left
                + (f64::from(rail_right - rail_left) * range.fraction(frame)).round() as i32
        };

        let mut key_x = Vec::with_capacity(data.keys.len());
        let mut sel_min_x = i32::MAX;
        let mut sel_max_x = i32::MIN;
        let mut sel_count = 0usize;
        for k in &data.keys {
            let kx = x_of(k.frame);
            let is_sel = selected.contains(&k.index);
            if kx >= rail_left - px(8.0) && kx <= rail_right + px(8.0) {
                key_x.push((k.index, kx, is_sel));
            }
            if is_sel {
                sel_min_x = sel_min_x.min(kx);
                sel_max_x = sel_max_x.max(kx);
                sel_count += 1;
            }
        }
        let stretch = (sel_count >= 2 && sel_max_x > sel_min_x).then(|| {
            let catch = px(14.0);
            let top = y + px(1.0);
            let sh = px(16.0);
            let sx0 = sel_min_x.clamp(rail_left, rail_right);
            let sx1 = sel_max_x.clamp(rail_left, rail_right);
            (
                [sx0 - catch / 2, top, catch, sh],
                [sx1 - catch / 2, top, catch, sh],
                sx0,
                sx1,
            )
        });

        Self {
            bounds: [0, y, w, h],
            auto_key,
            rail,
            copy,
            delete,
            more,
            stretch,
            key_x,
            show_left_name,
            compact_right_name,
            scale,
        }
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        rect_has(self.bounds, x, y)
    }

    pub fn hit(&self, x: f32, y: f32) -> Option<TrackHit> {
        if !self.contains(x, y) {
            return None;
        }
        if rect_has(self.auto_key, x, y) {
            return Some(TrackHit::AutoKey);
        }
        if let Some(r) = self.copy && rect_has(r, x, y) {
            return Some(TrackHit::Copy);
        }
        if let Some(r) = self.delete && rect_has(r, x, y) {
            return Some(TrackHit::Delete);
        }
        if let Some(r) = self.more && rect_has(r, x, y) {
            return Some(TrackHit::More);
        }
        if let Some((left_r, right_r, _, _)) = self.stretch {
            if rect_has(left_r, x, y) {
                return Some(TrackHit::StretchLeft);
            }
            if rect_has(right_r, x, y) {
                return Some(TrackHit::StretchRight);
            }
        }
        if rect_has(self.rail, x, y) {
            let key_cy = self.bounds[1] as f32 + 26.0 * self.scale;
            let catch = 14.0 * self.scale;
            if (y - key_cy).abs() <= catch {
                let mut best: Option<(f32, usize)> = None;
                for &(idx, kx, _) in &self.key_x {
                    let dx = (x - kx as f32).abs();
                    if dx <= catch && best.is_none_or(|(bd, _)| dx < bd) {
                        best = Some((dx, idx));
                    }
                }
                if let Some((_, idx)) = best {
                    return Some(TrackHit::Key(idx));
                }
            }
            return Some(TrackHit::Rail);
        }
        None
    }

    pub fn keys_in_box(&self, bx: BoxSelect) -> Vec<usize> {
        let x0 = bx.start[0].min(bx.end[0]);
        let x1 = bx.start[0].max(bx.end[0]);
        self.key_x
            .iter()
            .filter_map(|&(idx, kx, _)| ((kx as f32) >= x0 && (kx as f32) <= x1).then_some(idx))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &self,
        canvas: &mut Canvas,
        font: &Typeface,
        layout: Layout,
        range: Range,
        playhead_frame: u32,
        strikes: &[(String, u32)],
        data: &KeyTrackData,
        selected: &[usize],
        auto_key_on: bool,
        pointer: Option<(f32, f32)>,
        pressed: bool,
        selection_box: Option<BoxSelect>,
        stretch_active: Option<&StretchState>,
        snap_x: Option<i32>,
        time: &FilmTime,
    ) {
        let px = |v: f32| layout.px(v);
        let scale = self.scale;
        let [_, top_y, w, h] = self.bounds;
        let edge = px(PANEL_EDGE_WIDTH).max(1);
        // 1px top border
        canvas.fill_rect(0, 0, w, edge, PANEL_EDGE);

        // Left Auto-key mirror (32x32 icon-only)
        let [ax, ay, aw, ah] = self.auto_key;
        let ak_hov = pointer.is_some_and(|(x, y)| rect_has(self.auto_key, x, y));
        let ak_fill = if ak_hov && pressed {
            Some(PRESSED_FILL)
        } else if auto_key_on {
            Some(ACTIVE_DARK_FILL)
        } else if ak_hov {
            Some(HOVER_FILL)
        } else {
            None
        };
        if let Some(fill) = ak_fill {
            rounded_rect(canvas, ax, ay - top_y, aw, ah, px(BUTTON_RADIUS), fill);
        }
        let ak_ink = if auto_key_on {
            ACTIVE_ORANGE
        } else if ak_hov {
            MAIN_TEXT
        } else {
            SECONDARY_TEXT
        };
        paint_auto_key_icon(
            canvas,
            ax + aw / 2,
            ay - top_y + ah / 2,
            scale,
            ak_ink,
        );

        // Left object/camera name + count when width permits
        if self.show_left_name {
            let lx = ax + aw + px(8.0);
            let max_w = (self.rail[0] - lx - px(6.0)).max(20) as usize;
            let name = fit_text_width(font, &data.name, TIME_LABEL * scale, max_w);
            font.draw(canvas, lx, px(7.0), &name, TIME_LABEL * scale, MAIN_TEXT);
            let count_txt = if data.keys.len() == 1 {
                "1 key".to_owned()
            } else {
                format!("{} keys", data.keys.len())
            };
            font.draw(
                canvas,
                lx,
                px(23.0),
                &count_txt,
                HELP_LABEL * scale,
                SECONDARY_TEXT,
            );
        }

        // Rail area: strikes, playhead hairline, snap guide, stretch bracket, selection box, diamonds
        let rl = self.rail[0];
        let rr = self.rail[0] + self.rail[2];
        let x_of = |frame: f64| -> i32 {
            rl + (f64::from(rr - rl) * range.fraction(frame)).round() as i32
        };
        for (_, sf) in strikes {
            if range.contains(*sf) {
                let sx = x_of(f64::from(*sf));
                if sx >= rl && sx <= rr {
                    canvas.fill_rect(sx, edge + px(4.0), edge, h - edge - px(8.0), PANEL_EDGE);
                }
            }
        }
        if range.contains(playhead_frame) {
            let phx = x_of(f64::from(playhead_frame));
            if phx >= rl && phx <= rr {
                canvas.fill_rect_alpha(phx, edge, edge, h - edge, ACTIVE_ORANGE, 115);
            }
        }
        if let Some(sx) = snap_x && sx >= rl && sx <= rr {
            canvas.fill_rect(sx, edge + px(2.0), edge, h - edge - px(4.0), ACTIVE_ORANGE);
        }

        // Stretch bracket at y=5 when >=2 keys selected
        if let Some((_, _, sx0, sx1)) = self.stretch {
            let by = px(5.0);
            let tick_h = px(8.0);
            let tick_w = px(4.0).max(2);
            if stretch_active.is_some() {
                canvas.fill_rect_alpha(sx0, by, (sx1 - sx0).max(1), h - by - px(4.0), ACTIVE_ORANGE, 28);
            }
            canvas.fill_rect(sx0, by + tick_h / 2, (sx1 - sx0).max(1), edge, ACTIVE_ORANGE);
            canvas.fill_rect(sx0 - tick_w / 2, by, tick_w, tick_h, ACTIVE_ORANGE);
            canvas.fill_rect(sx1 - tick_w / 2, by, tick_w, tick_h, ACTIVE_ORANGE);
            if let Some(st) = stretch_active
                && let (Some(k0), Some(k1)) = (data.keys.get(st.from_idx), data.keys.get(st.to_idx))
            {
                let f0 = time.rate.tick_to_frame(k0.tick).max(0);
                let f1 = time.rate.tick_to_frame(k1.tick).max(0);
                let badge = format!(
                    "F{:05}–F{:05} · {} keys · {:.2}×",
                    f0,
                    f1,
                    st.to_idx - st.from_idx + 1,
                    st.factor
                );
                let sz = HELP_LABEL * scale;
                let (tw, _) = font.measure(&badge, sz);
                let bw = tw as i32 + px(12.0);
                let bh = px(20.0);
                let bx = ((sx0 + sx1 - bw) / 2).clamp(rl, (rr - bw).max(rl));
                let by_pill = px(12.0);
                rounded_rect(canvas, bx, by_pill, bw, bh, px(3.0), MENU);
                canvas.stroke_rect_inside(bx, by_pill, bw, bh, edge, PANEL_EDGE);
                font.draw(canvas, bx + px(6.0), by_pill + px(3.0), &badge, sz, MAIN_TEXT);
            }
        }

        // Selection box (only during active box drag)
        if let Some(bx) = selection_box {
            let x0 = (bx.start[0].min(bx.end[0]).round() as i32).clamp(rl, rr);
            let x1 = (bx.start[0].max(bx.end[0]).round() as i32).clamp(rl, rr);
            let y0 = ((bx.start[1].min(bx.end[1]) - top_y as f32).round() as i32).clamp(edge, h - 1);
            let y1 = ((bx.start[1].max(bx.end[1]) - top_y as f32).round() as i32).clamp(edge, h - 1);
            if x1 > x0 && y1 > y0 {
                canvas.fill_rect_alpha(x0, y0, x1 - x0, y1 - y0, ACTIVE_ORANGE, 31);
                canvas.stroke_rect_inside(x0, y0, x1 - x0, y1 - y0, edge, ACTIVE_ORANGE);
            }
        }

        // Keyframe diamonds at y = 26 logical px (normal first, selected on top)
        let cy = 26.0 * scale;
        for pass_sel in [false, true] {
            for k in &data.keys {
                let is_sel = selected.contains(&k.index);
                if is_sel != pass_sel {
                    continue;
                }
                let kx = x_of(k.frame);
                if kx < rl || kx > rr {
                    continue;
                }
                let is_hov = pointer.is_some_and(|(mx, my)| {
                    (mx - kx as f32).abs() <= 12.0 * scale && (my - (top_y as f32 + cy)).abs() <= 12.0 * scale
                });
                if is_sel {
                    paint_diamond(
                        canvas,
                        [kx as f32, cy],
                        5.0 * scale,
                        2.0 * scale,
                        ACTIVE_DARK_FILL,
                        ACTIVE_ORANGE,
                        k.corner.then_some(ACTIVE_ORANGE),
                        scale,
                    );
                } else {
                    paint_diamond(
                        canvas,
                        [kx as f32, cy],
                        4.0 * scale,
                        1.5 * scale,
                        OVERLAY_PANEL,
                        if is_hov { MAIN_TEXT } else { SECONDARY_TEXT },
                        k.corner.then_some(if is_hov { MAIN_TEXT } else { SECONDARY_TEXT }),
                        scale,
                    );
                }
            }
        }

        // Right controls: Copy / Del / More (or compact name · count + More on narrow widths)
        let label_size = TIME_LABEL * scale;
        let help_size = HELP_LABEL * scale;
        let has_sel = !selected.is_empty();
        if let (Some(cr), Some(dr)) = (self.copy, self.delete) {
            let status_txt = if selected.len() >= 2 {
                format!("{} selected", selected.len())
            } else if data.keys.len() == 1 {
                "1 key".to_owned()
            } else {
                format!("{} keys", data.keys.len())
            };
            let sw = font.measure(&status_txt, help_size).0 as i32;
            let sx = cr[0] - px(8.0) - sw;
            if sx >= rr + px(6.0) {
                font.draw(
                    canvas,
                    sx,
                    (h - px(14.0)) / 2,
                    &status_txt,
                    help_size,
                    SECONDARY_TEXT,
                );
            }
            for (is_del, rect, text) in [(false, cr, "Copy"), (true, dr, "Del")] {
                let [rx, ry, rw, rh] = rect;
                let hov = has_sel && pointer.is_some_and(|(x, y)| rect_has(rect, x, y));
                if hov {
                    rounded_rect(
                        canvas,
                        rx,
                        ry - top_y,
                        rw,
                        rh,
                        px(BUTTON_RADIUS),
                        if pressed { PRESSED_FILL } else { HOVER_FILL },
                    );
                }
                let ink = if !has_sel {
                    DISABLED_TEXT
                } else if is_del && hov {
                    ERROR
                } else {
                    MAIN_TEXT
                };
                let tx = rx + (rw - font.measure(text, label_size).0 as i32) / 2;
                font.draw(
                    canvas,
                    tx,
                    ry - top_y + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    text,
                    label_size,
                    ink,
                );
            }
        } else if self.compact_right_name
            && let Some(mr) = self.more
        {
            let txt = format!("{} · {}", data.name, data.keys.len());
            let max_w = (mr[0] - (rr + px(8.0)) - px(6.0)).max(20) as usize;
            let short = fit_text_width(font, &txt, help_size, max_w);
            let sw = font.measure(&short, help_size).0 as i32;
            font.draw(
                canvas,
                mr[0] - px(6.0) - sw,
                (h - px(14.0)) / 2,
                &short,
                help_size,
                SECONDARY_TEXT,
            );
        }
        if let Some(mr) = self.more {
            let [rx, ry, rw, rh] = mr;
            let hov = pointer.is_some_and(|(x, y)| rect_has(mr, x, y));
            if hov {
                rounded_rect(
                    canvas,
                    rx,
                    ry - top_y,
                    rw,
                    rh,
                    px(BUTTON_RADIUS),
                    if pressed { PRESSED_FILL } else { HOVER_FILL },
                );
            }
            let cy_dots = ry - top_y + rh / 2;
            let cx_dots = rx + rw / 2;
            let r = (1.5 * scale).round().max(1.0) as i32;
            let step = (4.5 * scale).round() as i32;
            let dot_ink = if hov { MAIN_TEXT } else { SECONDARY_TEXT };
            for dx in [-step, 0, step] {
                canvas.fill_rect(cx_dots + dx - r / 2, cy_dots - r / 2, r.max(2), r.max(2), dot_ink);
            }
        }
    }
}

/// Paints `auto-key.svg` (16x16 diamond + small bottom-right `+`, 1.5px stroke).
pub(super) fn paint_auto_key_icon(
    canvas: &mut Canvas,
    cx: i32,
    cy: i32,
    scale: f32,
    colour: [u8; 3],
) {
    let s = scale;
    let ox = cx as f32 - 8.0 * s;
    let oy = cy as f32 - 8.0 * s;
    let stroke = (1.5 * s).max(1.0);
    let p = |x: f32, y: f32| [ox + x * s, oy + y * s];
    // Diamond: (7, 1.5) -> (12.5, 7) -> (7, 12.5) -> (1.5, 7)
    let pts = [p(7.0, 1.5), p(12.5, 7.0), p(7.0, 12.5), p(1.5, 7.0)];
    for i in 0..4 {
        draw_aa_line(canvas, pts[i], pts[(i + 1) % 4], stroke, colour);
    }
    // Small plus: (12.5, 10) -> (12.5, 15) and (10, 12.5) -> (15, 12.5)
    draw_aa_line(canvas, p(12.5, 10.0), p(12.5, 15.0), stroke, colour);
    draw_aa_line(canvas, p(10.0, 12.5), p(15.0, 12.5), stroke, colour);
}

#[allow(clippy::too_many_arguments)]
fn paint_diamond(
    canvas: &mut Canvas,
    centre: [f32; 2],
    radius: f32,
    stroke: f32,
    fill: [u8; 3],
    edge: [u8; 3],
    corner_dot: Option<[u8; 3]>,
    scale: f32,
) {
    let outer = radius + 0.65;
    let inner = (radius - stroke * 1.15).max(0.0);
    let x0 = (centre[0] - outer - 1.0).floor() as i32;
    let x1 = (centre[0] + outer + 1.0).ceil() as i32;
    let y0 = (centre[1] - outer - 1.0).floor() as i32;
    let y1 = (centre[1] + outer + 1.0).ceil() as i32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = (x as f32 + 0.5 - centre[0]).abs() + (y as f32 + 0.5 - centre[1]).abs();
            if d > outer {
                continue;
            }
            if d >= inner {
                let a = (outer - d).clamp(0.0, 1.0);
                canvas.blend_pixel(x, y, edge, (a * 255.0).round() as u8);
            } else {
                canvas.blend_pixel(x, y, fill, 255);
            }
        }
    }
    if let Some(dot_colour) = corner_dot {
        let side = (2.0 * scale).round().max(2.0) as i32;
        let dx = (centre[0] - side as f32 * 0.5).round() as i32;
        let dy = (centre[1] - side as f32 * 0.5).round() as i32;
        canvas.fill_rect(dx, dy, side, side, dot_colour);
    }
}

fn draw_aa_line(canvas: &mut Canvas, a: [f32; 2], b: [f32; 2], stroke: f32, colour: [u8; 3]) {
    let r = stroke * 0.5 + 0.5;
    let x0 = (a[0].min(b[0]) - r).floor() as i32;
    let x1 = (a[0].max(b[0]) + r).ceil() as i32;
    let y0 = (a[1].min(b[1]) - r).floor() as i32;
    let y1 = (a[1].max(b[1]) + r).ceil() as i32;
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let denom = (dx * dx + dy * dy).max(1e-4);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let t = (((px - a[0]) * dx + (py - a[1]) * dy) / denom).clamp(0.0, 1.0);
            let d = (px - (a[0] + dx * t)).hypot(py - (a[1] + dy * t));
            let cov = (r - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                canvas.blend_pixel(x, y, colour, (cov * 255.0).round() as u8);
            }
        }
    }
}

fn rounded_rect(canvas: &mut Canvas, x: i32, y: i32, w: i32, h: i32, radius: i32, colour: [u8; 3]) {
    let r = radius.min(w / 2).min(h / 2).max(0) as f32;
    for row in 0..h {
        for col in 0..w {
            let fx = col as f32 + 0.5;
            let fy = row as f32 + 0.5;
            let cx = fx.clamp(r, (w as f32 - r).max(r));
            let cy = fy.clamp(r, (h as f32 - r).max(r));
            let d = (fx - cx).hypot(fy - cy);
            let cov = (r + 0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                canvas.blend_pixel(x + col, y + row, colour, (cov * 255.0).round() as u8);
            }
        }
    }
}

fn fit_text_width(font: &Typeface, label: &str, size: f32, width: usize) -> String {
    if font.measure(label, size).0 as usize <= width {
        return label.to_owned();
    }
    let mut s = label.to_owned();
    while s.pop().is_some() {
        let cand = format!("{s}…");
        if font.measure(&cand, size).0 as usize <= width {
            return cand;
        }
    }
    "…".into()
}

fn rect_has([x, y, w, h]: [i32; 4], px: f32, py: f32) -> bool {
    (x..x + w).contains(&(px as i32)) && (y..y + h).contains(&(py as i32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::play::timeline::RowMetrics;

    #[test]
    fn key_track_aligns_rail_to_ruler_and_adapts_at_390px() {
        let data = KeyTrackData {
            target: TrackTarget::Object,
            name: "lantern".into(),
            keys: vec![
                TrackKey { index: 0, tick: Tick(0), frame: 0.0, corner: false },
                TrackKey { index: 1, tick: Tick(24_000), frame: 12.0, corner: false },
                TrackKey { index: 2, tick: Tick(48_000), frame: 24.0, corner: true },
            ],
        };
        let range = Range { first: 0.0, last: 47.0 };

        // 1280px wide: full left name, full Copy/Del/More right controls, rail exact match.
        let wide = Layout::resolve((1280, 720), 1.0, RowMetrics::base(), None).unwrap();
        let track = KeyTrack::build(wide, range, &data, &[1, 2]);
        assert_eq!(track.bounds[3], 44);
        assert_eq!(track.rail[0], wide.left);
        assert_eq!(track.rail[0] + track.rail[2], wide.right);
        assert!(track.show_left_name);
        assert!(track.copy.is_some() && track.delete.is_some() && track.more.is_some());
        assert!(track.stretch.is_some());
        let kx1 = track.key_x[1].1 as f32;
        assert_eq!(track.hit(kx1, track.bounds[1] as f32 + 26.0), Some(TrackHit::Key(1)));

        // 390px narrow: Auto-key mirror stays on left, rail NEVER shrinks, Copy/Del collapse into More.
        let narrow = Layout::resolve((390, 420), 1.0, RowMetrics::base(), None).unwrap();
        let ntrack = KeyTrack::build(narrow, range, &data, &[1]);
        assert_eq!(ntrack.rail[0], narrow.left);
        assert_eq!(ntrack.rail[0] + ntrack.rail[2], narrow.right);
        assert!(!ntrack.show_left_name);
        assert!(ntrack.copy.is_none() && ntrack.delete.is_none());
        assert!(ntrack.more.is_some());
    }
}
