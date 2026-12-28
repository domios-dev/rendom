//! Native Play-family UI for the quiet background work line ([`WorkBar`], panel 19),
//! the unified local+farm Jobs popover ([`JobsPopover`], panel 20), and its action tooltip
//! (panel 21), following Iris's `iris-background` and `iris-jobs` specs.

use super::jobs_feed::{JobsView, format_duration_short};
use super::style::look::*;
use super::timeline::{Layout, Panel, Surface, fit_text, panel, rounded};
use rendom_core::Error;
use rendom_jobs::{JobEntry, JobKind, JobState};
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::Typeface;

pub(super) const PANEL_WORK_BAR: usize = 19;
pub(super) const PANEL_JOBS_POPOVER: usize = 20;
pub(super) const PANEL_JOBS_TOOLTIP: usize = 21;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum JobsUiAction {
    TogglePopover,
    ClosePopover,
    First(String),
    Stop(String),
}

/// Bottom-left quiet work/fault line + 28×28 chevron button (shared paint & hit geometry).
#[derive(Clone, Copy)]
pub(super) struct WorkBar {
    pub pill: [i32; 4],
    pub hit_pill: [i32; 4],
    pub chevron: [i32; 4],
    pub open: bool,
}

impl WorkBar {
    pub fn new(
        layout: Layout,
        summary: Option<&str>,
        fault: Option<&str>,
        open: bool,
        stack_y: i32,
        track_height: i32,
        avoid_right: Option<[i32; 4]>,
    ) -> Self {
        let inset = layout.px(20.0);
        let height = layout.px(30.0);
        let gap_y = layout.px(12.0);
        let pad = layout.px(10.0);
        let gap = layout.px(8.0);
        let chev_size = layout.px(28.0);

        let text_len = match (summary, fault) {
            (Some(s), Some(f)) => s.chars().count() + f.chars().count() + 7,
            (Some(s), None) => s.chars().count() + 2,
            (None, Some(f)) => f.chars().count() + 2,
            (None, None) => "No jobs running".len() + 2,
        };
        let ideal_pill = pad * 2 + layout.px(6.0 + 8.0) + layout.px((text_len as f32 * 6.8).max(80.0));
        let max_total = (layout.width - 2 * inset).max(layout.px(160.0));
        let max_pill = layout
            .px(440.0)
            .min((max_total - gap - chev_size).max(layout.px(120.0)));
        let mut pill_w = ideal_pill.min(max_pill);

        let x = inset;
        let mut y = (layout.top - track_height - gap_y - height - stack_y).max(inset);
        if let Some([rx, ry, _rw, rh]) = avoid_right {
            let clearance = layout.px(12.0);
            let overlaps_y = y < ry + rh && y + height > ry;
            let total_w = pill_w + gap + chev_size;
            if overlaps_y && x + total_w + clearance > rx {
                let avail_pill = rx - x - clearance - gap - chev_size;
                if avail_pill >= layout.px(130.0) {
                    pill_w = pill_w.min(avail_pill);
                } else {
                    y = (ry - clearance - height).max(inset);
                }
            }
        }

        // 32 px hit height without moving the 30 px ink surface (exact Iris spec).
        let hit_y = (y - layout.px(1.0)).max(0);
        let hit_h = height + layout.px(2.0);
        let chev_x = x + pill_w + gap;
        let chev_y = y + (height - chev_size) / 2;

        Self {
            pill: [x, y, pill_w, height],
            hit_pill: [x, hit_y, pill_w, hit_h],
            chevron: [chev_x, chev_y, chev_size, chev_size],
            open,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.hit_pill, x, y) || contains_rect(self.chevron, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<JobsUiAction> {
        if self.contains(x, y) {
            Some(JobsUiAction::TogglePopover)
        } else {
            None
        }
    }
}

/// One row's geometry inside [`JobsPopover`], keyed by stable `job_id` (never row index).
#[derive(Clone)]
pub(super) struct JobRowRects {
    pub job_id: String,
    pub row: [i32; 4],
    pub first: Option<[i32; 4]>,
    pub stop: Option<[i32; 4]>,
    pub title: String,
    pub subtitle: String,
    pub status_line: String,
    pub status_error: bool,
}

/// Unified local + farm Jobs popover anchored 6 px above [`WorkBar`].
#[derive(Clone)]
pub(super) struct JobsPopover {
    pub bounds: [i32; 4],
    pub header: [i32; 4],
    pub close: [i32; 4],
    pub list_rect: [i32; 4],
    pub rows: Vec<JobRowRects>,
    pub max_scroll: i32,
    pub scroll: i32,
    pub total_count: usize,
}

impl JobsPopover {
    pub fn new(
        layout: Layout,
        work_bar: WorkBar,
        view: &JobsView,
        scroll: i32,
        frozen_order: Option<&[String]>,
    ) -> Self {
        let inset = layout.px(20.0);
        let pad = layout.px(8.0);
        let header_h = layout.px(32.0);
        let close_sz = layout.px(28.0);
        let btn_sz = layout.px(28.0);
        let btn_gap = layout.px(6.0);
        let row_min_h = layout.px(64.0);
        let row_tall_h = layout.px(78.0);
        let gap_above = layout.px(6.0);

        // Preferred 420 px, actual min(420, client - 40); at 390 px client -> 350 px!
        let width = layout
            .px(420.0)
            .min((layout.width - 2 * inset).max(layout.px(220.0)));
        let max_h = layout
            .px(360.0)
            .min((work_bar.pill[1] - gap_above - inset).max(layout.px(96.0)));

        // Stable ordering while pointer is pressed so live feed updates never shift a button
        // underneath the owner's finger.
        let ordered_jobs: Vec<&JobEntry> = if let Some(order) = frozen_order {
            let mut list: Vec<&JobEntry> = order
                .iter()
                .filter_map(|id| view.snapshot.jobs.iter().find(|j| &j.id == id))
                .collect();
            for j in &view.snapshot.jobs {
                if !order.iter().any(|id| id == &j.id) {
                    list.push(j);
                }
            }
            list
        } else {
            view.snapshot.jobs.iter().collect()
        };

        let mut content_h = 0i32;
        let mut row_heights = Vec::with_capacity(ordered_jobs.len());
        for job in &ordered_jobs {
            let has_err = view.row_errors.contains_key(&job.id) || job.state.is_failed();
            let h = if has_err && status_text_for(job, view).len() > 42 {
                row_tall_h
            } else {
                row_min_h
            };
            row_heights.push(h);
            content_h += h;
        }
        let empty_h = layout.px(44.0);
        let desired_list_h = if ordered_jobs.is_empty() {
            empty_h
        } else {
            content_h
        };

        let height = (pad * 2 + header_h + desired_list_h).min(max_h);
        let x = work_bar.pill[0].clamp(inset, (layout.width - inset - width).max(inset));
        let y = (work_bar.pill[1] - gap_above - height).max(inset);

        let header = [x + pad, y + pad, width - 2 * pad, header_h];
        let close = [
            header[0] + header[2] - close_sz,
            header[1] + (header_h - close_sz) / 2,
            close_sz,
            close_sz,
        ];
        let list_y = header[1] + header_h;
        let list_h = (y + height - pad - list_y).max(0);
        let list_rect = [x + pad, list_y, width - 2 * pad, list_h];
        let max_scroll = (desired_list_h - list_h).max(0);
        let clamped_scroll = scroll.clamp(0, max_scroll);

        let mut rows = Vec::with_capacity(ordered_jobs.len());
        let mut cur_y = list_y - clamped_scroll;
        for (job, h) in ordered_jobs.iter().zip(row_heights) {
            let pending = view.pending.get(&job.id).copied();
            let is_pending = pending.is_some();
            let (status_line, status_error) = row_status_display(job, view);
            let row_rect = [list_rect[0], cur_y, list_rect[2], h];
            let visible = cur_y + h > list_y && cur_y < list_y + list_h;

            let btn_y = cur_y + (h - btn_sz) / 2;
            let stop_x = row_rect[0] + row_rect[2] - layout.px(4.0) - btn_sz;
            let first_x = stop_x - btn_gap - btn_sz;

            let can_first = visible && job.state.is_queued() && !is_pending;
            let can_stop = visible && job.state.is_active() && !is_pending;

            rows.push(JobRowRects {
                job_id: job.id.clone(),
                row: row_rect,
                first: can_first.then_some([first_x, btn_y, btn_sz, btn_sz]),
                stop: can_stop.then_some([stop_x, btn_y, btn_sz, btn_sz]),
                title: human_job_title(job),
                subtitle: human_by_where(job),
                status_line,
                status_error,
            });
            cur_y += h;
        }

        Self {
            bounds: [x, y, width, height],
            header,
            close,
            list_rect,
            rows,
            max_scroll,
            scroll: clamped_scroll,
            total_count: ordered_jobs.len(),
        }
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn hit(&self, x: f32, y: f32) -> Option<JobsUiAction> {
        if contains_rect(self.close, x, y) {
            return Some(JobsUiAction::ClosePopover);
        }
        if !contains_rect(self.list_rect, x, y) {
            return None;
        }
        for row in &self.rows {
            if let Some(r) = row.first
                && contains_rect(r, x, y)
            {
                return Some(JobsUiAction::First(row.job_id.clone()));
            }
            if let Some(r) = row.stop
                && contains_rect(r, x, y)
            {
                return Some(JobsUiAction::Stop(row.job_id.clone()));
            }
        }
        None
    }

    pub fn hovered_tooltip(&self, x: f32, y: f32) -> Option<([i32; 4], &'static str)> {
        if !contains_rect(self.list_rect, x, y) {
            return None;
        }
        for row in &self.rows {
            if let Some(r) = row.first
                && contains_rect(r, x, y)
            {
                return Some((r, "First in line · after current jobs"));
            }
            if let Some(r) = row.stop
                && contains_rect(r, x, y)
            {
                return Some((r, "Stop this job"));
            }
        }
        None
    }

    pub fn stable_ids(&self) -> Vec<String> {
        self.rows.iter().map(|r| r.job_id.clone()).collect()
    }
}

/// Surfaces owned by `Timeline` to render WorkBar, JobsPopover, and action Tooltip cleanly.
#[derive(Default)]
pub(super) struct JobsSurfaces {
    work_bar: Surface,
    popover: Surface,
    tooltip: Surface,
}

impl JobsSurfaces {
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        panels: &mut Vec<Panel>,
        font: &Typeface,
        size: (usize, usize),
        scale: f32,
        work_bar: Option<(WorkBar, Option<&str>, Option<&str>, u8)>,
        popover: Option<&JobsPopover>,
        pointer: Option<(f32, f32)>,
        pressed: bool,
    ) -> Result<(), Error> {
        let px = |logical: f32| (logical * scale).round().max(1.0) as i32;
        let radius = px(BUTTON_RADIUS);

        if let Some((bar, summary, fault, opacity)) = work_bar
            && opacity > 0
        {
            let x0 = bar.pill[0];
            let y0 = bar.pill[1].min(bar.chevron[1]);
            let x1 = bar.chevron[0] + bar.chevron[2];
            let y1 = (bar.pill[1] + bar.pill[3]).max(bar.chevron[1] + bar.chevron[3]);
            let cw = (x1 - x0).max(1);
            let ch = (y1 - y0).max(1);
            let mut canvas = Canvas::new(cw as u32, ch as u32, BACKGROUND)?.with_background_alpha(0);

            // Pill surface (#14171A 94%, r4)
            let pw = bar.pill[2];
            let ph = bar.pill[3];
            let py = bar.pill[1] - y0;
            rounded_alpha(&mut canvas, 0, py, pw, ph, radius, OVERLAY_PANEL, OVERLAY_ALPHA);

            let label_size = TIME_LABEL * scale;
            let text_y = py + (ph - px(16.0)) / 2;
            let dot = px(6.0);
            let dot_y = py + (ph - dot) / 2;
            let pad = px(10.0);
            let gap = px(8.0);
            let mut cursor_x = pad;

            if let Some(sum) = summary {
                rounded(&mut canvas, cursor_x, dot_y, dot, dot, dot / 2, SECONDARY_TEXT);
                cursor_x += dot + gap;
                let reserve_fault = fault.map_or(0, |f| {
                    px(16.0) + dot + px(6.0) + font.measure(f, label_size).0 as i32
                });
                let max_sum = (pw - cursor_x - pad - reserve_fault).max(px(40.0));
                let fitted = fit_text(font, sum, label_size, max_sum);
                font.draw(&mut canvas, cursor_x, text_y, &fitted, label_size, SECONDARY_TEXT);
                cursor_x += font.measure(&fitted, label_size).0 as i32;

                if let Some(flt) = fault {
                    cursor_x += gap;
                    let div_h = px(12.0);
                    canvas.fill_rect(cursor_x, py + (ph - div_h) / 2, px(1.0), div_h, PANEL_EDGE);
                    cursor_x += px(1.0) + gap;
                    rounded(&mut canvas, cursor_x, dot_y, dot, dot, dot / 2, ERROR);
                    cursor_x += dot + px(6.0);
                    let max_f = (pw - cursor_x - pad).max(px(30.0));
                    let fitted_f = fit_text(font, flt, label_size, max_f);
                    font.draw(&mut canvas, cursor_x, text_y, &fitted_f, label_size, ERROR);
                }
            } else if let Some(flt) = fault {
                rounded(&mut canvas, cursor_x, dot_y, dot, dot, dot / 2, ERROR);
                cursor_x += dot + px(6.0);
                if let Some((left, right)) = flt.split_once(" · ") {
                    let lw = font.measure(left, label_size).0 as i32;
                    font.draw(&mut canvas, cursor_x, text_y, left, label_size, ERROR);
                    cursor_x += lw + px(8.0);
                    let max_r = (pw - cursor_x - pad).max(px(30.0));
                    let fitted_r = fit_text(font, right, label_size, max_r);
                    font.draw(&mut canvas, cursor_x, text_y, &fitted_r, label_size, SECONDARY_TEXT);
                } else {
                    let max_f = (pw - cursor_x - pad).max(px(40.0));
                    let fitted_f = fit_text(font, flt, label_size, max_f);
                    font.draw(&mut canvas, cursor_x, text_y, &fitted_f, label_size, ERROR);
                }
            } else {
                let fitted = fit_text(font, "No jobs running", label_size, (pw - 2 * pad).max(px(40.0)));
                font.draw(&mut canvas, cursor_x, text_y, &fitted, label_size, SECONDARY_TEXT);
            }

            // 28×28 chevron button right next to pill (8 px gap, r4).
            let cx = bar.chevron[0] - x0;
            let cy = bar.chevron[1] - y0;
            let cw_btn = bar.chevron[2];
            let ch_btn = bar.chevron[3];
            let chev_hover = pointer.is_some_and(|(px_, py_)| contains_rect(bar.chevron, px_, py_));
            let (chev_fill, chev_alpha) = if chev_hover && pressed {
                (PRESSED_FILL, 255)
            } else if chev_hover || bar.open {
                (HOVER_FILL, 255)
            } else {
                (OVERLAY_PANEL, OVERLAY_ALPHA)
            };
            rounded_alpha(&mut canvas, cx, cy, cw_btn, ch_btn, radius, chev_fill, chev_alpha);
            draw_chevron_icon(
                &mut canvas,
                cx + cw_btn / 2,
                cy + ch_btn / 2,
                scale,
                bar.open,
                if chev_hover || bar.open { MAIN_TEXT } else { SECONDARY_TEXT },
            );

            panels.push(
                self.work_bar
                    .finish(PANEL_WORK_BAR, (x0 as u32, y0 as u32), canvas, 0, opacity)?,
            );
        }

        if let Some(pop) = popover {
            let [bx, by, bw, bh] = pop.bounds;
            let pop_radius = px(PANEL_RADIUS);
            let mut canvas = panel(bw, bh, pop_radius, px(PANEL_EDGE_WIDTH), OVERLAY_PANEL)?;

            // Header (fixed 32 px: "Jobs" 13/18 main + count 11/14 secondary + 28×28 close ×)
            let hx = pop.header[0] - bx;
            let hy = pop.header[1] - by;
            let hh = pop.header[3];
            let title_sz = MAIN_LABEL * scale;
            let small_sz = HELP_LABEL * scale;
            let label_sz = TIME_LABEL * scale;
            font.draw(
                &mut canvas,
                hx + px(4.0),
                hy + (hh - px(18.0)) / 2,
                "Jobs",
                title_sz,
                MAIN_TEXT,
            );
            let title_w = font.measure("Jobs", title_sz).0 as i32;
            let count_text = pop.total_count.to_string();
            font.draw(
                &mut canvas,
                hx + px(4.0) + title_w + px(8.0),
                hy + (hh - px(14.0)) / 2 + px(1.0),
                &count_text,
                small_sz,
                SECONDARY_TEXT,
            );

            // Close 28×28 button
            let clx = pop.close[0] - bx;
            let cly = pop.close[1] - by;
            let close_hover = pointer.is_some_and(|(px_, py_)| contains_rect(pop.close, px_, py_));
            if close_hover {
                rounded(
                    &mut canvas,
                    clx,
                    cly,
                    pop.close[2],
                    pop.close[3],
                    radius,
                    if pressed { PRESSED_FILL } else { HOVER_FILL },
                );
            }
            let x_w = font.measure("×", title_sz).0 as i32;
            font.draw(
                &mut canvas,
                clx + (pop.close[2] - x_w) / 2,
                cly + (pop.close[3] - px(16.0)) / 2,
                "×",
                title_sz,
                if close_hover { MAIN_TEXT } else { SECONDARY_TEXT },
            );

            // Divider under header
            let list_top = pop.list_rect[1] - by;
            let list_bottom = list_top + pop.list_rect[3];
            canvas.fill_rect(hx, list_top, pop.header[2], px(1.0), PANEL_EDGE);

            if pop.rows.is_empty() {
                font.draw(
                    &mut canvas,
                    hx + px(4.0),
                    list_top + px(14.0),
                    "No jobs running",
                    label_sz,
                    SECONDARY_TEXT,
                );
            } else {
                let action_slot_total = px(28.0 * 2.0 + 6.0 + 12.0 + 4.0);
                for (idx, row) in pop.rows.iter().enumerate() {
                    let ry = row.row[1] - by;
                    let rh = row.row[3];
                    if ry + rh <= list_top || ry >= list_bottom {
                        continue;
                    }
                    let rx = row.row[0] - bx + px(4.0);
                    let text_max = (row.row[2] - action_slot_total - px(4.0)).max(px(80.0));

                    if idx > 0 && ry > list_top {
                        canvas.fill_rect(hx + px(4.0), ry, pop.header[2] - px(8.0), px(1.0), [0x26, 0x2a, 0x2e]);
                    }

                    // Line 1: What (13/18 main)
                    let y1 = ry + px(8.0);
                    if y1 >= list_top && y1 + px(18.0) <= list_bottom {
                        let t1 = fit_text(font, &row.title, title_sz, text_max);
                        font.draw(&mut canvas, rx, y1, &t1, title_sz, MAIN_TEXT);
                    }
                    // Line 2: by · where (11/14 secondary)
                    let y2 = y1 + px(18.0);
                    if y2 >= list_top && y2 + px(14.0) <= list_bottom && !row.subtitle.is_empty() {
                        let t2 = fit_text(font, &row.subtitle, small_sz, text_max);
                        font.draw(&mut canvas, rx, y2, &t2, small_sz, SECONDARY_TEXT);
                    }
                    // Line 3: progress / ETA / pending / fault (12/16 tabular)
                    let y3 = y2 + px(16.0);
                    if y3 >= list_top && y3 + px(16.0) <= list_bottom {
                        let t3 = fit_text(font, &row.status_line, label_sz, text_max);
                        let col = if row.status_error { ERROR } else { SECONDARY_TEXT };
                        font.draw(&mut canvas, rx, y3, &t3, label_sz, col);
                    }

                    // Slot 1: First-in-line 28×28 (queued only)
                    if let Some(fr) = row.first {
                        let fx = fr[0] - bx;
                        let fy = fr[1] - by;
                        if fy >= list_top && fy + fr[3] <= list_bottom {
                            let hov = pointer.is_some_and(|(px_, py_)| contains_rect(fr, px_, py_));
                            if hov {
                                rounded(
                                    &mut canvas,
                                    fx,
                                    fy,
                                    fr[2],
                                    fr[3],
                                    radius,
                                    if pressed { PRESSED_FILL } else { HOVER_FILL },
                                );
                            }
                            draw_first_icon(
                                &mut canvas,
                                fx + fr[2] / 2,
                                fy + fr[3] / 2,
                                scale,
                                if hov { MAIN_TEXT } else { SECONDARY_TEXT },
                            );
                        }
                    }

                    // Slot 2: Stop 28×28 (running/queued/paused only; never on failed!)
                    if let Some(sr) = row.stop {
                        let sx = sr[0] - bx;
                        let sy = sr[1] - by;
                        if sy >= list_top && sy + sr[3] <= list_bottom {
                            let hov = pointer.is_some_and(|(px_, py_)| contains_rect(sr, px_, py_));
                            if hov {
                                rounded(
                                    &mut canvas,
                                    sx,
                                    sy,
                                    sr[2],
                                    sr[3],
                                    radius,
                                    if pressed { PRESSED_FILL } else { HOVER_FILL },
                                );
                            }
                            draw_stop_icon(
                                &mut canvas,
                                sx + sr[2] / 2,
                                sy + sr[3] / 2,
                                scale,
                                if hov { ERROR } else { SECONDARY_TEXT },
                            );
                        }
                    }
                }
            }

            panels.push(self.popover.finish(
                PANEL_JOBS_POPOVER,
                (bx as u32, by as u32),
                canvas,
                pop_radius,
                255,
            )?);

            // Action tooltip (#202428, 1px #3A3E41, r6, 8×10 pad, 8px clear of button, clamped)
            if let Some((px_, py_)) = pointer
                && let Some((anchor, tip_text)) = pop.hovered_tooltip(px_, py_)
            {
                let tip_sz = HELP_LABEL * scale;
                let pad_x = px(10.0);
                let pad_y = px(8.0);
                let tw = (font.measure(tip_text, tip_sz).0 as i32 + pad_x * 2).min(px(360.0));
                let th = px(14.0) + pad_y * 2;
                let margin = px(8.0);
                let win_w = size.0 as i32;
                let win_h = size.1 as i32;
                // Place 8 px to the right of the action button if room, else 8 px above.
                let tx = if anchor[0] + anchor[2] + margin + tw + margin <= win_w {
                    anchor[0] + anchor[2] + margin
                } else {
                    (anchor[0] + anchor[2] / 2 - tw / 2).clamp(margin, (win_w - margin - tw).max(margin))
                };
                let ty = if tx >= anchor[0] + anchor[2] {
                    (anchor[1] + (anchor[3] - th) / 2).clamp(margin, (win_h - margin - th).max(margin))
                } else {
                    (anchor[1] - margin - th).clamp(margin, (win_h - margin - th).max(margin))
                };
                let mut tip_canvas = panel(tw, th, pop_radius, px(PANEL_EDGE_WIDTH), MENU)?;
                let fitted = fit_text(font, tip_text, tip_sz, (tw - 2 * pad_x).max(px(40.0)));
                font.draw(&mut tip_canvas, pad_x, pad_y, &fitted, tip_sz, MAIN_TEXT);
                panels.push(self.tooltip.finish(
                    PANEL_JOBS_TOOLTIP,
                    (tx as u32, ty as u32),
                    tip_canvas,
                    pop_radius,
                    255,
                )?);
            }
        }

        Ok(())
    }
}

fn human_job_title(job: &JobEntry) -> String {
    let what = job.what.trim();
    let lower = what.to_ascii_lowercase();
    if lower.starts_with("refining ")
        || lower.starts_with("updating ")
        || lower.starts_with("rendering ")
        || lower.starts_with("caching ")
        || lower.starts_with("building ")
    {
        return what.to_string();
    }
    match &job.kind {
        JobKind::FormBake | JobKind::MovingFormBake | JobKind::Simulation | JobKind::MapBake | JobKind::FarmBake => {
            format!("Refining {what}")
        }
        JobKind::ShaderBuild => format!("Building {what}"),
        JobKind::FrameCache => format!("Caching {what}"),
        JobKind::FarmRender => format!("Rendering {what}"),
        JobKind::Other(k) if k == "render" => format!("Rendering {what}"),
        JobKind::Other(_) => format!("Updating {what}"),
    }
}

fn human_by_where(job: &JobEntry) -> String {
    let by = job.by.trim();
    let where_label = if !job.machines.is_empty() {
        job.machines.join(", ")
    } else {
        job.where_.label()
    };
    match (!by.is_empty(), !where_label.is_empty()) {
        (true, true) => format!("{by} · {where_label}"),
        (true, false) => by.to_string(),
        (false, true) => where_label,
        (false, false) => String::new(),
    }
}

fn status_text_for(job: &JobEntry, view: &JobsView) -> String {
    row_status_display(job, view).0
}

fn row_status_display(job: &JobEntry, view: &JobsView) -> (String, bool) {
    if let Some(pending) = view.pending.get(&job.id) {
        return (pending.label().to_string(), false);
    }
    if let Some(err) = view.row_errors.get(&job.id) {
        return (err.clone(), true);
    }
    match &job.state {
        JobState::Failed {
            message,
            last_good_kept,
        } => {
            let line = if *last_good_kept {
                "Could not update · last good kept".to_string()
            } else if !message.is_empty() {
                message.clone()
            } else {
                "Unavailable".to_string()
            };
            (line, true)
        }
        JobState::Queued => ("Queued · runs after current jobs".to_string(), false),
        JobState::Paused => ("Paused".to_string(), false),
        JobState::Running => {
            let elapsed = job.elapsed_s(view.snapshot.now_ms);
            if job.total > 0 {
                if let Some(left) = job.seconds_left
                    && left.is_finite()
                    && left > 0.5
                {
                    let eta = format_duration_short(left.round() as u64);
                    return (format!("{}/{} · ~{eta} left", job.done, job.total), false);
                }
                return (format!("{}/{} · {elapsed} s", job.done, job.total), false);
            }
            (format!("Running · {elapsed} s"), false)
        }
        JobState::Done => ("Done".to_string(), false),
        JobState::Cancelled => ("Stopped".to_string(), false),
    }
}

fn contains_rect([x, y, width, height]: [i32; 4], px: f32, py: f32) -> bool {
    (x..x + width).contains(&(px as i32)) && (y..y + height).contains(&(py as i32))
}

fn rounded_alpha(
    canvas: &mut Canvas,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    r: i32,
    colour: [u8; 3],
    alpha: u8,
) {
    for dy in 0..h {
        let inset = if dy < r {
            let d = (r - dy) as f32 - 0.5;
            (r as f32 - (r as f32 * r as f32 - d * d).max(0.0).sqrt()).ceil() as i32
        } else if dy >= h - r {
            let d = (dy - (h - r)) as f32 + 0.5;
            (r as f32 - (r as f32 * r as f32 - d * d).max(0.0).sqrt()).ceil() as i32
        } else {
            0
        };
        let x0 = x + inset;
        let len = (w - 2 * inset).max(0);
        if len > 0 {
            canvas.fill_rect_alpha(x0, y + dy, len, 1, colour, alpha);
        }
    }
}

/// Upward chevron `^` when open, right chevron `>` when closed (1.5 px stroke).
fn draw_chevron_icon(canvas: &mut Canvas, cx: i32, cy: i32, scale: f32, open: bool, col: [u8; 3]) {
    let s = (4.0 * scale).round().max(3.0) as i32;
    let t = (1.5 * scale).round().max(1.0) as i32;
    if open {
        for i in 0..=s {
            canvas.fill_rect(cx - i, cy - s / 2 + i, t, t, col);
            canvas.fill_rect(cx + i - t + 1, cy - s / 2 + i, t, t, col);
        }
    } else {
        for i in 0..=s {
            canvas.fill_rect(cx - s / 2 + i, cy - s + i, t, t, col);
            canvas.fill_rect(cx - s / 2 + i, cy + s - i - t + 1, t, t, col);
        }
    }
}

/// First-in-line icon: upward arrow with short horizontal top bar (`⤒`, 16 px box, 1.5 px stroke).
fn draw_first_icon(canvas: &mut Canvas, cx: i32, cy: i32, scale: f32, col: [u8; 3]) {
    let t = (1.5 * scale).round().max(1.0) as i32;
    let half = (5.0 * scale).round().max(4.0) as i32;
    let top_y = cy - half;
    // Top bar
    canvas.fill_rect(cx - half, top_y, half * 2 + 1, t, col);
    // Arrow head right below top bar
    let tip_y = top_y + (2.5 * scale).round().max(2.0) as i32;
    let head = (3.5 * scale).round().max(3.0) as i32;
    for i in 0..=head {
        canvas.fill_rect(cx - i, tip_y + i, t, t, col);
        canvas.fill_rect(cx + i - t + 1, tip_y + i, t, t, col);
    }
    // Vertical stem
    let stem_h = (cy + half - tip_y).max(t);
    canvas.fill_rect(cx - t / 2, tip_y, t, stem_h, col);
}

/// Stop icon: crisp outline square (`□`, 1.5 px stroke).
fn draw_stop_icon(canvas: &mut Canvas, cx: i32, cy: i32, scale: f32, col: [u8; 3]) {
    let t = (1.5 * scale).round().max(1.0) as i32;
    let side = (9.0 * scale).round().max(7.0) as i32;
    let x = cx - side / 2;
    let y = cy - side / 2;
    canvas.fill_rect(x, y, side, t, col);
    canvas.fill_rect(x, y + side - t, side, t, col);
    canvas.fill_rect(x, y, t, side, col);
    canvas.fill_rect(x + side - t, y, t, side, col);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_jobs::{JobBoard, JobStage};

    #[test]
    fn jobs_popover_adapts_at_390px_and_enforces_28px_targets_and_no_stop_on_failed() {
        let board = JobBoard::new();
        let t0 = 1_700_000_000_000u64;
        let mut running = JobEntry::new_local(
            "r1",
            "pillar",
            Some("pillar".into()),
            JobKind::FormBake,
            JobStage::Full,
            40,
        );
        running.state = JobState::Running;
        running.done = 12;
        running.seconds_left = Some(8.0);
        running.started_at_ms = t0;
        board.upsert(running);

        let mut queued = JobEntry::new_local(
            "q1",
            "lantern",
            Some("lantern".into()),
            JobKind::FormBake,
            JobStage::Full,
            20,
        );
        queued.state = JobState::Queued;
        queued.started_at_ms = t0 + 100;
        board.upsert(queued);

        let mut failed = JobEntry::new_local(
            "f1",
            "coat",
            Some("coat".into()),
            JobKind::Simulation,
            JobStage::Full,
            10,
        );
        failed.state = JobState::Failed {
            message: "cloth diverged".into(),
            last_good_kept: true,
        };
        board.upsert(failed);

        let snap = board.snapshot(t0 + 40_000);
        let view = JobsView {
            json: std::sync::Arc::new(serde_json::Value::Null),
            snapshot: snap,
            pending: std::collections::BTreeMap::new(),
            row_errors: std::collections::BTreeMap::new(),
        };

        let metrics = super::super::timeline::RowMetrics {
            time_full: 120.0,
            frame_only: 64.0,
            quality: 72.0,
            resolution: 72.0,
        };
        let layout_390 = Layout::resolve((390, 640), 1.0, metrics, None).unwrap();
        let bar = WorkBar::new(
            layout_390,
            view.snapshot.summary_line.as_deref(),
            view.snapshot.fault_line.as_deref(),
            true,
            0,
            0,
            None,
        );
        assert_eq!(bar.chevron[2], 28);
        assert_eq!(bar.chevron[3], 28);

        let pop = JobsPopover::new(layout_390, bar, &view, 0, None);
        assert_eq!(pop.bounds[2], 350, "390px client -> 350px popover width");
        assert_eq!(pop.close[2], 28);
        assert_eq!(pop.close[3], 28);
        assert_eq!(pop.rows.len(), 3);

        // Running: Stop only (no First)
        let r_row = pop.rows.iter().find(|r| r.job_id == "r1").unwrap();
        assert!(r_row.first.is_none());
        assert_eq!(r_row.stop.unwrap()[2], 28);
        assert_eq!(r_row.stop.unwrap()[3], 28);
        assert!(r_row.status_line.contains("~8 s left"));

        // Queued: First + Stop (both 28×28)
        let q_row = pop.rows.iter().find(|r| r.job_id == "q1").unwrap();
        assert_eq!(q_row.first.unwrap()[2], 28);
        assert_eq!(q_row.stop.unwrap()[2], 28);

        // Failed: NO First and NO invented Stop!
        let f_row = pop.rows.iter().find(|r| r.job_id == "f1").unwrap();
        assert!(f_row.first.is_none());
        assert!(f_row.stop.is_none());
        assert!(f_row.status_error);
    }
}
