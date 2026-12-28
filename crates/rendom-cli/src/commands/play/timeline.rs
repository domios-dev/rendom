use super::ShotSpan;
use rendom_core::Error;
use rendom_render::Quality;
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::Typeface;

use super::frame_store::{Band, HoverImage, Readiness, Thumbnail};
use super::gizmo::{Gizmo, Handle, Mode};
use super::range::Range;
use super::style::look::*;
use std::sync::Arc;

pub(super) use super::style::look::ROW_HEIGHT;
const QUALITIES: [&str; 3] = [Quality::DEFAULT, Quality::FAST, Quality::FILM];
const RESOLUTIONS: [[u32; 2]; 4] = [[960, 540], [1920, 1080], [3840, 2160], [1080, 1920]];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Menu {
    Quality,
    Resolution,
    View,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Transport {
    Start,
    Back,
    Play,
    Forward,
    End,
}

const TRANSPORT: [Transport; 5] = [
    Transport::Start,
    Transport::Back,
    Transport::Play,
    Transport::Forward,
    Transport::End,
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    Transport(Transport),
    Menu(Menu),
    Quality(&'static str),
    Resolution([u32; 2]),
    Pixels,
    Fullscreen,
    Camera(bool),
    View(rendom_render::View),
    Dismiss,
}

fn options(menu: Menu) -> usize {
    match menu {
        Menu::Quality => QUALITIES.len(),
        Menu::Resolution => RESOLUTIONS.len(),
        Menu::View => rendom_render::View::ALL.len(),
    }
}

pub(super) fn same_shape([w, h]: [u32; 2], [x, y]: [u32; 2]) -> bool {
    u64::from(w) * u64::from(y) == u64::from(h) * u64::from(x)
}

#[derive(Clone)]
pub(super) struct Panel {
    pub id: usize,
    pub at: (u32, u32),
    pub width: u32,
    pub height: u32,
    pub opacity: u8,
    /// Premultiplied BGRA, one top-down row at a time.
    pub pixels: Arc<[u8]>,
}

#[derive(Default)]
struct Surface {
    pixels: Arc<[u8]>,
}

pub(super) struct Timeline {
    row: Surface,
    note: Surface,
    popup: Surface,
    top: Surface,
    camera: Surface,
    badge: Surface,
    preview: Surface,
    marker: [Surface; 5],
    gizmo: Surface,
    inspector: Surface,
    font: Typeface,
}

impl Default for Timeline {
    fn default() -> Self {
        let font = std::env::var_os("WINDIR")
            .and_then(|dir| {
                std::fs::read(std::path::Path::new(&dir).join("Fonts/segoeui.ttf")).ok()
            })
            .unwrap_or_default();
        Self {
            row: Surface::default(),
            note: Surface::default(),
            popup: Surface::default(),
            top: Surface::default(),
            camera: Surface::default(),
            badge: Surface::default(),
            preview: Surface::default(),
            marker: std::array::from_fn(|_| Surface::default()),
            gizmo: Surface::default(),
            inspector: Surface::default(),
            font: Typeface::from_bytes(font),
        }
    }
}

pub(super) struct View<'a> {
    pub span: &'a ShotSpan,
    pub frame: u32,
    pub cursor_frame: u32,
    pub quality: &'a str,
    pub draw_ms: f64,
    pub paused: bool,
    pub refining: bool,
    pub opacity: u8,
    pub error: bool,
    pub range: Range,
    pub loop_drag: Option<bool>,
    pub pointer: Option<(f32, f32)>,
    pub render_bands: &'a [Band],
    pub preview: Option<Preview>,
    pub loop_range: Option<(u32, u32)>,
    pub help: Option<&'a str>,
    pub status: Option<&'a str>,
    pub details: bool,
    pub outline: Option<([i32; 4], &'a str)>,
    pub gizmo: Option<(&'a Gizmo, Option<Handle>)>,
    pub inspector: Option<Inspector>,
    pub chosen: Option<&'a str>,
    pub chosen_pose: Option<([f32; 3], f32)>,
    pub edit_mode: Mode,
    pub dirty: bool,
    pub can_undo: bool,
    pub free_badge: Option<&'a str>,
    pub controls: Controls<'a>,
}

#[derive(Clone)]
pub(super) enum InspectorAction {
    Mode(Mode),
    Edit(super::edit::Action),
}

/// The same physical rectangles drive the inspector painter and hit testing.
#[derive(Clone, Copy)]
pub(super) struct Inspector {
    bounds: [i32; 4],
    modes: [[i32; 4]; 3],
    undo: [i32; 4],
    save: [i32; 4],
    dirty: bool,
    can_undo: bool,
}

impl Inspector {
    pub fn new(layout: Layout, centre: Option<[f32; 2]>, dirty: bool, can_undo: bool) -> Self {
        let inset = layout.px(INSPECTOR_INSET);
        let pad = layout.px(INSPECTOR_PADDING);
        let width = layout.px(INSPECTOR_WIDTH);
        let inner = width - 2 * pad;
        let mode_y = pad + layout.px(24.0);
        let mode_h = layout.px(INSPECTOR_MODE_HEIGHT);
        let values_y = mode_y + mode_h + layout.px(10.0);
        let buttons_y = values_y + layout.px(36.0);
        let btn_h = layout.px(CONTROL_HEIGHT);
        let height = buttons_y + btn_h + pad;
        let y = inset + layout.px(TOP_CONTROL_HEIGHT + TOP_CONTROL_GAP);
        let clear = layout.px(INSPECTOR_CLEARANCE + GIZMO_ARM) as f32;
        let collides = centre.is_some_and(|[x, cy]| {
            x <= (inset + width) as f32 + clear
                && cy >= y as f32 - clear
                && cy <= (y + height) as f32 + clear
        });
        let (x, y) = if collides {
            (
                layout.width - inset - width,
                (layout.top - inset - height).max(y),
            )
        } else {
            (inset, y)
        };
        let gap = layout.px(CAMERA_SEGMENT_GAP);
        let pill = (inner - 2 * gap) / 3;
        let modes = [
            [x + pad, y + mode_y, pill, mode_h],
            [x + pad + pill + gap, y + mode_y, pill, mode_h],
            [
                x + pad + 2 * (pill + gap),
                y + mode_y,
                inner - 2 * (pill + gap),
                mode_h,
            ],
        ];
        let save_w = layout.px(INSPECTOR_SAVE_WIDTH);
        let undo_w = layout.px(INSPECTOR_UNDO_WIDTH);
        let action_gap = layout.px(6.0);
        let save_x = x + width - pad - save_w;
        let undo_x = save_x - action_gap - undo_w;
        Self {
            bounds: [x, y, width, height],
            modes,
            undo: [undo_x, y + buttons_y, undo_w, btn_h],
            save: [save_x, y + buttons_y, save_w, btn_h],
            dirty,
            can_undo,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<InspectorAction> {
        for (rect, mode) in self.modes.into_iter().zip([Mode::Move, Mode::Rotate, Mode::Scale]) {
            if contains_rect(rect, x, y) {
                return Some(InspectorAction::Mode(mode));
            }
        }
        if self.dirty && contains_rect(self.save, x, y) {
            Some(InspectorAction::Edit(super::edit::Action::Save))
        } else if self.can_undo && contains_rect(self.undo, x, y) {
            Some(InspectorAction::Edit(super::edit::Action::Undo))
        } else {
            None
        }
    }
}

fn contains_rect([x, y, width, height]: [i32; 4], px: f32, py: f32) -> bool {
    (x..x + width).contains(&(px as i32)) && (y..y + height).contains(&(py as i32))
}

pub(super) struct Preview {
    pub frame: u32,
    pub x: f32,
    pub image: HoverImage,
}

pub(super) struct Controls<'a> {
    pub selected: &'a str,
    pub resolution: [u32; 2],
    pub pixels: bool,
    pub fullscreen: bool,
    pub view: rendom_render::View,
    pub way: rendom_render::Way,
    pub fluid: bool,
    pub menu: Option<Menu>,
    pub hovered: Option<Choice>,
    pub pressed: Option<Choice>,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    width: i32,
    top: i32,
    height: i32,
    scale: f32,
    left: i32,
    right: i32,
    inset: i32,
    gap: i32,
    narrow: bool,
    compact: bool,
}

impl Layout {
    pub fn new(size: (usize, usize), scale: f32) -> Option<Self> {
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let height = px(ROW_HEIGHT);
        if size.1 < height as usize {
            return None;
        }
        let narrow = width < px(1600.0);
        let choose = |(small, large)| px(if narrow { small } else { large });
        let inset = choose(ROW_INSET);
        let gap = choose(ROW_GROUP_GAP);
        let left = inset + px(5.0 * TRANSPORT_TARGET + 4.0 * TRANSPORT_GAP) + gap;
        let controls = px(CONTROL_WIDTHS.iter().sum::<f32>()) + 3 * gap;
        let right = width - inset - controls - 3 * gap - px(TIME_GROUP + TIME_SEPARATOR_WIDTH);
        if left + px(PLAYHEAD_CATCH) < right {
            return Some(Self {
                width,
                top: size.1 as i32 - height,
                height,
                scale,
                left,
                right,
                inset,
                gap,
                narrow,
                compact: false,
            });
        }
        // Compact small-window bar: Play/Pause + scrub rail + Fullscreen so small sizes stay live.
        let compact_left = inset + px(TRANSPORT_TARGET) + gap;
        let compact_right = width - inset - px(CONTROL_WIDTHS[3]) - gap;
        (compact_left + px(PLAYHEAD_CATCH) < compact_right).then_some(Self {
            width,
            top: size.1 as i32 - height,
            height,
            scale,
            left: compact_left,
            right: compact_right,
            inset,
            gap,
            narrow: true,
            compact: true,
        })
    }

    fn px(self, value: f32) -> i32 {
        (value * self.scale).round() as i32
    }

    pub fn reserved(size: (usize, usize), scale: f32) -> u32 {
        Self::new(size, scale).map_or(0, |layout| layout.height as u32)
    }

    fn transport(self) -> [(i32, i32); 5] {
        std::array::from_fn(|i| {
            (
                self.inset + self.px(i as f32 * (TRANSPORT_TARGET + TRANSPORT_GAP)),
                self.px(TRANSPORT_TARGET),
            )
        })
    }

    fn controls(self) -> [(i32, i32); 4] {
        let mut x = self.right + self.gap * 3 + self.px(TIME_GROUP + TIME_SEPARATOR_WIDTH);
        CONTROL_WIDTHS.map(|width| {
            let item = (x, self.px(width));
            x += item.1 + self.gap;
            item
        })
    }

    fn top_group(self) -> (i32, i32) {
        let (small, large) = TOP_RIGHT_INSET;
        let inset = self.px(if self.narrow { small } else { large });
        let width = VIEW_WIDTH + CAMERA_SEGMENTS_WIDTH + PATH_SLOT_WIDTH + 2.0 * TOP_CONTROL_GAP;
        (self.width - self.px(width) - inset, inset)
    }

    fn popup_shape(self, menu: Menu, fluid: bool) -> (i32, i32, i32, i32) {
        let px = |u| self.px(u);
        let width = px(MENU_WIDTH);
        let header = if menu == Menu::Quality { px(24.0) } else { 0 };
        let reason = if menu == Menu::Quality && fluid {
            px(42.0)
        } else {
            0
        };
        let height =
            px(2.0 * MENU_INSET) + header + reason + px(MENU_ITEM_HEIGHT) * options(menu) as i32;
        let (x, y) = if menu == Menu::View {
            let (x, y) = self.top_group();
            (x, y + px(TOP_CONTROL_HEIGHT + MENU_GAP))
        } else {
            let (x, w) = self.controls()[if menu == Menu::Quality { 0 } else { 1 }];
            (x + w - width, self.top - px(MENU_GAP) - height)
        };
        (
            x.clamp(
                px(MENU_EDGE_INSET),
                (self.width - width - px(MENU_EDGE_INSET)).max(px(MENU_EDGE_INSET)),
            ),
            y.max(0),
            width,
            height,
        )
    }

    pub fn click(
        self,
        x: f32,
        y: f32,
        menu: Option<Menu>,
        aspect: [u32; 2],
        fluid: bool,
    ) -> Option<Choice> {
        let (x, y) = (x as i32, y as i32);
        let contains = |(left, width)| (left..left + width).contains(&x);
        if let Some(menu) = menu {
            let (left, top, width, height) = self.popup_shape(menu, fluid);
            if (top..top + height).contains(&y) && contains((left, width)) {
                let header = if menu == Menu::Quality {
                    self.px(24.0)
                } else {
                    0
                };
                let content = y - top - self.px(MENU_INSET) - header;
                if content < 0 {
                    return Some(Choice::Dismiss);
                }
                let index = (content / self.px(MENU_ITEM_HEIGHT)) as usize;
                return match menu {
                    Menu::Quality => QUALITIES.get(index).map(|name| Choice::Quality(name)),
                    Menu::View => rendom_render::View::ALL
                        .get(index)
                        .copied()
                        .map(Choice::View),
                    Menu::Resolution => RESOLUTIONS
                        .get(index)
                        .copied()
                        .filter(|&size| same_shape(size, aspect))
                        .map(Choice::Resolution),
                }
                .or(Some(Choice::Dismiss));
            }
        }
        let (tx, ty) = self.top_group();
        if tx >= self.inset && (ty..ty + self.px(TOP_CONTROL_HEIGHT)).contains(&y) {
            let view = self.px(VIEW_WIDTH);
            if contains((tx, view)) {
                return Some(Choice::Menu(Menu::View));
            }
            let left = tx + view + self.px(TOP_CONTROL_GAP);
            let half = self.px(CAMERA_SEGMENTS_WIDTH) / 2;
            if contains((left, half * 2)) {
                return Some(Choice::Camera(x >= left + half));
            }
        }
        let button_top = self.top + (self.height - self.px(CONTROL_HEIGHT)) / 2;
        if (button_top..button_top + self.px(CONTROL_HEIGHT)).contains(&y) {
            if self.compact {
                if contains((self.inset, self.px(TRANSPORT_TARGET))) {
                    return Some(Choice::Transport(Transport::Play));
                }
                let fs_w = self.px(CONTROL_WIDTHS[3]);
                if contains((self.width - self.inset - fs_w, fs_w)) {
                    return Some(Choice::Fullscreen);
                }
            } else {
                for (bounds, button) in self.transport().into_iter().zip(TRANSPORT) {
                    if contains(bounds) {
                        return Some(Choice::Transport(button));
                    }
                }
                let actions = [
                    Choice::Menu(Menu::Quality),
                    Choice::Menu(Menu::Resolution),
                    Choice::Pixels,
                    Choice::Fullscreen,
                ];
                for (bounds, action) in self.controls().into_iter().zip(actions) {
                    if contains(bounds) {
                        return Some(action);
                    }
                }
            }
        }
        menu.map(|_| Choice::Dismiss)
    }

    pub fn over_render_lane(self, x: f32, y: f32) -> bool {
        self.over_timeline(x, y)
            && ((self.top + self.px(RENDER_LANE_TOP)) as f32
                ..(self.top + self.px(RENDER_LANE_TOP + RENDER_LANE_HEIGHT)) as f32)
                .contains(&y)
    }

    pub fn hit(&self, x: f32, y: f32) -> bool {
        let margin = self.px(PLAYHEAD_CATCH / 2.0) as f32;
        x >= self.left as f32 - margin
            && x <= self.right as f32 + margin
            && y >= self.top as f32
            && y < (self.top + self.px(SCRUB_REGION_HEIGHT)) as f32
    }

    pub fn fraction_at(self, x: f32) -> f64 {
        (f64::from(x) - f64::from(self.left)) / f64::from(self.right - self.left)
    }

    pub fn minimum_range(self) -> f64 {
        (f64::from(self.right - self.left) / f64::from(self.px(FRAME_ZOOM_PIXELS))).max(1.0)
    }

    pub fn over_timeline(self, x: f32, y: f32) -> bool {
        (0.0..=1.0).contains(&self.fraction_at(x))
            && (self.top as f32..(self.top + self.height) as f32).contains(&y)
    }

    pub fn over_navigator(self, x: f32, y: f32) -> bool {
        self.over_timeline(x, y) && y >= (self.top + self.px(SCRUB_REGION_HEIGHT)) as f32
    }

    pub fn frame_at(self, x: f32, range: Range) -> u32 {
        range.at(self.fraction_at(x)).round() as u32
    }

    pub fn frame_edge(self, x: f32, range: Range, clock: &super::PlayClock) -> Option<bool> {
        let catch = self.px(LOOP_EDGE_CATCH) as f32;
        let mut edges = [(false, clock.in_point), (true, clock.out_point)]
            .into_iter()
            .filter_map(|(end, frame)| {
                let frame = frame?;
                let d = (x - self.x_at(f64::from(frame), range) as f32).abs();
                (d <= catch && range.contains(frame)).then_some((d, end))
            });
        let (distance, end) = edges.next()?;
        Some(
            edges
                .next()
                .filter(|(other, _)| *other < distance)
                .map_or(end, |(_, end)| end),
        )
    }

    fn x_at(self, frame: f64, range: Range) -> i32 {
        self.left
            + (f64::from(self.right - self.left) * range.fraction(frame).clamp(0.0, 1.0)).round()
                as i32
    }

    pub fn navigator_grips(self, range: Range, full: Range) -> (i32, i32) {
        let left = self.x_at(range.first, full);
        let right = self.x_at(range.last, full);
        let minimum = self.px(NAVIGATOR_MINIMUM);
        if range == full || right - left >= minimum {
            (left, right)
        } else {
            let start = ((left + right - minimum) / 2).clamp(self.left, self.right - minimum);
            (start, start + minimum)
        }
    }

    pub fn navigator_edge(self, x: f32, range: Range, full: Range) -> Option<bool> {
        let (left, right) = self.navigator_grips(range, full);
        let dl = (x - left as f32).abs();
        let dr = (x - right as f32).abs();
        let catch = self.px(NAVIGATOR_EDGE_CATCH) as f32;
        if dl.min(dr) <= catch {
            Some(dr < dl)
        } else {
            None
        }
    }
}

fn coverage(x: i32, y: i32, w: i32, h: i32, radius: i32) -> f32 {
    if radius == 0 {
        return 1.0;
    }
    let r = radius.min(w / 2).min(h / 2) as f32;
    let dx = (r - (x.min(w - 1 - x) as f32 + 0.5)).max(0.0);
    let dy = (r - (y.min(h - 1 - y) as f32 + 0.5)).max(0.0);
    (r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0)
}

fn rounded(canvas: &mut Canvas, x: i32, y: i32, w: i32, h: i32, r: i32, colour: [u8; 3]) {
    for dy in 0..h {
        if dy >= r && dy < h - r {
            canvas.fill_rect(x, y + dy, w, 1, colour);
        } else {
            for dx in 0..w {
                let alpha = (255.0 * coverage(dx, dy, w, h, r)).round() as u8;
                if alpha != 0 {
                    canvas.blend_pixel(x + dx, y + dy, colour, alpha);
                }
            }
        }
    }
}

fn paint_transport(canvas: &mut Canvas, layout: Layout, view: &View<'_>) {
    let px = |u| layout.px(u);
    let draw_button = |canvas: &mut Canvas, (x, width): (i32, i32), button: Transport| {
        let action = Some(Choice::Transport(button));
        if let Some(colour) = state_fill(view, action, false) {
            rounded(
                canvas,
                x,
                px((ROW_HEIGHT - TRANSPORT_TARGET) / 2.0),
                width,
                px(TRANSPORT_TARGET),
                px(BUTTON_RADIUS),
                colour,
            );
        }
        let icon = match button {
            Transport::Start => &super::icons::START,
            Transport::Back => &super::icons::FRAME_BACK,
            Transport::Play if !view.paused => &super::icons::PAUSE,
            Transport::Play => &super::icons::PLAY,
            Transport::Forward => &super::icons::FRAME_FORWARD,
            Transport::End => &super::icons::END,
        };
        icon.paint(
            canvas,
            x + width / 2,
            layout.height / 2,
            px(ICON_SIZE),
            if button == Transport::Play {
                ACTIVE_ORANGE
            } else {
                MAIN_TEXT
            },
        );
    };
    if layout.compact {
        draw_button(canvas, (layout.inset, px(TRANSPORT_TARGET)), Transport::Play);
    } else {
        for (bounds, button) in layout.transport().into_iter().zip(TRANSPORT) {
            draw_button(canvas, bounds, button);
        }
    }
}

fn state_fill(view: &View<'_>, action: Option<Choice>, selected: bool) -> Option<[u8; 3]> {
    if view.controls.pressed == action {
        Some(PRESSED_FILL)
    } else if view.controls.hovered == action {
        Some(HOVER_FILL)
    } else if selected {
        Some(ACTIVE_DARK_FILL)
    } else {
        None
    }
}

fn tabular(
    font: &Typeface,
    canvas: &mut Canvas,
    mut x: i32,
    y: i32,
    text: &str,
    size: f32,
    color: [u8; 3],
) -> i32 {
    let cell = font.measure("0", size).0 as i32;
    for glyph in text.chars() {
        let mut encoded = [0; 4];
        let glyph = glyph.encode_utf8(&mut encoded);
        let width = font.measure(glyph, size).0 as i32;
        let span = if glyph.as_bytes()[0].is_ascii_digit() {
            cell
        } else {
            width
        };
        font.draw(canvas, x + (span - width) / 2, y, glyph, size, color);
        x += span;
    }
    x
}

fn paint_ruler(
    font: &Typeface,
    canvas: &mut Canvas,
    layout: Layout,
    view: &View<'_>,
) -> Option<String> {
    let px = |u| layout.px(u);
    let span = view.span;
    let range = view.range;
    let x_at = |frame: u32| layout.x_at(f64::from(frame), range);
    let (left, right) = (layout.left, layout.right);
    canvas.fill_rect(
        left,
        px(RAIL_CENTER - RAIL_HEIGHT / 2.0),
        right - left,
        px(RAIL_HEIGHT),
        BASE_TRACK,
    );
    let thin = px(PANEL_EDGE_WIDTH).max(1);
    let label_size = HELP_LABEL * layout.scale;
    let mut label_right = left;
    let cursor = range
        .contains(view.cursor_frame)
        .then(|| x_at(view.cursor_frame));
    let handle = cursor.map(|x| {
        let start = x - px(PLAYHEAD_SIZE.0) / 2;
        (start, start + px(PLAYHEAD_SIZE.0))
    });
    let overlaps_handle = |x: i32, width: i32| handle.is_some_and(|(a, b)| x < b && x + width > a);
    let mut hint = None;
    if let Some((first, last)) = view.loop_range {
        let a = x_at(first);
        let b = x_at(last);
        canvas.fill_rect(
            a,
            px(RAIL_CENTER - 0.5),
            (b - a).max(1),
            thin,
            TIME_RANGE_EDGES,
        );
        let left_label = (a + px(3.0), font.measure("A", label_size).0 as i32);
        let bw = font.measure("B", label_size).0 as i32;
        let right_label = (b - bw - px(3.0), bw);
        let mut label_hit = None;
        for (x, is_last) in [(a, false), (b, true)] {
            if !overlaps_handle(x, thin) {
                let edge = if view.loop_drag == Some(is_last) {
                    ACTIVE_ORANGE
                } else {
                    TIME_RANGE_EDGES
                };
                canvas.fill_rect(x, px(LOOP_TOP), thin, px(LOOP_HEIGHT), edge);
            }
        }
        let compact = b - a < px(COMPACT_LOOP_SPAN)
            || overlaps_handle(left_label.0, left_label.1)
            || overlaps_handle(right_label.0, right_label.1)
            || overlaps_handle(a, thin)
            || overlaps_handle(b, thin);
        if compact {
            let gap = px(COMPACT_LOOP_LABEL_GAP);
            let width = font.measure("A–B", label_size).0 as i32;
            let (lo, hi) = handle.unwrap_or((a, b));
            let x = if hi + gap + width <= right {
                hi + gap
            } else {
                lo - gap - width
            };
            if x >= left {
                font.draw(
                    canvas,
                    x,
                    px(COMPACT_LOOP_LABEL_TOP),
                    "A–B",
                    label_size,
                    SECONDARY_TEXT,
                );
                label_hit = Some(x..=x + width);
            }
        } else {
            for ((x, _width), text) in [(left_label, "A"), (right_label, "B")] {
                font.draw(
                    canvas,
                    x,
                    px(LOOP_TOP - 1.0),
                    text,
                    label_size,
                    SECONDARY_TEXT,
                );
            }
        }
        if view.loop_drag.is_some()
            || view.pointer.is_some_and(|(x, y)| {
                let x_pixel = x.round() as i32;
                let catch = px(LOOP_EDGE_CATCH);
                layout.hit(x, y)
                    && ((x_pixel - a).abs() <= catch
                        || (x_pixel - b).abs() <= catch
                        || label_hit.is_some_and(|hit| hit.contains(&x_pixel)))
            })
        {
            hint = Some(format!("A  F {first:05}  ·  B  F {last:05}"));
        }
    }
    paint_render_bands(canvas, layout, range, view.render_bands);
    let per_frame = f64::from(right - left) / range.extent().max(1.0);
    let per_second = per_frame * span.fps;
    let minimum_label = f64::from(px(TICK_LABEL_SPACING));
    let frame_ticks = per_frame >= f64::from(px(4.0));
    if frame_ticks {
        let every = (minimum_label / per_frame).ceil().max(1.0) as u32;
        for frame in range.first.ceil() as u32..=range.last.floor() as u32 {
            canvas.fill_rect(
                x_at(frame),
                px(RENDER_LANE_TOP + RENDER_LANE_HEIGHT),
                thin,
                px(2.0),
                BASE_TRACK,
            );
            if frame % every == 0 {
                let label = frame.to_string();
                let x = x_at(frame);
                let width = font.measure(&label, label_size).0 as i32;
                if x + width <= right {
                    font.draw(
                        canvas,
                        x,
                        px(TICK_LABEL_TOP),
                        &label,
                        label_size,
                        SECONDARY_TEXT,
                    );
                }
            }
        }
    } else {
        let second_first = (range.first / span.fps).ceil() as u64;
        let second_last = (range.last / span.fps).floor() as u64;
        let minimum = minimum_label / per_second.max(0.00001);
        let every = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600]
            .into_iter()
            .find(|&seconds| seconds as f64 >= minimum)
            .unwrap_or(7200);
        let tick_every = if per_second > f64::from(px(7.0)) {
            1
        } else {
            every
        };
        for second in (second_first.div_ceil(tick_every) * tick_every..=second_last)
            .step_by(tick_every as usize)
        {
            let x = x_at((second as f64 * span.fps).round() as u32);
            canvas.fill_rect(
                x,
                px(RENDER_LANE_TOP + RENDER_LANE_HEIGHT),
                thin,
                px(2.0),
                BASE_TRACK,
            );
            if second % every == 0 {
                let label = if second >= 60 {
                    format!("{}:{:02}", second / 60, second % 60)
                } else {
                    format!("{second} s")
                };
                let width = font.measure(&label, label_size).0 as i32;
                if x >= label_right && x + width <= right + px(2.0) {
                    font.draw(
                        canvas,
                        x,
                        px(TICK_LABEL_TOP),
                        &label,
                        label_size,
                        SECONDARY_TEXT,
                    );
                    label_right = x + width;
                }
            }
        }
    }
    if span.cuts.len() > 1 {
        let mut next = left;
        for cut in span.cuts.iter().filter(|cut| range.contains(cut.first)) {
            let x = x_at(cut.first);
            canvas.fill_rect(x, px(7.0), thin, px(11.0), TIME_RANGE_EDGES);
            let width = font.measure(&cut.name, label_size).0 as i32;
            if x >= next
                && x + width + px(8.0) < right
                && (x - x_at(view.cursor_frame)).abs() > px(PLAYHEAD_CATCH)
            {
                font.draw(
                    canvas,
                    x + px(4.0),
                    0,
                    &cut.name,
                    label_size,
                    SECONDARY_TEXT,
                );
                next = x + width + px(TICK_LABEL_SPACING);
            }
        }
    }
    let mut strike_clear = left;
    for (name, frame) in span
        .strikes
        .iter()
        .filter(|(_, frame)| range.contains(*frame))
    {
        let x = x_at(*frame);
        let width = font.measure(name, label_size).0 as i32;
        canvas.fill_rect(x, px(1.0), thin, px(4.0), TIME_RANGE_EDGES);
        if span.cuts.len() <= 1
            && x >= strike_clear
            && x + width + px(6.0) <= right
            && (x - x_at(view.cursor_frame)).abs() > px(PLAYHEAD_CATCH)
        {
            font.draw(canvas, x + px(3.0), 0, name, label_size, SECONDARY_TEXT);
            strike_clear = x + width + px(TICK_LABEL_SPACING);
        }
    }
    if let Some(cursor) = cursor {
        rounded(
            canvas,
            cursor - px(PLAYHEAD_SIZE.0) / 2,
            px(PLAYHEAD_TOP),
            px(PLAYHEAD_SIZE.0),
            px(PLAYHEAD_SIZE.1),
            px(PLAYHEAD_RADIUS),
            ACTIVE_ORANGE,
        );
    }
    canvas.fill_rect(
        left,
        px(NAVIGATOR_TOP),
        right - left,
        px(NAVIGATOR_HEIGHT),
        NAVIGATOR_BED,
    );
    canvas.stroke_rect_inside(
        left,
        px(NAVIGATOR_TOP),
        right - left,
        px(NAVIGATOR_HEIGHT),
        thin,
        NAVIGATOR_EDGE,
    );
    let full = Range::all(span);
    let (start, stop) = layout.navigator_grips(range, full);
    canvas.fill_rect(
        start,
        px(NAVIGATOR_TOP),
        stop - start,
        px(NAVIGATOR_HEIGHT),
        NAVIGATOR_VISIBLE_RANGE,
    );
    canvas.stroke_rect_inside(
        start,
        px(NAVIGATOR_TOP),
        stop - start,
        px(NAVIGATOR_HEIGHT),
        thin,
        TIME_RANGE_EDGES,
    );
    if layout.x_at(range.last, full) - layout.x_at(range.first, full) < px(NAVIGATOR_MINIMUM) {
        let centre = layout.x_at((range.first + range.last) * 0.5, full);
        canvas.fill_rect(
            centre,
            px(NAVIGATOR_TOP),
            thin,
            px(NAVIGATOR_HEIGHT),
            TIME_RANGE_EDGES,
        );
    }
    for x in [start, stop - px(NAVIGATOR_GRIP.0)] {
        rounded(
            canvas,
            x,
            px(NAVIGATOR_TOP - (NAVIGATOR_GRIP.1 - NAVIGATOR_HEIGHT) / 2.0),
            px(NAVIGATOR_GRIP.0),
            px(NAVIGATOR_GRIP.1),
            thin,
            TIME_RANGE_EDGES,
        );
    }
    hint
}

fn paint_render_bands(canvas: &mut Canvas, layout: Layout, range: Range, bands: &[Band]) {
    let px = |measure| layout.px(measure).max(1);
    let top = px(RENDER_LANE_TOP);
    let height = px(RENDER_LANE_HEIGHT);
    let stroke = px(QUICK_STROKE);
    let dash = px(QUICK_DASH);
    let period = dash + px(QUICK_GAP);
    let pitch = px(OLD_HATCH_PITCH);
    for state in [Readiness::Old, Readiness::Quick, Readiness::Final] {
        for band in bands.iter().filter(|band| band.state == state) {
            let from = layout.x_at(f64::from(band.first) - 0.5, range);
            let until = layout
                .x_at(f64::from(band.last) + 0.5, range)
                .max(from + 1)
                .min(layout.right);
            match state {
                Readiness::Final => canvas.fill_rect(from, top, until - from, height, RENDER_FINAL),
                Readiness::Quick => {
                    for x in from..until {
                        if (x - layout.left) % period < dash {
                            canvas.fill_rect(
                                x,
                                top + (height - stroke) / 2,
                                1,
                                stroke,
                                RENDER_QUICK,
                            );
                        }
                    }
                }
                Readiness::Old => {
                    for y in 0..height {
                        for x in from..until {
                            if (x - layout.left + y) % pitch < px(PANEL_EDGE_WIDTH) {
                                canvas.set_pixel(x, top + y, RENDER_OLD);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn paint_preview(
    canvas: &mut Canvas,
    layout: Layout,
    font: &Typeface,
    preview: &Preview,
    fps: f64,
    details: bool,
) {
    let px = |measure| layout.px(measure);
    let border = px(PANEL_EDGE_WIDTH).max(1);
    let image_w = px(PREVIEW_IMAGE_WIDTH);
    let image_h = px(PREVIEW_IMAGE_HEIGHT);
    canvas.fill_rect(border, border, image_w, image_h, BACKGROUND);
    let blit = |canvas: &mut Canvas, thumb: &Thumbnail| {
        let [w, h] = thumb.size;
        let fit = (image_w as f64 / f64::from(w)).min(image_h as f64 / f64::from(h));
        let dw = (f64::from(w) * fit).round() as u32;
        let dh = (f64::from(h) * fit).round() as u32;
        canvas.blit_rgb8_resized(
            &thumb.rgb,
            w,
            h,
            border + (image_w - dw as i32) / 2,
            border + (image_h - dh as i32) / 2,
            dw,
            dh,
        );
    };
    let status = match &preview.image {
        HoverImage::Ready(thumb) => {
            blit(canvas, thumb);
            None
        }
        HoverImage::Drawing(Some(thumb)) => {
            blit(canvas, thumb);
            Some(("Drawing…", Some(thumb.frame), false))
        }
        HoverImage::Drawing(None) => Some(("Drawing…", None, true)),
        HoverImage::Old(thumb) => {
            blit(canvas, thumb);
            Some(("Previous scene · updating…", Some(thumb.frame), false))
        }
        HoverImage::Failed => Some(("Preview unavailable", None, false)),
    };
    if let Some((status, source, empty)) = status {
        let size = HELP_LABEL * layout.scale;
        if let Some(source) = source {
            canvas.fill_rect_alpha(border, border, image_w, image_h, BACKGROUND, PREVIEW_DIM);
            let inset = px(PREVIEW_STATUS_INSET);
            let pad = px(PREVIEW_STATUS_PAD_X);
            let height = px(PREVIEW_STATUS_HEIGHT);
            let x = border + inset;
            let y = border + image_h - inset - height;
            let mut label = status.to_owned();
            if details {
                label.push_str(&format!("  F {source:05}"));
            }
            let label = fit_text(font, &label, size, image_w - 2 * (inset + pad));
            let width = font.measure(&label, size).0 as i32 + 2 * pad;
            let radius = px(PREVIEW_STATUS_RADIUS);
            for row in 0..height {
                for col in 0..width {
                    let alpha = (f32::from(OVERLAY_ALPHA)
                        * coverage(col, row, width, height, radius))
                    .round() as u8;
                    canvas.blend_pixel(x + col, y + row, OVERLAY_PANEL, alpha);
                }
            }
            font.draw(
                canvas,
                x + pad,
                y + px(PREVIEW_STATUS_PAD_Y),
                &label,
                size,
                SECONDARY_TEXT,
            );
        } else {
            let text_width = font.measure(status, size).0 as i32;
            let indicator = if empty { px(PREVIEW_INDICATOR_SIZE) } else { 0 };
            let gap = if empty { px(PREVIEW_INDICATOR_GAP) } else { 0 };
            let x = border + (image_w - indicator - gap - text_width) / 2;
            let y = border + (image_h - px(14.0)) / 2;
            let edge = px(PANEL_EDGE_WIDTH).max(1);
            let top = border + (image_h - indicator) / 2;
            for dy in 0..indicator {
                for dx in 0..indicator {
                    let r = indicator / 2;
                    let outside = coverage(dx, dy, indicator, indicator, r);
                    let inside = if dx >= edge
                        && dy >= edge
                        && dx < indicator - edge
                        && dy < indicator - edge
                    {
                        coverage(
                            dx - edge,
                            dy - edge,
                            indicator - 2 * edge,
                            indicator - 2 * edge,
                            r - edge,
                        )
                    } else {
                        0.0
                    };
                    let alpha = ((outside - inside).max(0.0) * 255.0).round() as u8;
                    canvas.blend_pixel(x + dx, top + dy, SECONDARY_TEXT, alpha);
                }
            }
            font.draw(canvas, x + indicator + gap, y, status, size, SECONDARY_TEXT);
        }
    }
    let baseline = border + image_h + px((PREVIEW_FOOTER_HEIGHT - 16.0) / 2.0);
    let text_size = TIME_LABEL * layout.scale;
    let moment = format!("{:.3} s", f64::from(preview.frame) / fps);
    let frame = format!("F {:05}", preview.frame);
    font.draw(
        canvas,
        border + px(BADGE_PAD),
        baseline,
        &moment,
        text_size,
        MAIN_TEXT,
    );
    let right =
        canvas.width() as i32 - border - px(BADGE_PAD) - font.measure(&frame, text_size).0 as i32;
    font.draw(canvas, right, baseline, &frame, text_size, SECONDARY_TEXT);
}

fn fit_label(font: &Typeface, label: &str, size: f32, width: usize) -> String {
    if font.measure(label, size).0 as usize <= width {
        return label.to_owned();
    }
    let mut name = label.to_owned();
    while name.pop().is_some() {
        let short = format!("{name}…");
        if font.measure(&short, size).0 as usize <= width {
            return short;
        }
    }
    "…".into()
}

fn quality_label(name: &str) -> &str {
    match name {
        Quality::DEFAULT => "Draft",
        Quality::FAST => "Fast",
        Quality::FILM => "Final",
        other => other,
    }
}

fn view_label(mode: rendom_render::View) -> &'static str {
    match mode {
        rendom_render::View::Film => "Film",
        rendom_render::View::Clay => "Clay",
        rendom_render::View::Wire => "Wire",
        rendom_render::View::Depth => "Depth",
        rendom_render::View::Normals => "Normals",
        rendom_render::View::Light => "Light",
    }
}

fn resolution_label([w, h]: [u32; 2]) -> String {
    if w * 9 == h * 16 {
        format!("{h}p")
    } else {
        format!("{w}×{h}")
    }
}

impl Timeline {
    pub fn draw(
        &mut self,
        size: (usize, usize),
        scale: f32,
        view: View<'_>,
    ) -> Result<Vec<Panel>, Error> {
        use super::icons;
        let Some(layout) = Layout::new(size, scale) else {
            return Ok(Vec::new());
        };
        let px = |value| layout.px(value);
        let font = &self.font;
        let mut panels = Vec::with_capacity(6);
        if let Some(([x, y, right, bottom], name)) = view.outline {
            let edge = px(PANEL_EDGE_WIDTH).max(1);
            let w = right - x;
            let h = bottom - y;
            if w > edge * 2 && h > edge * 2 {
                let sides = [
                    (x, y, w, edge),
                    (x, bottom - edge, w, edge),
                    (x, y + edge, edge, h - 2 * edge),
                    (right - edge, y + edge, edge, h - 2 * edge),
                ];
                for (i, (x, y, w, h)) in sides.into_iter().enumerate() {
                    let canvas = Canvas::new(w as u32, h as u32, ACTIVE_ORANGE)?;
                    panels.push(self.marker[i].finish(
                        6 + i,
                        (x as u32, y as u32),
                        canvas,
                        0,
                        255,
                    )?);
                }
                if view.chosen != Some(name) {
                    let font_size = TIME_LABEL * scale;
                    let width = font.measure(name, font_size).0 as i32 + px(2.0 * BADGE_PAD);
                    let height = px(BADGE_HEIGHT);
                    let mut canvas =
                        panel(width, height, px(BUTTON_RADIUS), edge, OVERLAY_PANEL)?;
                    font.draw(
                        &mut canvas,
                        px(BADGE_PAD),
                        px((BADGE_HEIGHT - 16.0) / 2.0),
                        name,
                        font_size,
                        MAIN_TEXT,
                    );
                    let at = (
                        x.clamp(0, (layout.width - width).max(0)) as u32,
                        (y - height - edge).max(0) as u32,
                    );
                    panels.push(self.marker[4].finish(10, at, canvas, px(BUTTON_RADIUS), 255)?);
                }
            }
        }
        if let Some((gizmo, active)) = view.gizmo {
            let margin = px(GIZMO_ARM + GIZMO_END + 2.0 * HELP_LABEL);
            let [cx, cy] = gizmo.centre.map(|v| v.round() as i32);
            let x = (cx - margin).max(0);
            let y = (cy - margin).max(0);
            let right = (cx + margin).min(layout.width);
            let bottom = (cy + margin).min(if view.controls.fullscreen {
                size.1 as i32
            } else {
                layout.top
            });
            if right > x && bottom > y {
                let mut canvas = Canvas::new((right - x) as u32, (bottom - y) as u32, BACKGROUND)?
                    .with_background_alpha(0);
                gizmo.paint(&mut canvas, font, [x as f32, y as f32], active);
                panels.push(
                    self.gizmo
                        .finish(13, (x as u32, y as u32), canvas, 0, 255)?,
                );
            }
        }
        if let Some((place, name)) = view.inspector.zip(view.chosen) {
            let [x, y, width, height] = place.bounds;
            let pad = px(INSPECTOR_PADDING);
            let edge = px(PANEL_EDGE_WIDTH).max(1);
            let radius = px(PANEL_RADIUS);
            let mut canvas = panel(width, height, radius, edge, OVERLAY_PANEL)?;
            let name = fit_label(font, name, MAIN_LABEL * scale, (width - 2 * pad) as usize);
            font.draw(&mut canvas, pad, pad, &name, MAIN_LABEL * scale, MAIN_TEXT);
            for (rect, mode) in place
                .modes
                .into_iter()
                .zip([Mode::Move, Mode::Rotate, Mode::Scale])
            {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let selected = view.edit_mode == mode;
                let hovered = view.pointer.is_some_and(|(px, py)| contains_rect(rect, px, py));
                if selected || hovered {
                    rounded(
                        &mut canvas,
                        left,
                        top,
                        w,
                        h,
                        px(BUTTON_RADIUS),
                        if selected {
                            ACTIVE_DARK_FILL
                        } else {
                            HOVER_FILL
                        },
                    );
                }
                let size = TIME_LABEL * scale;
                let label = mode.label();
                let text_x = left + (w - font.measure(label, size).0 as i32) / 2;
                let ink = if selected {
                    ACTIVE_ORANGE
                } else if hovered {
                    MAIN_TEXT
                } else {
                    SECONDARY_TEXT
                };
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((INSPECTOR_MODE_HEIGHT - 16.0) / 2.0),
                    label,
                    size,
                    ink,
                );
            }
            if let Some(([px_at, py_at, pz_at], yaw)) = view.chosen_pose {
                let values_y = place.modes[0][1] - y + place.modes[0][3] + px(10.0);
                let label_size = HELP_LABEL * scale;
                let value_size = TIME_LABEL * scale;
                let yaw_col = width - pad - px(46.0);
                font.draw(&mut canvas, pad, values_y, "At", label_size, SECONDARY_TEXT);
                font.draw(
                    &mut canvas,
                    yaw_col,
                    values_y,
                    "Yaw",
                    label_size,
                    SECONDARY_TEXT,
                );
                let pos_text = format!("{px_at:.2}, {py_at:.2}, {pz_at:.2}");
                let pos_text = fit_label(
                    font,
                    &pos_text,
                    value_size,
                    (yaw_col - pad - px(8.0)).max(24) as usize,
                );
                tabular(
                    font,
                    &mut canvas,
                    pad,
                    values_y + px(14.0),
                    &pos_text,
                    value_size,
                    MAIN_TEXT,
                );
                tabular(
                    font,
                    &mut canvas,
                    yaw_col,
                    values_y + px(14.0),
                    &format!("{yaw:.0}°"),
                    value_size,
                    MAIN_TEXT,
                );
            }
            if view.dirty {
                let label = "Not saved";
                let size = HELP_LABEL * scale;
                let top = place.save[1] - y + px((CONTROL_HEIGHT - 14.0) / 2.0);
                font.draw(&mut canvas, pad, top, label, size, SECONDARY_TEXT);
            }
            for (index, (rect, label, enabled)) in [
                (place.undo, "Undo", view.can_undo),
                (place.save, "Save", view.dirty),
            ]
            .into_iter()
            .enumerate()
            {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let hovered = enabled
                    && view
                        .pointer
                        .is_some_and(|(px, py)| contains_rect(rect, px, py));
                let filled = index == 1 && view.dirty;
                if filled || hovered {
                    rounded(
                        &mut canvas,
                        left,
                        top,
                        w,
                        h,
                        px(BUTTON_RADIUS),
                        if filled { ACTIVE_ORANGE } else { HOVER_FILL },
                    );
                }
                let size = TIME_LABEL * scale;
                let ink = if filled {
                    ACTIVE_TEXT
                } else if enabled {
                    MAIN_TEXT
                } else {
                    DISABLED_TEXT
                };
                let text_x = left + (w - font.measure(label, size).0 as i32) / 2;
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    label,
                    size,
                    ink,
                );
            }
            panels.push(
                self.inspector
                    .finish(14, (x as u32, y as u32), canvas, radius, 255)?,
            );
        }
        let mut loop_hint = None;
        if view.opacity != 0 {
            let bg = if view.controls.fullscreen {
                OVERLAY_PANEL
            } else {
                ROW
            };
            let base = if view.controls.fullscreen {
                OVERLAY_ALPHA
            } else {
                255
            };
            let mut canvas =
                Canvas::new(size.0 as u32, layout.height as u32, bg)?.with_background_alpha(base);
            paint_transport(&mut canvas, layout, &view);
            loop_hint = paint_ruler(font, &mut canvas, layout, &view);
            let top = px((ROW_HEIGHT - CONTROL_HEIGHT) / 2.0);
            if layout.compact {
                let fs_w = px(CONTROL_WIDTHS[3]);
                let fs_x = layout.width - layout.inset - fs_w;
                if let Some(colour) = state_fill(&view, Some(Choice::Fullscreen), false) {
                    rounded(
                        &mut canvas,
                        fs_x,
                        top,
                        fs_w,
                        px(CONTROL_HEIGHT),
                        px(BUTTON_RADIUS),
                        colour,
                    );
                }
                let icon = if view.controls.fullscreen {
                    &icons::FULLSCREEN_EXIT
                } else {
                    &icons::FULLSCREEN
                };
                icon.paint(
                    &mut canvas,
                    fs_x + fs_w / 2,
                    layout.height / 2,
                    px(ICON_SIZE),
                    SECONDARY_TEXT,
                );
            } else {
                let y = px((ROW_HEIGHT - 16.0) / 2.0);
                let time = format!("{:.3} s", f64::from(view.frame) / view.span.fps);
                let x = layout.right + layout.gap;
                let number_size = TIME_LABEL * scale;
                let end = tabular(font, &mut canvas, x, y, &time, number_size, MAIN_TEXT);
                tabular(
                    font,
                    &mut canvas,
                    end + px(BADGE_GAP),
                    y,
                    &format!("F {:05}", view.frame),
                    number_size,
                    SECONDARY_TEXT,
                );
                let separator = x + px(TIME_GROUP) + layout.gap;
                canvas.fill_rect(
                    separator,
                    px((ROW_HEIGHT - TIME_SEPARATOR_HEIGHT) / 2.0),
                    px(TIME_SEPARATOR_WIDTH).max(1),
                    px(TIME_SEPARATOR_HEIGHT),
                    PANEL_EDGE,
                );
                let captions = [
                    quality_label(view.controls.selected).to_owned(),
                    resolution_label(view.controls.resolution),
                    "1:1".to_owned(),
                    String::new(),
                ];
                let choices = [
                    Choice::Menu(Menu::Quality),
                    Choice::Menu(Menu::Resolution),
                    Choice::Pixels,
                    Choice::Fullscreen,
                ];
                for (index, ((x, width), text)) in
                    layout.controls().into_iter().zip(captions).enumerate()
                {
                    let action = choices[index];
                    let open =
                        matches!(action, Choice::Menu(menu) if view.controls.menu == Some(menu));
                    let selected = action == Choice::Pixels && view.controls.pixels;
                    let fill =
                        state_fill(&view, Some(action), selected).or(open.then_some(HOVER_FILL));
                    if let Some(colour) = fill {
                        rounded(
                            &mut canvas,
                            x,
                            top,
                            width,
                            px(CONTROL_HEIGHT),
                            px(BUTTON_RADIUS),
                            colour,
                        );
                    }
                    let colour = if selected { ACTIVE_ORANGE } else { MAIN_TEXT };
                    if index < 3 {
                        let text_x = if index == 2 {
                            x + (width - font.measure(&text, MAIN_LABEL * scale).0 as i32) / 2
                        } else {
                            x + px(MENU_ITEM_PAD)
                        };
                        font.draw(
                            &mut canvas,
                            text_x,
                            px((ROW_HEIGHT - 18.0) / 2.0),
                            &text,
                            MAIN_LABEL * scale,
                            colour,
                        );
                        if index < 2 {
                            let icon = if open {
                                &icons::CHEVRON_UP
                            } else {
                                &icons::CHEVRON_DOWN
                            };
                            icon.paint(
                                &mut canvas,
                                x + width - px(TOP_CONTROL_PAD),
                                layout.height / 2,
                                px(CHEVRON_SIZE),
                                SECONDARY_TEXT,
                            );
                        }
                    } else {
                        let icon = if view.controls.fullscreen {
                            &icons::FULLSCREEN_EXIT
                        } else {
                            &icons::FULLSCREEN
                        };
                        icon.paint(
                            &mut canvas,
                            x + width / 2,
                            layout.height / 2,
                            px(ICON_SIZE),
                            SECONDARY_TEXT,
                        );
                    }
                }
            }
            panels.push(
                self.row
                    .finish(0, (0, layout.top as u32), canvas, 0, view.opacity)?,
            );
        }

        let detail = || {
            let cut = view
                .span
                .cut_at(view.frame)
                .map_or("—", |cut| cut.name.as_str());
            format!("{cut}  ·  {}  ·  {:.1} ms", view.quality, view.draw_ms)
        };
        let message = view
            .help
            .or(view.status)
            .map(str::to_owned)
            .or(loop_hint)
            .or_else(|| {
                (!view.render_bands.is_empty()
                    && view
                        .pointer
                        .is_some_and(|(x, y)| layout.over_render_lane(x, y)))
                .then(|| "Final ready · Quick only · Out of date · Not ready".to_owned())
            })
            .or_else(|| view.details.then(detail))
            .or_else(|| view.refining.then(|| "Drawing…".to_owned()));
        if let Some(message) = message {
            let height = px(BADGE_HEIGHT);
            let fit = px(NOTE_MAX_WIDTH).min((size.0 as i32 - px(2.0 * BADGE_INSET)).max(1));
            let left = px(BADGE_PAD + BADGE_GAP + 4.0);
            let label = TIME_LABEL * scale;
            let message = fit_text(font, &message, label, fit - left - px(BADGE_PAD));
            let width = (font.measure(&message, label).0 as i32 + left + px(BADGE_PAD)).min(fit);
            let mut canvas = Canvas::new(width as u32, height as u32, OVERLAY_PANEL)?
                .with_background_alpha(OVERLAY_ALPHA);
            let dot = px(4.0);
            let color = if view.error { ERROR } else { SECONDARY_TEXT };
            rounded(
                &mut canvas,
                px(BADGE_PAD),
                (height - dot) / 2,
                dot,
                dot,
                dot / 2,
                color,
            );
            font.draw(
                &mut canvas,
                left,
                px((BADGE_HEIGHT - 16.0) / 2.0),
                &message,
                label,
                color,
            );
            let at = (
                px(BADGE_INSET) as u32,
                (layout.top - height - px(NOTE_GAP)).max(0) as u32,
            );
            panels.push(
                self.note
                    .finish(1, at, canvas, px(BUTTON_RADIUS), view.opacity)?,
            );
        }

        if view.opacity != 0 && layout.top_group().0 >= layout.inset {
            let (x, y) = layout.top_group();
            let top_height = px(TOP_CONTROL_HEIGHT);
            let view_width = px(VIEW_WIDTH);
            let mut canvas = panel(
                view_width,
                top_height,
                px(PANEL_RADIUS),
                px(PANEL_EDGE_WIDTH),
                OVERLAY_PANEL,
            )?;
            if let Some(color) = state_fill(
                &view,
                Some(Choice::Menu(Menu::View)),
                view.controls.menu == Some(Menu::View),
            ) {
                rounded(
                    &mut canvas,
                    px(1.0),
                    px(1.0),
                    view_width - px(2.0),
                    top_height - px(2.0),
                    px(PANEL_RADIUS - 1.0),
                    color,
                );
            }
            font.draw(
                &mut canvas,
                px(TOP_CONTROL_PAD),
                px((TOP_CONTROL_HEIGHT - 18.0) / 2.0),
                view_label(view.controls.view),
                MAIN_LABEL * scale,
                MAIN_TEXT,
            );
            let chevron = if view.controls.menu == Some(Menu::View) {
                &icons::CHEVRON_UP
            } else {
                &icons::CHEVRON_DOWN
            };
            chevron.paint(
                &mut canvas,
                view_width - px(TOP_CONTROL_PAD + 3.0),
                top_height / 2,
                px(CHEVRON_SIZE),
                SECONDARY_TEXT,
            );
            panels.push(self.top.finish(
                2,
                (x.max(0) as u32, y as u32),
                canvas,
                px(PANEL_RADIUS),
                view.opacity,
            )?);

            let width = px(CAMERA_SEGMENTS_WIDTH);
            let mut canvas = panel(
                width,
                top_height,
                px(PANEL_RADIUS),
                px(PANEL_EDGE_WIDTH),
                OVERLAY_PANEL,
            )?;
            let inset = px(CAMERA_SEGMENT_INSET);
            let segment =
                (CAMERA_SEGMENTS_WIDTH - 2.0 * CAMERA_SEGMENT_INSET - CAMERA_SEGMENT_GAP) / 2.0;
            for (index, (is_free, text)) in [(false, "Film camera"), (true, "Free camera")]
                .into_iter()
                .enumerate()
            {
                let start = CAMERA_SEGMENT_INSET + index as f32 * (segment + CAMERA_SEGMENT_GAP);
                let x = px(start);
                let segment_width = px(start + segment) - x;
                let active = is_free == view.free_badge.is_some();
                if let Some(color) = state_fill(&view, Some(Choice::Camera(is_free)), active) {
                    rounded(
                        &mut canvas,
                        x,
                        inset,
                        segment_width,
                        px(CAMERA_SEGMENT_HEIGHT),
                        px(BUTTON_RADIUS),
                        color,
                    );
                }
                let label = MAIN_LABEL * scale;
                font.draw(
                    &mut canvas,
                    x + (segment_width - font.measure(text, label).0 as i32) / 2,
                    px((TOP_CONTROL_HEIGHT - 18.0) / 2.0),
                    text,
                    label,
                    if active {
                        ACTIVE_ORANGE
                    } else {
                        SECONDARY_TEXT
                    },
                );
            }
            let at = (
                (x + px(VIEW_WIDTH + TOP_CONTROL_GAP)).max(0) as u32,
                y as u32,
            );
            panels.push(
                self.camera
                    .finish(3, at, canvas, px(PANEL_RADIUS), view.opacity)?,
            );
        }
        if let Some(speed) = view.free_badge {
            let badge = format!("Fly  {speed}");
            let label = TIME_LABEL * scale;
            let text_x = px(BADGE_PAD + ICON_SIZE + BADGE_GAP);
            let width = text_x + font.measure(&badge, label).0 as i32 + px(BADGE_PAD);
            let height = px(BADGE_HEIGHT);
            let mut canvas = Canvas::new(width as u32, height as u32, OVERLAY_PANEL)?
                .with_background_alpha(OVERLAY_ALPHA);
            icons::FLY.paint(
                &mut canvas,
                px(BADGE_PAD + ICON_SIZE / 2.0),
                height / 2,
                px(ICON_SIZE),
                MAIN_TEXT,
            );
            font.draw(
                &mut canvas,
                text_x,
                px((BADGE_HEIGHT - 16.0) / 2.0),
                &badge,
                label,
                MAIN_TEXT,
            );
            let inset = px(BADGE_INSET) as u32;
            panels.push(
                self.badge
                    .finish(4, (inset, inset), canvas, px(BUTTON_RADIUS), 255)?,
            );
        }

        if view.opacity != 0
            && let Some(preview) = &view.preview
        {
            let width = px(PREVIEW_WIDTH);
            let height = px(PREVIEW_HEIGHT);
            let inset = px(MENU_EDGE_INSET);
            let x = (preview.x.round() as i32 - width / 2)
                .clamp(inset, (layout.width - width - inset).max(inset));
            let y = (layout.top - height - px(PREVIEW_GAP)).max(0);
            let mut canvas = panel(
                width,
                height,
                px(PREVIEW_RADIUS),
                px(PANEL_EDGE_WIDTH),
                MENU,
            )?;
            paint_preview(
                &mut canvas,
                layout,
                font,
                preview,
                view.span.fps,
                view.details,
            );
            panels.push(self.preview.finish(
                11,
                (x as u32, y as u32),
                canvas,
                px(PREVIEW_RADIUS),
                view.opacity,
            )?);
        }

        if let Some(menu) = view.controls.menu {
            let (x, top, width, height) = layout.popup_shape(menu, view.controls.fluid);
            let mut canvas = panel(width, height, px(PANEL_RADIUS), px(PANEL_EDGE_WIDTH), MENU)?;
            let (caption, header) = if menu == Menu::Quality {
                ("Quality", px(24.0))
            } else {
                ("", 0)
            };
            let pad = px(MENU_INSET);
            let item_pad = px(MENU_ITEM_PAD);
            font.draw(
                &mut canvas,
                pad + item_pad,
                pad + px(7.0),
                caption,
                HELP_LABEL * scale,
                SECONDARY_TEXT,
            );
            let mut row =
                |index: usize, label: &str, action: Choice, selected: bool, enabled: bool| {
                    let y = pad + header + px(MENU_ITEM_HEIGHT) * index as i32;
                    if enabled && let Some(color) = state_fill(&view, Some(action), false) {
                        rounded(
                            &mut canvas,
                            pad,
                            y,
                            width - 2 * pad,
                            px(MENU_ITEM_HEIGHT),
                            px(BUTTON_RADIUS),
                            color,
                        );
                    }
                    let color = if selected {
                        ACTIVE_ORANGE
                    } else if enabled {
                        MAIN_TEXT
                    } else {
                        DISABLED_TEXT
                    };
                    font.draw(
                        &mut canvas,
                        pad + item_pad,
                        y + px((MENU_ITEM_HEIGHT - 18.0) / 2.0),
                        label,
                        MAIN_LABEL * scale,
                        color,
                    );
                    if selected {
                        let d = px(4.0);
                        rounded(
                            &mut canvas,
                            width - pad - item_pad - d,
                            y + (px(MENU_ITEM_HEIGHT) - d) / 2,
                            d,
                            d,
                            d / 2,
                            ACTIVE_ORANGE,
                        );
                    }
                };
            match menu {
                Menu::Quality => {
                    for (i, name) in QUALITIES.into_iter().enumerate() {
                        row(
                            i,
                            quality_label(name),
                            Choice::Quality(name),
                            name == view.controls.selected,
                            !view.controls.fluid || name != Quality::FAST,
                        );
                    }
                    if view.controls.fluid {
                        let y = pad + header + px(MENU_ITEM_HEIGHT) * QUALITIES.len() as i32;
                        let left = pad + item_pad;
                        canvas.draw_hline(left, width - left, y + px(6.0), PANEL_EDGE);
                        let (reason, detail) = super::FAST_NEEDS_MODELS
                            .split_once(": ")
                            .expect("Fast reason");
                        font.draw(
                            &mut canvas,
                            left,
                            y + px(11.0),
                            &format!("{reason}:"),
                            HELP_LABEL * scale,
                            SECONDARY_TEXT,
                        );
                        font.draw(
                            &mut canvas,
                            left,
                            y + px(25.0),
                            detail,
                            HELP_LABEL * scale,
                            SECONDARY_TEXT,
                        );
                    }
                }
                Menu::View => {
                    for (i, mode) in rendom_render::View::ALL.into_iter().enumerate() {
                        let available = super::player::available_view(mode, view.controls.way);
                        let name = if available {
                            view_label(mode).to_owned()
                        } else {
                            format!("{} · {}", view_label(mode), "Use Draft")
                        };
                        row(
                            i,
                            &name,
                            Choice::View(mode),
                            mode == view.controls.view,
                            available,
                        );
                    }
                }
                Menu::Resolution => {
                    for (i, size @ [w, h]) in RESOLUTIONS.into_iter().enumerate() {
                        let enabled = same_shape(size, view.controls.resolution);
                        let label = if enabled {
                            format!("{w}×{h}")
                        } else {
                            format!("{w}×{h} · Scene aspect")
                        };
                        row(
                            i,
                            &label,
                            Choice::Resolution(size),
                            size == view.controls.resolution,
                            enabled,
                        );
                    }
                }
            }
            panels.push(self.popup.finish(
                5,
                (x as u32, top as u32),
                canvas,
                px(PANEL_RADIUS),
                255,
            )?);
        }
        Ok(panels)
    }
}

fn fit_text(font: &Typeface, text: &str, size: f32, width: i32) -> String {
    if font.measure(text, size).0 as i32 <= width {
        return text.to_owned();
    }
    let mut text = text.to_owned();
    let remaining = (width - font.measure("…", size).0 as i32).max(0);
    while font.measure(&text, size).0 as i32 > remaining {
        text.pop();
    }
    text.push('…');
    text
}

fn panel(width: i32, height: i32, radius: i32, edge: i32, fill: [u8; 3]) -> Result<Canvas, Error> {
    let base = if fill == MENU { 255 } else { OVERLAY_ALPHA };
    let mut canvas = Canvas::new(width as u32, height as u32, fill)?.with_background_alpha(base);
    let r = (radius - edge).max(0);
    for y in 0..height {
        for x in 0..width {
            if x >= radius && x < width - radius && y >= radius && y < height - radius {
                continue;
            }
            let inner = if x < edge || x >= width - edge || y < edge || y >= height - edge {
                0.0
            } else {
                coverage(x - edge, y - edge, width - 2 * edge, height - 2 * edge, r)
            };
            canvas.blend_pixel(x, y, PANEL_EDGE, ((1.0 - inner) * 255.0).round() as u8);
        }
    }
    Ok(canvas)
}

impl Surface {
    fn finish(
        &mut self,
        id: usize,
        at: (u32, u32),
        canvas: Canvas,
        radius: i32,
        opacity: u8,
    ) -> Result<Panel, Error> {
        let (width, height) = (canvas.width(), canvas.height());
        let (source, alpha) = canvas.into_pixels();
        let mut next = Vec::with_capacity(width as usize * height as usize * 4);
        for (index, &[r, g, b]) in source.as_chunks::<3>().0.iter().enumerate() {
            let x = (index % width as usize) as i32;
            let y = (index / width as usize) as i32;
            let alpha = alpha.as_ref().map_or(255, |plane| plane[index]);
            let a = (f32::from(alpha) * coverage(x, y, width as i32, height as i32, radius)).round()
                as u8;
            let premult = |c: u8| ((u16::from(c) * u16::from(a) + 127) / 255) as u8;
            next.extend_from_slice(&[premult(b), premult(g), premult(r), a]);
        }
        if &*self.pixels != next.as_slice() {
            self.pixels = next.into();
        }
        Ok(Panel {
            id,
            at,
            width,
            height,
            opacity,
            pixels: self.pixels.clone(),
        })
    }
}
