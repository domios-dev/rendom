use super::ShotSpan;
use rendom_core::Error;
use rendom_render::Quality;
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::Typeface;

use super::frame_store::{Band, HoverImage, Readiness, Thumbnail};
use super::gizmo::{Gizmo, Handle, Mode};
use super::path::{CameraPath, KeyPart, ObjectPath, PathKey, focal_mm};
use super::range::Range;
use super::style::look::*;
use super::track::{
    AUTO_KEY_WIDTH, BoxSelect, KeyTrack, KeyTrackData, StretchState, TRACK_HEIGHT,
    paint_auto_key_icon,
};
use std::sync::Arc;

pub(super) use super::style::look::ROW_HEIGHT;
const QUALITIES: [&str; 3] = [Quality::DEFAULT, Quality::FAST, Quality::FILM];
const PANEL_SOUND_MONITOR: usize = 22;
const RESOLUTIONS: [[u32; 2]; 4] = [[960, 540], [1920, 1080], [3840, 2160], [1080, 1920]];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum MorePage {
    Root,
    Quality,
    Resolution,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum KeyMenuAction {
    Copy,
    Delete,
    ToggleCorner,
    CycleEase,
    StretchUp,
    StretchDown,
}

const KEY_MENU_ACTIONS: [(KeyMenuAction, &str); 6] = [
    (KeyMenuAction::Copy, "Copy key"),
    (KeyMenuAction::Delete, "Delete key"),
    (KeyMenuAction::ToggleCorner, "Toggle Corner"),
    (KeyMenuAction::CycleEase, "Cycle Speed"),
    (KeyMenuAction::StretchUp, "Stretch ×1.25"),
    (KeyMenuAction::StretchDown, "Stretch ×0.75"),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Menu {
    Quality,
    Resolution,
    View,
    More(MorePage),
    KeyMore,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Choice {
    Transport(Transport),
    Menu(Menu),
    MoreToggle,
    Quality(&'static str),
    Resolution([u32; 2]),
    Pixels,
    Fullscreen,
    Camera(bool),
    Path,
    View(rendom_render::View),
    KeyMenu(KeyMenuAction),
    Dismiss,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MoreItem {
    Quality,
    Resolution,
    Pixels,
    Transport(Transport),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RowMetrics {
    pub time_full: f32,
    pub frame_only: f32,
    pub quality: f32,
    pub resolution: f32,
}

impl RowMetrics {
    pub const fn base() -> Self {
        Self {
            time_full: TIME_GROUP,
            frame_only: TIME_FRAME_ONLY,
            quality: CONTROL_WIDTHS[0],
            resolution: CONTROL_WIDTHS[1],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PopupRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub content_height: i32,
    pub max_scroll: i32,
    pub header: i32,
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
pub(super) struct Surface {
    pixels: Arc<[u8]>,
}

pub(super) struct Timeline {
    row: Surface,
    note: Surface,
    popup: Surface,
    top: Surface,
    camera: Surface,
    path_button: Surface,
    path_overlay: Surface,
    object_path: Surface,
    key_track: Surface,
    monitor: Surface,
    badge: Surface,
    preview: Surface,
    marker: [Surface; 5],
    gizmo: Surface,
    inspector: Surface,
    dirty_bar: Surface,
    superseded_bar: Surface,
    jobs: super::jobs_ui::JobsSurfaces,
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
            path_button: Surface::default(),
            path_overlay: Surface::default(),
            object_path: Surface::default(),
            key_track: Surface::default(),
            monitor: Surface::default(),
            badge: Surface::default(),
            preview: Surface::default(),
            marker: std::array::from_fn(|_| Surface::default()),
            gizmo: Surface::default(),
            inspector: Surface::default(),
            dirty_bar: Surface::default(),
            superseded_bar: Surface::default(),
            jobs: super::jobs_ui::JobsSurfaces::default(),
            font: Typeface::from_bytes(font),
        }
    }
}

pub(super) struct View<'a> {
    pub monitor: Option<(f32, bool, f64)>,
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
    pub camera_path: Option<(&'a CameraPath, Option<usize>, Option<usize>)>,
    pub object_path: Option<(&'a ObjectPath, Option<usize>, Option<usize>)>,
    pub key_track: Option<(
        &'a KeyTrack,
        &'a KeyTrackData,
        &'a [usize],
        Option<BoxSelect>,
        Option<&'a StretchState>,
        Option<i32>,
        bool,
        &'a rendom_core::FilmTime,
    )>,
    pub auto_key: bool,
    pub gizmo: Option<(&'a Gizmo, Option<Handle>)>,
    pub inspector: Option<Inspector>,
    pub key_inspector: Option<KeyInspector>,
    pub dirty_bar: Option<DirtyBar>,
    pub superseded_bar: Option<(SupersededBar, &'a str)>,
    pub work_bar: Option<(super::jobs_ui::WorkBar, Option<&'a str>, Option<&'a str>, u8)>,
    pub jobs_popover: Option<&'a super::jobs_ui::JobsPopover>,
    pub jobs_focused: Option<&'a str>,
    pub jobs_pressed: bool,
    pub selected_key: Option<&'a PathKey>,
    pub key_part: KeyPart,
    pub path_visible: bool,
    pub chosen: Option<&'a str>,
    pub chosen_pose: Option<([f32; 3], [f32; 3])>,
    pub edit_mode: Mode,
    pub dirty: bool,
    pub can_undo: bool,
    pub free_badge: Option<&'a str>,
    pub controls: Controls<'a>,
}

#[derive(Clone)]
pub(super) enum InspectorAction {
    ToggleAutoKey,
    ToggleExpand,
    Mode(Mode),
    Drop,
    Copy,
    Hide,
    Delete,
    Edit(super::edit::Action),
}

/// The same physical rectangles drive the inspector painter and hit testing.
#[derive(Clone, Copy)]
pub(super) struct Inspector {
    pub bounds: [i32; 4],
    pub compact: bool,
    pub expanded: bool,
    pub disclosure: [i32; 4],
    pub auto_key: [i32; 4],
    modes: [[i32; 4]; 3],
    actions: [[i32; 4]; 4],
    undo: [i32; 4],
    save: [i32; 4],
    dirty: bool,
    can_undo: bool,
    three_axes: bool,
}

impl Inspector {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layout: Layout,
        centre: Option<[f32; 2]>,
        subject: Option<[i32; 4]>,
        dirty: bool,
        can_undo: bool,
        three_axes: bool,
        track_height: i32,
        expanded: bool,
    ) -> Self {
        let inset = layout.px(INSPECTOR_INSET);
        let pad = layout.px(INSPECTOR_PADDING);
        let width = layout.px(INSPECTOR_WIDTH);
        let inner = width - 2 * pad;
        let btn_h = layout.px(CONTROL_HEIGHT);
        let mode_y = pad + btn_h + layout.px(8.0);
        let mode_h = layout.px(INSPECTOR_MODE_HEIGHT);
        let values_y = mode_y + mode_h + layout.px(10.0);
        let actions_y = values_y + layout.px(if three_axes { 70.0 } else { 36.0 });
        let buttons_y = actions_y + btn_h + layout.px(8.0);
        let full_height = buttons_y + btn_h + pad;
        let compact_height = btn_h + 2 * pad; // 56 logical px

        let top_y = if layout.top_group_fits() {
            inset + layout.px(TOP_CONTROL_HEIGHT + TOP_CONTROL_GAP)
        } else {
            inset
        };
        let ui_bottom = (layout.top - track_height).max(top_y + compact_height);
        let left_x = inset;
        let right_x = (layout.width - inset - width).max(inset);
        let clear = layout.px(INSPECTOR_CLEARANCE) as f32;
        let gizmo_clear = layout.px(INSPECTOR_CLEARANCE + GIZMO_ARM) as f32;

        let overlaps_subject = |rect: [i32; 4]| -> bool {
            let [rx, ry, rw, rh] = rect;
            let hits_gizmo = centre.is_some_and(|[gx, gy]| {
                gx >= rx as f32 - gizmo_clear
                    && gx <= (rx + rw) as f32 + gizmo_clear
                    && gy >= ry as f32 - gizmo_clear
                    && gy <= (ry + rh) as f32 + gizmo_clear
            });
            let hits_box = subject.is_some_and(|[sx0, sy0, sx1, sy1]| {
                (rx as f32) < (sx1 as f32 + clear)
                    && ((rx + rw) as f32) > (sx0 as f32 - clear)
                    && (ry as f32) < (sy1 as f32 + clear)
                    && ((ry + rh) as f32) > (sy0 as f32 - clear)
            });
            hits_gizmo || hits_box
        };

        let full_bottom_y = ui_bottom - inset - full_height;
        let full_fits_vert = top_y + full_height <= ui_bottom - inset;
        let full_corners = [
            (left_x, top_y),
            (right_x, top_y),
            (right_x, full_bottom_y),
            (left_x, full_bottom_y),
        ];
        let clear_full = if full_fits_vert {
            full_corners.into_iter().find(|&(cx, cy)| {
                cy >= top_y
                    && cy + full_height <= ui_bottom - inset
                    && !overlaps_subject([cx, cy, width, full_height])
            })
        } else {
            None
        };

        let compact = clear_full.is_none() && !expanded;
        let height = if compact { compact_height } else { full_height };
        let (x, y) = if let Some(pos) = clear_full {
            pos
        } else if compact {
            let c_bottom = (ui_bottom - inset - compact_height).max(top_y);
            let candidates = [
                (left_x, top_y),
                (right_x, top_y),
                (left_x, c_bottom),
                (right_x, c_bottom),
            ];
            candidates
                .into_iter()
                .find(|&(cx, cy)| !overlaps_subject([cx, cy, width, compact_height]))
                .unwrap_or((left_x, top_y))
        } else {
            // Explicit transient expansion when user clicked the compact header
            let exp_y = top_y.min((ui_bottom - inset - full_height).max(inset));
            (left_x, exp_y)
        };

        let ak_w = layout.px(AUTO_KEY_WIDTH);
        let auto_key = [x + width - pad - ak_w, y + pad, ak_w, btn_h];
        // Compact header layout: pad(12) + name(70) + gap(8) + chevron(16) + gap(8) + Auto key(84) + pad(12) = 210
        let disclosure_w = (auto_key[0] - (x + pad) - layout.px(8.0)).max(layout.px(48.0));
        let disclosure = [x + pad, y + pad, disclosure_w, btn_h];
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
        let act_w = (inner - 3 * gap) / 4;
        let actions = [
            [x + pad, y + actions_y, act_w, btn_h],
            [x + pad + act_w + gap, y + actions_y, act_w, btn_h],
            [x + pad + 2 * (act_w + gap), y + actions_y, act_w, btn_h],
            [
                x + pad + 3 * (act_w + gap),
                y + actions_y,
                inner - 3 * (act_w + gap),
                btn_h,
            ],
        ];
        let save_w = layout.px(INSPECTOR_SAVE_WIDTH);
        let undo_w = layout.px(INSPECTOR_UNDO_WIDTH);
        let action_gap = layout.px(6.0);
        let save_x = x + width - pad - save_w;
        let undo_x = save_x - action_gap - undo_w;
        Self {
            bounds: [x, y, width, height],
            compact,
            expanded: clear_full.is_none() && expanded,
            disclosure,
            auto_key,
            modes,
            actions,
            undo: [undo_x, y + buttons_y, undo_w, btn_h],
            save: [save_x, y + buttons_y, save_w, btn_h],
            dirty,
            can_undo,
            three_axes,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<InspectorAction> {
        if contains_rect(self.auto_key, x, y) {
            return Some(InspectorAction::ToggleAutoKey);
        }
        if (self.compact || self.expanded) && contains_rect(self.disclosure, x, y) {
            return Some(InspectorAction::ToggleExpand);
        }
        if self.compact {
            return None;
        }
        for (rect, mode) in self.modes.into_iter().zip([Mode::Move, Mode::Rotate, Mode::Scale]) {
            if contains_rect(rect, x, y) {
                return Some(InspectorAction::Mode(mode));
            }
        }
        for (rect, act) in self.actions.into_iter().zip([
            InspectorAction::Drop,
            InspectorAction::Copy,
            InspectorAction::Hide,
            InspectorAction::Delete,
        ]) {
            if contains_rect(rect, x, y) {
                return Some(act);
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

#[derive(Clone)]
pub(super) enum KeyInspectorAction {
    Part(KeyPart),
    Lens,
    ToggleCorner,
    CycleEase,
    Edit(super::edit::Action),
}

/// Physical rectangles for the selected camera key inspector (210 px card).
#[derive(Clone, Copy)]
pub(super) struct KeyInspector {
    pub bounds: [i32; 4],
    parts: [[i32; 4]; 2],
    pub lens: [i32; 4],
    curve: [i32; 4],
    speed: [i32; 4],
    undo: [i32; 4],
    save: [i32; 4],
    dirty: bool,
    can_undo: bool,
}

impl KeyInspector {
    pub fn new(
        layout: Layout,
        path: &CameraPath,
        gizmo_centre: Option<[f32; 2]>,
        dirty: bool,
        can_undo: bool,
        track_height: i32,
    ) -> Self {
        let inset = layout.px(INSPECTOR_INSET);
        let pad = layout.px(INSPECTOR_PADDING);
        let width = layout.px(INSPECTOR_WIDTH);
        let inner = width - 2 * pad;
        let mode_y = pad + layout.px(24.0);
        let mode_h = layout.px(INSPECTOR_MODE_HEIGHT);
        let values_y = mode_y + mode_h + layout.px(10.0);
        let curve_y = values_y + layout.px(36.0);
        let btn_h = layout.px(CONTROL_HEIGHT);
        let buttons_y = curve_y + btn_h + layout.px(8.0);
        let height = buttons_y + btn_h + pad;
        let top_y = inset + layout.px(TOP_CONTROL_HEIGHT + TOP_CONTROL_GAP);
        let bottom_y = (layout.top - track_height - inset - height).max(top_y);
        let left_x = inset;
        let right_x = (layout.width - inset - width).max(inset);
        let path_clear = layout.px(INSPECTOR_CLEARANCE) as f32;
        let gizmo_clear = layout.px(INSPECTOR_CLEARANCE + GIZMO_ARM) as f32;
        let candidates = [
            (right_x, top_y),
            (left_x, top_y),
            (right_x, bottom_y),
            (left_x, bottom_y),
        ];
        let (x, y) = candidates
            .into_iter()
            .find(|&(cx, cy)| {
                let rect = [cx, cy, width, height];
                let hits_path = path.collides(rect, path_clear);
                let hits_gizmo = gizmo_centre.is_some_and(|[gx, gy]| {
                    gx >= cx as f32 - gizmo_clear
                        && gx <= (cx + width) as f32 + gizmo_clear
                        && gy >= cy as f32 - gizmo_clear
                        && gy <= (cy + height) as f32 + gizmo_clear
                });
                !hits_path && !hits_gizmo
            })
            .unwrap_or((right_x, top_y));
        let gap = layout.px(CAMERA_SEGMENT_GAP);
        let pill = (inner - gap) / 2;
        let parts = [
            [x + pad, y + mode_y, pill, mode_h],
            [x + pad + pill + gap, y + mode_y, inner - pill - gap, mode_h],
        ];
        let lens = [x + pad, y + values_y, layout.px(66.0), layout.px(32.0)];
        let curve = [x + pad, y + curve_y, pill, btn_h];
        let speed = [x + pad + pill + gap, y + curve_y, inner - pill - gap, btn_h];
        let save_w = layout.px(INSPECTOR_SAVE_WIDTH);
        let undo_w = layout.px(INSPECTOR_UNDO_WIDTH);
        let action_gap = layout.px(6.0);
        let save_x = x + width - pad - save_w;
        let undo_x = save_x - action_gap - undo_w;
        Self {
            bounds: [x, y, width, height],
            parts,
            lens,
            curve,
            speed,
            undo: [undo_x, y + buttons_y, undo_w, btn_h],
            save: [save_x, y + buttons_y, save_w, btn_h],
            dirty,
            can_undo,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn over_lens(self, x: f32, y: f32) -> bool {
        contains_rect(self.lens, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<KeyInspectorAction> {
        for (rect, part) in self.parts.into_iter().zip([KeyPart::Pos, KeyPart::Target]) {
            if contains_rect(rect, x, y) {
                return Some(KeyInspectorAction::Part(part));
            }
        }
        if contains_rect(self.lens, x, y) {
            return Some(KeyInspectorAction::Lens);
        }
        if contains_rect(self.curve, x, y) {
            return Some(KeyInspectorAction::ToggleCorner);
        }
        if contains_rect(self.speed, x, y) {
            return Some(KeyInspectorAction::CycleEase);
        }
        if self.dirty && contains_rect(self.save, x, y) {
            Some(KeyInspectorAction::Edit(super::edit::Action::Save))
        } else if self.can_undo && contains_rect(self.undo, x, y) {
            Some(KeyInspectorAction::Edit(super::edit::Action::Undo))
        } else {
            None
        }
    }
}

/// Compact 210×56 bottom-right edit-action panel shown only while dirty and no inspector is open.
#[derive(Clone, Copy)]
pub(super) struct DirtyBar {
    pub bounds: [i32; 4],
    undo: [i32; 4],
    save: [i32; 4],
    can_undo: bool,
}

impl DirtyBar {
    pub fn new(layout: Layout, can_undo: bool, track_height: i32) -> Self {
        let inset = layout.px(INSPECTOR_INSET);
        let pad = layout.px(INSPECTOR_PADDING);
        let width = layout.px(INSPECTOR_WIDTH);
        let btn_h = layout.px(CONTROL_HEIGHT);
        let height = btn_h + 2 * pad; // 56 logical px
        let x = (layout.width - inset - width).max(inset);
        let y = (layout.top - track_height - inset - height).max(inset);
        let save_w = layout.px(48.0);
        let undo_w = layout.px(40.0);
        let gap = layout.px(6.0);
        let save_x = x + width - pad - save_w;
        let undo_x = save_x - gap - undo_w;
        Self {
            bounds: [x, y, width, height],
            undo: [undo_x, y + pad, undo_w, btn_h],
            save: [save_x, y + pad, save_w, btn_h],
            can_undo,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<super::edit::Action> {
        if contains_rect(self.save, x, y) {
            Some(super::edit::Action::Save)
        } else if self.can_undo && contains_rect(self.undo, x, y) {
            Some(super::edit::Action::Undo)
        } else {
            None
        }
    }
}

/// Click action on the persistent bottom-left "Mine again" bar when another author overwrote
/// an owner value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SupersededAction {
    MineAgain,
    Dismiss,
}

/// Persistent 30px bottom-left bar (panel id 18) shown whenever another
/// author's later write superseded an owner value, staying visible until answered.
#[derive(Clone, Copy)]
pub(super) struct SupersededBar {
    pub bounds: [i32; 4],
    pub reclaim: [i32; 4],
    pub dismiss: [i32; 4],
}

impl SupersededBar {
    pub fn new(
        layout: Layout,
        label: &str,
        has_note_below: bool,
        avoid_right: Option<[i32; 4]>,
        track_height: i32,
    ) -> Self {
        let inset = layout.px(BADGE_INSET);
        let height = layout.px(BADGE_HEIGHT);
        let gap_y = layout.px(NOTE_GAP);
        let pad = layout.px(BADGE_PAD);
        let right_pad = layout.px(1.0);
        let btn_h = layout.px(28.0);
        let dismiss_w = layout.px(28.0);
        let reclaim_w = layout.px(74.0);
        let btn_gap = layout.px(6.0);
        let dot_and_gaps = layout.px(6.0 + 8.0 + 10.0);
        let label_w = layout.px((label.chars().count() as f32 * 6.8).max(48.0));
        let ideal_w = pad + dot_and_gaps + label_w + reclaim_w + btn_gap + dismiss_w + right_pad;
        let hard_max = layout
            .px(NOTE_MAX_WIDTH)
            .min((layout.width - 2 * inset).max(layout.px(180.0)));
        let stack = if has_note_below {
            height + layout.px(6.0)
        } else {
            0
        };
        let x = inset;
        let mut y = (layout.top - track_height - gap_y - height - stack).max(inset);
        let mut width = ideal_w.min(hard_max);
        if let Some([rx, ry, _rw, rh]) = avoid_right {
            let clearance = layout.px(12.0);
            let overlaps_y = y < ry + rh && y + height > ry;
            if overlaps_y && x + width + clearance > rx {
                let avail = rx - x - clearance;
                let min_comfortable = pad
                    + dot_and_gaps
                    + layout.px(72.0)
                    + reclaim_w
                    + btn_gap
                    + dismiss_w
                    + right_pad;
                if avail >= min_comfortable {
                    width = width.min(avail);
                } else {
                    // Too narrow to sit beside Inspector without overlap: place above Inspector.
                    y = (ry - clearance - height).max(inset);
                }
            }
        }
        let btn_y = y + (height - btn_h) / 2;
        let dismiss_x = x + width - right_pad - dismiss_w;
        let reclaim_x = dismiss_x - btn_gap - reclaim_w;
        Self {
            bounds: [x, y, width, height],
            reclaim: [reclaim_x, btn_y, reclaim_w, btn_h],
            dismiss: [dismiss_x, btn_y, dismiss_w, btn_h],
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        contains_rect(self.bounds, x, y)
    }

    pub fn hit(self, x: f32, y: f32) -> Option<SupersededAction> {
        if contains_rect(self.reclaim, x, y) {
            Some(SupersededAction::MineAgain)
        } else if contains_rect(self.dismiss, x, y) {
            Some(SupersededAction::Dismiss)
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
    pub menu_scroll: i32,
    pub hovered: Option<Choice>,
    pub pressed: Option<Choice>,
    pub layout: Option<Layout>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    pub(super) width: i32,
    pub(super) top: i32,
    pub(super) height: i32,
    pub(super) scale: f32,
    pub(super) left: i32,
    pub(super) right: i32,
    inset: i32,
    gap: i32,
    narrow: bool,
    pub stage: u8,
    metrics: RowMetrics,
}

impl Layout {
    pub fn new(size: (usize, usize), scale: f32) -> Option<Self> {
        Self::resolve(size, scale, RowMetrics::base(), None)
    }

    pub fn resolve(
        size: (usize, usize),
        scale: f32,
        metrics: RowMetrics,
        prev_stage: Option<u8>,
    ) -> Option<Self> {
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let height = px(ROW_HEIGHT);
        if size.1 < height as usize || scale <= 0.0 {
            return None;
        }
        let logical_w = size.0 as f32 / scale;
        let (inset_l, gap_l, narrow) = if logical_w < ROW_TINY_WIDTH {
            (ROW_INSET_TINY, ROW_GROUP_GAP_TINY, true)
        } else if logical_w < 1600.0 {
            (ROW_INSET.0, ROW_GROUP_GAP.0, true)
        } else {
            (ROW_INSET.1, ROW_GROUP_GAP.1, false)
        };
        let ruler_logical = |stage: u8| -> f32 {
            let transport_n = match stage {
                0..=4 => 5.0,
                5 => 3.0,
                _ => 1.0,
            };
            let transport_w = transport_n * TRANSPORT_TARGET + (transport_n - 1.0) * TRANSPORT_GAP;
            let left_l = inset_l + transport_w + gap_l;
            let mut right_used = inset_l + CONTROL_WIDTHS[3];
            if stage >= 2 {
                right_used += gap_l + MORE_WIDTH;
            }
            if stage <= 1 {
                right_used += gap_l + CONTROL_WIDTHS[2];
            }
            if stage <= 2 {
                right_used += gap_l + metrics.resolution;
            }
            if stage <= 3 {
                right_used += gap_l + metrics.quality;
            }
            if stage <= 6 {
                let time_w = if stage == 0 {
                    metrics.time_full
                } else {
                    metrics.frame_only
                };
                right_used += gap_l + TIME_SEPARATOR_WIDTH + gap_l + time_w + gap_l;
            } else {
                right_used += gap_l;
            }
            logical_w - left_l - right_used
        };
        let min_ruler = (logical_w / 3.0).ceil();
        let fit_shrink = (0..=7u8)
            .find(|&s| ruler_logical(s) >= min_ruler)
            .unwrap_or(7);
        let stage = match prev_stage {
            None => fit_shrink,
            Some(prev) if fit_shrink >= prev => fit_shrink,
            Some(prev) => (0..prev)
                .find(|&s| ruler_logical(s) >= min_ruler + ROW_HYSTERESIS)
                .unwrap_or(prev),
        };
        let inset = px(inset_l);
        let gap = px(gap_l);
        let mut layout = Self {
            width,
            top: size.1 as i32 - height,
            height,
            scale,
            left: 0,
            right: 0,
            inset,
            gap,
            narrow,
            stage,
            metrics,
        };
        let transport_n = layout.transport_buttons().len();
        let transport_w = px(
            transport_n as f32 * TRANSPORT_TARGET + (transport_n as f32 - 1.0) * TRANSPORT_GAP,
        );
        layout.left = inset + transport_w + gap;
        layout.right = layout.compute_ruler_right();
        (layout.left + px(PLAYHEAD_CATCH) < layout.right).then_some(layout)
    }

    pub(super) fn px(self, value: f32) -> i32 {
        (value * self.scale).round() as i32
    }

    #[cfg(test)]
    pub fn ruler_logical_width(self) -> f32 {
        (self.right - self.left) as f32 / self.scale
    }

    pub fn reserved(size: (usize, usize), scale: f32) -> u32 {
        Self::new(size, scale).map_or(0, |layout| layout.height as u32)
    }

    fn transport_buttons(self) -> &'static [Transport] {
        match self.stage {
            0..=4 => &TRANSPORT,
            5 => &[Transport::Back, Transport::Play, Transport::Forward],
            _ => &[Transport::Play],
        }
    }

    fn transport_slots(self) -> [Option<((i32, i32), Transport)>; 5] {
        let buttons = self.transport_buttons();
        let mut slots = [None; 5];
        for (i, &button) in buttons.iter().enumerate() {
            slots[i] = Some((
                (
                    self.inset + self.px(i as f32 * (TRANSPORT_TARGET + TRANSPORT_GAP)),
                    self.px(TRANSPORT_TARGET),
                ),
                button,
            ));
        }
        slots
    }

    fn right_controls_layout(self) -> ([Option<((i32, i32), Choice)>; 4], Option<i32>, Option<(i32, i32)>, i32) {
        let mut slots = [None; 4];
        let mut count = 0usize;
        let mut push = |bounds: (i32, i32), choice: Choice| {
            slots[count] = Some((bounds, choice));
            count += 1;
        };
        let fs_w = self.px(CONTROL_WIDTHS[3]);
        let mut cursor = self.width - self.inset - fs_w;
        push((cursor, fs_w), Choice::Fullscreen);
        if self.stage >= 2 {
            let w = self.px(MORE_WIDTH);
            cursor -= self.gap + w;
            push((cursor, w), Choice::MoreToggle);
        }
        if self.stage <= 1 {
            let w = self.px(CONTROL_WIDTHS[2]);
            cursor -= self.gap + w;
            push((cursor, w), Choice::Pixels);
        }
        if self.stage <= 2 {
            let w = self.px(self.metrics.resolution);
            cursor -= self.gap + w;
            push((cursor, w), Choice::Menu(Menu::Resolution));
        }
        if self.stage <= 3 {
            let w = self.px(self.metrics.quality);
            cursor -= self.gap + w;
            push((cursor, w), Choice::Menu(Menu::Quality));
        }
        if self.stage <= 6 {
            let sep_w = self.px(TIME_SEPARATOR_WIDTH).max(1);
            let sep_x = cursor - self.gap - sep_w;
            let time_w = self.px(if self.stage == 0 {
                self.metrics.time_full
            } else {
                self.metrics.frame_only
            });
            let time_x = sep_x - self.gap - time_w;
            let ruler_right = time_x - self.gap;
            (slots, Some(sep_x), Some((time_x, time_w)), ruler_right)
        } else {
            (slots, None, None, cursor - self.gap)
        }
    }

    fn compute_ruler_right(self) -> i32 {
        self.right_controls_layout().3
    }

    fn control_bounds(self, target: Choice) -> Option<(i32, i32)> {
        self.right_controls_layout()
            .0
            .into_iter()
            .flatten()
            .find_map(|(bounds, choice)| (choice == target).then_some(bounds))
    }

    fn more_root_items(self) -> Vec<MoreItem> {
        let mut items = Vec::with_capacity(7);
        if self.stage >= 4 {
            items.push(MoreItem::Quality);
        }
        if self.stage >= 3 {
            items.push(MoreItem::Resolution);
        }
        if self.stage >= 2 {
            items.push(MoreItem::Pixels);
        }
        if self.stage >= 6 {
            items.push(MoreItem::Transport(Transport::Back));
            items.push(MoreItem::Transport(Transport::Forward));
        }
        if self.stage >= 5 {
            items.push(MoreItem::Transport(Transport::Start));
            items.push(MoreItem::Transport(Transport::End));
        }
        items
    }

    pub fn reconcile_menu(self, menu: Option<Menu>) -> Option<Menu> {
        match menu {
            Some(Menu::Quality) if self.stage >= 4 => Some(Menu::More(MorePage::Quality)),
            Some(Menu::More(MorePage::Quality)) if self.stage < 4 => Some(Menu::Quality),
            Some(Menu::Resolution) if self.stage >= 3 => Some(Menu::More(MorePage::Resolution)),
            Some(Menu::More(MorePage::Resolution)) if self.stage < 3 => Some(Menu::Resolution),
            Some(Menu::More(MorePage::Root)) if self.stage < 2 => None,
            Some(Menu::View) if !self.top_group_fits() => None,
            other => other,
        }
    }

    fn top_group(self) -> (i32, i32) {
        let (small, large) = TOP_RIGHT_INSET;
        let inset = self.px(if self.narrow { small } else { large });
        let width = VIEW_WIDTH + CAMERA_SEGMENTS_WIDTH + PATH_SLOT_WIDTH + 2.0 * TOP_CONTROL_GAP;
        (self.width - self.px(width) - inset, inset)
    }

    pub fn top_group_fits(self) -> bool {
        let (small, large) = TOP_RIGHT_INSET;
        let inset = self.px(if self.narrow { small } else { large });
        let (x, y) = self.top_group();
        x >= inset && y + self.px(TOP_CONTROL_HEIGHT) + inset <= self.top
    }

    pub fn popup_rect(self, menu: Menu, fluid: bool) -> PopupRect {
        let px = |u| self.px(u);
        let width = px(MENU_WIDTH).min((self.width - 2 * px(MENU_EDGE_INSET)).max(px(140.0)));
        let header = match menu {
            Menu::Quality => px(24.0),
            Menu::More(MorePage::Quality | MorePage::Resolution) => px(MENU_ITEM_HEIGHT),
            _ => 0,
        };
        let rows = match menu {
            Menu::Quality | Menu::More(MorePage::Quality) => QUALITIES.len(),
            Menu::Resolution | Menu::More(MorePage::Resolution) => RESOLUTIONS.len(),
            Menu::View => rendom_render::View::ALL.len(),
            Menu::More(MorePage::Root) => self.more_root_items().len(),
            Menu::KeyMore => KEY_MENU_ACTIONS.len(),
        };
        let reason = if matches!(menu, Menu::Quality | Menu::More(MorePage::Quality)) && fluid {
            px(42.0)
        } else {
            0
        };
        let inset = px(MENU_INSET);
        let content_height = header + reason + px(MENU_ITEM_HEIGHT) * rows as i32;
        let full_height = 2 * inset + content_height;
        let edge = px(MENU_EDGE_INSET);
        let (anchor_x, top, max_height) = if menu == Menu::View {
            let (tx, ty) = self.top_group();
            let top = ty + px(TOP_CONTROL_HEIGHT + MENU_GAP);
            let avail = (self.top - top - edge).max(px(MENU_ITEM_HEIGHT) + 2 * inset);
            (tx, top, avail)
        } else if menu == Menu::KeyMore {
            let track_top = (self.top - px(TRACK_HEIGHT)).max(edge);
            let avail = (track_top - px(MENU_GAP) - edge).max(px(MENU_ITEM_HEIGHT) + 2 * inset);
            let h = full_height.min(avail);
            let ax = self.width - self.inset;
            (ax - width, (track_top - px(MENU_GAP) - h).max(edge), avail)
        } else {
            let target = match menu {
                Menu::Quality => Choice::Menu(Menu::Quality),
                Menu::Resolution => Choice::Menu(Menu::Resolution),
                Menu::More(_) => Choice::MoreToggle,
                Menu::View | Menu::KeyMore => unreachable!(),
            };
            let (ax, aw) = self
                .control_bounds(target)
                .unwrap_or((self.width - self.inset - px(MORE_WIDTH), px(MORE_WIDTH)));
            let avail = (self.top - px(MENU_GAP) - edge).max(px(MENU_ITEM_HEIGHT) + 2 * inset);
            let h = full_height.min(avail);
            (ax + aw - width, (self.top - px(MENU_GAP) - h).max(edge), avail)
        };
        let height = full_height.min(max_height);
        let inner_height = (height - 2 * inset).max(1);
        let max_scroll = (content_height - inner_height).max(0);
        let x = anchor_x.clamp(edge, (self.width - width - edge).max(edge));
        PopupRect {
            x,
            y: top,
            width,
            height,
            content_height,
            max_scroll,
            header,
        }
    }

    pub fn over_popup(self, x: f32, y: f32, menu: Option<Menu>, fluid: bool) -> bool {
        let Some(menu) = menu else {
            return false;
        };
        let rect = self.popup_rect(menu, fluid);
        let (x, y) = (x as i32, y as i32);
        (rect.x..rect.x + rect.width).contains(&x) && (rect.y..rect.y + rect.height).contains(&y)
    }

    pub fn click(
        self,
        x: f32,
        y: f32,
        menu: Option<Menu>,
        menu_scroll: i32,
        aspect: [u32; 2],
        fluid: bool,
    ) -> Option<Choice> {
        let (x, y) = (x as i32, y as i32);
        let contains = |(left, width)| (left..left + width).contains(&x);
        if let Some(menu) = menu {
            let rect = self.popup_rect(menu, fluid);
            if (rect.y..rect.y + rect.height).contains(&y) && contains((rect.x, rect.width)) {
                let inset = self.px(MENU_INSET);
                let scroll = menu_scroll.clamp(0, rect.max_scroll);
                let local_y = y - rect.y - inset + scroll;
                if local_y < 0 {
                    return Some(Choice::Dismiss);
                }
                if matches!(menu, Menu::More(MorePage::Quality | MorePage::Resolution))
                    && local_y < rect.header
                {
                    return Some(Choice::Menu(Menu::More(MorePage::Root)));
                }
                let content = local_y - rect.header;
                if content < 0 {
                    return Some(Choice::Dismiss);
                }
                let index = (content / self.px(MENU_ITEM_HEIGHT)) as usize;
                return match menu {
                    Menu::Quality | Menu::More(MorePage::Quality) => {
                        QUALITIES.get(index).map(|name| Choice::Quality(name))
                    }
                    Menu::View => rendom_render::View::ALL
                        .get(index)
                        .copied()
                        .map(Choice::View),
                    Menu::Resolution | Menu::More(MorePage::Resolution) => RESOLUTIONS
                        .get(index)
                        .copied()
                        .filter(|&size| same_shape(size, aspect))
                        .map(Choice::Resolution),
                    Menu::More(MorePage::Root) => {
                        self.more_root_items().get(index).copied().map(|item| match item {
                            MoreItem::Quality => Choice::Menu(Menu::More(MorePage::Quality)),
                            MoreItem::Resolution => Choice::Menu(Menu::More(MorePage::Resolution)),
                            MoreItem::Pixels => Choice::Pixels,
                            MoreItem::Transport(button) => Choice::Transport(button),
                        })
                    }
                    Menu::KeyMore => KEY_MENU_ACTIONS
                        .get(index)
                        .map(|(act, _)| Choice::KeyMenu(*act)),
                }
                .or(Some(Choice::Dismiss));
            }
        }
        if self.top_group_fits() {
            let (tx, ty) = self.top_group();
            if (ty..ty + self.px(TOP_CONTROL_HEIGHT)).contains(&y) {
                let view = self.px(VIEW_WIDTH);
                if contains((tx, view)) {
                    return Some(Choice::Menu(Menu::View));
                }
                let left = tx + view + self.px(TOP_CONTROL_GAP);
                let half = self.px(CAMERA_SEGMENTS_WIDTH) / 2;
                if contains((left, half * 2)) {
                    return Some(Choice::Camera(x >= left + half));
                }
                let path_x = left + self.px(CAMERA_SEGMENTS_WIDTH + TOP_CONTROL_GAP);
                if contains((path_x, self.px(PATH_SLOT_WIDTH))) {
                    return Some(Choice::Path);
                }
            }
        }
        let button_top = self.top + (self.height - self.px(CONTROL_HEIGHT)) / 2;
        if (button_top..button_top + self.px(CONTROL_HEIGHT)).contains(&y) {
            for (bounds, button) in self.transport_slots().into_iter().flatten() {
                if contains(bounds) {
                    return Some(Choice::Transport(button));
                }
            }
            for (bounds, action) in self.right_controls_layout().0.into_iter().flatten() {
                if contains(bounds) {
                    return Some(action);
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

pub(super) fn rounded(canvas: &mut Canvas, x: i32, y: i32, w: i32, h: i32, r: i32, colour: [u8; 3]) {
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
    for (bounds, button) in layout.transport_slots().into_iter().flatten() {
        draw_button(canvas, bounds, button);
    }
}

fn tabular_width(font: &Typeface, text: &str, size: f32) -> i32 {
    let cell = font.measure("0", size).0 as i32;
    let mut width = 0;
    for glyph in text.chars() {
        let mut encoded = [0; 4];
        let glyph = glyph.encode_utf8(&mut encoded);
        width += if glyph.as_bytes()[0].is_ascii_digit() {
            cell
        } else {
            font.measure(glyph, size).0 as i32
        };
    }
    width
}

fn paint_ellipsis(canvas: &mut Canvas, cx: i32, cy: i32, scale: f32, colour: [u8; 3]) {
    let d = (2.5 * scale).round().max(2.0) as i32;
    let r = d / 2;
    let step = (5.0 * scale).round().max(4.0) as i32;
    for dx in [-step, 0, step] {
        rounded(canvas, cx + dx - d / 2, cy - d / 2, d, d, r, colour);
    }
}

/// Renders the 16x16 `path.svg` glyph (cubic S-curve with two 1.5px endpoint rings).
fn paint_path_icon(canvas: &mut Canvas, cx: i32, cy: i32, scale: f32, colour: [u8; 3]) {
    let s = scale;
    let ox = cx as f32 - 8.0 * s;
    let oy = cy as f32 - 8.0 * s;
    let pt = |x: f32, y: f32| [ox + x * s, oy + y * s];
    let p0 = pt(4.5, 12.0);
    let c1 = pt(14.0, 12.0);
    let c2 = pt(1.0, 4.0);
    let p3 = pt(11.5, 4.0);
    let eval = |t: f32| {
        let u = 1.0 - t;
        [
            u * u * u * p0[0] + 3.0 * u * u * t * c1[0] + 3.0 * u * t * t * c2[0] + t * t * t * p3[0],
            u * u * u * p0[1] + 3.0 * u * u * t * c1[1] + 3.0 * u * t * t * c2[1] + t * t * t * p3[1],
        ]
    };
    let stroke = 1.4 * s;
    let radius = stroke * 0.5 + 0.5;
    let segs = 16usize;
    let mut prev = eval(0.0);
    for i in 1..=segs {
        let next = eval(i as f32 / segs as f32);
        let span = [next[0] - prev[0], next[1] - prev[1]];
        let denom = (span[0] * span[0] + span[1] * span[1]).max(0.001);
        let x0 = (prev[0].min(next[0]) - radius).floor() as i32;
        let x1 = (prev[0].max(next[0]) + radius).ceil() as i32;
        let y0 = (prev[1].min(next[1]) - radius).floor() as i32;
        let y1 = (prev[1].max(next[1]) + radius).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let t = (((px - prev[0]) * span[0] + (py - prev[1]) * span[1]) / denom)
                    .clamp(0.0, 1.0);
                let d = (px - (prev[0] + span[0] * t)).hypot(py - (prev[1] + span[1] * t));
                let a = ((radius - d).clamp(0.0, 1.0) * 255.0).round() as u8;
                if a > 0 {
                    canvas.blend_pixel(x, y, colour, a);
                }
            }
        }
        prev = next;
    }
    for [ex, ey] in [pt(3.0, 12.0), pt(13.0, 4.0)] {
        let r = 1.6 * s;
        let x0 = (ex - r - 1.0).floor() as i32;
        let x1 = (ex + r + 1.0).ceil() as i32;
        let y0 = (ey - r - 1.0).floor() as i32;
        let y1 = (ey + r + 1.0).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = (x as f32 + 0.5 - ex).hypot(y as f32 + 0.5 - ey);
                let ring = ((r + 0.5 - d).clamp(0.0, 1.0)) * ((d - (r - 1.3 * s)).clamp(0.0, 1.0));
                let a = (ring * 255.0).round() as u8;
                if a > 0 {
                    canvas.blend_pixel(x, y, colour, a);
                }
            }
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
        rendom_render::View::Hidden => "Hidden",
        rendom_render::View::Mirrors => "Mirrors",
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
    pub fn measure_row(
        &self,
        scale: f32,
        frame: u32,
        fps: f64,
        selected_quality: &str,
        resolution: [u32; 2],
    ) -> RowMetrics {
        let base = RowMetrics::base();
        if scale <= 0.0 {
            return base;
        }
        let num_size = TIME_LABEL * scale;
        let label_size = MAIN_LABEL * scale;
        let sec_text = format!("{:.3} s", f64::from(frame) / fps.max(1.0));
        let frame_text = format!("F {frame:05}");
        let sec_w = tabular_width(&self.font, &sec_text, num_size) as f32 / scale;
        let frame_w = tabular_width(&self.font, &frame_text, num_size) as f32 / scale;
        let time_full = base.time_full.max((sec_w + BADGE_GAP + frame_w).ceil());
        let frame_only = base.frame_only.max(frame_w.ceil());
        let dropdown_pad = MENU_ITEM_PAD + CHEVRON_SIZE + TOP_CONTROL_PAD + 4.0;
        let q_text = quality_label(selected_quality);
        let quality = base
            .quality
            .max((self.font.measure(q_text, label_size).0 as f32 / scale + dropdown_pad).ceil());
        let r_text = resolution_label(resolution);
        let resolution = base
            .resolution
            .max((self.font.measure(&r_text, label_size).0 as f32 / scale + dropdown_pad).ceil());
        RowMetrics {
            time_full,
            frame_only,
            quality,
            resolution,
        }
    }

    pub fn draw(
        &mut self,
        size: (usize, usize),
        scale: f32,
        view: View<'_>,
    ) -> Result<Vec<Panel>, Error> {
        use super::icons;
        let Some(layout) = view.controls.layout.or_else(|| Layout::new(size, scale)) else {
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
        if let Some((camera_path, selected, hovered)) = view.camera_path
            && let Some([x0, y0, x1, y1]) = camera_path.bounds
        {
            let w = x1 - x0;
            let h = y1 - y0;
            if w > 0 && h > 0 {
                let mut canvas =
                    Canvas::new(w as u32, h as u32, BACKGROUND)?.with_background_alpha(0);
                camera_path.paint(&mut canvas, font, [x0 as f32, y0 as f32], selected, hovered);
                panels.push(
                    self.path_overlay
                        .finish(12, (x0 as u32, y0 as u32), canvas, 0, 255)?,
                );
            }
        }
        if let Some((object_path, selected, hovered)) = view.object_path
            && let Some([x0, y0, x1, y1]) = object_path.bounds
        {
            let w = x1 - x0;
            let h = y1 - y0;
            if w > 0 && h > 0 {
                let mut canvas =
                    Canvas::new(w as u32, h as u32, BACKGROUND)?.with_background_alpha(0);
                object_path.paint(&mut canvas, font, [x0 as f32, y0 as f32], selected, hovered);
                panels.push(
                    self.object_path
                        .finish(17, (x0 as u32, y0 as u32), canvas, 0, 255)?,
                );
            }
        }
        if let Some((gizmo, active)) = view.gizmo {
            let margin = px(GIZMO_ARM + GIZMO_END + 4.0 * HELP_LABEL);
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
                let avoid = view
                    .camera_path
                    .and_then(|(p, sel, _)| p.selected_avoid_rect(sel, font))
                    .or_else(|| {
                        view.object_path
                            .and_then(|(p, sel, _)| p.selected_avoid_rect(sel, font))
                    });
                gizmo.paint(&mut canvas, font, [x as f32, y as f32], active, avoid);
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
            let show_disclosure = place.compact || place.expanded;
            let disc_hov = show_disclosure
                && view
                    .pointer
                    .is_some_and(|(mx, my)| contains_rect(place.disclosure, mx, my));
            if disc_hov {
                let [dx, dy, dw, dh] = place.disclosure;
                rounded(
                    &mut canvas,
                    dx - x,
                    dy - y,
                    dw,
                    dh,
                    px(BUTTON_RADIUS),
                    HOVER_FILL,
                );
            }
            let name_max_w = if show_disclosure {
                px(70.0).max(24) as usize
            } else {
                (place.auto_key[0] - (x + pad) - px(8.0)).max(24) as usize
            };
            let name = fit_label(font, name, MAIN_LABEL * scale, name_max_w);
            font.draw(
                &mut canvas,
                pad,
                pad + px((CONTROL_HEIGHT - 18.0) / 2.0),
                &name,
                MAIN_LABEL * scale,
                MAIN_TEXT,
            );
            if show_disclosure {
                let chev_icon = if place.expanded {
                    &icons::CHEVRON_UP
                } else {
                    &icons::CHEVRON_DOWN
                };
                // 12 pad + 70 name + 8 gap + 8 half-chevron = 98 logical px center
                chev_icon.paint(
                    &mut canvas,
                    pad + px(70.0 + 8.0 + 8.0),
                    pad + px(CONTROL_HEIGHT / 2.0),
                    px(CHEVRON_SIZE),
                    if disc_hov { MAIN_TEXT } else { SECONDARY_TEXT },
                );
            }
            // Quiet Auto key toggle in Inspector header (84x32, no red REC)
            let [akx, aky, akw, akh] = place.auto_key;
            let ak_hov = view
                .pointer
                .is_some_and(|(mx, my)| contains_rect(place.auto_key, mx, my));
            let ak_pressed = ak_hov && view.controls.pressed.is_some();
            let ak_fill = if ak_pressed {
                Some(PRESSED_FILL)
            } else if view.auto_key {
                Some(ACTIVE_DARK_FILL)
            } else if ak_hov {
                Some(HOVER_FILL)
            } else {
                None
            };
            if let Some(fill) = ak_fill {
                rounded(
                    &mut canvas,
                    akx - x,
                    aky - y,
                    akw,
                    akh,
                    px(BUTTON_RADIUS),
                    fill,
                );
            }
            let ak_ink = if view.auto_key {
                ACTIVE_ORANGE
            } else if ak_hov {
                MAIN_TEXT
            } else {
                SECONDARY_TEXT
            };
            paint_auto_key_icon(
                &mut canvas,
                akx - x + px(14.0),
                aky - y + akh / 2,
                scale,
                ak_ink,
            );
            font.draw(
                &mut canvas,
                akx - x + px(28.0),
                aky - y + px((CONTROL_HEIGHT - 14.0) / 2.0),
                "Auto key",
                HELP_LABEL * scale,
                ak_ink,
            );
            if !place.compact {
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
            if let Some(([px_at, py_at, pz_at], [pitch, roll, yaw])) = view.chosen_pose {
                let values_y = place.modes[0][1] - y + place.modes[0][3] + px(10.0);
                let label_size = HELP_LABEL * scale;
                let value_size = TIME_LABEL * scale;
                let pos_text = format!("{px_at:.2}, {py_at:.2}, {pz_at:.2}");
                if place.three_axes {
                    font.draw(&mut canvas, pad, values_y, "At", label_size, SECONDARY_TEXT);
                    let pos_text = fit_label(
                        font,
                        &pos_text,
                        value_size,
                        (width - 2 * pad).max(24) as usize,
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
                    let rot_y = values_y + px(34.0);
                    font.draw(&mut canvas, pad, rot_y, "Rot", label_size, SECONDARY_TEXT);
                    let col = (width - 2 * pad) / 3;
                    for (axis_i, (axis_lbl, deg)) in
                        [("X", pitch), ("Y", roll), ("Z", yaw)].into_iter().enumerate()
                    {
                        let cx = pad + axis_i as i32 * col;
                        font.draw(
                            &mut canvas,
                            cx,
                            rot_y + px(14.0),
                            axis_lbl,
                            value_size,
                            GIZMO_AXIS_COLOUR[axis_i],
                        );
                        let end = cx + font.measure(axis_lbl, value_size).0 as i32;
                        tabular(
                            font,
                            &mut canvas,
                            end + px(3.0),
                            rot_y + px(14.0),
                            &format!("{deg:.0}°"),
                            value_size,
                            MAIN_TEXT,
                        );
                    }
                } else {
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
            }
            for (act_i, (rect, label)) in place
                .actions
                .into_iter()
                .zip(["Drop", "Copy", "Hide", "Del"])
                .enumerate()
            {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let hovered = view
                    .pointer
                    .is_some_and(|(px, py)| contains_rect(rect, px, py));
                let pressed = hovered && view.controls.pressed.is_some();
                if pressed || hovered {
                    rounded(
                        &mut canvas,
                        left,
                        top,
                        w,
                        h,
                        px(BUTTON_RADIUS),
                        if pressed { PRESSED_FILL } else { HOVER_FILL },
                    );
                }
                let size = TIME_LABEL * scale;
                let text_x = left + (w - font.measure(label, size).0 as i32) / 2;
                let ink = if act_i == 3 && hovered {
                    ERROR
                } else {
                    MAIN_TEXT
                };
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    label,
                    size,
                    ink,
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
            }
            panels.push(
                self.inspector
                    .finish(14, (x as u32, y as u32), canvas, radius, 255)?,
            );
        } else if let Some((place, key)) = view.key_inspector.zip(view.selected_key) {
            let [x, y, width, height] = place.bounds;
            let pad = px(INSPECTOR_PADDING);
            let edge = px(PANEL_EDGE_WIDTH).max(1);
            let radius = px(PANEL_RADIUS);
            let mut canvas = panel(width, height, radius, edge, OVERLAY_PANEL)?;
            let title = format!("Key {:02}", key.index + 1);
            font.draw(&mut canvas, pad, pad, &title, MAIN_LABEL * scale, MAIN_TEXT);
            let frame_lbl = format!("F {:05}", key.frame);
            let fw = font.measure(&frame_lbl, HELP_LABEL * scale).0 as i32;
            font.draw(
                &mut canvas,
                width - pad - fw,
                pad + px(2.0),
                &frame_lbl,
                HELP_LABEL * scale,
                SECONDARY_TEXT,
            );
            for (rect, part, label) in [
                (place.parts[0], KeyPart::Pos, "Pos"),
                (place.parts[1], KeyPart::Target, "Target"),
            ] {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let selected = view.key_part == part;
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
            let values_y = place.lens[1] - y;
            let label_size = HELP_LABEL * scale;
            let value_size = TIME_LABEL * scale;
            let lens_hovered = view
                .pointer
                .is_some_and(|(px, py)| contains_rect(place.lens, px, py));
            if lens_hovered {
                rounded(
                    &mut canvas,
                    place.lens[0] - x - px(3.0),
                    values_y - px(2.0),
                    place.lens[2] + px(6.0),
                    place.lens[3] + px(2.0),
                    px(BUTTON_RADIUS),
                    HOVER_FILL,
                );
            }
            font.draw(&mut canvas, pad, values_y, "Lens", label_size, SECONDARY_TEXT);
            let aspect = view
                .camera_path
                .map_or(16.0 / 9.0, |(p, _, _)| p.aspect);
            let mm = focal_mm(key.vfov, aspect);
            tabular(
                font,
                &mut canvas,
                pad,
                values_y + px(14.0),
                &format!("{mm:.0} mm"),
                value_size,
                if lens_hovered { ACTIVE_ORANGE } else { MAIN_TEXT },
            );
            let right_col = pad + px(72.0);
            let (coord_lbl, [cx, cy, cz]) = match view.key_part {
                KeyPart::Pos => ("Pos", key.pos),
                KeyPart::Target => ("Target", key.target),
            };
            font.draw(
                &mut canvas,
                right_col,
                values_y,
                coord_lbl,
                label_size,
                SECONDARY_TEXT,
            );
            let coord_text = fit_label(
                font,
                &format!("{cx:.1}, {cy:.1}, {cz:.1}"),
                value_size,
                (width - pad - right_col).max(24) as usize,
            );
            tabular(
                font,
                &mut canvas,
                right_col,
                values_y + px(14.0),
                &coord_text,
                value_size,
                MAIN_TEXT,
            );
            let spline_shot = view.camera_path.is_some_and(|(p, _, _)| p.spline);
            let curve_label = if !spline_shot {
                "Line"
            } else if key.corner {
                "Corner"
            } else {
                "Smooth"
            };
            let speed_label = match key.ease {
                rendom_scene::Ease::Line | rendom_scene::Ease::Spline => "Even",
                rendom_scene::Ease::Smooth => "Ease",
                rendom_scene::Ease::In => "Ease in",
                rendom_scene::Ease::Out => "Ease out",
                rendom_scene::Ease::Hold => "Hold",
            };
            for (rect, label, highlighted) in [
                (place.curve, curve_label, spline_shot && key.corner),
                (
                    place.speed,
                    speed_label,
                    !matches!(
                        key.ease,
                        rendom_scene::Ease::Line | rendom_scene::Ease::Spline
                    ),
                ),
            ] {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let hovered = view
                    .pointer
                    .is_some_and(|(px, py)| contains_rect(rect, px, py));
                let pressed = hovered && view.controls.pressed.is_some();
                let fill = if pressed {
                    Some(PRESSED_FILL)
                } else if highlighted {
                    Some(ACTIVE_DARK_FILL)
                } else if hovered {
                    Some(HOVER_FILL)
                } else {
                    None
                };
                if let Some(colour) = fill {
                    rounded(&mut canvas, left, top, w, h, px(BUTTON_RADIUS), colour);
                }
                let text_x = left + (w - font.measure(label, value_size).0 as i32) / 2;
                let ink = if highlighted {
                    ACTIVE_ORANGE
                } else {
                    MAIN_TEXT
                };
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    label,
                    value_size,
                    ink,
                );
            }
            if view.dirty {
                let top = place.save[1] - y + px((CONTROL_HEIGHT - 14.0) / 2.0);
                font.draw(&mut canvas, pad, top, "Not saved", label_size, SECONDARY_TEXT);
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
                let ink = if filled {
                    ACTIVE_TEXT
                } else if enabled {
                    MAIN_TEXT
                } else {
                    DISABLED_TEXT
                };
                let text_x = left + (w - font.measure(label, value_size).0 as i32) / 2;
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    label,
                    value_size,
                    ink,
                );
            }
            panels.push(
                self.inspector
                    .finish(14, (x as u32, y as u32), canvas, radius, 255)?,
            );
        }
        if let Some(bar) = view.dirty_bar {
            let [x, y, width, height] = bar.bounds;
            let pad = px(INSPECTOR_PADDING);
            let edge = px(PANEL_EDGE_WIDTH).max(1);
            let radius = px(PANEL_RADIUS);
            let mut canvas = panel(width, height, radius, edge, OVERLAY_PANEL)?;
            let label_size = TIME_LABEL * scale;
            font.draw(
                &mut canvas,
                pad,
                pad + px((CONTROL_HEIGHT - 16.0) / 2.0),
                "Not saved",
                label_size,
                SECONDARY_TEXT,
            );
            for (index, (rect, label, enabled)) in
                [(bar.undo, "Undo", bar.can_undo), (bar.save, "Save", true)]
                    .into_iter()
                    .enumerate()
            {
                let [left, top, w, h] = rect;
                let [left, top] = [left - x, top - y];
                let hovered = enabled
                    && view
                        .pointer
                        .is_some_and(|(px, py)| contains_rect(rect, px, py));
                let filled = index == 1;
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
                let ink = if filled {
                    ACTIVE_TEXT
                } else if enabled {
                    MAIN_TEXT
                } else {
                    DISABLED_TEXT
                };
                let text_x = left + (w - font.measure(label, label_size).0 as i32) / 2;
                font.draw(
                    &mut canvas,
                    text_x,
                    top + px((CONTROL_HEIGHT - 16.0) / 2.0),
                    label,
                    label_size,
                    ink,
                );
            }
            panels.push(
                self.dirty_bar
                    .finish(18, (x as u32, y as u32), canvas, radius, 255)?,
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
            let (right_controls, sep_x, time_box, _) = layout.right_controls_layout();
            if let Some((time_x, _)) = time_box {
                let y = px((ROW_HEIGHT - 16.0) / 2.0);
                let number_size = TIME_LABEL * scale;
                let frame_text = format!("F {:05}", view.frame);
                if layout.stage == 0 {
                    let time = format!("{:.3} s", f64::from(view.frame) / view.span.fps);
                    let end = tabular(font, &mut canvas, time_x, y, &time, number_size, MAIN_TEXT);
                    tabular(
                        font,
                        &mut canvas,
                        end + px(BADGE_GAP),
                        y,
                        &frame_text,
                        number_size,
                        SECONDARY_TEXT,
                    );
                } else {
                    tabular(font, &mut canvas, time_x, y, &frame_text, number_size, MAIN_TEXT);
                }
            }
            if let Some(separator) = sep_x {
                canvas.fill_rect(
                    separator,
                    px((ROW_HEIGHT - TIME_SEPARATOR_HEIGHT) / 2.0),
                    px(TIME_SEPARATOR_WIDTH).max(1),
                    px(TIME_SEPARATOR_HEIGHT),
                    PANEL_EDGE,
                );
            }
            for ((x, width), action) in right_controls.into_iter().flatten() {
                let open = match action {
                    Choice::Menu(menu) => view.controls.menu == Some(menu),
                    Choice::MoreToggle => matches!(view.controls.menu, Some(Menu::More(_))),
                    _ => false,
                };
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
                match action {
                    Choice::Menu(Menu::Quality) => {
                        let text = quality_label(view.controls.selected);
                        font.draw(
                            &mut canvas,
                            x + px(MENU_ITEM_PAD),
                            px((ROW_HEIGHT - 18.0) / 2.0),
                            text,
                            MAIN_LABEL * scale,
                            MAIN_TEXT,
                        );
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
                    Choice::Menu(Menu::Resolution) => {
                        let text = resolution_label(view.controls.resolution);
                        font.draw(
                            &mut canvas,
                            x + px(MENU_ITEM_PAD),
                            px((ROW_HEIGHT - 18.0) / 2.0),
                            &text,
                            MAIN_LABEL * scale,
                            MAIN_TEXT,
                        );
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
                    Choice::Pixels => {
                        let text = "1:1";
                        let colour = if selected { ACTIVE_ORANGE } else { MAIN_TEXT };
                        let text_x = x + (width - font.measure(text, MAIN_LABEL * scale).0 as i32) / 2;
                        font.draw(
                            &mut canvas,
                            text_x,
                            px((ROW_HEIGHT - 18.0) / 2.0),
                            text,
                            MAIN_LABEL * scale,
                            colour,
                        );
                    }
                    Choice::MoreToggle => {
                        paint_ellipsis(&mut canvas, x + width / 2, layout.height / 2, scale, MAIN_TEXT);
                    }
                    Choice::Fullscreen => {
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
                    _ => (),
                }
            }
            panels.push(
                self.row
                    .finish(0, (0, layout.top as u32), canvas, 0, view.opacity)?,
            );
            if let Some((track, data, selected, box_sel, stretch_st, snap_x, track_pressed, time)) =
                view.key_track
            {
                let [tx, ty, tw, th] = track.bounds;
                if tw > 0 && th > 0 {
                    let mut tcanvas = Canvas::new(tw as u32, th as u32, OVERLAY_PANEL)?
                        .with_background_alpha(OVERLAY_ALPHA);
                    track.paint(
                        &mut tcanvas,
                        font,
                        layout,
                        view.range,
                        view.cursor_frame,
                        &view.span.strikes,
                        data,
                        selected,
                        view.auto_key,
                        view.pointer,
                        track_pressed,
                        box_sel,
                        stretch_st,
                        snap_x,
                        time,
                    );
                    panels.push(self.key_track.finish(
                        16,
                        (tx.max(0) as u32, ty.max(0) as u32),
                        tcanvas,
                        0,
                        view.opacity,
                    )?);
                }
            }
        }

        let track_h = if view.opacity != 0 && view.key_track.is_some() {
            px(TRACK_HEIGHT)
        } else {
            0
        };
        let ui_bottom = layout.top - track_h;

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
            let note_bottom = match view.dirty_bar {
                Some(bar) if px(BADGE_INSET) + width + px(8.0) > bar.bounds[0] => bar.bounds[1],
                _ => ui_bottom,
            };
            let at = (
                px(BADGE_INSET) as u32,
                (note_bottom - height - px(NOTE_GAP)).max(0) as u32,
            );
            panels.push(
                self.note
                    .finish(1, at, canvas, px(BUTTON_RADIUS), view.opacity)?,
            );
        }

        if let Some((bar, text)) = view.superseded_bar {
            let [bx, by, width, height] = bar.bounds;
            let radius = px(BUTTON_RADIUS);
            let mut canvas = Canvas::new(width as u32, height as u32, OVERLAY_PANEL)?
                .with_background_alpha(OVERLAY_ALPHA);
            let dot = px(6.0);
            rounded(
                &mut canvas,
                px(BADGE_PAD),
                (height - dot) / 2,
                dot,
                dot,
                dot / 2,
                ACTIVE_ORANGE,
            );
            let text_left = px(BADGE_PAD + BADGE_GAP + 6.0);
            let reclaim_local_x = bar.reclaim[0] - bx;
            let label_size = TIME_LABEL * scale;
            let max_text = (reclaim_local_x - text_left - px(BADGE_GAP)).max(px(40.0));
            let fitted = fit_text(font, text, label_size, max_text);
            font.draw(
                &mut canvas,
                text_left,
                px((BADGE_HEIGHT - 16.0) / 2.0),
                &fitted,
                label_size,
                MAIN_TEXT,
            );
            let hover_pt = view.pointer;
            let draw_btn = |canvas: &mut Canvas, rect: [i32; 4], caption: &str, primary: bool| {
                let rx = rect[0] - bx;
                let ry = rect[1] - by;
                let hovered = hover_pt.is_some_and(|(px_, py_)| contains_rect(rect, px_, py_));
                let fill = if hovered { HOVER_FILL } else { MENU };
                rounded(canvas, rx, ry, rect[2], rect[3], radius, fill);
                let tw = font.measure(caption, label_size).0 as i32;
                let tx = rx + (rect[2] - tw) / 2;
                let ty = ry + (rect[3] - px(15.0)) / 2;
                font.draw(
                    canvas,
                    tx,
                    ty,
                    caption,
                    label_size,
                    if primary { MAIN_TEXT } else { SECONDARY_TEXT },
                );
            };
            draw_btn(&mut canvas, bar.reclaim, "Mine again", true);
            draw_btn(&mut canvas, bar.dismiss, "×", false);
            // Persistent opacity 255 independent of fullscreen transport fade until answered.
            panels.push(
                self.superseded_bar
                    .finish(18, (bx as u32, by as u32), canvas, radius, 255)?,
            );
        }

        self.jobs.paint(
            &mut panels,
            font,
            size,
            scale,
            view.work_bar,
            view.jobs_popover,
            view.jobs_focused,
            view.pointer,
            view.jobs_pressed,
        )?;

        if view.opacity != 0 && layout.top_group_fits() {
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

            // Top-right Path toggle button (reserved 74x34 slot).
            let path_w = px(PATH_SLOT_WIDTH);
            let mut pcanvas = panel(
                path_w,
                top_height,
                px(PANEL_RADIUS),
                px(PANEL_EDGE_WIDTH),
                OVERLAY_PANEL,
            )?;
            let path_active = view.path_visible;
            if let Some(color) = state_fill(&view, Some(Choice::Path), path_active) {
                rounded(
                    &mut pcanvas,
                    px(1.0),
                    px(1.0),
                    path_w - px(2.0),
                    top_height - px(2.0),
                    px(PANEL_RADIUS - 1.0),
                    color,
                );
            }
            let path_ink = if path_active {
                ACTIVE_ORANGE
            } else if view.controls.hovered == Some(Choice::Path) {
                MAIN_TEXT
            } else {
                SECONDARY_TEXT
            };
            paint_path_icon(
                &mut pcanvas,
                px(TOP_CONTROL_PAD + 7.0),
                top_height / 2,
                scale,
                path_ink,
            );
            font.draw(
                &mut pcanvas,
                px(TOP_CONTROL_PAD + 19.0),
                px((TOP_CONTROL_HEIGHT - 18.0) / 2.0),
                "Path",
                MAIN_LABEL * scale,
                path_ink,
            );
            let path_at = (
                (x + px(VIEW_WIDTH + CAMERA_SEGMENTS_WIDTH + 2.0 * TOP_CONTROL_GAP)).max(0) as u32,
                y as u32,
            );
            panels.push(self.path_button.finish(
                15,
                path_at,
                pcanvas,
                px(PANEL_RADIUS),
                view.opacity,
            )?);
        }
        if let Some((volume, muted, speed)) = view.monitor
            && view.opacity != 0
        {
            let mut canvas = Canvas::new(px(248.) as u32, px(32.) as u32, OVERLAY_PANEL)?
                .with_background_alpha(OVERLAY_ALPHA);
            font.draw(
                &mut canvas,
                px(8.),
                px(7.),
                if muted { "Muted" } else { "Volume" },
                TIME_LABEL * scale,
                MAIN_TEXT,
            );
            canvas.fill_rect(px(68.), px(14.), px(120.), px(4.), TIME_RANGE_EDGES);
            let width = px(120. * volume);
            canvas.fill_rect(
                px(68.),
                px(14.),
                width,
                px(4.),
                if muted { TIME_RANGE_EDGES } else { MAIN_TEXT },
            );
            canvas.fill_rect(px(66.) + width, px(9.), px(4.), px(14.), MAIN_TEXT);
            font.draw(
                &mut canvas,
                px(196.),
                px(7.),
                &format!("{speed}×"),
                TIME_LABEL * scale,
                MAIN_TEXT,
            );
            panels.push(self.monitor.finish(
                PANEL_SOUND_MONITOR,
                (px(12.) as u32, px(62.) as u32),
                canvas,
                px(BUTTON_RADIUS),
                view.opacity,
            )?);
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
            let y = (ui_bottom - height - px(PREVIEW_GAP)).max(0);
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
            let rect = layout.popup_rect(menu, view.controls.fluid);
            let (x, top, width, height) = (rect.x, rect.y, rect.width, rect.height);
            let pad = px(MENU_INSET);
            let item_pad = px(MENU_ITEM_PAD);
            let item_h = px(MENU_ITEM_HEIGHT);
            let scroll = view.controls.menu_scroll.clamp(0, rect.max_scroll);
            let inner_w = (width - 2 * pad).max(1);
            let inner_h = (height - 2 * pad).max(1);
            let content_h = rect.content_height.max(inner_h);
            let mut inner = Canvas::new(inner_w as u32, content_h as u32, MENU)?;
            let header = rect.header;
            match menu {
                Menu::Quality => {
                    font.draw(
                        &mut inner,
                        item_pad,
                        px(7.0),
                        "Quality",
                        HELP_LABEL * scale,
                        SECONDARY_TEXT,
                    );
                }
                Menu::More(MorePage::Quality | MorePage::Resolution) => {
                    let back_action = Choice::Menu(Menu::More(MorePage::Root));
                    if let Some(color) = state_fill(&view, Some(back_action), false) {
                        rounded(&mut inner, 0, 0, inner_w, item_h, px(BUTTON_RADIUS), color);
                    }
                    let title = if menu == Menu::More(MorePage::Quality) {
                        "‹  Quality"
                    } else {
                        "‹  Resolution"
                    };
                    font.draw(
                        &mut inner,
                        item_pad,
                        px((MENU_ITEM_HEIGHT - 18.0) / 2.0),
                        title,
                        MAIN_LABEL * scale,
                        SECONDARY_TEXT,
                    );
                    inner.draw_hline(item_pad, inner_w - item_pad, item_h - 1, PANEL_EDGE);
                }
                _ => (),
            }
            let mut row = |index: usize,
                           label: &str,
                           right_text: Option<&str>,
                           action: Choice,
                           selected: bool,
                           enabled: bool| {
                let y = header + item_h * index as i32;
                if enabled && let Some(color) = state_fill(&view, Some(action), false) {
                    rounded(&mut inner, 0, y, inner_w, item_h, px(BUTTON_RADIUS), color);
                }
                let color = if selected {
                    ACTIVE_ORANGE
                } else if enabled {
                    MAIN_TEXT
                } else {
                    DISABLED_TEXT
                };
                let right_w = right_text.map_or(0, |text| {
                    font.measure(text, TIME_LABEL * scale).0 as i32 + px(8.0)
                });
                let max_label_w = (inner_w - 2 * item_pad - right_w - if selected { px(12.0) } else { 0 }).max(16);
                let label = fit_text(font, label, MAIN_LABEL * scale, max_label_w);
                font.draw(
                    &mut inner,
                    item_pad,
                    y + px((MENU_ITEM_HEIGHT - 18.0) / 2.0),
                    &label,
                    MAIN_LABEL * scale,
                    color,
                );
                if let Some(right_text) = right_text {
                    let rw = font.measure(right_text, TIME_LABEL * scale).0 as i32;
                    font.draw(
                        &mut inner,
                        inner_w - item_pad - rw,
                        y + px((MENU_ITEM_HEIGHT - 16.0) / 2.0),
                        right_text,
                        TIME_LABEL * scale,
                        SECONDARY_TEXT,
                    );
                } else if selected {
                    let d = px(4.0);
                    rounded(
                        &mut inner,
                        inner_w - item_pad - d,
                        y + (item_h - d) / 2,
                        d,
                        d,
                        d / 2,
                        ACTIVE_ORANGE,
                    );
                }
            };
            match menu {
                Menu::Quality | Menu::More(MorePage::Quality) => {
                    for (i, name) in QUALITIES.into_iter().enumerate() {
                        row(
                            i,
                            quality_label(name),
                            None,
                            Choice::Quality(name),
                            name == view.controls.selected,
                            !view.controls.fluid || name != Quality::FAST,
                        );
                    }
                    if view.controls.fluid {
                        let y = header + item_h * QUALITIES.len() as i32;
                        let left = item_pad;
                        inner.draw_hline(left, inner_w - left, y + px(6.0), PANEL_EDGE);
                        let (reason, detail) = super::FAST_NEEDS_MODELS
                            .split_once(": ")
                            .expect("Fast reason");
                        font.draw(
                            &mut inner,
                            left,
                            y + px(11.0),
                            &format!("{reason}:"),
                            HELP_LABEL * scale,
                            SECONDARY_TEXT,
                        );
                        font.draw(
                            &mut inner,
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
                            None,
                            Choice::View(mode),
                            mode == view.controls.view,
                            available,
                        );
                    }
                }
                Menu::Resolution | Menu::More(MorePage::Resolution) => {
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
                            None,
                            Choice::Resolution(size),
                            size == view.controls.resolution,
                            enabled,
                        );
                    }
                }
                Menu::More(MorePage::Root) => {
                    for (i, item) in layout.more_root_items().into_iter().enumerate() {
                        match item {
                            MoreItem::Quality => {
                                let value = format!("{} ›", quality_label(view.controls.selected));
                                row(
                                    i,
                                    "Quality",
                                    Some(&value),
                                    Choice::Menu(Menu::More(MorePage::Quality)),
                                    false,
                                    true,
                                );
                            }
                            MoreItem::Resolution => {
                                let value =
                                    format!("{} ›", resolution_label(view.controls.resolution));
                                row(
                                    i,
                                    "Resolution",
                                    Some(&value),
                                    Choice::Menu(Menu::More(MorePage::Resolution)),
                                    false,
                                    true,
                                );
                            }
                            MoreItem::Pixels => {
                                row(
                                    i,
                                    "1:1 pixels",
                                    None,
                                    Choice::Pixels,
                                    view.controls.pixels,
                                    true,
                                );
                            }
                            MoreItem::Transport(button) => {
                                let label = match button {
                                    Transport::Start => "Jump to start",
                                    Transport::Back => "Previous frame",
                                    Transport::Forward => "Next frame",
                                    Transport::End => "Jump to end",
                                    Transport::Play => "Play / Pause",
                                };
                                row(i, label, None, Choice::Transport(button), false, true);
                            }
                        }
                    }
                }
                Menu::KeyMore => {
                    for (i, &(act, label)) in KEY_MENU_ACTIONS.iter().enumerate() {
                        row(i, label, None, Choice::KeyMenu(act), false, true);
                    }
                }
            }
            let mut canvas = panel(width, height, px(PANEL_RADIUS), px(PANEL_EDGE_WIDTH), MENU)?;
            let (inner_rgb, _) = inner.into_pixels();
            let stride = inner_w as usize * 3;
            for dy in 0..inner_h {
                let sy = (dy + scroll) as usize;
                if sy < content_h as usize {
                    let row_start = sy * stride;
                    for dx in 0..inner_w {
                        let o = row_start + dx as usize * 3;
                        canvas.set_pixel(
                            pad + dx,
                            pad + dy,
                            [inner_rgb[o], inner_rgb[o + 1], inner_rgb[o + 2]],
                        );
                    }
                }
            }
            if rect.max_scroll > 0 {
                let track_h = inner_h;
                let thumb_h = ((inner_h * inner_h) / content_h).max(px(16.0)).min(track_h);
                let thumb_y = pad + ((track_h - thumb_h) * scroll) / rect.max_scroll.max(1);
                let thumb_w = px(3.0).max(2);
                rounded(
                    &mut canvas,
                    width - px(4.0) - thumb_w,
                    thumb_y,
                    thumb_w,
                    thumb_h,
                    thumb_w / 2,
                    TIME_RANGE_EDGES,
                );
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

pub(super) fn fit_text(font: &Typeface, text: &str, size: f32, width: i32) -> String {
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

pub(super) fn panel(width: i32, height: i32, radius: i32, edge: i32, fill: [u8; 3]) -> Result<Canvas, Error> {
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
    pub(super) fn finish(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responsive_row_keeps_ruler_at_least_one_third_across_all_widths() {
        let metrics = RowMetrics::base();
        for scale in [1.0_f32, 1.5_f32] {
            for logical_w in 200..=1650 {
                let phys_w = (logical_w as f32 * scale).round() as usize;
                let phys_h = (600.0 * scale).round() as usize;
                let layout = Layout::resolve((phys_w, phys_h), scale, metrics, None)
                    .unwrap_or_else(|| panic!("missing layout at logical {logical_w} scale {scale}"));
                let c = phys_w as f32 / scale;
                let min_ruler = (c / 3.0).ceil();
                let actual = layout.ruler_logical_width();
                assert!(
                    actual + 1.0 >= min_ruler,
                    "ruler {actual:.1} < min {min_ruler:.1} at logical {logical_w} (scale {scale}, stage {})",
                    layout.stage
                );
            }
        }
    }

    #[test]
    fn responsive_row_matches_agreed_stage_boundaries() {
        let metrics = RowMetrics::base();
        let stage_at = |w: usize| Layout::resolve((w, 600), 1.0, metrics, None).unwrap().stage;
        assert_eq!(stage_at(1280), 0);
        assert_eq!(stage_at(1120), 0);
        assert_eq!(stage_at(920), 0);
        assert_eq!(stage_at(919), 1);
        assert_eq!(stage_at(812), 1);
        assert_eq!(stage_at(811), 2);
        assert_eq!(stage_at(806), 2);
        assert_eq!(stage_at(805), 3);
        assert_eq!(stage_at(662), 3);
        assert_eq!(stage_at(661), 4);
        assert_eq!(stage_at(542), 4);
        assert_eq!(stage_at(541), 5);
        assert_eq!(stage_at(440), 5);
        assert_eq!(stage_at(439), 6);
        assert_eq!(stage_at(338), 6);
        assert_eq!(stage_at(337), 7);
        assert_eq!(stage_at(240), 7);
        assert_eq!(stage_at(239), 7);
        assert_eq!(stage_at(200), 7);
        // 1120 physical at 144 DPI (scale 1.5) is ~747 logical -> stage 3 (resolution in More)
        let hidpi = Layout::resolve((1120, 640), 1.5, metrics, None).unwrap();
        assert_eq!(hidpi.stage, 3);
        assert!(hidpi.ruler_logical_width() >= (1120.0_f32 / 1.5 / 3.0).ceil() - 1.0);
    }

    #[test]
    fn responsive_row_hysteresis_requires_16px_on_expand_and_none_on_shrink() {
        let metrics = RowMetrics::base();
        // Start at stage 1 (900px)
        let mut stage = Some(Layout::resolve((900, 600), 1.0, metrics, None).unwrap().stage);
        assert_eq!(stage, Some(1));
        // Expanding to 920px gives exact C/3 (0px extra) -> must stay at stage 1
        let at_920 = Layout::resolve((920, 600), 1.0, metrics, stage).unwrap();
        assert_eq!(at_920.stage, 1);
        // Expanding to 943px gives 943 - 613 = 330, min = 315 (only +15px extra) -> still stage 1
        let at_943 = Layout::resolve((943, 600), 1.0, metrics, stage).unwrap();
        assert_eq!(at_943.stage, 1);
        // Expanding to 944px gives 944 - 613 = 331, min = 315 (+16px extra) -> restores stage 0!
        let at_944 = Layout::resolve((944, 600), 1.0, metrics, stage).unwrap();
        assert_eq!(at_944.stage, 0);
        stage = Some(at_944.stage);
        // Shrinking to 919px must collapse immediately to stage 1 (no hysteresis on shrink)
        let at_919 = Layout::resolve((919, 600), 1.0, metrics, stage).unwrap();
        assert_eq!(at_919.stage, 1);
    }

    #[test]
    fn responsive_row_long_labels_collapse_earlier_and_menu_reconciles_safely() {
        let wide_labels = RowMetrics {
            time_full: 170.0,
            frame_only: 82.0,
            quality: 96.0,
            resolution: 112.0,
        };
        let layout = Layout::resolve((920, 600), 1.0, wide_labels, None).unwrap();
        assert!(layout.stage > 0, "longer labels must collapse earlier than 920");
        assert!(layout.ruler_logical_width() + 1.0 >= (920.0_f32 / 3.0).ceil());

        // Reconciling menus across stage transitions preserves open Quality/Resolution popups.
        let stage4 = Layout::resolve((600, 600), 1.0, RowMetrics::base(), None).unwrap();
        assert_eq!(stage4.stage, 4);
        assert_eq!(
            stage4.reconcile_menu(Some(Menu::Quality)),
            Some(Menu::More(MorePage::Quality))
        );
        assert_eq!(
            stage4.reconcile_menu(Some(Menu::Resolution)),
            Some(Menu::More(MorePage::Resolution))
        );
        let stage0 = Layout::resolve((1000, 600), 1.0, RowMetrics::base(), None).unwrap();
        assert_eq!(
            stage0.reconcile_menu(Some(Menu::More(MorePage::Quality))),
            Some(Menu::Quality)
        );
        assert_eq!(stage0.reconcile_menu(Some(Menu::More(MorePage::Root))), None);

        // Short client height clamps popup and enables scrolling.
        let short = Layout::resolve((400, 150), 1.0, RowMetrics::base(), None).unwrap();
        let rect = short.popup_rect(Menu::More(MorePage::Root), false);
        assert!(rect.y >= 0 && rect.y + rect.height <= short.top);
        assert!(rect.max_scroll > 0);
    }
}
