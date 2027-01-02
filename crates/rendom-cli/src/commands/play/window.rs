use super::camera::{self, Motion};
use super::control::ObjectEditRequest;
use super::gizmo::{Drag as GizmoDrag, Event as GizmoEvent, Gizmo, Handle, Mode};
use super::jobs_ui::{JobsPopover, JobsUiAction, WorkBar};
use super::path::{CameraPath, KeyPart, ObjectPath, focal_mm, vfov_from_mm};
use super::range::Range;
use super::timeline::{
    Choice, DirtyBar, Inspector, InspectorAction, KeyInspector, KeyInspectorAction, KeyMenuAction,
    Layout, Menu, MorePage, RowMetrics, SupersededAction, SupersededBar, Transport,
};
use super::track::{BoxSelect, KeyTrack, KeyTrackData, StretchState, TrackHit, TrackTarget};
use super::{PlayClock, ShotSpan};
use minifb::{CursorStyle, Key, KeyRepeat, MouseButton, MouseMode, Window};
use rendom_core::{FilmTime, TICKS_PER_SECOND};
use rendom_gpu::Viewport;
use std::time::{Duration, Instant};

pub(super) const HELP: &str =
    "Space play/pause · ←/→ step · Wheel zoom · C camera · F focus · F11 fullscreen";

pub(super) struct Input {
    mouse: Option<(f32, f32)>,
    last_move: Instant,
    mouse_down: bool,
    volume_drag: bool,
    dragging: bool,
    ruler: Option<Range>,
    navigation: Option<Navigation>,
    last_navigation_click: Option<(f32, Instant)>,
    last_ruler_tick: Instant,
    loop_edge: Option<bool>,
    hidden: bool,
    pixels: bool,
    pan: (i32, i32),
    panning: bool,
    looking: bool,
    orbiting: bool,
    gizmo_drag: Option<GizmoDrag>,
    gizmo_mode: Mode,
    path_visible: bool,
    key_part: KeyPart,
    hovered_path_key: Option<usize>,
    auto_key: bool,
    inspector_expanded: bool,
    track_focus: bool,
    selected_track_keys: Vec<usize>,
    selected_object_key: Option<usize>,
    hovered_object_key: Option<usize>,
    track_box: Option<BoxSelect>,
    track_key_drag: Option<TrackKeyDrag>,
    track_stretch: Option<StretchState>,
    track_snap_x: Option<i32>,
    track_drag_status: Option<String>,
    last_track_click: Option<(usize, Instant)>,
    track_pressed: bool,
    lens_drag: Option<LensDrag>,
    repeat_at: Option<Instant>,
    row_stage: Option<u8>,
    last_layout: Option<Layout>,
    pub menu: Option<Menu>,
    pub menu_scroll: i32,
    pub jobs_scroll: i32,
    pub jobs_focused: Option<String>,
    jobs_pressed: bool,
    jobs_frozen_order: Option<Vec<String>>,
    pub help: bool,
    pub details: bool,
    pub hovered: Option<Choice>,
    pub pressed: Option<Choice>,
    display: native::Display,
}

#[derive(Clone, Copy)]
enum Navigate {
    Scroll,
    Navigator(Option<bool>),
}

#[derive(Clone, Copy)]
struct Navigation {
    start: Range,
    fraction: f64,
    action: Navigate,
}

pub(super) enum RulerAction {
    ShowAll,
    Set(Range),
    Zoom { anchor: f64, factor: f64 },
    Scroll(f64),
    Follow(u32),
}

#[derive(Clone, Copy)]
pub(super) enum CameraAction {
    Toggle,
    Film,
    Free,
    Focus([f32; 2]),
    Orbit([f32; 2]),
    Copy,
}

#[derive(Clone, Copy)]
struct LensDrag {
    start_x: f32,
    start_mm: f32,
    aspect: f32,
}

#[derive(Clone)]
struct TrackKeyDrag {
    indices: Vec<usize>,
    anchor_tick: i64,
    delta_ticks: i64,
}

#[derive(Clone, Debug)]
pub(super) enum TrackAction {
    MoveKeys { indices: Vec<usize>, delta_ticks: i64 },
    CopyKeys(Vec<usize>),
    DeleteKeys(Vec<usize>),
    StretchKeys { from: usize, to: usize, factor: f64 },
    ToggleCorner(usize),
    CycleEase(usize),
    JumpToKey(usize),
}

#[derive(Clone, Copy)]
pub(super) enum LensEvent {
    Preview(f64),
    Commit(f64),
}

#[derive(Default)]
pub(super) struct Change {
    pub quit: bool,
    pub seek: bool,
    pub scrubbing: bool,
    pub cancel_clean: bool,
    pub redraw: bool,
    pub selection: Option<Choice>,
    pub camera: Option<CameraAction>,
    pub motion: Motion,
    pub pick: Option<[f32; 2]>,
    pub select_key: Option<Option<usize>>,
    pub edit: Option<super::edit::Action>,
    pub object_edit: Option<ObjectEditRequest>,
    pub superseded: Option<SupersededAction>,
    pub jobs_action: Option<JobsUiAction>,
    pub track_action: Option<TrackAction>,
    pub gizmo: Option<GizmoEvent>,
    pub lens_edit: Option<LensEvent>,
    pub key_toggle_corner: bool,
    pub key_cycle_ease: bool,
    pub owner: bool,
}

impl Input {
    pub fn new(now: Instant) -> Self {
        Self {
            mouse: None,
            last_move: now,
            mouse_down: false,
            volume_drag: false,
            dragging: false,
            ruler: None,
            navigation: None,
            last_navigation_click: None,
            last_ruler_tick: now,
            loop_edge: None,
            hidden: false,
            pixels: false,
            pan: (0, 0),
            panning: false,
            looking: false,
            orbiting: false,
            gizmo_drag: None,
            gizmo_mode: Mode::Move,
            path_visible: false,
            key_part: KeyPart::Pos,
            hovered_path_key: None,
            auto_key: false,
            inspector_expanded: false,
            track_focus: false,
            selected_track_keys: Vec::new(),
            selected_object_key: None,
            hovered_object_key: None,
            track_box: None,
            track_key_drag: None,
            track_stretch: None,
            track_snap_x: None,
            track_drag_status: None,
            last_track_click: None,
            track_pressed: false,
            lens_drag: None,
            repeat_at: None,
            row_stage: None,
            last_layout: None,
            menu: None,
            menu_scroll: 0,
            jobs_scroll: 0,
            jobs_focused: None,
            jobs_pressed: false,
            jobs_frozen_order: None,
            help: false,
            details: false,
            hovered: None,
            pressed: None,
            display: native::Display::default(),
        }
    }

    pub fn opacity(&self, paused: bool, pinned: bool, now: Instant) -> u8 {
        use super::style::look::{FADE_MS, FULLSCREEN_IDLE_MS};
        if self.hidden {
            return 0;
        }
        if !self.fullscreen()
            || paused
            || pinned
            || self.help
            || self.menu.is_some()
            || self.dragging
            || self.navigation.is_some()
            || self.loop_edge.is_some()
            || self.panning
            || self.pressed.is_some()
        {
            return 255;
        }
        let idle = now.saturating_duration_since(self.last_move);
        let fade = idle.saturating_sub(Duration::from_millis(FULLSCREEN_IDLE_MS));
        if !native::animations_enabled() && !fade.is_zero() {
            return 0;
        }
        let remaining = (1.0 - fade.as_secs_f32() * 1000.0 / FADE_MS as f32).clamp(0.0, 1.0);
        (255.0 * remaining.powi(3)).round() as u8
    }

    pub fn visible_range(&self, span: &ShotSpan) -> Range {
        let all = Range::all(span);
        self.ruler.map_or(all, |range| range.bounded(all, 1.0))
    }

    pub fn ruler_action(
        &mut self,
        action: RulerAction,
        span: &ShotSpan,
        layout: Option<Layout>,
    ) -> bool {
        let all = Range::all(span);
        let range = self.visible_range(span);
        let minimum = layout.map_or(1.0, Layout::minimum_range);
        let next = match action {
            RulerAction::ShowAll => all,
            RulerAction::Set(wanted) => wanted.bounded(all, minimum),
            RulerAction::Zoom { anchor, factor } => range.zoom(anchor, factor, all, minimum),
            RulerAction::Scroll(delta) => range.scroll(delta, all, minimum),
            RulerAction::Follow(frame) => range.follow(frame, all),
        };
        self.ruler = (next != all).then_some(next);
        range != next
    }

    pub fn timeline_hover(&self, span: &ShotSpan, layout: Option<Layout>) -> Option<(u32, f32)> {
        let ((x, y), layout) = self.mouse.zip(layout)?;
        if self.hidden
            || self.menu.is_some()
            || self.looking
            || self.orbiting
            || self.panning
            || self.navigation.is_some()
            || !layout.hit(x, y)
        {
            return None;
        }
        let frame = layout.frame_at(x, self.visible_range(span));
        Some((span.playable(frame, true), x))
    }

    pub fn pointer(&self) -> Option<(f32, f32)> {
        self.mouse
    }

    pub fn loop_drag(&self) -> Option<bool> {
        self.loop_edge
    }

    pub fn viewport(&self) -> Viewport {
        if self.pixels {
            Viewport::Pixels { pan: self.pan }
        } else {
            Viewport::Fit
        }
    }

    pub fn pixels(&self) -> bool {
        self.pixels
    }

    pub fn fullscreen(&self) -> bool {
        self.display.is_fullscreen()
    }

    pub fn full(&mut self, window: &Window, enabled: bool) {
        if enabled != self.fullscreen() {
            self.display.toggle(window);
        }
    }

    pub fn set_pixels(&mut self, enabled: bool) {
        if enabled != self.pixels {
            self.pixels = enabled;
            self.pan = (0, 0);
        }
    }

    pub fn gizmo_mode(&self) -> Mode {
        self.gizmo_mode
    }

    pub fn set_gizmo_mode(&mut self, mode: Mode) {
        if self.gizmo_drag.is_none() {
            self.gizmo_mode = mode;
        }
    }

    pub fn path_visible(&self) -> bool {
        self.path_visible
    }

    pub fn set_path_visible(&mut self, visible: bool) {
        self.path_visible = visible;
        if !visible {
            self.hovered_path_key = None;
            self.lens_drag = None;
        }
    }

    pub fn key_part(&self) -> KeyPart {
        self.key_part
    }

    pub fn set_key_part(&mut self, part: KeyPart) {
        self.key_part = part;
    }

    pub fn hovered_path_key(&self) -> Option<usize> {
        self.hovered_path_key
    }

    pub fn auto_key(&self) -> bool {
        self.auto_key
    }

    pub fn set_auto_key(&mut self, on: bool) {
        self.auto_key = on;
    }

    pub fn inspector_expanded(&self) -> bool {
        self.inspector_expanded
    }

    pub fn set_inspector_expanded(&mut self, expanded: bool) {
        self.inspector_expanded = expanded;
    }

    pub fn selected_track_keys(&self) -> &[usize] {
        &self.selected_track_keys
    }

    pub fn set_selected_track_keys(&mut self, keys: Vec<usize>) {
        self.selected_track_keys = keys;
    }

    pub fn selected_object_key(&self) -> Option<usize> {
        self.selected_object_key
    }

    pub fn set_selected_object_key(&mut self, idx: Option<usize>) {
        self.selected_object_key = idx;
    }

    pub fn hovered_object_key(&self) -> Option<usize> {
        self.hovered_object_key
    }

    pub fn track_box(&self) -> Option<BoxSelect> {
        self.track_box
    }

    pub fn track_stretch(&self) -> Option<&StretchState> {
        self.track_stretch.as_ref()
    }

    pub fn track_snap_x(&self) -> Option<i32> {
        self.track_snap_x
    }

    pub fn track_drag_status(&self) -> Option<&str> {
        self.track_drag_status.as_deref()
    }

    pub fn track_pressed(&self) -> bool {
        self.track_pressed
    }

    pub fn track_busy(&self) -> bool {
        self.auto_key
            || self.track_box.is_some()
            || self.track_key_drag.is_some()
            || self.track_stretch.is_some()
            || self.menu == Some(Menu::KeyMore)
    }

    pub fn jobs_pressed(&self) -> bool {
        self.jobs_pressed
    }

    pub fn jobs_frozen_order(&self) -> Option<&[String]> {
        self.jobs_frozen_order.as_deref()
    }

    pub fn layout(&self) -> Option<Layout> {
        self.last_layout
    }

    pub fn resolve_layout(
        &mut self,
        size: (usize, usize),
        scale: f32,
        metrics: RowMetrics,
        fluid: bool,
    ) -> Option<Layout> {
        let layout = Layout::resolve(size, scale, metrics, self.row_stage);
        self.row_stage = layout.map(|l| l.stage);
        self.last_layout = layout;
        if let Some(layout) = layout {
            let next = layout.reconcile_menu(self.menu);
            if next != self.menu {
                self.menu = next;
                self.menu_scroll = 0;
            }
            if let Some(menu) = self.menu {
                let max = layout.popup_rect(menu, fluid).max_scroll;
                self.menu_scroll = self.menu_scroll.clamp(0, max);
            } else {
                self.menu_scroll = 0;
            }
        } else {
            self.menu = None;
            self.menu_scroll = 0;
        }
        layout
    }

    pub fn gizmo_active(&self, gizmo: &Gizmo) -> Option<Handle> {
        self.gizmo_drag
            .as_ref()
            .map(|drag| drag.handle)
            .or_else(|| self.mouse.and_then(|(x, y)| gizmo.hit([x, y])))
    }

    pub fn poll(
        &mut self,
        window: Option<&mut Window>,
        clock: &mut PlayClock,
        span: &ShotSpan,
        aspect: [u32; 2],
        fluid: bool,
        pinned: bool,
        displayed_frame: u32,
        picture_size: [u32; 2],
        gizmo: Option<&Gizmo>,
        inspector: Option<Inspector>,
        camera_path: Option<&CameraPath>,
        object_path: Option<&ObjectPath>,
        key_track: Option<(&KeyTrack, &KeyTrackData)>,
        key_inspector: Option<KeyInspector>,
        dirty_bar: Option<DirtyBar>,
        superseded_bar: Option<SupersededBar>,
        work_bar: Option<WorkBar>,
        jobs_popover: Option<&JobsPopover>,
        selected_key_vfov: Option<f32>,
        row_metrics: RowMetrics,
        time: &FilmTime,
        free: bool,
        now: Instant,
    ) -> Change {
        let Some(window) = window else {
            return Change { quit: super::play_stop_requested(), ..Default::default() };
        };
        let keys = window.get_keys_pressed(KeyRepeat::Yes);
        let once = |key| window.is_key_pressed(key, KeyRepeat::No);
        let mut change = Change {
            quit: !window.is_open() || super::play_stop_requested(),
            cancel_clean: !keys.is_empty(),
            redraw: !keys.is_empty(),
            owner: !keys.is_empty(),
            ..Default::default()
        };
        if change.quit {
            return change;
        }

        let shift = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);
        let ctrl = window.is_key_down(Key::LeftCtrl) || window.is_key_down(Key::RightCtrl);
        let alt = window.is_key_down(Key::LeftAlt) || window.is_key_down(Key::RightAlt);
        if self.gizmo_drag.is_none() {
            if let Some((_, mode)) = [Key::Key1, Key::Key2, Key::Key3]
                .into_iter()
                .zip([Mode::Move, Mode::Rotate, Mode::Scale])
                .find(|(key, _)| once(*key))
            {
                self.set_gizmo_mode(mode);
            }
        }
        if ctrl && once(Key::Z) {
            change.edit = Some(if shift {
                super::edit::Action::Redo
            } else {
                super::edit::Action::Undo
            });
        } else if ctrl && once(Key::S) {
            change.edit = Some(super::edit::Action::Save);
        }
        if once(Key::C) {
            if ctrl && self.track_focus && key_track.is_some() && !self.selected_track_keys.is_empty()
            {
                change.track_action =
                    Some(TrackAction::CopyKeys(self.selected_track_keys.clone()));
            } else {
                change.camera = Some(if ctrl {
                    CameraAction::Copy
                } else {
                    CameraAction::Toggle
                });
            }
        }
        if !ctrl && !alt && once(Key::K) {
            self.auto_key = !self.auto_key;
            change.redraw = true;
        }
        if !ctrl && !alt && once(Key::P) {
            self.set_path_visible(!self.path_visible);
            if !self.path_visible {
                change.select_key = Some(None);
            }
            change.redraw = true;
        }
        if once(Key::Escape) {
            let cancelled_track = self.track_box.take().is_some()
                || self.track_key_drag.take().is_some()
                || self.track_stretch.take().is_some();
            if cancelled_track {
                self.track_snap_x = None;
                self.track_drag_status = None;
                native::capture(window, false);
                change.redraw = true;
            } else if jobs_popover.is_some() {
                self.jobs_focused = None;
                change.jobs_action = Some(JobsUiAction::ClosePopover);
                change.redraw = true;
            } else if self.inspector_expanded {
                self.inspector_expanded = false;
                change.redraw = true;
            } else if self.menu.take().is_none() {
                if self.fullscreen() {
                    self.full(window, false);
                } else if free {
                    change.camera = Some(CameraAction::Film);
                }
            }
            self.help = false;
        }
        if !ctrl && !alt && !shift && once(Key::G) && inspector.is_some() {
            change.object_edit = Some(ObjectEditRequest::Drop);
        } else if ctrl && !alt && once(Key::D) && inspector.is_some() {
            change.object_edit = Some(ObjectEditRequest::Duplicate(None));
        } else if shift && !alt && !ctrl && once(Key::H) && inspector.is_some() {
            change.object_edit = Some(ObjectEditRequest::Hide);
        } else if alt && !ctrl && once(Key::H) {
            change.object_edit = Some(ObjectEditRequest::UnhideAll);
        } else if !ctrl && !alt && (once(Key::Delete) || once(Key::Backspace)) {
            if self.track_focus && key_track.is_some() && !self.selected_track_keys.is_empty() {
                change.track_action =
                    Some(TrackAction::DeleteKeys(self.selected_track_keys.clone()));
            } else if inspector.is_some() {
                change.object_edit = Some(ObjectEditRequest::Delete);
            }
        }
        if !shift && !alt && !ctrl && once(Key::H) {
            self.hidden = !self.hidden;
            self.help = false;
            self.menu = None;
            self.last_move = now;
        }
        if once(Key::Slash) && shift {
            self.help = !self.help;
            self.hidden &= !self.help;
            self.last_move = now;
        }
        if once(Key::T) {
            self.details = !self.details;
        }
        if once(Key::F11) {
            self.full(window, !self.fullscreen());
            self.last_move = now;
        }

        let mut target = None;
        let mut transport = None;
        if once(Key::Space) {
            transport = Some(Transport::Play);
        }
        if once(Key::Home) || once(Key::R) {
            if free {
                change.camera = Some(CameraAction::Film);
            } else {
                transport = Some(Transport::Start);
            }
        }
        if once(Key::End) {
            transport = Some(Transport::End);
        }
        if keys.contains(&Key::Left) {
            transport = Some(Transport::Back);
        }
        if keys.contains(&Key::Right) {
            transport = Some(Transport::Forward);
        }
        if let Some(pop) = jobs_popover
            && !pop.rows.is_empty()
            && (once(Key::Down) || once(Key::Up) || once(Key::Tab))
        {
            let backward = once(Key::Up) || (once(Key::Tab) && shift);
            let next_id = match self
                .jobs_focused
                .as_deref()
                .and_then(|id| pop.rows.iter().position(|r| r.job_id == id))
            {
                Some(idx) => {
                    let len = pop.rows.len();
                    let next = if backward {
                        (idx + len - 1) % len
                    } else {
                        (idx + 1) % len
                    };
                    pop.rows[next].job_id.clone()
                }
                None => {
                    if backward {
                        pop.rows.last().expect("non-empty rows").job_id.clone()
                    } else {
                        pop.rows[0].job_id.clone()
                    }
                }
            };
            if let Some(scroll) = pop.scroll_to_row(&next_id) {
                self.jobs_scroll = scroll;
            }
            self.jobs_focused = Some(next_id);
            change.redraw = true;
        }
        if jobs_popover.is_none() && (keys.contains(&Key::Up) || keys.contains(&Key::Down)) {
            let up = keys.contains(&Key::Up);
            let jump = span.fps.round() as i32 * if up { 1 } else { -1 };
            let frame = clock.step_from(displayed_frame, jump, now);
            target = Some(span.playable(frame, up));
        }
        if once(Key::I) {
            let end = clock.out_point.map(|out| out.max(displayed_frame));
            clock.set_loop(
                (!shift).then_some(displayed_frame),
                if shift { clock.out_point } else { end },
                now,
            );
            change.seek = true;
        }
        if once(Key::O) {
            let start = clock.in_point.map(|start| start.min(displayed_frame));
            clock.set_loop(
                if shift { clock.in_point } else { start },
                (!shift).then_some(displayed_frame),
                now,
            );
            change.seek = true;
        }
        if once(Key::LeftBracket) {
            target = span
                .cuts
                .iter()
                .rev()
                .find(|cut| cut.first < displayed_frame)
                .or_else(|| span.cuts.last())
                .map(|cut| cut.first);
        }
        if once(Key::RightBracket) {
            target = span
                .cuts
                .iter()
                .find(|cut| cut.first > displayed_frame)
                .or_else(|| span.cuts.first())
                .map(|cut| cut.first);
        }
        if (!free && !ctrl && once(Key::S))
            || once(Key::PageUp)
            || once(Key::PageDown)
            || once(Key::Tab)
            || once(Key::P)
        {
            let previous = (once(Key::S) && shift) || once(Key::PageUp) || once(Key::P);
            let hit = if previous {
                span.prev_strike(displayed_frame)
            } else {
                span.next_strike(displayed_frame)
            };
            target = hit.map(|(_, frame)| frame);
        }
        if let Some(idx) = [
            Key::Key1,
            Key::Key2,
            Key::Key3,
            Key::Key4,
            Key::Key5,
            Key::Key6,
            Key::Key7,
            Key::Key8,
            Key::Key9,
        ]
        .into_iter()
        .enumerate()
        .position(|(index, key)| (gizmo.is_none() || index >= 3) && once(key))
        {
            target = span.strikes.get(idx).map(|(_, frame)| *frame);
        }

        let mut ruler_action = if once(Key::Semicolon) {
            Some(RulerAction::ShowAll)
        } else if once(Key::Equal) || once(Key::Minus) {
            let frame = f64::from(displayed_frame);
            Some(RulerAction::Zoom {
                anchor: frame,
                factor: if once(Key::Equal) { 0.75 } else { 1.0 / 0.75 },
            })
        } else {
            None
        };
        let (mouse, down) = if let Some((pt, pressed)) = native::posted_mouse() {
            (Some(pt), pressed)
        } else {
            (
                window
                    .get_unscaled_mouse_pos(MouseMode::Pass)
                    .filter(|_| window.is_active()),
                window.get_mouse_down(MouseButton::Left) && window.is_active(),
            )
        };
        if mouse != self.mouse {
            self.last_move = now;
        }
        let visible = self.opacity(clock.is_paused(), pinned || free, now) != 0;
        let size = client_size(window);
        let scale = scale(window);
        if let Some((volume, muted)) = &mut clock.monitor {
            if once(Key::M) && !ctrl && !alt {
                *muted = !*muted;
                change.redraw = true;
                self.last_move = now;
            }
            let press = native::take_left_press().or_else(|| {
                (down && !self.mouse_down).then_some(mouse).flatten()
            });
            let logical = |(x, y): (f32, f32)| (x / scale, y / scale);
            if update_listener_volume(
                (volume, muted),
                &mut self.volume_drag,
                visible,
                press.map(logical),
                mouse.map(logical),
                down,
            ) {
                super::trace::event("volume", format_args!("value={:.3} down={down}", *volume));
                self.mouse = mouse;
                self.last_move = now;
                change.redraw = true;
                change.owner = true;
                return change;
            }
        } else {
            native::take_left_press();
        }
        if clock.monitor.is_some() && !ctrl && !alt && (once(Key::Comma) || once(Key::Period)) {
            let factor = if once(Key::Comma) { 0.5 } else { 2. };
            clock.speed = (clock.speed * factor).clamp(0.25, 4.);
            clock.seek(displayed_frame, now);
            change.seek = true;
            change.redraw = true;
        }
        let layout = self.resolve_layout(size, scale, row_metrics, fluid);
        let reserve = if self.fullscreen() {
            0
        } else {
            Layout::reserved(size, scale) as usize
        };
        let inside_picture = |(x, y): (f32, f32)| {
            x >= 0.0 && y >= 0.0 && x < size.0 as f32 && y < size.1.saturating_sub(reserve) as f32
        };
        let [left, top, width, height] = camera::image_rect(
            picture_size,
            (size.0, size.1.saturating_sub(reserve)),
            self.viewport(),
        );
        let picture_point =
            |(x, y): (f32, f32)| [(x - left) / width.max(1.0), (y - top) / height.max(1.0)];
        let screen = |point| picture_point(point).map(|side| side.clamp(0.0, 1.0));
        let over_picture = mouse.is_some_and(inside_picture);
        if once(Key::F) {
            change.camera = Some(CameraAction::Focus(
                mouse.filter(|_| over_picture).map_or([0.5, 0.5], screen),
            ));
        }
        let looking = free && window.is_active() && window.get_mouse_down(MouseButton::Right);
        let orbiting = free && window.is_active() && down && alt && (self.orbiting || over_picture);
        let camera_drag = looking || orbiting;
        if camera_drag && !(self.looking || self.orbiting) {
            native::capture(window, true);
            window.set_cursor_visibility(false);
            if orbiting && let Some(point) = mouse {
                change.camera = Some(CameraAction::Orbit(screen(point)));
            }
        } else if !camera_drag && (self.looking || self.orbiting) {
            native::capture(window, false);
            window.set_cursor_visibility(true);
        }
        let look = if camera_drag && (self.looking || self.orbiting) {
            self.mouse
                .zip(mouse)
                .map_or([0.0; 2], |((x, y), (a, b))| [a - x, b - y])
        } else {
            [0.0; 2]
        };
        self.looking = looking;
        self.orbiting = orbiting;
        if free && window.is_active() {
            let axis = |positive, negative| {
                i8::from(window.is_key_down(positive)) as f32
                    - i8::from(window.is_key_down(negative)) as f32
            };
            let wheel = if over_picture
                && !key_inspector
                    .is_some_and(|panel| mouse.is_some_and(|(x, y)| panel.over_lens(x, y)))
                && !layout.is_some_and(|layout| {
                    mouse.is_some_and(|(x, y)| {
                        layout.over_timeline(x, y) || layout.over_popup(x, y, self.menu, fluid)
                    })
                })
            {
                window.get_scroll_wheel().map_or(0.0, |(_, y)| y.signum())
            } else {
                0.0
            };
            change.motion = Motion {
                axes: [
                    axis(Key::D, Key::A),
                    axis(Key::W, Key::S),
                    axis(Key::E, Key::Q),
                ],
                look,
                orbit: orbiting,
                boost: shift,
                wheel: if alt { 0.0 } else { wheel },
                lens: if alt {
                    wheel
                } else if window.get_mouse_down(MouseButton::Middle) && over_picture {
                    self.mouse
                        .zip(mouse)
                        .map_or(0.0, |((_, y), (_, b))| (y - b) * 0.1)
                } else {
                    0.0
                },
            };
        }
        change.owner |= (mouse != self.mouse
            && mouse.is_some_and(|(x, y)| {
                x >= 0.0 && y >= 0.0 && x < size.0 as f32 && y < size.1 as f32
            }))
            || (down && !self.mouse_down)
            || camera_drag;
        let middle = window.get_mouse_down(MouseButton::Middle) && window.is_active();
        // minifb's Win32 backend reports one wheel notch (120 units) as 12.0.
        let scroll = window.get_scroll_wheel().map_or(0.0, |(_, y)| y / 12.0);
        if scroll != 0.0
            && let Some((x, y)) = mouse
            && let Some(pop) = jobs_popover
            && pop.contains(x, y)
        {
            let step = (32.0 * scale).round() as i32;
            let next = (self.jobs_scroll - (scroll * step as f32).round() as i32)
                .clamp(0, pop.max_scroll);
            if next != self.jobs_scroll {
                self.jobs_scroll = next;
                change.redraw = true;
            }
        }
        if scroll != 0.0
            && let Some(((x, y), layout)) = mouse.zip(layout)
            && let Some(menu) = self.menu
            && layout.over_popup(x, y, Some(menu), fluid)
        {
            let rect = layout.popup_rect(menu, fluid);
            let step = (32.0 * scale).round() as i32;
            let next = (self.menu_scroll - (scroll * step as f32).round() as i32)
                .clamp(0, rect.max_scroll);
            if next != self.menu_scroll {
                self.menu_scroll = next;
                change.redraw = true;
            }
        }
        if scroll != 0.0
            && let Some((x, y)) = mouse
            && let Some(panel) = key_inspector
            && panel.over_lens(x, y)
            && let Some(vfov) = selected_key_vfov
        {
            let aspect_ratio = camera_path.map_or(16.0 / 9.0, |p| p.aspect);
            let step = if shift { 0.5 } else { 2.0 };
            let next_mm = (focal_mm(vfov, aspect_ratio) + scroll * step).clamp(12.0, 200.0);
            change.lens_edit = Some(LensEvent::Commit(f64::from(vfov_from_mm(
                next_mm,
                aspect_ratio,
            ))));
            change.redraw = true;
        }
        let full = Range::all(span);
        let range = self.visible_range(span);
        if let Some(((x, y), layout)) = mouse.zip(layout)
            && visible
            && self.menu.is_none()
            && layout.over_timeline(x, y)
        {
            if scroll != 0.0 {
                ruler_action = if shift {
                    Some(RulerAction::Scroll(
                        -f64::from(scroll) * range.extent() * 0.12,
                    ))
                } else {
                    Some(RulerAction::Zoom {
                        anchor: range.at(layout.fraction_at(x)),
                        factor: 0.75_f64.powf(f64::from(scroll).clamp(-8.0, 8.0)),
                    })
                };
            }
            if middle && self.navigation.is_none() && !self.dragging && self.loop_edge.is_none() {
                self.navigation = Some(Navigation {
                    start: range,
                    fraction: layout.fraction_at(x),
                    action: Navigate::Scroll,
                });
                native::capture(window, true);
            }
        }
        if let Some(action) = ruler_action {
            change.redraw |= self.ruler_action(action, span, layout);
            change.owner = true;
            self.last_move = now;
        }
        let hover = mouse
            .and_then(|(x, y)| {
                layout
                    .filter(|_| visible)
                    .and_then(|layout| layout.click(x, y, self.menu, self.menu_scroll, aspect, fluid))
            })
            .filter(|choice| *choice != Choice::Dismiss);
        let ruler = self.dragging
            || self.navigation.is_some()
            || self.loop_edge.is_some()
            || (visible
                && mouse
                    .zip(layout)
                    .is_some_and(|((x, y), layout)| layout.hit(x, y)));
        let hovered_key = if self.path_visible {
            mouse.and_then(|(x, y)| camera_path.and_then(|p| p.hit([x, y])))
        } else {
            None
        };
        change.redraw |= hovered_key != self.hovered_path_key;
        self.hovered_path_key = hovered_key;
        let hovered_obj_key = mouse.and_then(|(x, y)| object_path.and_then(|p| p.hit([x, y])));
        change.redraw |= hovered_obj_key != self.hovered_object_key;
        self.hovered_object_key = hovered_obj_key;
        let track_hit_hover = mouse.and_then(|(x, y)| {
            visible
                .then_some(())
                .and_then(|()| key_track.and_then(|(t, _)| t.hit(x, y)))
        });
        let over_lens = self.lens_drag.is_some()
            || mouse.is_some_and(|(x, y)| key_inspector.is_some_and(|panel| panel.over_lens(x, y)));
        window.set_cursor_style(
            if ruler
                || over_lens
                || self.track_stretch.is_some()
                || self.track_key_drag.is_some()
                || matches!(
                    track_hit_hover,
                    Some(TrackHit::StretchLeft | TrackHit::StretchRight)
                )
            {
                CursorStyle::ResizeLeftRight
            } else if self.panning || self.gizmo_drag.is_some() {
                CursorStyle::ClosedHand
            } else if hover.is_some()
                || hovered_key.is_some()
                || hovered_obj_key.is_some()
                || matches!(
                    track_hit_hover,
                    Some(
                        TrackHit::AutoKey
                            | TrackHit::Key(_)
                            | TrackHit::Copy
                            | TrackHit::Delete
                            | TrackHit::More
                    )
                )
                || mouse.is_some_and(|(x, y)| {
                    gizmo.is_some_and(|item| item.hit([x, y]).is_some())
                        || inspector.is_some_and(|panel| panel.hit(x, y).is_some())
                        || key_inspector.is_some_and(|panel| panel.hit(x, y).is_some())
                        || work_bar.is_some_and(|bar| bar.contains(x, y))
                        || jobs_popover.is_some_and(|pop| {
                            pop.hit(x, y).is_some() || pop.row_at(x, y).is_some()
                        })
                })
            {
                CursorStyle::OpenHand
            } else {
                CursorStyle::Arrow
            },
        );
        change.redraw |= hover != self.hovered;
        if clock.has_loop()
            && mouse != self.mouse
            && let Some(layout) = layout
        {
            let on_ruler =
                |pointer: Option<(f32, f32)>| pointer.is_some_and(|(x, y)| layout.hit(x, y));
            change.redraw |= on_ruler(mouse) || on_ruler(self.mouse);
        }
        self.hovered = hover;
        if gizmo.is_some() && self.mouse != mouse {
            change.redraw = true;
        }
        if self.mouse != mouse && (jobs_popover.is_some() || work_bar.is_some()) {
            change.redraw = true;
        }

        if let Some(drag) = self.lens_drag {
            change.redraw |= mouse != self.mouse;
            let cur_x = mouse.or(self.mouse).map_or(drag.start_x, |(x, _)| x);
            let gain = if shift { 0.05 } else { 0.25 } / scale.max(0.5);
            let mut mm = (drag.start_mm + (cur_x - drag.start_x) * gain).clamp(12.0, 200.0);
            if ctrl {
                mm = (mm / 5.0).round() * 5.0;
            }
            let vfov = f64::from(vfov_from_mm(mm, drag.aspect));
            if down {
                if mouse != self.mouse {
                    change.lens_edit = Some(LensEvent::Preview(vfov));
                }
            } else {
                change.lens_edit = Some(LensEvent::Commit(vfov));
                self.lens_drag = None;
                native::capture(window, false);
            }
        }
        if let Some(drag) = &self.gizmo_drag {
            change.redraw |= mouse != self.mouse;
            let position = mouse.or(self.mouse).map(|(x, y)| [x, y]);
            let action = position.and_then(|point| drag.action(point, shift, ctrl));
            if down {
                if mouse != self.mouse {
                    change.gizmo = Some(GizmoEvent::Preview(action));
                }
            } else {
                change.gizmo = Some(GizmoEvent::Commit(action));
                self.gizmo_drag = None;
                native::capture(window, false);
            }
        }
        if let Some(drag) = &mut self.track_key_drag {
            change.redraw |= mouse != self.mouse;
            if let Some(((mx, _), layout)) = mouse.zip(layout) {
                let frac = layout.fraction_at(mx);
                let frame_f = range.at(frac);
                let raw_tick = (frame_f * TICKS_PER_SECOND as f64 / span.fps.max(1.0)).round() as i64;
                let mut target_tick = raw_tick;
                let mut snap_x = None;
                if !alt {
                    let catch_px = 4.0 * scale;
                    let rl = layout.left as f32;
                    let rr = layout.right as f32;
                    let x_of = |f: f64| rl + (rr - rl) * range.fraction(f) as f32;
                    let mut best_dist = f32::MAX;
                    for (_, sf) in &span.strikes {
                        let sx = x_of(f64::from(*sf));
                        let d = (mx - sx).abs();
                        if d <= catch_px && d < best_dist {
                            best_dist = d;
                            target_tick = time.rate.frame_to_tick(i64::from(*sf)).0;
                            snap_x = Some(sx.round() as i32);
                        }
                    }
                    if snap_x.is_none() {
                        let nf = frame_f.round().max(0.0) as i64;
                        let fx = x_of(nf as f64);
                        if (mx - fx).abs() <= catch_px * 2.0 {
                            target_tick = time.rate.frame_to_tick(nf).0;
                            snap_x = Some(fx.round() as i32);
                        }
                    }
                }
                drag.delta_ticks = target_tick - drag.anchor_tick;
                self.track_snap_x = snap_x;
                let secs = target_tick as f64 / TICKS_PER_SECOND as f64;
                let fnum = time.rate.tick_to_frame(rendom_core::Tick(target_tick)).max(0);
                self.track_drag_status = Some(if alt {
                    format!("{secs:.6} s · F {fnum:05} · Alt free")
                } else {
                    format!("F {fnum:05} · {secs:.3} s")
                });
            }
            if !down {
                let finished = self.track_key_drag.take().expect("track drag");
                self.track_snap_x = None;
                self.track_drag_status = None;
                native::capture(window, false);
                if finished.delta_ticks != 0 {
                    change.track_action = Some(TrackAction::MoveKeys {
                        indices: finished.indices,
                        delta_ticks: finished.delta_ticks,
                    });
                }
            }
        }
        if let Some(bx) = &mut self.track_box {
            change.redraw |= mouse != self.mouse;
            if let Some((mx, my)) = mouse {
                bx.end = [mx, my];
                if let Some((track, _)) = key_track {
                    self.selected_track_keys = track.keys_in_box(*bx);
                }
            }
            if !down {
                if let Some((track, _)) = key_track
                    && let Some(finished) = self.track_box.take()
                {
                    self.selected_track_keys = track.keys_in_box(finished);
                } else {
                    self.track_box = None;
                }
                native::capture(window, false);
                change.redraw = true;
            }
        }
        if let Some(st) = &mut self.track_stretch {
            change.redraw |= mouse != self.mouse;
            if let Some(((mx, _), layout)) = mouse.zip(layout) {
                let frame_f = range.at(layout.fraction_at(mx));
                let cur_tick = (frame_f * TICKS_PER_SECOND as f64 / span.fps.max(1.0)).round() as i64;
                let span_now = if st.dragging_right {
                    (cur_tick - st.anchor_tick).max(1)
                } else {
                    (st.anchor_tick - cur_tick).max(1)
                };
                st.factor = (span_now as f64 / st.start_span.max(1) as f64).clamp(0.1, 10.0);
            }
            if !down {
                let finished = self.track_stretch.take().expect("track stretch");
                native::capture(window, false);
                if (finished.factor - 1.0).abs() > 0.005 {
                    change.track_action = Some(TrackAction::StretchKeys {
                        from: finished.from_idx,
                        to: finished.to_idx,
                        factor: finished.factor,
                    });
                }
                change.redraw = true;
            }
        }
        if let Some((x, y)) = mouse {
            if down && !self.mouse_down && !orbiting {
                let click = layout
                    .filter(|_| visible)
                    .and_then(|layout| layout.click(x, y, self.menu, self.menu_scroll, aspect, fluid));
                self.pressed = click.filter(|choice| *choice != Choice::Dismiss);
                change.redraw = true;
                change.cancel_clean = true;
                match click {
                    Some(Choice::KeyMenu(act)) => {
                        self.menu = None;
                        self.menu_scroll = 0;
                        let sel = self.selected_track_keys.clone();
                        let first = sel.first().copied();
                        let key_count = key_track.map_or(0, |(_, d)| d.keys.len());
                        change.track_action = match act {
                            KeyMenuAction::Copy => {
                                (!sel.is_empty()).then_some(TrackAction::CopyKeys(sel))
                            }
                            KeyMenuAction::Delete => {
                                (!sel.is_empty()).then_some(TrackAction::DeleteKeys(sel))
                            }
                            KeyMenuAction::ToggleCorner => first.map(TrackAction::ToggleCorner),
                            KeyMenuAction::CycleEase => first.map(TrackAction::CycleEase),
                            KeyMenuAction::StretchUp | KeyMenuAction::StretchDown => {
                                let factor = if act == KeyMenuAction::StretchUp {
                                    1.25
                                } else {
                                    0.75
                                };
                                let (from, to) = if sel.len() >= 2 {
                                    (
                                        *sel.iter().min().unwrap_or(&0),
                                        *sel.iter().max().unwrap_or(&0),
                                    )
                                } else if key_count >= 2 {
                                    (0, key_count - 1)
                                } else {
                                    (0, 0)
                                };
                                (to > from).then_some(TrackAction::StretchKeys { from, to, factor })
                            }
                        };
                    }
                    Some(Choice::Transport(button)) => {
                        transport = Some(button);
                        self.menu = None;
                        self.menu_scroll = 0;
                        if matches!(button, Transport::Back | Transport::Forward) {
                            self.repeat_at = Some(now + Duration::from_millis(300));
                        }
                    }
                    Some(Choice::MoreToggle) => {
                        self.menu = if matches!(self.menu, Some(Menu::More(_))) {
                            None
                        } else {
                            Some(Menu::More(MorePage::Root))
                        };
                        self.menu_scroll = 0;
                    }
                    Some(Choice::Menu(menu)) => {
                        self.menu = (self.menu != Some(menu)).then_some(menu);
                        self.menu_scroll = 0;
                    }
                    Some(Choice::Pixels) => {
                        self.set_pixels(!self.pixels());
                        self.menu = None;
                        self.menu_scroll = 0;
                    }
                    Some(Choice::Camera(on)) => {
                        change.camera = Some(if on {
                            CameraAction::Free
                        } else {
                            CameraAction::Film
                        });
                    }
                    Some(Choice::Path) => {
                        self.set_path_visible(!self.path_visible);
                        if !self.path_visible {
                            change.select_key = Some(None);
                        }
                        self.menu = None;
                        self.menu_scroll = 0;
                    }
                    Some(Choice::Fullscreen) => {
                        self.full(window, !self.fullscreen());
                        self.menu = None;
                        self.menu_scroll = 0;
                    }
                    Some(Choice::Dismiss) => {
                        self.menu = None;
                        self.menu_scroll = 0;
                    }
                    Some(selection) => {
                        self.menu = None;
                        self.menu_scroll = 0;
                        change.selection = Some(selection);
                    }
                    None if visible
                        && key_track.is_some_and(|(track, _)| track.contains(x, y)) =>
                    {
                        let (track, data) = key_track.expect("key track");
                        self.track_focus = true;
                        self.track_pressed = true;
                        match track.hit(x, y) {
                            Some(TrackHit::AutoKey) => {
                                self.auto_key = !self.auto_key;
                                change.redraw = true;
                            }
                            Some(TrackHit::Copy) => {
                                if !self.selected_track_keys.is_empty() {
                                    change.track_action = Some(TrackAction::CopyKeys(
                                        self.selected_track_keys.clone(),
                                    ));
                                }
                            }
                            Some(TrackHit::Delete) => {
                                if !self.selected_track_keys.is_empty() {
                                    change.track_action = Some(TrackAction::DeleteKeys(
                                        self.selected_track_keys.clone(),
                                    ));
                                }
                            }
                            Some(TrackHit::More) => {
                                self.menu = if self.menu == Some(Menu::KeyMore) {
                                    None
                                } else {
                                    Some(Menu::KeyMore)
                                };
                                self.menu_scroll = 0;
                            }
                            Some(TrackHit::Key(idx)) => {
                                let is_double =
                                    self.last_track_click.take().is_some_and(|(prev, at)| {
                                        prev == idx && now - at <= Duration::from_millis(400)
                                    });
                                if is_double {
                                    change.track_action = Some(TrackAction::JumpToKey(idx));
                                } else {
                                    self.last_track_click = Some((idx, now));
                                    if shift {
                                        if let Some(pos) =
                                            self.selected_track_keys.iter().position(|&k| k == idx)
                                        {
                                            self.selected_track_keys.remove(pos);
                                        } else {
                                            self.selected_track_keys.push(idx);
                                            self.selected_track_keys.sort_unstable();
                                        }
                                    } else if !self.selected_track_keys.contains(&idx) {
                                        self.selected_track_keys = vec![idx];
                                    }
                                    if data.target == TrackTarget::Object {
                                        self.selected_object_key = Some(idx);
                                    }
                                    if let Some(k) = data.keys.get(idx) {
                                        self.track_key_drag = Some(TrackKeyDrag {
                                            indices: self.selected_track_keys.clone(),
                                            anchor_tick: k.tick.0,
                                            delta_ticks: 0,
                                        });
                                        native::capture(window, true);
                                    }
                                }
                                change.redraw = true;
                            }
                            Some(TrackHit::StretchLeft | TrackHit::StretchRight) => {
                                let dragging_right =
                                    track.hit(x, y) == Some(TrackHit::StretchRight);
                                if self.selected_track_keys.len() >= 2 {
                                    let from_idx = *self.selected_track_keys.iter().min().unwrap();
                                    let to_idx = *self.selected_track_keys.iter().max().unwrap();
                                    if let (Some(k0), Some(k1)) =
                                        (data.keys.get(from_idx), data.keys.get(to_idx))
                                        && k1.tick.0 > k0.tick.0
                                    {
                                        self.track_stretch = Some(StretchState {
                                            from_idx,
                                            to_idx,
                                            dragging_right,
                                            anchor_tick: if dragging_right {
                                                k0.tick.0
                                            } else {
                                                k1.tick.0
                                            },
                                            start_span: k1.tick.0 - k0.tick.0,
                                            factor: 1.0,
                                        });
                                        native::capture(window, true);
                                    }
                                }
                            }
                            Some(TrackHit::Rail) => {
                                self.track_box = Some(BoxSelect {
                                    start: [x, y],
                                    end: [x, y],
                                });
                                native::capture(window, true);
                            }
                            None => (),
                        }
                    }
                    None if layout.is_some_and(|layout| layout.over_navigator(x, y)) => {
                        self.track_focus = false;
                        let layout = layout.expect("navigator layout");
                        let range = self.visible_range(span);
                        if self.last_navigation_click.take().is_some_and(|(last, at)| {
                            (last - x).abs() <= 5.0 * scale
                                && now - at <= Duration::from_millis(400)
                        }) {
                            change.redraw |=
                                self.ruler_action(RulerAction::ShowAll, span, Some(layout));
                        } else {
                            self.last_navigation_click = Some((x, now));
                            self.navigation = Some(Navigation {
                                start: range,
                                fraction: layout.fraction_at(x),
                                action: Navigate::Navigator(layout.navigator_edge(x, range, full)),
                            });
                            native::capture(window, true);
                        }
                    }
                    None if ruler => {
                        if let Some(layout) = layout
                            && let Some(edge) =
                                layout.frame_edge(x, self.visible_range(span), clock)
                        {
                            self.loop_edge = Some(edge);
                        } else {
                            self.dragging = true;
                            clock.set_paused(true, now);
                        }
                        native::capture(window, true);
                    }
                    None if key_inspector.is_some_and(|panel| panel.contains(x, y)) => {
                        match key_inspector.and_then(|panel| panel.hit(x, y)) {
                            Some(KeyInspectorAction::Part(part)) => {
                                self.set_key_part(part);
                                change.redraw = true;
                            }
                            Some(KeyInspectorAction::Lens) => {
                                if let Some(vfov) = selected_key_vfov {
                                    let aspect_ratio = camera_path.map_or(16.0 / 9.0, |p| p.aspect);
                                    self.lens_drag = Some(LensDrag {
                                        start_x: x,
                                        start_mm: focal_mm(vfov, aspect_ratio),
                                        aspect: aspect_ratio,
                                    });
                                    clock.seek(displayed_frame, now);
                                    clock.set_paused(true, now);
                                    native::capture(window, true);
                                }
                            }
                            Some(KeyInspectorAction::ToggleCorner) => {
                                change.key_toggle_corner = true;
                                change.redraw = true;
                            }
                            Some(KeyInspectorAction::CycleEase) => {
                                change.key_cycle_ease = true;
                                change.redraw = true;
                            }
                            Some(KeyInspectorAction::Edit(action)) => change.edit = Some(action),
                            None => (),
                        }
                    }
                    None if inspector.is_some_and(|panel| panel.contains(x, y)) => {
                        self.track_focus = false;
                        match inspector.and_then(|panel| panel.hit(x, y)) {
                            Some(InspectorAction::ToggleAutoKey) => {
                                self.auto_key = !self.auto_key;
                                change.redraw = true;
                            }
                            Some(InspectorAction::ToggleExpand) => {
                                self.inspector_expanded = !self.inspector_expanded;
                                change.redraw = true;
                            }
                            Some(InspectorAction::Mode(mode)) => {
                                self.set_gizmo_mode(mode);
                                self.inspector_expanded = false;
                                change.redraw = true;
                            }
                            Some(InspectorAction::Drop) => {
                                self.inspector_expanded = false;
                                change.object_edit = Some(ObjectEditRequest::Drop);
                            }
                            Some(InspectorAction::Copy) => {
                                self.inspector_expanded = false;
                                change.object_edit = Some(ObjectEditRequest::Duplicate(None));
                            }
                            Some(InspectorAction::Hide) => {
                                self.inspector_expanded = false;
                                change.object_edit = Some(ObjectEditRequest::Hide);
                            }
                            Some(InspectorAction::Delete) => {
                                self.inspector_expanded = false;
                                change.object_edit = Some(ObjectEditRequest::Delete);
                            }
                            Some(InspectorAction::Edit(action)) => {
                                self.inspector_expanded = false;
                                change.edit = Some(action);
                            }
                            None => (),
                        }
                    }
                    None if dirty_bar.is_some_and(|panel| panel.contains(x, y)) => {
                        self.inspector_expanded = false;
                        if let Some(action) = dirty_bar.and_then(|panel| panel.hit(x, y)) {
                            change.edit = Some(action);
                        }
                    }
                    None if jobs_popover.is_some_and(|pop| pop.contains(x, y)) => {
                        let pop = jobs_popover.expect("jobs popover");
                        self.jobs_pressed = true;
                        self.jobs_frozen_order = Some(pop.stable_ids());
                        if let Some(action) = pop.hit(x, y) {
                            if action == JobsUiAction::ClosePopover {
                                self.jobs_focused = None;
                            }
                            change.jobs_action = Some(action);
                        } else if let Some(row_id) = pop.row_at(x, y) {
                            if self.jobs_focused.as_deref() == Some(row_id) {
                                self.jobs_focused = None;
                            } else {
                                self.jobs_focused = Some(row_id.to_owned());
                            }
                        }
                        change.redraw = true;
                    }
                    None if work_bar.is_some_and(|bar| bar.contains(x, y)) => {
                        self.jobs_pressed = true;
                        if let Some(action) = work_bar.and_then(|bar| bar.hit(x, y)) {
                            change.jobs_action = Some(action);
                        }
                        change.redraw = true;
                    }
                    None if jobs_popover.is_some() => {
                        change.jobs_action = Some(JobsUiAction::ClosePopover);
                        change.redraw = true;
                    }
                    None if superseded_bar.is_some_and(|panel| panel.contains(x, y)) => {
                        self.inspector_expanded = false;
                        if let Some(action) = superseded_bar.and_then(|panel| panel.hit(x, y)) {
                            change.superseded = Some(action);
                        }
                    }
                    None if self.inspector_expanded => {
                        // Clicking outside the explicitly expanded transient Inspector closes it cleanly.
                        self.inspector_expanded = false;
                        change.redraw = true;
                    }
                    None if !self.pixels
                        && gizmo.is_some_and(|item| item.hit([x, y]).is_some()) =>
                    {
                        let item = gizmo.expect("gizmo hit");
                        self.gizmo_drag = item.hit([x, y]).map(|handle| GizmoDrag {
                            gizmo: item.clone(),
                            handle,
                            start: [x, y],
                        });
                        clock.seek(displayed_frame, now);
                        clock.set_paused(true, now);
                        native::capture(window, true);
                    }
                    None if !self.pixels
                        && object_path.is_some_and(|p| p.hit([x, y]).is_some()) =>
                    {
                        self.track_focus = false;
                        let key_index = object_path.and_then(|p| p.hit([x, y]));
                        self.selected_object_key = key_index;
                        if let Some(idx) = key_index {
                            self.selected_track_keys = vec![idx];
                        }
                        change.redraw = true;
                    }
                    None if !self.pixels
                        && self.path_visible
                        && camera_path.is_some_and(|p| p.hit([x, y]).is_some()) =>
                    {
                        self.track_focus = false;
                        let key_index = camera_path.and_then(|p| p.hit([x, y]));
                        change.select_key = Some(key_index);
                    }
                    None if self.pixels && y < size.1.saturating_sub(reserve) as f32 => {
                        self.track_focus = false;
                        self.panning = true;
                        native::capture(window, true);
                    }
                    None => {
                        self.track_focus = false;
                        let point = picture_point((x, y));
                        if over_picture && point.iter().all(|side| (0.0..1.0).contains(side)) {
                            change.pick = Some(point);
                        }
                    }
                }
            }
            if down
                && self.repeat_at.is_some_and(|due| now >= due)
                && let Some(Choice::Transport(button)) = self.pressed
            {
                self.repeat_at = Some(now + Duration::from_secs_f64(1.0 / 24.0));
                if Some(Choice::Transport(button)) == hover {
                    transport = Some(button);
                }
            }
            if self.panning
                && down
                && self.mouse_down
                && let Some((prev_x, prev_y)) = self.mouse
            {
                let delta = ((x - prev_x).round() as i32, (y - prev_y).round() as i32);
                if delta != (0, 0) {
                    let [w, h] = aspect.map(|side| side as i32);
                    let x_limit = ((w - size.0 as i32).max(0) + 1) / 2;
                    let area_h = size.1 as i32 - reserve as i32;
                    let y_limit = ((h - area_h).max(0) + 1) / 2;
                    self.pan.0 = self.pan.0.saturating_add(delta.0).clamp(-x_limit, x_limit);
                    self.pan.1 = self.pan.1.saturating_add(delta.1).clamp(-y_limit, y_limit);
                    change.redraw = true;
                    change.cancel_clean = true;
                }
            }
            if let Some(navigation) = self.navigation
                && let Some(layout) = layout
            {
                let held = match navigation.action {
                    Navigate::Scroll => middle,
                    Navigate::Navigator(_) => down,
                };
                if held {
                    let delta = layout.fraction_at(x) - navigation.fraction;
                    let minimum = layout.minimum_range();
                    let next = match navigation.action {
                        Navigate::Scroll => navigation.start.scroll(
                            -delta * navigation.start.extent(),
                            full,
                            minimum,
                        ),
                        Navigate::Navigator(None) => {
                            navigation
                                .start
                                .scroll(delta * full.extent(), full, minimum)
                        }
                        Navigate::Navigator(Some(false)) => {
                            let last = navigation.start.last;
                            Range::new(
                                (navigation.start.first + delta * full.extent())
                                    .clamp(full.first, (last - minimum).max(full.first)),
                                last,
                            )
                        }
                        Navigate::Navigator(Some(true)) => {
                            let first = navigation.start.first;
                            Range::new(
                                first,
                                (navigation.start.last + delta * full.extent())
                                    .clamp((first + minimum).min(full.last), full.last),
                            )
                        }
                    };
                    let prior = self.ruler;
                    self.ruler = (next != full).then_some(next);
                    change.redraw |= self.ruler != prior;
                } else {
                    self.navigation = None;
                    native::capture(window, false);
                }
            }
            if down
                && let Some(edge) = self.loop_edge
                && let Some(layout) = layout
            {
                let frame = layout.frame_at(x, self.visible_range(span));
                let (a, b) = clock.range();
                let next = if edge {
                    (clock.in_point, Some(frame.max(a)))
                } else {
                    (Some(frame.min(b)), clock.out_point)
                };
                if next != (clock.in_point, clock.out_point) {
                    clock.set_loop(next.0, next.1, now);
                    change.redraw = true;
                }
            }
            if self.dragging
                && down
                && let Some(layout) = layout
            {
                change.cancel_clean = true;
                change.scrubbing = true;
                let range = self.visible_range(span);
                let fraction = layout.fraction_at(x);
                let scroll = if fraction <= 0.015 {
                    -1.0
                } else if fraction >= 0.985 {
                    1.0
                } else {
                    0.0
                };
                if scroll != 0.0 {
                    let frames = scroll
                        * (now - self.last_ruler_tick).as_secs_f64().min(0.05)
                        * range.extent().max(12.0)
                        * 0.85;
                    change.redraw |=
                        self.ruler_action(RulerAction::Scroll(frames), span, Some(layout));
                }
                let frame = layout.frame_at(x, self.visible_range(span));
                if frame != clock.current_frame() || !self.mouse_down {
                    target = Some(span.playable(frame, frame >= clock.current_frame()));
                    change.redraw = true;
                }
            }
        }
        if !down && self.mouse_down {
            if self.panning || self.dragging || self.loop_edge.is_some() {
                native::capture(window, false);
            }
            self.dragging = false;
            self.loop_edge = None;
            self.panning = false;
            if self.jobs_pressed {
                self.jobs_pressed = false;
                self.jobs_frozen_order = None;
                change.redraw = true;
            }
            self.repeat_at = None;
            self.pressed = None;
            self.track_pressed = false;
            change.redraw = true;
        }

        if let Some(button) = transport {
            change.cancel_clean = true;
            match button {
                Transport::Play => {
                    // Resume or pause at the picture that has actually been presented.
                    clock.seek(displayed_frame, now);
                    clock.toggle_pause(now);
                    change.seek = true;
                }
                Transport::Start | Transport::End => {
                    clock.set_paused(true, now);
                    target = Some(if button == Transport::Start {
                        clock.range().0
                    } else {
                        clock.range().1
                    });
                }
                Transport::Back | Transport::Forward => {
                    let forward = button == Transport::Forward;
                    let was_playing = !clock.is_paused();
                    let delta = if forward { 1 } else { -1 };
                    let frame =
                        span.playable(clock.step_from(displayed_frame, delta, now), forward);
                    if frame != clock.current_frame() || was_playing {
                        target = Some(frame);
                    }
                }
            }
        }
        self.mouse = mouse;
        self.mouse_down = down;
        self.last_ruler_tick = now;
        if let Some(frame) = target {
            clock.seek(span.playable(frame, true), now);
            self.last_move = now;
            change.seek = true;
            if !change.scrubbing {
                change.redraw |= self.ruler_action(RulerAction::Follow(frame), span, layout);
            }
        }
        change
    }
}

fn update_listener_volume(
    (volume, muted): (&mut f32, &mut bool),
    dragging: &mut bool,
    visible: bool,
    press: Option<(f32, f32)>,
    mouse: Option<(f32, f32)>,
    down: bool,
) -> bool {
    let press = press.filter(|&(x, y)| {
        visible && (80.0..=200.0).contains(&x) && (62.0..=94.0).contains(&y)
    });
    let position = press.or_else(|| if *dragging { mouse } else { None });
    if let Some((x, _)) = position {
        *volume = ((x - 80.0) / 120.0).clamp(0.0, 1.0);
        *muted = false;
        *dragging = down;
        return true;
    }
    *dragging &= down;
    false
}

#[cfg(test)]
#[test]
fn listener_slider_applies_clicks_between_polls_and_clamps_drags() {
    let (mut volume, mut muted, mut dragging) = (1.0, true, false);
    assert!(update_listener_volume(
        (&mut volume, &mut muted), &mut dragging, true, Some((116., 79.)), None, false,
    ));
    assert_eq!((volume, muted, dragging), (0.3, false, false));
    assert!(!update_listener_volume(
        (&mut volume, &mut muted), &mut dragging, false, Some((80., 79.)), None, true,
    ));
    assert_eq!(volume, 0.3);
    assert!(update_listener_volume(
        (&mut volume, &mut muted), &mut dragging, true, Some((152., 79.)), None, true,
    ));
    assert_eq!((volume, dragging), (0.6, true));
    assert!(update_listener_volume(
        (&mut volume, &mut muted), &mut dragging, true, None, Some((210., 102.)), false,
    ));
    assert_eq!((volume, dragging), (1.0, false));
}

pub(super) use native::{
    Hwnd, LiveSubclass, client_size, client_size_hwnd, clipboard, composition_hz, hide, hwnd,
    poll_events, prepare, scale, scale_hwnd, screen, set_title_hwnd,
};

pub(super) fn check_composition(phase: &str) -> Result<f64, rendom_core::Error> {
    let hz = composition_hz().map_err(|error| {
        rendom_core::Error::new(
            rendom_core::Failure::Refused,
            "play.composition_unavailable",
            format!("Could not measure desktop composition {phase} playback: {error}"),
            "Use an awake Windows desktop for a window playback measurement.",
        )
    })?;
    super::log("play", format!("desktop composition {phase} playback: {hz:.2} Hz"));
    validate_composition(hz, phase)?;
    Ok(hz)
}

fn validate_composition(hz: f64, phase: &str) -> Result<(), rendom_core::Error> {
    if hz >= 50.0 {
        return Ok(());
    }
    Err(rendom_core::Error::new(
        rendom_core::Failure::Refused,
        "play.composition_slow",
        format!("Window measurement is void: desktop composition was {hz:.2} Hz {phase} playback"),
        "Measure with an awake display composing at 50 Hz or above.",
    ))
}

#[cfg(test)]
#[test]
fn composition_guard_refuses_slow_measurements() {
    for phase in ["before", "after"] {
        let error = validate_composition(3.9, phase).unwrap_err();
        assert_eq!(error.code, "play.composition_slow");
        assert!(error.message.contains(phase));
        assert!(validate_composition(50.0, phase).is_ok());
    }
}

#[cfg(windows)]
mod native {
    use minifb::Window;
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::ptr;

    type Handle = *mut c_void;
    const GWL_STYLE: i32 = -16;
    const GWLP_WNDPROC: i32 = -4;
    const OVERLAPPED: i32 = 0x00cf0000;
    const UPDATE: u32 = 0x0020 | 0x0004 | 0x0010;
    const WM_SIZE: u32 = 0x0005;
    const WM_ACTIVATE: u32 = 0x0006;
    const WM_CLOSE: u32 = 0x0010;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_ENTERSIZEMOVE: u32 = 0x0231;
    const WM_EXITSIZEMOVE: u32 = 0x0232;
    const WM_DPICHANGED: u32 = 0x02e0;
    const MK_LBUTTON: usize = 0x0001;
    const SIZE_MINIMIZED: usize = 1;
    const LIVE_TIMER_ID: usize = 0x5245_4e44;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in crate::commands::play) struct Hwnd(Handle);

    impl Hwnd {
        pub(in crate::commands::play) fn raw(self) -> Handle {
            self.0
        }
    }

    pub(in crate::commands::play) fn hwnd(window: &Window) -> Hwnd {
        Hwnd(window.get_window_handle())
    }

    pub(in crate::commands::play) fn hide(window: &Window) {
        unsafe { ShowWindow(hwnd(window).raw(), 0) }; // SW_HIDE
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Monitor {
        size: u32,
        monitor: Rect,
        work: Rect,
        flags: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: Handle) -> Handle;
        fn GetDpiForWindow(window: Handle) -> u32;
        fn ShowWindow(window: Handle, command: i32) -> i32;
        fn SystemParametersInfoW(action: u32, param: u32, value: *mut i32, flags: u32) -> i32;
        fn GetDpiForSystem() -> u32;
        fn GetSystemMetrics(index: i32) -> i32;
        fn SetCapture(window: Handle) -> Handle;
        fn ReleaseCapture() -> i32;
        fn GetCursorPos(point: *mut Point) -> i32;
        fn ScreenToClient(window: Handle, point: *mut Point) -> i32;
        fn GetClientRect(window: Handle, rect: *mut Rect) -> i32;
        fn GetWindowRect(window: Handle, rect: *mut Rect) -> i32;
        fn GetWindowLongW(window: Handle, index: i32) -> i32;
        fn SetWindowLongW(window: Handle, index: i32, value: i32) -> i32;
        fn SetWindowLongPtrW(window: Handle, index: i32, value: isize) -> isize;
        fn CallWindowProcW(
            prev: isize,
            window: Handle,
            msg: u32,
            wparam: usize,
            lparam: isize,
        ) -> isize;
        fn SetTimer(window: Handle, id: usize, elapse_ms: u32, proc: Handle) -> usize;
        fn KillTimer(window: Handle, id: usize) -> i32;
        fn SetWindowTextW(window: Handle, text: *const u16) -> i32;
        fn FillRect(dc: Handle, rect: *const Rect, brush: Handle) -> i32;
        fn MonitorFromWindow(window: Handle, flags: u32) -> Handle;
        fn GetMonitorInfoW(monitor: Handle, info: *mut Monitor) -> i32;
        fn SetWindowPos(
            window: Handle,
            after: Handle,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            flags: u32,
        ) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateSolidBrush(color: u32) -> Handle;
        fn DeleteObject(object: Handle) -> i32;
    }

    struct SubclassState {
        hwnd: Handle,
        prev_proc: isize,
        bg_brush: Handle,
        in_modal: bool,
        busy: bool,
        posted_active: bool,
        posted_mouse: Option<(f32, f32)>,
        posted_down: bool,
        left_press: Option<(f32, f32)>,
        callback_error: Option<Box<dyn std::any::Any + Send>>,
        callback: *mut dyn FnMut(bool),
    }

    fn is_posted_mouse(window: Handle, x: i32, y: i32) -> bool {
        let mut cursor = Point::default();
        if unsafe { GetCursorPos(&mut cursor) != 0 && ScreenToClient(window, &mut cursor) != 0 } {
            (cursor.x - x).abs() > 2 || (cursor.y - y).abs() > 2
        } else {
            false
        }
    }

    pub(super) fn posted_mouse() -> Option<((f32, f32), bool)> {
        let state_ptr = SUBCLASS.with(Cell::get);
        if state_ptr.is_null() {
            return None;
        }
        let state = unsafe { &*state_ptr };
        state
            .posted_active
            .then_some(state.posted_mouse.map(|pt| (pt, state.posted_down)))
            .flatten()
    }

    pub(super) fn take_left_press() -> Option<(f32, f32)> {
        let state = SUBCLASS.with(Cell::get);
        if state.is_null() {
            return None;
        }
        unsafe { (*state).left_press.take() }
    }

    thread_local! {
        static SUBCLASS: Cell<*mut SubclassState> = const { Cell::new(ptr::null_mut()) };
    }

    unsafe extern "system" fn live_wndproc(
        window: Handle,
        msg: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        let state_ptr = SUBCLASS.with(Cell::get);
        if state_ptr.is_null() {
            return 0;
        }
        let state = unsafe { &mut *state_ptr };
        if state.hwnd != window {
            return unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) };
        }
        let invoke = |state: &mut SubclassState, resized: bool| {
            if state.busy || state.callback.is_null() {
                return;
            }
            state.busy = true;
            if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                unsafe { (&mut *state.callback)(resized) };
            })) {
                state.callback_error = Some(panic);
            }
            state.busy = false;
        };
        match msg {
            WM_CLOSE => {
                super::super::begin_play_exit();
                unsafe { ShowWindow(window, 0) }; // SW_HIDE
                super::super::trace::event("wm-close", format_args!("received"));
                0
            }
            WM_ACTIVATE if (wparam & 0xffff) != 0 => {
                state.posted_active = false;
                state.posted_mouse = None;
                state.posted_down = false;
                unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) }
            }
            WM_MOUSEMOVE | WM_LBUTTONDOWN | WM_LBUTTONUP => {
                let x = (lparam & 0xffff) as i16 as i32;
                let y = ((lparam >> 16) & 0xffff) as i16 as i32;
                if msg == WM_LBUTTONDOWN {
                    state.left_press = Some((x as f32, y as f32));
                    super::super::trace::event("left-press", format_args!("x={x} y={y} dpi={}", unsafe { GetDpiForWindow(window) }));
                }
                if state.posted_active || is_posted_mouse(window, x, y) {
                    state.posted_active = true;
                    state.posted_mouse = Some((x as f32, y as f32));
                    state.posted_down = match msg {
                        WM_LBUTTONDOWN => true,
                        WM_LBUTTONUP => false,
                        _ => (wparam & MK_LBUTTON) != 0,
                    };
                }
                unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) }
            }
            WM_ERASEBKGND => {
                let mut rect = Rect::default();
                unsafe {
                    if GetClientRect(window, &mut rect) != 0 && !state.bg_brush.is_null() {
                        FillRect(wparam as Handle, &rect, state.bg_brush);
                    }
                }
                1
            }
            WM_ENTERSIZEMOVE => {
                state.in_modal = true;
                unsafe { SetTimer(window, LIVE_TIMER_ID, 8, ptr::null_mut()) };
                unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) }
            }
            WM_EXITSIZEMOVE => {
                state.in_modal = false;
                unsafe { KillTimer(window, LIVE_TIMER_ID) };
                let result =
                    unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) };
                invoke(state, true);
                result
            }
            WM_TIMER if wparam == LIVE_TIMER_ID => {
                invoke(state, false);
                0
            }
            WM_SIZE => {
                let result =
                    unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) };
                if wparam != SIZE_MINIMIZED {
                    invoke(state, true);
                }
                result
            }
            WM_DPICHANGED => {
                let suggested = lparam as *const Rect;
                if !suggested.is_null() {
                    let r = unsafe { *suggested };
                    unsafe {
                        SetWindowPos(
                            window,
                            ptr::null_mut(),
                            r.left,
                            r.top,
                            r.right - r.left,
                            r.bottom - r.top,
                            SWP_NOZORDER | SWP_NOACTIVATE,
                        );
                    }
                }
                let result =
                    unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) };
                invoke(state, true);
                result
            }
            _ => unsafe { CallWindowProcW(state.prev_proc, window, msg, wparam, lparam) },
        }
    }

    pub(in crate::commands::play) struct LiveSubclass {
        state: Box<SubclassState>,
    }

    impl LiveSubclass {
        pub(in crate::commands::play) fn install(window: &Window) -> Self {
            let handle = window.get_window_handle();
            // Dark window background (#0B0D0F) prevents white flash during rapid resize.
            let bg_brush = unsafe { CreateSolidBrush(0x000f_0d0b) };
            let mut state = Box::new(SubclassState {
                hwnd: handle,
                prev_proc: 0,
                bg_brush,
                in_modal: false,
                busy: false,
                posted_active: false,
                posted_mouse: None,
                posted_down: false,
                left_press: None,
                callback_error: None,
                callback: ptr::null_mut::<fn(bool)>() as *mut dyn FnMut(bool),
            });
            let prev = unsafe {
                SetWindowLongPtrW(handle, GWLP_WNDPROC, live_wndproc as *const () as isize)
            };
            state.prev_proc = prev;
            SUBCLASS.with(|cell| cell.set(&mut *state as *mut SubclassState));
            Self { state }
        }
    }

    impl Drop for LiveSubclass {
        fn drop(&mut self) {
            unsafe {
                KillTimer(self.state.hwnd, LIVE_TIMER_ID);
                if self.state.prev_proc != 0 {
                    SetWindowLongPtrW(self.state.hwnd, GWLP_WNDPROC, self.state.prev_proc);
                }
                if !self.state.bg_brush.is_null() {
                    DeleteObject(self.state.bg_brush);
                }
            }
            SUBCLASS.with(|cell| {
                if cell.get() == (&mut *self.state as *mut SubclassState) {
                    cell.set(ptr::null_mut());
                }
            });
        }
    }

    pub(in crate::commands::play) fn poll_events(
        window: &mut Window,
        on_live: &mut dyn FnMut(bool),
    ) {
        let state_ptr = SUBCLASS.with(Cell::get);
        if state_ptr.is_null() {
            window.update();
            return;
        }
        struct Reset(*mut SubclassState);
        impl Drop for Reset {
            fn drop(&mut self) {
                unsafe {
                    (*self.0).callback = ptr::null_mut::<fn(bool)>() as *mut dyn FnMut(bool);
                }
            }
        }
        unsafe {
            // Erase lifetime only for the duration of `window.update()`; Reset clears it on exit.
            (*state_ptr).callback =
                std::mem::transmute::<*mut dyn FnMut(bool), *mut (dyn FnMut(bool) + 'static)>(
                    on_live as *mut dyn FnMut(bool),
                );
        }
        let _reset = Reset(state_ptr);
        window.update();
        if let Some(panic) = unsafe { (*state_ptr).callback_error.take() } {
            std::panic::resume_unwind(panic);
        }
    }

    pub(super) fn animations_enabled() -> bool {
        let mut enabled = 1;
        unsafe { SystemParametersInfoW(0x1042, 0, &mut enabled, 0) };
        enabled != 0
    }

    pub(in crate::commands::play) fn prepare() {
        // Per-monitor aware v2 gives the swapchain and mouse the same physical client pixels.
        unsafe {
            SetThreadDpiAwarenessContext(-4_isize as Handle);
        }
    }

    pub(in crate::commands::play) fn composition_hz() -> std::io::Result<f64> {
        #[link(name = "dwmapi")]
        unsafe extern "system" {
            fn DwmFlush() -> i32;
        }
        let started = std::time::Instant::now();
        let interval = std::time::Duration::from_millis(1500);
        let mut frames = 0;
        loop {
            let result = unsafe { DwmFlush() };
            if result < 0 {
                return Err(std::io::Error::other(format!("DwmFlush returned {result:#x}")));
            }
            frames += 1;
            let elapsed = started.elapsed();
            if elapsed >= interval {
                return Ok(f64::from(frames) / elapsed.as_secs_f64());
            }
        }
    }

    pub(in crate::commands::play) fn client_size_hwnd(hwnd: Hwnd) -> (usize, usize) {
        let mut rect = Rect::default();
        if unsafe { GetClientRect(hwnd.raw(), &mut rect) } != 0 {
            (
                (rect.right - rect.left).max(0) as usize,
                (rect.bottom - rect.top).max(0) as usize,
            )
        } else {
            (0, 0)
        }
    }

    pub(in crate::commands::play) fn client_size(window: &Window) -> (usize, usize) {
        let size = client_size_hwnd(hwnd(window));
        if size.0 > 0 && size.1 > 0 {
            size
        } else {
            window.get_size()
        }
    }

    pub(in crate::commands::play) fn scale_hwnd(hwnd: Hwnd) -> f32 {
        if option_env!("RENDOM_PLAY_IRIS_RASTER_PROOF") == Some("1") {
            return 1.0;
        }
        unsafe { GetDpiForWindow(hwnd.raw()).max(96) as f32 / 96.0 }
    }

    pub(in crate::commands::play) fn scale(window: &Window) -> f32 {
        scale_hwnd(hwnd(window))
    }

    pub(in crate::commands::play) fn set_title_hwnd(hwnd: Hwnd, title: &str) {
        let wide: Vec<u16> = title.encode_utf16().chain([0]).collect();
        unsafe {
            SetWindowTextW(hwnd.raw(), wide.as_ptr());
        }
    }

    pub(in crate::commands::play) fn screen() -> (usize, usize, f32) {
        unsafe {
            (
                GetSystemMetrics(0).max(1) as usize,
                GetSystemMetrics(1).max(1) as usize,
                GetDpiForSystem().max(96) as f32 / 96.0,
            )
        }
    }

    pub(super) fn capture(window: &Window, on: bool) {
        unsafe {
            if on {
                SetCapture(window.get_window_handle());
            } else {
                ReleaseCapture();
            }
        }
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(window: Handle) -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(kind: u32, storage: Handle) -> Handle;
        fn CloseClipboard() -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> Handle;
        fn GlobalLock(storage: Handle) -> Handle;
        fn GlobalUnlock(storage: Handle) -> i32;
        fn GlobalFree(storage: Handle) -> Handle;
    }

    pub(in crate::commands::play) fn clipboard(window: &Window, text: &str) -> bool {
        let data: Vec<u16> = text.encode_utf16().chain([0]).collect();
        unsafe {
            if OpenClipboard(window.get_window_handle()) == 0 {
                return false;
            }
            let storage = GlobalAlloc(2, data.len() * size_of::<u16>());
            let address = if storage.is_null() {
                storage
            } else {
                GlobalLock(storage)
            };
            let mut done = false;
            if !address.is_null() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), address.cast(), data.len());
                GlobalUnlock(storage);
                done = EmptyClipboard() != 0 && !SetClipboardData(13, storage).is_null();
            }
            if !done && !storage.is_null() {
                GlobalFree(storage);
            }
            CloseClipboard();
            done
        }
    }

    #[derive(Default)]
    pub(super) struct Display(Option<(i32, Rect)>);

    impl Display {
        pub fn is_fullscreen(&self) -> bool {
            self.0.is_some()
        }

        pub fn toggle(&mut self, window: &Window) {
            let handle = window.get_window_handle();
            unsafe {
                let (style, rect) = if let Some(saved) = self.0.take() {
                    saved
                } else {
                    let mut bounds = Rect::default();
                    let mut monitor = Monitor {
                        size: size_of::<Monitor>() as u32,
                        monitor: Rect::default(),
                        work: Rect::default(),
                        flags: 0,
                    };
                    if GetWindowRect(handle, &mut bounds) == 0
                        || GetMonitorInfoW(MonitorFromWindow(handle, 2), &mut monitor) == 0
                    {
                        return;
                    }
                    if option_env!("RENDOM_PLAY_IRIS_RASTER_PROOF") == Some("1") {
                        monitor.monitor.right = monitor.monitor.left + 1600;
                        monitor.monitor.bottom = monitor.monitor.top + 900;
                    }
                    let style = GetWindowLongW(handle, GWL_STYLE);
                    self.0 = Some((style, bounds));
                    (style & !OVERLAPPED, monitor.monitor)
                };
                SetWindowLongW(handle, GWL_STYLE, style);
                SetWindowPos(
                    handle,
                    std::ptr::null_mut(),
                    rect.left,
                    rect.top,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    UPDATE,
                );
            }
        }
    }
}

#[cfg(not(windows))]
mod native {
    pub(super) fn animations_enabled() -> bool {
        true
    }
    pub(super) fn posted_mouse() -> Option<((f32, f32), bool)> {
        None
    }
    pub(super) fn take_left_press() -> Option<(f32, f32)> {
        None
    }

    use minifb::Window;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in crate::commands::play) struct Hwnd;

    pub(in crate::commands::play) struct LiveSubclass;
    impl LiveSubclass {
        pub(in crate::commands::play) fn install(_: &Window) -> Self {
            Self
        }
    }
    pub(in crate::commands::play) fn hwnd(_: &Window) -> Hwnd {
        Hwnd
    }
    pub(in crate::commands::play) fn hide(_: &Window) {}
    pub(in crate::commands::play) fn poll_events(window: &mut Window, _: &mut dyn FnMut(bool)) {
        window.update();
    }
    pub(in crate::commands::play) fn prepare() {}
    pub(in crate::commands::play) fn composition_hz() -> std::io::Result<f64> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
    pub(in crate::commands::play) fn client_size_hwnd(_: Hwnd) -> (usize, usize) {
        (0, 0)
    }
    pub(in crate::commands::play) fn client_size(window: &Window) -> (usize, usize) {
        window.get_size()
    }
    pub(in crate::commands::play) fn scale_hwnd(_: Hwnd) -> f32 {
        1.0
    }
    pub(in crate::commands::play) fn scale(_: &Window) -> f32 {
        1.0
    }
    pub(in crate::commands::play) fn set_title_hwnd(_: Hwnd, _: &str) {}
    #[derive(Default)]
    pub(super) struct Display;
    pub(in crate::commands::play) fn screen() -> (usize, usize, f32) {
        (1920, 1080, 1.0)
    }
    pub(super) fn capture(_: &Window, _: bool) {}
    pub(in crate::commands::play) fn clipboard(_: &Window, _: &str) -> bool {
        false
    }
    impl Display {
        pub fn is_fullscreen(&self) -> bool {
            false
        }
        pub fn toggle(&mut self, _: &Window) {}
    }
}
