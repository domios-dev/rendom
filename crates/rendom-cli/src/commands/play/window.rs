use super::camera::{self, Motion};
use super::gizmo::{Drag as GizmoDrag, Event as GizmoEvent, Gizmo, Handle, Mode};
use super::range::Range;
use super::timeline::{Choice, Inspector, InspectorAction, Layout, Menu, Transport};
use super::{PlayClock, ShotSpan};
use minifb::{CursorStyle, Key, KeyRepeat, MouseButton, MouseMode, Window};
use rendom_gpu::Viewport;
use std::time::{Duration, Instant};

pub(super) const HELP: &str =
    "Space play/pause · ←/→ step · Wheel zoom · C camera · F focus · F11 fullscreen";

pub(super) struct Input {
    mouse: Option<(f32, f32)>,
    last_move: Instant,
    mouse_down: bool,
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
    repeat_at: Option<Instant>,
    pub menu: Option<Menu>,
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
    pub edit: Option<super::edit::Action>,
    pub gizmo: Option<GizmoEvent>,
    pub owner: bool,
}

impl Input {
    pub fn new(now: Instant) -> Self {
        Self {
            mouse: None,
            last_move: now,
            mouse_down: false,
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
            repeat_at: None,
            menu: None,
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

    pub fn gizmo_active(&self, gizmo: &Gizmo) -> Option<Handle> {
        self.gizmo_drag
            .as_ref()
            .map(|drag| drag.handle)
            .or_else(|| self.mouse.and_then(|(x, y)| gizmo.hit([x, y])))
    }

    pub fn poll(
        &mut self,
        window: &mut Window,
        clock: &mut PlayClock,
        span: &ShotSpan,
        aspect: [u32; 2],
        fluid: bool,
        pinned: bool,
        displayed_frame: u32,
        picture_size: [u32; 2],
        gizmo: Option<&Gizmo>,
        inspector: Option<Inspector>,
        free: bool,
        now: Instant,
    ) -> Change {
        let keys = window.get_keys_pressed(KeyRepeat::Yes);
        let once = |key| window.is_key_pressed(key, KeyRepeat::No);
        let mut change = Change {
            quit: !window.is_open() || super::play_stop_requested(),
            seek: false,
            scrubbing: false,
            cancel_clean: !keys.is_empty(),
            redraw: !keys.is_empty(),
            selection: None,
            camera: None,
            motion: Motion::default(),
            pick: None,
            edit: None,
            gizmo: None,
            owner: !keys.is_empty(),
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
            change.camera = Some(if ctrl {
                CameraAction::Copy
            } else {
                CameraAction::Toggle
            });
        }
        if once(Key::Escape) {
            if self.menu.take().is_none() {
                if self.fullscreen() {
                    self.full(window, false);
                } else if free {
                    change.camera = Some(CameraAction::Film);
                }
            }
            self.help = false;
        }
        if once(Key::H) {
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
        if keys.contains(&Key::Up) || keys.contains(&Key::Down) {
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
        let mouse = window
            .get_unscaled_mouse_pos(MouseMode::Pass)
            .filter(|_| window.is_active());
        let down = window.get_mouse_down(MouseButton::Left) && window.is_active();
        if mouse != self.mouse {
            self.last_move = now;
        }
        let visible = self.opacity(clock.is_paused(), pinned || free, now) != 0;
        let size = window.get_size();
        let scale = scale(window);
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
                && !Layout::new(size, scale)
                    .is_some_and(|layout| mouse.is_some_and(|(x, y)| layout.over_timeline(x, y)))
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
        let layout = Layout::new(size, scale);
        let middle = window.get_mouse_down(MouseButton::Middle) && window.is_active();
        // minifb's Win32 backend reports one wheel notch (120 units) as 12.0.
        let scroll = window.get_scroll_wheel().map_or(0.0, |(_, y)| y / 12.0);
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
                    .and_then(|layout| layout.click(x, y, self.menu, aspect, fluid))
            })
            .filter(|choice| *choice != Choice::Dismiss);
        let ruler = self.dragging
            || self.navigation.is_some()
            || self.loop_edge.is_some()
            || (visible
                && mouse
                    .zip(layout)
                    .is_some_and(|((x, y), layout)| layout.hit(x, y)));
        window.set_cursor_style(if ruler {
            CursorStyle::ResizeLeftRight
        } else if self.panning {
            CursorStyle::ClosedHand
        } else if self.gizmo_drag.is_some() {
            CursorStyle::ClosedHand
        } else if hover.is_some()
            || mouse.is_some_and(|(x, y)| {
                gizmo.is_some_and(|item| item.hit([x, y]).is_some())
                    || inspector.is_some_and(|panel| panel.hit(x, y).is_some())
            })
        {
            CursorStyle::OpenHand
        } else {
            CursorStyle::Arrow
        });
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
        if let Some((x, y)) = mouse {
            if down && !self.mouse_down && !orbiting {
                let click = layout
                    .filter(|_| visible)
                    .and_then(|layout| layout.click(x, y, self.menu, aspect, fluid));
                self.pressed = click.filter(|choice| *choice != Choice::Dismiss);
                change.redraw = true;
                change.cancel_clean = true;
                match click {
                    Some(Choice::Transport(button)) => {
                        transport = Some(button);
                        self.menu = None;
                        if matches!(button, Transport::Back | Transport::Forward) {
                            self.repeat_at = Some(now + Duration::from_millis(300));
                        }
                    }
                    Some(Choice::Menu(menu)) => {
                        self.menu = (self.menu != Some(menu)).then_some(menu)
                    }
                    Some(Choice::Pixels) => {
                        self.set_pixels(!self.pixels());
                        self.menu = None;
                    }
                    Some(Choice::Camera(on)) => {
                        change.camera = Some(if on {
                            CameraAction::Free
                        } else {
                            CameraAction::Film
                        });
                    }
                    Some(Choice::Fullscreen) => {
                        self.full(window, !self.fullscreen());
                        self.menu = None;
                    }
                    Some(Choice::Dismiss) => self.menu = None,
                    Some(selection) => {
                        self.menu = None;
                        change.selection = Some(selection);
                    }
                    None if layout.is_some_and(|layout| layout.over_navigator(x, y)) => {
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
                    None if inspector.is_some_and(|panel| panel.contains(x, y)) => {
                        match inspector.and_then(|panel| panel.hit(x, y)) {
                            Some(InspectorAction::Mode(mode)) => {
                                self.set_gizmo_mode(mode);
                                change.redraw = true;
                            }
                            Some(InspectorAction::Edit(action)) => change.edit = Some(action),
                            None => (),
                        }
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
                    None if self.pixels && y < size.1.saturating_sub(reserve) as f32 => {
                        self.panning = true;
                        native::capture(window, true);
                    }
                    None => {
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
            self.repeat_at = None;
            self.pressed = None;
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

pub(super) use native::{clipboard, prepare, scale, screen};

#[cfg(windows)]
mod native {
    use minifb::Window;
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const GWL_STYLE: i32 = -16;
    const OVERLAPPED: i32 = 0x00cf0000;
    const UPDATE: u32 = 0x0020 | 0x0004 | 0x0010;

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
        fn SystemParametersInfoW(action: u32, param: u32, value: *mut i32, flags: u32) -> i32;
        fn GetDpiForSystem() -> u32;
        fn GetSystemMetrics(index: i32) -> i32;
        fn SetCapture(window: Handle) -> Handle;
        fn ReleaseCapture() -> i32;
        fn GetWindowRect(window: Handle, rect: *mut Rect) -> i32;
        fn GetWindowLongW(window: Handle, index: i32) -> i32;
        fn SetWindowLongW(window: Handle, index: i32, value: i32) -> i32;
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

    pub(in crate::commands::play) fn scale(window: &Window) -> f32 {
        if option_env!("RENDOM_PLAY_IRIS_RASTER_PROOF") == Some("1") {
            return 1.0;
        }
        unsafe { GetDpiForWindow(window.get_window_handle()).max(96) as f32 / 96.0 }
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

    use minifb::Window;

    pub(in crate::commands::play) fn prepare() {}
    pub(in crate::commands::play) fn scale(_: &Window) -> f32 {
        1.0
    }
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
