use super::{PlayClock, ShotSpan, timeline};
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Window};
use std::time::{Duration, Instant};

pub(super) const HELP: &str = "Space play/pause   ←/→ frame   ↑/↓ second   Home/End range   I/O loop (Shift clear)   [/] cuts   F full   H hide   Q/Esc close";

pub(super) struct Input {
    mouse: Option<(f32, f32)>,
    last_move: Instant,
    mouse_down: bool,
    dragging: bool,
    hidden: bool,
    pub help: bool,
    display: native::Display,
}

pub(super) struct Change {
    pub quit: bool,
    pub seek: bool,
    pub cancel_clean: bool,
    pub redraw: bool,
}

impl Input {
    pub fn new(now: Instant) -> Self {
        Self {
            mouse: None,
            last_move: now,
            mouse_down: false,
            dragging: false,
            hidden: false,
            help: false,
            display: native::Display::default(),
        }
    }

    pub fn visible(&self, paused: bool, now: Instant) -> bool {
        !self.hidden
            && (self.help
                || paused
                || self.dragging
                || now - self.last_move < Duration::from_secs(2))
    }

    pub fn poll(
        &mut self,
        window: &Window,
        clock: &mut PlayClock,
        span: &ShotSpan,
        has_status: bool,
        now: Instant,
    ) -> Change {
        let keys = window.get_keys_pressed(KeyRepeat::Yes);
        let once = |key| window.is_key_pressed(key, KeyRepeat::No);
        let mut change = Change {
            quit: !window.is_open()
                || once(Key::Escape)
                || once(Key::Q)
                || super::play_stop_requested(),
            seek: false,
            cancel_clean: !keys.is_empty(),
            redraw: !keys.is_empty(),
        };
        if change.quit {
            return change;
        }
        let shift = window.is_key_down(Key::LeftShift) || window.is_key_down(Key::RightShift);
        if once(Key::Space) {
            clock.toggle_pause(now);
            self.last_move = now;
            change.seek = true;
        }
        if once(Key::H) {
            self.hidden = !self.hidden;
            self.help = false;
            self.last_move = now;
        }
        if once(Key::Slash) && shift {
            self.help = !self.help;
            if self.help {
                self.hidden = false;
            }
            self.last_move = now;
        }
        if once(Key::F) {
            self.display.toggle(window);
        }
        let mut target = None;
        for key in &keys {
            let frame = clock.current_frame();
            let second = span.fps.round() as i32;
            let delta = match key {
                Key::Left => -1,
                Key::Right => 1,
                Key::Up => second,
                Key::Down => -second,
                _ => continue,
            };
            let next = clock.step(delta);
            target = Some(span.playable(
                next,
                if delta > 0 {
                    next >= frame
                } else {
                    next > frame
                },
            ));
        }
        if once(Key::Home) || once(Key::R) {
            target = Some(clock.range().0);
        }
        if once(Key::End) {
            target = Some(clock.range().1);
        }
        if once(Key::I) {
            change.seek = true;
            let frame = clock.current_frame();
            let last = clock.out_point.map(|out| out.max(frame));
            clock.set_loop(
                (!shift).then_some(frame),
                if shift { clock.out_point } else { last },
                now,
            );
        }
        if once(Key::O) {
            change.seek = true;
            let frame = clock.current_frame();
            let first = clock.in_point.map(|start| start.min(frame));
            clock.set_loop(
                if shift { clock.in_point } else { first },
                (!shift).then_some(frame),
                now,
            );
        }
        if once(Key::LeftBracket) {
            target = span
                .cuts
                .iter()
                .rev()
                .find(|cut| cut.first < clock.current_frame())
                .or_else(|| span.cuts.last())
                .map(|cut| cut.first);
        }
        if once(Key::RightBracket) {
            target = span
                .cuts
                .iter()
                .find(|cut| cut.first > clock.current_frame())
                .or_else(|| span.cuts.first())
                .map(|cut| cut.first);
        }
        if once(Key::S)
            || once(Key::PageUp)
            || once(Key::PageDown)
            || once(Key::Tab)
            || once(Key::P)
        {
            let previous = (once(Key::S) && shift) || once(Key::PageUp) || once(Key::P);
            let hit = if previous {
                span.prev_strike(clock.current_frame())
            } else {
                span.next_strike(clock.current_frame())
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
        .position(once)
        {
            target = span.strikes.get(idx).map(|(_, frame)| *frame);
        }
        let mouse = window
            .get_unscaled_mouse_pos(MouseMode::Pass)
            .filter(|_| window.is_active());
        let down = window.get_mouse_down(MouseButton::Left) && window.is_active();
        if mouse != self.mouse {
            self.last_move = now;
        }
        let visible = self.visible(clock.is_paused(), now);
        let size = window.get_size();
        let scale = scale(window);
        if let Some((x, y)) = mouse {
            let layout = timeline::Layout::new(size, scale, self.help || has_status);
            if down
                && !self.mouse_down
                && visible
                && layout.as_ref().is_some_and(|layout| layout.hit(x, y))
            {
                self.dragging = true;
                clock.set_paused(true, now);
                change.redraw = true;
            }
            if self.dragging
                && down
                && let Some(layout) = layout
            {
                change.cancel_clean = true;
                let frame = layout.frame_at(x, span);
                if frame != clock.current_frame() || !self.mouse_down {
                    target = Some(span.playable(frame, frame >= clock.current_frame()));
                }
            }
        }
        if !down {
            self.dragging = false;
        }
        self.mouse = mouse;
        self.mouse_down = down;
        if let Some(frame) = target {
            clock.seek(span.playable(frame, true), now);
            self.last_move = now;
            change.seek = true;
        }
        change
    }
}

pub(super) use native::{prepare, scale};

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

    pub(in crate::commands::play) fn prepare() {
        // Per-monitor aware v2 gives the swapchain and mouse the same physical client pixels.
        unsafe {
            SetThreadDpiAwarenessContext(-4_isize as Handle);
        }
    }

    pub(in crate::commands::play) fn scale(window: &Window) -> f32 {
        unsafe { GetDpiForWindow(window.get_window_handle()).max(96) as f32 / 96.0 }
    }

    #[derive(Default)]
    pub(super) struct Display(Option<(i32, Rect)>);

    impl Display {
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
    use minifb::Window;

    pub(in crate::commands::play) fn prepare() {}
    pub(in crate::commands::play) fn scale(_: &Window) -> f32 {
        1.0
    }
    #[derive(Default)]
    pub(super) struct Display;
    impl Display {
        pub fn toggle(&mut self, _: &Window) {}
    }
}
