use super::ShotSpan;
use rendom_core::Error;
use rendom_gpu::{Buffer, Device, Format, Image, ImageDesc, Memory, Overlay};
use rendom_render::Quality;
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::Typeface;

const BG: [u8; 3] = [0x1b, 0x1c, 0x1f];
const RULER: [u8; 3] = [0x23, 0x25, 0x29];
const TICK: [u8; 3] = [0x4a, 0x4d, 0x54];
const TEXT: [u8; 3] = [0xc9, 0xcc, 0xd1];
const DIM: [u8; 3] = [0x7e, 0x83, 0x8c];
const ACCENT: [u8; 3] = [0xf2, 0xa5, 0x41];
const HOT: [u8; 3] = [0x2d, 0x30, 0x35];
const RANGE: [u8; 3] = [0x49, 0x3c, 0x2d];

pub(super) const ROW_HEIGHT: f32 = 44.0;
const QUALITIES: [&str; 3] = [Quality::FAST, Quality::DEFAULT, Quality::FILM];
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
    Camera,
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

#[derive(Default)]
struct Surface {
    image: Option<(Image, Buffer)>,
    rgba: Vec<u8>,
}

pub(super) struct Timeline {
    row: Surface,
    note: Surface,
    popup: Surface,
    top: Surface,
    badge: Surface,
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
            badge: Surface::default(),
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
    pub visible: bool,
    pub loop_range: Option<(u32, u32)>,
    pub help: Option<&'a str>,
    pub status: Option<&'a str>,
    pub details: bool,
    pub free_badge: Option<&'a str>,
    pub controls: Controls<'a>,
}

pub(super) struct Controls<'a> {
    pub selected: &'a str,
    pub resolution: [u32; 2],
    pub pixels: bool,
    pub fullscreen: bool,
    pub view: rendom_render::View,
    pub fast: bool,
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
}

impl Layout {
    pub fn new(size: (usize, usize), scale: f32) -> Option<Self> {
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let height = px(ROW_HEIGHT);
        let compact = width < px(550.0);
        let left = px(if compact { 184.0 } else { 238.0 });
        let right = width - px(if compact { 181.0 } else { 255.0 });
        (left + px(22.0) < right && size.1 >= height as usize).then_some(Self {
            width,
            top: size.1 as i32 - height,
            height,
            scale,
            left,
            right,
        })
    }

    fn px(self, value: f32) -> i32 {
        (value * self.scale).round() as i32
    }

    pub fn reserved(size: (usize, usize), scale: f32) -> u32 {
        Self::new(size, scale).map_or(0, |layout| layout.height as u32)
    }

    fn compact(self) -> bool {
        self.width < self.px(550.0)
    }

    fn transport(self) -> [(i32, i32); 5] {
        let units = if self.compact() {
            [
                (3.0, 17.0),
                (20.0, 17.0),
                (37.0, 25.0),
                (62.0, 17.0),
                (79.0, 17.0),
            ]
        } else {
            [
                (7.0, 23.0),
                (30.0, 23.0),
                (53.0, 30.0),
                (83.0, 23.0),
                (106.0, 23.0),
            ]
        };
        units.map(|(x, w)| (self.px(x), self.px(w)))
    }

    fn controls(self) -> [(i32, i32); 4] {
        let widths = if self.compact() {
            [42.0, 63.0, 31.0, 23.0]
        } else {
            [64.0, 91.0, 42.0, 30.0]
        };
        let mut x = self.right + self.px(6.0);
        widths.map(|width| {
            let item = (x, self.px(width));
            x += item.1 + self.px(3.0);
            item
        })
    }

    fn top_group(self) -> (i32, i32, i32, i32) {
        let w = self.px(174.0);
        (
            self.width - w - self.px(12.0),
            self.px(12.0),
            w,
            self.px(28.0),
        )
    }

    fn box_for(self, menu: Menu) -> (i32, i32) {
        if menu == Menu::View {
            return (self.top_group().0, self.px(66.0));
        }
        self.controls()[match menu {
            Menu::Quality => 0,
            Menu::Resolution => 1,
            Menu::View => unreachable!(),
        }]
    }

    fn popup_shape(self, menu: Menu) -> (i32, i32, i32, i32) {
        let (x, width) = self.box_for(menu);
        if menu == Menu::View {
            return (
                x,
                self.px(44.0),
                self.px(140.0),
                self.px(30.0) * options(menu) as i32,
            );
        }
        let height = (self.px(ROW_HEIGHT) * options(menu) as i32).min(self.top);
        (x, self.top - height, width.max(self.px(80.0)), height)
    }

    pub fn click(self, x: f32, y: f32, menu: Option<Menu>, aspect: [u32; 2]) -> Option<Choice> {
        let (x, y) = (x as i32, y as i32);
        let (tx, ty, tw, th) = self.top_group();
        if (ty..ty + th).contains(&y) && (tx..tx + tw).contains(&x) {
            return Some(if x < tx + self.px(66.0) {
                Choice::Menu(Menu::View)
            } else {
                Choice::Camera
            });
        }
        if menu == Some(Menu::View) {
            let (left, top, width, height) = self.popup_shape(Menu::View);
            if (top..top + height).contains(&y) && (left..left + width).contains(&x) {
                let item = ((y - top) / self.px(30.0)) as usize;
                return rendom_render::View::ALL
                    .get(item)
                    .copied()
                    .map(Choice::View);
            }
        }
        let contains = |(left, width)| (left..left + width).contains(&x);
        if (self.top..self.top + self.height).contains(&y) {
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
        let menu = menu?;
        let (left, top, width, _) = self.popup_shape(menu);
        if (top..self.top).contains(&y) && contains((left, width)) {
            let index = ((y - top) / self.px(ROW_HEIGHT)) as usize;
            return match menu {
                Menu::Quality => QUALITIES.get(index).map(|name| Choice::Quality(name)),
                Menu::View => None,
                Menu::Resolution => RESOLUTIONS
                    .get(index)
                    .copied()
                    .filter(|&size| same_shape(size, aspect))
                    .map(Choice::Resolution),
            };
        }
        Some(Choice::Dismiss)
    }

    pub fn hit(&self, x: f32, y: f32) -> bool {
        x >= self.left as f32 - 4.0
            && x <= self.right as f32 + 4.0
            && y >= (self.top + self.px(6.0)) as f32
            && y < (self.top + self.px(38.0)) as f32
    }

    pub fn frame_at(&self, x: f32, span: &ShotSpan) -> u32 {
        let fraction =
            ((x as f64 - f64::from(self.left)) / f64::from(self.right - self.left)).clamp(0.0, 1.0);
        span.start_frame + (fraction * f64::from(span.len() - 1)).round() as u32
    }

    fn x_at(&self, frame: u32, span: &ShotSpan) -> i32 {
        let offset = frame.saturating_sub(span.start_frame).min(span.len() - 1);
        self.left
            + (f64::from(self.right - self.left) * f64::from(offset)
                / f64::from((span.len() - 1).max(1)))
            .round() as i32
    }
}

fn rounded(canvas: &mut Canvas, x: i32, y: i32, w: i32, h: i32, r: i32, colour: [u8; 3]) {
    let r = r.min(w / 2).min(h / 2).max(0);
    for dy in 0..h {
        let offset = (r - dy.min(h - dy - 1)).max(0);
        let inset = r - ((r * r - offset * offset) as f32).sqrt().round() as i32;
        canvas.fill_rect(x + inset, y + dy, w - inset * 2, 1, colour);
    }
}

fn triangle(canvas: &mut Canvas, x: i32, y: i32, r: i32, right: bool, colour: [u8; 3]) {
    for dy in -r..=r {
        let width = (r - dy.abs()).max(0) + 1;
        let left = if right {
            x - r / 2
        } else {
            x + r / 2 - width + 1
        };
        canvas.fill_rect(left, y + dy, width, 1, colour);
    }
}

fn paint_transport(canvas: &mut Canvas, layout: Layout, view: &View<'_>) {
    let px = |u| layout.px(u);
    for ((x, width), button) in layout.transport().into_iter().zip(TRANSPORT) {
        let action = Some(Choice::Transport(button));
        if view.controls.hovered == action || view.controls.pressed == action {
            let colour = if view.controls.pressed == action {
                TICK
            } else {
                HOT
            };
            rounded(canvas, x, px(8.0), width, px(28.0), px(4.0), colour);
        }
        let centre = x + width / 2;
        let mid = px(22.0);
        let thin = px(1.0).max(1);
        match button {
            Transport::Play if !view.paused => {
                for shift in [-4.0, 2.0] {
                    canvas.fill_rect(centre + px(shift), mid - px(6.0), px(3.0), px(12.0), ACCENT);
                }
            }
            Transport::Play => triangle(canvas, centre, mid, px(7.0), true, ACCENT),
            other => {
                let right = matches!(other, Transport::Forward | Transport::End);
                triangle(canvas, centre, mid, px(5.0), right, TEXT);
                if matches!(other, Transport::Start | Transport::End) {
                    let x = if right {
                        centre + px(5.0)
                    } else {
                        centre - px(6.0)
                    };
                    canvas.fill_rect(x, mid - px(5.0), thin, px(10.0), TEXT);
                }
            }
        }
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

fn paint_ruler(font: &Typeface, canvas: &mut Canvas, layout: Layout, view: &View<'_>) {
    let px = |u| layout.px(u);
    let span = view.span;
    let x_at = |frame| layout.x_at(frame, span);
    let left = layout.left;
    let right = layout.right;
    rounded(
        canvas,
        left,
        px(11.0),
        right - left + 1,
        px(22.0),
        px(4.0),
        RULER,
    );
    if let Some((first, last)) = view.loop_range {
        canvas.fill_rect(
            x_at(first),
            px(12.0),
            (x_at(last) - x_at(first) + 1).max(1),
            px(20.0),
            RANGE,
        );
    }
    let per_frame = f64::from(right - left) / f64::from((span.len() - 1).max(1));
    let per_second = per_frame * span.fps;
    if per_frame >= f64::from(px(4.0)) {
        for frame in span.start_frame..span.end_frame {
            canvas.fill_rect(x_at(frame), px(29.0), 1, px(3.0), TICK);
        }
    }
    let second_first = (f64::from(span.start_frame) / span.fps).ceil() as u64;
    let second_last = (f64::from(span.end_frame - 1) / span.fps).floor() as u64;
    let label_spacing = (f64::from(px(52.0)) / per_second.max(0.01)).ceil() as u64;
    let tick_every = ((f64::from(px(6.0)) / per_second.max(0.01)).ceil() as u64).max(1);
    let label_every = label_spacing.max(tick_every).next_power_of_two();
    let first_tick = second_first.div_ceil(tick_every) * tick_every;
    for second in (first_tick..=second_last).step_by(tick_every as usize) {
        let x = x_at((second as f64 * span.fps).round() as u32);
        let label_here = second % label_every < tick_every;
        canvas.fill_rect(
            x,
            px(if label_here { 25.0 } else { 28.0 }),
            1,
            px(6.0),
            TICK,
        );
        if label_here {
            let label = if second >= 60 {
                format!("{}:{:02}", second / 60, second % 60)
            } else {
                format!("{second}")
            };
            if x + px(30.0) < right {
                font.draw(
                    canvas,
                    x + px(3.0),
                    px(11.0),
                    &label,
                    10.0 * layout.scale,
                    DIM,
                );
            }
        }
    }
    if span.cuts.len() > 1 {
        let mut last_label = left;
        for cut in &span.cuts {
            let x = x_at(cut.first);
            canvas.fill_rect(x, px(12.0), 1, px(20.0), DIM);
            let name = &cut.name;
            let width = font.measure(name, 10.0 * layout.scale).0 as i32;
            if view.help.is_none() && x >= last_label && x + width + px(6.0) < right {
                canvas.fill_rect(x + px(2.0), px(12.0), width + px(3.0), px(12.0), RULER);
                font.draw(
                    canvas,
                    x + px(4.0),
                    px(11.0),
                    name,
                    10.0 * layout.scale,
                    TEXT,
                );
                last_label = x + width + px(12.0);
            }
        }
    }
    let cursor = x_at(view.cursor_frame);
    let handle = px(11.0);
    rounded(
        canvas,
        cursor - handle / 2,
        px(6.0),
        handle,
        px(8.0),
        px(3.0),
        ACCENT,
    );
    canvas.fill_rect(cursor, px(12.0), px(1.0).max(1), px(21.0), ACCENT);
}

impl Timeline {
    pub fn draw(
        &mut self,
        gpu: &Device,
        size: (usize, usize),
        scale: f32,
        view: View<'_>,
    ) -> Result<Vec<Overlay<'_>>, Error> {
        let Some(layout) = Layout::new(size, scale) else {
            return Ok(Vec::new());
        };
        let px = |value| layout.px(value);
        let font = &self.font;
        let mut overlays = Vec::with_capacity(5);
        if view.visible {
            let mut canvas = Canvas::new(size.0 as u32, layout.height as u32, BG)?;
            paint_transport(&mut canvas, layout, &view);
            let sec = (f64::from(view.frame) / view.span.fps).floor() as u64;
            let sub = view
                .frame
                .saturating_sub((sec as f64 * view.span.fps).ceil() as u32);
            let tc = format!("{:02}:{:02}:{sub:02}", sec / 60, sec % 60);
            let x = px(if layout.compact() { 99.0 } else { 138.0 });
            let font_size = if layout.compact() { 11.0 } else { 13.0 } * scale;
            let end = tabular(font, &mut canvas, x, px(13.0), &tc, font_size, DIM);
            tabular(
                font,
                &mut canvas,
                end + px(8.0),
                px(13.0),
                &view.frame.to_string(),
                font_size,
                TEXT,
            );
            paint_ruler(font, &mut canvas, layout, &view);
            let [w, h] = view.controls.resolution;
            let quality = view.controls.selected;
            let captions = [
                quality.into(),
                format!("{w}×{h}"),
                if view.controls.pixels {
                    "1:1".into()
                } else {
                    "Fit".into()
                },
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
                let choice = Some(choices[index]);
                let selected = match choices[index] {
                    Choice::Menu(menu) => view.controls.menu == Some(menu),
                    Choice::Pixels => view.controls.pixels,
                    Choice::Fullscreen => view.controls.fullscreen,
                    _ => false,
                };
                if view.controls.hovered == choice || view.controls.pressed == choice || selected {
                    rounded(&mut canvas, x, px(8.0), width, px(28.0), px(4.0), HOT);
                }
                let colour = if selected { ACCENT } else { TEXT };
                if index < 3 {
                    let font_size = if layout.compact() { 10.0 } else { 12.0 } * scale;
                    font.draw(&mut canvas, x + px(5.0), px(13.0), &text, font_size, colour);
                    if index < 2 {
                        let caret = x + width - px(12.0);
                        for (row, len) in [9, 7, 5, 3, 1].into_iter().enumerate() {
                            canvas.fill_rect(
                                caret + row as i32,
                                px(21.0) + row as i32,
                                len,
                                1,
                                DIM,
                            );
                        }
                    }
                } else {
                    let mid = x + width / 2;
                    let arm = px(4.0);
                    for sx in [-1, 1] {
                        for sy in [-1, 1] {
                            let ox = mid + sx * px(6.0);
                            let oy = px(22.0) + sy * px(5.0);
                            canvas.fill_rect(
                                if sx < 0 { ox } else { ox - arm + 1 },
                                oy,
                                arm,
                                1,
                                colour,
                            );
                            canvas.fill_rect(
                                ox,
                                if sy < 0 { oy } else { oy - arm + 1 },
                                1,
                                arm,
                                colour,
                            );
                        }
                    }
                }
            }
            overlays.push(Overlay {
                image: self.row.upload(gpu, canvas)?,
                at: (0, layout.top as u32),
            });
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
            .or_else(|| (view.details || view.refining).then(detail));
        if let Some(message) = message {
            let height = px(25.0);
            let fit = (size.0 as i32 - px(24.0)).max(1);
            let width = (font.measure(&message, 12.0 * scale).0 as i32 + px(22.0)).min(fit);
            let mut canvas = Canvas::new(width as u32, height as u32, BG)?;
            if view.refining {
                rounded(
                    &mut canvas,
                    px(8.0),
                    px(10.0),
                    px(5.0),
                    px(5.0),
                    px(2.0),
                    ACCENT,
                );
            }
            let left = px(if view.refining { 17.0 } else { 9.0 });
            let text_width = font.measure(&message, 12.0 * scale).0 as f32;
            let font_size = if view.help.is_some() {
                12.0 * scale * ((width - left - 1) as f32 / text_width.max(1.0)).clamp(0.1, 1.0)
            } else {
                12.0 * scale
            };
            font.draw(&mut canvas, left, px(5.0), &message, font_size, TEXT);
            let at = (
                px(8.0) as u32,
                (layout.top - height - px(7.0)).max(0) as u32,
            );
            overlays.push(Overlay {
                image: self.note.upload(gpu, canvas)?,
                at,
            });
        }

        if view.visible || view.free_badge.is_some() {
            let (x, y, width, height) = layout.top_group();
            let mut canvas = Canvas::new(width as u32, height as u32, BG)?;
            let mode = view.controls.view.name();
            font.draw(&mut canvas, px(8.0), px(6.0), mode, 13.0 * scale, TEXT);
            for (row, len) in [7, 5, 3, 1].into_iter().enumerate() {
                canvas.fill_rect(px(50.0) + row as i32, px(13.0) + row as i32, len, 1, DIM);
            }
            font.draw(
                &mut canvas,
                px(70.0),
                px(6.0),
                if view.free_badge.is_some() {
                    "Free camera"
                } else {
                    "Film camera"
                },
                13.0 * scale,
                if view.free_badge.is_some() {
                    ACCENT
                } else {
                    TEXT
                },
            );
            overlays.push(Overlay {
                image: self.top.upload(gpu, canvas)?,
                at: (x.max(0) as u32, y as u32),
            });
        }
        if let Some(badge) = view.free_badge {
            let w = font.measure(badge, 12.0 * scale).0 + px(18.0) as u32;
            let mut canvas = Canvas::new(w, px(26.0) as u32, BG)?;
            font.draw(&mut canvas, px(9.0), px(5.0), badge, 12.0 * scale, TEXT);
            overlays.push(Overlay {
                image: self.badge.upload(gpu, canvas)?,
                at: (px(12.0) as u32, px(12.0) as u32),
            });
        }

        if let Some(menu) = view.controls.menu {
            let (x, top, width, height) = layout.popup_shape(menu);
            if height > 0 {
                let mut canvas = Canvas::new(width as u32, height as u32, BG)?;
                let mut row =
                    |index: usize, label: &str, action: Choice, selected: bool, enabled: bool| {
                        let height = if menu == Menu::View { 30.0 } else { ROW_HEIGHT };
                        let y = px(height) * index as i32;
                        if view.controls.hovered == Some(action) {
                            rounded(
                                &mut canvas,
                                px(2.0),
                                y + px(3.0),
                                width - px(4.0),
                                px(height - 6.0),
                                px(4.0),
                                HOT,
                            );
                        }
                        let color = if selected {
                            ACCENT
                        } else if enabled {
                            TEXT
                        } else {
                            DIM
                        };
                        font.draw(
                            &mut canvas,
                            px(8.0),
                            y + px(if menu == Menu::View { 6.0 } else { 13.0 }),
                            label,
                            13.0 * scale,
                            color,
                        );
                    };
                match menu {
                    Menu::Quality => {
                        for (i, name) in QUALITIES.into_iter().enumerate() {
                            row(
                                i,
                                name,
                                Choice::Quality(name),
                                name == view.controls.selected,
                                true,
                            );
                        }
                    }
                    Menu::View => {
                        for (i, view_mode) in rendom_render::View::ALL.into_iter().enumerate() {
                            let available =
                                super::player::available_view(view_mode, view.controls.fast);
                            let name = if available {
                                view_mode.name().to_owned()
                            } else {
                                format!("{} · unavailable", view_mode.name())
                            };
                            row(
                                i,
                                &name,
                                Choice::View(view_mode),
                                view_mode == view.controls.view,
                                available,
                            );
                        }
                    }
                    Menu::Resolution => {
                        for (i, size @ [w, h]) in RESOLUTIONS.into_iter().enumerate() {
                            row(
                                i,
                                &format!("{w}×{h}"),
                                Choice::Resolution(size),
                                size == view.controls.resolution,
                                same_shape(size, view.controls.resolution),
                            );
                        }
                    }
                }
                overlays.push(Overlay {
                    image: self.popup.upload(gpu, canvas)?,
                    at: (x as u32, top as u32),
                });
            }
        }
        Ok(overlays)
    }
}

impl Surface {
    fn upload(&mut self, gpu: &Device, canvas: Canvas) -> Result<&Image, Error> {
        let desc = ImageDesc::new(canvas.width(), canvas.height(), Format::Rgba8);
        let pixels = canvas.into_image()?;
        let mut next = Vec::with_capacity(desc.bytes() as usize);
        for &[r, g, b] in pixels
            .pixels()
            .as_u8()
            .expect("RGB8 canvas")
            .as_chunks::<3>()
            .0
        {
            next.extend_from_slice(&[r, g, b, 255]);
        }
        if self.rgba == next
            && self
                .image
                .as_ref()
                .is_some_and(|(image, _)| image.desc() == desc)
        {
            return Ok(&self.image.as_ref().expect("unchanged panel").0);
        }
        self.rgba = next;
        let card_error = rendom_render::error::of_card;
        if self
            .image
            .as_ref()
            .is_none_or(|(image, _)| image.desc() != desc)
        {
            self.image = Some((
                gpu.image("play controls", desc).map_err(card_error)?,
                gpu.buffer("play control pixels", desc.bytes(), Memory::Device)
                    .map_err(card_error)?,
            ));
        }
        let (image, buffer) = self.image.as_ref().expect("timeline surface");
        let mut commands = gpu.commands().map_err(card_error)?;
        commands.upload(buffer, 0, &self.rgba).map_err(card_error)?;
        commands
            .copy_buffer_to_image(buffer, image)
            .map_err(card_error)?;
        gpu.submit(commands).map_err(card_error)?;
        Ok(image)
    }
}
