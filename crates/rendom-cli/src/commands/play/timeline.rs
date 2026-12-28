use super::ShotSpan;
use rendom_core::Error;
use rendom_gpu::{Buffer, Device, Format, Image, ImageDesc, Memory};
use rendom_render::Quality;
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::{draw_text, measure_text};

const BACKGROUND: [u8; 3] = [24, 28, 33];
const TEXT: [u8; 3] = [228, 233, 239];
const MUTED: [u8; 3] = [156, 169, 182];
const CURSOR: [u8; 3] = [255, 211, 140];
const OUTLINE: [u8; 3] = [72, 81, 92];
const CHIP: [u8; 3] = [43, 52, 62];
const DIM: [u8; 3] = [113, 123, 134];

const BASE_HEIGHT: f32 = 106.0;
const MENU_ROW: f32 = 23.0;
const QUALITIES: [&str; 3] = [Quality::FAST, Quality::DEFAULT, Quality::FILM];
const RESOLUTIONS: [[u32; 2]; 4] = [[960, 540], [1920, 1080], [3840, 2160], [1080, 1920]];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Menu {
    Quality,
    Resolution,
}

#[derive(Clone, Copy)]
pub(super) enum Choice {
    Menu(Menu),
    Quality(&'static str),
    Resolution([u32; 2]),
    Pixels,
    Dismiss,
}

fn options(menu: Menu) -> usize {
    match menu {
        Menu::Quality => QUALITIES.len(),
        Menu::Resolution => RESOLUTIONS.len(),
    }
}

pub(super) fn same_shape([w, h]: [u32; 2], [x, y]: [u32; 2]) -> bool {
    u64::from(w) * u64::from(y) == u64::from(h) * u64::from(x)
}

/// The playback picture stays on the GPU. Only the small timeline band is painted on the CPU.
#[derive(Default)]
pub(super) struct Timeline {
    surface: Option<(Image, Buffer)>,
    rgba: Vec<u8>,
}

pub(super) struct View<'a> {
    pub span: &'a ShotSpan,
    pub frame: u32,
    pub quality: &'a str,
    pub draw_ms: f64,
    pub paused: bool,
    pub refining: bool,
    pub visible: bool,
    pub loop_range: Option<(u32, u32)>,
    pub help: Option<&'a str>,
    pub status: Option<&'a str>,
    pub controls: Controls<'a>,
}

pub(super) struct Controls<'a> {
    pub selected: &'a str,
    pub resolution: [u32; 2],
    pub pixels: bool,
    pub menu: Option<Menu>,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    left: i32,
    right: i32,
    height: i32,
    top: i32,
    extra: i32,
    scale: f32,
}

impl Layout {
    pub fn new(size: (usize, usize), scale: f32, menu: Option<Menu>) -> Option<Self> {
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let extra = menu.map_or(0, |menu| px(MENU_ROW * options(menu) as f32 + 5.0));
        let height = px(BASE_HEIGHT) + extra;
        let left = px(15.0);
        (width > px(40.0) && size.1 >= height as usize).then_some(Self {
            left,
            right: width - left - 1,
            height,
            top: size.1 as i32 - height,
            extra,
            scale,
        })
    }

    fn px(self, value: f32) -> i32 {
        (value * self.scale).round() as i32
    }

    pub fn reserved(size: (usize, usize), scale: f32) -> u32 {
        ((BASE_HEIGHT * scale).round() as u32).min((size.1 / 3) as u32)
    }

    fn control_boxes(self) -> [(i32, i32); 3] {
        let first = self.left;
        let spacing = self.px(8.0);
        let pixels = self.px(52.0);
        let room = (self.right - self.left - pixels - spacing * 2).max(0);
        let quality = self.px(132.0).min(room * 41 / 100);
        let resolution = self.px(186.0).min(room - quality);
        let second = first + quality + spacing;
        let third = second + resolution + spacing;
        [(first, quality), (second, resolution), (third, pixels)]
    }

    fn box_for(self, menu: Menu) -> (i32, i32) {
        self.control_boxes()[match menu {
            Menu::Quality => 0,
            Menu::Resolution => 1,
        }]
    }

    pub fn click(self, x: f32, y: f32, menu: Option<Menu>, aspect: [u32; 2]) -> Option<Choice> {
        let x = x as i32;
        let y = y as i32 - self.top;
        let on_box = |(left, width)| (left..left + width).contains(&x);
        let base_y = y - self.extra;
        if (self.px(28.0)..self.px(51.0)).contains(&base_y) {
            let [quality, resolution, pixels] = self.control_boxes();
            if on_box(quality) {
                return Some(Choice::Menu(Menu::Quality));
            }
            if on_box(resolution) {
                return Some(Choice::Menu(Menu::Resolution));
            }
            if on_box(pixels) {
                return Some(Choice::Pixels);
            }
        }
        let menu = menu?;
        if on_box(self.box_for(menu)) && (self.px(3.0)..self.extra).contains(&y) {
            let index = ((y - self.px(3.0)) / self.px(MENU_ROW)) as usize;
            return match menu {
                Menu::Quality => QUALITIES.get(index).map(|name| Choice::Quality(name)),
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
        x >= self.left as f32 - 6.0
            && x <= self.right as f32 + 6.0
            && y >= (self.top + self.extra + self.px(53.0)) as f32
            && y < (self.top + self.extra + self.px(81.0)) as f32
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

impl Timeline {
    pub fn draw(
        &mut self,
        gpu: &Device,
        size: (usize, usize),
        scale: f32,
        view: View<'_>,
    ) -> Result<Option<&Image>, Error> {
        let width = size.0 as i32;
        let span = view.span;
        let Some(layout) = Layout::new(size, scale, view.controls.menu) else {
            return Ok(None);
        };
        if !view.visible && view.status.is_none() {
            return Ok(None);
        }
        let px = |value| layout.px(value);
        let y = |value| layout.extra + px(value);
        let left = layout.left;
        let right = layout.right;
        let height = if view.visible {
            layout.height
        } else {
            px(27.0)
        };
        let axis = |frame| layout.x_at(frame, span);
        let mut canvas = Canvas::new(width as u32, height as u32, BACKGROUND)?;
        canvas.fill_rect(0, 0, width, 1, OUTLINE);

        let cut = span.cut_at(view.frame);
        let detail = format!(
            "{}   Film {:05}   {}  +{:04}   {:.3} s   {}   {:.1} ms",
            if view.paused { "Paused" } else { "Playing" },
            view.frame,
            cut.map_or("—", |cut| cut.name.as_str()),
            cut.map_or(0, |cut| view.frame - cut.first),
            f64::from(view.frame) / span.fps,
            view.quality,
            view.draw_ms,
        );
        if view.visible {
            draw_text(
                &mut canvas,
                left,
                y(6.0),
                &detail,
                13.0 * scale,
                TEXT,
                false,
            );
            if view.refining {
                let x = (left + measure_text(&detail, 13.0 * scale, false).0 as i32 + px(9.0))
                    .min(right - px(8.0));
                for (row, half) in [0, 1, 2, 1, 0].into_iter().enumerate() {
                    canvas.fill_rect(x - half, y(12.0) + row as i32, 2 * half + 1, 1, CURSOR);
                }
            }

            let [res_w, res_h] = view.controls.resolution;
            let captions = [
                format!("Quality {}", view.controls.selected),
                format!("Resolution {res_w}×{res_h}"),
                "1:1".to_owned(),
            ];
            for (index, ((x, width), label)) in
                layout.control_boxes().into_iter().zip(captions).enumerate()
            {
                let active = matches!(
                    (index, view.controls.menu),
                    (0, Some(Menu::Quality)) | (1, Some(Menu::Resolution))
                ) || index == 2 && view.controls.pixels;
                canvas.fill_rect(
                    x,
                    y(28.0),
                    width,
                    px(22.0),
                    if active { OUTLINE } else { CHIP },
                );
                draw_text(
                    &mut canvas,
                    x + px(6.0),
                    y(30.0),
                    &label,
                    11.0 * scale,
                    TEXT,
                    false,
                );
                if index < 2 {
                    let caret = x + width - px(13.0);
                    for (dy, gap) in [0, 1, 2].into_iter().enumerate() {
                        canvas.fill_rect(
                            caret + gap,
                            y(37.0) + dy as i32,
                            px(7.0) - 2 * gap,
                            1,
                            MUTED,
                        );
                    }
                }
            }
            if let Some(menu) = view.controls.menu {
                let (x, width) = layout.box_for(menu);
                let mut row = |index: usize, label: &str, selected: bool, enabled: bool| {
                    let top = px(3.0) + index as i32 * px(MENU_ROW);
                    canvas.fill_rect(
                        x,
                        top,
                        width,
                        px(MENU_ROW),
                        if selected { OUTLINE } else { CHIP },
                    );
                    draw_text(
                        &mut canvas,
                        x + px(6.0),
                        top + px(3.0),
                        label,
                        12.0 * scale,
                        if enabled { TEXT } else { DIM },
                        false,
                    );
                };
                match menu {
                    Menu::Quality => {
                        for (index, quality) in QUALITIES.into_iter().enumerate() {
                            row(index, quality, quality == view.controls.selected, true);
                        }
                    }
                    Menu::Resolution => {
                        for (index, [w, h]) in RESOLUTIONS.into_iter().enumerate() {
                            row(
                                index,
                                &format!("{w}×{h}"),
                                [w, h] == view.controls.resolution,
                                same_shape([w, h], view.controls.resolution),
                            );
                        }
                    }
                }
            }
            let rail_y = y(61.0);
            canvas.fill_rect(left, rail_y, right - left + 1, px(2.0), [79, 91, 104]);
            if let Some((start, end)) = view.loop_range {
                canvas.fill_rect(
                    axis(start),
                    rail_y,
                    (axis(end) - axis(start) + 1).max(1),
                    px(3.0),
                    [104, 170, 179],
                );
            }
            let mut label_end = 0;
            for cut in &span.cuts {
                let name = &cut.name;
                let x = axis(cut.first);
                canvas.fill_rect(x, rail_y - px(3.0), 1, px(8.0), MUTED);
                let label_width = measure_text(name, 11.0 * scale, false).0 as i32;
                let label_x = x.min(right - label_width);
                if label_x >= label_end {
                    draw_text(
                        &mut canvas,
                        label_x,
                        y(69.0),
                        name,
                        11.0 * scale,
                        MUTED,
                        false,
                    );
                    label_end = label_x + label_width + px(10.0);
                }
            }
            let x = axis(view.frame);
            canvas.fill_rect(x - 1, rail_y - px(6.0), px(3.0), px(14.0), CURSOR);
        }

        if let Some(line) = view.help.or(view.status) {
            let colour = if view.help.is_some() { MUTED } else { CURSOR };
            let font = 12.0 * scale;
            let fit = if view.help.is_some() {
                ((right - left) as f32 / measure_text(line, font, false).0.max(1) as f32).min(1.0)
            } else {
                1.0
            };
            draw_text(
                &mut canvas,
                left,
                if view.visible { y(87.0) } else { px(6.0) },
                line,
                font * fit,
                colour,
                false,
            );
        }

        let image = canvas.into_image()?;
        self.rgba.clear();
        for &[r, g, b] in image
            .pixels()
            .as_u8()
            .expect("RGB8 canvas")
            .as_chunks::<3>()
            .0
        {
            self.rgba.extend_from_slice(&[r, g, b, 255]);
        }
        let desc = ImageDesc::new(width as u32, height as u32, Format::Rgba8);
        let card_error = rendom_render::error::of_card;
        if self
            .surface
            .as_ref()
            .is_none_or(|(image, _)| image.desc() != desc)
        {
            self.surface = Some((
                gpu.image("play timeline", desc).map_err(card_error)?,
                gpu.buffer("play timeline pixels", desc.bytes(), Memory::Device)
                    .map_err(card_error)?,
            ));
        }
        let (image, buffer) = self.surface.as_ref().expect("timeline surface");
        let mut commands = gpu.commands().map_err(card_error)?;
        commands.upload(buffer, 0, &self.rgba).map_err(card_error)?;
        commands
            .copy_buffer_to_image(buffer, image)
            .map_err(card_error)?;
        gpu.submit(commands).map_err(card_error)?;
        Ok(Some(image))
    }
}
