use super::ShotSpan;
use rendom_core::Error;
use rendom_gpu::{Buffer, Device, Format, Image, ImageDesc, Memory};
use rendom_sheet::canvas::Canvas;
use rendom_sheet::font::{draw_text, measure_text};

const BACKGROUND: [u8; 3] = [24, 28, 33];
const TEXT: [u8; 3] = [228, 233, 239];
const MUTED: [u8; 3] = [156, 169, 182];
const CURSOR: [u8; 3] = [255, 211, 140];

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
}

pub(super) struct Layout {
    left: i32,
    right: i32,
    height: i32,
    top: i32,
}

impl Layout {
    pub fn new(size: (usize, usize), scale: f32, extra: bool) -> Option<Self> {
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let height = px(if extra { 84.0 } else { 62.0 });
        let left = px(15.0);
        (width > px(40.0) && size.1 >= height as usize).then_some(Self {
            left,
            right: width - left - 1,
            height,
            top: size.1 as i32 - height,
        })
    }

    pub fn hit(&self, x: f32, y: f32) -> bool {
        x >= self.left as f32 - 6.0
            && x <= self.right as f32 + 6.0
            && y >= (self.top + self.height * 27 / 62) as f32
            && y < (self.top + self.height) as f32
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
        let px = |value: f32| (value * scale).round() as i32;
        let width = size.0 as i32;
        let span = view.span;
        let Some(layout) = Layout::new(size, scale, view.status.is_some() || view.help.is_some())
        else {
            return Ok(None);
        };
        if !view.visible && view.status.is_none() {
            return Ok(None);
        }
        let (left, right, height) = (
            layout.left,
            layout.right,
            if view.visible {
                layout.height
            } else {
                px(27.0)
            },
        );
        let axis = |frame| layout.x_at(frame, span);
        let mut canvas = Canvas::new(width as u32, height as u32, BACKGROUND)?;
        canvas.fill_rect(0, 0, width, 1, [72, 81, 92]);
        let cut = span.cut_at(view.frame);
        let detail = format!(
            "{}   Film {:05}   {}  +{:04}   {:.3} s   {}   {:.1} ms{}",
            if view.paused { "Paused" } else { "Playing" },
            view.frame,
            cut.map_or("—", |cut| cut.name.as_str()),
            cut.map_or(0, |cut| view.frame - cut.first),
            f64::from(view.frame) / span.fps,
            view.quality,
            view.draw_ms,
            if view.refining { "   ◇" } else { "" },
        );
        if view.visible {
            draw_text(
                &mut canvas,
                left,
                px(7.0),
                &detail,
                13.0 * scale,
                TEXT,
                false,
            );
            let rail_y = px(35.0);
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
                        px(44.0),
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
        if let Some(line) = view.status.or(view.help) {
            let colour = if view.status.is_some() { CURSOR } else { MUTED };
            draw_text(
                &mut canvas,
                left,
                px(if view.visible { 64.0 } else { 7.0 }),
                line,
                12.0 * scale,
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
