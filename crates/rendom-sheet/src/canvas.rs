//! Deterministic 2D RGB8 software canvas and image resampling primitives.

use rendom_core::{Error, Failure};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};

/// An sRGB 8-bit RGB colour triplet.
pub type Rgb = [u8; 3];

/// Axis-aligned rectangle in integer pixel coordinates (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RectPx {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl RectPx {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn right(self) -> u32 {
        self.x + self.width
    }

    pub const fn bottom(self) -> u32 {
        self.y + self.height
    }
}

/// Tightly-packed top-to-bottom sRGB `Rgb8` drawing surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Canvas {
    width: u32,
    height: u32,
    data: Vec<u8>,
    alpha: Option<Vec<u8>>,
}

impl Canvas {
    /// Creates a new canvas filled with `bg`.
    pub fn new(width: u32, height: u32, bg: Rgb) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::new(
                Failure::Usage,
                "sheet.invalid_option",
                format!("canvas dimensions must be non-zero, got {width}x{height}"),
                "use positive width and height values",
            ));
        }
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                Error::new(
                    Failure::Engine,
                    "sheet.invalid_option",
                    format!("canvas size {width}x{height} overflows memory"),
                    "reduce sheet dimensions",
                )
            })?;
        let mut data = vec![0u8; pixels];
        let (chunks, _) = data.as_chunks_mut::<3>();
        for px in chunks {
            *px = bg;
        }
        Ok(Self {
            width,
            height,
            data,
            alpha: None,
        })
    }

    /// Optional destination alpha for a UI surface composited over another image.
    /// Existing RGB canvases remain opaque and use the same drawing operations.
    pub fn with_background_alpha(mut self, alpha: u8) -> Self {
        if alpha != 255 {
            self.alpha = Some(vec![alpha; self.data.len() / 3]);
        }
        self
    }

    /// The RGB pixels and the optional straight alpha plane in row order.
    pub fn into_pixels(self) -> (Vec<u8>, Option<Vec<u8>>) {
        (self.data, self.alpha)
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Converts the canvas into a validated `rendom_image::Image` (`Rgb8`, `Srgb`).
    pub fn into_image(self) -> Result<Image, Error> {
        let extent = Extent2D::new(self.width, self.height).map_err(|e| {
            Error::new(
                Failure::Engine,
                "sheet.invalid_image",
                e.to_string(),
                "ensure canvas dimensions are non-zero",
            )
        })?;
        Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, self.data).map_err(|e| {
            Error::new(
                Failure::Engine,
                "sheet.invalid_image",
                e.to_string(),
                "check pixel buffer length and format",
            )
        })
    }

    /// Sets one pixel if `(x, y)` lies inside the canvas.
    #[inline]
    pub fn set_pixel(&mut self, x: i32, y: i32, color: Rgb) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        self.data[idx] = color[0];
        self.data[idx + 1] = color[1];
        self.data[idx + 2] = color[2];
        if let Some(alpha) = &mut self.alpha {
            alpha[idx / 3] = 255;
        }
    }

    /// Reads one pixel if `(x, y)` lies inside the canvas.
    #[inline]
    pub fn get_pixel(&self, x: i32, y: i32) -> Option<Rgb> {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        Some([self.data[idx], self.data[idx + 1], self.data[idx + 2]])
    }

    /// Alpha-blends `color` over the existing pixel with integer coverage `alpha` in `0..=255`.
    #[inline]
    pub fn blend_pixel(&mut self, x: i32, y: i32, color: Rgb, alpha: u8) {
        if alpha == 0 || x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        if let Some(plane) = &mut self.alpha {
            let a = u32::from(alpha) * 255;
            let old = u32::from(plane[idx / 3]) * (255 - u32::from(alpha));
            let opacity = a + old;
            for (i, channel) in color.into_iter().enumerate() {
                let rgb = u32::from(channel) * a + u32::from(self.data[idx + i]) * old;
                self.data[idx + i] = ((rgb + opacity / 2) / opacity) as u8;
            }
            plane[idx / 3] = ((opacity + 127) / 255) as u8;
            return;
        }
        if alpha == 255 {
            self.data[idx] = color[0];
            self.data[idx + 1] = color[1];
            self.data[idx + 2] = color[2];
            return;
        }
        let a = alpha as u32;
        let inv = 255 - a;
        for (c, &col) in color.iter().enumerate() {
            let blended = (col as u32 * a + self.data[idx + c] as u32 * inv + 127) / 255;
            self.data[idx + c] = blended as u8;
        }
    }

    /// Fills a half-open rectangle `[x, x + w) x [y, y + h)`.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgb) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        for py in y0..y1 {
            let pixels = (py as usize) * (self.width as usize);
            if let Some(plane) = &mut self.alpha {
                plane[pixels + x0 as usize..pixels + x1 as usize].fill(255);
            }
            let row_start = pixels * 3;
            for px in x0..x1 {
                let idx = row_start + (px as usize) * 3;
                self.data[idx] = color[0];
                self.data[idx + 1] = color[1];
                self.data[idx + 2] = color[2];
            }
        }
    }

    /// Fills a half-open rectangle with alpha blending (`alpha` in `0..=255`).
    pub fn fill_rect_alpha(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgb, alpha: u8) {
        if w <= 0 || h <= 0 || alpha == 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_pixel(px, py, color, alpha);
            }
        }
    }

    /// Draws a border strictly INSIDE `[x, x + w) x [y, y + h)`.
    ///
    /// Keeping strokes inside ensures the painted outer bounding box equals `w x h` exactly.
    pub fn stroke_rect_inside(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        thickness: i32,
        color: Rgb,
    ) {
        if w <= 0 || h <= 0 || thickness <= 0 {
            return;
        }
        let t = thickness.min(w).min(h);
        // Top
        self.fill_rect(x, y, w, t, color);
        // Bottom
        self.fill_rect(x, y + h - t, w, t, color);
        // Left
        self.fill_rect(x, y, t, h, color);
        // Right
        self.fill_rect(x + w - t, y, t, h, color);
    }

    /// Draws a horizontal line for `x in x0..x1_excl` at `y`.
    pub fn draw_hline(&mut self, x0: i32, x1_excl: i32, y: i32, color: Rgb) {
        let (a, b) = if x0 <= x1_excl {
            (x0, x1_excl)
        } else {
            (x1_excl, x0)
        };
        self.fill_rect(a, y, b - a, 1, color);
    }

    /// Draws a vertical line for `y in y0..y1_excl` at `x`.
    pub fn draw_vline(&mut self, x: i32, y0: i32, y1_excl: i32, color: Rgb) {
        let (a, b) = if y0 <= y1_excl {
            (y0, y1_excl)
        } else {
            (y1_excl, y0)
        };
        self.fill_rect(x, a, 1, b - a, color);
    }

    /// Draws a dashed horizontal line for `x in x0..x1_excl`.
    pub fn draw_dashed_hline(
        &mut self,
        x0: i32,
        x1_excl: i32,
        y: i32,
        dash: i32,
        gap: i32,
        color: Rgb,
    ) {
        let period = (dash + gap).max(1);
        let (a, b) = if x0 <= x1_excl {
            (x0, x1_excl)
        } else {
            (x1_excl, x0)
        };
        for x in a..b {
            if (x - a) % period < dash {
                self.set_pixel(x, y, color);
            }
        }
    }

    /// Draws a dashed vertical line for `y in y0..y1_excl`.
    pub fn draw_dashed_vline(
        &mut self,
        x: i32,
        y0: i32,
        y1_excl: i32,
        dash: i32,
        gap: i32,
        color: Rgb,
    ) {
        let period = (dash + gap).max(1);
        let (a, b) = if y0 <= y1_excl {
            (y0, y1_excl)
        } else {
            (y1_excl, y0)
        };
        for y in a..b {
            if (y - a) % period < dash {
                self.set_pixel(x, y, color);
            }
        }
    }

    /// Draws a 1-pixel deterministic Bresenham line between inclusive endpoints.
    pub fn draw_line(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: Rgb) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            self.set_pixel(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Draws a horizontal double-headed dimension arrow spanning `[x0, x1_excl)` at `y`.
    pub fn draw_dim_arrow_h(&mut self, x0: i32, x1_excl: i32, y: i32, color: Rgb) {
        if x1_excl <= x0 {
            return;
        }
        let span = x1_excl - x0;
        self.fill_rect(x0, y, span, 2, color);
        let head = (span / 3).clamp(3, 7);
        for d in 0..head {
            let half = d / 2 + 1;
            self.fill_rect(x0 + d, y - half + 1, 1, 2 * half, color);
            self.fill_rect(x1_excl - 1 - d, y - half + 1, 1, 2 * half, color);
        }
    }

    /// Draws a vertical double-headed dimension arrow spanning `[y0, y1_excl)` at `x`.
    pub fn draw_dim_arrow_v(&mut self, x: i32, y0: i32, y1_excl: i32, color: Rgb) {
        if y1_excl <= y0 {
            return;
        }
        let span = y1_excl - y0;
        self.fill_rect(x, y0, 2, span, color);
        let head = (span / 3).clamp(3, 7);
        for d in 0..head {
            let half = d / 2 + 1;
            self.fill_rect(x - half + 1, y0 + d, 2 * half, 1, color);
            self.fill_rect(x - half + 1, y1_excl - 1 - d, 2 * half, 1, color);
        }
    }

    /// Draws a crisp human silhouette standing on `ground_y` with exact vertical pixel extent
    /// `[ground_y - height_px, ground_y)`.
    ///
    /// Both the topmost painted pixel (`ground_y - height_px`) and the bottommost painted pixel
    /// (`ground_y - 1`) are guaranteed to be set whenever `height_px >= 1`.
    pub fn draw_person_silhouette(&mut self, cx: i32, ground_y: i32, height_px: i32, color: Rgb) {
        if height_px <= 0 {
            return;
        }
        let top_y = ground_y - height_px;
        if height_px <= 3 {
            self.fill_rect(cx - 1, top_y, 3, height_px, color);
            return;
        }
        if height_px < 12 {
            // Compact miniature silhouette with exact height_px span:
            // head (top ~25%), torso (~35%), legs (bottom ~40%).
            let head_h = ((height_px as f64) * 0.28).round().max(1.0) as i32;
            let torso_h = ((height_px as f64) * 0.34).round().max(1.0) as i32;
            let legs_y = (top_y + head_h + torso_h).min(ground_y - 1);
            let legs_h = ground_y - legs_y;
            let head_w = (head_h).clamp(2, 4);
            let body_w = (head_w + 2).min(6);
            self.fill_rect(cx - head_w / 2, top_y, head_w, head_h, color);
            self.fill_rect(cx - body_w / 2, top_y + head_h, body_w, torso_h, color);
            // Two small legs reaching ground_y - 1
            self.fill_rect(cx - body_w / 2, legs_y, 1.max(body_w / 3), legs_h, color);
            self.fill_rect(
                cx + body_w / 2 - 1.max(body_w / 3),
                legs_y,
                1.max(body_w / 3),
                legs_h,
                color,
            );
            return;
        }

        // Full proportional human figure (~1.75 m tall, ~0.48 m shoulder width).
        let h = height_px as f64;
        let head_h = (h * 0.13).round().max(2.0) as i32;
        let head_w = (head_h as f64 * 0.85).round().max(2.0) as i32;
        let neck_h = (h * 0.03).round().max(1.0) as i32;
        let torso_y = top_y + head_h + neck_h;
        let torso_h = (h * 0.36).round().max(3.0) as i32;
        let legs_y = (torso_y + torso_h).min(ground_y - 1);
        let legs_h = ground_y - legs_y;

        let shoulder_w = (h * 0.27).round().max(6.0) as i32;
        let torso_w = (h * 0.16).round().max(4.0) as i32;
        let arm_w = ((shoulder_w - torso_w) / 2).max(1);
        let arm_h = (h * 0.34).round().max(3.0) as i32;
        let leg_w = (torso_w as f64 * 0.42).round().max(2.0) as i32;
        let leg_gap = (torso_w - 2 * leg_w).max(1);

        // Head ellipse filling [top_y, top_y + head_h)
        let hr_x = (head_w as f64) * 0.5;
        let hr_y = (head_h as f64) * 0.5;
        let hcy = top_y as f64 + hr_y;
        let hcx = cx as f64;
        for py in top_y..(top_y + head_h) {
            for px in (cx - head_w)..=(cx + head_w) {
                let nx = (px as f64 + 0.5 - hcx) / hr_x.max(0.5);
                let ny = (py as f64 + 0.5 - hcy) / hr_y.max(0.5);
                if nx * nx + ny * ny <= 1.05 {
                    self.set_pixel(px, py, color);
                }
            }
        }
        // Guarantee topmost pixel at top_y is painted
        self.set_pixel(cx, top_y, color);

        // Neck
        let neck_w = (head_w / 2).max(2);
        self.fill_rect(cx - neck_w / 2, top_y + head_h, neck_w, neck_h, color);

        // Shoulders bar
        let shoulder_bar_h = (h * 0.05).round().max(2.0) as i32;
        self.fill_rect(
            cx - shoulder_w / 2,
            torso_y,
            shoulder_w,
            shoulder_bar_h,
            color,
        );

        // Torso
        self.fill_rect(cx - torso_w / 2, torso_y, torso_w, torso_h, color);

        // Arms
        self.fill_rect(cx - shoulder_w / 2, torso_y, arm_w, arm_h, color);
        self.fill_rect(cx + shoulder_w / 2 - arm_w, torso_y, arm_w, arm_h, color);

        // Legs reaching exact ground_y - 1
        let left_leg_x = cx - leg_gap / 2 - leg_w;
        let right_leg_x = cx + (leg_gap - leg_gap / 2);
        self.fill_rect(left_leg_x, legs_y, leg_w, legs_h, color);
        self.fill_rect(right_leg_x, legs_y, leg_w, legs_h, color);
    }

    /// Blits a tightly-packed `Rgb8` buffer of size `src_w x src_h` onto `(dst_x, dst_y)`
    /// resized to `dst_w x dst_h` using deterministic area-box (downscale) / bilinear (upscale)
    /// resampling.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_rgb8_resized(
        &mut self,
        src: &[u8],
        src_w: u32,
        src_h: u32,
        dst_x: i32,
        dst_y: i32,
        dst_w: u32,
        dst_h: u32,
    ) {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return;
        }
        let resized = if src_w == dst_w && src_h == dst_h {
            src.to_vec()
        } else {
            resize_rgb8(src, src_w, src_h, dst_w, dst_h)
        };
        for y in 0..dst_h {
            let py = dst_y + y as i32;
            if py < 0 || py >= self.height as i32 {
                continue;
            }
            for x in 0..dst_w {
                let px = dst_x + x as i32;
                if px < 0 || px >= self.width as i32 {
                    continue;
                }
                let sidx = ((y as usize) * (dst_w as usize) + (x as usize)) * 3;
                let didx = ((py as usize) * (self.width as usize) + (px as usize)) * 3;
                self.data[didx] = resized[sidx];
                self.data[didx + 1] = resized[sidx + 1];
                self.data[didx + 2] = resized[sidx + 2];
            }
        }
    }
}

/// Converts any colour `rendom_image::Image` to tightly-packed sRGB `Rgb8` bytes.
pub fn image_to_srgb_rgb8_bytes(image: &Image) -> Result<(u32, u32, Vec<u8>), Error> {
    let rgb8 = image.to_srgb_rgb8().map_err(|e| {
        Error::new(
            Failure::Refused,
            "sheet.invalid_image",
            format!("cannot convert image to sRGB RGB8: {e}"),
            "provide a colour image (RGB or RGBA in Srgb, LinearSrgb, Rec709, or LinearRec2020)",
        )
    })?;
    let w = rgb8.width();
    let h = rgb8.height();
    let bytes = rgb8
        .pixels()
        .as_u8()
        .ok_or_else(|| {
            Error::new(
                Failure::Engine,
                "sheet.invalid_image",
                "converted sRGB image did not contain u8 pixels",
                "report an internal rendom-image mismatch",
            )
        })?
        .to_vec();
    Ok((w, h, bytes))
}

/// Deterministically resizes a tightly-packed `Rgb8` buffer to `dst_w x dst_h`.
///
/// Uses box-area averaging when downscaling an axis and bilinear interpolation when upscaling.
pub fn resize_rgb8(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 3];
    let scale_x = src_w as f64 / dst_w as f64;
    let scale_y = src_h as f64 / dst_h as f64;

    if scale_x >= 1.0 && scale_y >= 1.0 {
        // Exact area-weighted box filter for clean anti-aliased downscaling.
        for dy in 0..dst_h {
            let sy0 = dy as f64 * scale_y;
            let sy1 = ((dy + 1) as f64 * scale_y).min(src_h as f64);
            let iy0 = sy0.floor() as u32;
            let iy1 = (sy1.ceil() as u32).min(src_h);
            for dx in 0..dst_w {
                let sx0 = dx as f64 * scale_x;
                let sx1 = ((dx + 1) as f64 * scale_x).min(src_w as f64);
                let ix0 = sx0.floor() as u32;
                let ix1 = (sx1.ceil() as u32).min(src_w);

                let mut acc = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for iy in iy0..iy1 {
                    let wy = ((iy + 1) as f64).min(sy1) - (iy as f64).max(sy0);
                    if wy <= 0.0 {
                        continue;
                    }
                    let row = (iy as usize) * (src_w as usize);
                    for ix in ix0..ix1 {
                        let wx = ((ix + 1) as f64).min(sx1) - (ix as f64).max(sx0);
                        if wx <= 0.0 {
                            continue;
                        }
                        let w = wx * wy;
                        let idx = (row + ix as usize) * 3;
                        acc[0] += src[idx] as f64 * w;
                        acc[1] += src[idx + 1] as f64 * w;
                        acc[2] += src[idx + 2] as f64 * w;
                        wsum += w;
                    }
                }
                let didx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 3;
                if wsum > 0.0 {
                    out[didx] = (acc[0] / wsum).round().clamp(0.0, 255.0) as u8;
                    out[didx + 1] = (acc[1] / wsum).round().clamp(0.0, 255.0) as u8;
                    out[didx + 2] = (acc[2] / wsum).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    } else {
        // Bilinear interpolation for upscaling or mixed-axis scaling.
        for dy in 0..dst_h {
            let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f64);
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(src_h - 1);
            let ty = fy - y0 as f64;
            for dx in 0..dst_w {
                let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f64);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(src_w - 1);
                let tx = fx - x0 as f64;

                let i00 = ((y0 as usize) * (src_w as usize) + x0 as usize) * 3;
                let i10 = ((y0 as usize) * (src_w as usize) + x1 as usize) * 3;
                let i01 = ((y1 as usize) * (src_w as usize) + x0 as usize) * 3;
                let i11 = ((y1 as usize) * (src_w as usize) + x1 as usize) * 3;
                let didx = ((dy as usize) * (dst_w as usize) + dx as usize) * 3;

                for c in 0..3 {
                    let top = src[i00 + c] as f64 * (1.0 - tx) + src[i10 + c] as f64 * tx;
                    let bot = src[i01 + c] as f64 * (1.0 - tx) + src[i11 + c] as f64 * tx;
                    let v = top * (1.0 - ty) + bot * ty;
                    out[didx + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Deterministically resizes normalized sRGB `[f32; 3]` pixel buffers to `dst_w x dst_h`.
pub fn resize_rgb_f32(
    src: &[[f32; 3]],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<[f32; 3]> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; (dst_w as usize) * (dst_h as usize)];
    let scale_x = src_w as f64 / dst_w as f64;
    let scale_y = src_h as f64 / dst_h as f64;

    if scale_x >= 1.0 && scale_y >= 1.0 {
        for dy in 0..dst_h {
            let sy0 = dy as f64 * scale_y;
            let sy1 = ((dy + 1) as f64 * scale_y).min(src_h as f64);
            let iy0 = sy0.floor() as u32;
            let iy1 = (sy1.ceil() as u32).min(src_h);
            for dx in 0..dst_w {
                let sx0 = dx as f64 * scale_x;
                let sx1 = ((dx + 1) as f64 * scale_x).min(src_w as f64);
                let ix0 = sx0.floor() as u32;
                let ix1 = (sx1.ceil() as u32).min(src_w);

                let mut acc = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for iy in iy0..iy1 {
                    let wy = ((iy + 1) as f64).min(sy1) - (iy as f64).max(sy0);
                    if wy <= 0.0 {
                        continue;
                    }
                    let row = (iy as usize) * (src_w as usize);
                    for ix in ix0..ix1 {
                        let wx = ((ix + 1) as f64).min(sx1) - (ix as f64).max(sx0);
                        if wx <= 0.0 {
                            continue;
                        }
                        let w = wx * wy;
                        let px = src[row + ix as usize];
                        acc[0] += px[0] as f64 * w;
                        acc[1] += px[1] as f64 * w;
                        acc[2] += px[2] as f64 * w;
                        wsum += w;
                    }
                }
                let didx = (dy as usize) * (dst_w as usize) + dx as usize;
                if wsum > 0.0 {
                    out[didx] = [
                        (acc[0] / wsum) as f32,
                        (acc[1] / wsum) as f32,
                        (acc[2] / wsum) as f32,
                    ];
                }
            }
        }
    } else {
        for dy in 0..dst_h {
            let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f64);
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(src_h - 1);
            let ty = fy - y0 as f64;
            for dx in 0..dst_w {
                let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f64);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(src_w - 1);
                let tx = fx - x0 as f64;

                let p00 = src[(y0 as usize) * (src_w as usize) + x0 as usize];
                let p10 = src[(y0 as usize) * (src_w as usize) + x1 as usize];
                let p01 = src[(y1 as usize) * (src_w as usize) + x0 as usize];
                let p11 = src[(y1 as usize) * (src_w as usize) + x1 as usize];
                let didx = (dy as usize) * (dst_w as usize) + dx as usize;
                let mut res = [0.0f32; 3];
                for c in 0..3 {
                    let top = p00[c] as f64 * (1.0 - tx) + p10[c] as f64 * tx;
                    let bot = p01[c] as f64 * (1.0 - tx) + p11[c] as f64 * tx;
                    res[c] = (top * (1.0 - ty) + bot * ty) as f32;
                }
                out[didx] = res;
            }
        }
    }
    out
}

/// Nearest-neighbour resize for integer object ID layers (never interpolates IDs).
pub fn resize_ids_nearest(
    src: &[u32],
    channels: usize,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u32> {
    let mut out = vec![0u32; (dst_w as usize) * (dst_h as usize)];
    for dy in 0..dst_h {
        let sy = (((dy as f64 + 0.5) * src_h as f64 / dst_h as f64).floor() as u32).min(src_h - 1);
        for dx in 0..dst_w {
            let sx =
                (((dx as f64 + 0.5) * src_w as f64 / dst_w as f64).floor() as u32).min(src_w - 1);
            let sidx = ((sy as usize) * (src_w as usize) + sx as usize) * channels;
            out[(dy as usize) * (dst_w as usize) + dx as usize] = src[sidx];
        }
    }
    out
}

#[cfg(test)]
mod alpha_tests {
    use super::Canvas;

    #[test]
    fn overlay_background_and_ink_have_independent_alpha() {
        let mut canvas = Canvas::new(4, 1, [20, 23, 26])
            .unwrap()
            .with_background_alpha(240);
        canvas.blend_pixel(1, 0, [229, 231, 233], 255);
        canvas.blend_pixel(2, 0, [229, 231, 233], 128);
        canvas.fill_rect(3, 0, 1, 1, [58, 62, 65]);
        let (rgb, alpha) = canvas.into_pixels();
        assert_eq!(alpha.unwrap(), [240, 255, 248, 255]);
        assert_eq!(rgb[3..6], [229, 231, 233]);
        assert_eq!(rgb[9..12], [58, 62, 65]);
    }
}
