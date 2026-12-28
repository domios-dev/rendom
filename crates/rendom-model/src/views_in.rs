//! Cut turnaround sheets into calibrated orthographic views, check outline
//! agreement (IoU) against rendered silhouettes, and repair small shifts by
//! regularized 2D signed-distance warping.

use crate::atlas::atlas_size;
use crate::{png, refused, save};
use rendom_core::Error;
use rendom_core::math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::BufReader;
use std::path::Path;

pub const VIEWS_IN_SCHEMA: &str = "rendom.model.views-in/1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibratedView {
    pub name: String,
    pub image: String,
    pub mask: String,
    pub right: Vec3,
    pub down: Vec3,
    pub toward_camera: Vec3,
    pub centre_m: Vec3,
    pub metres_per_pixel: f32,
    pub size: u32,
    pub source_box_px: [u32; 4],
    pub foreground_px: usize,
    pub height_ratio_to_median: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewsInManifest {
    pub schema: String,
    pub size: u32,
    pub height_m: f32,
    pub centre_m: Vec3,
    pub metres_per_pixel: f32,
    pub bounds_m: [Vec3; 2],
    pub views: Vec<CalibratedView>,
    pub consistency: Consistency,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Consistency {
    pub standing_height_spread_pct: f32,
    pub front_back_width_diff_pct: Option<f32>,
    pub side_top_length_diff_pct: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct ViewsInOptions {
    pub layout: Vec<String>,
    pub size: u32,
    pub height_m: f32,
    pub chroma: [u8; 3],
    pub chroma_threshold: f32,
    pub top_rotation_deg: u32,
    pub fit_heights: bool,
}

impl Default for ViewsInOptions {
    fn default() -> Self {
        Self {
            layout: vec![
                "front".into(),
                "right".into(),
                "back".into(),
                "front_right".into(),
                "top".into(),
            ],
            size: 512,
            height_m: 0.375,
            chroma: [0, 255, 0],
            chroma_threshold: 0.24,
            top_rotation_deg: 180,
            fit_heights: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = 4 * (y as usize * self.width as usize + x as usize);
        [
            self.pixels[i],
            self.pixels[i + 1],
            self.pixels[i + 2],
            self.pixels[i + 3],
        ]
    }
}

pub fn read_rgba_png(path: &Path) -> Result<RgbaImage, Error> {
    let fail = |why: String| {
        refused(
            format!("{}: {why}", path.display()),
            "supply an 8-bit RGB, RGBA, or grayscale PNG",
        )
    };
    let file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
    let mut decoder = png::Decoder::new_with_limits(
        BufReader::new(file),
        png::Limits {
            bytes: 128 * 1024 * 1024,
        },
    );
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| fail(e.to_string()))?;
    let width = reader.info().width;
    let height = reader.info().height;
    let mut data = vec![0; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut data)
        .map_err(|e| fail(e.to_string()))?;
    let data = &data[..info.buffer_size()];
    let pixels = match info.color_type {
        png::ColorType::Rgba => data.to_vec(),
        png::ColorType::Rgb => data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::Grayscale => data.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => data
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        _ => return Err(fail("unsupported PNG colour type".into())),
    };
    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

pub fn canonical_view_name(name: &str) -> Result<&'static str, Error> {
    match name.trim().to_ascii_lowercase().as_str() {
        "front" => Ok("front"),
        "right" | "side" | "side_left" | "profile" => Ok("right"),
        "back" | "rear" => Ok("back"),
        "left" | "side_right" => Ok("left"),
        "top" | "overhead" => Ok("top"),
        "bottom" | "under" => Ok("bottom"),
        "front_right" | "three_quarter" | "3q" | "three_quarter_left" => Ok("front_right"),
        "front_left" | "three_quarter_right" => Ok("front_left"),
        "back_right" => Ok("back_right"),
        "back_left" => Ok("back_left"),
        other => Err(refused(
            format!("unknown view name {other:?}"),
            "use front, right, back, left, top, bottom, front_right, front_left, back_right or back_left",
        )),
    }
}

pub fn camera_axes(name: &str) -> Result<[Vec3; 3], Error> {
    const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
    Ok(match canonical_view_name(name)? {
        "front" => [[1., 0., 0.], [0., 0., -1.], [0., -1., 0.]],
        "right" => [[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]],
        "back" => [[-1., 0., 0.], [0., 0., -1.], [0., 1., 0.]],
        "left" => [[0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]],
        "top" => [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        "bottom" => [[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]],
        "front_right" => [[D, D, 0.], [0., 0., -1.], [D, -D, 0.]],
        "front_left" => [[D, -D, 0.], [0., 0., -1.], [-D, -D, 0.]],
        "back_right" => [[-D, D, 0.], [0., 0., -1.], [D, D, 0.]],
        "back_left" => [[-D, -D, 0.], [0., 0., -1.], [-D, D, 0.]],
        _ => unreachable!(),
    })
}

fn is_green_chroma(chroma: [u8; 3]) -> bool {
    chroma[1] >= 200 && chroma[0] <= 80 && chroma[2] <= 80
}

fn bg_match(px: [u8; 4], chroma: [u8; 3], threshold: f32) -> bool {
    if px[3] < 128 {
        return true;
    }
    let r = f32::from(px[0]) / 255.0;
    let g = f32::from(px[1]) / 255.0;
    let b = f32::from(px[2]) / 255.0;
    if is_green_chroma(chroma) {
        let excess = g - r.max(b);
        excess > threshold && g > 0.35
    } else {
        let cr = f32::from(chroma[0]) / 255.0;
        let cg = f32::from(chroma[1]) / 255.0;
        let cb = f32::from(chroma[2]) / 255.0;
        let d = ((r - cr).powi(2) + (g - cg).powi(2) + (b - cb).powi(2)).sqrt();
        d < threshold
    }
}

fn pure_interior_bg(px: [u8; 4], chroma: [u8; 3]) -> bool {
    if px[3] < 64 {
        return true;
    }
    if is_green_chroma(chroma) {
        px[1] >= 200 && px[0] <= 75 && px[2] <= 75
    } else {
        let d = (i32::from(px[0]) - i32::from(chroma[0])).abs()
            + (i32::from(px[1]) - i32::from(chroma[1])).abs()
            + (i32::from(px[2]) - i32::from(chroma[2])).abs();
        d <= 40
    }
}

/// Segment foreground via border flood-fill (preserving interior green features
/// such as eyes) plus pure-chroma interior hole removal, and despill fringe RGB.
pub fn segment_foreground(
    image: &RgbaImage,
    chroma: [u8; 3],
    threshold: f32,
) -> (Vec<bool>, Vec<u8>) {
    let w = image.width as usize;
    let h = image.height as usize;
    let n = w * h;
    let has_alpha_cut = image.pixels.chunks_exact(4).any(|p| p[3] < 240);
    let mut bg = vec![false; n];
    if has_alpha_cut {
        for (i, px) in image.pixels.chunks_exact(4).enumerate() {
            bg[i] = px[3] < 128;
        }
    } else {
        let mut queue = VecDeque::new();
        let mut seed = |x: usize, y: usize| {
            let idx = y * w + x;
            if !bg[idx] && bg_match(image.pixel(x as u32, y as u32), chroma, threshold) {
                bg[idx] = true;
                queue.push_back((x, y));
            }
        };
        for x in 0..w {
            seed(x, 0);
            if h > 1 {
                seed(x, h - 1);
            }
        }
        for y in 0..h {
            seed(0, y);
            if w > 1 {
                seed(w - 1, y);
            }
        }
        while let Some((x, y)) = queue.pop_front() {
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < w && ny < h {
                    let idx = ny * w + nx;
                    if !bg[idx] && bg_match(image.pixel(nx as u32, ny as u32), chroma, threshold) {
                        bg[idx] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
        }
        // Also remove pure-key enclosed background loops (e.g. between legs/handles)
        // only when a connected patch has >= 12 pixels of pure chroma key.
        let mut visited = vec![false; n];
        for y in 0..h {
            for x in 0..w {
                let start = y * w + x;
                if bg[start] || visited[start] {
                    continue;
                }
                if !pure_interior_bg(image.pixel(x as u32, y as u32), chroma) {
                    continue;
                }
                let mut patch = Vec::new();
                let mut q = VecDeque::new();
                visited[start] = true;
                q.push_back((x, y));
                while let Some((cx, cy)) = q.pop_front() {
                    let idx = cy * w + cx;
                    patch.push(idx);
                    for (nx, ny) in [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ] {
                        if nx < w && ny < h {
                            let nidx = ny * w + nx;
                            if !bg[nidx]
                                && !visited[nidx]
                                && pure_interior_bg(image.pixel(nx as u32, ny as u32), chroma)
                            {
                                visited[nidx] = true;
                                q.push_back((nx, ny));
                            }
                        }
                    }
                }
                if patch.len() >= 12 {
                    for idx in patch {
                        bg[idx] = true;
                    }
                }
            }
        }
        // One pass of soft fringe cleanup: eat 1-px bright green halo directly bordering bg.
        if is_green_chroma(chroma) {
            let prev_bg = bg.clone();
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if prev_bg[idx] {
                        continue;
                    }
                    let touches_bg = [
                        (x.wrapping_sub(1), y),
                        (x + 1, y),
                        (x, y.wrapping_sub(1)),
                        (x, y + 1),
                    ]
                    .into_iter()
                    .any(|(nx, ny)| nx < w && ny < h && prev_bg[ny * w + nx]);
                    if touches_bg {
                        let px = image.pixel(x as u32, y as u32);
                        let r = f32::from(px[0]) / 255.0;
                        let g = f32::from(px[1]) / 255.0;
                        let b = f32::from(px[2]) / 255.0;
                        if g - r.max(b) > threshold * 0.55 {
                            bg[idx] = true;
                        }
                    }
                }
            }
        }
    }

    let fg: Vec<bool> = bg.iter().map(|&b| !b).collect();
    let mut despilled = image.pixels.clone();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let base = 4 * idx;
            if !fg[idx] {
                despilled[base] = 0;
                despilled[base + 1] = 0;
                despilled[base + 2] = 0;
                despilled[base + 3] = 0;
                continue;
            }
            despilled[base + 3] = 255;
            if is_green_chroma(chroma) {
                let near_bg = (-2_isize..=2).any(|dy| {
                    (-2_isize..=2).any(|dx| {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        nx >= 0
                            && ny >= 0
                            && (nx as usize) < w
                            && (ny as usize) < h
                            && !fg[ny as usize * w + nx as usize]
                    })
                });
                if near_bg {
                    let r = despilled[base];
                    let g = despilled[base + 1];
                    let b = despilled[base + 2];
                    let limit = r.max(b);
                    if g > limit {
                        despilled[base + 1] = limit;
                    }
                }
            }
        }
    }
    (fg, despilled)
}

#[derive(Clone, Debug)]
struct ComponentBox {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    pixels: Vec<usize>,
}

impl ComponentBox {
    fn width(&self) -> u32 {
        self.max_x - self.min_x + 1
    }
    fn height(&self) -> u32 {
        self.max_y - self.min_y + 1
    }
    fn center_y(&self) -> f32 {
        0.5 * (self.min_y as f32 + self.max_y as f32)
    }
}

fn find_view_components(fg: &[bool], w: usize, h: usize) -> Vec<ComponentBox> {
    // Dilate slightly (3 px) so thin whiskers stay attached to their parent silhouette.
    let mut dilated = vec![false; w * h];
    let r = 3_isize;
    for y in 0..h {
        for x in 0..w {
            if !fg[y * w + x] {
                continue;
            }
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    dilated[ny * w + nx] = true;
                }
            }
        }
    }
    let mut visited = vec![false; w * h];
    let min_area = (w * h / 400).max(64);
    let mut boxes = Vec::new();
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !dilated[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back((x, y));
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0_u32;
            let mut max_y = 0_u32;
            let mut fg_pixels = Vec::new();
            while let Some((cx, cy)) = queue.pop_front() {
                let idx = cy * w + cx;
                if fg[idx] {
                    min_x = min_x.min(cx as u32);
                    min_y = min_y.min(cy as u32);
                    max_x = max_x.max(cx as u32);
                    max_y = max_y.max(cy as u32);
                    fg_pixels.push(idx);
                }
                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < w && ny < h {
                        let nidx = ny * w + nx;
                        if dilated[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            if fg_pixels.len() >= min_area && min_x <= max_x {
                boxes.push(ComponentBox {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                    pixels: fg_pixels,
                });
            }
        }
    }
    // Sort into rows (by vertical overlap) then left-to-right within each row.
    boxes.sort_by(|a, b| a.center_y().total_cmp(&b.center_y()));
    let mut rows: Vec<Vec<ComponentBox>> = Vec::new();
    for comp in boxes {
        if let Some(row) = rows.last_mut() {
            let row_min_y = row.iter().map(|c| c.min_y).min().unwrap_or(0);
            let row_max_y = row.iter().map(|c| c.max_y).max().unwrap_or(0);
            let overlap = row_max_y.min(comp.max_y).saturating_sub(row_min_y.max(comp.min_y));
            let min_h = (row_max_y - row_min_y + 1).min(comp.height());
            if overlap * 10 >= min_h * 3 {
                row.push(comp);
                continue;
            }
        }
        rows.push(vec![comp]);
    }
    let mut ordered = Vec::new();
    for mut row in rows {
        row.sort_by_key(|c| c.min_x);
        ordered.extend(row);
    }
    ordered
}

fn rotate_crop(
    w: usize,
    h: usize,
    rgba: &[u8],
    deg: u32,
) -> (usize, usize, Vec<u8>) {
    match deg % 360 {
        0 => (w, h, rgba.to_vec()),
        180 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = 4 * (y * w + x);
                    let d = 4 * ((h - 1 - y) * w + (w - 1 - x));
                    out[d..d + 4].copy_from_slice(&rgba[s..s + 4]);
                }
            }
            (w, h, out)
        }
        90 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = 4 * (y * w + x);
                    let nx = h - 1 - y;
                    let ny = x;
                    let d = 4 * (ny * h + nx);
                    out[d..d + 4].copy_from_slice(&rgba[s..s + 4]);
                }
            }
            (h, w, out)
        }
        270 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = 4 * (y * w + x);
                    let nx = y;
                    let ny = w - 1 - x;
                    let d = 4 * (ny * h + nx);
                    out[d..d + 4].copy_from_slice(&rgba[s..s + 4]);
                }
            }
            (h, w, out)
        }
        _ => (w, h, rgba.to_vec()),
    }
}

fn sample_rgba_bilinear(w: usize, h: usize, rgba: &[u8], sx: f32, sy: f32) -> [u8; 4] {
    if sx < -0.5 || sy < -0.5 || sx > w as f32 - 0.5 || sy > h as f32 - 0.5 {
        return [0, 0, 0, 0];
    }
    let x0 = (sx.floor() as isize).clamp(0, w as isize - 1) as usize;
    let y0 = (sy.floor() as isize).clamp(0, h as isize - 1) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (sx - sx.floor()).clamp(0.0, 1.0);
    let fy = (sy - sy.floor()).clamp(0.0, 1.0);
    let weights = [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x1, y0, fx * (1.0 - fy)),
        (x0, y1, (1.0 - fx) * fy),
        (x1, y1, fx * fy),
    ];
    let mut rgb = [0.0_f32; 3];
    let mut a_sum = 0.0_f32;
    let mut w_rgb = 0.0_f32;
    for (x, y, wt) in weights {
        let i = 4 * (y * w + x);
        let a = f32::from(rgba[i + 3]) / 255.0;
        a_sum += wt * a;
        if a > 0.0 {
            let wa = wt * a;
            rgb[0] += wa * f32::from(rgba[i]);
            rgb[1] += wa * f32::from(rgba[i + 1]);
            rgb[2] += wa * f32::from(rgba[i + 2]);
            w_rgb += wa;
        }
    }
    if a_sum < 0.5 || w_rgb <= 1e-6 {
        [0, 0, 0, 0]
    } else {
        [
            (rgb[0] / w_rgb).clamp(0.0, 255.0).round() as u8,
            (rgb[1] / w_rgb).clamp(0.0, 255.0).round() as u8,
            (rgb[2] / w_rgb).clamp(0.0, 255.0).round() as u8,
            255,
        ]
    }
}

/// Cut a turnaround sheet into aligned square orthographic views and write `views-in.json`.
pub fn views_in(
    sheet_path: &Path,
    out_dir: &Path,
    options: &ViewsInOptions,
) -> Result<ViewsInManifest, Error> {
    atlas_size(options.size)?;
    if !options.height_m.is_finite() || options.height_m <= 0.0 {
        return Err(refused(
            "height_m must be positive",
            "pass a positive --height-m in metres",
        ));
    }
    let image = read_rgba_png(sheet_path)?;
    let (fg, despilled) = segment_foreground(&image, options.chroma, options.chroma_threshold);
    let components = find_view_components(&fg, image.width as usize, image.height as usize);
    if components.len() < options.layout.len() {
        return Err(refused(
            format!(
                "found {} foreground views in sheet, expected at least {} for layout {:?}",
                components.len(),
                options.layout.len(),
                options.layout
            ),
            "check the chroma-key background or adjust --layout / --threshold",
        ));
    }
    let names: Vec<&'static str> = options
        .layout
        .iter()
        .map(|s| canonical_view_name(s))
        .collect::<Result<_, _>>()?;
    let selected = &components[..names.len()];

    // Collect standing views (non-top, non-bottom) to establish vertical height scale.
    let mut standing_heights: Vec<f32> = selected
        .iter()
        .zip(&names)
        .filter(|(_, name)| !matches!(**name, "top" | "bottom"))
        .map(|(c, _)| c.height() as f32)
        .collect();
    if standing_heights.is_empty() {
        standing_heights.push(selected[0].height() as f32);
    }
    standing_heights.sort_by(f32::total_cmp);
    let median_h = standing_heights[standing_heights.len() / 2].max(1.0);
    let min_sh = standing_heights[0];
    let max_sh = *standing_heights.last().unwrap();
    let standing_height_spread_pct = 100.0 * (max_sh - min_sh) / median_h;

    // Extract tightly-cropped RGBA per view (rotating top view to match rendom +Y down / -Y up).
    struct Crop {
        name: &'static str,
        w: usize,
        h: usize,
        rgba: Vec<u8>,
        source_box: [u32; 4],
        height_ratio: f32,
        m_per_src_px_x: f32,
        m_per_src_px_y: f32,
    }
    let base_mpp = options.height_m / median_h;
    let mut crops = Vec::with_capacity(names.len());
    for (comp, &name) in selected.iter().zip(&names) {
        let cw = comp.width() as usize;
        let ch = comp.height() as usize;
        let mut buf = vec![0u8; cw * ch * 4];
        for &idx in &comp.pixels {
            let sx = idx % image.width as usize;
            let sy = idx / image.width as usize;
            let dx = sx - comp.min_x as usize;
            let dy = sy - comp.min_y as usize;
            let s = 4 * idx;
            let d = 4 * (dy * cw + dx);
            buf[d..d + 4].copy_from_slice(&despilled[s..s + 4]);
        }
        let (rw, rh, rbuf) = if name == "top" || name == "bottom" {
            rotate_crop(cw, ch, &buf, options.top_rotation_deg)
        } else {
            (cw, ch, buf)
        };
        let ratio = if matches!(name, "top" | "bottom") {
            1.0
        } else {
            rh as f32 / median_h
        };
        let scale_mpp = if !matches!(name, "top" | "bottom") && options.fit_heights {
            options.height_m / rh as f32
        } else {
            base_mpp
        };
        crops.push(Crop {
            name,
            w: rw,
            h: rh,
            rgba: rbuf,
            source_box: [comp.min_x, comp.min_y, comp.max_x, comp.max_y],
            height_ratio: ratio,
            m_per_src_px_x: scale_mpp,
            m_per_src_px_y: scale_mpp,
        });
    }

    // Measure X width (front/back), Y length (right/left), Z height (options.height_m).
    let width_of = |target: &str| {
        crops
            .iter()
            .find(|c| c.name == target)
            .map(|c| c.w as f32 * c.m_per_src_px_x)
    };
    let front_w = width_of("front");
    let back_w = width_of("back");
    let side_len = width_of("right").or_else(|| width_of("left"));
    let top_dims = crops
        .iter()
        .find(|c| c.name == "top")
        .map(|c| (c.w as f32 * c.m_per_src_px_x, c.h as f32 * c.m_per_src_px_y));

    let width_x = match (front_w, back_w) {
        (Some(a), Some(b)) => 0.5 * (a + b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => top_dims.map_or(options.height_m * 0.6, |(w, _)| w),
    };
    let length_y = side_len
        .or_else(|| top_dims.map(|(_, l)| l))
        .unwrap_or(options.height_m * 1.2);
    let height_z = options.height_m;

    let front_back_width_diff_pct = match (front_w, back_w) {
        (Some(a), Some(b)) => Some(100.0 * (a - b).abs() / width_x.max(1e-6)),
        _ => None,
    };
    let side_top_length_diff_pct = match (side_len, top_dims) {
        (Some(s), Some((_, t))) => Some(100.0 * (s - t).abs() / s.max(1e-6)),
        _ => None,
    };

    // Align top view scale to match (width_x, length_y) when fit_heights is enabled.
    if options.fit_heights {
        for crop in &mut crops {
            if matches!(crop.name, "top" | "bottom") {
                crop.m_per_src_px_x = width_x / crop.w as f32;
                crop.m_per_src_px_y = length_y / crop.h as f32;
            }
        }
    }

    // Engine bounds: X centered on 0, Y centered on 0 (so middle = [0, 0, height/2]), Z in [0, height_z].
    let half_x = 0.5 * width_x;
    let half_y = 0.5 * length_y;
    let bounds_m = [[-half_x, -half_y, 0.0], [half_x, half_y, height_z]];
    let centre_m = [0.0, 0.0, 0.5 * height_z];
    let span = width_x.max(length_y).max(height_z).max(1e-6);
    let out_size = options.size;
    let out_mpp = 1.12 * span / out_size as f32;

    let mut calibrated = Vec::with_capacity(crops.len());
    for crop in &crops {
        let [right, down, toward] = camera_axes(crop.name)?;
        // Determine where the crop bounding box sits in calibrated output pixels.
        // Standing views: bottom sits on Z=0, horizontal center sits on X/Y=0.
        // Top/bottom views: centered on (X=0, Y=0).
        let crop_w_m = crop.w as f32 * crop.m_per_src_px_x;
        let crop_h_m = crop.h as f32 * crop.m_per_src_px_y;
        let half = out_size as f32 * 0.5;
        let (x_min_out, y_min_out, w_out_px, h_out_px) = if matches!(crop.name, "top" | "bottom") {
            let wp = crop_w_m / out_mpp;
            let hp = crop_h_m / out_mpp;
            (half - 0.5 * wp, half - 0.5 * hp, wp, hp)
        } else {
            let wp = crop_w_m / out_mpp;
            let hp = crop_h_m / out_mpp;
            // Z = 0 maps to down-coordinate +0.5 * height_z from centre_m.
            let y_bottom = half + (0.5 * height_z) / out_mpp;
            (half - 0.5 * wp, y_bottom - hp, wp, hp)
        };

        let n = (out_size * out_size) as usize;
        let mut out_rgba = vec![0u8; n * 4];
        let mut out_mask = vec![0u8; n * 4];
        let mut fg_count = 0usize;
        for py in 0..out_size {
            for px in 0..out_size {
                let u = ((px as f32 + 0.5) - x_min_out) / w_out_px.max(1e-6);
                let v = ((py as f32 + 0.5) - y_min_out) / h_out_px.max(1e-6);
                let sx = u * crop.w as f32 - 0.5;
                let sy = v * crop.h as f32 - 0.5;
                let rgba = sample_rgba_bilinear(crop.w, crop.h, &crop.rgba, sx, sy);
                let dst = 4 * (py as usize * out_size as usize + px as usize);
                out_rgba[dst..dst + 4].copy_from_slice(&rgba);
                if rgba[3] >= 128 {
                    out_mask[dst..dst + 4].copy_from_slice(&[255, 255, 255, 255]);
                    fg_count += 1;
                } else {
                    out_mask[dst..dst + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
        let img_name = format!("{}.png", crop.name);
        let mask_name = format!("{}-mask.png", crop.name);
        save(&out_dir.join(&img_name), &png([out_size; 2], &out_rgba)?)?;
        save(&out_dir.join(&mask_name), &png([out_size; 2], &out_mask)?)?;
        calibrated.push(CalibratedView {
            name: crop.name.into(),
            image: img_name,
            mask: mask_name,
            right,
            down,
            toward_camera: toward,
            centre_m,
            metres_per_pixel: out_mpp,
            size: out_size,
            source_box_px: crop.source_box,
            foreground_px: fg_count,
            height_ratio_to_median: crop.height_ratio,
        });
    }

    let manifest = ViewsInManifest {
        schema: VIEWS_IN_SCHEMA.into(),
        size: out_size,
        height_m: height_z,
        centre_m,
        metres_per_pixel: out_mpp,
        bounds_m,
        views: calibrated,
        consistency: Consistency {
            standing_height_spread_pct,
            front_back_width_diff_pct,
            side_top_length_diff_pct,
        },
    };
    let json = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        refused(
            format!("could not serialize views-in manifest: {e}"),
            "check the manifest values",
        )
    })?;
    save(&out_dir.join("views-in.json"), &json)?;
    Ok(manifest)
}

/// Linear-time 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012).
fn edt_1d(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0.0_f32; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        loop {
            let r = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[r] + (r * r) as f32))
                / (2.0 * (q as f32 - r as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for (q, slot) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        *slot = d * d + f[v[k]];
    }
}

/// Exact 2D Euclidean distance transform to the `true` pixels of `target`.
pub(crate) fn euclidean_distance_2d(target: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1.0e12;
    let mut tmp = vec![0.0_f32; w * h];
    let mut col_in = vec![0.0_f32; h];
    let mut col_out = vec![0.0_f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = if target[y * w + x] { 0.0 } else { INF };
        }
        edt_1d(&col_in, &mut col_out);
        for y in 0..h {
            tmp[y * w + x] = col_out[y];
        }
    }
    let mut out = vec![0.0_f32; w * h];
    let mut row_out = vec![0.0_f32; w];
    for y in 0..h {
        edt_1d(&tmp[y * w..(y + 1) * w], &mut row_out);
        for x in 0..w {
            out[y * w + x] = row_out[x].sqrt();
        }
    }
    out
}

/// Signed 2D Euclidean distance in pixels: negative inside `mask`, positive outside.
pub fn signed_distance_2d(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    let outside = euclidean_distance_2d(mask, w, h);
    let inv: Vec<bool> = mask.iter().map(|&m| !m).collect();
    let inside = euclidean_distance_2d(&inv, w, h);
    outside
        .into_iter()
        .zip(inside)
        .zip(mask)
        .map(|((d_out, d_in), &m)| if m { -(d_in - 0.5).max(0.0) } else { (d_out - 0.5).max(0.0) })
        .collect()
}

pub fn mask_iou(a: &[bool], b: &[bool]) -> f32 {
    let mut inter = 0usize;
    let mut uni = 0usize;
    for (&x, &y) in a.iter().zip(b) {
        inter += usize::from(x && y);
        uni += usize::from(x || y);
    }
    if uni == 0 {
        1.0
    } else {
        inter as f32 / uni as f32
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OutlineAgreement {
    pub view: String,
    pub raw_iou: f32,
    pub warped_iou: f32,
    pub min_iou: f32,
    pub accepted: bool,
    pub warped: bool,
    pub shift_px: [f32; 2],
    pub scale: [f32; 2],
    pub max_boundary_error_px: f32,
}

fn mask_bbox(mask: &[bool], w: usize, h: usize) -> Option<[f32; 4]> {
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    (min_x <= max_x).then_some([min_x as f32, min_y as f32, max_x as f32, max_y as f32])
}

fn box_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0.0_f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let mut sum = 0.0_f32;
        let mut count = 0.0_f32;
        for dx in 0..=radius.min(w - 1) {
            sum += src[y * w + dx];
            count += 1.0;
        }
        for x in 0..w {
            horiz[y * w + x] = sum / count;
            let next = x as isize + r + 1;
            if next < w as isize {
                sum += src[y * w + next as usize];
                count += 1.0;
            }
            let drop = x as isize - r;
            if drop >= 0 {
                sum -= src[y * w + drop as usize];
                count -= 1.0;
            }
        }
    }
    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        let mut sum = 0.0_f32;
        let mut count = 0.0_f32;
        for dy in 0..=radius.min(h - 1) {
            sum += horiz[dy * w + x];
            count += 1.0;
        }
        for y in 0..h {
            out[y * w + x] = sum / count;
            let next = y as isize + r + 1;
            if next < h as isize {
                sum += horiz[next as usize * w + x];
                count += 1.0;
            }
            let drop = y as isize - r;
            if drop >= 0 {
                sum -= horiz[drop as usize * w + x];
                count -= 1.0;
            }
        }
    }
    out
}

fn sample_f32_bilinear(field: &[f32], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    let x = sx.clamp(0.0, (w - 1) as f32);
    let y = sy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = field[y0 * w + x0] * (1.0 - fx) + field[y0 * w + x1] * fx;
    let b = field[y1 * w + x0] * (1.0 - fx) + field[y1 * w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

/// Measure outline agreement (IoU) between a rendered geometry mask and a
/// painted view, and optionally repair small shifts by affine alignment +
/// smooth SDF Demons warping. Returns the aligned RGBA pixels and report.
pub fn align_view_to_mask(
    view_name: &str,
    geom_mask: &[bool],
    painted: &RgbaImage,
    min_iou: f32,
    allow_warp: bool,
    max_warp_frac: f32,
) -> Result<(Vec<u8>, OutlineAgreement), Error> {
    let w = painted.width as usize;
    let h = painted.height as usize;
    if geom_mask.len() != w * h {
        return Err(refused(
            format!("mask and painted view dimensions differ for {view_name}"),
            "keep the exact square size from rendom model views",
        ));
    }
    let (paint_mask, despilled) = segment_foreground(painted, [0, 255, 0], 0.24);
    let raw_iou = mask_iou(geom_mask, &paint_mask);

    let Some(gb) = mask_bbox(geom_mask, w, h) else {
        return Err(refused(
            format!("empty geometry silhouette for {view_name}"),
            "check the input model",
        ));
    };
    let Some(pb) = mask_bbox(&paint_mask, w, h) else {
        return Ok((
            despilled,
            OutlineAgreement {
                view: view_name.into(),
                raw_iou: 0.0,
                warped_iou: 0.0,
                min_iou,
                accepted: false,
                warped: false,
                shift_px: [0.0, 0.0],
                scale: [1.0, 1.0],
                max_boundary_error_px: w.max(h) as f32,
            },
        ));
    };

    let gc = [0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])];
    let pc = [0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])];
    let gw = (gb[2] - gb[0]).max(1.0);
    let gh = (gb[3] - gb[1]).max(1.0);
    let pw = (pb[2] - pb[0]).max(1.0);
    let ph = (pb[3] - pb[1]).max(1.0);
    let shift_px = [pc[0] - gc[0], pc[1] - gc[1]];
    let scale = [pw / gw, ph / gh];

    let sdf_geom = signed_distance_2d(geom_mask, w, h);
    let sdf_paint_raw = signed_distance_2d(&paint_mask, w, h);
    let max_boundary_error = |mask_a: &[bool], sdf_b: &[f32]| {
        mask_a
            .iter()
            .zip(sdf_b)
            .filter(|(m, _)| **m)
            .map(|(_, d)| d.max(0.0))
            .fold(0.0_f32, f32::max)
    };
    let raw_err = max_boundary_error(geom_mask, &sdf_paint_raw)
        .max(max_boundary_error(&paint_mask, &sdf_geom));

    if raw_iou >= min_iou || !allow_warp {
        return Ok((
            despilled,
            OutlineAgreement {
                view: view_name.into(),
                raw_iou,
                warped_iou: raw_iou,
                min_iou,
                accepted: raw_iou >= min_iou,
                warped: false,
                shift_px,
                scale,
                max_boundary_error_px: raw_err,
            },
        ));
    }

    // Small-shift repair: clamped affine pre-alignment + smooth SDF Demons displacement.
    let max_affine_shift = (w.max(h) as f32) * (max_warp_frac * 1.5).max(0.06);
    let sx = scale[0].clamp(0.88, 1.12);
    let sy = scale[1].clamp(0.88, 1.12);
    let dx0 = shift_px[0].clamp(-max_affine_shift, max_affine_shift);
    let dy0 = shift_px[1].clamp(-max_affine_shift, max_affine_shift);

    let max_local = (w.max(h) as f32 * max_warp_frac).max(2.0);
    let mut ux = vec![0.0_f32; w * h];
    let mut uy = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let tx = (x as f32 - gc[0]) * sx + gc[0] + dx0;
            let ty = (y as f32 - gc[1]) * sy + gc[1] + dy0;
            ux[i] = tx - x as f32;
            uy[i] = ty - y as f32;
        }
    }

    // Precompute spatial gradient of sdf_paint_raw for Demons updates.
    let mut gx = vec![0.0_f32; w * h];
    let mut gy = vec![0.0_f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            gx[y * w + x] = 0.5 * (sdf_paint_raw[y * w + xp] - sdf_paint_raw[y * w + xm]);
            gy[y * w + x] = 0.5 * (sdf_paint_raw[yp * w + x] - sdf_paint_raw[ym * w + x]);
        }
    }

    let blur_r = ((w.max(h) as f32 * 0.015).round() as usize).clamp(2, 12);
    let mut step_x = vec![0.0_f32; w * h];
    let mut step_y = vec![0.0_f32; w * h];
    for _ in 0..18 {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let px = x as f32 + ux[i];
                let py = y as f32 + uy[i];
                let d_p = sample_f32_bilinear(&sdf_paint_raw, w, h, px, py);
                let d_g = sdf_geom[i];
                let diff = d_p - d_g;
                // Only drive near the silhouette band to keep interior textures smooth.
                let band = (-0.5 * (d_g / (max_local * 1.5)).powi(2)).exp();
                let vx = sample_f32_bilinear(&gx, w, h, px, py);
                let vy = sample_f32_bilinear(&gy, w, h, px, py);
                let denom = vx * vx + vy * vy + 0.5;
                step_x[i] = (-diff * vx / denom * band).clamp(-2.5, 2.5);
                step_y[i] = (-diff * vy / denom * band).clamp(-2.5, 2.5);
            }
        }
        let sx_smooth = box_blur_2d(&step_x, w, h, blur_r);
        let sy_smooth = box_blur_2d(&step_y, w, h, blur_r);
        for i in 0..w * h {
            ux[i] = (ux[i] + 0.65 * sx_smooth[i]).clamp(-max_local - max_affine_shift, max_local + max_affine_shift);
            uy[i] = (uy[i] + 0.65 * sy_smooth[i]).clamp(-max_local - max_affine_shift, max_local + max_affine_shift);
        }
        ux = box_blur_2d(&ux, w, h, blur_r.max(2) / 2);
        uy = box_blur_2d(&uy, w, h, blur_r.max(2) / 2);
    }

    let mut warped_rgba = vec![0u8; w * h * 4];
    let mut warped_mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let px = x as f32 + ux[i];
            let py = y as f32 + uy[i];
            let rgba = sample_rgba_bilinear(w, h, &despilled, px, py);
            let base = 4 * i;
            warped_rgba[base..base + 4].copy_from_slice(&rgba);
            warped_mask[i] = rgba[3] >= 128;
        }
    }
    let warped_iou = mask_iou(geom_mask, &warped_mask);
    let sdf_warped = signed_distance_2d(&warped_mask, w, h);
    let warped_err = max_boundary_error(geom_mask, &sdf_warped)
        .max(max_boundary_error(&warped_mask, &sdf_geom));

    let (final_rgba, final_iou, final_err, used_warp) = if warped_iou > raw_iou {
        (warped_rgba, warped_iou, warped_err, true)
    } else {
        (despilled, raw_iou, raw_err, false)
    };
    Ok((
        final_rgba,
        OutlineAgreement {
            view: view_name.into(),
            raw_iou,
            warped_iou: final_iou,
            min_iou,
            accepted: final_iou >= min_iou,
            warped: used_warp,
            shift_px,
            scale,
            max_boundary_error_px: final_err,
        },
    ))
}
