//! Orthographic scale sheet generator (`docs/SCALE.md`, section 5).
//!
//! Draws Front, Side and Top orthographic views in one shared pixel-per-metre scale with a
//! 1 m / 10 m / 100 m grid, dimension lines in both scene and real metres, one or two 1.75 m
//! reference persons (real person beside a model plus model-world person), the summary line,
//! and an optional stone-vs-hand (0.1 m) detail panel — plus the exact same facts as JSON.

use crate::canvas::{Canvas, RectPx, Rgb};
use crate::font::{
    draw_text, draw_text_centered, draw_text_pill, draw_text_pill_centered, draw_text_right,
    measure_text,
};
use rendom_core::{Error, Failure};
use rendom_image::Image;
use serde::{Deserialize, Serialize};

/// Reference human height in metres (`docs/SCALE.md`, section 2 & 5).
pub const PERSON_HEIGHT_M: f64 = 1.75;

/// Reference hand width in metres for stone detail (`docs/SCALE.md`, section 5.5).
pub const HAND_WIDTH_M: f64 = 0.1;

// Distinct high-contrast drafting palette.
// Object, real-person, model-person, stone and hand colours are unique inside their plot regions
// so pixel-measurement tests can locate each silhouette directly from the rendered image.
const COLOR_SHEET_BG: Rgb = [244, 246, 249];
const COLOR_HEADER_BG: Rgb = [22, 34, 49];
const COLOR_HEADER_TITLE: Rgb = [255, 255, 255];
const COLOR_HEADER_SUB: Rgb = [219, 231, 246];
const COLOR_PANEL_BG: Rgb = [255, 255, 255];
const COLOR_PANEL_TITLE_BG: Rgb = [235, 240, 247];
const COLOR_PANEL_BORDER: Rgb = [176, 190, 208];
const COLOR_GRID_MAJOR: Rgb = [212, 221, 232];
const COLOR_GROUND: Rgb = [44, 62, 80];
const COLOR_INK: Rgb = [20, 24, 31];
const COLOR_MUTED_INK: Rgb = [86, 98, 114];
const COLOR_DIM_LINE: Rgb = [32, 42, 56];
const COLOR_DIM_EXT: Rgb = [120, 134, 152];
const COLOR_PILL_BG: Rgb = [255, 255, 255];
const COLOR_PILL_BORDER: Rgb = [148, 163, 184];
const COLOR_BADGE_BG: Rgb = [38, 60, 88];
const COLOR_BADGE_FG: Rgb = [245, 212, 112];
const COLOR_REAL_PERSON_INK: Rgb = [156, 36, 28];
const COLOR_MODEL_PERSON_INK: Rgb = [0, 96, 86];

/// Object silhouette fill colour inside orthographic views.
pub const COLOR_OBJECT_FILL: Rgb = [59, 110, 165];
/// Object silhouette inner border colour inside orthographic views.
pub const COLOR_OBJECT_BORDER: Rgb = [27, 54, 93];
/// Real-person (1.75 m scene) silhouette colour in the Front view.
pub const COLOR_REAL_PERSON: Rgb = [217, 72, 59];
/// Model-world person (1.75 / scale m scene) silhouette colour in the Front view.
pub const COLOR_MODEL_PERSON: Rgb = [0, 137, 123];
/// Stone silhouette fill colour in the stone detail panel.
pub const COLOR_STONE_FILL: Rgb = [116, 130, 145];
/// Stone silhouette inner border colour in the stone detail panel.
pub const COLOR_STONE_BORDER: Rgb = [42, 54, 68];
/// Hand-width (0.10 m) reference bar fill colour in the stone detail panel.
pub const COLOR_HAND_FILL: Rgb = [217, 130, 43];
/// Hand-width reference bar inner border colour in the stone detail panel.
pub const COLOR_HAND_BORDER: Rgb = [122, 68, 16];

/// A single axis-aligned box in scene metres (Z up, X right, camera looking +Y).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleBox {
    /// Human-readable name of this box.
    pub name: String,
    /// Full `[width_x, depth_y, height_z]` in scene metres (not half-extents).
    pub size: [f64; 3],
    /// Box centre `[x, y, z]` in scene metres.
    pub center: [f64; 3],
}

impl ScaleBox {
    /// Creates a box resting on `z = 0` centred at `x = 0, y = 0`.
    pub fn on_ground(name: impl Into<String>, size: [f64; 3]) -> Self {
        Self {
            name: name.into(),
            size,
            center: [0.0, 0.0, size[2] * 0.5],
        }
    }

    /// Creates a box with an explicit centre `[x, y, z]`.
    pub fn at(name: impl Into<String>, size: [f64; 3], center: [f64; 3]) -> Self {
        Self {
            name: name.into(),
            size,
            center,
        }
    }

    fn min_corner(&self) -> [f64; 3] {
        [
            self.center[0] - self.size[0] * 0.5,
            self.center[1] - self.size[1] * 0.5,
            self.center[2] - self.size[2] * 0.5,
        ]
    }

    fn max_corner(&self) -> [f64; 3] {
        [
            self.center[0] + self.size[0] * 0.5,
            self.center[1] + self.size[1] * 0.5,
            self.center[2] + self.size[2] * 0.5,
        ]
    }
}

/// Optional specification for objects made of stones (`docs/SCALE.md`, section 5.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoneSpec {
    /// Full `[length_x, depth_y, height_z]` of one stone in scene metres.
    pub size_m: [f64; 3],
}

impl StoneSpec {
    pub const fn new(length_m: f64, depth_m: f64, height_m: f64) -> Self {
        Self {
            size_m: [length_m, depth_m, height_m],
        }
    }
}

/// Plain-box input for drawing a scale sheet without requiring a scene type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleSheetInput {
    /// Name of the object or group.
    pub name: String,
    /// Object class from `docs/SCALE.md`, section 3 (e.g. `"tower"`, `"fantasy_tower"`).
    pub class_name: String,
    /// Optional explicit allowed-range description; defaults to the `docs/SCALE.md` class table.
    pub allowed_range: Option<String>,
    /// Model scale factor: `1.0` means 1:1, `24.0` means 1:24 (`real = scene * scale`).
    pub scale: f64,
    /// One or more plain boxes making up the object.
    pub boxes: Vec<ScaleBox>,
    /// Optional stone size for stone-built objects.
    pub stone: Option<StoneSpec>,
}

impl ScaleSheetInput {
    /// Convenience constructor for a single box resting on the ground at 1:1 scale.
    pub fn single_box(
        name: impl Into<String>,
        class_name: impl Into<String>,
        size: [f64; 3],
    ) -> Self {
        let name = name.into();
        Self {
            boxes: vec![ScaleBox::on_ground(name.clone(), size)],
            name,
            class_name: class_name.into(),
            allowed_range: None,
            scale: 1.0,
            stone: None,
        }
    }

    /// Sets the model scale factor (e.g. `24.0` for 1:24).
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Attaches a stone specification (drawn beside a 0.1 m hand width).
    pub fn with_stone(mut self, stone: StoneSpec) -> Self {
        self.stone = Some(stone);
        self
    }

    /// Overrides the allowed-range text shown on the summary line.
    pub fn with_allowed_range(mut self, range: impl Into<String>) -> Self {
        self.allowed_range = Some(range.into());
        self
    }
}

/// Rendering options for the scale sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaleSheetOptions {
    /// Output image width in pixels (default `1920`).
    pub width: u32,
    /// Output image height in pixels when no stone inset is present (default `1160`).
    pub height: u32,
}

impl Default for ScaleSheetOptions {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1160,
        }
    }
}

/// Pixel bounding rectangles of the three orthographic views inside the rendered sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaleViewRects {
    pub front: RectPx,
    pub side: RectPx,
    pub top: RectPx,
    pub stone: Option<RectPx>,
}

/// Exact integer pixel spans drawn on the sheet for width, depth, height and persons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredPixels {
    pub width_px: u32,
    pub depth_px: u32,
    pub height_px: u32,
    pub real_person_px: u32,
    pub model_person_px: Option<u32>,
}

/// One reference person entry in the scale sheet JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonMeasure {
    /// `"real"` (1.75 m in scene) or `"model"` (1.75 / scale in scene, 1.75 m real).
    pub role: String,
    pub scene_height_m: f64,
    pub real_height_m: f64,
    pub height_px: u32,
}

/// Stone detail measurements in the scale sheet JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoneMeasure {
    pub scene_size_m: [f64; 3],
    pub real_size_m: [f64; 3],
    pub hand_width_m: f64,
    pub pixels_per_real_metre: f64,
    pub stone_width_px: u32,
    pub stone_height_px: u32,
    pub hand_width_px: u32,
}

/// Machine-readable facts matching every number drawn on the scale sheet picture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleSheetData {
    pub schema: String,
    pub name: String,
    pub class: String,
    pub allowed_range: String,
    pub scale: f64,
    pub scale_label: String,
    pub is_model: bool,
    pub scene_size_m: [f64; 3],
    pub real_size_m: [f64; 3],
    pub grid_step_scene_m: f64,
    pub grid_step_real_m: f64,
    pub pixels_per_scene_metre: f64,
    pub measured_pixels: MeasuredPixels,
    pub persons: Vec<PersonMeasure>,
    pub as_high_as_persons_scene: f64,
    pub as_high_as_persons_real: f64,
    pub summary_line: String,
    pub stone: Option<StoneMeasure>,
    pub image_size: [u32; 2],
    pub views: ScaleViewRects,
}

/// Combined output of [`build_scale_sheet`]: the rendered image and matching JSON data.
#[derive(Debug, Clone)]
pub struct ScaleSheetResult {
    pub image: Image,
    pub data: ScaleSheetData,
}

/// Returns the reference allowed-range text from `docs/SCALE.md`, section 3.
pub fn class_allowed_range(class_name: &str) -> Option<&'static str> {
    match class_name {
        "person" => Some("height 1.45-2.05 m"),
        "child" => Some("height 0.8-1.5 m"),
        "door" => Some("height 1.9-3 m, side <=3 m"),
        "gate_door" => Some("height 2.5-8 m, side <=8 m"),
        "step" => Some("height 0.12-0.22 m, side 0.2-20 m"),
        "table_top" | "furniture" => Some("height 0.3-2.5 m, side 0.3-6 m"),
        "broom" => Some("side 1-2.2 m"),
        "window" => Some("height 0.4-12 m, side <=12 m"),
        "block" => Some("height 0.1-1.5 m, side 0.15-3 m"),
        "wall" => Some("height 0.5-15 m, side 1-400 m"),
        "hall" => Some("height 6-80 m, side 10-200 m"),
        "tower" => Some("height 8-160 m"),
        "fantasy_tower" => Some("height 20-350 m"),
        "gatehouse" => Some("height 6-60 m, side 6-80 m"),
        "bridge" => Some("height 1-80 m, side 3-600 m"),
        "lawn" => Some("height 0-2 m, side 3-300 m"),
        "tree" => Some("height 1-60 m"),
        "rock" => Some("height 1-400 m, side 2-2000 m"),
        "stage" => Some("height 0-1 m, side 1-5000 m"),
        "free" => Some("any (needs size_reason)"),
        _ => None,
    }
}

/// Formats a metre value cleanly without unnecessary trailing zeroes.
pub fn fmt_m(v: f64) -> String {
    let abs = v.abs();
    if abs >= 100.0 || (v - v.round()).abs() < 1e-4 {
        format!("{:.0}", v)
    } else if abs < 0.1 {
        let s = format!("{:.3}", v);
        trim_decimal(s)
    } else {
        let s = format!("{:.2}", v);
        trim_decimal(s)
    }
}

fn trim_decimal(mut s: String) -> String {
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

fn fmt_scale(scale: f64) -> String {
    if (scale - 1.0).abs() < 1e-9 {
        "1:1".to_string()
    } else if (scale - scale.round()).abs() < 1e-6 {
        format!("1:{:.0}", scale.round())
    } else {
        format!("1:{}", fmt_m(scale))
    }
}

/// Picks grid step strictly from `{1, 10, 100}` scene metres (`docs/SCALE.md`, section 5.1).
fn pick_grid_step_m(max_scene_dim: f64) -> f64 {
    if max_scene_dim <= 12.0 {
        1.0
    } else if max_scene_dim <= 120.0 {
        10.0
    } else {
        100.0
    }
}

/// Builds the orthographic scale sheet image and matching JSON data.
pub fn build_scale_sheet(
    input: &ScaleSheetInput,
    options: &ScaleSheetOptions,
) -> Result<ScaleSheetResult, Error> {
    validate_input(input, options)?;

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for b in &input.boxes {
        let lo = b.min_corner();
        let hi = b.max_corner();
        for axis in 0..3 {
            min_c[axis] = min_c[axis].min(lo[axis]);
            max_c[axis] = max_c[axis].max(hi[axis]);
        }
    }

    let scene_w = max_c[0] - min_c[0];
    let scene_d = max_c[1] - min_c[1];
    let scene_h = max_c[2] - min_c[2];
    let scale = input.scale;
    let is_model = (scale - 1.0).abs() > 1e-9;

    let real_w = scene_w * scale;
    let real_d = scene_d * scale;
    let real_h = scene_h * scale;

    let max_scene_dim = scene_w.max(scene_d).max(scene_h).max(PERSON_HEIGHT_M);
    let grid_step_scene_m = pick_grid_step_m(max_scene_dim);
    let grid_step_real_m = grid_step_scene_m * scale;

    let allowed_range = input
        .allowed_range
        .clone()
        .or_else(|| class_allowed_range(&input.class_name).map(str::to_string))
        .unwrap_or_else(|| "custom".to_string());
    let scale_label = fmt_scale(scale);
    let as_high_as_scene = scene_h / PERSON_HEIGHT_M;
    let as_high_as_real = real_h / PERSON_HEIGHT_M;

    let as_high_text = if is_model {
        format!(
            "as high as {:.1} real persons ({:.1} model persons)",
            as_high_as_scene, as_high_as_real
        )
    } else {
        format!("as high as {:.1} persons", as_high_as_real)
    };

    let summary_line = format!(
        "{} | class: {} ({}) | scale: {} | {}",
        input.name, input.class_name, allowed_range, scale_label, as_high_text
    );

    let has_stone = input.stone.is_some();
    let canvas_w = options.width;
    let stone_panel_h: u32 = if has_stone { 220 } else { 0 };
    let canvas_h = options.height + stone_panel_h;
    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_SHEET_BG)?;

    // Layout geometry
    let outer_pad: u32 = 20;
    let header_h: u32 = 96;
    let facts_h: u32 = 86;
    let gap: u32 = 16;

    let views_y = header_h + gap;
    let views_h = options.height - header_h - facts_h - 3 * gap;

    let total_views_w = canvas_w - 2 * outer_pad - 2 * gap;
    // Front view is wider because it carries the reference person(s) beside the object.
    let front_w = (total_views_w * 46) / 100;
    let side_w = (total_views_w - front_w) / 2;
    let top_w = total_views_w - front_w - side_w;

    let front_panel = RectPx::new(outer_pad, views_y, front_w, views_h);
    let side_panel = RectPx::new(front_panel.right() + gap, views_y, side_w, views_h);
    let top_panel = RectPx::new(side_panel.right() + gap, views_y, top_w, views_h);

    let panel_title_h: u32 = 38;
    let front_plot = RectPx::new(
        front_panel.x + 1,
        front_panel.y + panel_title_h,
        front_panel.width - 2,
        front_panel.height - panel_title_h - 1,
    );
    let side_plot = RectPx::new(
        side_panel.x + 1,
        side_panel.y + panel_title_h,
        side_panel.width - 2,
        side_panel.height - panel_title_h - 1,
    );
    let top_plot = RectPx::new(
        top_panel.x + 1,
        top_panel.y + panel_title_h,
        top_panel.width - 2,
        top_panel.height - panel_title_h - 1,
    );

    // Reserve clean interior margins inside each plot for dimension lines, labels and persons.
    let dim_left: u32 = 165;
    let dim_bottom: u32 = 115;
    let dim_top: u32 = 76;
    let dim_right: u32 = 36;
    let front_person_reserve: u32 = if is_model { 290 } else { 195 };

    let avail_front_w = (front_plot
        .width
        .saturating_sub(dim_left + front_person_reserve))
    .max(80) as f64;
    let avail_front_h = (front_plot.height.saturating_sub(dim_top + dim_bottom)).max(80) as f64;
    let avail_side_w = (side_plot.width.saturating_sub(dim_left + dim_right)).max(80) as f64;
    let avail_side_h = (side_plot.height.saturating_sub(dim_top + dim_bottom)).max(80) as f64;
    let avail_top_w = (top_plot.width.saturating_sub(dim_left + dim_right)).max(80) as f64;
    let avail_top_h = (top_plot.height.saturating_sub(dim_top + dim_bottom)).max(80) as f64;

    let front_vert_m = scene_h.max(PERSON_HEIGHT_M);
    let ppm = (avail_front_w / scene_w)
        .min(avail_front_h / front_vert_m)
        .min(avail_side_w / scene_d)
        .min(avail_side_h / front_vert_m)
        .min(avail_top_w / scene_w)
        .min(avail_top_h / scene_d);

    // Exact integer pixel extents for the bounding box and reference persons.
    let width_px = (scene_w * ppm).round().max(1.0) as u32;
    let depth_px = (scene_d * ppm).round().max(1.0) as u32;
    let height_px = (scene_h * ppm).round().max(1.0) as u32;
    let real_person_px = (PERSON_HEIGHT_M * ppm).round().max(1.0) as u32;
    let model_person_scene_m = PERSON_HEIGHT_M / scale;
    let model_person_px = if is_model {
        Some((model_person_scene_m * ppm).round().max(1.0) as u32)
    } else {
        None
    };

    // Draw top header bar
    draw_header(
        &mut canvas,
        canvas_w,
        header_h,
        &input.name,
        &summary_line,
        grid_step_scene_m,
        grid_step_real_m,
        &scale_label,
        is_model,
    );

    // Draw the three panel cards & headers
    let grid_badge = if is_model {
        format!(
            "grid {} m ({} m real)",
            fmt_m(grid_step_scene_m),
            fmt_m(grid_step_real_m)
        )
    } else {
        format!("grid {} m", fmt_m(grid_step_scene_m))
    };

    draw_panel_chrome(
        &mut canvas,
        front_panel,
        panel_title_h,
        "FRONT (-Y -> +Y)  X width x Z height  + PERSON",
        &grid_badge,
    );
    draw_panel_chrome(
        &mut canvas,
        side_panel,
        panel_title_h,
        "SIDE  (Y depth x Z height)",
        &grid_badge,
    );
    draw_panel_chrome(
        &mut canvas,
        top_panel,
        panel_title_h,
        "TOP PLAN  (X width x Y depth)",
        &grid_badge,
    );

    // Shared ground line for Front and Side views so vertical alignment is immediate.
    let ground_y = (front_plot.bottom() - dim_bottom) as i32;

    // 1. FRONT VIEW (X horizontal, Z vertical up)
    let front_obj_x0 =
        (front_plot.x + dim_left) as i32 + ((avail_front_w as i32 - width_px as i32).max(0) / 3);
    draw_ortho_grid(
        &mut canvas,
        front_plot,
        front_obj_x0,
        ground_y,
        grid_step_scene_m,
        ppm,
        true,
    );
    // Ground line
    canvas.fill_rect(
        front_plot.x as i32 + 12,
        ground_y,
        front_plot.width as i32 - 24,
        2,
        COLOR_GROUND,
    );
    // Draw object boxes in Front projection
    for b in &input.boxes {
        let lo = b.min_corner();
        let hi = b.max_corner();
        let x0 = front_obj_x0 + ((lo[0] - min_c[0]) * ppm).round() as i32;
        let x1 = (front_obj_x0 + ((hi[0] - min_c[0]) * ppm).round() as i32).max(x0 + 1);
        let y_top = ground_y - ((hi[2] - min_c[2]) * ppm).round() as i32;
        let y_bot = (ground_y - ((lo[2] - min_c[2]) * ppm).round() as i32).max(y_top + 1);
        canvas.fill_rect(x0, y_top, x1 - x0, y_bot - y_top, COLOR_OBJECT_FILL);
        canvas.stroke_rect_inside(x0, y_top, x1 - x0, y_bot - y_top, 2, COLOR_OBJECT_BORDER);
    }

    let front_obj_x1 = front_obj_x0 + width_px as i32;
    let front_obj_y_top = ground_y - height_px as i32;

    // Dimension lines: Front Width (X) and Height (Z)
    let w_label = format_dim_label("W", scene_w, real_w);
    let h_label = format_dim_label("H", scene_h, real_h);
    draw_horizontal_dimension(
        &mut canvas,
        front_obj_x0,
        front_obj_x1,
        ground_y + 12,
        ground_y + 52,
        &w_label,
        front_plot,
    );
    draw_vertical_dimension(
        &mut canvas,
        front_obj_x0 - 14,
        front_obj_x0 - 52,
        front_obj_y_top,
        ground_y,
        &h_label,
        front_plot,
    );

    // Reference Person(s) standing on ground_y beside the object
    let real_person_w_est = ((real_person_px as f64) * 0.30).ceil().max(10.0) as i32;
    let real_person_cx = (front_obj_x1 + 56 + real_person_w_est / 2)
        .min(front_plot.right() as i32 - if is_model { 185 } else { 95 });
    canvas.draw_person_silhouette(
        real_person_cx,
        ground_y,
        real_person_px as i32,
        COLOR_REAL_PERSON,
    );

    // Callout for real person
    let real_person_top = ground_y - real_person_px as i32;
    let real_tag = if is_model {
        format!("real person {} m", fmt_m(PERSON_HEIGHT_M))
    } else {
        format!("person {} m", fmt_m(PERSON_HEIGHT_M))
    };
    let real_label_y = (real_person_top - 42).max(front_plot.y as i32 + 46);
    canvas.draw_dashed_vline(
        real_person_cx,
        real_label_y + 22,
        real_person_top - 4,
        3,
        3,
        COLOR_REAL_PERSON_INK,
    );
    let real_label_cx = real_person_cx
        .max(front_plot.x as i32 + 95)
        .min(front_plot.right() as i32 - 95);
    draw_text_pill_centered(
        &mut canvas,
        real_label_cx,
        real_label_y + 11,
        &real_tag,
        14.0,
        COLOR_REAL_PERSON_INK,
        COLOR_PILL_BG,
        Some(COLOR_REAL_PERSON_INK),
        6,
        3,
        true,
    );

    // Second person for models: person of the model's world (1.75 / scale m in scene)
    if let Some(m_px) = model_person_px {
        let model_person_cx = (real_person_cx + (real_person_w_est / 2).max(24) + 86)
            .min(front_plot.right() as i32 - 64);
        canvas.draw_person_silhouette(model_person_cx, ground_y, m_px as i32, COLOR_MODEL_PERSON);

        let model_top = ground_y - m_px as i32;
        let m_tag_1 = format!("model person {} m", fmt_m(model_person_scene_m));
        let m_tag_2 = format!("({} m real)", fmt_m(PERSON_HEIGHT_M));
        let m_label_y = (model_top - 86)
            .min(real_label_y - 54)
            .max(front_plot.y as i32 + 46);
        // Place model label comfortably above if real person is short, or to the right/above if tall
        let label_top_y = if real_person_px > 90 {
            (model_top - 64).max(front_plot.y as i32 + 52)
        } else {
            m_label_y
        };
        canvas.draw_dashed_vline(
            model_person_cx,
            label_top_y + 40,
            model_top - 3,
            3,
            3,
            COLOR_MODEL_PERSON_INK,
        );
        let m_cx = model_person_cx
            .max(front_plot.x as i32 + 100)
            .min(front_plot.right() as i32 - 105);
        draw_text_pill_centered(
            &mut canvas,
            m_cx,
            label_top_y + 10,
            &m_tag_1,
            13.0,
            COLOR_MODEL_PERSON_INK,
            COLOR_PILL_BG,
            Some(COLOR_MODEL_PERSON_INK),
            5,
            2,
            true,
        );
        draw_text_pill_centered(
            &mut canvas,
            m_cx,
            label_top_y + 30,
            &m_tag_2,
            12.0,
            COLOR_MODEL_PERSON_INK,
            COLOR_PILL_BG,
            None,
            4,
            1,
            false,
        );
    }

    // 2. SIDE VIEW (Y depth horizontal, Z height vertical up, aligned on ground_y)
    let side_obj_x0 =
        (side_plot.x + dim_left) as i32 + ((avail_side_w as i32 - depth_px as i32).max(0) / 2);
    draw_ortho_grid(
        &mut canvas,
        side_plot,
        side_obj_x0,
        ground_y,
        grid_step_scene_m,
        ppm,
        true,
    );
    canvas.fill_rect(
        side_plot.x as i32 + 12,
        ground_y,
        side_plot.width as i32 - 24,
        2,
        COLOR_GROUND,
    );
    for b in &input.boxes {
        let lo = b.min_corner();
        let hi = b.max_corner();
        let x0 = side_obj_x0 + ((lo[1] - min_c[1]) * ppm).round() as i32;
        let x1 = (side_obj_x0 + ((hi[1] - min_c[1]) * ppm).round() as i32).max(x0 + 1);
        let y_top = ground_y - ((hi[2] - min_c[2]) * ppm).round() as i32;
        let y_bot = (ground_y - ((lo[2] - min_c[2]) * ppm).round() as i32).max(y_top + 1);
        canvas.fill_rect(x0, y_top, x1 - x0, y_bot - y_top, COLOR_OBJECT_FILL);
        canvas.stroke_rect_inside(x0, y_top, x1 - x0, y_bot - y_top, 2, COLOR_OBJECT_BORDER);
    }
    let side_obj_x1 = side_obj_x0 + depth_px as i32;
    let side_obj_y_top = ground_y - height_px as i32;

    let d_label = format_dim_label("D", scene_d, real_d);
    draw_horizontal_dimension(
        &mut canvas,
        side_obj_x0,
        side_obj_x1,
        ground_y + 12,
        ground_y + 52,
        &d_label,
        side_plot,
    );
    draw_vertical_dimension(
        &mut canvas,
        side_obj_x0 - 14,
        side_obj_x0 - 52,
        side_obj_y_top,
        ground_y,
        &h_label,
        side_plot,
    );

    // 3. TOP VIEW (X width horizontal, Y depth vertical; -Y front at bottom)
    let top_obj_x0 =
        (top_plot.x + dim_left) as i32 + ((avail_top_w as i32 - width_px as i32).max(0) / 2);
    let top_obj_y_bot = (top_plot.bottom() - dim_bottom) as i32
        - ((avail_top_h as i32 - depth_px as i32).max(0) / 2);
    let top_obj_y_top = top_obj_y_bot - depth_px as i32;

    draw_ortho_grid(
        &mut canvas,
        top_plot,
        top_obj_x0,
        top_obj_y_bot,
        grid_step_scene_m,
        ppm,
        false,
    );
    for b in &input.boxes {
        let lo = b.min_corner();
        let hi = b.max_corner();
        let x0 = top_obj_x0 + ((lo[0] - min_c[0]) * ppm).round() as i32;
        let x1 = (top_obj_x0 + ((hi[0] - min_c[0]) * ppm).round() as i32).max(x0 + 1);
        let y_top = top_obj_y_bot - ((hi[1] - min_c[1]) * ppm).round() as i32;
        let y_bot = (top_obj_y_bot - ((lo[1] - min_c[1]) * ppm).round() as i32).max(y_top + 1);
        canvas.fill_rect(x0, y_top, x1 - x0, y_bot - y_top, COLOR_OBJECT_FILL);
        canvas.stroke_rect_inside(x0, y_top, x1 - x0, y_bot - y_top, 2, COLOR_OBJECT_BORDER);
    }

    draw_horizontal_dimension(
        &mut canvas,
        top_obj_x0,
        top_obj_x0 + width_px as i32,
        top_obj_y_bot + 12,
        top_obj_y_bot + 52,
        &w_label,
        top_plot,
    );
    draw_vertical_dimension(
        &mut canvas,
        top_obj_x0 - 14,
        top_obj_x0 - 52,
        top_obj_y_top,
        top_obj_y_bot,
        &d_label,
        top_plot,
    );
    draw_text_centered(
        &mut canvas,
        top_obj_x0 + width_px as i32 / 2,
        top_plot.bottom() as i32 - 24,
        "FRONT (-Y)",
        13.0,
        COLOR_MUTED_INK,
        true,
    );

    // 4. Bottom Facts Strip
    let facts_y = front_panel.bottom() + gap;
    let facts_rect = RectPx::new(outer_pad, facts_y, canvas_w - 2 * outer_pad, facts_h);
    draw_facts_strip(
        &mut canvas,
        facts_rect,
        [scene_w, scene_d, scene_h],
        [real_w, real_d, real_h],
        &scale_label,
        grid_step_scene_m,
        ppm,
        real_person_px,
        model_person_scene_m,
        model_person_px,
        is_model,
    );

    // 5. Optional Stone Detail Panel (`docs/SCALE.md`, section 5.5)
    let mut stone_rect_opt = None;
    let mut stone_measure_opt = None;
    if let Some(stone) = &input.stone {
        let sy = facts_rect.bottom() + gap;
        let sh = stone_panel_h - gap;
        let stone_panel = RectPx::new(outer_pad, sy, canvas_w - 2 * outer_pad, sh);
        let measure = draw_stone_panel(&mut canvas, stone_panel, stone, scale, is_model);
        stone_rect_opt = Some(RectPx::new(
            stone_panel.x + 1,
            stone_panel.y + panel_title_h,
            stone_panel.width - 2,
            stone_panel.height - panel_title_h - 1,
        ));
        stone_measure_opt = Some(measure);
    }

    let mut persons = vec![PersonMeasure {
        role: "real".to_string(),
        scene_height_m: PERSON_HEIGHT_M,
        real_height_m: PERSON_HEIGHT_M,
        height_px: real_person_px,
    }];
    if let Some(m_px) = model_person_px {
        persons.push(PersonMeasure {
            role: "model".to_string(),
            scene_height_m: model_person_scene_m,
            real_height_m: PERSON_HEIGHT_M,
            height_px: m_px,
        });
    }

    let data = ScaleSheetData {
        schema: "rendom.scale_sheet/1".to_string(),
        name: input.name.clone(),
        class: input.class_name.clone(),
        allowed_range,
        scale,
        scale_label,
        is_model,
        scene_size_m: [scene_w, scene_d, scene_h],
        real_size_m: [real_w, real_d, real_h],
        grid_step_scene_m,
        grid_step_real_m,
        pixels_per_scene_metre: ppm,
        measured_pixels: MeasuredPixels {
            width_px,
            depth_px,
            height_px,
            real_person_px,
            model_person_px,
        },
        persons,
        as_high_as_persons_scene: as_high_as_scene,
        as_high_as_persons_real: as_high_as_real,
        summary_line,
        stone: stone_measure_opt,
        image_size: [canvas_w, canvas_h],
        views: ScaleViewRects {
            front: front_plot,
            side: side_plot,
            top: top_plot,
            stone: stone_rect_opt,
        },
    };

    let image = canvas.into_image()?;
    Ok(ScaleSheetResult { image, data })
}

fn validate_input(input: &ScaleSheetInput, options: &ScaleSheetOptions) -> Result<(), Error> {
    if input.name.trim().is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "size.missing",
            "scale sheet object name is empty",
            "provide a non-empty name for the object",
        ));
    }
    if input.class_name.trim().is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "size.missing",
            format!("object '{}' has no class", input.name),
            "provide a class from docs/SCALE.md section 3 (e.g. 'tower', 'hall', 'free')",
        ));
    }
    if input.boxes.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "size.missing",
            format!("object '{}' has no boxes", input.name),
            "provide at least one ScaleBox with positive width, depth and height",
        ));
    }
    for b in &input.boxes {
        for (idx, &v) in b.size.iter().enumerate() {
            if !v.is_finite() || v <= 0.0 {
                let axis = ["width (x)", "depth (y)", "height (z)"][idx];
                return Err(Error::new(
                    Failure::Refused,
                    "size.missing",
                    format!("box '{}' has non-positive {axis}: {v}", b.name),
                    "give positive finite metres for [width, depth, height]",
                ));
            }
        }
        for &c in &b.center {
            if !c.is_finite() {
                return Err(Error::new(
                    Failure::Refused,
                    "size.missing",
                    format!("box '{}' has non-finite centre coordinates", b.name),
                    "give finite metres for box centre [x, y, z]",
                ));
            }
        }
    }
    if !input.scale.is_finite() || input.scale <= 0.0 {
        return Err(Error::new(
            Failure::Refused,
            "sheet.invalid_option",
            format!("scale must be positive and finite, got {}", input.scale),
            "use 1.0 for 1:1 or a positive scale such as 24.0 for 1:24",
        ));
    }
    if let Some(stone) = &input.stone {
        for &v in &stone.size_m {
            if !v.is_finite() || v <= 0.0 {
                return Err(Error::new(
                    Failure::Refused,
                    "size.missing",
                    format!(
                        "stone size must be positive and finite, got {:?}",
                        stone.size_m
                    ),
                    "give positive stone [length, depth, height] in metres",
                ));
            }
        }
    }
    if options.width < 1200 || options.height < 800 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            format!(
                "scale sheet canvas {}x{} is too small for readable marks",
                options.width, options.height
            ),
            "use at least 1200x800 (default 1920x1160)",
        ));
    }
    Ok(())
}

fn format_dim_label(prefix: &str, scene_m: f64, real_m: f64) -> String {
    format!("{prefix} {} m (real {} m)", fmt_m(scene_m), fmt_m(real_m))
}

#[allow(clippy::too_many_arguments)]
fn draw_header(
    canvas: &mut Canvas,
    width: u32,
    height: u32,
    name: &str,
    summary_line: &str,
    grid_step_scene_m: f64,
    grid_step_real_m: f64,
    scale_label: &str,
    is_model: bool,
) {
    canvas.fill_rect(0, 0, width as i32, height as i32, COLOR_HEADER_BG);
    let title = format!("SCALE SHEET  —  {name}");
    draw_text(canvas, 24, 14, &title, 26.0, COLOR_HEADER_TITLE, true);

    let badge = if is_model {
        format!(
            "SCALE {scale_label}  |  GRID {} m ({} m real)",
            fmt_m(grid_step_scene_m),
            fmt_m(grid_step_real_m)
        )
    } else {
        format!(
            "SCALE {scale_label}  |  GRID {} m",
            fmt_m(grid_step_scene_m)
        )
    };
    let (bw, _) = measure_text(&badge, 16.0, true);
    draw_text_pill(
        canvas,
        width as i32 - bw as i32 - 44,
        16,
        &badge,
        16.0,
        COLOR_BADGE_FG,
        COLOR_BADGE_BG,
        Some(COLOR_BADGE_FG),
        10,
        4,
        true,
    );

    // One line of text (`docs/SCALE.md`, section 5.4), scaled down only if extraordinarily long.
    let mut px = 17.0f32;
    let max_w = width - 48;
    while px > 12.0 && measure_text(summary_line, px, false).0 > max_w {
        px -= 1.0;
    }
    draw_text(canvas, 24, 58, summary_line, px, COLOR_HEADER_SUB, false);
}

fn draw_panel_chrome(
    canvas: &mut Canvas,
    panel: RectPx,
    title_h: u32,
    title: &str,
    grid_badge: &str,
) {
    canvas.fill_rect(
        panel.x as i32,
        panel.y as i32,
        panel.width as i32,
        panel.height as i32,
        COLOR_PANEL_BG,
    );
    canvas.fill_rect(
        panel.x as i32,
        panel.y as i32,
        panel.width as i32,
        title_h as i32,
        COLOR_PANEL_TITLE_BG,
    );
    canvas.stroke_rect_inside(
        panel.x as i32,
        panel.y as i32,
        panel.width as i32,
        panel.height as i32,
        1,
        COLOR_PANEL_BORDER,
    );
    canvas.draw_hline(
        panel.x as i32,
        panel.right() as i32,
        (panel.y + title_h) as i32,
        COLOR_PANEL_BORDER,
    );
    draw_text(
        canvas,
        panel.x as i32 + 12,
        panel.y as i32 + 10,
        title,
        15.0,
        COLOR_INK,
        true,
    );
    draw_text_right(
        canvas,
        panel.right() as i32 - 12,
        panel.y as i32 + 11,
        grid_badge,
        13.0,
        COLOR_MUTED_INK,
        true,
    );
}

/// Draws a regular orthographic metre grid inside `plot` anchored at `(origin_x, origin_y)`.
fn draw_ortho_grid(
    canvas: &mut Canvas,
    plot: RectPx,
    origin_x: i32,
    origin_y: i32,
    grid_step_m: f64,
    ppm: f64,
    label_vertical_from_zero: bool,
) {
    let step_px = grid_step_m * ppm;
    if step_px < 4.0 {
        return;
    }
    let left = plot.x as i32 + 2;
    let right = plot.right() as i32 - 2;
    let top = plot.y as i32 + 2;
    let bottom = plot.bottom() as i32 - 2;

    // Vertical grid lines (constant X or Y)
    let k_min_x = ((left - origin_x) as f64 / step_px).ceil() as i32;
    let k_max_x = ((right - origin_x) as f64 / step_px).floor() as i32;
    for k in k_min_x..=k_max_x {
        let gx = origin_x + (k as f64 * step_px).round() as i32;
        if gx <= left || gx >= right {
            continue;
        }
        canvas.draw_vline(gx, top, bottom, COLOR_GRID_MAJOR);
        if k >= 0 && step_px >= 34.0 {
            let lbl = format!("{}m", fmt_m(k as f64 * grid_step_m));
            draw_text_centered(canvas, gx, top + 6, &lbl, 11.0, COLOR_MUTED_INK, false);
        }
    }

    // Horizontal grid lines (constant Z or Y)
    let k_min_y = ((origin_y - bottom) as f64 / step_px).ceil() as i32;
    let k_max_y = ((origin_y - top) as f64 / step_px).floor() as i32;
    for k in k_min_y..=k_max_y {
        let gy = origin_y - (k as f64 * step_px).round() as i32;
        if gy <= top + 20 || gy >= bottom {
            continue;
        }
        canvas.draw_hline(left, right, gy, COLOR_GRID_MAJOR);
        if (label_vertical_from_zero && k >= 0 || !label_vertical_from_zero && k >= 0)
            && step_px >= 28.0
        {
            let lbl = format!("{}m", fmt_m(k as f64 * grid_step_m));
            draw_text(
                canvas,
                left + 6,
                gy - 14,
                &lbl,
                11.0,
                COLOR_MUTED_INK,
                false,
            );
        }
    }
}

/// Draws a horizontal dimension line below an object edge with extension lines and text pill.
fn draw_horizontal_dimension(
    canvas: &mut Canvas,
    x0: i32,
    x1_excl: i32,
    ext_start_y: i32,
    dim_y: i32,
    label: &str,
    bounds: RectPx,
) {
    canvas.draw_vline(x0, ext_start_y, dim_y + 8, COLOR_DIM_EXT);
    canvas.draw_vline(x1_excl - 1, ext_start_y, dim_y + 8, COLOR_DIM_EXT);
    canvas.draw_dim_arrow_h(x0, x1_excl, dim_y, COLOR_DIM_LINE);

    let (tw, _) = measure_text(label, 14.0, true);
    let half = (tw as i32 + 16) / 2;
    let cx = ((x0 + x1_excl) / 2)
        .max(bounds.x as i32 + half + 8)
        .min(bounds.right() as i32 - half - 8);
    draw_text_pill_centered(
        canvas,
        cx,
        dim_y + 24,
        label,
        14.0,
        COLOR_INK,
        COLOR_PILL_BG,
        Some(COLOR_PILL_BORDER),
        6,
        3,
        true,
    );
}

/// Draws a vertical dimension line to the left of an object edge with extension lines and pill.
fn draw_vertical_dimension(
    canvas: &mut Canvas,
    ext_start_x: i32,
    dim_x: i32,
    y_top: i32,
    y_bot_excl: i32,
    label: &str,
    bounds: RectPx,
) {
    canvas.draw_hline(dim_x - 8, ext_start_x, y_top, COLOR_DIM_EXT);
    canvas.draw_hline(dim_x - 8, ext_start_x, y_bot_excl - 1, COLOR_DIM_EXT);
    canvas.draw_dim_arrow_v(dim_x, y_top, y_bot_excl, COLOR_DIM_LINE);

    let cy = (y_top + y_bot_excl) / 2;
    // Split label onto 2 compact lines if wide so it stays cleanly to the left of the object.
    let (tw, _) = measure_text(label, 13.0, true);
    let max_left_w = (dim_x - 8 - bounds.x as i32 - 8).max(80) as u32;
    if tw + 12 <= max_left_w {
        let px = (dim_x - 10 - (tw as i32 + 12)).max(bounds.x as i32 + 6);
        draw_text_pill(
            canvas,
            px,
            cy - 11,
            label,
            13.0,
            COLOR_INK,
            COLOR_PILL_BG,
            Some(COLOR_PILL_BORDER),
            5,
            3,
            true,
        );
    } else if let Some((first, second)) = label.split_once(" (") {
        let second = format!("({second}");
        let w1 = measure_text(first, 13.0, true).0;
        let w2 = measure_text(&second, 12.0, false).0;
        let box_w = w1.max(w2) as i32 + 12;
        let bx = (dim_x - 8 - box_w).max(bounds.x as i32 + 6);
        let by = (cy - 20).max(bounds.y as i32 + 24);
        canvas.fill_rect(bx, by, box_w, 38, COLOR_PILL_BG);
        canvas.stroke_rect_inside(bx, by, box_w, 38, 1, COLOR_PILL_BORDER);
        draw_text(canvas, bx + 6, by + 3, first, 13.0, COLOR_INK, true);
        draw_text(
            canvas,
            bx + 6,
            by + 20,
            &second,
            12.0,
            COLOR_MUTED_INK,
            false,
        );
    } else {
        let px = (dim_x - 10 - (tw as i32 + 12)).max(bounds.x as i32 + 6);
        draw_text_pill(
            canvas,
            px,
            cy - 11,
            label,
            12.0,
            COLOR_INK,
            COLOR_PILL_BG,
            Some(COLOR_PILL_BORDER),
            5,
            2,
            true,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_facts_strip(
    canvas: &mut Canvas,
    rect: RectPx,
    scene: [f64; 3],
    real: [f64; 3],
    scale_label: &str,
    grid_step_scene_m: f64,
    ppm: f64,
    real_person_px: u32,
    model_person_scene_m: f64,
    model_person_px: Option<u32>,
    is_model: bool,
) {
    canvas.fill_rect(
        rect.x as i32,
        rect.y as i32,
        rect.width as i32,
        rect.height as i32,
        COLOR_PANEL_BG,
    );
    canvas.stroke_rect_inside(
        rect.x as i32,
        rect.y as i32,
        rect.width as i32,
        rect.height as i32,
        1,
        COLOR_PANEL_BORDER,
    );

    let cols = 4;
    let col_w = rect.width / cols;
    for i in 1..cols {
        canvas.draw_vline(
            (rect.x + i * col_w) as i32,
            rect.y as i32 + 10,
            rect.bottom() as i32 - 10,
            COLOR_PANEL_BORDER,
        );
    }

    let c0 = rect.x as i32 + 16;
    draw_text(
        canvas,
        c0,
        rect.y as i32 + 12,
        "SCENE SIZE (W x D x H)",
        13.0,
        COLOR_MUTED_INK,
        true,
    );
    draw_text(
        canvas,
        c0,
        rect.y as i32 + 36,
        &format!(
            "{} x {} x {} m",
            fmt_m(scene[0]),
            fmt_m(scene[1]),
            fmt_m(scene[2])
        ),
        20.0,
        COLOR_INK,
        true,
    );

    let c1 = (rect.x + col_w) as i32 + 16;
    draw_text(
        canvas,
        c1,
        rect.y as i32 + 12,
        &format!("REAL SIZE ({scale_label})"),
        13.0,
        COLOR_MUTED_INK,
        true,
    );
    draw_text(
        canvas,
        c1,
        rect.y as i32 + 36,
        &format!(
            "{} x {} x {} m",
            fmt_m(real[0]),
            fmt_m(real[1]),
            fmt_m(real[2])
        ),
        20.0,
        COLOR_INK,
        true,
    );

    let c2 = (rect.x + 2 * col_w) as i32 + 16;
    draw_text(
        canvas,
        c2,
        rect.y as i32 + 12,
        "PROJECTION SCALE & GRID",
        13.0,
        COLOR_MUTED_INK,
        true,
    );
    draw_text(
        canvas,
        c2,
        rect.y as i32 + 36,
        &format!("{ppm:.2} px/m  |  grid {} m", fmt_m(grid_step_scene_m)),
        18.0,
        COLOR_INK,
        true,
    );

    let c3 = (rect.x + 3 * col_w) as i32 + 16;
    draw_text(
        canvas,
        c3,
        rect.y as i32 + 12,
        "REFERENCE PERSONS",
        13.0,
        COLOR_MUTED_INK,
        true,
    );
    if is_model {
        let m_px = model_person_px.unwrap_or(0);
        draw_text(
            canvas,
            c3,
            rect.y as i32 + 34,
            &format!("real 1.75 m ({real_person_px} px)"),
            15.0,
            COLOR_REAL_PERSON_INK,
            true,
        );
        draw_text(
            canvas,
            c3,
            rect.y as i32 + 56,
            &format!("model {} m ({m_px} px)", fmt_m(model_person_scene_m)),
            15.0,
            COLOR_MODEL_PERSON_INK,
            true,
        );
    } else {
        draw_text(
            canvas,
            c3,
            rect.y as i32 + 38,
            &format!("person 1.75 m ({real_person_px} px)"),
            17.0,
            COLOR_REAL_PERSON_INK,
            true,
        );
    }
}

fn draw_stone_panel(
    canvas: &mut Canvas,
    panel: RectPx,
    stone: &StoneSpec,
    scale: f64,
    is_model: bool,
) -> StoneMeasure {
    let title_h: u32 = 38;
    draw_panel_chrome(
        canvas,
        panel,
        title_h,
        "STONE DETAIL — ONE STONE BESIDE A HAND'S WIDTH (0.10 m)",
        "SAME SCALE",
    );

    let real_s = [
        stone.size_m[0] * scale,
        stone.size_m[1] * scale,
        stone.size_m[2] * scale,
    ];
    let plot_x = panel.x as i32 + 24;
    let plot_y = (panel.y + title_h) as i32 + 12;
    let plot_w = panel.width as i32 - 48;
    let plot_h = (panel.height - title_h) as i32 - 24;

    // Fit stone (length x height in real m) + gap + 0.10 m hand bar in one shared real-metre scale.
    let avail_w = (plot_w - 520).max(200) as f64;
    let avail_h = (plot_h - 56).max(40) as f64;
    let total_m_w = real_s[0] + HAND_WIDTH_M;
    let stone_ppm = (avail_w / total_m_w)
        .min(avail_h / real_s[2].max(HAND_WIDTH_M))
        .max(1.0);

    let stone_w_px = (real_s[0] * stone_ppm).round().max(1.0) as u32;
    let stone_h_px = (real_s[2] * stone_ppm).round().max(1.0) as u32;
    let hand_w_px = (HAND_WIDTH_M * stone_ppm).round().max(1.0) as u32;
    let hand_h_px = (0.04 * stone_ppm).round().clamp(14.0, avail_h) as u32;

    let base_y = plot_y + plot_h - 36;
    let stone_x0 = plot_x + 120;
    let stone_y0 = base_y - stone_h_px as i32;

    canvas.fill_rect(
        stone_x0,
        stone_y0,
        stone_w_px as i32,
        stone_h_px as i32,
        COLOR_STONE_FILL,
    );
    canvas.stroke_rect_inside(
        stone_x0,
        stone_y0,
        stone_w_px as i32,
        stone_h_px as i32,
        2,
        COLOR_STONE_BORDER,
    );
    canvas.draw_dim_arrow_h(
        stone_x0,
        stone_x0 + stone_w_px as i32,
        base_y + 8,
        COLOR_DIM_LINE,
    );
    draw_text_centered(
        canvas,
        stone_x0 + stone_w_px as i32 / 2,
        base_y + 16,
        &format!("stone {} m", fmt_m(real_s[0])),
        13.0,
        COLOR_INK,
        true,
    );
    canvas.draw_dim_arrow_v(stone_x0 - 16, stone_y0, base_y, COLOR_DIM_LINE);
    draw_text_right(
        canvas,
        stone_x0 - 24,
        (stone_y0 + base_y) / 2 - 8,
        &format!("{} m", fmt_m(real_s[2])),
        13.0,
        COLOR_INK,
        true,
    );

    // Hand-width reference bar (0.10 m) right beside the stone at identical stone_ppm
    let hand_x0 = stone_x0 + stone_w_px as i32 + 64;
    let hand_y0 = base_y - hand_h_px as i32;
    canvas.fill_rect(
        hand_x0,
        hand_y0,
        hand_w_px as i32,
        hand_h_px as i32,
        COLOR_HAND_FILL,
    );
    canvas.stroke_rect_inside(
        hand_x0,
        hand_y0,
        hand_w_px as i32,
        hand_h_px as i32,
        2,
        COLOR_HAND_BORDER,
    );
    canvas.draw_dim_arrow_h(
        hand_x0,
        hand_x0 + hand_w_px as i32,
        base_y + 8,
        COLOR_DIM_LINE,
    );
    draw_text_centered(
        canvas,
        hand_x0 + hand_w_px as i32 / 2,
        base_y + 16,
        "hand 0.1 m",
        13.0,
        COLOR_INK,
        true,
    );

    // Right-hand textual facts for the stone
    let info_x = (hand_x0 + hand_w_px as i32 + 64).min(panel.right() as i32 - 420);
    draw_text(
        canvas,
        info_x,
        plot_y + 14,
        &format!(
            "Stone real size: {} x {} x {} m",
            fmt_m(real_s[0]),
            fmt_m(real_s[1]),
            fmt_m(real_s[2])
        ),
        16.0,
        COLOR_INK,
        true,
    );
    if is_model {
        draw_text(
            canvas,
            info_x,
            plot_y + 42,
            &format!(
                "Stone scene size: {} x {} x {} m",
                fmt_m(stone.size_m[0]),
                fmt_m(stone.size_m[1]),
                fmt_m(stone.size_m[2])
            ),
            15.0,
            COLOR_MUTED_INK,
            false,
        );
    }
    draw_text(
        canvas,
        info_x,
        plot_y + 72,
        &format!(
            "Hand reference: 0.1 m ({hand_w_px} px) | Stone: {stone_w_px}x{stone_h_px} px @ {stone_ppm:.1} px/m"
        ),
        14.0,
        COLOR_MUTED_INK,
        false,
    );

    StoneMeasure {
        scene_size_m: stone.size_m,
        real_size_m: real_s,
        hand_width_m: HAND_WIDTH_M,
        pixels_per_real_metre: stone_ppm,
        stone_width_px: stone_w_px,
        stone_height_px: stone_h_px,
        hand_width_px: hand_w_px,
    }
}
