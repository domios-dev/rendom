//! Contact sheets and strike (before / at / after) sheets (`docs/AGENT_WORKFLOW.md`, section 7).

use crate::canvas::{Canvas, RectPx, Rgb, image_to_srgb_rgb8_bytes};
use crate::font::{draw_text, draw_text_centered, draw_text_pill, draw_text_right, measure_text};
use rendom_core::{Error, Failure};
use rendom_image::{Frame, Image};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const COLOR_BG: Rgb = [22, 26, 33];
const COLOR_HEADER_BG: Rgb = [16, 20, 26];
const COLOR_TILE_BG: Rgb = [32, 38, 48];
const COLOR_TILE_BORDER: Rgb = [68, 78, 94];
const COLOR_STRIKE_BORDER: Rgb = [245, 184, 65];
const COLOR_TEXT_MAIN: Rgb = [242, 246, 252];
const COLOR_TEXT_MUTED: Rgb = [165, 178, 196];
const COLOR_BADGE_STRIKE_BG: Rgb = [245, 184, 65];
const COLOR_BADGE_STRIKE_FG: Rgb = [22, 24, 28];
const COLOR_BADGE_ROLE_BG: Rgb = [52, 66, 86];
const COLOR_BADGE_ROLE_FG: Rgb = [228, 236, 248];
const COLOR_PLACEHOLDER_BG: Rgb = [42, 46, 54];

/// One frame entry placed onto a contact or strike sheet.
#[derive(Debug, Clone)]
pub struct ContactFrame {
    pub image: Image,
    pub frame_index: u32,
    pub time_seconds: f64,
    pub strike: Option<String>,
    pub role: Option<String>,
}

impl ContactFrame {
    /// Creates a contact-sheet entry from a colour image, frame index, time in seconds and
    /// optional strike name.
    pub fn new(image: Image, frame_index: u32, time_seconds: f64, strike: Option<String>) -> Self {
        Self {
            image,
            frame_index,
            time_seconds,
            strike,
            role: None,
        }
    }

    /// Creates a contact-sheet entry directly from a `rendom_image::Frame`.
    pub fn from_frame(frame: &Frame, strike: Option<String>) -> Result<Self, Error> {
        let color = frame.color().ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "sheet.invalid_image",
                format!("frame {} has no colour layer", frame.metadata().frame_index),
                "render or attach a colour layer before building a contact sheet",
            )
        })?;
        let time_seconds = frame.metadata().tick_seconds().unwrap_or(0.0);
        Ok(Self {
            image: color.image().clone(),
            frame_index: frame.metadata().frame_index,
            time_seconds,
            strike,
            role: None,
        })
    }
}

/// Named strike located at a specific frame index (for [`build_strike_sheet`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrikeMarker {
    pub name: String,
    pub frame_index: u32,
}

impl StrikeMarker {
    pub fn new(name: impl Into<String>, frame_index: u32) -> Self {
        Self {
            name: name.into(),
            frame_index,
        }
    }
}

/// Layout options for contact sheets and strike sheets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactSheetOptions {
    /// Title rendered in the top banner.
    pub title: String,
    /// Number of tiles per row on a general contact sheet (default `6`).
    pub columns: u32,
    /// Maximum tiles allowed on one sheet before returning `sheet.too_many` (default `48`).
    pub max_images: usize,
    /// Width of each thumbnail in pixels (height follows source aspect ratio; default `280`).
    pub thumb_width: u32,
    /// Padding between tiles in pixels (default `14`).
    pub padding: u32,
}

impl Default for ContactSheetOptions {
    fn default() -> Self {
        Self {
            title: "CONTACT SHEET".to_string(),
            columns: 6,
            max_images: 48,
            thumb_width: 280,
            padding: 14,
        }
    }
}

/// Metadata recorded for each tile placed on a contact or strike sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileRecord {
    pub index: usize,
    pub col: u32,
    pub row: u32,
    pub frame_index: Option<u32>,
    pub time_seconds: Option<f64>,
    pub strike: Option<String>,
    pub role: Option<String>,
    pub missing: bool,
    pub rect: RectPx,
}

/// Machine-readable summary of a rendered contact or strike sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetData {
    pub schema: String,
    pub title: String,
    pub columns: u32,
    pub rows: u32,
    pub tile_count: usize,
    pub image_size: [u32; 2],
    pub tiles: Vec<TileRecord>,
}

/// Rendered contact or strike sheet image together with its structured metadata.
#[derive(Debug, Clone)]
pub struct ContactSheetResult {
    pub image: Image,
    pub data: ContactSheetData,
}

/// Returns the smallest positive integer stride `step` such that taking every `step`-th item
/// from `count` items produces at most `max_images` tiles.
pub const fn recommended_step(count: usize, max_images: usize) -> usize {
    if max_images == 0 || count <= max_images {
        1
    } else {
        count.div_ceil(max_images)
    }
}

/// Builds a contact sheet grid from a list of frames, writing time, frame number and strike name
/// onto every tile.
///
/// Refuses with `sheet.too_many` (naming the step that fits) when `frames.len() > options.max_images`.
pub fn build_contact_sheet(
    frames: &[ContactFrame],
    options: &ContactSheetOptions,
) -> Result<ContactSheetResult, Error> {
    validate_contact_options(options)?;
    if frames.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "contact sheet requires at least one frame",
            "provide one or more rendered frames",
        ));
    }
    if frames.len() > options.max_images {
        let step = recommended_step(frames.len(), options.max_images);
        return Err(Error::new(
            Failure::Refused,
            "sheet.too_many",
            format!(
                "{} frames exceed the limit of {} tiles per contact sheet",
                frames.len(),
                options.max_images
            ),
            format!(
                "use step {step} (every {step} frames) to fit within {} tiles",
                options.max_images
            ),
        ));
    }

    let entries: Vec<TileSlot<'_>> = frames
        .iter()
        .map(|f| TileSlot {
            frame: Some(f),
            frame_index: Some(f.frame_index),
            time_seconds: Some(f.time_seconds),
            strike: f.strike.clone(),
            role: f.role.clone(),
            highlight: f.strike.is_some(),
            missing_label: None,
        })
        .collect();

    let cols = options.columns.min(entries.len() as u32).max(1);
    render_tile_grid(&entries, cols, options, "rendom.contact_sheet/1")
}

/// Builds a strike sheet showing three columns per strike: **before** (`frame - 1`), **at**
/// (`frame`), and **after** (`frame + 1`).
///
/// Strikes are sorted deterministically by `(frame_index, name)`. If `strikes` is empty, strikes
/// are collected automatically from any `frames` that have `strike: Some(...)`.
pub fn build_strike_sheet(
    frames: &[ContactFrame],
    strikes: &[StrikeMarker],
    options: &ContactSheetOptions,
) -> Result<ContactSheetResult, Error> {
    validate_contact_options(options)?;
    if frames.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "strike sheet requires at least one frame",
            "provide rendered frames covering the strike moments",
        ));
    }

    let mut resolved_strikes: Vec<StrikeMarker> = if strikes.is_empty() {
        frames
            .iter()
            .filter_map(|f| {
                f.strike
                    .as_ref()
                    .map(|name| StrikeMarker::new(name.clone(), f.frame_index))
            })
            .collect()
    } else {
        strikes.to_vec()
    };

    if resolved_strikes.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "sheet.empty",
            "no strikes were provided or attached to frames",
            "pass at least one StrikeMarker or tag frames with a strike name",
        ));
    }

    resolved_strikes.sort_by(|a, b| a.frame_index.cmp(&b.frame_index).then(a.name.cmp(&b.name)));
    let total_tiles = resolved_strikes.len() * 3;
    if total_tiles > options.max_images {
        let max_strikes = (options.max_images / 3).max(1);
        let step = recommended_step(resolved_strikes.len(), max_strikes);
        return Err(Error::new(
            Failure::Refused,
            "sheet.too_many",
            format!(
                "{} strikes ({} tiles: before/at/after) exceed limit of {} tiles",
                resolved_strikes.len(),
                total_tiles,
                options.max_images
            ),
            format!(
                "use step {step} (every {step} strikes) to fit within {} tiles",
                options.max_images
            ),
        ));
    }

    let by_index: BTreeMap<u32, &ContactFrame> =
        frames.iter().map(|f| (f.frame_index, f)).collect();

    let mut slots = Vec::with_capacity(total_tiles);
    for strike in &resolved_strikes {
        // BEFORE (frame_index - 1)
        let before_idx = strike.frame_index.checked_sub(1);
        let before_frame = before_idx.and_then(|idx| by_index.get(&idx).copied());
        slots.push(TileSlot {
            frame: before_frame,
            frame_index: before_idx,
            time_seconds: before_frame.map(|f| f.time_seconds),
            strike: Some(strike.name.clone()),
            role: Some("BEFORE".to_string()),
            highlight: false,
            missing_label: if before_frame.is_none() {
                Some(match before_idx {
                    Some(i) => format!("MISSING f{i:04}"),
                    None => "START OF FILM".to_string(),
                })
            } else {
                None
            },
        });

        // AT STRIKE (frame_index)
        let at_frame = by_index.get(&strike.frame_index).copied();
        slots.push(TileSlot {
            frame: at_frame,
            frame_index: Some(strike.frame_index),
            time_seconds: at_frame.map(|f| f.time_seconds),
            strike: Some(strike.name.clone()),
            role: Some("AT STRIKE".to_string()),
            highlight: true,
            missing_label: if at_frame.is_none() {
                Some(format!("MISSING f{:04}", strike.frame_index))
            } else {
                None
            },
        });

        // AFTER (frame_index + 1)
        let after_idx = strike.frame_index.checked_add(1);
        let after_frame = after_idx.and_then(|idx| by_index.get(&idx).copied());
        slots.push(TileSlot {
            frame: after_frame,
            frame_index: after_idx,
            time_seconds: after_frame.map(|f| f.time_seconds),
            strike: Some(strike.name.clone()),
            role: Some("AFTER".to_string()),
            highlight: false,
            missing_label: if after_frame.is_none() {
                Some(match after_idx {
                    Some(i) => format!("MISSING f{i:04}"),
                    None => "END OF FILM".to_string(),
                })
            } else {
                None
            },
        });
    }

    let mut strike_opts = options.clone();
    if strike_opts.title == "CONTACT SHEET" {
        strike_opts.title = "STRIKE SHEET (BEFORE / AT / AFTER)".to_string();
    }
    render_tile_grid(&slots, 3, &strike_opts, "rendom.strike_sheet/1")
}

struct TileSlot<'a> {
    frame: Option<&'a ContactFrame>,
    frame_index: Option<u32>,
    time_seconds: Option<f64>,
    strike: Option<String>,
    role: Option<String>,
    highlight: bool,
    missing_label: Option<String>,
}

fn validate_contact_options(options: &ContactSheetOptions) -> Result<(), Error> {
    if options.columns == 0 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            "columns must be at least 1",
            "set columns >= 1",
        ));
    }
    if options.max_images == 0 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            "max_images must be at least 1",
            "set max_images >= 1",
        ));
    }
    if options.thumb_width < 80 {
        return Err(Error::new(
            Failure::Usage,
            "sheet.invalid_option",
            format!(
                "thumb_width {} is too narrow for readable captions",
                options.thumb_width
            ),
            "use thumb_width >= 80 (default 280)",
        ));
    }
    Ok(())
}

fn render_tile_grid(
    slots: &[TileSlot<'_>],
    cols: u32,
    options: &ContactSheetOptions,
    schema: &str,
) -> Result<ContactSheetResult, Error> {
    // Determine thumbnail height from the first available image's aspect ratio.
    let first_size = slots
        .iter()
        .find_map(|s| s.frame.map(|f| f.image.size()))
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "sheet.empty",
                "none of the requested tiles have an image",
                "ensure the provided frames include the requested indices",
            )
        })?;

    let thumb_w = options.thumb_width;
    let thumb_h = ((thumb_w as f64) * (first_size.height as f64) / (first_size.width as f64))
        .round()
        .clamp(64.0, 900.0) as u32;

    let pad = options.padding;
    let header_h: u32 = 60;
    let caption_h: u32 = 54;
    let border_pad: u32 = 4;
    let tile_w = thumb_w + 2 * border_pad;
    let tile_h = thumb_h + caption_h + 2 * border_pad;

    let rows = (slots.len() as u32).div_ceil(cols);
    let canvas_w = pad + cols * (tile_w + pad);
    let canvas_h = header_h + pad + rows * (tile_h + pad);

    let mut canvas = Canvas::new(canvas_w, canvas_h, COLOR_BG)?;

    // Top banner
    canvas.fill_rect(0, 0, canvas_w as i32, header_h as i32, COLOR_HEADER_BG);
    draw_text(
        &mut canvas,
        pad as i32,
        16,
        &options.title,
        22.0,
        COLOR_TEXT_MAIN,
        true,
    );
    let right_summary = format!(
        "{} tiles  |  {}x{} grid  |  src {}x{}",
        slots.len(),
        cols,
        rows,
        first_size.width,
        first_size.height
    );
    draw_text_right(
        &mut canvas,
        (canvas_w - pad) as i32,
        21,
        &right_summary,
        14.0,
        COLOR_TEXT_MUTED,
        false,
    );

    let mut records = Vec::with_capacity(slots.len());

    for (idx, slot) in slots.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let tx = pad + col * (tile_w + pad);
        let ty = header_h + pad + row * (tile_h + pad);

        canvas.fill_rect(
            tx as i32,
            ty as i32,
            tile_w as i32,
            tile_h as i32,
            COLOR_TILE_BG,
        );
        let border_col = if slot.highlight {
            COLOR_STRIKE_BORDER
        } else {
            COLOR_TILE_BORDER
        };
        let border_t = if slot.highlight { 3 } else { 1 };
        canvas.stroke_rect_inside(
            tx as i32,
            ty as i32,
            tile_w as i32,
            tile_h as i32,
            border_t,
            border_col,
        );

        let img_x = (tx + border_pad) as i32;
        let img_y = (ty + border_pad) as i32;

        if let Some(frame) = slot.frame {
            let (sw, sh, bytes) = image_to_srgb_rgb8_bytes(&frame.image)?;
            canvas.blit_rgb8_resized(&bytes, sw, sh, img_x, img_y, thumb_w, thumb_h);
        } else {
            canvas.fill_rect(
                img_x,
                img_y,
                thumb_w as i32,
                thumb_h as i32,
                COLOR_PLACEHOLDER_BG,
            );
            let msg = slot.missing_label.as_deref().unwrap_or("NO FRAME");
            draw_text_centered(
                &mut canvas,
                img_x + (thumb_w as i32) / 2,
                img_y + (thumb_h as i32) / 2 - 8,
                msg,
                14.0,
                COLOR_TEXT_MUTED,
                true,
            );
        }

        // Optional top-left role badge on strike sheets (BEFORE / AT STRIKE / AFTER)
        if let Some(role) = &slot.role {
            let (fg, bg) = if slot.highlight {
                (COLOR_BADGE_STRIKE_FG, COLOR_BADGE_STRIKE_BG)
            } else {
                (COLOR_BADGE_ROLE_FG, COLOR_BADGE_ROLE_BG)
            };
            draw_text_pill(
                &mut canvas,
                img_x + 6,
                img_y + 6,
                role,
                12.0,
                fg,
                bg,
                None,
                6,
                3,
                true,
            );
        }

        // Caption strip below the thumbnail: Line 1 = frame index & time; Line 2 = strike name
        let cap_y = img_y + thumb_h as i32 + 6;
        let frame_lbl = match slot.frame_index {
            Some(fi) => format!("f{fi:04}"),
            None => "f----".to_string(),
        };
        let time_lbl = match slot.time_seconds {
            Some(t) => format!("{t:.3} s"),
            None => "--.--- s".to_string(),
        };
        draw_text(
            &mut canvas,
            img_x + 6,
            cap_y,
            &frame_lbl,
            14.0,
            COLOR_TEXT_MAIN,
            true,
        );
        draw_text_right(
            &mut canvas,
            img_x + thumb_w as i32 - 6,
            cap_y,
            &time_lbl,
            14.0,
            COLOR_TEXT_MUTED,
            false,
        );

        let line2_y = cap_y + 22;
        if let Some(strike_name) = &slot.strike {
            let badge_text = if slot.highlight {
                format!("STRIKE: {strike_name}")
            } else {
                strike_name.clone()
            };
            let max_w = thumb_w.saturating_sub(12);
            let mut px = 13.0f32;
            while px > 10.0 && measure_text(&badge_text, px, true).0 > max_w {
                px -= 1.0;
            }
            if slot.highlight {
                draw_text_pill(
                    &mut canvas,
                    img_x + 4,
                    line2_y - 2,
                    &badge_text,
                    px,
                    COLOR_BADGE_STRIKE_FG,
                    COLOR_BADGE_STRIKE_BG,
                    None,
                    5,
                    2,
                    true,
                );
            } else {
                draw_text(
                    &mut canvas,
                    img_x + 6,
                    line2_y,
                    &badge_text,
                    px,
                    COLOR_TEXT_MUTED,
                    false,
                );
            }
        } else {
            draw_text(
                &mut canvas,
                img_x + 6,
                line2_y,
                "—",
                12.0,
                COLOR_TEXT_MUTED,
                false,
            );
        }

        records.push(TileRecord {
            index: idx,
            col,
            row,
            frame_index: slot.frame_index,
            time_seconds: slot.time_seconds,
            strike: slot.strike.clone(),
            role: slot.role.clone(),
            missing: slot.frame.is_none(),
            rect: RectPx::new(tx, ty, tile_w, tile_h),
        });
    }

    let image = canvas.into_image()?;
    let data = ContactSheetData {
        schema: schema.to_string(),
        title: options.title.clone(),
        columns: cols,
        rows,
        tile_count: records.len(),
        image_size: [canvas_w, canvas_h],
        tiles: records,
    };

    Ok(ContactSheetResult { image, data })
}
