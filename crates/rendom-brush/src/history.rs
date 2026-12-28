//! Serializable paint document (`rendom.paint.doc/1`), non-destructive stroke history,
//! named undo, layer toggles, and arbitrary-resolution replay.

use crate::brush::{BrushKind, BrushStroke, build_natural_path, paint_stroke};
use crate::canvas::{BlendMode, PaintCanvas};
use crate::colour::{parse_colour, srgb3_to_linear};
use crate::paper::PaperKind;
use crate::stamp::{StampMode, StampPlacement, load_stamp_pack, stamp_along_path, stamp_once, stamp_scatter};
use crate::watercolour::{WashCharge, lift_wash, simulate_wash};
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const DOC_SCHEMA: &str = "rendom.paint.doc/1";

/// Serializable layer metadata (reconstructed cleanly during replay).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerMeta {
    pub name: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default)]
    pub blend: BlendMode,
}

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}

/// One recorded stroke, stamp, watercolour wash, bloom, or lift in normalized `[0..1]` canvas space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrokeRecord {
    pub name: String,
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default)]
    pub by: Option<String>,
    pub seed: u64,
    pub op: StrokeOp,
}

fn default_layer() -> String {
    "paint".into()
}

/// Payload of a recorded painting action (normalized `[0, 1]` coordinates so documents replay at any resolution!).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum StrokeOp {
    /// Physical brush stroke along normalized `[0, 1]` points.
    Brush {
        brush: BrushKind,
        colour: String,
        /// Brush width as fraction of `min(width, height)`.
        size: f32,
        #[serde(default = "default_amount")]
        amount: f32,
        #[serde(default = "default_wild")]
        wild: f32,
        #[serde(default = "default_wet")]
        wet: f32,
        #[serde(default = "default_one")]
        pressure: f32,
        /// Normalized `[x, y]` polyline points in `[0, 1]`.
        points: Vec<[f32; 2]>,
    },
    /// Cutout stamp (single, along a line, or scattered in a box).
    Stamp {
        pack: String,
        mode: StampMode,
        #[serde(default)]
        colour: Option<String>,
        size: f32,
        #[serde(default = "default_amount")]
        amount: f32,
        #[serde(default = "default_wild")]
        wild: f32,
        #[serde(default = "default_spacing")]
        spacing: f32,
        #[serde(default)]
        angle_deg: f32,
        /// Normalized points (for Single/Along) or `[x, y, w, h]` box encoded as `[[x, y], [w, h]]` for Scatter.
        points: Vec<[f32; 2]>,
        #[serde(default)]
        count: usize,
    },
    /// Physically simulated watercolour wash (supports multiple wet-in-wet charges + blooms!).
    Wash {
        charges: Vec<WashChargeSpec>,
        #[serde(default)]
        steps: Option<u32>,
    },
    /// Dry-brush watercolour lifting along a normalized path.
    Lift {
        size: f32,
        #[serde(default = "default_amount")]
        amount: f32,
        #[serde(default = "default_staining")]
        staining: f32,
        points: Vec<[f32; 2]>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WashChargeSpec {
    pub colour: String,
    #[serde(default = "default_size")]
    pub size: f32,
    #[serde(default = "default_amount")]
    pub amount: f32,
    #[serde(default = "default_wet")]
    pub wet: f32,
    pub points: Vec<[f32; 2]>,
    #[serde(default)]
    pub fill_polygon: bool,
    #[serde(default)]
    pub is_bloom: bool,
}

fn default_amount() -> f32 {
    0.85
}
fn default_wild() -> f32 {
    0.35
}
fn default_wet() -> f32 {
    0.50
}
fn default_spacing() -> f32 {
    0.72
}
fn default_staining() -> f32 {
    0.45
}
fn default_size() -> f32 {
    0.08
}

/// A complete non-destructive 2D paint document that replays bit-identically at any resolution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaintDocument {
    pub schema: String,
    pub width: u32,
    pub height: u32,
    pub paper: PaperKind,
    pub paper_seed: u64,
    pub background: [u8; 3],
    #[serde(default = "default_true")]
    pub show_paper_tooth: bool,
    #[serde(default)]
    pub layers: Vec<LayerMeta>,
    #[serde(default)]
    pub strokes: Vec<StrokeRecord>,
}

impl PaintDocument {
    pub fn new(width: u32, height: u32, paper: PaperKind, paper_seed: u64, background: [u8; 3]) -> Self {
        Self {
            schema: DOC_SCHEMA.into(),
            width,
            height,
            paper,
            paper_seed,
            background,
            show_paper_tooth: true,
            layers: vec![LayerMeta {
                name: "paint".into(),
                visible: true,
                opacity: 1.0,
                blend: BlendMode::Over,
            }],
            strokes: Vec::new(),
        }
    }

    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "brush.doc_missing",
                format!("could not read {}: {e}", path.display()),
                "create a canvas first with --canvas WxH or pass an existing .paint.json",
            )
        })?;
        serde_json::from_str(&text).map_err(|e| {
            Error::new(
                Failure::Usage,
                "brush.doc_invalid",
                format!("invalid paint document {}: {e}", path.display()),
                "check JSON syntax against rendom.paint.doc/1",
            )
        })
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| {
            Error::new(
                Failure::Engine,
                "brush.doc_serialize",
                format!("failed to serialize paint document: {e}"),
                "check document fields",
            )
        })?;
        crate::save_bytes(path, &bytes)
    }

    pub fn ensure_layer_meta(&mut self, name: &str, blend: Option<BlendMode>) {
        if let Some(meta) = self.layers.iter_mut().find(|l| l.name == name) {
            if let Some(b) = blend {
                meta.blend = b;
            }
            return;
        }
        self.layers.push(LayerMeta {
            name: name.to_owned(),
            visible: true,
            opacity: 1.0,
            blend: blend.unwrap_or(BlendMode::Over),
        });
    }

    /// Removes strokes by exact name, returning how many were removed.
    pub fn undo_by_name(&mut self, name: &str) -> usize {
        let before = self.strokes.len();
        self.strokes.retain(|s| s.name != name);
        before - self.strokes.len()
    }

    /// Removes all strokes authored by `author`, returning how many were removed.
    pub fn undo_by_author(&mut self, author: &str) -> usize {
        let before = self.strokes.len();
        self.strokes.retain(|s| s.by.as_deref() != Some(author));
        before - self.strokes.len()
    }

    /// Removes the last `n` strokes, returning how many were removed.
    pub fn undo_last(&mut self, n: usize) -> usize {
        let remove = n.min(self.strokes.len());
        self.strokes.truncate(self.strokes.len() - remove);
        remove
    }

    /// Generates a unique sequential stroke name when the caller does not specify `--name`.
    pub fn next_stroke_name(&self, prefix: &str) -> String {
        let mut idx = self.strokes.len() + 1;
        loop {
            let candidate = format!("{prefix}_{idx:03}");
            if !self.strokes.iter().any(|s| s.name == candidate) {
                return candidate;
            }
            idx += 1;
        }
    }

    /// Replays the entire document deterministically at `(width, height)` (either native or hi-res!).
    pub fn replay_at(&self, width: u32, height: u32) -> Result<PaintCanvas, Error> {
        let mut canvas = PaintCanvas::new(width, height, self.paper, self.paper_seed, self.background);
        canvas.show_paper_tooth = self.show_paper_tooth;
        canvas.layers.clear();
        for meta in &self.layers {
            let idx = canvas.ensure_layer(&meta.name);
            canvas.layers[idx].visible = meta.visible;
            canvas.layers[idx].opacity = meta.opacity.clamp(0.0, 1.0);
            canvas.layers[idx].blend = meta.blend;
        }
        if canvas.layers.is_empty() {
            canvas.ensure_layer("paint");
        }

        let wf = width as f32;
        let hf = height as f32;
        let min_dim = wf.min(hf);

        for rec in &self.strokes {
            canvas.ensure_layer(&rec.layer);
            match &rec.op {
                StrokeOp::Brush {
                    brush,
                    colour,
                    size,
                    amount,
                    wild,
                    wet,
                    pressure,
                    points,
                } => {
                    let rgb = resolve_doc_colour(colour, &canvas)?;
                    let px_pts: Vec<[f32; 2]> = points.iter().map(|&[x, y]| [x * wf, y * hf]).collect();
                    let stroke_pts = build_natural_path(&px_pts, *pressure);
                    if *brush == BrushKind::Watercolour {
                        let ch = WashCharge::from_stroke(
                            rgb,
                            Some(colour.as_str()),
                            size * min_dim,
                            *amount,
                            *wet,
                            stroke_pts,
                        );
                        simulate_wash(&mut canvas, &rec.layer, &[ch], rec.seed, None);
                    } else if *brush == BrushKind::Lift {
                        lift_wash(&mut canvas, &rec.layer, &px_pts, size * min_dim, *amount, 0.45, rec.seed);
                    } else {
                        let stroke = BrushStroke {
                            kind: *brush,
                            colour: rgb,
                            size_px: (size * min_dim).max(1.0),
                            amount: *amount,
                            wild: *wild,
                            wet: *wet,
                            pressure: *pressure,
                            seed: rec.seed,
                            points: stroke_pts,
                        };
                        paint_stroke(&mut canvas, &rec.layer, &stroke);
                    }
                }
                StrokeOp::Stamp {
                    pack,
                    mode,
                    colour,
                    size,
                    amount,
                    wild,
                    spacing,
                    angle_deg,
                    points,
                    count,
                } => {
                    let loaded = load_stamp_pack(pack, rec.seed)?;
                    let tint = match colour {
                        Some(c) => Some(resolve_doc_colour(c, &canvas)?),
                        None => None,
                    };
                    let opts = StampPlacement {
                        tint,
                        size_px: (size * min_dim).max(2.0),
                        amount: *amount,
                        wild: *wild,
                        angle_rad: angle_deg.to_radians(),
                        allow_mirror: true,
                        spacing: *spacing,
                        seed: rec.seed,
                    };
                    match mode {
                        StampMode::Single => {
                            if let Some(&[nx, ny]) = points.first() {
                                stamp_once(
                                    &mut canvas,
                                    &rec.layer,
                                    &loaded.stamps[0],
                                    nx * wf,
                                    ny * hf,
                                    opts.size_px,
                                    opts.angle_rad,
                                    false,
                                    false,
                                    opts.tint,
                                    opts.amount,
                                );
                            }
                        }
                        StampMode::Along => {
                            let px_pts: Vec<[f32; 2]> = points.iter().map(|&[x, y]| [x * wf, y * hf]).collect();
                            stamp_along_path(&mut canvas, &rec.layer, &loaded, &px_pts, &opts);
                        }
                        StampMode::Scatter => {
                            let region = if points.len() >= 2 {
                                let x0 = (points[0][0].clamp(0.0, 1.0) * wf).round() as u32;
                                let y0 = (points[0][1].clamp(0.0, 1.0) * hf).round() as u32;
                                let rw = (points[1][0].clamp(0.01, 1.0) * wf).round() as u32;
                                let rh = (points[1][1].clamp(0.01, 1.0) * hf).round() as u32;
                                [x0.min(width - 1), y0.min(height - 1), rw.min(width - x0.min(width - 1)), rh.min(height - y0.min(height - 1))]
                            } else {
                                [0, 0, width, height]
                            };
                            stamp_scatter(&mut canvas, &rec.layer, &loaded, region, None, *count, &opts);
                        }
                    }
                }
                StrokeOp::Wash { charges, steps } => {
                    let mut built = Vec::with_capacity(charges.len());
                    for c in charges {
                        let px_pts: Vec<[f32; 2]> = c.points.iter().map(|&[x, y]| [x * wf, y * hf]).collect();
                        if c.is_bloom {
                            if let Some(&[x, y]) = px_pts.first() {
                                built.push(WashCharge::bloom(x, y, c.size * min_dim * 0.5, c.amount));
                            }
                        } else if c.fill_polygon {
                            let rgb = resolve_doc_colour(&c.colour, &canvas)?;
                            built.push(WashCharge::from_polygon(
                                rgb,
                                Some(c.colour.as_str()),
                                c.amount,
                                c.wet,
                                &px_pts,
                            ));
                        } else {
                            let rgb = resolve_doc_colour(&c.colour, &canvas)?;
                            let sp = build_natural_path(&px_pts, 0.92);
                            built.push(WashCharge::from_stroke(
                                rgb,
                                Some(c.colour.as_str()),
                                c.size * min_dim,
                                c.amount,
                                c.wet,
                                sp,
                            ));
                        }
                    }
                    simulate_wash(&mut canvas, &rec.layer, &built, rec.seed, *steps);
                }
                StrokeOp::Lift {
                    size,
                    amount,
                    staining,
                    points,
                } => {
                    let px_pts: Vec<[f32; 2]> = points.iter().map(|&[x, y]| [x * wf, y * hf]).collect();
                    lift_wash(&mut canvas, &rec.layer, &px_pts, size * min_dim, *amount, *staining, rec.seed);
                }
            }
        }
        Ok(canvas)
    }

    pub fn replay(&self) -> Result<PaintCanvas, Error> {
        self.replay_at(self.width, self.height)
    }
}

/// Resolves either a named/hex colour or `pick:x,y` (normalized `[0, 1]` sample from canvas).
pub fn resolve_doc_colour(spec: &str, canvas: &PaintCanvas) -> Result<[f32; 3], Error> {
    if let Some(coords) = spec.trim().strip_prefix("pick:") {
        let parts: Vec<&str> = coords.split(',').map(str::trim).collect();
        if parts.len() == 2 {
            if let (Ok(nx), Ok(ny)) = (parts[0].parse::<f32>(), parts[1].parse::<f32>()) {
                let px = (nx.clamp(0.0, 1.0) * (canvas.width - 1) as f32).round() as u32;
                let py = (ny.clamp(0.0, 1.0) * (canvas.height - 1) as f32).round() as u32;
                return Ok(canvas.sample_display_pixel(px, py));
            }
        }
        return Err(Error::new(
            Failure::Usage,
            "brush.bad_pick",
            format!("invalid colour pick '{spec}'"),
            "use pick:x,y with normalized coordinates in 0..1 (e.g. pick:0.5,0.5)",
        ));
    }
    if spec.eq_ignore_ascii_case("paper") {
        return Ok(srgb3_to_linear([244, 238, 226]));
    }
    parse_colour(spec)
}
