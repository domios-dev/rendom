//! Sharp-corner multi-channel + true signed distance layer (MTSDF) in metres.
//!
//! Each grid texel stores four `f32` channels in metres (`d < 0` inside the letters, `d == 0`
//! on the outline, `d > 0` outside):
//! - `r, g, b`: edge-colored pseudo-distances whose `median(r, g, b)` stays sharp at corners,
//!   including acute tips (`A`, `V`, `W`, `M`, `Z`, `Д`, `И`), under bilinear interpolation.
//! - `a`: exact true Euclidean signed distance in metres, safe for 3D raymarching and glow halos.
//!
//! Files are saved deterministically with an 8-hex-digit SHA-256 digest in their name
//! (`<stem>.<digest8>.rdl`) via `rendom_files::replace`.

use crate::error::{engine, not_found, refused};
use crate::setting::{LayoutText, OutlineContour, OutlineSegment, PlacedGlyph, PlacedWord, TextSpec};
use rendom_core::{Digest, Error};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Binary file magic and format version for RENDOM distance layers.
const MAGIC: &[u8; 4] = b"RDL3";
const HEADER_VERSION: u32 = 3;

/// Sharp-corner threshold: edges whose tangents turn by more than ~3 degrees are split.
const CORNER_COS_THRESHOLD: f32 = 0.9986;

/// A baked 2D MTSDF distance layer in object-space metres (X right, Z up).
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceLayer {
    /// Grid width in texels.
    pub width: u32,
    /// Grid height in texels.
    pub height: u32,
    /// Physical grid extent `[min_x, min_z, max_x, max_z]` in metres (including padding).
    pub bounds: [f32; 4],
    /// Tight ink bounding box `[min_x, min_z, max_x, max_z]` in metres (excluding padding).
    pub ink_bounds: [f32; 4],
    /// Capital letter height in metres.
    pub cap_height: f32,
    /// SHA-256 digest of the inputs (font + spec) that built this layer.
    pub input_digest: Digest,
    /// Tightly-packed row-major texels, top row (`max_z`) to bottom row (`min_z`),
    /// each `[r, g, b, a]` in metres (negative inside, positive outside).
    pub texels: Vec<[f32; 4]>,
    /// The words and the boxes of their ink, in the order of the text: for warnings, which speak of words.
    pub words: Vec<PlacedWord>,
    /// What it was made of, so that other words can be set in the same way.
    pub maker: LayerMaker,
}

/// The font and the text of a layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerMaker {
    /// `plain` or `written`; of another font the name, or the file if whoever saves the layer says so.
    pub font: String,
    /// The text and how it is set.
    pub spec: TextSpec,
}

/// Summary returned when saving a distance layer file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedFile {
    /// Final file path on disk (contains the 8-hex-digit digest).
    pub path: PathBuf,
    /// Full SHA-256 digest of the file's exact bytes.
    pub digest: Digest,
}

impl DistanceLayer {
    /// Grid spacing in metres per texel (`[dx, dz]`).
    pub fn cell_size(&self) -> [f32; 2] {
        let dx = (self.bounds[2] - self.bounds[0]) / self.width as f32;
        let dz = (self.bounds[3] - self.bounds[1]) / self.height as f32;
        [dx, dz]
    }

    /// Are the words as wide for their height in a box of this size, that of the object `name`? Its depth is free.
    pub fn check_size(&self, name: &str, size: [f32; 3]) -> Result<(), Error> {
        let [left, low, right, top] = self.ink_bounds;
        let fits = size[2] * (right - left) / (top - low);
        if (size[0] / fits - 1.0).abs() < 0.01 {
            return Ok(());
        }
        Err(refused(
            "letters.stretched",
            format!(
                "\"{name}\" is {} m wide and {} m high: its words would be stretched",
                size[0], size[2]
            ),
            format!("give it a width of {fits:.3} m, or another height"),
        ))
    }

    /// Evaluates the sharp-corner signed distance in metres at object-space `(x, z)`.
    ///
    /// Negative inside the letters, zero on the outline, positive outside.
    /// Uses `median(r, g, b)` near the boundary for sharp corners and true Euclidean distance `a`
    /// in the far field (and analytically outside the padded grid box) so 3D raymarching never
    /// oversteps.
    pub fn sample_sharp(&self, x: f32, z: f32) -> f32 {
        let [min_x, min_z, max_x, max_z] = self.bounds;
        if x < min_x || x > max_x || z < min_z || z > max_z {
            let cx = x.clamp(min_x, max_x);
            let cz = z.clamp(min_z, max_z);
            let border = self.sample_texels(cx, cz)[3].max(0.0);
            return border + (x - cx).hypot(z - cz);
        }
        let s = self.sample_texels(x, z);
        let [dx, dz] = self.cell_size();
        let cell = dx.max(dz);
        let true_d = s[3];
        if true_d.abs() > 2.2 * cell {
            return true_d;
        }
        let med = median3(s[0], s[1], s[2]);
        // Guard against any far-offset pseudo-distance overshoot while preserving sharp tips.
        let blend = ((true_d.abs() - 1.4 * cell) / (0.8 * cell)).clamp(0.0, 1.0);
        med * (1.0 - blend) + true_d * blend
    }

    /// Evaluates the true Euclidean signed distance in metres at `(x, z)` (channel `a`).
    pub fn sample_true(&self, x: f32, z: f32) -> f32 {
        let [min_x, min_z, max_x, max_z] = self.bounds;
        if x < min_x || x > max_x || z < min_z || z > max_z {
            let cx = x.clamp(min_x, max_x);
            let cz = z.clamp(min_z, max_z);
            let border = self.sample_texels(cx, cz)[3].max(0.0);
            return border + (x - cx).hypot(z - cz);
        }
        self.sample_texels(x, z)[3]
    }

    /// Evaluates the 3D signed distance of extruded, bevelled letters centered at `y = 0`
    /// with full depth `thickness_m` and edge bevel `bevel_m`.
    ///
    /// Positive outside, negative inside, Lipschitz <= 1 in the far field.
    pub fn sample_solid_3d(
        &self,
        p: [f32; 3],
        thickness_m: f32,
        bevel_m: f32,
    ) -> f32 {
        let half_depth = (0.5 * thickness_m).max(1e-4);
        let r = bevel_m.clamp(0.0, half_depth * 0.85);
        // Add r to shrink the sharp core before rounding outward by r so outer footprint stays exact.
        let d2 = self.sample_sharp(p[0], p[2]) + r;
        let dy = p[1].abs() - (half_depth - r).max(0.0);
        let ox = d2.max(0.0);
        let oy = dy.max(0.0);
        ox.hypot(oy) + d2.max(dy).min(0.0) - r
    }

    /// Bilinearly samples `[r, g, b, a]` at `(x, z)` inside `self.bounds`.
    pub fn sample_texels(&self, x: f32, z: f32) -> [f32; 4] {
        let [min_x, min_z, max_x, max_z] = self.bounds;
        let w = self.width as f32;
        let h = self.height as f32;
        let u = ((x - min_x) / (max_x - min_x) * w - 0.5).clamp(0.0, w - 1.0);
        // Row 0 is top (max_z), row h-1 is bottom (min_z).
        let v = ((max_z - z) / (max_z - min_z) * h - 0.5).clamp(0.0, h - 1.0);

        let x0 = u.floor() as u32;
        let y0 = v.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = u - x0 as f32;
        let fy = v - y0 as f32;

        let c00 = self.texel(x0, y0);
        let c10 = self.texel(x1, y0);
        let c01 = self.texel(x0, y1);
        let c11 = self.texel(x1, y1);

        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] * (1.0 - fx) + c10[i] * fx;
            let bot = c01[i] * (1.0 - fx) + c11[i] * fx;
            out[i] = top * (1.0 - fy) + bot * fy;
        }
        out
    }

    #[inline]
    pub fn texel(&self, x: u32, y: u32) -> [f32; 4] {
        self.texels[(y * self.width + x) as usize]
    }

    /// Converts all 4 channels (MTSDF in metres) into a `rendom-image` `Rgba32F` data image.
    pub fn to_rgba_image(&self) -> Result<Image, Error> {
        let mut flat = Vec::with_capacity(self.texels.len() * 4);
        for t in &self.texels {
            flat.extend_from_slice(t);
        }
        Image::from_f32(
            Extent2D::new(self.width, self.height).map_err(img_err)?,
            PixelFormat::Rgba32F,
            ColorSpace::Data,
            flat,
        )
        .map_err(img_err)
    }

    /// Converts the true Euclidean signed distance channel (`a`, metres) into an `R32F` data image.
    pub fn to_true_distance_image(&self) -> Result<Image, Error> {
        let flat: Vec<f32> = self.texels.iter().map(|t| t[3]).collect();
        Image::from_f32(
            Extent2D::new(self.width, self.height).map_err(img_err)?,
            PixelFormat::R32F,
            ColorSpace::Data,
            flat,
        )
        .map_err(img_err)
    }

    /// Serializes this distance layer deterministically to canonical little-endian bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_len = 4 + 4 + 4 + 4 + 4 * 4 + 4 * 4 + 4 + 32;
        let mut out = Vec::with_capacity(header_len + self.texels.len() * 16);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&HEADER_VERSION.to_le_bytes());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        for v in self.bounds {
            out.extend_from_slice(&canonical_f32(v).to_le_bytes());
        }
        for v in self.ink_bounds {
            out.extend_from_slice(&canonical_f32(v).to_le_bytes());
        }
        out.extend_from_slice(&canonical_f32(self.cap_height).to_le_bytes());
        out.extend_from_slice(&self.input_digest.0);
        out.extend_from_slice(&(self.words.len() as u32).to_le_bytes());
        for word in &self.words {
            out.extend_from_slice(&word.index.to_le_bytes());
            out.extend_from_slice(&word.line.to_le_bytes());
            for v in word.bounds {
                out.extend_from_slice(&canonical_f32(v).to_le_bytes());
            }
            out.extend_from_slice(&(word.text.len() as u32).to_le_bytes());
            out.extend_from_slice(word.text.as_bytes());
        }
        let maker = serde_json::to_vec(&self.maker).expect("text and numbers");
        out.extend_from_slice(&(maker.len() as u32).to_le_bytes());
        out.extend_from_slice(&maker);
        for t in &self.texels {
            for c in *t {
                out.extend_from_slice(&canonical_f32(c).to_le_bytes());
            }
        }
        out
    }

    /// Reads a distance layer from bytes produced by [`DistanceLayer::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let header_len = 4 + 4 + 4 + 4 + 16 + 16 + 4 + 32;
        if bytes.len() < header_len || &bytes[0..4] != MAGIC {
            return Err(refused(
                "letters.format",
                "file is not a valid RENDOM distance layer of version 3 (RDL3)".to_owned(),
                "bake the distance layer again with rendom-letters",
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != HEADER_VERSION {
            return Err(refused(
                "letters.format",
                format!("unsupported distance layer version {version}; expected {HEADER_VERSION}"),
                "rebake the distance layer with the current engine",
            ));
        }
        let width = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let height = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        if width == 0 || height == 0 {
            return Err(refused(
                "letters.format",
                format!("invalid distance layer dimensions {width}x{height}"),
                "rebake the distance layer",
            ));
        }
        let read_f32 = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let bounds = [read_f32(16), read_f32(20), read_f32(24), read_f32(28)];
        let ink_bounds = [read_f32(32), read_f32(36), read_f32(40), read_f32(44)];
        let cap_height = read_f32(48);
        let mut digest_bytes = [0u8; 32];
        digest_bytes.copy_from_slice(&bytes[52..84]);
        let input_digest = Digest(digest_bytes);
        let (words, maker, header_len) = read_words(bytes, header_len).ok_or_else(|| {
            refused(
                "letters.format",
                "the words of the distance layer cannot be read".to_owned(),
                "rebake the distance layer",
            )
        })?;

        let expected_texels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| refused("letters.format", "distance layer size overflow", "use a smaller grid"))?;
        let expected_len = header_len + expected_texels * 16;
        if bytes.len() != expected_len {
            return Err(refused(
                "letters.format",
                format!(
                    "distance layer byte length {} does not match expected {}",
                    bytes.len(),
                    expected_len
                ),
                "rebake the distance layer",
            ));
        }

        let mut texels = Vec::with_capacity(expected_texels);
        let mut off = header_len;
        for _ in 0..expected_texels {
            texels.push([
                read_f32(off),
                read_f32(off + 4),
                read_f32(off + 8),
                read_f32(off + 12),
            ]);
            off += 16;
        }
        Ok(Self {
            width,
            height,
            bounds,
            ink_bounds,
            cap_height,
            input_digest,
            texels,
            words,
            maker,
        })
    }

    /// Writes `<dir>/<stem>.<digest8>.rdl` atomically via `rendom_files::replace`.
    pub fn save_in(&self, dir: &Path, stem: &str) -> Result<SavedFile, Error> {
        let bytes = self.to_bytes();
        let digest = Digest::of(&bytes);
        let short = &digest.to_string()[..8];
        let path = dir.join(format!("{stem}.{short}.rdl"));
        write_atomic(&path, &bytes)?;
        Ok(SavedFile { path, digest })
    }

    /// Loads a `.rdl` file from disk, optionally verifying an expected SHA-256 digest.
    pub fn load(path: &Path, expected_digest: Option<Digest>) -> Result<Self, Error> {
        let shown = path.to_string_lossy().replace('\\', "/");
        let bytes = std::fs::read(path).map_err(|err| {
            not_found(
                "letters.io",
                format!("cannot read distance layer \"{shown}\": {err}"),
                "check the distance layer path",
            )
        })?;
        if let Some(expected) = expected_digest {
            let actual = Digest::of(&bytes);
            if actual != expected {
                return Err(refused(
                    "letters.digest_mismatch",
                    format!(
                        "distance layer \"{shown}\" digest {actual} does not match expected {expected}"
                    ),
                    "rebake the distance layer or update the expected digest",
                ));
            }
        }
        Self::from_bytes(&bytes)
    }
}

/// The words of a file from byte `at` on, what they were made of, and where that ends. `None`: the file ends before.
fn read_words(bytes: &[u8], mut at: usize) -> Option<(Vec<PlacedWord>, LayerMaker, usize)> {
    let mut take = |len: usize| {
        let part = bytes.get(at..at.checked_add(len)?)?;
        at += len;
        Some(part)
    };
    let word = |part: &[u8]| <[u8; 4]>::try_from(part).ok();
    let count = u32::from_le_bytes(word(take(4)?)?);
    let mut words = Vec::new();
    for _ in 0..count {
        let index = u32::from_le_bytes(word(take(4)?)?);
        let line = u32::from_le_bytes(word(take(4)?)?);
        let mut bounds = [0.0; 4];
        for side in &mut bounds {
            *side = f32::from_le_bytes(word(take(4)?)?);
        }
        let long = u32::from_le_bytes(word(take(4)?)?) as usize;
        let text = std::str::from_utf8(take(long)?).ok()?.to_owned();
        words.push(PlacedWord {
            index,
            line,
            text,
            bounds,
        });
    }
    let long = u32::from_le_bytes(word(take(4)?)?) as usize;
    let maker = serde_json::from_slice(take(long)?).ok()?;
    Some((words, maker, at))
}

/// Builds the sharp-corner MTSDF distance layer for a laid-out text.
pub fn build_distance_layer(layout: &LayoutText) -> Result<DistanceLayer, Error> {
    let h_m = layout.spec.height;
    let res_per_h = layout.spec.settings.fine.resolution;
    let pad_m = h_m * layout.spec.settings.fine.padding;
    let tol = h_m * (layout.spec.settings.fine.curve_tolerance * 0.01);

    let ink_bounds = layout.bounds;
    let bounds = [
        ink_bounds[0] - pad_m,
        ink_bounds[1] - pad_m,
        ink_bounds[2] + pad_m,
        ink_bounds[3] + pad_m,
    ];
    let world_w = (bounds[2] - bounds[0]).max(1e-4);
    let world_h = (bounds[3] - bounds[1]).max(1e-4);

    let width = (world_w * res_per_h).ceil().clamp(16.0, 4096.0) as u32;
    let height = (world_h * res_per_h).ceil().clamp(16.0, 4096.0) as u32;

    let cell_w = world_w / width as f32;
    let cell_h = world_h / height as f32;
    let cell = cell_w.max(cell_h);

    // Pre-process each glyph into colored flattened edges with exact AABBs.
    let prepared: Vec<PreparedGlyph> = layout
        .glyphs
        .iter()
        .filter(|g| !g.contours.is_empty())
        .map(|g| prepare_glyph(g, tol))
        .collect();

    // Evaluate every row in parallel (pure per-row work -> 100% deterministic, byte-for-byte identical).
    let mut texels = vec![[f32::INFINITY; 4]; (width * height) as usize];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1);
    let rows_per_chunk = (height as usize).div_ceil(n_threads).max(1);
    let prepared_ref = &prepared;

    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in texels.chunks_mut(rows_per_chunk * width as usize).enumerate() {
            let row_start = chunk_idx * rows_per_chunk;
            scope.spawn(move || {
                let mut z_winding_glyphs: Vec<usize> = Vec::with_capacity(prepared_ref.len());
                let mut glyph_order: Vec<(f32, usize)> = Vec::with_capacity(prepared_ref.len());
                let row_count = chunk.len() / width as usize;

                for local_row in 0..row_count {
                    let row = (row_start + local_row) as u32;
                    let z = bounds[3] - (row as f32 + 0.5) * cell_h;

                    z_winding_glyphs.clear();
                    for (gi, g) in prepared_ref.iter().enumerate() {
                        if z >= g.aabb[1] && z <= g.aabb[3] {
                            z_winding_glyphs.push(gi);
                        }
                    }

                    let row_slice = &mut chunk[local_row * width as usize..(local_row + 1) * width as usize];
                    for col in 0..width {
                        let x = bounds[0] + (col as f32 + 0.5) * cell_w;
                        let p = [x, z];

                        let mut best_true = f32::INFINITY;
                        let mut best_glyph: Option<(usize, bool)> = None;

                        // Check glyphs whose AABB contains p first (any inside hit has d <= 0).
                        let mut any_inside = false;
                        for &gi in &z_winding_glyphs {
                            let g = &prepared_ref[gi];
                            if x < g.aabb[0] || x > g.aabb[2] {
                                continue;
                            }
                            if g.contains_point(p) {
                                any_inside = true;
                                let d = -g.unsigned_distance_bounded(p, f32::INFINITY);
                                if d < best_true {
                                    best_true = d;
                                    best_glyph = Some((gi, true));
                                }
                            }
                        }

                        if !any_inside {
                            glyph_order.clear();
                            for (gi, g) in prepared_ref.iter().enumerate() {
                                let lb_sq = aabb_distance_sq(p, g.aabb);
                                glyph_order.push((lb_sq, gi));
                            }
                            glyph_order.sort_by(|a, b| a.0.total_cmp(&b.0));

                            let mut best_sq = f32::INFINITY;
                            for &(lb_sq, gi) in &glyph_order {
                                if lb_sq >= best_sq {
                                    break;
                                }
                                let g = &prepared_ref[gi];
                                let d_sq = g.unsigned_distance_sq_bounded(p, best_sq);
                                if d_sq < best_sq {
                                    best_sq = d_sq;
                                    best_glyph = Some((gi, false));
                                }
                            }
                            best_true = best_sq.sqrt();
                        }

                        let rgb = if best_true.abs() <= 3.0 * cell
                            && let Some((gi, inside)) = best_glyph
                        {
                            prepared_ref[gi].eval_msdf_rgb(p, inside, best_true)
                        } else {
                            [best_true; 3]
                        };

                        row_slice[col as usize] = [rgb[0], rgb[1], rgb[2], best_true];
                    }
                }
            });
        }
    });

    // Error-correction pass: if any 2x2 bilinear neighborhood has a channel clash across adjacent
    // glyphs or narrow medial-axis creases where median disagrees wildly with true distance,
    // neutralize those clashing texels to true distance so no stray dots or inverted corners appear.
    neutralize_clashes(&mut texels, width, height, cell);

    // The weight of the strokes is a part of the layer: whoever draws it need not know it.
    let weight = layout.spec.settings.weight_offset_m(h_m);
    for channel in texels.iter_mut().flatten() {
        *channel -= weight;
    }
    let wider = |b: [f32; 4]| [b[0] - weight, b[1] - weight, b[2] + weight, b[3] + weight];
    let words = layout.words.iter().map(|word| PlacedWord {
        bounds: wider(word.bounds),
        ..word.clone()
    });

    Ok(DistanceLayer {
        width,
        height,
        bounds,
        ink_bounds: wider(ink_bounds),
        cap_height: h_m,
        input_digest: layout.input_digest,
        texels,
        words: words.collect(),
        maker: LayerMaker {
            font: match layout.font.style.as_str() {
                "external" => layout.font.name.clone(),
                style => style.to_owned(),
            },
            spec: layout.spec.clone(),
        },
    })
}

/// Evaluates the exact signed distance (in metres) directly against the font's vector outlines
/// without any grid discretization. Used as ground truth to verify the distance layer's accuracy.
pub fn exact_outline_signed_distance(layout: &LayoutText, x: f32, z: f32) -> f32 {
    let tol = layout.spec.height * 0.00015;
    let p = [x, z];
    let mut best = f32::INFINITY;
    let mut inside_any = false;

    for glyph in &layout.glyphs {
        if glyph.contours.is_empty() {
            continue;
        }
        let g = prepare_glyph(glyph, tol);
        let inside = x >= g.aabb[0]
            && x <= g.aabb[2]
            && z >= g.aabb[1]
            && z <= g.aabb[3]
            && g.contains_point(p);
        if inside {
            inside_any = true;
        }
        let d = g.unsigned_distance(p);
        let signed = if inside { -d } else { d };
        if signed < best {
            best = signed;
        }
    }
    let _ = inside_any;
    best
}

/// Reusable exact outline evaluator (precomputes flattened outlines once for fast bulk queries).
pub struct ExactOutlineOracle {
    glyphs: Vec<PreparedGlyph>,
}

impl ExactOutlineOracle {
    /// Builds an exact outline oracle from a laid-out text.
    pub fn new(layout: &LayoutText) -> Self {
        let tol = layout.spec.height * 0.00015;
        let glyphs = layout
            .glyphs
            .iter()
            .filter(|g| !g.contours.is_empty())
            .map(|g| prepare_glyph(g, tol))
            .collect();
        Self { glyphs }
    }

    /// Exact signed distance in metres (negative inside, positive outside).
    pub fn signed_distance(&self, x: f32, z: f32) -> f32 {
        let p = [x, z];
        let mut inside_best = f32::INFINITY;
        let mut inside_any = false;
        for g in &self.glyphs {
            if x >= g.aabb[0]
                && x <= g.aabb[2]
                && z >= g.aabb[1]
                && z <= g.aabb[3]
                && g.contains_point(p)
            {
                inside_any = true;
                let d = -g.unsigned_distance(p);
                if d < inside_best {
                    inside_best = d;
                }
            }
        }
        if inside_any {
            return inside_best;
        }
        let mut best = f32::INFINITY;
        for g in &self.glyphs {
            let lb = aabb_distance(p, g.aabb);
            if lb >= best {
                continue;
            }
            let d = g.unsigned_distance(p);
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Exact binary inside test against the font outlines.
    pub fn is_inside(&self, x: f32, z: f32) -> bool {
        let p = [x, z];
        self.glyphs.iter().any(|g| {
            x >= g.aabb[0]
                && x <= g.aabb[2]
                && z >= g.aabb[1]
                && z <= g.aabb[3]
                && g.contains_point(p)
        })
    }
}

/// Bitmask for MSDF color channels (R=1, G=2, B=4).
const CH_R: u8 = 1;
const CH_G: u8 = 2;
const CH_B: u8 = 4;
const CH_YELLOW: u8 = CH_R | CH_G;
const CH_CYAN: u8 = CH_G | CH_B;
const CH_MAGENTA: u8 = CH_R | CH_B;
const CH_WHITE: u8 = CH_R | CH_G | CH_B;

#[derive(Clone, Copy)]
struct FlatEdge {
    a: [f32; 2],
    b: [f32; 2],
    dir: [f32; 2],
    len: f32,
    /// `+1.0` when the interior lies to the left of `dir` (`cross(dir, p - a) > 0`),
    /// `-1.0` when the interior lies to the right of `dir` (`cross(dir, p - a) < 0`).
    inward_sign: f32,
    color: u8,
    sharp_start: bool,
    sharp_end: bool,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
}

struct PreparedGlyph {
    aabb: [f32; 4],
    edges: Vec<FlatEdge>,
}

impl PreparedGlyph {
    fn contains_point(&self, p: [f32; 2]) -> bool {
        let mut winding = 0i32;
        let pz = p[1];
        for e in &self.edges {
            if pz < e.min_z || pz > e.max_z {
                continue;
            }
            let a = e.a;
            let b = e.b;
            if a[1] <= pz {
                if b[1] > pz && cross2(a, b, p) > 0.0 {
                    winding += 1;
                }
            } else if b[1] <= pz && cross2(a, b, p) < 0.0 {
                winding -= 1;
            }
        }
        winding != 0
    }

    fn unsigned_distance(&self, p: [f32; 2]) -> f32 {
        self.unsigned_distance_bounded(p, f32::INFINITY)
    }

    fn unsigned_distance_bounded(&self, p: [f32; 2], limit: f32) -> f32 {
        let limit_sq = if limit.is_finite() {
            limit * limit
        } else {
            f32::INFINITY
        };
        self.unsigned_distance_sq_bounded(p, limit_sq).sqrt()
    }

    fn unsigned_distance_sq_bounded(&self, p: [f32; 2], mut best_sq: f32) -> f32 {
        for e in &self.edges {
            let lb = seg_aabb_dist_sq(p, e);
            if lb >= best_sq {
                continue;
            }
            let d_sq = seg_dist_sq(p, e.a, e.b);
            if d_sq < best_sq {
                best_sq = d_sq;
            }
        }
        best_sq
    }

    /// Evaluates the 3-channel edge-colored pseudo-distances `[r, g, b]` near the surface.
    fn eval_msdf_rgb(&self, p: [f32; 2], inside: bool, true_signed: f32) -> [f32; 3] {
        let sign = if inside { -1.0f32 } else { 1.0f32 };
        let mut ch_best_d = [f32::INFINITY; 3];
        let mut ch_best_ortho = [-1.0f32; 3];
        let mut ch_best_edge: [Option<usize>; 3] = [None; 3];
        let mut ch_best_t = [0.0f32; 3];

        for (ei, e) in self.edges.iter().enumerate() {
            // Skip edges that cannot beat any of the channels they belong to.
            let lb_sq = seg_aabb_dist_sq(p, e);
            let mut max_ch = 0.0f32;
            for c in 0..3 {
                if (e.color & (1u8 << c)) != 0 {
                    max_ch = max_ch.max(ch_best_d[c]);
                }
            }
            if max_ch.is_finite() && lb_sq > (max_ch + 1e-5) * (max_ch + 1e-5) {
                continue;
            }

            let apx = p[0] - e.a[0];
            let apz = p[1] - e.a[1];
            let proj = apx * e.dir[0] + apz * e.dir[1];
            let t = (proj / e.len).clamp(0.0, 1.0);
            let qx = e.a[0] + e.dir[0] * (t * e.len);
            let qz = e.a[1] + e.dir[1] * (t * e.len);
            let dx = p[0] - qx;
            let dz = p[1] - qz;
            let d = (dx * dx + dz * dz).sqrt();
            let ortho = if d > 1e-8 {
                ((e.dir[0] * dz - e.dir[1] * dx) / d).abs()
            } else {
                1.0
            };

            for c in 0..3 {
                if (e.color & (1u8 << c)) == 0 {
                    continue;
                }
                let better = if (d - ch_best_d[c]).abs() <= 1e-6 {
                    ortho > ch_best_ortho[c]
                } else {
                    d < ch_best_d[c]
                };
                if better {
                    ch_best_d[c] = d;
                    ch_best_ortho[c] = ortho;
                    ch_best_edge[c] = Some(ei);
                    ch_best_t[c] = t;
                }
            }
        }

        let mut rgb = [true_signed; 3];
        for c in 0..3 {
            if let Some(ei) = ch_best_edge[c] {
                let e = &self.edges[ei];
                let t = ch_best_t[c];
                let apx = p[0] - e.a[0];
                let apz = p[1] - e.a[1];
                let cross = e.dir[0] * apz - e.dir[1] * apx;
                if (t <= 0.0 && e.sharp_start) || (t >= 1.0 && e.sharp_end) {
                    let signed_perp = -e.inward_sign * cross;
                    rgb[c] = signed_perp.clamp(-ch_best_d[c], ch_best_d[c]);
                } else {
                    let edge_sign = if cross.abs() > 1e-7 {
                        if (-e.inward_sign * cross) < 0.0 {
                            -1.0
                        } else {
                            1.0
                        }
                    } else {
                        sign
                    };
                    rgb[c] = edge_sign * ch_best_d[c];
                }
            }
        }
        rgb
    }
}

fn prepare_glyph(glyph: &PlacedGlyph, tol: f32) -> PreparedGlyph {
    let mut edges = Vec::new();
    let mut contour_ranges: Vec<(usize, usize)> = Vec::new();
    let mut min_x = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    for contour in &glyph.contours {
        let range_start = edges.len();
        let chains = split_and_color_contour(contour);
        for (color, segs) in chains {
            let mut pts = Vec::new();
            for seg in &segs {
                if pts.is_empty() {
                    pts.push(seg.start());
                }
                seg.flatten_into(tol, &mut pts);
            }
            if pts.len() < 2 {
                continue;
            }
            let last_idx = pts.len() - 1;
            for i in 0..last_idx {
                let a = pts[i];
                let b = pts[i + 1];
                let dx = b[0] - a[0];
                let dz = b[1] - a[1];
                let len = dx.hypot(dz);
                if len < 1e-7 {
                    continue;
                }
                let ex_min_x = a[0].min(b[0]);
                let ex_min_z = a[1].min(b[1]);
                let ex_max_x = a[0].max(b[0]);
                let ex_max_z = a[1].max(b[1]);
                min_x = min_x.min(ex_min_x);
                min_z = min_z.min(ex_min_z);
                max_x = max_x.max(ex_max_x);
                max_z = max_z.max(ex_max_z);

                edges.push(FlatEdge {
                    a,
                    b,
                    dir: [dx / len, dz / len],
                    len,
                    inward_sign: -1.0,
                    color,
                    sharp_start: i == 0 && color != CH_WHITE,
                    sharp_end: i + 1 == last_idx && color != CH_WHITE,
                    min_x: ex_min_x,
                    min_z: ex_min_z,
                    max_x: ex_max_x,
                    max_z: ex_max_z,
                });
            }
        }
        let range_end = edges.len();
        if range_end > range_start {
            contour_ranges.push((range_start, range_end));
        }
    }

    if !min_x.is_finite() {
        min_x = 0.0;
        min_z = 0.0;
        max_x = 0.0;
        max_z = 0.0;
    }

    let mut prepared = PreparedGlyph {
        aabb: [min_x, min_z, max_x, max_z],
        edges,
    };

    // Determine exact inward_sign per contour by probing both sides of its longest segment
    // against exact non-zero winding. Works identically for TrueType (CW) and CFF (CCW) fonts.
    let probe_eps = ((max_x - min_x).max(max_z - min_z) * 1e-4).max(1e-6);
    for (start, end) in contour_ranges {
        let longest = (start..end)
            .max_by(|&i, &j| prepared.edges[i].len.total_cmp(&prepared.edges[j].len))
            .unwrap_or(start);
        let e = prepared.edges[longest];
        let mid = [0.5 * (e.a[0] + e.b[0]), 0.5 * (e.a[1] + e.b[1])];
        let left_n = [-e.dir[1], e.dir[0]];
        let eps = probe_eps.min(e.len * 0.25);
        let p_left = [mid[0] + left_n[0] * eps, mid[1] + left_n[1] * eps];
        let p_right = [mid[0] - left_n[0] * eps, mid[1] - left_n[1] * eps];
        let in_left = prepared.contains_point(p_left);
        let in_right = prepared.contains_point(p_right);
        let inward = match (in_left, in_right) {
            (true, false) => 1.0,
            (false, true) => -1.0,
            _ => -1.0,
        };
        for edge in &mut prepared.edges[start..end] {
            edge.inward_sign = inward;
        }
    }

    prepared
}

/// Splits a contour at sharp corners and assigns Cyan/Magenta/Yellow edge colors so adjacent
/// edges at every corner share exactly one channel, keeping `median(r, g, b)` razor sharp.
fn split_and_color_contour(contour: &OutlineContour) -> Vec<(u8, Vec<OutlineSegment>)> {
    let segs = &contour.segments;
    if segs.is_empty() {
        return Vec::new();
    }

    let n = segs.len();
    let mut corners = Vec::new();
    for i in 0..n {
        let prev = segs[(i + n - 1) % n];
        let curr = segs[i];
        let t_out = unit2(prev.derivative(1.0));
        let t_in = unit2(curr.derivative(0.0));
        let dot = t_out[0] * t_in[0] + t_out[1] * t_in[1];
        if dot < CORNER_COS_THRESHOLD {
            corners.push(i);
        }
    }

    if corners.is_empty() {
        // Completely smooth loop (like an 'O' oval): no sharp corners to protect.
        return vec![(CH_WHITE, segs.clone())];
    }

    // Group segments between consecutive sharp corners into smooth chains.
    let mut chains: Vec<Vec<OutlineSegment>> = Vec::with_capacity(corners.len());
    for ci in 0..corners.len() {
        let start = corners[ci];
        let end = corners[(ci + 1) % corners.len()];
        let mut chain = Vec::new();
        let mut idx = start;
        loop {
            chain.push(segs[idx]);
            idx = (idx + 1) % n;
            if idx == end {
                break;
            }
        }
        chains.push(chain);
    }

    // If a contour has only 1 corner (teardrop), split its single chain into 3 colored parts
    // so the corner sees two distinct colors.
    if chains.len() == 1 {
        let chain = chains.pop().unwrap();
        let split = split_segments_into_three(chain);
        return vec![
            (CH_MAGENTA, split[0].clone()),
            (CH_WHITE, split[1].clone()),
            (CH_YELLOW, split[2].clone()),
        ];
    }

    // Cycle Cyan, Yellow, Magenta so no two adjacent chains have the same color.
    let palette = [CH_CYAN, CH_YELLOW, CH_MAGENTA];
    let mut colored: Vec<(u8, Vec<OutlineSegment>)> = Vec::with_capacity(chains.len());
    for (i, chain) in chains.into_iter().enumerate() {
        let mut col = palette[i % 3];
        if i + 1 == corners.len() && col == palette[0] {
            col = CH_MAGENTA;
            if i > 0 && colored[i - 1].0 == col {
                col = CH_YELLOW;
            }
        }
        colored.push((col, chain));
    }
    colored
}

fn split_segments_into_three(segs: Vec<OutlineSegment>) -> [Vec<OutlineSegment>; 3] {
    if segs.len() >= 3 {
        let a = segs.len() / 3;
        let b = (2 * segs.len()) / 3;
        return [
            segs[..a].to_vec(),
            segs[a..b].to_vec(),
            segs[b..].to_vec(),
        ];
    }
    // Subdivide a single segment into three sub-segments using midpoint splitting.
    let mut flat = Vec::new();
    for s in segs {
        let p0 = s.start();
        let p1 = s.eval(1.0 / 3.0);
        let p2 = s.eval(2.0 / 3.0);
        let p3 = s.end();
        flat.push(OutlineSegment::Line { p0, p1 });
        flat.push(OutlineSegment::Line { p0: p1, p1: p2 });
        flat.push(OutlineSegment::Line { p0: p2, p1: p3 });
    }
    let a = flat.len() / 3;
    let b = (2 * flat.len()) / 3;
    [flat[..a].to_vec(), flat[a..b].to_vec(), flat[b..].to_vec()]
}

/// Neutralizes any 2x2 texel clash where multi-channel interpolation would create a spurious
/// sign flip inconsistent with the true signed distance field.
fn neutralize_clashes(texels: &mut [[f32; 4]], width: u32, height: u32, cell: f32) {
    let w = width as usize;
    let h = height as usize;
    let mut fix = vec![false; texels.len()];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let t = texels[idx];
            let med = median3(t[0], t[1], t[2]);
            // Sign of median must always match sign of exact true signed distance at the texel center.
            if (med < 0.0) != (t[3] < 0.0) || (med - t[3]).abs() > 1.25 * cell {
                fix[idx] = true;
            }
        }
    }

    for (idx, should_fix) in fix.into_iter().enumerate() {
        if should_fix {
            let a = texels[idx][3];
            texels[idx] = [a, a, a, a];
        }
    }
}

#[inline]
pub(crate) fn median3(a: f32, b: f32, c: f32) -> f32 {
    a.min(b).max(a.max(b).min(c))
}

#[inline]
fn unit2(v: [f32; 2]) -> [f32; 2] {
    let l = v[0].hypot(v[1]);
    if l > 1e-8 {
        [v[0] / l, v[1] / l]
    } else {
        [1.0, 0.0]
    }
}

#[inline]
fn cross2(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])
}

#[inline]
fn seg_dist_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let abz = b[1] - a[1];
    let len_sq = abx * abx + abz * abz;
    if len_sq < 1e-14 {
        let dx = p[0] - a[0];
        let dz = p[1] - a[1];
        return dx * dx + dz * dz;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * abz) / len_sq).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + abx * t);
    let dz = p[1] - (a[1] + abz * t);
    dx * dx + dz * dz
}

#[inline]
fn seg_aabb_dist_sq(p: [f32; 2], e: &FlatEdge) -> f32 {
    let dx = (e.min_x - p[0]).max(0.0).max(p[0] - e.max_x);
    let dz = (e.min_z - p[1]).max(0.0).max(p[1] - e.max_z);
    dx * dx + dz * dz
}

#[inline]
fn aabb_distance(p: [f32; 2], b: [f32; 4]) -> f32 {
    aabb_distance_sq(p, b).sqrt()
}

#[inline]
fn aabb_distance_sq(p: [f32; 2], b: [f32; 4]) -> f32 {
    let dx = (b[0] - p[0]).max(0.0).max(p[0] - b[2]);
    let dz = (b[1] - p[1]).max(0.0).max(p[1] - b[3]);
    dx * dx + dz * dz
}

#[inline]
fn canonical_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn img_err(err: rendom_image::ImageError) -> Error {
    engine("letters.image", err.to_string(), "check layer dimensions")
}

/// Writes `bytes` to a sibling temp file, syncs it, and moves it atomically onto `path`
/// through `rendom_files::replace`.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            engine(
                "letters.io",
                format!("cannot create directory \"{}\": {err}", parent.display()),
                "check directory permissions",
            )
        })?;
    }
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".to_owned());
    let temp = path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    std::fs::write(&temp, bytes).map_err(|err| {
        engine(
            "letters.io",
            format!("cannot write temp file \"{}\": {err}", temp.display()),
            "check free disk space and permissions",
        )
    })?;
    rendom_files::replace(&temp, path).map_err(|err| {
        let _ = std::fs::remove_file(&temp);
        engine(
            "letters.io",
            format!("cannot place final file \"{}\": {err}", path.display()),
            "close any program locking the file and retry",
        )
    })
}
