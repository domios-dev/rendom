//! Botanical-sheet plant and tree generator (`rendom model plant` / `rendom model tree`).
//!
//! Converts one flat-lit `#00FF00` chroma-key botanical sheet (plus optional tangent-space normal
//! map) into a clean multi-material `.glb` carrying the `rendom.foliage/1` per-corner wind and
//! branch-hierarchy contract (`_RENDOM_WIND`, `_RENDOM_WIND_PIVOT`, `_RENDOM_WIND_ID`, and
//! `asset.extras.rendom.foliage`) so shader wind and far-LOD/voxel builders work with zero remake.

use crate::{png, refused, save};
use rendom_core::Error;
use rendom_mesh::Picture;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};

/// Word-for-word botanical sheet prompt template proven to produce clean `#00FF00` cutouts.
/// Replace `<SPECIES>` with the plant name (e.g. `old olive (Olea europaea)` or `Siberian larch (Larix sibirica)`).
pub const SHEET_PROMPT_TEMPLATE: &str = "Generate a clean botanical reference texture sheet of <SPECIES> on a completely solid, flat, uniform pure chroma-key green background (#00FF00, RGB 0,255,0), with flat even shadowless overcast studio lighting, zero cast shadows, orthographic straight-on view, and generous pure #00FF00 space separating every item: Top row: 4 to 6 individual leaves or needle sprays (front and underside); Middle row: 2 distinct non-overlapping leafy twigs with woody stems; Bottom row: 1 large crisp straight-edged rectangular close-up swatch of furrowed <SPECIES> bark with no perspective and even shadowless light. Pure botanical macro photography style, sharp natural detail, no text, no labels, no borders, no shadows, pure #00FF00 background everywhere outside the specimens.";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlantKind {
    Olive,
    Broadleaf,
    Birch,
    Spruce,
    Fir,
    Larch,
    Pine,
    Rowan,
    Fern,
    Grass,
    Shrub,
}

impl PlantKind {
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "olive" => Some(Self::Olive),
            "tree" | "broadleaf" | "oak" => Some(Self::Broadleaf),
            "birch" | "silver_birch" | "betula" => Some(Self::Birch),
            "spruce" | "conifer" | "picea" => Some(Self::Spruce),
            "fir" | "abies" => Some(Self::Fir),
            "larch" | "larix" => Some(Self::Larch),
            "pine" | "stone_pine" | "cedar" | "pinus" => Some(Self::Pine),
            "rowan" | "sorbus" => Some(Self::Rowan),
            "fern" | "rosette" | "bergenia" => Some(Self::Fern),
            "grass" | "sedge" | "tuft" => Some(Self::Grass),
            "shrub" | "bush" | "bilberry" => Some(Self::Shrub),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Olive => "olive",
            Self::Broadleaf => "broadleaf",
            Self::Birch => "birch",
            Self::Spruce => "spruce",
            Self::Fir => "fir",
            Self::Larch => "larch",
            Self::Pine => "pine",
            Self::Rowan => "rowan",
            Self::Fern => "fern",
            Self::Grass => "grass",
            Self::Shrub => "shrub",
        }
    }

    pub fn is_conifer(self) -> bool {
        matches!(self, Self::Spruce | Self::Fir | Self::Larch | Self::Pine)
    }

    pub fn is_understory(self) -> bool {
        matches!(self, Self::Fern | Self::Grass | Self::Shrub)
    }

    fn default_height_m(self, age: f32) -> f32 {
        let a = age.clamp(0.0, 1.0);
        match self {
            Self::Olive => 2.6 + 1.6 * a,
            Self::Broadleaf => 3.4 + 3.2 * a,
            Self::Birch => 4.2 + 5.0 * a,
            Self::Spruce | Self::Fir => 5.0 + 9.0 * a,
            Self::Larch => 5.5 + 9.5 * a,
            Self::Pine => 4.5 + 8.0 * a,
            Self::Rowan => 3.0 + 2.8 * a,
            Self::Fern => 0.32 + 0.28 * a,
            Self::Grass => 0.25 + 0.25 * a,
            Self::Shrub => 0.35 + 0.35 * a,
        }
    }

    fn wood_params(self) -> (&'static str, f32, f32, f32, f32, f32) {
        // (foliage_kind, stiffness, damping, flutter_hz, tear_speed, pale_underside)
        match self {
            Self::Olive => ("tree", 1.0, 0.35, 5.5, 22.0, 0.42),
            Self::Broadleaf => ("tree", 1.0, 0.35, 5.0, 22.0, 0.25),
            Self::Birch => ("tree", 0.72, 0.28, 6.8, 20.0, 0.22),
            Self::Spruce | Self::Fir => ("tree", 1.15, 0.42, 4.2, 26.0, 0.15),
            Self::Larch => ("tree", 0.92, 0.32, 6.2, 24.0, 0.20),
            Self::Pine => ("tree", 1.25, 0.44, 3.8, 28.0, 0.18),
            Self::Rowan => ("tree", 0.85, 0.34, 5.6, 20.0, 0.26),
            Self::Fern => ("plant", 0.35, 0.25, 4.8, 16.0, 0.25),
            Self::Grass => ("plant", 0.18, 0.20, 6.5, 18.0, 0.12),
            Self::Shrub => ("plant", 0.55, 0.32, 5.8, 18.0, 0.22),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlantOptions {
    pub kind: PlantKind,
    pub species: String,
    pub sheet: Option<PathBuf>,
    pub normal_sheet: Option<PathBuf>,
    pub normal_opengl: bool,
    pub seed: u64,
    pub age: f32,
    pub height_m: Option<f32>,
    pub lean_deg: f32,
    pub lean_yaw_deg: f32,
    pub bare_trunk: f32,
    pub sag: f32,
    pub tip_up: f32,
    pub crown_flat: f32,
    pub snow_load: f32,
    pub dead: bool,
    pub fallen: bool,
}

impl Default for PlantOptions {
    fn default() -> Self {
        Self {
            kind: PlantKind::Olive,
            species: "old olive".into(),
            sheet: None,
            normal_sheet: None,
            normal_opengl: false,
            seed: 1,
            age: 0.65,
            height_m: None,
            lean_deg: 0.0,
            lean_yaw_deg: 0.0,
            bare_trunk: 0.28,
            sag: 0.35,
            tip_up: 0.45,
            crown_flat: 0.2,
            snow_load: 0.0,
            dead: false,
            fallen: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PlantReport {
    pub kind: String,
    pub species: String,
    pub seed: u64,
    pub triangles: usize,
    pub wood_triangles: usize,
    pub foliage_triangles: usize,
    pub branches: usize,
    pub twigs_or_fronds: usize,
    pub size_m: [f32; 3],
    pub foliage_schema: &'static str,
    pub used_sheet: bool,
    pub bark_min_block_std: f32,
}

// ---------------------------------------------------------------------------
// Deterministic RNG
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        if s == 0 {
            s = 0xDEAD_BEEF_CAFE_BABE;
        }
        Self(s)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    fn gauss_approx(&mut self) -> f32 {
        (self.f32() + self.f32() + self.f32() - 1.5) * 1.15
    }
}

// ---------------------------------------------------------------------------
// Image & Botanical Sheet Processing (pure Rust, PNG + JPEG via Picture::decode)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Img {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

impl Img {
    fn new(w: u32, h: u32, fill: [u8; 4]) -> Self {
        let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for _ in 0..(w as usize) * (h as usize) {
            rgba.extend_from_slice(&fill);
        }
        Self { w, h, rgba }
    }

    fn load(path: &Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path).map_err(|e| {
            refused(
                format!("cannot read botanical sheet \"{}\": {e}", path.display()),
                "pass a valid PNG or JPEG sheet path to --sheet",
            )
        })?;
        let pic = Picture::decode(path.to_string_lossy(), &bytes)?;
        Ok(Self {
            w: pic.size[0],
            h: pic.size[1],
            rgba: pic.pixels,
        })
    }

    fn get(&self, x: u32, y: u32) -> [u8; 4] {
        let x = x.min(self.w - 1) as usize;
        let y = y.min(self.h - 1) as usize;
        let i = (y * self.w as usize + x) * 4;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2], self.rgba[i + 3]]
    }

    fn set(&mut self, x: u32, y: u32, px: [u8; 4]) {
        if x >= self.w || y >= self.h {
            return;
        }
        let i = (y as usize * self.w as usize + x as usize) * 4;
        self.rgba[i..i + 4].copy_from_slice(&px);
    }

    fn crop(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        let x0 = x0.min(self.w.saturating_sub(1));
        let y0 = y0.min(self.h.saturating_sub(1));
        let x1 = x1.max(x0 + 1).min(self.w);
        let y1 = y1.max(y0 + 1).min(self.h);
        let nw = x1 - x0;
        let nh = y1 - y0;
        let mut out = Self::new(nw, nh, [0, 0, 0, 0]);
        for y in 0..nh {
            for x in 0..nw {
                out.set(x, y, self.get(x0 + x, y0 + y));
            }
        }
        out
    }

    fn resize(&self, nw: u32, nh: u32) -> Self {
        let nw = nw.max(1);
        let nh = nh.max(1);
        let mut out = Self::new(nw, nh, [0, 0, 0, 0]);
        let sx = self.w as f32 / nw as f32;
        let sy = self.h as f32 / nh as f32;
        for y in 0..nh {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.h - 1) as f32);
            let y0 = fy.floor() as u32;
            let y1 = (y0 + 1).min(self.h - 1);
            let ty = fy - y0 as f32;
            for x in 0..nw {
                let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (self.w - 1) as f32);
                let x0 = fx.floor() as u32;
                let x1 = (x0 + 1).min(self.w - 1);
                let tx = fx - x0 as f32;
                let p00 = self.get(x0, y0);
                let p10 = self.get(x1, y0);
                let p01 = self.get(x0, y1);
                let p11 = self.get(x1, y1);
                let mut px = [0u8; 4];
                for c in 0..4 {
                    let a = p00[c] as f32 * (1.0 - tx) + p10[c] as f32 * tx;
                    let b = p01[c] as f32 * (1.0 - tx) + p11[c] as f32 * tx;
                    px[c] = (a * (1.0 - ty) + b * ty).round().clamp(0.0, 255.0) as u8;
                }
                out.set(x, y, px);
            }
        }
        out
    }
}

/// Remove `#00FF00` chroma-key background with zero green halo and bleed edge colours into alpha=0.
fn despill_and_cutout(src: &Img) -> (Img, Vec<u8>) {
    let n = (src.w as usize) * (src.h as usize);
    let mut mask = vec![255u8; n];
    let mut out = src.clone();

    for i in 0..n {
        let r = src.rgba[i * 4] as f32;
        let g = src.rgba[i * 4 + 1] as f32;
        let b = src.rgba[i * 4 + 2] as f32;
        let rb = r.max(b);
        let green_excess = g - rb;
        // Pure chroma green screen check: bright green far above red & blue
        if g > 135.0 && green_excess > 48.0 && g > rb * 1.32 {
            mask[i] = 0;
            out.rgba[i * 4 + 3] = 0;
        } else if g > 110.0 && green_excess > 26.0 && g > rb * 1.18 {
            // Transition rim: despill excess green and taper alpha
            let t = ((green_excess - 26.0) / 22.0).clamp(0.0, 1.0);
            let alpha = ((1.0 - t) * 255.0).round() as u8;
            mask[i] = alpha;
            out.rgba[i * 4 + 1] = (g.min(rb * 1.12 + 8.0)).clamp(0.0, 255.0) as u8;
            out.rgba[i * 4 + 3] = alpha;
        } else {
            // Subtle green spill suppression near edges
            if green_excess > 24.0 && g > 170.0 {
                out.rgba[i * 4 + 1] = (rb * 1.12 + 12.0).min(g).clamp(0.0, 255.0) as u8;
            }
            out.rgba[i * 4 + 3] = 255;
        }
    }

    // 1px mask erosion to shave any remaining 1px chroma fringe on cutouts
    let (w, h) = (src.w as usize, src.h as usize);
    let orig_mask = mask.clone();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            if orig_mask[idx] > 0 {
                let nb_min = orig_mask[idx - 1]
                    .min(orig_mask[idx + 1])
                    .min(orig_mask[idx - w])
                    .min(orig_mask[idx + w]);
                if nb_min < 128 {
                    mask[idx] = (orig_mask[idx] / 2).min(110);
                    out.rgba[idx * 4 + 3] = mask[idx];
                    // Despill edge pixel aggressively
                    let r = out.rgba[idx * 4] as f32;
                    let b = out.rgba[idx * 4 + 2] as f32;
                    let g = out.rgba[idx * 4 + 1] as f32;
                    out.rgba[idx * 4 + 1] = g.min(r.max(b) * 1.08 + 6.0).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    // Bleed opaque foreground RGB 3 passes into alpha==0 pixels so bilinear mipmaps have ZERO halo!
    for _ in 0..3 {
        let prev = out.rgba.clone();
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let idx = y * w + x;
                if prev[idx * 4 + 3] < 128 {
                    let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                    for nidx in [idx - 1, idx + 1, idx - w, idx + w] {
                        if prev[nidx * 4 + 3] >= 128 {
                            sr += prev[nidx * 4] as u32;
                            sg += prev[nidx * 4 + 1] as u32;
                            sb += prev[nidx * 4 + 2] as u32;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        out.rgba[idx * 4] = (sr / cnt) as u8;
                        out.rgba[idx * 4 + 1] = (sg / cnt) as u8;
                        out.rgba[idx * 4 + 2] = (sb / cnt) as u8;
                    }
                }
            }
        }
    }

    (out, mask)
}

/// Drop stray neighboring stem tips inside a twig crop by keeping only the largest bridged component.
fn keep_largest_bridged_component(img: &mut Img, bridge_px: usize) {
    let (w, h) = (img.w as usize, img.h as usize);
    let n = w * h;
    let mut fg = vec![false; n];
    for i in 0..n {
        fg[i] = img.rgba[i * 4 + 3] > 128;
    }
    // Box dilation of radius `bridge_px` via separable 1D pass (fast!)
    let mut dil_x = vec![false; n];
    for y in 0..h {
        let mut run = 0usize;
        for x in 0..w {
            if fg[y * w + x] {
                run = bridge_px + 1;
            }
            if run > 0 {
                dil_x[y * w + x] = true;
                run -= 1;
            }
        }
        run = 0;
        for x in (0..w).rev() {
            if fg[y * w + x] {
                run = bridge_px + 1;
            }
            if run > 0 {
                dil_x[y * w + x] = true;
                run -= 1;
            }
        }
    }
    let mut dil = vec![false; n];
    for x in 0..w {
        let mut run = 0usize;
        for y in 0..h {
            if dil_x[y * w + x] {
                run = bridge_px + 1;
            }
            if run > 0 {
                dil[y * w + x] = true;
                run -= 1;
            }
        }
        run = 0;
        for y in (0..h).rev() {
            if dil_x[y * w + x] {
                run = bridge_px + 1;
            }
            if run > 0 {
                dil[y * w + x] = true;
                run -= 1;
            }
        }
    }

    let mut labels = vec![0u32; n];
    let mut cur = 0u32;
    let mut best_label = 0u32;
    let mut best_area = 0usize;
    let mut q = VecDeque::new();
    for i in 0..n {
        if !dil[i] || labels[i] != 0 {
            continue;
        }
        cur += 1;
        let mut area = 0usize;
        labels[i] = cur;
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            if fg[u] {
                area += 1;
            }
            let (ux, uy) = (u % w, u / w);
            if ux > 0 && dil[u - 1] && labels[u - 1] == 0 {
                labels[u - 1] = cur;
                q.push_back(u - 1);
            }
            if ux + 1 < w && dil[u + 1] && labels[u + 1] == 0 {
                labels[u + 1] = cur;
                q.push_back(u + 1);
            }
            if uy > 0 && dil[u - w] && labels[u - w] == 0 {
                labels[u - w] = cur;
                q.push_back(u - w);
            }
            if uy + 1 < h && dil[u + w] && labels[u + w] == 0 {
                labels[u + w] = cur;
                q.push_back(u + w);
            }
        }
        if area > best_area {
            best_area = area;
            best_label = cur;
        }
    }
    if best_label > 0 {
        for i in 0..n {
            if labels[i] != best_label {
                img.rgba[i * 4 + 3] = 0;
            }
        }
    }
}

/// Build backlit translucency glow map (veins/woody stems stay 0, thin green blades glow softly).
fn make_translucency_glow(albedo: &Img) -> Img {
    let mut out = Img::new(albedo.w, albedo.h, [0, 0, 0, 255]);
    for y in 0..albedo.h {
        for x in 0..albedo.w {
            let [r, g, b, a] = albedo.get(x, y);
            if a < 128 {
                continue;
            }
            let rf = r as f32 / 255.0;
            let gf = g as f32 / 255.0;
            let bf = b as f32 / 255.0;
            let mx = rf.max(gf).max(bf).max(1e-4);
            let mn = rf.min(gf).min(bf);
            let sat = (mx - mn) / mx;
            let greenness = ((gf - bf * 0.85) * 1.8).clamp(0.0, 1.0);
            let lum = 0.299 * rf + 0.587 * gf + 0.114 * bf;
            // Thin sunlit blade = bright green + saturated; woody stems & dark veins stay low
            let tr = (lum * 0.75 + 0.25) * (0.3 + 0.7 * sat) * greenness;
            let tr = tr.clamp(0.0, 1.0).powf(1.35);
            out.set(
                x,
                y,
                [
                    (rf * tr * 1.15 * 255.0).clamp(0.0, 255.0) as u8,
                    (gf * tr * 1.25 * 255.0).clamp(0.0, 255.0) as u8,
                    (bf * tr * 0.72 * 255.0).clamp(0.0, 255.0) as u8,
                    255,
                ],
            );
        }
    }
    out
}

fn xflip_normal(img: &Img) -> Img {
    let mut out = img.clone();
    for px in out.rgba.chunks_exact_mut(4) {
        px[0] = 255 - px[0];
        px[3] = 255;
    }
    out
}

fn sobel_normal(src: &Img, strength: f32) -> Img {
    let mut out = Img::new(src.w, src.h, [128, 128, 255, 255]);
    let lum = |x: u32, y: u32| -> f32 {
        let [r, g, b, _] = src.get(x, y);
        (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0
    };
    for y in 0..src.h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(src.h - 1);
        for x in 0..src.w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(src.w - 1);
            let dx = (lum(xp, ym) + 2.0 * lum(xp, y) + lum(xp, yp))
                - (lum(xm, ym) + 2.0 * lum(xm, y) + lum(xm, yp));
            let dy = (lum(xm, yp) + 2.0 * lum(x, yp) + lum(xp, yp))
                - (lum(xm, ym) + 2.0 * lum(x, ym) + lum(xp, ym));
            let nx = -dx * strength;
            let ny = dy * strength;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            out.set(
                x,
                y,
                [
                    ((nx * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    ((ny * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    ((nz * inv * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    255,
                ],
            );
        }
    }
    out
}

/// Toroidal crossfade seamless tile (zero mirror-symmetry Rorschach blotches!).
fn seamless_crossfade(src: &Img, out_size: u32) -> Img {
    let s = src.resize(out_size, out_size);
    let n = out_size as usize;
    let weight = |i: usize| -> f32 {
        let d = (i.min(n - 1 - i) as f32) / (n as f32 * 0.5);
        let t = ((d - 0.15) / 0.35).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut mid = Img::new(out_size, out_size, [0, 0, 0, 255]);
    for y in 0..n {
        let wy = weight(y);
        let sy = (y + n / 2) % n;
        for x in 0..n {
            let a = s.get(x as u32, y as u32);
            let b = s.get(x as u32, sy as u32);
            let mut px = [255u8; 4];
            for c in 0..3 {
                px[c] = (a[c] as f32 * wy + b[c] as f32 * (1.0 - wy)).round().clamp(0.0, 255.0) as u8;
            }
            mid.set(x as u32, y as u32, px);
        }
    }
    let mut out = Img::new(out_size, out_size, [0, 0, 0, 255]);
    for y in 0..n {
        for x in 0..n {
            let wx = weight(x);
            let sx = (x + n / 2) % n;
            let a = mid.get(x as u32, y as u32);
            let b = mid.get(sx as u32, y as u32);
            let mut px = [255u8; 4];
            for c in 0..3 {
                px[c] = (a[c] as f32 * wx + b[c] as f32 * (1.0 - wx)).round().clamp(0.0, 255.0) as u8;
            }
            out.set(x as u32, y as u32, px);
        }
    }
    out
}

fn min_32x32_luma_std(img: &Img) -> f32 {
    if img.w < 32 || img.h < 32 {
        return 10.0;
    }
    let mut best = f32::INFINITY;
    let mut by = 0;
    while by + 32 <= img.h {
        let mut bx = 0;
        while bx + 32 <= img.w {
            let (mut s, mut s2) = (0.0f32, 0.0f32);
            for y in by..by + 32 {
                for x in bx..bx + 32 {
                    let [r, g, b, _] = img.get(x, y);
                    let l = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
                    s += l;
                    s2 += l * l;
                }
            }
            let n = 1024.0;
            let m = s / n;
            let st = (s2 / n - m * m).max(0.0).sqrt();
            if st < best {
                best = st;
            }
            bx += 32;
        }
        by += 32;
    }
    if best.is_finite() { best } else { 10.0 }
}

/// Rotate an extracted twig/frond crop and anchor its stem cleanly at bottom-center `(0.5, 1.0)`.
fn prepare_twig_card(rgba: &Img, nrm: &Img, deg: f32, out_size: u32) -> (Img, Img, Img) {
    let rad = deg.to_radians();
    let (c, s) = (rad.cos(), rad.sin());
    let (w, h) = (rgba.w as f32, rgba.h as f32);
    let rw = (w * c.abs() + h * s.abs()).ceil().max(1.0) as u32;
    let rh = (w * s.abs() + h * c.abs()).ceil().max(1.0) as u32;
    let mut rot_a = Img::new(rw, rh, [62, 82, 42, 0]);
    let mut rot_n = Img::new(rw, rh, [128, 128, 255, 255]);
    let (cx0, cy0) = (w * 0.5, h * 0.5);
    let (cx1, cy1) = (rw as f32 * 0.5, rh as f32 * 0.5);
    for y in 0..rh {
        let dy = y as f32 - cy1;
        for x in 0..rw {
            let dx = x as f32 - cx1;
            let sx = dx * c + dy * s + cx0;
            let sy = -dx * s + dy * c + cy0;
            if sx >= 0.0 && sy >= 0.0 && sx < w - 1.0 && sy < h - 1.0 {
                let ix = sx.round() as u32;
                let iy = sy.round() as u32;
                rot_a.set(x, y, rgba.get(ix, iy));
                rot_n.set(x, y, nrm.get(ix, iy));
            }
        }
    }
    // Tight bounding box of opaque pixels
    let (mut x0, mut y0, mut x1, mut y1) = (rw, rh, 0u32, 0u32);
    for y in 0..rh {
        for x in 0..rw {
            if rot_a.get(x, y)[3] > 128 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        let empty_a = Img::new(out_size, out_size, [62, 82, 42, 0]);
        let empty_n = Img::new(out_size, out_size, [128, 128, 255, 255]);
        let empty_g = Img::new(out_size, out_size, [0, 0, 0, 255]);
        return (empty_a, empty_n, empty_g);
    }
    let ca = rot_a.crop(x0, y0, x1, y1);
    let cn = rot_n.crop(x0, y0, x1, y1);
    let sc = ((out_size - 16) as f32 / ca.w as f32).min((out_size - 12) as f32 / ca.h as f32);
    let nw = ((ca.w as f32 * sc).round() as u32).clamp(1, out_size);
    let nh = ((ca.h as f32 * sc).round() as u32).clamp(1, out_size);
    let sa = ca.resize(nw, nh);
    let sn = cn.resize(nw, nh);

    let mut out_a = Img::new(out_size, out_size, [58, 76, 38, 0]);
    let mut out_n = Img::new(out_size, out_size, [128, 128, 255, 255]);
    let ox = (out_size - nw) / 2;
    let oy = out_size.saturating_sub(nh + 4);
    for y in 0..nh {
        for x in 0..nw {
            out_a.set(ox + x, oy + y, sa.get(x, y));
            out_n.set(ox + x, oy + y, sn.get(x, y));
        }
    }
    let out_g = make_translucency_glow(&out_a);
    (out_a, out_n, out_g)
}

// ---------------------------------------------------------------------------
// Procedural Fallback Textures (when --sheet is omitted)
// ---------------------------------------------------------------------------

fn fallback_bark(kind: PlantKind, dead: bool) -> (Img, Img, Img) {
    let sz = 256u32;
    let mut alb = Img::new(sz, sz, [90, 76, 62, 255]);
    let mut mr = Img::new(sz, sz, [0, 224, 0, 255]);
    for y in 0..sz {
        let vf = y as f32 / sz as f32;
        for x in 0..sz {
            let uf = x as f32 / sz as f32;
            let a = uf * TAU;
            let b = vf * TAU;
            let furrow = (a * 6.0 + (b * 2.0).sin() * 1.4).sin() * 0.5
                + (a * 13.0 - b * 3.0).cos() * 0.3
                + (a * 23.0 + b * 7.0).sin() * 0.2;
            let (r, g, bl) = if dead {
                let v = 135.0 + furrow * 34.0;
                (v * 0.98, v * 0.96, v * 0.92)
            } else if kind == PlantKind::Birch {
                // Papery white silver birch with crisp dark horizontal lenticel streaks!
                let lenticel = ((b * 9.0 + (a * 2.0).sin() * 0.4).sin() > 0.86
                    && (a * 3.0 + (b * 5.0).cos()).sin() > 0.05) as u8 as f32;
                let base = 216.0 + furrow * 14.0 - lenticel * 135.0;
                (base * 0.98, base * 0.96, base * 0.91)
            } else if kind.is_conifer() {
                // Warm reddish-grey scaly taiga conifer bark
                let plate = (b * 5.0 + (a * 4.0).sin()).cos() * 14.0;
                (
                    108.0 + furrow * 28.0 + plate,
                    82.0 + furrow * 22.0 + plate * 0.7,
                    66.0 + furrow * 18.0 + plate * 0.5,
                )
            } else {
                // Furrowed grey-brown Mediterranean olive / oak bark
                (
                    118.0 + furrow * 30.0,
                    104.0 + furrow * 26.0,
                    88.0 + furrow * 22.0,
                )
            };
            alb.set(
                x,
                y,
                [
                    r.clamp(16.0, 240.0) as u8,
                    g.clamp(16.0, 240.0) as u8,
                    bl.clamp(16.0, 240.0) as u8,
                    255,
                ],
            );
            let rough = (228.0 - furrow * 18.0).clamp(175.0, 248.0) as u8;
            mr.set(x, y, [0, rough, 0, 255]);
        }
    }
    let nrm = sobel_normal(&alb, 2.2);
    (alb, nrm, mr)
}

fn fallback_twig(kind: PlantKind, variant: usize) -> (Img, Img, Img) {
    let sz = 256u32;
    let mut alb = Img::new(sz, sz, [58, 86, 40, 0]);
    let (base_r, base_g, base_b) = match kind {
        PlantKind::Olive => (74.0, 96.0, 56.0),
        PlantKind::Birch => (88.0, 128.0, 52.0),
        PlantKind::Larch => (96.0, 126.0, 48.0),
        PlantKind::Spruce | PlantKind::Fir | PlantKind::Pine => (44.0, 74.0, 42.0),
        PlantKind::Fern | PlantKind::Grass => (72.0, 118.0, 46.0),
        _ => (66.0, 102.0, 44.0),
    };
    let shift = if variant == 0 { 1.0 } else { 0.92 };
    // Draw slender central woody stem
    for y in 24..252 {
        let cx = 128.0 + ((y as f32) * 0.04 + variant as f32).sin() * 3.0;
        for dx in -2i32..=2 {
            let x = (cx as i32 + dx).clamp(0, 255) as u32;
            alb.set(x, y, [78, 66, 48, 255]);
        }
    }
    // Draw crisp opposite lance leaves / conifer needles along the shoot
    let n_pairs = if kind.is_conifer() { 18 } else if kind == PlantKind::Fern { 14 } else { 5 };
    for p in 0..n_pairs {
        let f = p as f32 / (n_pairs.max(1) as f32);
        let sy = 228.0 - f * 188.0;
        let len = if kind.is_conifer() {
            34.0 + 18.0 * (1.0 - f * 0.6)
        } else if kind == PlantKind::Fern {
            86.0 * (1.0 - (f - 0.35).abs() * 1.15).max(0.22)
        } else {
            58.0 + 16.0 * (1.0 - f * 0.4)
        };
        let half_w = if kind.is_conifer() { 3.2 } else if kind == PlantKind::Fern { 7.5 } else { 11.5 };
        for side in [-1.0f32, 1.0f32] {
            let ang = side * (0.62 + 0.16 * (p % 2) as f32);
            let (ca, sa) = (ang.cos(), ang.sin());
            for step in 0..((len as i32) * 2) {
                let u = step as f32 / (len * 2.0);
                let w_here = half_w * (u * PI).sin().powf(0.7);
                let px0 = 128.0 + sa * u * len;
                let py0 = sy - ca * u * len;
                let iw = w_here.ceil() as i32;
                for off in -iw..=iw {
                    let frac = (off as f32 / w_here.max(1.0)).abs();
                    if frac > 1.0 {
                        continue;
                    }
                    let x = (px0 + ca * off as f32).round() as i32;
                    let y = (py0 + sa * off as f32).round() as i32;
                    if x >= 1 && x < 255 && y >= 1 && y < 255 {
                        let vein = if frac < 0.14 { 0.86 } else { 1.0 + 0.12 * (1.0 - frac) };
                        alb.set(
                            x as u32,
                            y as u32,
                            [
                                (base_r * shift * vein).clamp(15.0, 235.0) as u8,
                                (base_g * shift * vein).clamp(20.0, 240.0) as u8,
                                (base_b * shift * vein).clamp(15.0, 220.0) as u8,
                                255,
                            ],
                        );
                    }
                }
            }
        }
    }
    let nrm = sobel_normal(&alb, 1.8);
    let glow = make_translucency_glow(&alb);
    (alb, nrm, glow)
}

struct ExtractedSheet {
    bark_alb: Img,
    bark_nrm: Img,
    bark_mr: Img,
    bark_min_std: f32,
    foliage: Vec<(Img, Img, Img)>, // (rgba, normal, translucency_glow)
    frond_aspects: Vec<f32>,
}

fn extract_sheet(opts: &PlantOptions) -> Result<ExtractedSheet, Error> {
    let Some(sheet_path) = &opts.sheet else {
        let (bark_alb, bark_nrm, bark_mr) = fallback_bark(opts.kind, opts.dead);
        let bark_min_std = min_32x32_luma_std(&bark_alb);
        let foliage = vec![fallback_twig(opts.kind, 0), fallback_twig(opts.kind, 1)];
        return Ok(ExtractedSheet {
            bark_alb,
            bark_nrm,
            bark_mr,
            bark_min_std,
            foliage,
            frond_aspects: vec![0.42, 0.38],
        });
    };

    let raw = Img::load(sheet_path)?;
    let (mut rgba, mask) = despill_and_cutout(&raw);
    let sn_nrm = if let Some(np) = &opts.normal_sheet {
        let n = Img::load(np)?.resize(raw.w, raw.h);
        if opts.normal_opengl { n } else { xflip_normal(&n) }
    } else {
        sobel_normal(&raw, 2.0)
    };

    // Understory rosette/fern/grass: segment vertical spans across the full sheet width!
    if opts.kind.is_understory() {
        let (w, h) = (raw.w as usize, raw.h as usize);
        let mut col_fg = vec![false; w];
        for x in 0..w {
            for y in 0..h {
                if mask[y * w + x] > 128 {
                    col_fg[x] = true;
                    break;
                }
            }
        }
        let mut spans = Vec::new();
        let mut in_s = false;
        let mut s0 = 0usize;
        for x in 0..w {
            if col_fg[x] && !in_s {
                in_s = true;
                s0 = x;
            } else if !col_fg[x] && in_s {
                in_s = false;
                if x - s0 > (w / 18).max(16) {
                    spans.push((s0 as u32, x as u32));
                }
            }
        }
        if in_s && w - s0 > (w / 18).max(16) {
            spans.push((s0 as u32, w as u32));
        }
        if spans.is_empty() {
            spans.push((0, raw.w));
        }
        let mut foliage = Vec::new();
        let mut aspects = Vec::new();
        for &(x0, x1) in spans.iter().take(5) {
            let (mut y0, mut y1) = (raw.h, 0u32);
            for y in 0..raw.h {
                for x in x0..x1 {
                    if mask[y as usize * w + x as usize] > 128 {
                        y0 = y0.min(y);
                        y1 = y1.max(y + 1);
                    }
                }
            }
            if y1 <= y0 {
                continue;
            }
            let ca = rgba.crop(x0, y0, x1, y1);
            let cn = sn_nrm.crop(x0, y0, x1, y1);
            aspects.push((ca.w as f32 / ca.h.max(1) as f32).clamp(0.18, 0.95));
            let sa = ca.resize(512, 512);
            let sn = cn.resize(512, 512);
            let sg = make_translucency_glow(&sa);
            foliage.push((sa, sn, sg));
        }
        if foliage.is_empty() {
            foliage.push(fallback_twig(opts.kind, 0));
            aspects.push(0.42);
        }
        let (bark_alb, bark_nrm, bark_mr) = fallback_bark(opts.kind, opts.dead);
        let bark_min_std = min_32x32_luma_std(&bark_alb);
        return Ok(ExtractedSheet {
            bark_alb,
            bark_nrm,
            bark_mr,
            bark_min_std,
            foliage,
            frond_aspects: aspects,
        });
    }

    // Tree sheet layout: Top = single leaves, Middle (28%..54%) = 2 twigs, Bottom (>54%) = rectangular bark swatch.
    let (w, h) = (raw.w, raw.h);
    let y0_t = (h as f32 * 0.27) as u32;
    let y1_t = (h as f32 * 0.55) as u32;
    let mut left_a = rgba.crop(0, y0_t, w / 2, y1_t);
    let left_n = sn_nrm.crop(0, y0_t, w / 2, y1_t);
    keep_largest_bridged_component(&mut left_a, 14);
    let mut right_a = rgba.crop(w / 2, y0_t, w, y1_t);
    let right_n = sn_nrm.crop(w / 2, y0_t, w, y1_t);
    keep_largest_bridged_component(&mut right_a, 14);
    let tw_a = prepare_twig_card(&left_a, &left_n, 58.0, 512);
    let tw_b = prepare_twig_card(&right_a, &right_n, -58.0, 512);

    // Extract bottom bark strictly INSIDE the opaque rectangle (zero transparent-corner grey wedge!)
    let by_start = (h as f32 * 0.54) as u32;
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0u32, 0u32);
    for y in by_start..h {
        for x in 0..w {
            if mask[y as usize * w as usize + x as usize] > 248 {
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x + 1);
                by1 = by1.max(y + 1);
            }
        }
    }
    let (bark_alb, bark_nrm, bark_mr, bark_min_std) = if bx1 > bx0 + 40 && by1 > by0 + 40 {
        let pad = 12u32.min((bx1 - bx0) / 8).min((by1 - by0) / 8);
        let b_raw = raw.crop(bx0 + pad, by0 + pad, bx1 - pad, by1 - pad);
        let b_nrm = sn_nrm.crop(bx0 + pad, by0 + pad, bx1 - pad, by1 - pad);
        let tile_a = seamless_crossfade(&b_raw, 512);
        let tile_n = seamless_crossfade(&b_nrm, 512);
        let min_std = min_32x32_luma_std(&tile_a);
        if min_std < 3.0 {
            return Err(refused(
                format!(
                    "bark swatch in \"{}\" contains a flat-fill patch (min 32x32 std {min_std:.2})",
                    sheet_path.display()
                ),
                "keep the bark rectangle solid with no background showing inside it",
            ));
        }
        let mut tile_mr = Img::new(512, 512, [0, 224, 0, 255]);
        for y in 0..512 {
            for x in 0..512 {
                let [r, g, b, _] = tile_a.get(x, y);
                let l = (r as f32 + g as f32 + b as f32) / 765.0;
                let rough = ((0.94 - 0.14 * l) * 255.0).clamp(175.0, 250.0) as u8;
                tile_mr.set(x, y, [0, rough, 0, 255]);
            }
        }
        (tile_a, tile_n, tile_mr, min_std)
    } else {
        let (a, n, m) = fallback_bark(opts.kind, opts.dead);
        let st = min_32x32_luma_std(&a);
        (a, n, m, st)
    };

    // Guard against blank twig cutout if user passed a single-specimen sheet
    let has_left = tw_a.0.rgba.chunks_exact(4).filter(|p| p[3] > 128).count() > 400;
    let foliage = if has_left {
        vec![tw_a, tw_b]
    } else {
        keep_largest_bridged_component(&mut rgba, 16);
        vec![prepare_twig_card(&rgba, &sn_nrm, 0.0, 512)]
    };

    Ok(ExtractedSheet {
        bark_alb,
        bark_nrm,
        bark_mr,
        bark_min_std,
        foliage,
        frond_aspects: vec![0.78, 0.78],
    })
}

// ---------------------------------------------------------------------------
// 3D Math + Fluted Closed Tube + Foliage Wind Contract (`rendom.foliage/1`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct V3(f32, f32, f32);

impl V3 {
    fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1, self.2 + o.2) }
    fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1, self.2 - o.2) }
    fn mul(self, s: f32) -> Self { Self(self.0 * s, self.1 * s, self.2 * s) }
    fn dot(self, o: Self) -> f32 { self.0 * o.0 + self.1 * o.1 + self.2 * o.2 }
    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    fn len(self) -> f32 { self.dot(self).sqrt() }
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-7 { self.mul(1.0 / l) } else { Self(0.0, 0.0, 1.0) }
    }
    fn to_gltf(self) -> [f32; 3] { [self.0, self.2, -self.1] }
}

#[derive(Clone, Copy)]
struct PlantVert {
    pos: V3,
    nrm: V3,
    uv: [f32; 2],
    wind: [f32; 4],    // [branch_along, stiffness, leaf_flutter, phase]
    pivot: V3,         // turning point in engine Z-up (converted to glTF Y-up on write)
    wind_id: [u16; 4], // [branch_id, level, role (0=sways,1=hangs,2=rigid), trunk_flex_u16]
}

#[derive(Clone)]
struct BranchMeta {
    parent: i32,
    level: u16,
    role: u16, // 0=sways, 1=hangs, 2=rigid
    pivot: V3,
    tip: V3,
    radius: f32,
    stiffness: f32,
    phase: f32,
}

struct PrimBuf {
    verts: Vec<PlantVert>,
    idx: Vec<u32>,
    material: usize,
}

impl PrimBuf {
    fn new(material: usize) -> Self {
        Self { verts: Vec::new(), idx: Vec::new(), material }
    }
}

fn sq_to_disk(sx: f32, sy: f32) -> (f32, f32) {
    (
        sx * (1.0 - 0.5 * sy * sy).max(0.0).sqrt(),
        sy * (1.0 - 0.5 * sx * sx).max(0.0).sqrt(),
    )
}

#[allow(clippy::too_many_arguments)]
fn append_fluted_tube(
    buf: &mut PrimBuf,
    pts: &[V3],
    radii: &[f32],
    n_sides: usize,
    bark_amp: f32,
    root_flare: f32,
    seed: f32,
    branch_id: u16,
    level: u16,
    role: u16,
    pivot: V3,
    stiffness: f32,
    phase: f32,
    trunk_flex: f32,
) {
    let n_sides = (n_sides / 4).max(1) * 4;
    let m = n_sides / 4;
    let n_pts = pts.len();
    if n_pts < 2 {
        return;
    }

    let mut perim_ij = Vec::with_capacity(n_sides);
    for i in 0..m { perim_ij.push((i, 0)); }
    for j in 0..m { perim_ij.push((m, j)); }
    for i in (1..=m).rev() { perim_ij.push((i, m)); }
    for j in (1..=m).rev() { perim_ij.push((0, j)); }

    let mut tans = Vec::with_capacity(n_pts);
    for k in 0..n_pts {
        let d = if k == 0 {
            pts[1].sub(pts[0])
        } else if k + 1 == n_pts {
            pts[k].sub(pts[k - 1])
        } else {
            pts[k + 1].sub(pts[k - 1])
        };
        tans.push(d.norm());
    }

    let (mut u_vec, mut v_vec) = if root_flare > 0.0 {
        (V3(1.0, 0.0, 0.0), V3(0.0, 1.0, 0.0))
    } else {
        let r = if tans[0].0.abs() < 0.8 { V3(1.0, 0.0, 0.0) } else { V3(0.0, 1.0, 0.0) };
        let u = tans[0].cross(r).norm();
        let v = tans[0].cross(u);
        (u, v)
    };
    let mut frames = vec![(u_vec, v_vec)];
    for k in 1..n_pts {
        let (tp, tc) = (tans[k - 1], tans[k]);
        let ax = tp.cross(tc);
        let sa = ax.len();
        let ca = tp.dot(tc).clamp(-1.0, 1.0);
        if sa > 1e-6 {
            let axis = ax.mul(1.0 / sa);
            let ang = sa.atan2(ca);
            let (c, s) = (ang.cos(), ang.sin());
            let rot = u_vec
                .mul(c)
                .add(axis.cross(u_vec).mul(s))
                .add(axis.mul(axis.dot(u_vec) * (1.0 - c)));
            u_vec = rot.sub(tc.mul(rot.dot(tc))).norm();
            v_vec = tc.cross(u_vec);
        }
        frames.push((u_vec, v_vec));
    }

    let radial_mod = |ang: f32, frac: f32| -> f32 {
        let mut r = 1.0f32;
        if root_flare > 0.0 {
            let rf = (-frac * 4.8).exp();
            let lobe = (0.5 + 0.5 * (5.0 * ang + 0.9 * (ang * 2.0).sin() + seed).cos()).powf(2.1);
            r += root_flare * rf * (0.28 + 0.92 * lobe);
        }
        if bark_amp > 0.0 {
            let ph = ang + 2.2 * frac;
            let ridge = 0.65 * (7.0 * ph + seed).sin() + 0.35 * (13.0 * ph - 2.5 * frac + seed * 1.7).cos();
            r += bark_amp * (1.0 - 0.35 * frac) * ridge;
        }
        r.max(0.35)
    };

    let mut arc = vec![0.0f32; n_pts];
    for k in 1..n_pts {
        arc[k] = arc[k - 1] + pts[k].sub(pts[k - 1]).len();
    }
    let total_arc = arc[n_pts - 1].max(1e-4);
    let mean_r: f32 = radii.iter().sum::<f32>() / radii.len() as f32;
    let u_scale = (TAU * mean_r * 1.4).max(0.35);
    let v_scale = 0.75;
    let tf_u16 = (trunk_flex.clamp(0.0, 1.0) * 65535.0).round() as u16;

    let perim_xy: Vec<(f32, f32)> = perim_ij
        .iter()
        .map(|&(i, j)| sq_to_disk((i as f32 / m as f32) * 2.0 - 1.0, (j as f32 / m as f32) * 2.0 - 1.0))
        .collect();

    let base_v = buf.verts.len() as u32;
    for k in 0..n_pts {
        let frac = k as f32 / (n_pts - 1) as f32;
        let along = (arc[k] / total_arc).clamp(0.0, 1.0);
        let (uk, vk) = frames[k];
        let rk = radii[k];
        let vv = arc[k] / v_scale;
        let tf_here = if level == 0 {
            (along.powf(1.35) * 65535.0).round() as u16
        } else {
            tf_u16
        };
        for s in 0..=n_sides {
            let (dx, dy) = perim_xy[s % n_sides];
            let ang = dy.atan2(dx);
            let rm = radial_mod(ang, frac);
            let dir = uk.mul(dx).add(vk.mul(dy));
            let pos = pts[k].add(dir.mul(rk * rm));
            let nrm = dir.norm();
            buf.verts.push(PlantVert {
                pos,
                nrm,
                uv: [(s as f32 / n_sides as f32) * u_scale, vv],
                wind: [along, stiffness, 0.0, phase],
                pivot,
                wind_id: [branch_id, level, role, tf_here],
            });
        }
    }
    let stride = (n_sides + 1) as u32;
    for k in 0..(n_pts - 1) as u32 {
        for s in 0..n_sides as u32 {
            let a = base_v + k * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            // Outward winding
            buf.idx.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // Closed quad end-caps (zero stars!)
    for (is_top, cap_k, cap_nrm) in [(false, 0usize, tans[0].mul(-1.0)), (true, n_pts - 1, tans[n_pts - 1])] {
        let (uc, vc) = frames[cap_k];
        let rc = radii[cap_k];
        let frac = if is_top { 1.0 } else { 0.0 };
        let tf_here = if level == 0 {
            if is_top { 65535 } else { 0 }
        } else {
            tf_u16
        };
        let cbase = buf.verts.len() as u32;
        for j in 0..=m {
            for i in 0..=m {
                let (dx, dy) = sq_to_disk((i as f32 / m as f32) * 2.0 - 1.0, (j as f32 / m as f32) * 2.0 - 1.0);
                let ang = dy.atan2(dx);
                let r_rad = (dx * dx + dy * dy).sqrt();
                let rm = 1.0 + (radial_mod(ang, frac) - 1.0) * r_rad;
                let pos = pts[cap_k].add(uc.mul(dx * rc * rm)).add(vc.mul(dy * rc * rm));
                buf.verts.push(PlantVert {
                    pos,
                    nrm: cap_nrm,
                    uv: [(i as f32 / m as f32) * 0.25, (j as f32 / m as f32) * 0.25],
                    wind: [frac, stiffness, 0.0, phase],
                    pivot,
                    wind_id: [branch_id, level, role, tf_here],
                });
            }
        }
        let gstride = (m + 1) as u32;
        for j in 0..m as u32 {
            for i in 0..m as u32 {
                let a = cbase + j * gstride + i;
                let b = a + 1;
                let c = a + gstride;
                let d = c + 1;
                if is_top {
                    buf.idx.extend_from_slice(&[a, b, d, a, d, c]);
                } else {
                    buf.idx.extend_from_slice(&[a, d, b, a, c, d]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grow_curved_branch(
    p0: V3,
    d0: V3,
    len: f32,
    r0: f32,
    r1: f32,
    steps: usize,
    rng: &mut Rng,
    gnarl: f32,
    sag: f32,
    tip_up: f32,
) -> (Vec<V3>, Vec<f32>) {
    let mut pts = Vec::with_capacity(steps + 1);
    let mut rads = Vec::with_capacity(steps + 1);
    let mut p = p0;
    let mut d = d0.norm();
    let step_l = len / steps.max(1) as f32;
    pts.push(p);
    rads.push(r0);
    for k in 1..=steps {
        let f = k as f32 / steps as f32;
        let j = V3(rng.gauss_approx() * gnarl, rng.gauss_approx() * gnarl, rng.gauss_approx() * gnarl * 0.6);
        // Age sag in the middle, J-hook upsweep at outer tips!
        let dz = -sag * (1.0 - f) * 0.45 + tip_up * f * f * 0.55;
        d = d.add(j).add(V3(0.0, 0.0, dz)).norm();
        p = p.add(d.mul(step_l));
        pts.push(p);
        rads.push(r0 + (r1 - r0) * f.powf(0.82));
    }
    (pts, rads)
}

fn basis_from_dir(dir: V3, roll: f32) -> (V3, V3, V3) {
    let z = dir.norm();
    let ref_v = if z.2.abs() < 0.9 { V3(0.0, 0.0, 1.0) } else { V3(1.0, 0.0, 0.0) };
    let x0 = ref_v.cross(z).norm();
    let y0 = z.cross(x0);
    let (cr, sr) = (roll.cos(), roll.sin());
    let x = x0.mul(cr).add(y0.mul(sr));
    let y = y0.mul(cr).sub(x0.mul(sr));
    (x, y, z)
}

/// Append one 3-card crossed V-folded twig sprig (12 tris) with exact `rendom.foliage/1` leaf flutter!
#[allow(clippy::too_many_arguments)]
fn append_crossed_twig(
    buf: &mut PrimBuf,
    origin: V3,
    dir: V3,
    roll: f32,
    width: f32,
    length: f32,
    branch_id: u16,
    role: u16,
    branch_along: f32,
    phase: f32,
    trunk_flex: f32,
) {
    let (bx, by, bz) = basis_from_dir(dir, roll);
    let tf_u16 = (trunk_flex.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let cards = [(0.0f32, 26.0f32, 1.00f32, 0.0f32), (120.0, 36.0, 0.94, 0.01), (240.0, 32.0, 0.96, 0.01)];
    for (yaw_d, pit_d, sc, oz) in cards {
        let base = buf.verts.len() as u32;
        let hw = width * sc * 0.5;
        let l = length * sc;
        let (cy, sy) = (yaw_d.to_radians().cos(), yaw_d.to_radians().sin());
        let (cp, sp) = (pit_d.to_radians().cos(), pit_d.to_radians().sin());
        let local = [
            (-hw, 0.015 * sc, 0.0, 0.0, 1.0, 0.22),
            (0.0, 0.0, 0.0, 0.5, 1.0, 0.00),
            (hw, 0.015 * sc, 0.0, 1.0, 1.0, 0.22),
            (-hw, 0.028 * sc, l, 0.0, 0.0, 1.00),
            (0.0, 0.008 * sc, l * 1.04, 0.5, 0.0, 0.88),
            (hw, 0.028 * sc, l, 1.0, 0.0, 1.00),
        ];
        for (lx, ly, lz, u, v, flutter) in local {
            let py = ly * cp - lz * sp;
            let pz = ly * sp + lz * cp + oz;
            let rx = lx * cy - py * sy;
            let ry = lx * sy + py * cy;
            let pos = origin.add(bx.mul(rx)).add(by.mul(ry)).add(bz.mul(pz));
            let ln = V3((lx / hw.max(1e-4)) * 0.35, 0.65, 0.67).norm();
            let rnx = ln.0 * cy - ln.1 * sy;
            let rny = ln.0 * sy + ln.1 * cy;
            let nrm = bx.mul(rnx).add(by.mul(rny)).add(bz.mul(ln.2)).norm();
            buf.verts.push(PlantVert {
                pos,
                nrm,
                uv: [u, v],
                wind: [branch_along, 0.08, flutter, phase],
                pivot: origin,
                wind_id: [branch_id, 3, role, tf_u16],
            });
        }
        buf.idx.extend_from_slice(&[
            base, base + 1, base + 4, base, base + 4, base + 3,
            base + 1, base + 2, base + 5, base + 1, base + 5, base + 4,
        ]);
    }
}

struct Shoot {
    a: V3,
    b: V3,
    branch_id: u16,
    role: u16,
    trunk_flex: f32,
}

// ---------------------------------------------------------------------------
// Species Builders (Broadleaf/Olive/Birch, Monopodial Conifers, Understory)
// ---------------------------------------------------------------------------

fn build_tree_geometry(opts: &PlantOptions, rng: &mut Rng) -> (PrimBuf, Vec<PrimBuf>, Vec<BranchMeta>, usize) {
    let age = opts.age.clamp(0.0, 1.0);
    let target_h = opts.height_m.unwrap_or_else(|| opts.kind.default_height_m(age));
    let mut wood = PrimBuf::new(0);
    let mut fol_buckets: Vec<PrimBuf> = (0..4).map(|i| PrimBuf::new(1 + i)).collect();
    let mut branches: Vec<BranchMeta> = Vec::new();
    let mut shoots: Vec<Shoot> = Vec::new();

    let lean_rad = opts.lean_deg.to_radians();
    let lean_yaw = opts.lean_yaw_deg.to_radians();
    let lean_dir = V3(lean_yaw.cos(), lean_yaw.sin(), 0.0);

    if opts.kind.is_conifer() {
        // Monopodial continuous tapered leader + whorled tiers (Shishkin's spruce / fir / larch / stone pine!)
        let steps = 18usize;
        let base_r = match opts.kind {
            PlantKind::Pine => target_h * (0.042 + 0.020 * age),
            PlantKind::Larch => target_h * (0.032 + 0.014 * age),
            _ => target_h * (0.028 + 0.012 * age),
        };
        let mut t_pts = Vec::with_capacity(steps + 1);
        let mut t_rad = Vec::with_capacity(steps + 1);
        for k in 0..=steps {
            let f = k as f32 / steps as f32;
            // Phototropic curve: starts at lean_rad near ground, curves gently back to vertical!
            let curve = lean_rad.sin() * target_h * 0.35 * (1.0 - (-f * 3.0).exp());
            let sway = 0.025 * target_h * (f * 4.2 + opts.seed as f32).sin() * f;
            let p = V3(
                lean_dir.0 * curve + sway,
                lean_dir.1 * curve + 0.018 * target_h * (f * 3.3).cos() * f,
                f * target_h,
            );
            let r = base_r * (1.0 - f).powf(0.78) + 0.008 * f + base_r * 0.34 * (-f * 6.5).exp();
            t_pts.push(p);
            t_rad.push(r.max(0.006));
        }
        let trunk_phase = rng.f32();
        branches.push(BranchMeta {
            parent: -1,
            level: 0,
            role: 0,
            pivot: V3(0.0, 0.0, 0.0),
            tip: t_pts[steps],
            radius: base_r,
            stiffness: 0.94,
            phase: trunk_phase,
        });
        append_fluted_tube(
            &mut wood,
            &t_pts,
            &t_rad,
            16,
            0.09 + 0.08 * age,
            0.72,
            opts.seed as f32,
            0,
            0,
            0,
            V3(0.0, 0.0, 0.0),
            0.94,
            trunk_phase,
            0.0,
        );

        let bare = opts.bare_trunk.clamp(0.08, 0.78);
        let n_whorls = ((target_h / 0.55).round() as usize).clamp(7, 20);
        let crown_r_max = match opts.kind {
            PlantKind::Pine => target_h * (0.28 + 0.10 * opts.crown_flat),
            PlantKind::Larch => target_h * (0.24 + 0.06 * age),
            _ => target_h * 0.19,
        };
        for wi in 0..n_whorls {
            let wf = 0.12 + 0.85 * (wi as f32 / (n_whorls - 1).max(1) as f32);
            let ti_f = wf * steps as f32;
            let k0 = (ti_f.floor() as usize).min(steps - 1);
            let t_sub = ti_f - k0 as f32;
            let anchor = t_pts[k0].mul(1.0 - t_sub).add(t_pts[k0 + 1].mul(t_sub));
            let r_here = t_rad[k0] * (1.0 - t_sub) + t_rad[k0 + 1] * t_sub;
            let is_dead_stub = opts.dead || wf < bare;
            let n_limbs = if is_dead_stub { 3 } else if opts.kind == PlantKind::Pine { 4 } else { 5 };
            let az_base = (wi as f32) * 2.399_963; // golden-angle whorl stagger

            for li in 0..n_limbs {
                let az = az_base + (li as f32 / n_limbs as f32) * TAU + rng.range(-0.22, 0.22);
                let rel_crown = ((wf - bare) / (1.0 - bare).max(0.1)).clamp(0.0, 1.0);
                let env = if opts.kind == PlantKind::Pine {
                    // Old stone pine: heavy flat dome near top!
                    (0.55 + 0.45 * (rel_crown * PI).sin()) * (1.0 - 0.25 * rel_crown * (1.0 - opts.crown_flat))
                } else {
                    // Conical spire profile
                    (1.0 - rel_crown * 0.86).powf(0.75)
                };
                let blen = if is_dead_stub {
                    crown_r_max * rng.range(0.14, 0.30)
                } else {
                    crown_r_max * env * rng.range(0.82, 1.16)
                };
                let el = if is_dead_stub {
                    rng.range(-0.45, -0.15)
                } else {
                    // Upper whorls rise, lower whorls droop with age + snow!
                    -0.36 * (1.0 - rel_crown) * (0.6 + 0.6 * opts.sag + 0.4 * opts.snow_load) + 0.42 * rel_crown
                };
                let d0 = V3(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).norm();
                let br0 = (r_here * if opts.kind == PlantKind::Pine { 0.62 } else { 0.46 }).max(0.012);
                let p0_in = anchor.sub(d0.mul(br0 * 0.5));
                let gnarl = if opts.kind == PlantKind::Pine { 0.16 } else { 0.08 };
                let (bpts, mut brad) = grow_curved_branch(
                    p0_in,
                    d0,
                    blen + br0 * 0.5,
                    br0,
                    (br0 * 0.22).max(0.004),
                    if is_dead_stub { 3 } else { 5 },
                    rng,
                    gnarl,
                    opts.sag * (1.0 - rel_crown * 0.6) + opts.snow_load * 0.35,
                    if is_dead_stub { 0.0 } else { opts.tip_up * (0.5 + 0.5 * (1.0 - rel_crown)) },
                );
                brad[0] *= 1.35; // organic branch collar swell!
                let bid = branches.len().min(65534) as u16;
                let ph = rng.f32();
                let role = if opts.kind == PlantKind::Larch && !is_dead_stub { 1 } else { 0 };
                let stiff = (0.58 - 0.18 * rel_crown).clamp(0.25, 0.78);
                branches.push(BranchMeta {
                    parent: 0,
                    level: 1,
                    role,
                    pivot: anchor,
                    tip: *bpts.last().unwrap(),
                    radius: br0,
                    stiffness: stiff,
                    phase: ph,
                });
                append_fluted_tube(
                    &mut wood,
                    &bpts,
                    &brad,
                    8,
                    0.04,
                    0.0,
                    bid as f32,
                    bid,
                    1,
                    role,
                    anchor,
                    stiff,
                    ph,
                    wf.powf(1.35),
                );
                if !is_dead_stub {
                    for s_idx in 1..bpts.len() {
                        shoots.push(Shoot {
                            a: bpts[s_idx - 1],
                            b: bpts[s_idx],
                            branch_id: bid,
                            role,
                            trunk_flex: wf.powf(1.35),
                        });
                    }
                }
            }
        }
    } else {
        // Broadleaf / Olive / Silver Birch / Rowan: sympodial trunk + 4 Murray-law levels!
        let trunk_h = target_h * if opts.kind == PlantKind::Birch { 0.52 } else { 0.38 };
        let base_r = target_h * if opts.kind == PlantKind::Birch { 0.026 } else { 0.046 };
        let mut t_pts = Vec::with_capacity(13);
        let mut t_rad = Vec::with_capacity(13);
        for k in 0..=12 {
            let f = k as f32 / 12.0;
            let curve = lean_rad.sin() * trunk_h * 0.45 * (1.0 - (-f * 3.0).exp());
            let x = lean_dir.0 * curve + 0.045 * target_h * (f * 3.2 + opts.seed as f32).sin();
            let y = lean_dir.1 * curve + 0.032 * target_h * (f * 2.5 + 0.9).sin();
            let z = f * trunk_h;
            let r = base_r * (1.0 - f).powf(0.55)
                + base_r * 0.38 * f.powf(0.55)
                + base_r * 0.32 * (-f * 7.0).exp();
            t_pts.push(V3(x, y, z));
            t_rad.push(r.max(0.012));
        }
        let trunk_ph = rng.f32();
        branches.push(BranchMeta {
            parent: -1,
            level: 0,
            role: 0,
            pivot: V3(0.0, 0.0, 0.0),
            tip: t_pts[12],
            radius: base_r,
            stiffness: 0.92,
            phase: trunk_ph,
        });
        append_fluted_tube(
            &mut wood,
            &t_pts,
            &t_rad,
            20,
            if opts.kind == PlantKind::Birch { 0.04 } else { 0.14 },
            0.82,
            opts.seed as f32,
            0,
            0,
            0,
            V3(0.0, 0.0, 0.0),
            0.92,
            trunk_ph,
            0.0,
        );

        let boughs = [(7usize, 0.25f32, 0.38f32), (8, 2.10, 0.44), (9, 3.85, 0.50), (11, 5.20, 0.64), (12, 1.15, 0.92)];
        let is_weeping = opts.kind == PlantKind::Birch;
        for (bi, &(aidx, az0, el0)) in boughs.iter().enumerate() {
            let az = az0 + rng.range(-0.28, 0.28);
            let el = (el0 + if is_weeping { 0.25 } else { 0.0 }).min(1.25);
            let anchor = t_pts[aidx];
            let d0 = V3(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()).norm();
            let br0 = t_rad[aidx] * 0.62;
            let blen = target_h * rng.range(0.30, 0.38);
            let (bpts, mut brad) = grow_curved_branch(
                anchor.sub(d0.mul(br0 * 0.55)),
                d0,
                blen + br0 * 0.55,
                br0,
                br0 * 0.36,
                7,
                rng,
                0.15,
                0.05,
                0.14,
            );
            brad[0] *= 1.38;
            brad[1] *= 1.14;
            let bid = branches.len().min(65534) as u16;
            let ph = rng.f32();
            let tf = (aidx as f32 / 12.0).powf(1.3);
            branches.push(BranchMeta {
                parent: 0,
                level: 1,
                role: 0,
                pivot: anchor,
                tip: *bpts.last().unwrap(),
                radius: br0,
                stiffness: 0.55,
                phase: ph,
            });
            append_fluted_tube(&mut wood, &bpts, &brad, 12, 0.08, 0.0, (10 + bi) as f32, bid, 1, 0, anchor, 0.55, ph, tf);

            if !opts.dead {
                for &(sidx, d_az, d_el, sl_fac) in &[(3usize, -0.78f32, 0.10f32, 0.66f32), (4, 0.72, 0.16, 0.70), (6, -0.35, 0.24, 0.60), (7, 0.45, 0.20, 0.56)] {
                    let s_anchor = bpts[sidx];
                    let s_az = az + d_az + rng.range(-0.18, 0.18);
                    let s_el = (el + d_el + rng.range(-0.10, 0.12)).clamp(0.15, 1.28);
                    let sd0 = V3(s_az.cos() * s_el.cos(), s_az.sin() * s_el.cos(), s_el.sin()).norm();
                    let sr0 = brad[sidx] * 0.74;
                    let (spts, srad) = grow_curved_branch(
                        s_anchor,
                        sd0,
                        blen * sl_fac,
                        sr0,
                        (sr0 * 0.34).max(0.005),
                        5,
                        rng,
                        0.19,
                        if is_weeping { 0.35 } else { 0.04 },
                        if is_weeping { -0.25 } else { 0.12 },
                    );
                    let sid = branches.len().min(65534) as u16;
                    let sph = rng.f32();
                    let srole = if is_weeping { 1 } else { 0 };
                    branches.push(BranchMeta {
                        parent: bid as i32,
                        level: 2,
                        role: srole,
                        pivot: s_anchor,
                        tip: *spts.last().unwrap(),
                        radius: sr0,
                        stiffness: 0.28,
                        phase: sph,
                    });
                    append_fluted_tube(&mut wood, &spts, &srad, 8, 0.04, 0.0, sid as f32, sid, 2, srole, s_anchor, 0.28, sph, tf);

                    for &(tidx, td_az, td_el) in &[(2usize, -0.72f32, 0.10f32), (4, 0.68, 0.16), (5, 0.05, 0.22)] {
                        let t_anchor = spts[tidx];
                        let t_az = s_az + td_az + rng.range(-0.22, 0.22);
                        let t_el = (s_el + td_el + rng.range(-0.14, 0.16)).clamp(-0.2, 1.32);
                        let td0 = V3(t_az.cos() * t_el.cos(), t_az.sin() * t_el.cos(), t_el.sin()).norm();
                        let tr0 = (srad[tidx] * 0.70).max(0.004);
                        let (tpts, trad) = grow_curved_branch(
                            t_anchor,
                            td0,
                            blen * 0.36,
                            tr0,
                            0.003,
                            4,
                            rng,
                            0.22,
                            if is_weeping { 0.55 } else { 0.06 },
                            if is_weeping { -0.35 } else { 0.10 },
                        );
                        append_fluted_tube(&mut wood, &tpts, &trad, 4, 0.0, 0.0, tidx as f32, sid, 2, srole, s_anchor, 0.16, sph, tf);
                        shoots.push(Shoot { a: tpts[2], b: tpts[3], branch_id: sid, role: srole, trunk_flex: tf });
                        shoots.push(Shoot { a: tpts[3], b: tpts[4], branch_id: sid, role: srole, trunk_flex: tf });
                    }
                }
            }
        }
    }

    // Center X/Y bbox and ground Z=0 cleanly
    let (mut min_x, mut max_x, mut min_y, mut max_y, mut min_z) =
        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY);
    for v in &wood.verts {
        min_x = min_x.min(v.pos.0);
        max_x = max_x.max(v.pos.0);
        min_y = min_y.min(v.pos.1);
        max_y = max_y.max(v.pos.1);
        min_z = min_z.min(v.pos.2);
    }
    let shift = V3(0.5 * (min_x + max_x), 0.5 * (min_y + max_y), min_z);
    for v in &mut wood.verts {
        v.pos = v.pos.sub(shift);
        v.pivot = v.pivot.sub(shift);
    }
    for b in &mut branches {
        b.pivot = b.pivot.sub(shift);
        b.tip = b.tip.sub(shift);
    }
    for s in &mut shoots {
        s.a = s.a.sub(shift);
        s.b = s.b.sub(shift);
    }

    // Place crossed picture twigs on outer shoots!
    let mut twig_count = 0usize;
    if !opts.dead && !shoots.is_empty() {
        let n_twigs = if opts.kind.is_conifer() { 820 } else { 900 };
        let (tw_w, tw_l) = if opts.kind.is_conifer() {
            (target_h * 0.085, target_h * 0.115)
        } else {
            (target_h * 0.070, target_h * 0.085)
        };
        for i in 0..n_twigs {
            let sh = &shoots[i % shoots.len()];
            let tp = rng.range(0.25, 1.0);
            let pt = sh.a.mul(1.0 - tp).add(sh.b.mul(tp));
            let bdir = sh.b.sub(sh.a).norm();
            let rad_out = V3(pt.0, pt.1, 0.35).norm();
            let d = bdir
                .mul(0.45)
                .add(rad_out.mul(0.45))
                .add(V3(rng.gauss_approx() * 0.35, rng.gauss_approx() * 0.35, rng.gauss_approx() * 0.28))
                .norm();
            let sc = rng.range(0.76, 1.24);
            let sun = if pt.2 > target_h * 0.52 || rng.f32() < 0.52 { 0 } else { 1 };
            let bucket = (i % 2) * 2 + sun;
            append_crossed_twig(
                &mut fol_buckets[bucket],
                pt,
                d,
                rng.range(0.0, TAU),
                tw_w * sc,
                tw_l * sc,
                sh.branch_id,
                sh.role,
                tp,
                rng.f32(),
                sh.trunk_flex,
            );
            twig_count += 1;
        }
    }

    // If --fallen: tip tree horizontally onto Z=0 cleanly!
    if opts.fallen {
        let tip_fn = |p: V3| -> V3 { V3(p.2, p.1, (p.0 + target_h * 0.08).max(0.0)) };
        let rot_n = |n: V3| -> V3 { V3(n.2, n.1, n.0).norm() };
        for v in &mut wood.verts {
            v.pos = tip_fn(v.pos);
            v.nrm = rot_n(v.nrm);
            v.pivot = tip_fn(v.pivot);
        }
        for b in &mut fol_buckets {
            for v in &mut b.verts {
                v.pos = tip_fn(v.pos);
                v.nrm = rot_n(v.nrm);
                v.pivot = tip_fn(v.pivot);
            }
        }
        for b in &mut branches {
            b.pivot = tip_fn(b.pivot);
            b.tip = tip_fn(b.tip);
        }
    }

    (wood, fol_buckets, branches, twig_count)
}

fn build_understory_geometry(
    opts: &PlantOptions,
    aspects: &[f32],
    rng: &mut Rng,
) -> (Vec<PrimBuf>, Vec<BranchMeta>, usize) {
    let n_var = aspects.len().max(1);
    let mut buckets: Vec<PrimBuf> = (0..n_var).map(PrimBuf::new).collect();
    let mut branches = Vec::new();
    let scale_h = opts.height_m.unwrap_or_else(|| opts.kind.default_height_m(opts.age));

    let n_outer = if opts.kind == PlantKind::Grass { 24 } else { 10 };
    let n_inner = if opts.kind == PlantKind::Grass { 14 } else { 5 };
    let mut count = 0usize;

    let mut add_frond = |vi: usize, flen: f32, arch: f32, lift: f32, yaw: f32, ph: f32| {
        let fw = flen * aspects[vi % aspects.len()];
        let n_seg = 7usize;
        let bid = branches.len().min(65534) as u16;
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let tip = V3(flen * 0.75 * cy, flen * 0.75 * sy, flen * lift.sin() * 0.7);
        branches.push(BranchMeta {
            parent: -1,
            level: 0,
            role: 0,
            pivot: V3(0.0, 0.0, 0.0),
            tip,
            radius: 0.01,
            stiffness: 0.25,
            phase: ph,
        });
        let buf = &mut buckets[vi % n_var];
        let base = buf.verts.len() as u32;
        for k in 0..=n_seg {
            let f = k as f32 / n_seg as f32;
            let r_out = flen * f * (lift * 0.5 - arch * 0.35 * f).cos();
            let z_up = flen * f * (lift - arch * 0.45 * f).sin();
            let hw = fw * 0.5;
            for &(sx, u, dz_v, fl_edge) in &[(-hw, 0.0f32, 0.012f32, 1.0f32), (0.0, 0.5, 0.0, 0.65), (hw, 1.0, 0.012, 1.0)] {
                let lx = r_out;
                let ly = sx;
                let lz = (z_up + dz_v * (f * PI).sin()).max(0.008);
                let pos = V3(lx * cy - ly * sy, lx * sy + ly * cy, lz);
                let ln = V3((arch * 0.5 * f).sin() * 0.4, (sx / hw.max(1e-4)) * 0.25, 0.88).norm();
                let nrm = V3(ln.0 * cy - ln.1 * sy, ln.0 * sy + ln.1 * cy, ln.2).norm();
                buf.verts.push(PlantVert {
                    pos,
                    nrm,
                    uv: [u, 1.0 - f],
                    wind: [f, 0.22 * (1.0 - f), f * fl_edge, ph],
                    pivot: V3(0.0, 0.0, 0.0),
                    wind_id: [bid, if f > 0.6 { 3 } else { 0 }, 0, (f * 65535.0).round() as u16],
                });
            }
        }
        for k in 0..n_seg as u32 {
            let r0 = base + k * 3;
            let r1 = r0 + 3;
            buf.idx.extend_from_slice(&[
                r0, r0 + 1, r1 + 1, r0, r1 + 1, r1,
                r0 + 1, r0 + 2, r1 + 2, r0 + 1, r1 + 2, r1 + 1,
            ]);
        }
        count += 1;
    };

    for k in 0..n_outer {
        let yaw = (k as f32 / n_outer as f32) * TAU + rng.range(-0.18, 0.18);
        let fl = scale_h * rng.range(1.10, 1.38);
        let ph = rng.f32();
        add_frond(k % n_var.min(4), fl, 1.05, 0.72, yaw, ph);
    }
    for k in 0..n_inner {
        let yaw = (k as f32 / n_inner as f32) * TAU + 0.35 + rng.range(-0.20, 0.20);
        let fl = scale_h * rng.range(0.78, 1.02);
        let ph = rng.f32();
        add_frond(k % n_var.min(2), fl, 0.72, 1.05, yaw, ph);
    }
    if n_var >= 5 {
        for k in 0..3 {
            let yaw = (k as f32 / 3.0) * TAU + 0.6;
            let fl = scale_h * rng.range(0.45, 0.60);
            let ph = rng.f32();
            add_frond(4, fl, 0.22, 1.32, yaw, ph);
        }
    }

    (buckets, branches, count)
}

// ---------------------------------------------------------------------------
// `rendom.foliage/1` glTF 2.0 GLB Writer (zero COLOR_0 wind pollution!)
// ---------------------------------------------------------------------------

struct MatSpec {
    name: String,
    albedo: Img,
    normal: Img,
    mr: Option<Img>,
    emissive: Option<Img>,
    emissive_factor: [f32; 3],
    base_color_factor: [f32; 4],
    roughness: f32,
    normal_scale: f32,
    alpha_cutoff: Option<f32>,
    double_sided: bool,
}

fn write_foliage_glb(
    out_path: &Path,
    name: &str,
    prims: &[PrimBuf],
    mats: &[MatSpec],
    foliage_extras: Value,
) -> Result<[f32; 3], Error> {
    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();

    let add_bv = |bin: &mut Vec<u8>, bvs: &mut Vec<Value>, bytes: &[u8], target: Option<u32>| -> usize {
        bin.resize(bin.len().next_multiple_of(4), 0);
        let mut d = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            d["target"] = json!(t);
        }
        bin.extend_from_slice(bytes);
        bvs.push(d);
        bvs.len() - 1
    };

    let mut add_tex = |img: &Img| -> Result<usize, Error> {
        let png_bytes = png([img.w, img.h], &img.rgba)?;
        let bv = add_bv(&mut bin, &mut bvs, &png_bytes, None);
        let ii = images.len();
        images.push(json!({"bufferView": bv, "mimeType": "image/png"}));
        let ti = textures.len();
        textures.push(json!({"sampler": 0, "source": ii}));
        Ok(ti)
    };

    let mut gltf_mats = Vec::with_capacity(mats.len());
    for m in mats {
        let t_alb = add_tex(&m.albedo)?;
        let mut pbr = json!({
            "baseColorTexture": {"index": t_alb},
            "baseColorFactor": m.base_color_factor,
            "metallicFactor": 0.0,
            "roughnessFactor": if m.mr.is_some() { 1.0 } else { m.roughness },
        });
        if let Some(mr) = &m.mr {
            pbr["metallicRoughnessTexture"] = json!({"index": add_tex(mr)?});
        }
        let mut jm = json!({
            "name": m.name,
            "pbrMetallicRoughness": pbr,
            "normalTexture": {"index": add_tex(&m.normal)?, "scale": m.normal_scale},
            "doubleSided": m.double_sided,
        });
        if let Some(em) = &m.emissive {
            jm["emissiveTexture"] = json!({"index": add_tex(em)?});
            jm["emissiveFactor"] = json!(m.emissive_factor);
        }
        if let Some(cut) = m.alpha_cutoff {
            jm["alphaMode"] = json!("MASK");
            jm["alphaCutoff"] = json!(cut);
        }
        gltf_mats.push(jm);
    }

    let mut lo_all = [f32::INFINITY; 3];
    let mut hi_all = [f32::NEG_INFINITY; 3];
    let mut gltf_prims = Vec::new();

    for p in prims.iter().filter(|p| !p.idx.is_empty()) {
        let n = p.verts.len();
        let mut pos_g = Vec::with_capacity(n);
        let mut nrm_g = Vec::with_capacity(n);
        let mut uv_g = Vec::with_capacity(n);
        let mut wind_g = Vec::with_capacity(n);
        let mut piv_g = Vec::with_capacity(n);
        let mut wid_g = Vec::with_capacity(n);
        let mut plo = [f32::INFINITY; 3];
        let mut phi = [f32::NEG_INFINITY; 3];

        for v in &p.verts {
            let eng = [v.pos.0, v.pos.1, v.pos.2];
            for k in 0..3 {
                lo_all[k] = lo_all[k].min(eng[k]);
                hi_all[k] = hi_all[k].max(eng[k]);
            }
            let g = v.pos.to_gltf();
            for k in 0..3 {
                plo[k] = plo[k].min(g[k]);
                phi[k] = phi[k].max(g[k]);
            }
            pos_g.push(g);
            nrm_g.push(v.nrm.to_gltf());
            uv_g.push(v.uv);
            wind_g.push(v.wind);
            piv_g.push(v.pivot.to_gltf());
            wid_g.push(v.wind_id);
        }

        let mut push_acc = |bytes: &[u8], count: usize, comp: u32, ty: &str, target: u32, bounds: Option<([f32; 3], [f32; 3])>| -> usize {
            let bv = add_bv(&mut bin, &mut bvs, bytes, Some(target));
            let mut a = json!({"bufferView": bv, "componentType": comp, "count": count, "type": ty});
            if let Some((mn, mx)) = bounds {
                a["min"] = json!(mn);
                a["max"] = json!(mx);
            }
            accessors.push(a);
            accessors.len() - 1
        };

        let a_pos = push_acc(bytemuck::cast_slice(&pos_g), n, 5126, "VEC3", 34962, Some((plo, phi)));
        let a_nrm = push_acc(bytemuck::cast_slice(&nrm_g), n, 5126, "VEC3", 34962, None);
        let a_uv = push_acc(bytemuck::cast_slice(&uv_g), n, 5126, "VEC2", 34962, None);
        let a_wind = push_acc(bytemuck::cast_slice(&wind_g), n, 5126, "VEC4", 34962, None);
        let a_piv = push_acc(bytemuck::cast_slice(&piv_g), n, 5126, "VEC3", 34962, None);
        let a_wid = push_acc(bytemuck::cast_slice(&wid_g), n, 5123, "VEC4", 34962, None);
        let a_idx = push_acc(bytemuck::cast_slice(&p.idx), p.idx.len(), 5125, "SCALAR", 34963, None);

        gltf_prims.push(json!({
            "attributes": {
                "POSITION": a_pos,
                "NORMAL": a_nrm,
                "TEXCOORD_0": a_uv,
                "_RENDOM_WIND": a_wind,
                "_RENDOM_WIND_PIVOT": a_piv,
                "_RENDOM_WIND_ID": a_wid,
            },
            "indices": a_idx,
            "material": p.material,
        }));
    }

    bin.resize(bin.len().next_multiple_of(4), 0);
    let gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": "rendom-model-plant",
            "extras": { "rendom": { "foliage": foliage_extras } }
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": bvs,
        "accessors": accessors,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": textures,
        "materials": gltf_mats,
        "meshes": [{"name": name, "primitives": gltf_prims}],
    });
    let mut jb = serde_json::to_vec(&gltf).map_err(|e| refused(format!("json encode: {e}"), "check plant options"))?;
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    save(out_path, &out)?;

    Ok([
        (hi_all[0] - lo_all[0]).max(0.0),
        (hi_all[1] - lo_all[1]).max(0.0),
        (hi_all[2] - lo_all[2]).max(0.0),
    ])
}

/// Build a botanical plant or tree `.glb` carrying the `rendom.foliage/1` wind/branch schema.
pub fn build_plant(opts: &PlantOptions, out_path: &Path) -> Result<PlantReport, Error> {
    let extracted = extract_sheet(opts)?;
    let mut rng = Rng::new(opts.seed);
    let (fol_kind, stiffness, damping, flutter_hz, tear_speed, pale_underside) = opts.kind.wood_params();

    let (prims, mats, branches, wood_tris, fol_tris, twigs_or_fronds, wood_mats, fol_mats) =
        if opts.kind.is_understory() {
            let (buckets, branches, count) = build_understory_geometry(opts, &extracted.frond_aspects, &mut rng);
            let mut mats = Vec::new();
            let tints = [
                [1.04, 1.08, 0.94, 1.0],
                [0.94, 1.02, 0.92, 1.0],
                [1.00, 1.04, 0.96, 1.0],
                [0.92, 0.98, 0.90, 1.0],
                [1.06, 1.12, 0.90, 1.0],
            ];
            for (i, (a, n, g)) in extracted.foliage.into_iter().enumerate() {
                mats.push(MatSpec {
                    name: format!("{}_part_{i}", opts.kind.as_str()),
                    albedo: a,
                    normal: n,
                    mr: None,
                    emissive: Some(g),
                    emissive_factor: [0.06, 0.08, 0.03],
                    base_color_factor: tints[i % tints.len()],
                    roughness: 0.56,
                    normal_scale: 1.0,
                    alpha_cutoff: Some(0.42),
                    double_sided: true,
                });
            }
            let f_tris: usize = buckets.iter().map(|b| b.idx.len() / 3).sum();
            let f_mats: Vec<usize> = (0..mats.len()).collect();
            (buckets, mats, branches, 0usize, f_tris, count, Vec::new(), f_mats)
        } else {
            let (wood, fol_buckets, branches, count) = build_tree_geometry(opts, &mut rng);
            let w_tris = wood.idx.len() / 3;
            let f_tris: usize = fol_buckets.iter().map(|b| b.idx.len() / 3).sum();
            let mut prims = vec![wood];
            prims.extend(fol_buckets);

            let tw0 = extracted.foliage[0].clone();
            let tw1 = extracted.foliage.get(1).cloned().unwrap_or_else(|| tw0.clone());
            let mats = vec![
                MatSpec {
                    name: format!("{}_bark", opts.kind.as_str()),
                    albedo: extracted.bark_alb,
                    normal: extracted.bark_nrm,
                    mr: Some(extracted.bark_mr),
                    emissive: None,
                    emissive_factor: [0.0; 3],
                    base_color_factor: [1.0, 1.0, 1.0, 1.0],
                    roughness: 0.88,
                    normal_scale: 1.35,
                    alpha_cutoff: None,
                    double_sided: false,
                },
                MatSpec {
                    name: "foliage_A_sun".into(),
                    albedo: tw0.0.clone(),
                    normal: tw0.1.clone(),
                    mr: None,
                    emissive: Some(tw0.2.clone()),
                    emissive_factor: [0.06, 0.08, 0.03],
                    base_color_factor: [1.08, 1.10, 0.96, 1.0],
                    roughness: 0.58,
                    normal_scale: 1.0,
                    alpha_cutoff: Some(0.45),
                    double_sided: true,
                },
                MatSpec {
                    name: "foliage_A_shade".into(),
                    albedo: tw0.0,
                    normal: tw0.1,
                    mr: None,
                    emissive: Some(tw0.2),
                    emissive_factor: [0.03, 0.04, 0.02],
                    base_color_factor: [0.90, 0.96, 0.94, 1.0],
                    roughness: 0.64,
                    normal_scale: 1.0,
                    alpha_cutoff: Some(0.45),
                    double_sided: true,
                },
                MatSpec {
                    name: "foliage_B_sun".into(),
                    albedo: tw1.0.clone(),
                    normal: tw1.1.clone(),
                    mr: None,
                    emissive: Some(tw1.2.clone()),
                    emissive_factor: [0.06, 0.08, 0.03],
                    base_color_factor: [1.04, 1.08, 0.94, 1.0],
                    roughness: 0.58,
                    normal_scale: 1.0,
                    alpha_cutoff: Some(0.45),
                    double_sided: true,
                },
                MatSpec {
                    name: "foliage_B_shade".into(),
                    albedo: tw1.0,
                    normal: tw1.1,
                    mr: None,
                    emissive: Some(tw1.2),
                    emissive_factor: [0.03, 0.04, 0.02],
                    base_color_factor: [0.88, 0.95, 0.95, 1.0],
                    roughness: 0.64,
                    normal_scale: 1.0,
                    alpha_cutoff: Some(0.45),
                    double_sided: true,
                },
            ];
            (prims, mats, branches, w_tris, f_tris, count, vec![0], vec![1, 2, 3, 4])
        };

    let branches_json: Vec<Value> = branches
        .iter()
        .map(|b| {
            json!({
                "parent": b.parent,
                "level": b.level,
                "role": match b.role { 1 => "hangs", 2 => "rigid", _ => "sways" },
                "pivot": b.pivot.to_gltf(),
                "tip": b.tip.to_gltf(),
                "radius": b.radius,
                "stiffness": b.stiffness,
                "phase": b.phase,
            })
        })
        .collect();

    let extras = json!({
        "schema": "rendom.foliage/1",
        "kind": fol_kind,
        "wood": opts.kind.as_str(),
        "species": opts.species,
        "seed": opts.seed,
        "stiffness": stiffness,
        "damping": damping,
        "flutter_hz": flutter_hz,
        "tear_speed": tear_speed,
        "pale_underside": pale_underside,
        "wood_materials": wood_mats,
        "foliage_materials": fol_mats,
        "branches": branches_json,
    });

    let size_m = write_foliage_glb(out_path, opts.kind.as_str(), &prims, &mats, extras)?;
    Ok(PlantReport {
        kind: opts.kind.as_str().into(),
        species: opts.species.clone(),
        seed: opts.seed,
        triangles: wood_tris + fol_tris,
        wood_triangles: wood_tris,
        foliage_triangles: fol_tris,
        branches: branches.len(),
        twigs_or_fronds,
        size_m,
        foliage_schema: "rendom.foliage/1",
        used_sheet: opts.sheet.is_some(),
        bark_min_block_std: extracted.bark_min_std,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spruce_and_fern_emit_valid_rendom_foliage_v1_glbs() {
        let dir = tempfile::tempdir().unwrap();
        for (kind, species, name) in [
            (PlantKind::Spruce, "Siberian spruce", "spruce.glb"),
            (PlantKind::Olive, "old olive", "olive.glb"),
            (PlantKind::Birch, "silver birch", "birch.glb"),
            (PlantKind::Fern, "woodland fern", "fern.glb"),
        ] {
            let out = dir.path().join(name);
            let report = build_plant(
                &PlantOptions {
                    kind,
                    species: species.into(),
                    seed: 7,
                    bare_trunk: 0.35,
                    sag: 0.4,
                    tip_up: 0.5,
                    ..PlantOptions::default()
                },
                &out,
            )
            .unwrap();
            assert!(report.triangles > 300, "{name} too small: {}", report.triangles);
            assert!(report.branches > 0, "{name} missing branch hierarchy");
            assert_eq!(report.foliage_schema, "rendom.foliage/1");
            // Verify standard glTF reader loads cleanly and raw GLB JSON carries _RENDOM_WIND* + extras!
            let loaded = rendom_mesh::Mesh::read(&out).unwrap();
            assert!(!loaded.triangles.is_empty());
            let raw = std::fs::read(&out).unwrap();
            let jlen = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
            let text = std::str::from_utf8(&raw[20..20 + jlen]).unwrap();
            assert!(text.contains("\"_RENDOM_WIND\""), "{name} missing _RENDOM_WIND");
            assert!(text.contains("\"_RENDOM_WIND_PIVOT\""), "{name} missing _RENDOM_WIND_PIVOT");
            assert!(text.contains("\"_RENDOM_WIND_ID\""), "{name} missing _RENDOM_WIND_ID");
            assert!(text.contains("\"rendom.foliage/1\""), "{name} missing rendom.foliage/1");
            assert!(!text.contains("\"COLOR_0\""), "{name} must not pollute COLOR_0 with wind data");
        }
    }
}
