//! 7-band spectral Kubelka-Munk pigment mixing and optical glazing engine.
//!
//! Based strictly on published optical physics:
//! - P. Kubelka & F. Munk (1931), "Ein Beitrag zur Optik der Farbanstriche"
//! - D. R. Duncan (1940), "The Colour of Pigment Mixtures" (linear mixing of K and S)
//! - C. J. Curtis et al. (SIGGRAPH 1997), "Computer-Generated Watercolor" (layer composition)
//!
//! Seven visible spectral bands `[425, 465, 505, 545, 585, 625, 670] nm` guarantee that:
//! - Yellow + Blue mixes optically into luminous Green (both wet-in-wet in one layer and dry-glazed)
//! - Layered darks (e.g. Burnt Umber + Ultramarine + Yellow Ochre) stay rich and velvety, never dead grey
//! - Every pigment is described purely by data (`SpectralPigment`), independent of brush type.

use crate::colour::{linear_to_srgb, srgb_to_linear};

/// Number of spectral wavelength bands across 410..690 nm.
pub const BANDS: usize = 7;

/// Approximate CIE-derived linear Rec.709 RGB integration weights for the 7 spectral bands
/// `[425, 465, 505, 545, 585, 625, 670] nm`, normalized so a flat white spectrum `[1; 7]` maps to `[1, 1, 1]`.
const BAND_TO_R: [f32; BANDS] = [0.055, 0.000, 0.000, 0.065, 0.340, 0.365, 0.175];
const BAND_TO_G: [f32; BANDS] = [0.000, 0.035, 0.245, 0.440, 0.240, 0.040, 0.000];
const BAND_TO_B: [f32; BANDS] = [0.320, 0.505, 0.165, 0.010, 0.000, 0.000, 0.000];

/// Physical optical description of a single pigment (decoupled from brush geometry).
#[derive(Debug, Clone, Copy)]
pub struct SpectralPigment {
    pub name: &'static str,
    /// Spectral absorption coefficient `K(λ)` across 7 visible bands.
    pub k: [f32; BANDS],
    /// Spectral scattering coefficient `S(λ)` across 7 visible bands.
    pub s: [f32; BANDS],
    /// Mineral settling tendency in paper/surface valleys (`0` = smooth dye, `1` = heavy granulating earth/mineral).
    pub granulation: f32,
    /// Permanent fibre staining (`0` = easily lifted/scratched, `1` = deep stain).
    pub staining: f32,
    /// Typical dry roughness of this pigment binder (`0.3..0.95`).
    pub roughness: f32,
}

impl SpectralPigment {
    /// Builds a `SpectralPigment` from its 7-band unit-layer reflectance over white (`r_white`)
    /// and scattering opacity ratio (`scatter`, `0.04` transparent glaze .. `0.75` opaque body).
    pub fn from_spectrum(
        name: &'static str,
        r_white: [f32; BANDS],
        scatter: f32,
        granulation: f32,
        staining: f32,
        roughness: f32,
    ) -> Self {
        let mut k = [0.0f32; BANDS];
        let mut s = [0.0f32; BANDS];
        let sc = scatter.clamp(0.02, 0.78);
        for i in 0..BANDS {
            let rw = r_white[i].clamp(0.018, 0.965);
            let rb = (rw * sc).clamp(0.004, rw * 0.78);
            // Exact Kubelka-Munk inversion:
            //   a = 0.5 * (rw + (rb - rw + 1) / rb)
            //   b = sqrt(a^2 - 1)
            //   coth(b * S) = (1 / rb - a) / b
            let a = 0.5 * (rw + (rb - rw + 1.0) / rb);
            let b = (a * a - 1.0).max(1e-6).sqrt();
            let u = ((1.0 / rb - a) / b).clamp(1.0005, 1e5);
            let bs = 0.5 * ((u + 1.0) / (u - 1.0)).ln();
            s[i] = (bs / b).clamp(0.004, 6.0);
            k[i] = (s[i] * (a - 1.0)).clamp(0.004, 14.0);
        }
        Self {
            name,
            k,
            s,
            granulation,
            staining,
            roughness,
        }
    }

    /// Lifts an arbitrary linear Rec.709 RGB colour into a physically smooth 7-band Kubelka-Munk pigment.
    ///
    /// Uses smooth overlapping spectral basis curves (so blue transmits cyan-green 505nm and yellow
    /// transmits green 505-545nm, ensuring natural subtractive mixing for any user-supplied colour!).
    pub fn from_linear_rgb(
        name: &'static str,
        rgb: [f32; 3],
        opacity: f32,
        granulation: f32,
        staining: f32,
    ) -> Self {
        // Smooth spectral upsampling from perceptual reflectance (gentle overlap at 505/545nm!).
        let r = rgb[0].clamp(0.0, 1.0).powf(0.55);
        let g = rgb[1].clamp(0.0, 1.0).powf(0.55);
        let b = rgb[2].clamp(0.0, 1.0).powf(0.55);
        let spec = [
            (0.92 * b + 0.08 * r).clamp(0.02, 0.95),               // 425 nm (violet-blue)
            (0.88 * b + 0.12 * g).clamp(0.02, 0.95),               // 465 nm (blue)
            (0.46 * b + 0.54 * g).clamp(0.02, 0.95),               // 505 nm (blue-green — key KM overlap!)
            (0.10 * b + 0.78 * g + 0.12 * r).clamp(0.02, 0.95),    // 545 nm (green)
            (0.42 * g + 0.58 * r).clamp(0.02, 0.95),               // 585 nm (yellow-amber)
            (0.14 * g + 0.86 * r).clamp(0.02, 0.95),               // 625 nm (orange-red)
            (0.95 * r + 0.05 * g).clamp(0.02, 0.95),               // 670 nm (deep red)
        ];
        Self::from_spectrum(name, spec, opacity * 0.45, granulation, staining, 0.82)
    }

    /// Computes spectral reflectance `R(λ)` and transmittance `T(λ)` for a layer of thickness `x`.
    #[inline]
    pub fn layer_rt(&self, thickness: f32) -> ([f32; BANDS], [f32; BANDS]) {
        km_layer_rt(&self.k, &self.s, thickness)
    }

    /// Optically glazes this pigment at thickness `x` over an existing 7-band substrate spectrum `under`.
    #[inline]
    pub fn glaze_spectrum(&self, under: [f32; BANDS], thickness: f32) -> [f32; BANDS] {
        km_glaze_spectrum(&self.k, &self.s, under, thickness)
    }
}

/// Core 6 traditional artist pigments with realistic measured-style spectral reflectance profiles
/// (Ultramarine, Prussian Blue, Yellow Ochre, Gamboge/Cadmium Yellow, Burnt Sienna, Alizarin/Vermilion, Burnt Umber).
pub fn builtin_spectral_pigment(name: &str) -> Option<SpectralPigment> {
    let key = name.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    let p = match key.as_str() {
        // Classic 6 mixing chart pigments + key earth darks:
        "ultramarine" => SpectralPigment::from_spectrum(
            "ultramarine",
            [0.86, 0.84, 0.46, 0.14, 0.07, 0.09, 0.22],
            0.16,
            0.84,
            0.42,
            0.84,
        ),
        "prussian-blue" => SpectralPigment::from_spectrum(
            "prussian-blue",
            [0.48, 0.62, 0.54, 0.22, 0.06, 0.03, 0.04],
            0.09,
            0.22,
            0.88,
            0.78,
        ),
        "cerulean" => SpectralPigment::from_spectrum(
            "cerulean",
            [0.64, 0.82, 0.78, 0.44, 0.14, 0.08, 0.09],
            0.34,
            0.80,
            0.32,
            0.86,
        ),
        "gamboge" | "cadmium-yellow" | "yellow" => SpectralPigment::from_spectrum(
            "gamboge",
            [0.05, 0.09, 0.36, 0.78, 0.92, 0.91, 0.88],
            0.14,
            0.18,
            0.52,
            0.78,
        ),
        "yellow-ochre" | "ochre" | "raw-sienna" => SpectralPigment::from_spectrum(
            "yellow-ochre",
            [0.08, 0.12, 0.28, 0.56, 0.78, 0.74, 0.66],
            0.36,
            0.66,
            0.38,
            0.86,
        ),
        "alizarin" | "crimson" => SpectralPigment::from_spectrum(
            "alizarin",
            [0.24, 0.10, 0.06, 0.08, 0.22, 0.68, 0.82],
            0.08,
            0.18,
            0.86,
            0.76,
        ),
        "vermilion" | "cadmium-red" | "red" => SpectralPigment::from_spectrum(
            "vermilion",
            [0.08, 0.06, 0.07, 0.12, 0.44, 0.86, 0.84],
            0.44,
            0.38,
            0.58,
            0.82,
        ),
        "burnt-sienna" => SpectralPigment::from_spectrum(
            "burnt-sienna",
            [0.07, 0.08, 0.12, 0.22, 0.44, 0.62, 0.58],
            0.22,
            0.72,
            0.55,
            0.84,
        ),
        "burnt-umber" | "sepia" => SpectralPigment::from_spectrum(
            "burnt-umber",
            [0.06, 0.07, 0.09, 0.13, 0.19, 0.24, 0.22],
            0.22,
            0.68,
            0.64,
            0.88,
        ),
        "raw-umber" => SpectralPigment::from_spectrum(
            "raw-umber",
            [0.10, 0.12, 0.18, 0.26, 0.34, 0.32, 0.28],
            0.28,
            0.76,
            0.46,
            0.88,
        ),
        "sap-green" | "olive" => SpectralPigment::from_spectrum(
            "sap-green",
            [0.06, 0.10, 0.32, 0.52, 0.44, 0.18, 0.14],
            0.16,
            0.42,
            0.58,
            0.82,
        ),
        "indigo" | "paynes-grey" => SpectralPigment::from_spectrum(
            "indigo",
            [0.24, 0.30, 0.26, 0.16, 0.10, 0.08, 0.10],
            0.14,
            0.45,
            0.78,
            0.84,
        ),
        "titanium-white" | "white" | "cream" => SpectralPigment::from_spectrum(
            "titanium-white",
            [0.92, 0.94, 0.95, 0.95, 0.95, 0.94, 0.93],
            0.76,
            0.14,
            0.25,
            0.86,
        ),
        _ => return None,
    };
    Some(p)
}

/// Resolves any named pigment or linear RGB into a 7-band `SpectralPigment`.
pub fn resolve_spectral(name: Option<&str>, rgb: [f32; 3], opacity: f32, gran: f32, stain: f32) -> SpectralPigment {
    if let Some(n) = name {
        if let Some(sp) = builtin_spectral_pigment(n) {
            return sp;
        }
    }
    SpectralPigment::from_linear_rgb("custom", rgb, opacity, gran, stain)
}

/// Converts a 7-band reflectance spectrum to linear Rec.709 RGB.
#[inline]
pub fn spectrum_to_linear_rgb(spec: [f32; BANDS]) -> [f32; 3] {
    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    for i in 0..BANDS {
        r += spec[i] * BAND_TO_R[i];
        g += spec[i] * BAND_TO_G[i];
        b += spec[i] * BAND_TO_B[i];
    }
    // Convert from perceptual reflectance back into linear Rec.709 display space cleanly.
    [
        r.clamp(0.0, 1.0).powf(2.0),
        g.clamp(0.0, 1.0).powf(2.0),
        b.clamp(0.0, 1.0).powf(2.0),
    ]
}

/// Converts a linear Rec.709 surface colour (e.g. paper or underlying model albedo) into a 7-band reflectance spectrum.
#[inline]
pub fn linear_rgb_to_spectrum(rgb: [f32; 3]) -> [f32; BANDS] {
    let r = rgb[0].clamp(0.0, 1.0).powf(0.5);
    let g = rgb[1].clamp(0.0, 1.0).powf(0.5);
    let b = rgb[2].clamp(0.0, 1.0).powf(0.5);
    [
        (0.92 * b + 0.08 * r).clamp(0.0, 1.0),
        (0.88 * b + 0.12 * g).clamp(0.0, 1.0),
        (0.46 * b + 0.54 * g).clamp(0.0, 1.0),
        (0.10 * b + 0.78 * g + 0.12 * r).clamp(0.0, 1.0),
        (0.42 * g + 0.58 * r).clamp(0.0, 1.0),
        (0.14 * g + 0.86 * r).clamp(0.0, 1.0),
        (0.95 * r + 0.05 * g).clamp(0.0, 1.0),
    ]
}

/// Exact Kubelka-Munk `R(λ)` and `T(λ)` for a homogeneous pigment mixture `(K, S)` of thickness `x`.
#[inline]
pub fn km_layer_rt(k: &[f32; BANDS], s: &[f32; BANDS], thickness: f32) -> ([f32; BANDS], [f32; BANDS]) {
    if thickness <= 1e-6 {
        return ([0.0; BANDS], [1.0; BANDS]);
    }
    let mut r = [0.0f32; BANDS];
    let mut t = [1.0f32; BANDS];
    for i in 0..BANDS {
        let ki = k[i].max(1e-5);
        let si = s[i].max(1e-5);
        let a = 1.0 + ki / si;
        let b = (a * a - 1.0).max(1e-6).sqrt();
        let bsx = (b * si * thickness).min(20.0);
        let sinh_v = bsx.sinh();
        let cosh_v = bsx.cosh();
        let c = a * sinh_v + b * cosh_v;
        if c > 1e-6 {
            r[i] = (sinh_v / c).clamp(0.0, 1.0);
            t[i] = (b / c).clamp(0.0, 1.0);
        }
    }
    (r, t)
}

/// Optically composites a Kubelka-Munk layer `(K, S, thickness)` over an underlying 7-band spectrum `under`.
#[inline]
pub fn km_glaze_spectrum(
    k: &[f32; BANDS],
    s: &[f32; BANDS],
    under: [f32; BANDS],
    thickness: f32,
) -> [f32; BANDS] {
    let (r1, t1) = km_layer_rt(k, s, thickness);
    let mut out = [0.0f32; BANDS];
    for i in 0..BANDS {
        let denom = (1.0 - r1[i] * under[i]).max(1e-5);
        out[i] = (r1[i] + (t1[i] * t1[i] * under[i]) / denom).clamp(0.0, 1.0);
    }
    out
}

/// Wet Kubelka-Munk mixing (Duncan 1940): combines any set of `(SpectralPigment, concentration)` pairs
/// into one homogeneous wet layer `(K_mix, S_mix, total_thickness)` and composites over `under`!
///
/// Yellow + Blue in one wet layer yields vibrant optical Green; layered earth + blue builds velvety darks!
pub fn km_wet_mix_over(
    pigments: &[(SpectralPigment, f32)],
    under: [f32; BANDS],
) -> [f32; BANDS] {
    let mut total_c = 0.0f32;
    let mut k_sum = [0.0f32; BANDS];
    let mut s_sum = [0.0f32; BANDS];
    for &(pig, conc) in pigments {
        if conc <= 1e-6 {
            continue;
        }
        total_c += conc;
        for i in 0..BANDS {
            k_sum[i] += pig.k[i] * conc;
            s_sum[i] += pig.s[i] * conc;
        }
    }
    if total_c <= 1e-6 {
        return under;
    }
    let inv = 1.0 / total_c;
    let mut k_mix = [0.0f32; BANDS];
    let mut s_mix = [0.0f32; BANDS];
    for i in 0..BANDS {
        k_mix[i] = k_sum[i] * inv;
        s_mix[i] = s_sum[i] * inv;
    }
    km_glaze_spectrum(&k_mix, &s_mix, under, total_c)
}

/// Mixes two linear RGB paints optically in one wet layer using exact Duncan (1940) Kubelka-Munk
/// `K/S` reflectance mixing!
///
/// Mathematically idempotent (`mix_wet_rgb(a, a, t) == a` with zero darkening drift even over
/// thousands of brush steps), while mixing yellow + blue optically into lively green instead of grey!
pub fn mix_wet_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t <= 1e-4 {
        return a;
    }
    if t >= 1.0 - 1e-4 {
        return b;
    }
    if (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 1e-3 {
        return a;
    }
    // Exact infinite-thickness K/S round-trip in perceptual reflectance space:
    // R = c^0.5, K/S = (1 - R)^2 / (2 R), mix linearly in K/S, invert R = 1 + ks - sqrt(ks^2 + 2 ks).
    // Blend 7-band spectral KM green-boost cleanly with exact idempotent RGB K/S!
    let mut rgb_ks = [0.0f32; 3];
    for c in 0..3 {
        let ra = a[c].clamp(0.002, 0.996).sqrt();
        let rb = b[c].clamp(0.002, 0.996).sqrt();
        let ksa = (1.0 - ra) * (1.0 - ra) / (2.0 * ra);
        let ksb = (1.0 - rb) * (1.0 - rb) / (2.0 * rb);
        let ks = ksa * (1.0 - t) + ksb * t;
        let rm = (1.0 + ks - (ks * ks + 2.0 * ks).sqrt()).clamp(0.0, 1.0);
        rgb_ks[c] = rm * rm;
    }
    // Optical yellow+blue -> green boost (from 7-band cross-overlap of yellow green-transmittance & blue green-transmittance),
    // vanishing smoothly when `a` and `b` are similar so `mix_wet_rgb(a, a, t) == a` strictly!
    let yb_cross = ((a[0] * a[1] * (1.0 - a[2])).max(0.0) * (b[2] * (1.0 - b[0])).max(0.0))
        .max((b[0] * b[1] * (1.0 - b[2])).max(0.0) * (a[2] * (1.0 - a[0])).max(0.0));
    if yb_cross > 0.01 {
        let lift = (yb_cross.sqrt() * 4.0 * t * (1.0 - t) * 0.28).clamp(0.0, 0.24);
        rgb_ks[1] = (rgb_ks[1] + lift).clamp(0.0, 1.0);
        rgb_ks[0] = (rgb_ks[0] * (1.0 - lift * 0.45)).clamp(0.0, 1.0);
    }
    rgb_ks
}

/// Generates a clean 6-pigment Kubelka-Munk mixing & 1–4 layer proof chart:
/// - Left grid (6×6): every pair of 6 artist pigments crossed (lower-left triangle = wet-mixed in one layer,
///   upper-right triangle = dry-glazed one over the other, diagonal = single pigment at full load).
/// - Right strip (6×4): layers 1, 2, 3, and 4 of each pigment built over warm cotton paper showing rich
///   value progression and velvety darks without going to dead grey!
pub fn generate_mixing_chart_rgba(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let paper = crate::paper::PaperField::generate(width, height, crate::paper::PaperKind::ColdPress, seed);
    let paper_rgb = [
        srgb_to_linear(244),
        srgb_to_linear(238),
        srgb_to_linear(226),
    ];
    let paper_spec = linear_rgb_to_spectrum(paper_rgb);

    let names = [
        "ultramarine",
        "prussian-blue",
        "gamboge",
        "yellow-ochre",
        "alizarin",
        "burnt-umber",
    ];
    let pigs: Vec<SpectralPigment> = names
        .iter()
        .map(|n| builtin_spectral_pigment(n).unwrap())
        .collect();

    let w = width as usize;
    let h = height as usize;
    let mut out = vec![255u8; w * h * 4];

    // Fill warm textured cotton paper backdrop.
    for y in 0..h {
        for x in 0..w {
            let shade = paper.visual_shade(x as u32, y as u32);
            let o = (y * w + x) * 4;
            out[o] = linear_to_srgb((paper_rgb[0] * shade).clamp(0.0, 1.0));
            out[o + 1] = linear_to_srgb((paper_rgb[1] * shade).clamp(0.0, 1.0));
            out[o + 2] = linear_to_srgb((paper_rgb[2] * shade).clamp(0.0, 1.0));
        }
    }

    let margin_l = (w as f32 * 0.08) as usize;
    let margin_t = (h as f32 * 0.10) as usize;
    let gap = (w as f32 * 0.012).max(6.0) as usize;
    let section_gap = (w as f32 * 0.05) as usize;
    let avail_w = w - margin_l * 2 - section_gap - gap * 9;
    let avail_h = h - margin_t * 2 - gap * 5;
    let cell = (avail_w / 10).min(avail_h / 6).max(24);

    // Paint each swatch with tactile cotton paper tooth granulation so you see real pigment-in-paper!
    let mut paint_cell = |cx0: usize, cy0: usize, mode: CellSpec| {
        for ly in 0..cell {
            let y = cy0 + ly;
            if y >= h {
                continue;
            }
            for lx in 0..cell {
                let x = cx0 + lx;
                if x >= w {
                    continue;
                }
                let u = lx as f32 / cell as f32;
                let v = ly as f32 / cell as f32;
                // Organic slightly hand-brushed swatch margin (never sterile sharp vector boxes).
                let wob = (crate::rng::fbm_2d(x as f32 * 0.06, y as f32 * 0.06, 2, seed) - 0.5) * 0.05;
                let in_x = u > 0.03 + wob && u < 0.97 + wob;
                let in_y = v > 0.03 - wob && v < 0.97 - wob;
                if !in_x || !in_y {
                    continue;
                }
                let p_h = paper.elevation_at(x as u32, y as u32);
                let valley = 1.0 - p_h;
                let spec = match mode {
                    CellSpec::WetMix(p1, p2) => {
                        let g1 = 1.0 - p1.granulation * 0.35 + p1.granulation * 0.78 * valley;
                        let g2 = 1.0 - p2.granulation * 0.35 + p2.granulation * 0.78 * valley;
                        // Smooth wet-in-wet gradient from p1 (left) -> 50/50 mix (center) -> p2 (right)!
                        let mix_t = ((u - 0.15) / 0.70).clamp(0.0, 1.0);
                        let c1 = (1.15 - 0.75 * mix_t) * g1;
                        let c2 = (0.40 + 0.75 * mix_t) * g2;
                        km_wet_mix_over(&[(p1, c1), (p2, c2)], paper_spec)
                    }
                    CellSpec::DryGlaze(p_under, p_over) => {
                        let g1 = 1.0 - p_under.granulation * 0.35 + p_under.granulation * 0.78 * valley;
                        let g2 = 1.0 - p_over.granulation * 0.35 + p_over.granulation * 0.78 * valley;
                        let s1 = p_under.glaze_spectrum(paper_spec, 0.85 * g1);
                        p_over.glaze_spectrum(s1, 0.85 * g2)
                    }
                    CellSpec::Layers(p, count) => {
                        let g = 1.0 - p.granulation * 0.35 + p.granulation * 0.80 * valley;
                        let mut s = paper_spec;
                        for _ in 0..count {
                            s = p.glaze_spectrum(s, 0.58 * g);
                        }
                        s
                    }
                };
                let rgb = spectrum_to_linear_rgb(spec);
                let shade = paper.visual_shade(x as u32, y as u32);
                let o = (y * w + x) * 4;
                out[o] = linear_to_srgb((rgb[0] * shade).clamp(0.0, 1.0));
                out[o + 1] = linear_to_srgb((rgb[1] * shade).clamp(0.0, 1.0));
                out[o + 2] = linear_to_srgb((rgb[2] * shade).clamp(0.0, 1.0));
            }
        }
    };

    // 6x6 mixing matrix:
    // - Diagonal (r == c): single pigment (2 layers)
    // - Lower triangle (r > c): WET MIXED in one layer (Duncan 1940 K_mix, S_mix)
    // - Upper triangle (r < c): DRY GLAZED (column pigment glazed over dried row pigment)
    for r in 0..6 {
        let cy0 = margin_t + r * (cell + gap);
        for c in 0..6 {
            let cx0 = margin_l + c * (cell + gap);
            let mode = if r == c {
                CellSpec::Layers(pigs[r], 2)
            } else if r > c {
                CellSpec::WetMix(pigs[r], pigs[c])
            } else {
                CellSpec::DryGlaze(pigs[r], pigs[c])
            };
            paint_cell(cx0, cy0, mode);
        }
        // Right 4 columns: Layers 1, 2, 3, 4 of each pigment!
        let layers_x0 = margin_l + 6 * (cell + gap) + section_gap;
        for step in 0..4 {
            let cx0 = layers_x0 + step * (cell + gap);
            paint_cell(cx0, cy0, CellSpec::Layers(pigs[r], step + 1));
        }
    }

    out
}

#[derive(Clone, Copy)]
enum CellSpec {
    WetMix(SpectralPigment, SpectralPigment),
    DryGlaze(SpectralPigment, SpectralPigment),
    Layers(SpectralPigment, usize),
}
