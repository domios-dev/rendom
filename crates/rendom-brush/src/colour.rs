//! Colour parsing, artist pigment palette, linear/sRGB conversions, and Kubelka-Munk optical glaze math.

use rendom_core::{Error, Failure};

/// Named artist pigment or weathering colour.
#[derive(Debug, Clone, Copy)]
pub struct NamedColour {
    pub name: &'static str,
    pub hex: &'static str,
    pub srgb: [u8; 3],
    /// How strongly this pigment granulates in paper valleys (0 = smooth dye, 1 = heavy mineral).
    pub granulation: f32,
    /// How strongly this pigment stains paper fibres (0 = easily lifted, 1 = permanent stain).
    pub staining: f32,
    /// Relative pigment opacity (0 = transparent glaze, 1 = opaque body colour).
    pub opacity: f32,
}

/// Built-in palette of traditional artist pigments and natural weathering tones.
pub const PALETTE: &[NamedColour] = &[
    NamedColour { name: "ivory-black",      hex: "#191817", srgb: [25, 24, 23],    granulation: 0.35, staining: 0.70, opacity: 0.85 },
    NamedColour { name: "sumi",             hex: "#141416", srgb: [20, 20, 22],    granulation: 0.25, staining: 0.85, opacity: 0.90 },
    NamedColour { name: "black",            hex: "#161616", srgb: [22, 22, 22],    granulation: 0.20, staining: 0.80, opacity: 0.90 },
    NamedColour { name: "charcoal",         hex: "#2d2b29", srgb: [45, 43, 41],    granulation: 0.65, staining: 0.40, opacity: 0.80 },
    NamedColour { name: "paynes-grey",      hex: "#313d4a", srgb: [49, 61, 74],    granulation: 0.40, staining: 0.65, opacity: 0.45 },
    NamedColour { name: "slate",            hex: "#58626b", srgb: [88, 98, 107],   granulation: 0.55, staining: 0.50, opacity: 0.70 },
    NamedColour { name: "titanium-white",   hex: "#f6f3ec", srgb: [246, 243, 236], granulation: 0.15, staining: 0.30, opacity: 0.98 },
    NamedColour { name: "white",            hex: "#f5f2eb", srgb: [245, 242, 235], granulation: 0.15, staining: 0.30, opacity: 0.98 },
    NamedColour { name: "cream",            hex: "#ede3ce", srgb: [237, 227, 206], granulation: 0.20, staining: 0.30, opacity: 0.90 },
    NamedColour { name: "chalk",            hex: "#e7e1d3", srgb: [231, 225, 211], granulation: 0.50, staining: 0.25, opacity: 0.92 },
    NamedColour { name: "paper",            hex: "#f4eee2", srgb: [244, 238, 226], granulation: 0.10, staining: 0.20, opacity: 0.90 },
    NamedColour { name: "ultramarine",      hex: "#203b8c", srgb: [32, 59, 140],   granulation: 0.85, staining: 0.45, opacity: 0.30 },
    NamedColour { name: "cobalt-blue",      hex: "#2655a8", srgb: [38, 85, 168],   granulation: 0.70, staining: 0.35, opacity: 0.40 },
    NamedColour { name: "prussian-blue",    hex: "#123456", srgb: [18, 52, 86],    granulation: 0.25, staining: 0.85, opacity: 0.30 },
    NamedColour { name: "indigo",           hex: "#1e2a47", srgb: [30, 42, 71],    granulation: 0.40, staining: 0.75, opacity: 0.40 },
    NamedColour { name: "cerulean",         hex: "#2c7da8", srgb: [44, 125, 168],  granulation: 0.82, staining: 0.30, opacity: 0.55 },
    NamedColour { name: "sky",              hex: "#6ea4c9", srgb: [110, 164, 201], granulation: 0.45, staining: 0.35, opacity: 0.40 },
    NamedColour { name: "blue",             hex: "#275394", srgb: [39, 83, 148],   granulation: 0.60, staining: 0.50, opacity: 0.45 },
    NamedColour { name: "vermilion",        hex: "#c93824", srgb: [201, 56, 36],   granulation: 0.40, staining: 0.60, opacity: 0.80 },
    NamedColour { name: "cadmium-red",      hex: "#c42b23", srgb: [196, 43, 35],   granulation: 0.30, staining: 0.55, opacity: 0.88 },
    NamedColour { name: "alizarin",         hex: "#8e1b2d", srgb: [142, 27, 45],   granulation: 0.20, staining: 0.85, opacity: 0.25 },
    NamedColour { name: "crimson",          hex: "#9b1f32", srgb: [155, 31, 50],   granulation: 0.25, staining: 0.80, opacity: 0.35 },
    NamedColour { name: "red",              hex: "#b82e25", srgb: [184, 46, 37],   granulation: 0.30, staining: 0.65, opacity: 0.70 },
    NamedColour { name: "terracotta",       hex: "#ad5638", srgb: [173, 86, 56],   granulation: 0.70, staining: 0.50, opacity: 0.75 },
    NamedColour { name: "burnt-sienna",     hex: "#8d3c1e", srgb: [141, 60, 30],   granulation: 0.72, staining: 0.55, opacity: 0.40 },
    NamedColour { name: "burnt-umber",      hex: "#4a2e1d", srgb: [74, 46, 29],    granulation: 0.65, staining: 0.60, opacity: 0.55 },
    NamedColour { name: "raw-umber",        hex: "#6b5438", srgb: [107, 84, 56],   granulation: 0.78, staining: 0.45, opacity: 0.50 },
    NamedColour { name: "raw-sienna",       hex: "#b57d32", srgb: [181, 125, 50],  granulation: 0.55, staining: 0.40, opacity: 0.35 },
    NamedColour { name: "yellow-ochre",     hex: "#c69236", srgb: [198, 146, 54],  granulation: 0.65, staining: 0.35, opacity: 0.65 },
    NamedColour { name: "ochre",            hex: "#c28f34", srgb: [194, 143, 52],  granulation: 0.65, staining: 0.35, opacity: 0.65 },
    NamedColour { name: "gamboge",          hex: "#d99d21", srgb: [217, 157, 33],  granulation: 0.20, staining: 0.55, opacity: 0.25 },
    NamedColour { name: "cadmium-yellow",   hex: "#e3b825", srgb: [227, 184, 37],  granulation: 0.25, staining: 0.40, opacity: 0.85 },
    NamedColour { name: "yellow",           hex: "#dfb028", srgb: [223, 176, 40],  granulation: 0.25, staining: 0.45, opacity: 0.75 },
    NamedColour { name: "gold",             hex: "#d4a63a", srgb: [212, 166, 58],  granulation: 0.40, staining: 0.40, opacity: 0.75 },
    NamedColour { name: "warm-glow",        hex: "#f2c45a", srgb: [242, 196, 90],  granulation: 0.15, staining: 0.35, opacity: 0.35 },
    NamedColour { name: "orange",           hex: "#d46522", srgb: [212, 101, 34],  granulation: 0.35, staining: 0.50, opacity: 0.75 },
    NamedColour { name: "sap-green",        hex: "#4c6b2d", srgb: [76, 107, 45],   granulation: 0.35, staining: 0.60, opacity: 0.35 },
    NamedColour { name: "viridian",         hex: "#236b58", srgb: [35, 107, 88],   granulation: 0.78, staining: 0.40, opacity: 0.30 },
    NamedColour { name: "olive",            hex: "#5f6334", srgb: [95, 99, 52],    granulation: 0.60, staining: 0.50, opacity: 0.55 },
    NamedColour { name: "pine",             hex: "#284430", srgb: [40, 68, 48],    granulation: 0.50, staining: 0.65, opacity: 0.55 },
    NamedColour { name: "green",            hex: "#3d6a38", srgb: [61, 106, 56],   granulation: 0.45, staining: 0.55, opacity: 0.55 },
    NamedColour { name: "moss",             hex: "#4d6131", srgb: [77, 97, 49],    granulation: 0.75, staining: 0.50, opacity: 0.78 },
    NamedColour { name: "lichen",           hex: "#8b966a", srgb: [139, 150, 106], granulation: 0.70, staining: 0.35, opacity: 0.80 },
    NamedColour { name: "rust",             hex: "#8e4020", srgb: [142, 64, 32],   granulation: 0.80, staining: 0.70, opacity: 0.85 },
    NamedColour { name: "mud",              hex: "#4f3d2b", srgb: [79, 61, 43],    granulation: 0.75, staining: 0.60, opacity: 0.90 },
    NamedColour { name: "dust",             hex: "#a89d8a", srgb: [168, 157, 138], granulation: 0.60, staining: 0.30, opacity: 0.65 },
    NamedColour { name: "sand",             hex: "#c9b694", srgb: [201, 182, 148], granulation: 0.65, staining: 0.30, opacity: 0.75 },
    NamedColour { name: "sepia",            hex: "#3e2d21", srgb: [62, 45, 33],    granulation: 0.55, staining: 0.70, opacity: 0.50 },
    NamedColour { name: "stain",            hex: "#4b3824", srgb: [75, 56, 36],    granulation: 0.40, staining: 0.85, opacity: 0.35 },
    NamedColour { name: "grime",            hex: "#37332b", srgb: [55, 51, 43],    granulation: 0.65, staining: 0.75, opacity: 0.55 },
    NamedColour { name: "rain",             hex: "#2d3133", srgb: [45, 49, 51],    granulation: 0.35, staining: 0.60, opacity: 0.25 },
    NamedColour { name: "worn-wood",        hex: "#baa07d", srgb: [186, 160, 125], granulation: 0.45, staining: 0.35, opacity: 0.80 },
    NamedColour { name: "sunbleached",      hex: "#d5ccb8", srgb: [213, 204, 184], granulation: 0.40, staining: 0.25, opacity: 0.55 },
    NamedColour { name: "violet",           hex: "#58356e", srgb: [88, 53, 110],   granulation: 0.65, staining: 0.60, opacity: 0.40 },
    NamedColour { name: "rose",             hex: "#c45a6d", srgb: [196, 90, 109],  granulation: 0.25, staining: 0.50, opacity: 0.40 },
];

/// Converts an sRGB `[0..255]` byte into linear Rec.709 `[0..1]`.
#[inline]
pub fn srgb_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts linear Rec.709 `[0..1]` into an sRGB `[0..255]` byte.
#[inline]
pub fn linear_to_srgb(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Converts sRGB triple to linear RGB.
#[inline]
pub fn srgb3_to_linear(rgb: [u8; 3]) -> [f32; 3] {
    [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ]
}

/// Converts linear RGB triple to sRGB bytes.
#[inline]
pub fn linear3_to_srgb(rgb: [f32; 3]) -> [u8; 3] {
    [
        linear_to_srgb(rgb[0]),
        linear_to_srgb(rgb[1]),
        linear_to_srgb(rgb[2]),
    ]
}

/// Looks up a named pigment in the palette (case-insensitive, `_` and spaces normalized to `-`).
pub fn lookup_named(name: &str) -> Option<&'static NamedColour> {
    let key = name.trim().to_ascii_lowercase().replace(['_', ' '], "-");
    PALETTE.iter().find(|c| c.name == key)
}

/// Parses a named colour, `#RRGGBB`, `#RGB`, or `rgb(r,g,b)` into linear Rec.709 RGB.
pub fn parse_colour(text: &str) -> Result<[f32; 3], Error> {
    let s = text.trim();
    if let Some(named) = lookup_named(s) {
        return Ok(srgb3_to_linear(named.srgb));
    }
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok();
            let g = u8::from_str_radix(&hex[2..4], 16).ok();
            let b = u8::from_str_radix(&hex[4..6], 16).ok();
            if let (Some(r), Some(g), Some(b)) = (r, g, b) {
                return Ok(srgb3_to_linear([r, g, b]));
            }
        } else if hex.len() == 3 {
            let r = u8::from_str_radix(&hex[0..1], 16).ok().map(|v| v * 17);
            let g = u8::from_str_radix(&hex[1..2], 16).ok().map(|v| v * 17);
            let b = u8::from_str_radix(&hex[2..3], 16).ok().map(|v| v * 17);
            if let (Some(r), Some(g), Some(b)) = (r, g, b) {
                return Ok(srgb3_to_linear([r, g, b]));
            }
        }
    }
    if let Some(inner) = s
        .strip_prefix("rgb(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 3 {
            if let (Ok(r), Ok(g), Ok(b)) = (
                parts[0].parse::<u8>(),
                parts[1].parse::<u8>(),
                parts[2].parse::<u8>(),
            ) {
                return Ok(srgb3_to_linear([r, g, b]));
            }
        }
    }
    Err(Error::new(
        Failure::Usage,
        "brush.unknown_colour",
        format!("unknown colour '{text}'"),
        "use a palette name (rendom paint list --kind colours) or #RRGGBB",
    ))
}

/// Shifts linear RGB slightly in value and warm/cool tint for organic stamp & bristle variation.
pub fn jitter_colour(rgb: [f32; 3], value_shift: f32, warmth_shift: f32, green_shift: f32) -> [f32; 3] {
    let scale = (1.0 + value_shift).clamp(0.4, 1.8);
    let r = (rgb[0] * scale * (1.0 + warmth_shift)).clamp(0.0, 1.0);
    let g = (rgb[1] * scale * (1.0 + green_shift)).clamp(0.0, 1.0);
    let b = (rgb[2] * scale * (1.0 - warmth_shift * 0.85)).clamp(0.0, 1.0);
    [r, g, b]
}

/// Kubelka-Munk optical pigment properties (Curtis et al., SIGGRAPH 1997, Section 5).
///
/// Models a thin translucent pigment layer with absorption `K` and scattering `S`
/// so glazes over white paper or over previous dried washes transmit and scatter
/// light physically rather than looking like flat alpha blending.
#[derive(Debug, Clone, Copy)]
pub struct PigmentOptical {
    pub k: [f32; 3],
    pub s: [f32; 3],
    pub granulation: f32,
    pub staining: f32,
}

impl PigmentOptical {
    /// Derives exact Kubelka-Munk `(K, S)` from desired linear colour `r_white` and pigment opacity
    /// (Curtis et al., SIGGRAPH 1997, Section 5).
    pub fn from_linear(r_white: [f32; 3], opacity: f32, granulation: f32, staining: f32) -> Self {
        let mut k = [0.0; 3];
        let mut s = [0.0; 3];
        let max_c = r_white[0].max(r_white[1]).max(r_white[2]).max(1e-4);
        let scatter_ratio = (opacity * 0.36).clamp(0.03, 0.52);
        for i in 0..3 {
            // Optical single-wash reflectance on white paper: keep dominant wavelength luminous.
            let srgb_like = r_white[i].clamp(0.0, 1.0).powf(1.0 / 2.2);
            let chroma = (r_white[i] / max_c).powf(0.45);
            let rw = (srgb_like * (0.42 + 0.58 * chroma)).clamp(0.04, 0.93);
            let rb = (rw * scatter_ratio).clamp(0.008, rw * 0.72);
            // Exact Kubelka-Munk inversion:
            //   a = 0.5 * (rw + (rb - rw + 1) / rb)
            //   b = sqrt(a^2 - 1)
            //   coth(b * S) = (1 / rb - a) / b   (strictly > 1 whenever 0 < rb < rw < 1)
            let a = 0.5 * (rw + (rb - rw + 1.0) / rb);
            let b = (a * a - 1.0).max(1e-6).sqrt();
            let u = ((1.0 / rb - a) / b).clamp(1.0005, 1e5);
            let b_sx = 0.5 * ((u + 1.0) / (u - 1.0)).ln();
            let sx = (b_sx / b).clamp(0.004, 5.0);
            let kx = (sx * (a - 1.0)).clamp(0.004, 10.0);
            k[i] = kx;
            s[i] = sx;
        }
        Self {
            k,
            s,
            granulation: granulation.clamp(0.0, 1.0),
            staining: staining.clamp(0.0, 1.0),
        }
    }

    /// Computes reflectance `R` and transmittance `T` of a layer of thickness `x >= 0`.
    #[inline]
    pub fn layer_rt(&self, thickness: f32) -> ([f32; 3], [f32; 3]) {
        if thickness <= 1e-6 {
            return ([0.0; 3], [1.0; 3]);
        }
        let mut r = [0.0; 3];
        let mut t = [1.0; 3];
        for i in 0..3 {
            let k = self.k[i];
            let s = self.s[i].max(1e-5);
            let a = 1.0 + k / s;
            let b = (a * a - 1.0).max(1e-6).sqrt();
            let bsx = (b * s * thickness).min(20.0);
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

    /// Optically composites a pigment glaze of thickness `x` over an existing underlying reflectance `under`.
    #[inline]
    pub fn glaze_over(&self, under: [f32; 3], thickness: f32) -> [f32; 3] {
        let (r1, t1) = self.layer_rt(thickness);
        let mut out = [0.0; 3];
        for i in 0..3 {
            let denom = (1.0 - r1[i] * under[i]).max(1e-5);
            out[i] = (r1[i] + (t1[i] * t1[i] * under[i]) / denom).clamp(0.0, 1.0);
        }
        out
    }
}
