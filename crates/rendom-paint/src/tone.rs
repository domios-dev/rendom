//! Exact Rust mirror of `post.slang`'s tone curve, its monotone inverse,
//! scene Post extraction, clean-still preparation, and residual-preserving de-lighting.

use rendom_scene::{FrameState, Scene};
use rendom_shading::{Look as ShadingLook, ParamSet, Post, Value as ParamValue};
use serde::{Deserialize, Serialize};

/// Exact sRGB -> linear decode matching `post.slang` / IEC 61966-2-1.
#[inline]
pub fn srgb_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact linear -> sRGB encode matching `post.slang`'s `encode()`.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Exact Rust port of `smoothstep(edge0, edge1, x)` from Slang.
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact Rust mirror of `tone_curve(float3 colour, Post p)` in `rendom/shading/post.slang`.
pub fn tone_curve(colour: [f32; 3], p: &Post) -> [f32; 3] {
    let gain = p.exposure.exp2();
    let mut x = colour.map(|c| c.max(0.0) * gain);
    let grey = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2];
    for c in &mut x {
        *c = (grey + (*c - grey) * p.saturation).max(0.0);
    }
    tone_curve_post_sat(x, p)
}

/// Core tone curve after exposure and saturation (takes `x >= 0`).
fn tone_curve_post_sat(x: [f32; 3], p: &Post) -> [f32; 3] {
    let k = p.middle_in.powf(p.contrast) * (1.0 / p.middle_out - 1.0 / p.white);
    let each = x.map(|v| {
        let t = v.powf(p.contrast);
        t / (t / p.white + k)
    });
    let most = x[0].max(x[1]).max(x[2]);
    let tm = most.powf(p.contrast);
    let y = tm / (tm / p.white + k);
    let hue = if most > 0.0 {
        x.map(|v| v * (y / most))
    } else {
        [0.0; 3]
    };
    let c = [
        0.5 * (hue[0] + each[0]),
        0.5 * (hue[1] + each[1]),
        0.5 * (hue[2] + each[2]),
    ];
    let fade = 0.75 * p.fade_colour * smoothstep(0.35, 1.0, y / p.white);
    [
        c[0] + (y - c[0]) * fade,
        c[1] + (y - c[1]) * fade,
        c[2] + (y - c[2]) * fade,
    ]
}

/// Scalar curve `y(v) = v^c / (v^c / white + k)` inverse for `y in [0, white)`.
#[inline]
fn invert_scalar_curve(y: f32, p: &Post, k: f32) -> f32 {
    let y = y.max(0.0);
    if y <= 0.0 {
        return 0.0;
    }
    let y_cap = y.min(p.white * 0.9995);
    let denom = (1.0 - y_cap / p.white).max(1e-6);
    let t = (k * y_cap) / denom;
    t.powf(1.0 / p.contrast)
}

/// Exact inverse of `tone_curve(colour, p)` for display-linear `y` in `[0, white)`.
///
/// Exploits the fact that `max(tone_curve_post_sat(x)) == scalar_curve(max(x))` identically!
/// That recovers `most = max(x)` in closed form, and each remaining channel solves a strictly
/// monotone 1D equation via 28 iterations of bisection (< 1e-7 accuracy), followed by exact
/// inverse saturation and inverse exposure.
pub fn invert_tone_curve(display_linear: [f32; 3], p: &Post) -> [f32; 3] {
    let k = p.middle_in.powf(p.contrast) * (1.0 / p.middle_out - 1.0 / p.white);
    let out = display_linear.map(|v| v.clamp(0.0, p.white * 0.9995));
    let y_max = out[0].max(out[1]).max(out[2]);
    if y_max <= 1e-9 {
        return [0.0; 3];
    }
    // Because max(each) == y and max(hue) == y and lerp(y, y, fade) == y,
    // the maximum output channel ALWAYS equals scalar_curve(most)!
    let most = invert_scalar_curve(y_max, p, k);
    let fade = 0.75 * p.fade_colour * smoothstep(0.35, 1.0, y_max / p.white);
    let inv_one_minus_fade = 1.0 / (1.0 - fade).max(1e-4);

    // Undo highlight pale fade to recover c_i = 0.5 * (x_i * (y_max / most) + scalar(x_i)).
    let mut x = [0.0f32; 3];
    let ratio = y_max / most.max(1e-12);
    for i in 0..3 {
        let c_target = ((out[i] - y_max * fade) * inv_one_minus_fade).clamp(0.0, y_max);
        // f(v) = 0.5 * (v * ratio + v^c / (v^c / white + k)) is strictly increasing on [0, most].
        let mut lo = 0.0f32;
        let mut hi = most;
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            let tm = mid.powf(p.contrast);
            let each = tm / (tm / p.white + k);
            let val = 0.5 * (mid * ratio + each);
            if val < c_target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        x[i] = 0.5 * (lo + hi);
    }

    // Undo saturation: x_sat = grey + (x_raw - grey) * sat.
    // Note: dot(luma, x_sat) == grey because luma weights sum to 1!
    let grey = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2];
    if p.saturation > 1e-4 {
        let inv_sat = 1.0 / p.saturation;
        for c in &mut x {
            *c = (grey + (*c - grey) * inv_sat).max(0.0);
        }
    }

    // Undo exposure.
    let inv_gain = (-p.exposure).exp2();
    x.map(|v| (v * inv_gain).max(0.0))
}

/// Extracts the exact `Post` parameters used by the engine at `state` for `scene`.
pub fn post_from_scene(scene: &Scene, state: &FrameState) -> Post {
    let mut look = ShadingLook::defaults();
    for (name, def) in &scene.looks {
        if def.kind.as_str() != "picture.finish" {
            continue;
        }
        for (field, values) in &def.values {
            if let Some(&v) = values.first() {
                let _ = look.set(&format!("post.{field}"), ParamValue::Number(v));
            }
        }
        let prefix = format!("{name}.");
        for (track_name, &v) in &state.values {
            if let Some(field) = track_name.as_str().strip_prefix(&prefix) {
                let _ = look.set(&format!("post.{field}"), ParamValue::Number(v));
            }
        }
    }
    look.post
}

/// Serializable snapshot of `Post` parameters for `paint.json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostSnapshot {
    pub exposure: f32,
    pub contrast: f32,
    pub middle_in: f32,
    pub middle_out: f32,
    pub white: f32,
    pub saturation: f32,
    pub fade_colour: f32,
    pub bloom: f32,
    pub grain: f32,
}

impl From<Post> for PostSnapshot {
    fn from(p: Post) -> Self {
        Self {
            exposure: p.exposure,
            contrast: p.contrast,
            middle_in: p.middle_in,
            middle_out: p.middle_out,
            white: p.white,
            saturation: p.saturation,
            fade_colour: p.fade_colour,
            bloom: p.bloom,
            grain: p.grain,
        }
    }
}

impl PostSnapshot {
    pub fn to_post(self) -> Post {
        let mut p = ShadingLook::defaults().post;
        p.exposure = self.exposure;
        p.contrast = self.contrast;
        p.middle_in = self.middle_in;
        p.middle_out = self.middle_out;
        p.white = self.white;
        p.saturation = self.saturation;
        p.fade_colour = self.fade_colour;
        p.bloom = self.bloom;
        p.grain = self.grain;
        p
    }
}

/// Records what film-post effects were stripped to produce the clean painting still.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrippedPost {
    pub grain: f32,
    pub bloom: f32,
    pub max_aperture: f32,
    pub max_shutter: f32,
    pub had_fog: bool,
}

/// Clones `scene` with `grain = 0`, `bloom = 0`, `aperture = 0`, `shutter = 0` so `shot paint start`
/// produces a crisp, deterministic still (`clean.png`) while keeping exact lighting, shadows, fog,
/// and tone curve.
pub fn clean_scene_for_paint(scene: &Scene) -> (Scene, StrippedPost) {
    let mut clean = scene.clone();
    let defaults = ShadingLook::defaults().post;
    let mut grain = defaults.grain;
    let mut bloom = defaults.bloom;
    let mut found_finish = false;
    let mut finish_names = Vec::new();
    for (name, look) in &mut clean.looks {
        if look.kind.as_str() == "picture.finish" {
            found_finish = true;
            finish_names.push(name.as_str().to_owned());
            if let Some(v) = look.values.get(&rendom_core::Name::new("grain").unwrap()) {
                grain = v.first().copied().unwrap_or(grain);
            }
            if let Some(v) = look.values.get(&rendom_core::Name::new("bloom").unwrap()) {
                bloom = v.first().copied().unwrap_or(bloom);
            }
            look.values.insert(rendom_core::Name::new("grain").unwrap(), vec![0.0]);
            look.values.insert(rendom_core::Name::new("bloom").unwrap(), vec![0.0]);
        }
    }
    if !found_finish {
        let mut finish = rendom_scene::Look::plain("picture.finish");
        finish.values.insert(rendom_core::Name::new("grain").unwrap(), vec![0.0]);
        finish.values.insert(rendom_core::Name::new("bloom").unwrap(), vec![0.0]);
        let name = rendom_core::Name::new("paint_clean_finish").unwrap();
        clean.looks.insert(name, finish);
    } else {
        for fname in &finish_names {
            for field in ["grain", "bloom"] {
                if let Ok(key) = rendom_core::Name::new(&format!("{fname}.{field}")) {
                    clean.tracks.remove(&key);
                }
            }
        }
    }
    let mut max_aperture = 0.0f32;
    let mut max_shutter = 0.0f32;
    for shot in &mut clean.shots {
        max_shutter = max_shutter.max(shot.shutter);
        shot.shutter = 0.0;
        for key in &mut shot.camera {
            max_aperture = max_aperture.max(key.camera.aperture);
            key.camera.aperture = 0.0;
        }
    }
    let had_fog = clean.looks.values().any(|l| l.kind.as_str() == "air.fog");
    (
        clean,
        StrippedPost {
            grain,
            bloom,
            max_aperture,
            max_shutter,
            had_fog,
        },
    )
}

/// Output of de-lighting one painted pixel.
#[derive(Debug, Clone, Copy)]
pub struct DelightResult {
    /// De-lit linear surface albedo in `[0, 1]`.
    pub albedo: [f32; 3],
    /// Optional residual baked glow (non-zero only when `light_keep > 0`).
    pub glow: [f32; 3],
    /// True when the pixel lay in deep shadow where irradiance had to be regularized.
    pub shadow_clamped: bool,
}

/// Minimum effective irradiance before regularization kicks in so deep shadows do not amplify 8-bit noise.
const MIN_IRRADIANCE: f32 = 0.025;

/// Neutral grey albedo used by `View::Light` in `light.slang` and `fast/shade.slang`.
pub const LIGHT_VIEW_ALBEDO: f32 = 0.18;

/// De-lights a painted sRGB pixel `[0, 1]` using the engine's exact reference captures:
/// - `orig_linear`: clean linear HDR radiance `R_0`
/// - `light_linear`: `View::Light` linear radiance `L_018` (albedo fixed to `0.18`)
/// - `albedo_linear`: `set_albedo_view(true)` linear surface albedo `A_0`
///
/// Formula:
/// - `E = L_018 / 0.18` (effective diffuse irradiance including shadows, bounce, sky, fog transmittance)
/// - `R_extra = R_0 - A_0 * E` (exact specular + rim + glow + fog-inscatter residual!)
/// - `R_p = invert_tone_curve(srgb_to_linear(painted_srgb), post)`
/// - `A_p = clamp((R_p - R_extra) / E_safe, 0, 1)`
///
/// On an unpainted pixel (`painted_srgb == encode(tone_curve(R_0))`), `R_p == R_0`, so
/// `A_p == A_0` identically (up to 8-bit quantization) even on glossy specular, rim-lit, or foggy surfaces!
pub fn delight_pixel(
    painted_srgb: [f32; 3],
    orig_linear: [f32; 3],
    light_linear: [f32; 3],
    albedo_linear: [f32; 3],
    post: &Post,
    light_keep: f32,
) -> DelightResult {
    let display_linear = painted_srgb.map(srgb_to_linear);
    let r_p = invert_tone_curve(display_linear, post);
    let light_keep = light_keep.clamp(0.0, 1.0);

    let mut albedo = [0.0f32; 3];
    let mut glow = [0.0f32; 3];
    let mut shadow_clamped = false;

    for i in 0..3 {
        let e = (light_linear[i] / LIGHT_VIEW_ALBEDO).max(0.0);
        // Exact algebraically equivalent to (r_p - (orig_linear - albedo * e)) / e = albedo + (r_p - orig_linear) / e,
        // which preserves exact specular/rim/fog residual R_extra without catastrophic cancellation.
        let delta_r = r_p[i] - orig_linear[i];
        let a_delit = if e >= MIN_IRRADIANCE {
            // Exact algebraically equivalent to (r_p - r_extra) / e = a_0 + delta_r / e,
            // which avoids catastrophic cancellation near specular highlights or fog inscatter.
            (albedo_linear[i] + delta_r / e).clamp(0.0, 1.0)
        } else {
            shadow_clamped = true;
            // Smoothly regularize denominator in pitch-black shadow so 8-bit quantization never explodes.
            let e_reg = (e * e + MIN_IRRADIANCE * MIN_IRRADIANCE).sqrt();
            (albedo_linear[i] + delta_r / e_reg).clamp(0.0, 1.0)
        };
        if light_keep > 0.0 {
            albedo[i] = a_delit * (1.0 - light_keep);
            glow[i] = r_p[i].max(0.0) * light_keep;
        } else {
            albedo[i] = a_delit;
        }
    }

    DelightResult {
        albedo,
        glow,
        shadow_clamped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tone_curve_round_trips_across_gamut() {
        let post = ShadingLook::defaults().post;
        let samples = [
            [0.0, 0.0, 0.0],
            [0.01, 0.02, 0.03],
            [0.18, 0.18, 0.18],
            [0.65, 0.12, 0.05],
            [0.04, 0.42, 0.85],
            [1.4, 0.9, 0.2],
            [3.2, 2.8, 1.9],
        ];
        for rgb in samples {
            let y = tone_curve(rgb, &post);
            let back = invert_tone_curve(y, &post);
            for i in 0..3 {
                let err = (back[i] - rgb[i]).abs();
                assert!(
                    err < 1e-4 * (1.0 + rgb[i]),
                    "tone curve inverse mismatch for {rgb:?} -> {y:?} -> {back:?} (ch {i} err {err})"
                );
            }
        }
    }

    #[test]
    fn delight_preserves_specular_and_fog_on_zero_test() {
        let post = ShadingLook::defaults().post;
        let albedo = [0.35, 0.22, 0.14];
        let irradiance = [1.4, 1.25, 1.05];
        let light_linear = irradiance.map(|e| e * LIGHT_VIEW_ALBEDO);
        // Strong specular glint + blue fog inscatter on top of diffuse!
        let specular_and_fog = [0.42, 0.45, 0.55];
        let orig_linear = [
            albedo[0] * irradiance[0] + specular_and_fog[0],
            albedo[1] * irradiance[1] + specular_and_fog[1],
            albedo[2] * irradiance[2] + specular_and_fog[2],
        ];
        // Quantize to 8-bit sRGB just like a PNG!
        let encoded_u8 = tone_curve(orig_linear, &post).map(|v| (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as u8);
        let painted_srgb = encoded_u8.map(|b| f32::from(b) / 255.0);

        let res = delight_pixel(painted_srgb, orig_linear, light_linear, albedo, &post, 0.0);
        for i in 0..3 {
            assert!(
                (res.albedo[i] - albedo[i]).abs() < 0.01,
                "zero-test de-light drifted on specular+fog pixel: got {:?}, expected {:?}",
                res.albedo,
                albedo
            );
        }
        assert!(!res.shadow_clamped);
    }

    #[test]
    fn delight_removes_lighting_from_new_paint() {
        let post = ShadingLook::defaults().post;
        let orig_albedo = [0.2, 0.2, 0.2];
        let irradiance = [0.5, 0.5, 0.5]; // dim shadow!
        let light_linear = irradiance.map(|e| e * LIGHT_VIEW_ALBEDO);
        let orig_linear = [0.1, 0.1, 0.1];
        // Painter paints a surface that should have albedo [0.8, 0.4, 0.2] under this 0.5 lighting -> linear 0.4, 0.2, 0.1
        let target_albedo = [0.8, 0.4, 0.2];
        let painted_linear = target_albedo.map(|a| a * 0.5);
        let painted_srgb = tone_curve(painted_linear, &post).map(linear_to_srgb);

        let res = delight_pixel(painted_srgb, orig_linear, light_linear, orig_albedo, &post, 0.0);
        for i in 0..3 {
            assert!(
                (res.albedo[i] - target_albedo[i]).abs() < 1e-3,
                "de-lit albedo {:?} != target {:?}",
                res.albedo,
                target_albedo
            );
        }
    }
}
