// Bold opaque gouache: bilateral macro planes, directional form-locked brushwork with quiet areas,
// relative shot depth, jagged water glare, and swappable palette colours from film.picture_values.
import film;
import hit;
import finished;
import names;
#include "brush.slang"
#include "world_strokes.slang"

float gouache_step(float x, float steps, float edge_soft)
{
    float s = saturate(x) * steps;
    float idx = floor(s);
    float f = frac(s);
    float k = smoothstep(0.5 - edge_soft, 0.5 + edge_soft, f);
    return saturate((idx + k) / steps);
}

// World-locked directional brush strokes aligned with form tangent or slope (steady screen size).
float strokes_along(Part part, float3 n_ref, float3 way, float px_width, float stretch, bool down_slope, uint salt)
{
    float size = max(px_width * picture.pixel * part.depth, 1e-4);
    float3 up_ref = abs(n_ref.z) < 0.92 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t_u = normalize(cross(up_ref, n_ref));
    float3 t_v = normalize(cross(n_ref, t_u));
    float3 p = down_slope
        ? float3(dot(part.home, t_u), dot(part.home, t_v) / stretch, dot(part.home, n_ref) * 1.4)
        : float3(dot(part.home, t_u) / stretch, dot(part.home, t_v), dot(part.home, n_ref) * 1.4);
    float octave = log2(size);
    float low = floor(octave);
    float frac_o = smoothstep(0.0, 1.0, octave - low);
    float sum = 0.0;
    for (uint i = 0; i < 2; ++i)
    {
        float s = exp2(low + float(i));
        float w = i == 0 ? 1.0 - frac_o : frac_o;
        if (w < 0.001) continue;
        uint own = salt + 17u * uint(int(low) + int(i) + 64);
        float3 q = p / s;
        float n1 = smooth_noise(q, own).height;
        float n2 = smooth_noise(q * float3(2.4, 2.8, 1.5) + float3(3.1, 7.3, 1.9), own + 1u).height;
        sum += w * (1.25 * n1 + 0.55 * n2);
    }
    return sum / sqrt(frac_o * frac_o + (1.0 - frac_o) * (1.0 - frac_o));
}

// Bilateral macro surface filter (~2.6% picture height, same-object + depth + dihedral + high-contrast albedo):
// Flattens sub-stroke bumps and texture grain into broad planes while preserving crisp corners and graphic seams.
struct MacroSurface
{
    float3 normal;
    float share;
    float3 light;
    float3 albedo_srgb;
};

MacroSurface macro_surface(int2 p, Part part)
{
    float3 n0 = normalize(part.normal + 1e-6);
    float3 a0 = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);

    float3 n_sum = n0;
    float  s_sum = part.share;
    float3 l_sum = part.light;
    float  w_all = 1.0;

    float3 a_sum = a0;
    float  wa_all = 1.0;

    float radius = clamp(0.026 * float(picture.size.y), 6.0, 50.0);
    float depth_tol = max(0.14 * part.depth, 0.05 * picture.focus);

    for (uint i = 0; i < 16; ++i)
    {
        int2 q = p + int2(round(DISC[i] * radius));
        Part other = picturePart(q, 0);
        if (other.cover <= 0.0 || other.object != part.object) continue;
        if (part.away > 0.5 && other.row != part.row) continue;
        if (abs(other.depth - part.depth) > depth_tol) continue;

        float3 nq = normalize(other.normal + 1e-6);
        // Preserve sharp corners (90 deg) AND knife-edge dune crests (~33 deg, dot ~0.65) while smoothing lumpy bumps!
        float w_ang = smoothstep(0.58, 0.86, dot(n0, nq));
        if (w_ang <= 0.001) continue;

        float r2 = dot(DISC[i], DISC[i]);
        float w = other.cover * w_ang * exp(-1.4 * r2);
        n_sum += w * nq;
        s_sum += w * other.share;
        l_sum += w * other.light;
        w_all += w;

        float3 aq = pow(saturate(max(other.albedo, float3(0.0))), 1.0 / 2.2);
        float w_col = smoothstep(0.72, 0.25, length(aq - a0));
        float wa = w * w_col;
        a_sum += wa * aq;
        wa_all += wa;
    }

    float n_len = length(n_sum);
    return {
        n_len > 1e-5 ? n_sum / n_len : n0,
        s_sum / w_all,
        l_sum / w_all,
        a_sum / wa_all
    };
}

// Quiet direction-locked sky bands using swappable palette stops (`sky_low`, `sky_mid`, `sky_high`).
float3 gouache_sky(int2 p, float3 dir)
{
    float3 s0 = filmValue3(LOOK_SKY_LOW);
    float3 s2 = filmValue3(LOOK_SKY_MID);
    float3 s3 = filmValue3(LOOK_SKY_HIGH);
    float3 s1 = lerp(s0, s2, 0.52);

    float broad = strokes_sky(dir, 185.0, 41);
    float wisps = strokes_sky(float3(dir.x * 0.55, dir.y * 0.55, dir.z * 2.2), 76.0, 59);
    float h = saturate((dir.z + 0.015) / 0.48 + broad * 0.024);

    float hs_base = gouache_step(h, 4.0, 0.22);
    float band_edge = 1.0 - abs(2.0 * frac(h * 4.0) - 1.0);
    float broken = smoothstep(0.22, 0.74, wisps) * band_edge * 0.085;
    float hs = saturate(hs_base + (wisps > 0.0 ? broken : -broken * 0.55));

    float3 col;
    if (hs < 0.333) col = lerp(s0, s1, hs * 3.0);
    else if (hs < 0.667) col = lerp(s1, s2, (hs - 0.333) * 3.0);
    else col = lerp(s2, s3, (hs - 0.667) * 3.0);

    float quiet_brush = smoothstep(-0.35, 0.55, broad) * 0.020 - 0.010;
    float3 sky_col = saturate(col + quiet_brush * lerp(float3(1.0), s0, 0.5));
    return apply_sky_strokes(p, dir, sky_col);
}

// Calm water (`part.water` only) using swappable palette (`water_near`, `water_far`, `glare`) and horizontal jags.
float3 gouache_water(int2 p, Part part, float3 way)
{
    float d_rel = part.depth / max(picture.focus, 0.05);

    float3 light_sum = float3(0.0);
    float w_sum = 0.0;
    for (int dx = -4; dx <= 4; ++dx)
    {
        int2 q = p + int2(dx * 2, 0);
        if (pictureObject(q) != part.object) continue;
        float w = exp(-float(dx * dx) / 6.5);
        light_sum += w * pictureLight(q);
        w_sum += w;
    }
    float3 lin = w_sum > 0.0 ? light_sum / w_sum : part.light;
    float raw_lum = bright_of(lin);

    float px_m = max(picture.pixel * part.depth, 1e-3);
    float lean = clamp(1.0 / max(abs(dot(part.normal, way)), 0.05), 1.0, 12.0);
    float2 view_xy = normalize(way.xy + float2(1e-6, 0.0));
    float2 right_xy = float2(view_xy.y, -view_xy.x);
    float2 w_uv = float2(dot(part.home.xy, right_xy), dot(part.home.xy, view_xy));

    float3 w_near = filmValue3(LOOK_WATER_NEAR);
    float3 w_far  = filmValue3(LOOK_WATER_FAR);
    float3 glare_core = filmValue3(LOOK_GLARE);
    float3 glare_edge = lerp(w_far, glare_core, 0.78);

    float water_br = strokes_flat(w_uv, float2(px_m * 170.0, px_m * 22.0 * lean), 97);
    float dist_t = gouache_step(smoothstep(0.8, 4.2, d_rel) + water_br * 0.035, 3.0, 0.08);
    float3 base_water = lerp(w_near, w_far, dist_t);
    float w_tone = gouache_step(0.5 + 0.42 * water_br, 2.0, 0.16) - 0.5;
    base_water += w_tone * (w_far - w_near) * 0.14;

    float band_phase = strokes_flat(float2(w_uv.x * 0.04, w_uv.y), float2(px_m * 320.0, px_m * 11.5 * lean), 71);
    float notch      = strokes_flat(w_uv, float2(px_m * 82.0, px_m * 5.8 * lean), 83);

    int jag_px = int(round((band_phase * 62.0 + notch * 22.0) * picture.unit));
    int2 q_jag = p + int2(jag_px, 0);
    float jag_lum = pictureObject(q_jag) == part.object ? bright_of(pictureLight(q_jag)) : raw_lum;

    int jag_px2 = int(round((band_phase * 28.0 - notch * 28.0) * picture.unit));
    int2 q_jag2 = p + int2(jag_px2, 0);
    float jag_lum2 = pictureObject(q_jag2) == part.object ? bright_of(pictureLight(q_jag2)) : raw_lum;

    float near_sun = smoothstep(0.75, 1.22, max(raw_lum, max(jag_lum, jag_lum2)));
    float near_lift = (1.0 - smoothstep(1.3, 3.0, d_rel)) * 0.24 * near_sun;
    float slice_pinch = (0.42 * notch + 0.20 * band_phase) * near_sun;
    float glare = lerp(jag_lum, jag_lum2, 0.40) + near_lift + slice_pinch;

    float dart = smoothstep(1.26, 1.34, glare);
    float core = smoothstep(1.66, 1.80, glare);

    float3 col = lerp(base_water, glare_edge, dart);
    col = lerp(col, glare_core, core);
    return saturate(col);
}

float3 shade_part(int2 p, Part part, float3 way)
{
    if (part.object == 0) return gouache_sky(p, part.home);
    if (part.water) return gouache_water(p, part, way);

    float3 pal_light_tint  = filmValue3(LOOK_LIGHT_TINT);
    float3 pal_shadow_tint = filmValue3(LOOK_SHADOW_TINT);
    float3 pal_dark_shd    = filmValue3(LOOK_DARK_SHD);
    float3 pal_dark_mid    = filmValue3(LOOK_DARK_MID);
    float3 pal_dark_lit    = filmValue3(LOOK_DARK_LIT);
    float3 pal_air_shd     = filmValue3(LOOK_AIR_SHD);
    float3 pal_air_lit     = filmValue3(LOOK_AIR_LIT);
    float3 pal_air_mid     = lerp(pal_air_shd, pal_air_lit, 0.48);

    MacroSurface ms = macro_surface(p, part);
    float3 n_raw   = normalize(part.normal + 1e-6);
    float3 n_macro = ms.normal;
    float3 n_mid   = normalize(lerp(n_macro, n_raw, 0.22));

    float focus_m = max(picture.focus, 0.05);
    float d_rel   = max(part.depth, 0.01) / focus_m;
    float outdoor_air = smoothstep(8.0, 45.0, focus_m);
    float near_anchor = (1.0 - smoothstep(0.15, 0.30, d_rel)) * smoothstep(4.0, 25.0, focus_m);
    float far_air = smoothstep(1.50, 2.45, d_rel);

    bool is_slope = outdoor_air > 0.5 && abs(n_macro.z) > 0.25 && abs(n_macro.z) < 0.88;
    float stroke_huge  = strokes_along(part, n_macro, way, 220.0, 2.8, is_slope, 53);
    float stroke_med   = strokes_along(part, n_macro, way, 92.0,  4.2, is_slope, 11);
    float stroke_dry   = strokes_along(part, n_macro, way, 36.0,  8.5, is_slope, 29);
    float brush_active = smoothstep(-0.08, 0.52, stroke_huge);
    float stroke_varied = lerp(stroke_huge * 0.42, stroke_med, brush_active);

    float3 sun_dir = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.62, -0.31, 0.72));
    float ndl_macro = dot(n_macro, sun_dir);
    float ndl_mid   = dot(n_mid, sun_dir);
    float up_hemi   = n_macro.z * 0.5 + 0.5;
    float live_lum  = as_seen(bright_of(ms.light));

    // Recover approximate surface irradiance (light / albedo) so low-angle strong suns (5-15 deg sunrise)
    // still read as crisp sunlit planes vs shadowed slip faces without squaring cos(theta)!
    float3 alb_lin_safe = max(part.albedo, float3(0.05));
    float irrad_lum = as_seen(bright_of(ms.light / alb_lin_safe));

    float sun_back = saturate(dot(sun_dir, normalize(picture.middle.xyz)));
    float3 cross_dir = normalize(picture.right.xyz * 0.85 + float3(0.0, 0.0, 0.52));
    float cross_lit  = dot(n_macro, cross_dir) * 0.5 + 0.5;
    float cross_mid  = dot(n_mid, cross_dir) * 0.5 + 0.5;

    // Extract cast-shadow visibility from `ms.share` without double-multiplying by `ndl`:
    float shadow_vis = smoothstep(0.015, 0.22, ms.share);
    // Remap low-angle sun dot cleanly so 5-15 deg sunrise slopes reach bright sunlit planes!
    float sun_face_macro = smoothstep(-0.04, 0.46, ndl_macro);
    float sun_face_mid   = smoothstep(-0.04, 0.46, ndl_mid);
    float direct_macro = sun_face_macro * lerp(0.10, 1.0, shadow_vis);
    float direct_mid   = sun_face_mid   * lerp(0.10, 1.0, shadow_vis);

    float key_side = lerp(direct_macro, saturate(direct_macro * 0.42 + cross_lit * 0.82), sun_back * 0.82);
    float mid_side = lerp(direct_mid,   saturate(direct_mid   * 0.42 + cross_mid * 0.82), sun_back * 0.82);

    float lit_macro;
    if (picture.sun.w < 0.5)
    {
        lit_macro = saturate(0.58 * live_lum + 0.28 * shadow_vis + 0.14 * up_hemi);
    }
    else
    {
        float irrad_tone = smoothstep(0.18, 0.85, irrad_lum) * lerp(0.25, 1.0, shadow_vis);
        lit_macro = saturate(0.64 * key_side + 0.26 * irrad_tone + 0.10 * up_hemi);
    }

    float ndotv = abs(dot(n_macro, -way));
    float rim_turn = pow(saturate(1.0 - ndotv), 1.15) * lerp(0.28, 1.0, sun_back);

    float3 alb_srgb = ms.albedo_srgb;
    float alb_val_raw = bright_of(alb_srgb);
    float alb_val = outdoor_air > 0.5
        ? lerp(alb_val_raw, gouache_step(alb_val_raw, 3.0, 0.10), 0.82)
        : alb_val_raw;
    float alb_max = max(alb_srgb.r, max(alb_srgb.g, alb_srgb.b));
    float alb_min = min(alb_srgb.r, min(alb_srgb.g, alb_srgb.b));
    float alb_sat = (alb_max - alb_min) / max(alb_max, 1e-3);

    float dark_mat = 1.0 - smoothstep(0.14, 0.42, alb_val);

    float steps_main = lerp(3.0, 4.0, dark_mat * (1.0 - far_air));
    float raw_s = dark_mat > 0.5
        ? saturate(lit_macro * 0.58 + rim_turn * 0.62 * (1.0 - near_anchor) * (1.0 - far_air))
        : saturate(lit_macro);
    float term_zone = 1.0 - abs(2.0 * frac(raw_s * steps_main) - 1.0);
    float dry_jitter = stroke_dry * (0.018 * term_zone) + stroke_varied * 0.012;

    float step_soft = dark_mat > 0.5 ? 0.028 : 0.044;
    float q_macro = gouache_step(raw_s + dry_jitter, steps_main, step_soft);

    float slope_diff = clamp(mid_side - key_side, -0.32, 0.32);
    float slope_stroke = is_slope ? stroke_med * 0.24 : stroke_varied * 0.10;
    float q_mid_split = gouache_step(saturate(0.5 + slope_diff * 1.45 + slope_stroke), 2.0, 0.09) - 0.5;
    float q = saturate(q_macro + q_mid_split * (is_slope ? 0.18 : 0.09) * (1.0 - abs(2.0 * q_macro - 1.0)));

    float3 neutral_lit = lerp(pal_light_tint * 0.92, alb_srgb * pal_light_tint, 0.72);
    float3 mat_lit     = lerp(neutral_lit, alb_srgb * pal_light_tint, smoothstep(0.08, 0.35, alb_sat));
    float target_lit_v = lerp(0.38, 0.97, saturate(alb_val * 1.05));
    float cur_lit_v    = max(bright_of(mat_lit), 1e-3);
    mat_lit = saturate(mat_lit * (target_lit_v / cur_lit_v));

    float3 mat_shd = alb_srgb * pal_shadow_tint;
    float target_shd_v = lerp(0.14, 0.44, saturate(alb_val));
    float cur_shd_v    = max(bright_of(mat_shd), 1e-3);
    mat_shd = lerp(pal_dark_shd * 1.35, mat_shd * (target_shd_v / cur_shd_v), 0.76);
    float3 mat_mid = lerp(mat_shd, mat_lit, 0.60);

    float3 dark_shd = pal_dark_shd;
    float3 dark_mid = pal_dark_mid;
    float3 dark_lit = pal_dark_lit;
    if (alb_sat > 0.12)
    {
        float3 dark_hue = alb_srgb / max(alb_max, 1e-3);
        float c_mix = smoothstep(0.12, 0.45, alb_sat) * 0.62;
        dark_shd = lerp(dark_shd, dark_hue * 0.22 + pal_dark_shd * 0.45, c_mix);
        dark_mid = lerp(dark_mid, dark_hue * 0.46 + pal_dark_shd * 0.45, c_mix);
        dark_lit = lerp(dark_lit, dark_hue * 0.74 + pal_light_tint * 0.10, c_mix);
    }

    float3 col_shd = lerp(mat_shd, dark_shd, dark_mat);
    float3 col_mid = lerp(mat_mid, dark_mid, dark_mat);
    float3 col_lit = lerp(mat_lit, dark_lit, dark_mat);

    float3 col = q < 0.5
        ? lerp(col_shd, col_mid, q * 2.0)
        : lerp(col_mid, col_lit, (q - 0.5) * 2.0);

    // 2-3 near tones along sunlit slopes (never one flat orange!) + cooler second sky-fill tone in shadows:
    float lit_plane = smoothstep(0.55, 0.92, q) * (1.0 - dark_mat);
    if (lit_plane > 0.01)
    {
        float slope_tone = gouache_step(saturate(0.50 + 0.44 * stroke_med + 0.35 * (mid_side - key_side)), 2.0, 0.14) - 0.5;
        float3 lit_hi = lerp(col, saturate(col * 1.10 + pal_light_tint * 0.08), 0.72);
        float3 lit_lo = lerp(col, col * 0.88, 0.72);
        col = lerp(col, slope_tone >= 0.0 ? lerp(col, lit_hi, slope_tone * 2.0) : lerp(col, lit_lo, -slope_tone * 2.0), lit_plane * lerp(0.45, 1.0, brush_active));
    }
    float shd_plane = 1.0 - smoothstep(0.08, 0.42, q);
    if (shd_plane > 0.01)
    {
        float cool_fill = gouache_step(saturate(0.32 + 0.36 * up_hemi + 0.36 * stroke_varied), 2.0, 0.15);
        float3 shd_cool = lerp(col, lerp(col, pal_shadow_tint * max(bright_of(col) * 1.45, 0.24), 0.55), 0.65);
        col = lerp(col, shd_cool, shd_plane * cool_fill * 0.52);
    }

    // Foreground framing anchor ONLY deepens dark/shadowed framing silhouettes (never turns sunlit sand black!).
    float anchor_w = near_anchor * saturate(dark_mat + (1.0 - lit_macro) * 0.55) * (1.0 - 0.85 * (1.0 - dark_mat) * lit_macro);
    if (anchor_w > 0.001)
    {
        float3 anchor_col = lerp(pal_dark_shd * 0.45, col * 0.34, 0.45);
        col = lerp(col, anchor_col, anchor_w * 0.90);
    }

    if (far_air > 0.001)
    {
        float3 sky_low = filmValue3(LOOK_SKY_LOW);
        float far_lit = saturate((key_side - 0.12) * 1.45 + 0.14 * shadow_vis + 0.08 * up_hemi);
        float q_far = gouache_step(saturate(far_lit + dry_jitter * 0.75), 2.0, 0.034);
        q_far = saturate(q_far + q_mid_split * 0.15 * (1.0 - abs(2.0 * q_far - 1.0)));

        // Dark neutral stone (`dark_mat` -> 1) shifts into the palette's cool aerial mass (`pal_air_shd`..`pal_air_lit`).
        // Coloured/light surfaces (`dark_mat` -> 0, e.g. desert sand, snow) KEEP their own colour family:
        // lighter, less saturated, veiled gently toward the sky's horizon colour rather than swapping hue!
        float3 indoor_shd = lerp(pal_dark_shd * 2.2, pal_shadow_tint * 0.52, 0.5);
        float3 indoor_lit = lerp(pal_shadow_tint * 0.95, pal_light_tint * 0.76, 0.5);
        float3 air_shd = lerp(indoor_shd, pal_air_shd, outdoor_air);
        float3 air_mid = lerp(lerp(indoor_shd, indoor_lit, 0.5), pal_air_mid, outdoor_air);
        float3 air_lit = lerp(indoor_lit, pal_air_lit, outdoor_air);
        float3 dark_far_col = q_far < 0.5
            ? lerp(air_shd, air_mid, q_far * 2.0)
            : lerp(air_mid, air_lit, (q_far - 0.5) * 2.0);

        float col_luma = bright_of(col);
        float3 desat = lerp(col, float3(col_luma), 0.38);
        float3 own_far_col = lerp(desat * 0.86 + sky_low * 0.14, sky_low, 0.42 * outdoor_air);

        float3 far_col = lerp(own_far_col, dark_far_col, dark_mat);
        float air_strength = lerp(0.24, lerp(0.74, 0.94, dark_mat), outdoor_air) * far_air;
        col = lerp(col, far_col, air_strength);

        float horizon_veil = smoothstep(3.4, 5.2, d_rel) * outdoor_air * 0.42;
        float3 horizon_col = lerp(sky_low, pal_air_lit, dark_mat * 0.75);
        col = lerp(col, horizon_col, horizon_veil);
    }

    float brush_step = gouache_step(0.5 + 0.45 * stroke_varied, 2.0, 0.18) - 0.5;
    float brush_amp  = lerp(0.32, 1.10, brush_active);
    // Keep fine bristle subtle & long along transitions only (eliminates dark scratch clumps on quiet walls!).
    float bristle    = clamp(stroke_dry, -1.0, 1.0) * 0.004 * brush_active;
    float3 warm_lift = (pal_light_tint - 0.5) * 0.062;
    float3 cool_dip  = (pal_shadow_tint - 1.0) * 0.048;
#if HAS_PAINT_LAYER
    // Dial down procedural shader strokes where a baked surface paint layer carries the brushwork.
    col += (brush_step * brush_amp * (brush_step > 0.0 ? warm_lift : cool_dip)) * 0.12;
    col = apply_world_strokes(p, part, saturate(col), q);
#else
    col += brush_step * brush_amp * (brush_step > 0.0 ? warm_lift : cool_dip) + bristle * pal_light_tint;
#endif

    if (part.emissive)
    {
        float3 glow_hue = part.light / max(max(part.light.r, max(part.light.g, part.light.b)), 1e-4);
        float3 glow_col = lerp(filmValue3(LOOK_GLARE), pow(saturate(glow_hue), 1.0 / 2.2), 0.42);
        col = lerp(col, glow_col, 0.90);
    }

    return saturate(col);
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    Edges e = pictureEdges(p);

    float3 col = float3(0.0);
    float w_all = 0.0;
    for (uint i = 0; i < PICTURE_PARTS; ++i)
    {
        Part part = picturePart(p, i);
        if (part.cover <= 0.0) continue;
        col += part.cover * shade_part(p, part, way);
        w_all += part.cover;
    }
    if (w_all > 0.0) col /= w_all;

    float line_px = filmValue(LOOK_LINE);
    if (line_px > 0.0)
    {
        float far_line = max(picture.focus * 2.5, 6.0);
        float major = smoothstep(1.2, 2.8, e.jump);
        float line_w = pen(e, line_px, far_line, 0.0, 0.0, 0.35) * major;
        float edge_ink = stroke_ink(line_w, e.outline);
        col = lerp(col, filmValue3(LOOK_DARK_SHD) * 0.85, edge_ink * 0.42);
    }

    float tooth = paper_tooth(float2(pixel));
    col *= 1.0 + 0.044 * filmValue(LOOK_GRAIN) * tooth;
    float2 uv = (float2(pixel) + 0.5) / float2(picture.size);
    float2 qv = uv - 0.5;
    float vig = 1.0 - 0.065 * dot(qv, qv);
    return saturate(col * vig);
}
