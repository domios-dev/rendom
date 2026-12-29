// Bold opaque gouache: bilateral macro planes, broad curved form-locked brushwork with quiet areas,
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

// Fast 2D paper tooth (sheet-locked, 2-octave value noise -> ~3x faster than 3D gradient noise at 4K).
float tooth_hash2(int2 p, uint salt)
{
    uint h = uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ salt * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00ffffffu) * (2.0 / 16777215.0) - 1.0;
}
float tooth_noise2(float2 p, uint salt)
{
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = tooth_hash2(i, salt);
    float b = tooth_hash2(i + int2(1, 0), salt);
    float c = tooth_hash2(i + int2(0, 1), salt);
    float d = tooth_hash2(i + int2(1, 1), salt);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}
float paper_tooth_2d(float2 pixel)
{
    float2 p = pixel / picture.unit;
    return 0.72 * tooth_noise2(p * (1.0 / 4.8), 7001u)
         + 0.48 * tooth_noise2(p * (1.0 / 2.2) + float2(13.7, 5.1), 7002u)
         + 0.34 * tooth_noise2(float2(p.x * (1.0 / 36.0), p.y * (1.0 / 28.0)), 7003u);
}

// Broad, gently curved world-locked brush strokes (no thin ruled parallel lines, steady screen size!).
float strokes_curved(Part part, float3 n_ref, float px_width, float stretch, bool down_slope, uint salt, bool single_octave)
{
    float size = max(px_width * picture.pixel * part.depth, 1e-4);
    float3 up_ref = abs(n_ref.z) < 0.92 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t_u = normalize(cross(up_ref, n_ref));
    float3 t_v = normalize(cross(n_ref, t_u));
    float u = dot(part.home, t_u);
    float v = dot(part.home, t_v);
    float w_n = dot(part.home, n_ref);
    // Gentle organic bend breaks any straight/ruled parallelism across broad slopes & walls.
    float bend = sin(u * (0.35 / max(size, 0.05)) + v * (0.22 / max(size, 0.05))) * 0.35 * size;
    float3 p = down_slope
        ? float3(u + bend, v / stretch, w_n * 1.4)
        : float3(u / stretch, v + bend, w_n * 1.4);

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
        if (single_octave)
        {
            sum += w * (1.45 * n1);
        }
        else
        {
            float n2 = smooth_noise(q * float3(2.1, 2.3, 1.4) + float3(3.1, 7.3, 1.9), own + 1u).height;
            sum += w * (1.22 * n1 + 0.45 * n2);
        }
    }
    return sum / sqrt(frac_o * frac_o + (1.0 - frac_o) * (1.0 - frac_o));
}

// Quiet direction-locked sky bands using swappable palette stops (`sky_low`, `sky_mid`, `sky_high`).
float3 gouache_sky(int2 p, float3 dir)
{
    float3 s0 = filmValue3(LOOK_SKY_LOW);
    float3 s2 = filmValue3(LOOK_SKY_MID);
    float3 s3 = filmValue3(LOOK_SKY_HIGH);
    float3 s1 = lerp(s0, s2, 0.52);

    float broad = strokes_sky(dir, 195.0, 41);
    float wisps = strokes_sky(float3(dir.x * 0.55, dir.y * 0.55, dir.z * 2.2), 82.0, 59);
    float h = saturate((dir.z + 0.015) / 0.48 + broad * 0.024);

    float hs_base = gouache_step(h, 4.0, 0.22);
    float band_edge = 1.0 - abs(2.0 * frac(h * 4.0) - 1.0);
    float broken = smoothstep(0.24, 0.74, wisps) * band_edge * 0.08;
    float hs = saturate(hs_base + (wisps > 0.0 ? broken : -broken * 0.55));

    float3 col;
    if (hs < 0.333) col = lerp(s0, s1, hs * 3.0);
    else if (hs < 0.667) col = lerp(s1, s2, (hs - 0.333) * 3.0);
    else col = lerp(s2, s3, (hs - 0.667) * 3.0);

    float quiet_brush = smoothstep(-0.35, 0.55, broad) * 0.018 - 0.009;
    float3 sky_col = saturate(col + quiet_brush * lerp(float3(1.0), s0, 0.5));
    return apply_sky_strokes(p, dir, sky_col);
}

// Calm water (`part.water` only) using swappable palette (`water_near`, `water_far`, `glare`) and horizontal jags.
float3 gouache_water(int2 p, Part part, float3 way)
{
    float d_rel = part.depth / max(picture.focus, 0.05);

    float3 light_sum = float3(0.0);
    float w_sum = 0.0;
    for (int dx = -2; dx <= 2; ++dx)
    {
        int2 q = p + int2(dx * 3, 0);
        if (pictureObject(q) != part.object) continue;
        float w = exp(-float(dx * dx) / 3.2);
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

// World-drifting painted fog, clouds, and wind plumes (3-4 painterly coverage steps, torn brushy edges,
// palette far-air / sky tones or warm sand-plume hues, anchored in 3D world space moving with wind — zero screen swim!).
float fog_brush_wisp(float3 pos_m, float scale_m, float stretch, float2 wdir, uint salt)
{
    float2 perp = float2(-wdir.y, wdir.x);
    float along = dot(pos_m.xy, wdir);
    float across = dot(pos_m.xy, perp);
    float bend = sin(along * (0.28 / max(scale_m, 0.2)) + pos_m.z * (0.45 / max(scale_m, 0.2))) * 0.42 * scale_m;
    float3 p = float3(along / stretch, across + bend, pos_m.z * 1.35 + bend * 0.45);

    float octave = log2(max(scale_m, 0.05));
    float low = floor(octave);
    float frac_o = smoothstep(0.0, 1.0, octave - low);
    float sum = 0.0;
    for (uint i = 0; i < 2; ++i)
    {
        float s = exp2(low + float(i));
        float w = i == 0 ? 1.0 - frac_o : frac_o;
        if (w < 0.001) continue;
        uint own = salt + 19u * uint(int(low) + int(i) + 64);
        sum += w * (1.42 * smooth_noise(p / s, own).height);
    }
    return sum / sqrt(frac_o * frac_o + (1.0 - frac_o) * (1.0 - frac_o));
}

float3 paint_air_gouache(int2 p, Part part, float3 way, float3 col)
{
    float4 air = pictureAir(p);
    float raw_cov = saturate(1.0 - air.a);
    float air_bright = bright_of(max(air.rgb, float3(0.0)));
    if (raw_cov <= 0.010 && air_bright <= 0.006) return col;

    // Convert physical linear transmittance & scattering into perceptual visual coverage so pale valley mist
    // banks (which look bold in sRGB over dark spruces even at linear 1-T = 0.15..0.38) paint clearly!
    float air_vis = saturate(as_seen(air_bright * 2.5));
    float eff_cov = saturate(max(pow(raw_cov, 0.56), air_vis * 0.96 * smoothstep(0.012, 0.15, raw_cov)));
    if (eff_cov <= 0.03) return col;

    bool is_sky = part.object == 0;
    float focus_m = max(picture.focus, 8.0);
    // Anchor fog brushwork in 3D world space along the camera ray and drift it with the scene wind.
    float fog_d = is_sky
        ? clamp(240.0 / max(abs(way.z), 0.14), 160.0, 1200.0)
        : clamp(part.depth * 0.60, 14.0, max(focus_m * 1.4, 320.0));
    float3 fog_pos = picture.cam_pos.xyz + way * fog_d - picture.wind.xyz * picture.time;
    float2 wdir = length(picture.wind.xy) > 0.05 ? normalize(picture.wind.xy) : float2(1.0, 0.0);

    float px_m = max(picture.pixel * fog_d, 0.05);
    float wisp_broad = fog_brush_wisp(fog_pos, px_m * (is_sky ? 165.0 : 120.0), is_sky ? 2.4 : 3.2, wdir, 311u);
    float wisp_tear  = fog_brush_wisp(fog_pos + float3(7.1, -3.4, 2.2), px_m * (is_sky ? 68.0 : 48.0), is_sky ? 2.8 : 3.8, wdir, 337u);

    // Torn ragged brush edges in the transition zone; 4 clear painted coverage steps (`0.22..0.96`).
    float edge_band = smoothstep(0.04, 0.34, eff_cov) * (1.0 - smoothstep(0.76, 0.98, eff_cov));
    float torn = (0.18 * wisp_broad + 0.11 * wisp_tear) * edge_band;
    float cov_shaped = saturate(eff_cov + torn);
    float feather = smoothstep(0.06, 0.15, cov_shaped);
    float step4 = gouache_step(saturate((cov_shaped - 0.06) / 0.90), 4.0, 0.15);
    float cov_paint = lerp(0.22, 0.96, step4) * feather;
    if (cov_paint <= 0.001) return col;

    // 3 painterly light values inside the fog/cloud/plume from real in-scattered light.
    float3 fog_rad = max(air.rgb, float3(0.0)) / max(raw_cov, 0.035);
    float3 fog_srgb = pow(saturate(fog_rad / (1.0 + fog_rad * 0.42)), 1.0 / 2.2);
    float fog_lum = gouache_step(saturate(as_seen(bright_of(fog_rad)) * 0.95 + 0.10 * wisp_broad), 3.0, 0.14);

    float3 sky_low    = filmValue3(LOOK_SKY_LOW);
    float3 sky_mid    = filmValue3(LOOK_SKY_MID);
    float3 pal_air_s  = filmValue3(LOOK_AIR_SHD);
    float3 pal_air_l  = filmValue3(LOOK_AIR_LIT);
    float3 pal_lit_t  = filmValue3(LOOK_LIGHT_TINT);

    // Pale, luminous mist & clouds from the upper palette stops (never dark slate over dark trees!).
    float3 mist_shd = is_sky ? lerp(pal_air_s, sky_mid, 0.48) : lerp(pal_air_l, pal_air_s, 0.34);
    float3 mist_mid = is_sky ? lerp(pal_air_l, sky_low, 0.58) : lerp(pal_air_l, sky_low, 0.64);
    float3 mist_lit = is_sky ? lerp(sky_low, pal_lit_t, 0.52) : lerp(sky_low, pal_lit_t, 0.44);
    float3 pal_fog = fog_lum < 0.5
        ? lerp(mist_shd, mist_mid, fog_lum * 2.0)
        : lerp(mist_mid, mist_lit, (fog_lum - 0.5) * 2.0);

    // Warm/coloured plumes (desert sand plumes, sunlit dust, coloured lamps) keep their own warm painted hue family.
    float fmax = max(fog_srgb.r, max(fog_srgb.g, fog_srgb.b));
    float fmin = min(fog_srgb.r, min(fog_srgb.g, fog_srgb.b));
    float fsat = (fmax - fmin) / max(fmax, 1e-3);
    bool warm_pal = sky_low.r > sky_low.b + 0.08;
    float warm_plume = (warm_pal && (fog_srgb.r > fog_srgb.b + 0.025)) ? 0.88 : 0.0;
    float warm_mix = max(smoothstep(0.14, 0.38, fsat) * 0.85, warm_plume);
    float3 warm_fog = saturate(lerp(fog_srgb * pal_lit_t, sky_low, 0.22 + 0.22 * fog_lum));
    float3 fog_col = lerp(pal_fog, warm_fog, warm_mix);

    // Subtle broad brush life inside thick fog banks.
    float bank_step = gouache_step(saturate(0.5 + 0.42 * wisp_broad), 2.0, 0.24) - 0.5;
    fog_col = saturate(fog_col + bank_step * (mist_lit - mist_shd) * 0.08);

    return lerp(col, fog_col, cov_paint);
}

float3 shade_part(int2 p, Part part, float3 way)
{
    if (part.object == 0) return paint_air_gouache(p, part, way, gouache_sky(p, part.home));
    if (part.water) return paint_air_gouache(p, part, way, gouache_water(p, part, way));

    float3 pal_light_tint  = filmValue3(LOOK_LIGHT_TINT);
    float3 pal_shadow_tint = filmValue3(LOOK_SHADOW_TINT);
    float3 pal_dark_shd    = filmValue3(LOOK_DARK_SHD);
    float3 pal_dark_mid    = filmValue3(LOOK_DARK_MID);
    float3 pal_dark_lit    = filmValue3(LOOK_DARK_LIT);
    float3 pal_air_shd     = filmValue3(LOOK_AIR_SHD);
    float3 pal_air_lit     = filmValue3(LOOK_AIR_LIT);
    float3 pal_air_mid     = lerp(pal_air_shd, pal_air_lit, 0.48);

    // Precomputed bilateral macro surface (4-tap quarter-res upsample in Fast, 16-tap disc in Full).
    MacroInfo ms   = pictureMacro(p, part);
    float3 n_raw   = normalize(part.normal + 1e-6);
    float3 n_macro = ms.normal;

    float focus_m = max(picture.focus, 0.05);
    float d_rel   = max(part.depth, 0.01) / focus_m;
    float outdoor_air = smoothstep(8.0, 45.0, focus_m);
    // Fine ripples / normal maps never decide outdoor light steps: use broad macro normal outdoors.
    float3 n_mid   = outdoor_air > 0.5 ? n_macro : normalize(lerp(n_macro, n_raw, 0.14));
    float near_anchor = (1.0 - smoothstep(0.15, 0.30, d_rel)) * smoothstep(4.0, 25.0, focus_m);
    float far_air_dark = smoothstep(1.50, 2.50, d_rel);
    float far_air_warm = smoothstep(1.70, 5.40, d_rel);

    // Broad curved painterly washes (2 single-octave organic scales, low stretch -> zero ruled parallel hatches or flecks!).
    bool is_slope = outdoor_air > 0.5 && abs(n_macro.z) > 0.25 && abs(n_macro.z) < 0.88;
    float stroke_huge = strokes_curved(part, n_macro, 290.0, 2.2, is_slope, 53, true);
    float stroke_med  = strokes_curved(part, n_macro, 165.0, 2.4, is_slope, 11, true);
    // Calm/active envelope leaves ~65% of flat walls & shadow ridges serene and unbroken, breaking unevenly in pockets!
    float brush_active = smoothstep(0.12, 0.66, stroke_huge);
    float stroke_varied = lerp(stroke_huge * 0.45, stroke_med, brush_active);

    float3 sun_dir = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.62, -0.31, 0.72));
    float ndl_macro = dot(n_macro, sun_dir);
    float ndl_mid   = dot(n_mid, sun_dir);
    float up_hemi   = n_macro.z * 0.5 + 0.5;
    float live_lum  = as_seen(bright_of(ms.light));

    float3 alb_lin_safe = max(pow(saturate(ms.albedo_srgb), 2.2), float3(0.05));
    float irrad_lum = as_seen(bright_of(ms.light / alb_lin_safe));

    float sun_back = saturate(dot(sun_dir, normalize(picture.middle.xyz)));
    float3 cross_dir = normalize(picture.right.xyz * 0.85 + float3(0.0, 0.0, 0.52));
    float cross_lit  = dot(n_macro, cross_dir) * 0.5 + 0.5;
    float cross_mid  = dot(n_mid, cross_dir) * 0.5 + 0.5;

    float shadow_vis = smoothstep(0.015, 0.22, ms.share);
    float sun_face_macro = smoothstep(-0.04, 0.46, ndl_macro);
    float sun_face_mid   = smoothstep(-0.04, 0.46, ndl_mid);
    float direct_macro = sun_face_macro * lerp(0.10, 1.0, shadow_vis);
    float direct_mid   = sun_face_mid   * lerp(0.10, 1.0, shadow_vis);

    float key_side = lerp(direct_macro, saturate(direct_macro * 0.42 + cross_lit * 0.82), sun_back * 0.82);
    float mid_side = lerp(direct_mid,   saturate(direct_mid   * 0.42 + cross_mid * 0.82), sun_back * 0.82);

    float lit_macro;
    if (picture.sun.w < 0.5)
    {
        lit_macro = saturate(0.58 * irrad_lum + 0.28 * shadow_vis + 0.14 * up_hemi);
    }
    else
    {
        float irrad_tone = smoothstep(0.18, 0.85, irrad_lum) * lerp(0.25, 1.0, shadow_vis);
        lit_macro = saturate(0.64 * key_side + 0.26 * irrad_tone + 0.10 * up_hemi);
    }

    float ndotv = abs(dot(n_macro, -way));
    float rim_turn = pow(saturate(1.0 - ndotv), 1.15) * lerp(0.28, 1.0, sun_back);

    // When `paint` > 0 (models painted by `rendom paint model` or painted foliage cards), let the
    // model's own painted brush strokes and tone steps come through cleanly instead of flattening them.
    float paint_keep = saturate(filmValue(LOOK_PAINT));
    float3 alb_raw_srgb = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);
    float3 alb_srgb = lerp(ms.albedo_srgb, alb_raw_srgb, paint_keep);
    float alb_val_raw = bright_of(alb_srgb);
    float alb_val_stepped = outdoor_air > 0.5
        ? lerp(alb_val_raw, gouache_step(alb_val_raw, 3.0, 0.10), 0.82)
        : alb_val_raw;
    float alb_val = lerp(alb_val_stepped, alb_val_raw, paint_keep);
    float alb_max = max(alb_srgb.r, max(alb_srgb.g, alb_srgb.b));
    float alb_min = min(alb_srgb.r, min(alb_srgb.g, alb_srgb.b));
    float alb_sat = (alb_max - alb_min) / max(alb_max, 1e-3);

    float dark_mat = (1.0 - smoothstep(0.14, 0.42, alb_val)) * (1.0 - 0.82 * paint_keep);
    float far_air  = lerp(far_air_warm, far_air_dark, dark_mat);

    float steps_main = lerp(3.0, 4.0, dark_mat * (1.0 - far_air));
    float raw_s = dark_mat > 0.5
        ? saturate(lit_macro * 0.58 + rim_turn * 0.62 * (1.0 - near_anchor) * (1.0 - far_air))
        : saturate(lit_macro);

    // Uneven organic edge break strictly along shadow terminators (long calm swooping stretches between uneven breaks!).
    float shadow_term_gate = smoothstep(0.06, 0.24, raw_s) * (1.0 - smoothstep(0.50, 0.70, raw_s));
    float calm_env = smoothstep(0.32, 0.78, stroke_huge);
    float edge_break = stroke_med * (0.018 * shadow_term_gate * calm_env) + stroke_huge * 0.007 * shadow_term_gate;

    float step_soft = dark_mat > 0.5 ? 0.028 : 0.048;
    float q_macro = gouache_step(raw_s + edge_break, steps_main, step_soft);

    float slope_diff = clamp(mid_side - key_side, -0.28, 0.28);
    float slope_stroke = is_slope ? stroke_huge * 0.14 : stroke_varied * 0.08;
    float q_mid_split = gouache_step(saturate(0.5 + slope_diff * 1.35 + slope_stroke), 2.0, 0.12) - 0.5;
    float q = saturate(q_macro + q_mid_split * (is_slope ? 0.14 : 0.08) * (1.0 - abs(2.0 * q_macro - 1.0)));

    float3 neutral_lit = lerp(pal_light_tint * 0.92, alb_srgb * pal_light_tint, 0.72);
    float3 mat_lit     = lerp(neutral_lit, alb_srgb * pal_light_tint, smoothstep(0.08, 0.35, alb_sat));
    float target_lit_v = lerp(0.38, 0.97, saturate(alb_val * 1.05));
    float cur_lit_v    = max(bright_of(mat_lit), 1e-3);
    float3 mat_lit_norm = saturate(mat_lit * (target_lit_v / cur_lit_v));
    float3 mat_lit_painted = saturate(alb_srgb * lerp(float3(1.0), pal_light_tint, 0.70) * 1.08);
    mat_lit = lerp(mat_lit_norm, mat_lit_painted, paint_keep * 0.90);

    float3 mat_shd = alb_srgb * pal_shadow_tint;
    float target_shd_v = lerp(0.14, 0.44, saturate(alb_val));
    float cur_shd_v    = max(bright_of(mat_shd), 1e-3);
    float3 mat_shd_norm = lerp(pal_dark_shd * 1.35, mat_shd * (target_shd_v / cur_shd_v), 0.76);
    float3 mat_shd_painted = saturate(alb_srgb * lerp(float3(0.55), pal_shadow_tint, 0.76) * 0.76);
    mat_shd = lerp(mat_shd_norm, mat_shd_painted, paint_keep * 0.90);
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

    // Broad, soft, curved near-tone sweeps on lit slopes (few and large, close to own tone — zero pale flecks or hatch!).
    float proc_stroke_scale = 1.0 - 0.85 * paint_keep;
    float lit_plane = smoothstep(0.58, 0.92, q) * (1.0 - dark_mat) * proc_stroke_scale;
    if (lit_plane > 0.01)
    {
        float broad_wave = gouache_step(saturate(0.50 + 0.48 * stroke_huge + 0.24 * stroke_med), 2.0, 0.28) - 0.5;
        float3 lit_hi = lerp(col, saturate(col * 1.08 + pal_light_tint * 0.045), 0.78);
        float3 lit_lo = lerp(col, col * 0.915, 0.78);
        float3 swept = broad_wave >= 0.0 ? lerp(col, lit_hi, broad_wave * 2.0) : lerp(col, lit_lo, -broad_wave * 2.0);
        col = lerp(col, swept, lit_plane * 0.88);
    }
    // Cooler second sky-fill tone inside shadow planes.
    float shd_plane = 1.0 - smoothstep(0.08, 0.42, q);
    if (shd_plane > 0.01)
    {
        float cool_fill = gouache_step(saturate(0.32 + 0.36 * up_hemi + 0.34 * stroke_huge), 2.0, 0.22);
        float3 shd_cool = lerp(col, lerp(col, pal_shadow_tint * max(bright_of(col) * 1.45, 0.24), 0.55), 0.65);
        col = lerp(col, shd_cool, shd_plane * cool_fill * 0.52);
    }

    // Foreground framing anchor deepens dark/shadowed framing silhouettes only (never darkens sunlit sand!).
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
        float q_far = gouache_step(saturate(far_lit + edge_break * 0.75), 2.0, 0.036);
        q_far = saturate(q_far + q_mid_split * 0.14 * (1.0 - abs(2.0 * q_far - 1.0)));

        float3 indoor_shd = lerp(pal_dark_shd * 2.2, pal_shadow_tint * 0.52, 0.5);
        float3 indoor_lit = lerp(pal_shadow_tint * 0.95, pal_light_tint * 0.76, 0.5);
        float3 air_shd = lerp(indoor_shd, pal_air_shd, outdoor_air);
        float3 air_mid = lerp(lerp(indoor_shd, indoor_lit, 0.5), pal_air_mid, outdoor_air);
        float3 air_lit = lerp(indoor_lit, pal_air_lit, outdoor_air);
        float3 dark_far_col = q_far < 0.5
            ? lerp(air_shd, air_mid, q_far * 2.0)
            : lerp(air_mid, air_lit, (q_far - 0.5) * 2.0);

        float col_luma = bright_of(col);
        float3 desat = lerp(col, float3(col_luma), 0.22);
        float3 own_far_col = lerp(desat * 0.88 + sky_low * 0.12, sky_low, 0.28 * outdoor_air);

        float3 far_col = lerp(own_far_col, dark_far_col, dark_mat);
        float air_strength = lerp(0.24, lerp(0.58, 0.94, dark_mat), outdoor_air) * far_air;
        col = lerp(col, far_col, air_strength);

        float horizon_veil = smoothstep(3.8, 6.2, d_rel) * outdoor_air * lerp(0.26, 0.42, dark_mat);
        float3 horizon_col = lerp(sky_low, pal_air_lit, dark_mat * 0.75);
        col = lerp(col, horizon_col, horizon_veil);
    }

    // Subtle broad tonal brush life inside planes with calm quiet areas (no thin scratches!).
    float brush_step = gouache_step(0.5 + 0.42 * stroke_varied, 2.0, 0.24) - 0.5;
    float brush_amp  = lerp(0.25, 0.85, brush_active) * proc_stroke_scale;
    float3 warm_lift = (pal_light_tint - 0.5) * 0.048;
    float3 cool_dip  = (pal_shadow_tint - 1.0) * 0.036;
#if HAS_PAINT_LAYER
    // Dial down procedural shader strokes where a baked surface paint layer carries the brushwork.
    col += (brush_step * brush_amp * (brush_step > 0.0 ? warm_lift : cool_dip)) * 0.12;
    col = apply_world_strokes(p, part, saturate(col), q);
#else
    col += brush_step * brush_amp * (brush_step > 0.0 ? warm_lift : cool_dip);
#endif

    if (part.emissive)
    {
        float3 glow_hue = part.light / max(max(part.light.r, max(part.light.g, part.light.b)), 1e-4);
        float3 glow_col = lerp(filmValue3(LOOK_GLARE), pow(saturate(glow_hue), 1.0 / 2.2), 0.42);
        col = lerp(col, glow_col, 0.90);
    }

    return saturate(paint_air_gouache(p, part, way, col));
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));

#if FAST_STYLE
    float3 col = shade_part(p, picturePart(p, 0), way);
#else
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
#endif

    float line_px = filmValue(LOOK_LINE);
    if (line_px > 0.0)
    {
        Edges e = pictureEdges(p);
        float far_line = max(picture.focus * 2.5, 6.0);
        float major = smoothstep(1.2, 2.8, e.jump);
        float line_w = pen(e, line_px, far_line, 0.0, 0.0, 0.35) * major;
        float edge_ink = stroke_ink(line_w, e.outline);
        col = lerp(col, filmValue3(LOOK_DARK_SHD) * 0.85, edge_ink * 0.42);
    }

    float tooth = paper_tooth_2d(float2(pixel));
    col *= 1.0 + 0.044 * filmValue(LOOK_GRAIN) * tooth;
    float2 uv = (float2(pixel) + 0.5) / float2(picture.size);
    float2 qv = uv - 0.5;
    float vig = 1.0 - 0.065 * dot(qv, qv);
    return saturate(col * vig);
}
