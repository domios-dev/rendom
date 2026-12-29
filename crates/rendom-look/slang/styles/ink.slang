// General Sumi-e Ink & One Accent Look (built-in `ink`, `ink_indigo`, `ink_sepia`):
// - Palette-separated: ALL colours come from `film.picture_values` (`paper`, `wash`, `ink`, `accent`).
// - Warm bare rice paper is the light; sky holds broad world-locked pale diluted-ink storm/wind sweeps.
// - Water = bare paper + a few long uneven dry grey-ink sweeps + soft diluted-ink reflection (zero red dashes).
// - Light step comes strictly from broad form (`n_macro` & macro albedo) with full-res shadow borders:
//   calm flat walls/floors (zero scattered dark dabs) and monumental rock/snow planes (zero camouflage holes).
// - Fog = bare warm rice paper eating ink from below with soft torn wind-drifting wash edge.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

float ink_step(float x, float steps, float edge_soft)
{
    float s = saturate(x) * steps;
    float idx = floor(s);
    float f = frac(s);
    float k = smoothstep(0.5 - edge_soft, 0.5 + edge_soft, f);
    return saturate((idx + k) / steps);
}

// Fast 2D paper tooth (sheet-locked, 2-octave value noise -> ~3x faster than 3D gradient noise at 4K).
float ink_hash2(int2 p, uint salt)
{
    uint h = uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ salt * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00ffffffu) * (2.0 / 16777215.0) - 1.0;
}
float ink_noise2(float2 p, uint salt)
{
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = ink_hash2(i, salt);
    float b = ink_hash2(i + int2(1, 0), salt);
    float c = ink_hash2(i + int2(0, 1), salt);
    float d = ink_hash2(i + int2(1, 1), salt);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}
float3 rice_paper(float2 pixel)
{
    float3 base = filmValue3(LOOK_PAPER);
    float2 p = pixel / max(picture.unit, 0.25);
    float tooth = 0.72 * ink_noise2(p * (1.0 / 4.8), 7001u)
                + 0.48 * ink_noise2(p * (1.0 / 2.2) + float2(13.7, 5.1), 7002u)
                + 0.34 * ink_noise2(float2(p.x * (1.0 / 36.0), p.y * (1.0 / 28.0)), 7003u);
    float fiber = ink_noise2(float2(p.x * (1.0 / 52.0), p.y * (1.0 / 8.0)), 7103u) * 0.015;
    float g = filmValue(LOOK_GRAIN);
    return saturate(base * (1.0 + (0.026 * tooth + fiber) * g));
}

// World-locked sweeping calligraphic brush strokes (steady screen size, single-octave fast path).
float feibai_strokes(float3 home, float3 n_ref, float depth, float px_width, float stretch, bool down_slope, uint salt)
{
    float size = max(px_width * picture.pixel * depth, 1e-4);
    float3 up_ref = abs(n_ref.z) < 0.92 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 t_u = normalize(cross(up_ref, n_ref));
    float3 t_v = normalize(cross(n_ref, t_u));
    float u = dot(home, t_u);
    float v = dot(home, t_v);
    float w_n = dot(home, n_ref);
    float bend = sin(u * (0.28 / max(size, 0.05)) + v * (0.18 / max(size, 0.05))) * 0.28 * size;
    float3 p = down_slope
        ? float3(u + bend, v / stretch, w_n * 1.5)
        : float3(u / stretch, v + bend, w_n * 1.5);
    float octave = log2(size);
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

// Quiet bare paper sky with 3-5 broad, soft diluted pale-grey ink sweeps (world-ray locked).
float3 ink_sky(float3 dir, float3 paper_col, float3 wash_col)
{
    float3 wind_dir = float3(dir.x * 0.72 + dir.z * 0.68, dir.y, dir.z * 0.78 - dir.x * 0.32);
    float sweep_broad = strokes_sky(wind_dir, 260.0, 41);
    float sweep_long  = strokes_sky(float3(wind_dir.x * 0.42, wind_dir.y * 0.42, wind_dir.z * 1.9), 115.0, 59);
    float height_mask = smoothstep(0.06, 0.34, dir.z) * (1.0 - smoothstep(0.68, 0.92, dir.z));
    float mass_patch  = smoothstep(0.08, 0.62, sweep_broad) * height_mask;
    float streak_wisp = smoothstep(0.22, 0.72, sweep_long) * smoothstep(0.04, 0.28, dir.z) * smoothstep(-0.15, 0.45, sweep_broad);
    float pale_wash = saturate(mass_patch * 0.13 + streak_wisp * 0.09);
    return lerp(paper_col, wash_col, pale_wash);
}

// Fast directional bristle streaks overstepping ONLY select bold dark silhouettes (cheap early-out, zero pepper dots).
float silhouette_overstep_ink(int2 p, float focus_m)
{
    static const float2 PROBE6[6] = {
        float2(0.0, 1.0), float2(0.866, 0.5), float2(-0.866, 0.5),
        float2(0.0, -1.0), float2(0.866, -0.5), float2(-0.866, -0.5)
    };
    float max_reach = clamp(18.0 * picture.unit, 6.0, 26.0);

    int2 hit_q = int2(0);
    float best_d = 1e9;
    bool found = false;
    [unroll]
    for (uint i = 0; i < 6; ++i)
    {
        int2 q1 = p + int2(round(PROBE6[i] * (max_reach * 0.45)));
        if (pictureObject(q1) != 0u) { best_d = max_reach * 0.45; hit_q = q1; found = true; break; }
        int2 q2 = p + int2(round(PROBE6[i] * max_reach));
        if (pictureObject(q2) != 0u) { best_d = max_reach; hit_q = q2; found = true; }
    }
    if (!found) return 0.0;

    Part edge_part = picturePart(hit_q, 0);
    if (edge_part.cover <= 0.0 || edge_part.object == 0 || edge_part.water) return 0.0;
    if (edge_part.depth / max(focus_m, 0.05) > 1.35) return 0.0;

    float alb_v = bright_of(pow(saturate(max(edge_part.albedo, float3(0.0))), 1.0 / 2.2));
    float dark_w = 1.0 - smoothstep(0.18, 0.52, alb_v);
    if (dark_w <= 0.02) return 0.0;

    float3 n_edge = normalize(edge_part.normal + 1e-6);
    float sparse_env = smoothstep(0.26, 0.76, feibai_strokes(edge_part.home, n_edge, edge_part.depth, 175.0, 3.0, false, 163));
    if (sparse_env <= 0.01) return 0.0;

    float bristle = feibai_strokes(edge_part.home, n_edge, edge_part.depth, 14.0, 9.5, false, 131);
    float norm_d = saturate(best_d / max_reach);
    float reach_here = sparse_env * smoothstep(0.05, 0.68, bristle);
    float ink = smoothstep(reach_here + 0.08, reach_here - 0.16, norm_d) * smoothstep(0.10, 0.42, bristle);
    return saturate(ink * (1.0 - 0.45 * norm_d) * dark_w * 0.88);
}

// Calm bare-paper water (`part.water` ONLY): zero red dashes! Long uneven dry grey sweeps + soft island reflection.
float3 ink_water(int2 p, Part part, float3 way, float3 paper_col)
{
    float3 ink_col  = filmValue3(LOOK_INK);
    float3 wash_col = filmValue3(LOOK_WASH);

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
    float raw_lum = as_seen(bright_of(lin));

    float px_m = max(picture.pixel * part.depth, 1e-3);
    // Smooth soft-knee foreshortening + steady camera axes (never per-pixel radial `way.xy` or hard
    // `lean` clamp, which previously formed curved horizontal lines across grazing sea planes!).
    float lean = 1.0 + 7.5 * (1.0 - exp(-0.14 / max(abs(dot(part.normal, way)), 0.04)));
    float2 cam_xy = length(picture.middle.xy) > 1e-4 ? normalize(picture.middle.xy) : float2(0.0, 1.0);
    float2 right_xy = float2(cam_xy.y, -cam_xy.x);
    float2 w_uv = float2(dot(part.home.xy, right_xy), dot(part.home.xy, cam_xy));

    // Raised upper threshold (`0.84`) lets dark island silhouettes read effortlessly on bright backlit sea.
    float refl_dark = (1.0 - smoothstep(0.18, 0.84, raw_lum)) * (1.0 - smoothstep(1.8, 5.2, d_rel));
    float soft_wave = strokes_flat(w_uv, float2(px_m * 240.0, px_m * 26.0 * lean), 91);
    float refl_wash = saturate(refl_dark * lerp(0.28, 0.54, smoothstep(-0.25, 0.55, soft_wave)));
    float3 col = lerp(paper_col, wash_col, refl_wash);

    float sweep_env  = smoothstep(0.24, 0.76, strokes_flat(w_uv, float2(px_m * 420.0, px_m * 62.0 * lean), 73));
    float long_sweep = strokes_flat(w_uv, float2(px_m * 310.0, px_m * 16.0 * lean), 83);
    float dry_grey   = smoothstep(0.22, 0.68, long_sweep) * sweep_env * (1.0 - smoothstep(1.6, 4.8, d_rel));
    col = lerp(col, lerp(wash_col, ink_col, 0.35), dry_grey * 0.42);

    return saturate(col);
}

float3 shade_part(int2 p, Part part, float3 way, float3 paper_col)
{
    float focus_m = max(picture.focus, 0.05);
    float3 ink_col    = filmValue3(LOOK_INK);
    float3 wash_col   = filmValue3(LOOK_WASH);
    float3 accent_col = filmValue3(LOOK_ACCENT);

    if (part.object == 0)
    {
        float3 sky_col = ink_sky(part.home, paper_col, wash_col);
        float over_ink = silhouette_overstep_ink(p, focus_m);
        return lerp(sky_col, ink_col, over_ink);
    }
    if (part.water) return ink_water(p, part, way, paper_col);

    // Broad form normal & flattened macro albedo (quarter-res bilateral + full-res shadow borders).
    MacroInfo ms   = pictureMacro(p, part);
    float3 n_raw   = normalize(part.normal + 1e-6);
    float3 n_macro = ms.normal;

    float d_rel       = max(part.depth, 0.01) / focus_m;
    float outdoor_air = smoothstep(8.0, 45.0, focus_m);
    float near_anchor = (1.0 - smoothstep(0.15, 0.30, d_rel)) * smoothstep(4.0, 25.0, focus_m);
    float far_air     = smoothstep(1.50, 2.50, d_rel);

    // Broad sweeping calligraphic washes (single-octave -> calm flat walls & zero pepper/holes).
    bool is_slope    = outdoor_air > 0.5 && abs(n_macro.z) > 0.25 && abs(n_macro.z) < 0.88;
    float sweep_big  = feibai_strokes(part.home, n_macro, part.depth, 240.0, 2.8, is_slope, 53);
    float sweep_med  = feibai_strokes(part.home, n_macro, part.depth, 110.0, 3.6, is_slope, 11);
    float active     = smoothstep(0.10, 0.65, sweep_big);

    // Light step strictly from broad macro normal + full-resolution shadow border (zero camouflage!).
    float3 sun_dir   = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.62, -0.31, 0.72));
    float ndl_macro  = dot(n_macro, sun_dir);
    float up_hemi    = n_macro.z * 0.5 + 0.5;
    float3 alb_lin_safe = max(pow(saturate(ms.albedo_srgb), 2.2), float3(0.05));
    float irrad_lum  = as_seen(bright_of(ms.light / alb_lin_safe));

    float sun_back   = saturate(dot(sun_dir, normalize(picture.middle.xyz)));
    float3 cross_dir = normalize(picture.right.xyz * 0.85 + float3(0.0, 0.0, 0.52));
    float cross_lit  = dot(n_macro, cross_dir) * 0.5 + 0.5;

    float shadow_vis   = smoothstep(0.015, 0.22, ms.share);
    float direct_macro = smoothstep(-0.04, 0.46, ndl_macro) * lerp(0.12, 1.0, shadow_vis);
    float key_side     = lerp(direct_macro, saturate(direct_macro * 0.40 + cross_lit * 0.82), sun_back * 0.82);

    float lit_macro = picture.sun.w < 0.5
        ? saturate(0.58 * irrad_lum + 0.28 * shadow_vis + 0.14 * up_hemi)
        : saturate(0.68 * key_side + 0.22 * shadow_vis + 0.10 * up_hemi);

    float ndotv = abs(dot(n_macro, -way));
    float rim_turn = pow(saturate(1.0 - ndotv), 1.15) * lerp(0.28, 1.0, sun_back);

    float paint_keep = saturate(filmValue(LOOK_PAINT));
    float3 alb_raw_srgb = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);
    float3 alb_srgb = lerp(ms.albedo_srgb, alb_raw_srgb, paint_keep);
    float alb_val_raw = bright_of(alb_srgb);
    float alb_val_stepped = outdoor_air > 0.5
        ? lerp(alb_val_raw, ink_step(alb_val_raw, 3.0, 0.10), 0.78)
        : alb_val_raw;
    float alb_val = lerp(alb_val_stepped, alb_val_raw, paint_keep);
    float alb_max = max(alb_srgb.r, max(alb_srgb.g, alb_srgb.b));
    float alb_min = min(alb_srgb.r, min(alb_srgb.g, alb_srgb.b));
    float alb_sat = (alb_max - alb_min) / max(alb_max, 1e-3);
    float dark_mat = 1.0 - smoothstep(0.14, 0.44, alb_val);

    // THE ONE ACCENT COLOUR: strictly on true red/crimson focal subjects (scarf/cloak) or emitters
    // (never brown bark or yellow foliage, where green is close to red!).
    float red_dom = alb_srgb.r - max(alb_srgb.g, alb_srgb.b);
    float is_warm_accent = smoothstep(0.38, 0.60, alb_sat) * smoothstep(0.09, 0.22, red_dom);
    if (part.emissive) is_warm_accent = max(is_warm_accent, 0.92);

    float ink_dark_mat   = 1.0 - saturate(lit_macro * 0.42 + rim_turn * 0.58 * (1.0 - near_anchor));
    // Drive bright/neutral wall & floor ink steps strictly from broad form lighting (`lit_macro`),
    // so small stone/plaster albedo stains never flip isolated dark dabs on flat walls or floors!
    float ink_bright_mat = lerp(0.58, 0.0, saturate(lit_macro * 1.15));
    float ink_load       = lerp(ink_bright_mat, lerp(0.32, 1.0, ink_dark_mat), dark_mat);

    if (near_anchor > 0.001 && dark_mat > 0.5)
    {
        float rock_sweep = smoothstep(0.35, 0.78, sweep_med) * smoothstep(0.2, 0.8, abs(n_macro.z));
        ink_load = lerp(ink_load, saturate(0.95 - 0.36 * rock_sweep), near_anchor * 0.88);
    }

    // Far landscape (shan-shui): raised floor (`0.16`) keeps sunlit far mesas bonded to their silhouette outlines!
    if (far_air > 0.001)
    {
        float hill_shd = 1.0 - saturate((key_side - 0.14) * 1.50 + 0.14 * shadow_vis);
        float wash_steps = ink_step(hill_shd, 3.0, 0.09);
        float mist_fade = 1.0 - smoothstep(2.6, 5.4, d_rel) * 0.45;
        float far_ink = saturate(lerp(0.16, 0.58, wash_steps) * mist_fade);
        ink_load = lerp(ink_load, far_ink, far_air * lerp(0.28, 0.94, outdoor_air));
    }

    // Quantize strictly on clean broad form `ink_load` (NEVER letting noise or small wall stains flip
    // flat walls/floors into dark dabs or punch white holes inside dark mountain rock planes!).
    float wash_q = ink_step(ink_load, 4.0, 0.08);
    float alb_gentle = (0.55 - alb_val) * lerp(0.14, 0.48, paint_keep) * (1.0 - dark_mat) * (1.0 - far_air);
    float broad_mod = (sweep_big * 0.042 + sweep_med * 0.022 * active) * (1.0 - far_air * 0.65) * (1.0 - 0.85 * paint_keep);
    float ink_final = saturate(wash_q + alb_gentle + broad_mod * smoothstep(0.08, 0.28, wash_q) * (1.0 - smoothstep(0.84, 0.98, wash_q)));

    float3 col = ink_final < 0.52
        ? lerp(paper_col, wash_col, ink_final / 0.52)
        : lerp(wash_col, ink_col, (ink_final - 0.52) / 0.48);

    if (is_warm_accent > 0.05)
    {
        float accent_tone = ink_step(saturate(0.35 + 0.65 * lit_macro), 2.0, 0.08);
        float3 red_shd = lerp(ink_col, accent_col, 0.62);
        float3 red_lit = lerp(accent_col, paper_col, part.emissive ? 0.38 : 0.08);
        float3 red_col = lerp(red_shd, red_lit, accent_tone);
        col = lerp(col, red_col, is_warm_accent * 0.94);
    }

    return saturate(col);
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    float3 paper_col = rice_paper(float2(pixel));

#if FAST_STYLE
    Part p0 = picturePart(p, 0);
    float3 col = shade_part(p, p0, way, paper_col);
    float d_rel = p0.object == 0 ? 10.0 : p0.depth / max(picture.focus, 0.05);
#else
    float3 col = float3(0.0);
    float w_all = 0.0;
    float d_rel = 10.0;
    for (uint i = 0; i < PICTURE_PARTS; ++i)
    {
        Part part = picturePart(p, i);
        if (part.cover <= 0.0) continue;
        col += part.cover * shade_part(p, part, way, paper_col);
        if (i == 0 && part.object != 0) d_rel = part.depth / max(picture.focus, 0.05);
        w_all += part.cover;
    }
    if (w_all > 0.0) col /= w_all;
#endif

    // Expressive calligraphic sumi ink outline (softened in far distance so distant mesas bond cleanly to their fill).
    float line_px = filmValue(LOOK_LINE);
    if (line_px > 0.0)
    {
        Edges e = pictureEdges(p);
        float far_line = max(picture.focus * 2.2, 5.0);
        float hand = e.outline < NO_EDGE ? strokes(near_side(e), way, 55.0, 23) : 0.0;
        float line_w = pen(e, line_px, far_line, hand, 0.60, 0.35);
        float ink_line = stroke_ink(line_w, e.outline);
        float crease_w = pen(e, line_px * 0.5, far_line * 0.7, hand, 0.40, 0.22) * (1.0 - smoothstep(0.15, 0.4, e.grid));
        float ink_crease = stroke_ink(crease_w, e.crease) * 0.36;
        float line_a = max(ink_line, ink_crease);
        float3 line_col = lerp(filmValue3(LOOK_INK), filmValue3(LOOK_WASH), smoothstep(1.5, 3.2, e.depth / max(picture.focus, 0.05)) * 0.65);
        col = lerp(col, line_col, line_a * 0.82);
    }

    // Ink fog: bare warm rice paper eating the ink from below with soft torn wind-drifting wash edges.
    float4 air = pictureAir(p);
    float raw_cov = saturate(1.0 - air.a);
    float air_bright = bright_of(max(air.rgb, float3(0.0)));
    if (raw_cov > 0.012 || air_bright > 0.008)
    {
        float air_vis = saturate(as_seen(air_bright * 2.5));
        float eff_cov = saturate(max(pow(raw_cov, 0.56), air_vis * 0.96 * smoothstep(0.012, 0.15, raw_cov)));
        if (eff_cov > 0.03)
        {
            bool is_sky = d_rel > 9.5;
            float fog_d = is_sky ? clamp(240.0 / max(abs(way.z), 0.14), 160.0, 1200.0) : clamp(d_rel * max(picture.focus, 8.0) * 0.60, 14.0, 320.0);
            float3 fog_pos = picture.cam_pos.xyz + way * fog_d - picture.wind.xyz * picture.time;
            float scale_m = max(picture.pixel * fog_d * 110.0, 0.5);
            float wisp = smooth_noise(float3(fog_pos.x / (scale_m * 3.0), fog_pos.y / scale_m, fog_pos.z / (scale_m * 0.7)), 541u).height;
            float cov_s = saturate(eff_cov + 0.16 * wisp * smoothstep(0.04, 0.32, eff_cov));
            // Keep gentle distant haze translucent so far spires remain readable while thick valley mist
            // banks cleanly eat the hollow back to warm rice paper!
            float wash_cov = smoothstep(0.20, 0.90, cov_s) * 0.92;
            if (is_sky)
            {
                col = lerp(col, lerp(paper_col, filmValue3(LOOK_WASH), 0.22), wash_cov * 0.45);
            }
            else
            {
                float3 mist_paper = lerp(paper_col, filmValue3(LOOK_WASH), 0.06 * (1.0 - wash_cov));
                col = lerp(col, mist_paper, wash_cov);
            }
        }
    }

    float2 uv = (float2(pixel) + 0.5) / float2(picture.size);
    float2 qv = uv - 0.5;
    float vig = 1.0 - 0.055 * dot(qv, qv);
    return saturate(col * vig);
}
