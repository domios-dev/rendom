// General Sumi-e Ink & One Accent Look (built-in `ink`, `ink_indigo`, `ink_sepia`):
// - Palette-separated: ALL colours come from `film.picture_values` (`paper`, `wash`, `ink`, `accent`,
//   plus optional world-space second-palette wave `wave_radius`, `wave_origin`, `wave_edge`, `wave_*`).
// - Warm bare rice paper is the light; sky holds broad world-locked pale diluted-ink wind sweeps.
// - Water = bare paper + long uneven dry grey-ink sweeps + soft diluted-ink reflection.
// - Monumental 3D rock & form planes decided strictly from broad world-space form (`pictureInkMacro`
//   with world-fixed key/raking light and real 3D sky irradiance — never camera-locked rims), so planes
//   turn round the 3D form steadily across wide camera arcs. Borders are clean torn brush edges or
//   world-locked dry-brush bristle streaks along the form, with sparse geometric fissures as accents.
// - Optional world-space paint wave (`wave_radius > 0`): spreads from `wave_origin` with a torn
//   world-fixed brush front and sparse splashes ahead of it; off by default (bit-for-bit identical).
// - Fog = bare warm rice paper eating ink from below with soft torn wind-drifting wash edge.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

float ink_step_crisp(float x, float steps, float edge_soft)
{
    float s = saturate(x) * steps;
    float idx = floor(s);
    float f = frac(s);
    float k = smoothstep(0.5 - edge_soft, 0.5 + edge_soft, f);
    return saturate((idx + k) / steps);
}

// Fast 2D paper tooth (sheet-locked, 2-octave value noise).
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
float ink_paper_grain(float2 pixel)
{
    float2 p = pixel / max(picture.unit, 0.25);
    float2 r1 = float2(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80);
    float2 r2 = float2(p.x * 0.53 + p.y * 0.85, -p.x * 0.85 + p.y * 0.53);
    float tooth = 0.55 * ink_noise2(r1 * (1.0 / 18.0), 7001u)
                + 0.45 * ink_noise2(r2 * (1.0 / 42.0) + float2(13.7, 5.1), 7003u);
    float fiber = ink_noise2(float2(p.x * (1.0 / 72.0), p.y * (1.0 / 14.0)), 7103u) * 0.008;
    return 1.0 + (0.011 * tooth + fiber) * filmValue(LOOK_GRAIN);
}

// Pure world-axis calligraphic brush noise (zero normal-rotation lever-arm distortion -> zero contour whorls!).
// Steady screen size via log2 octave blending, 100% world-locked in camera motion.
float ink_world_brush(float3 home, float depth, float px_width, float stretch, bool vertical, uint salt)
{
    float size = max(px_width * picture.pixel * depth, 1e-4);
    float bend = sin(home.z * (0.24 / max(size, 0.05)) + (home.x + home.y) * (0.14 / max(size, 0.05))) * 0.22 * size;
    float3 p = vertical
        ? float3(home.x + bend, home.y - bend * 0.7, home.z / stretch)
        : float3((home.x + bend) / stretch, (home.y - bend * 0.7) / stretch, home.z * 1.4);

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

// World-space second-palette paint wave (off by default when `wave_radius <= 0` -> bit-for-bit identical!).
// Uses a purely angular broad surge + Lipschitz-bounded world-fixed torn edge so the front is ALWAYS ONE
// single connected torn living brush edge with ONE thin light crest line (zero detached loops or worms),
// plus sparse paint splashes strictly close to the advancing front.
float2 ink_wave_field(float3 world_pos)
{
    float wave_r = filmValue(LOOK_WAVE_RADIUS);
    if (wave_r <= 0.0) return float2(0.0, 0.0);

    float3 origin = filmValue3(LOOK_WAVE_ORIGIN);
    float3 delta  = world_pos - origin;
    float d_orig  = length(delta);
    float base_ew = max(filmValue(LOOK_WAVE_EDGE), 0.1);
    float ew = base_ew * (0.45 + 0.55 * clamp(d_orig / max(picture.focus, 1.0), 0.25, 1.8));

    // Fast world-space early outs.
    if (d_orig > wave_r + ew * 1.8) return float2(0.0, 0.0);
    if (d_orig < wave_r - ew * 1.0) return float2(1.0, 0.0);

    // Purely angular broad organic surge (zero radial derivative -> cannot fold back into detached loops).
    float3 dir_w  = delta / max(d_orig, 1e-4);
    float n_broad = smooth_noise(dir_w * 4.2, 811u).height;
    // World-fixed torn brush edge with strictly bounded slope (|grad| < 0.20 -> connected & monotonic).
    float n_torn  = smooth_noise(float3(world_pos.x / max(ew * 0.95, 0.05),
                                        world_pos.y / max(ew * 0.95, 0.05),
                                        world_pos.z / max(ew * 1.45, 0.05)), 823u).height;
    float sdf = d_orig - wave_r + (n_broad * 0.48 + n_torn * 0.18) * ew;
    if (sdf <= 0.0) return float2(1.0, 0.0);

    // ONE crisp, continuous thin light line right along the leading edge of the torn brush front.
    float rim_w = ew * (0.065 + 0.03 * saturate(n_torn + 0.5));
    if (sdf < rim_w) return float2(0.0, 1.0);

    // Sparse clean paint splashes strictly close to the advancing front (painted ink, never a pale loop or crumb).
    if (sdf > rim_w * 1.4 && sdf < ew * 0.65)
    {
        float ahead = (sdf - rim_w * 1.4) / max(ew * 0.65 - rim_w * 1.4, 0.05);
        float spl_env  = smooth_noise(dir_w * 13.0 + float3(1.7, 4.3, 2.1), 857u).height;
        float spl_drop = smooth_noise(world_pos / max(ew * 0.30, 0.03) + float3(3.1, 7.4, 1.9), 863u).height;
        if (spl_env > 0.24 && spl_drop > (0.42 + 0.30 * ahead)) return float2(1.0, 0.0);
    }
    return float2(0.0, 0.0);
}

// Quiet bare paper sky with 3-5 broad, soft diluted pale-grey ink sweeps (world-ray locked).
// When the paint wave expands, upper sky stays warm paper while a gentle breath of `wave_sky` tints the horizon.
float3 ink_sky(float3 dir, float3 paper_col, float3 wash_col)
{
    float3 sky_paper = paper_col;
    float3 sky_wash  = wash_col;
    float wave_r = filmValue(LOOK_WAVE_RADIUS);
    if (wave_r > 0.0)
    {
        float focus_m = max(picture.focus, 1.0);
        float sky_prog = smoothstep(0.35 * focus_m, 1.85 * focus_m, wave_r);
        float horiz_breath = (1.0 - smoothstep(0.01, 0.26, max(dir.z, 0.0))) * sky_prog;
        sky_paper = lerp(paper_col, filmValue3(LOOK_WAVE_PAPER), sky_prog * 0.65);
        sky_paper = lerp(sky_paper, filmValue3(LOOK_WAVE_SKY), horiz_breath * 0.55);
        sky_wash  = lerp(wash_col, filmValue3(LOOK_WAVE_WASH), sky_prog * 0.40);
    }

    float3 wind_dir = float3(dir.x * 0.72 + dir.z * 0.68, dir.y, dir.z * 0.78 - dir.x * 0.32);
    float sweep_broad = strokes_sky(wind_dir, 260.0, 41);
    float sweep_long  = strokes_sky(float3(wind_dir.x * 0.42, wind_dir.y * 0.42, wind_dir.z * 1.9), 115.0, 59);
    float height_mask = smoothstep(0.06, 0.34, dir.z) * (1.0 - smoothstep(0.68, 0.92, dir.z));
    float mass_patch  = smoothstep(0.08, 0.62, sweep_broad) * height_mask;
    float streak_wisp = smoothstep(0.22, 0.72, sweep_long) * smoothstep(0.04, 0.28, dir.z) * smoothstep(-0.15, 0.45, sweep_broad);
    float pale_wash = saturate(mass_patch * 0.13 + streak_wisp * 0.09);
    return lerp(sky_paper, sky_wash, pale_wash);
}

// Dual counter-moving phase-blended 2D brush field: endless organic flow, bending, breaking,
// birth & vanishing without popping or rigid texture sliding; pure function of world pos & time.
float ink_flow_noise(float2 uv, float2 vel, float t, float period, float2 scale, uint salt)
{
    float p0 = frac(t / period);
    float p1 = frac(t / period + 0.5);
    float w1 = abs(2.0 * p0 - 1.0);
    float w0 = 1.0 - w1;
    float2 perp = float2(-vel.y, vel.x);
    float2 uv0 = uv - vel * (p0 * period) + perp * (0.32 * sin(p0 * 6.283185));
    float2 uv1 = uv - vel * (p1 * period) - perp * (0.32 * sin(p1 * 6.283185)) + float2(37.1, 19.7);
    float n0 = strokes_flat(uv0, scale, salt);
    float n1 = strokes_flat(uv1, scale, salt + 31u);
    return (w0 * n0 + w1 * n1) / max(sqrt(w0 * w0 + w1 * w1), 0.707);
}

// Living sumi-e sea (`part.water` ONLY):
// - Reads real surface height (`part.home.z`), slope (`part.normal`), time (`picture.time`), and wave phase `p = wave_radius - r`.
// - Calm water: bare paper + slow drifting, gently morphing dry-ink sweeps + soft reflection.
// - Behind the wave: flowing curved brushwork pulled up into crests and streaming back off them,
//   three crisp jade tones (dark under steep crests) + free bare paper, and torn paper-white foam lace
//   born on steep crests that stretches backward, opens holes, and dissolves within ~1 second.
float3 ink_water(int2 p, Part part, float3 way, float3 paper_col)
{
    float t = picture.time;
    float wave_r = filmValue(LOOK_WAVE_RADIUS);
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

    float3 n = normalize(part.normal + 1e-6);
    float h = part.home.z;
    float slope = length(n.xy);

    float px_m = max(picture.pixel * part.depth, 1e-3);
    float view_z = max(abs(way.z), 0.025);
    float y_px_m = px_m / view_z;
    float lean = 1.0 + 7.5 * (1.0 - exp(-0.14 / max(abs(dot(n, way)), 0.04)));

    float2 w_pos = part.home.xy;
    float refl_dark = (1.0 - smoothstep(0.18, 0.84, raw_lum)) * (1.0 - smoothstep(1.8, 5.2, d_rel));
    float2 s_calm_r = float2(max(24.0, px_m * 160.0), max(3.5, y_px_m * 3.6));
    float soft_wave = ink_flow_noise(w_pos - n.xy * 1.6, float2(1.4, 0.35), t, 4.2, s_calm_r, 91u);
    float refl_wash = saturate(refl_dark * lerp(0.28, 0.54, smoothstep(-0.25, 0.55, soft_wave)));

    // Helper colour for calm bare-paper sea with slow-drifting dry-ink strokes.
    float3 calm_ink  = filmValue3(LOOK_INK);
    float3 calm_wash = filmValue3(LOOK_WASH);
    float2 s_calm_env = float2(max(36.0, px_m * 240.0), max(5.5, y_px_m * 4.5));
    float2 s_calm_sw  = float2(max(22.0, px_m * 150.0), max(2.2, y_px_m * 2.8));
    float calm_env = smoothstep(0.12, 0.72, ink_flow_noise(w_pos - n.xy * 2.0, float2(0.75, 0.20), t, 7.2, s_calm_env, 73u));
    float calm_sw  = ink_flow_noise(w_pos - n.xy * 2.4 + float2(7.3, -4.1), float2(1.15, -0.28), t, 5.4, s_calm_sw, 83u);
    float calm_ew  = lerp(0.012, 0.16, smoothstep(0.55, 2.6, d_rel));
    float calm_dry = smoothstep(0.32 - calm_ew, 0.32 + calm_ew, calm_sw + slope * 0.45) * calm_env * (1.0 - smoothstep(1.6, 4.8, d_rel));
    float3 calm_col = lerp(paper_col, calm_wash, refl_wash);
    calm_col = lerp(calm_col, lerp(calm_wash, calm_ink, 0.35), calm_dry * 0.44);

    if (wave_r <= 0.0)
    {
        return saturate(calm_col);
    }

    // Shared horizontal wave phase `p_front = wave_radius(t) - r`: shifted slightly outward so
    // the wave ring is green right to its outer edge (zero grey area inside the ring at launch!).
    float3 origin = filmValue3(LOOK_WAVE_ORIGIN);
    float2 delta_xy = part.home.xy - origin.xy;
    float r = length(delta_xy);
    float2 dir_r = r > 1e-4 ? delta_xy / r : float2(0.0, 1.0);
    float2 dir_t = float2(-dir_r.y, dir_r.x);

    float base_ew = max(filmValue(LOOK_WAVE_EDGE), 0.1);
    float ew = base_ew * (0.45 + 0.55 * clamp(r / max(picture.focus, 1.0), 0.25, 1.8));
    float3 dir_w = (part.home - origin) / max(length(part.home - origin), 1e-4);
    float n_broad = smooth_noise(dir_w * 4.2, 811u).height;
    float n_torn  = smooth_noise(float3(part.home.x / max(ew * 0.95, 0.05),
                                        part.home.y / max(ew * 0.95, 0.05),
                                        part.home.z / max(ew * 1.45, 0.05)), 823u).height;
    // Strict wave front `p_front = wave_radius(t) - r`: green ONLY behind wave_radius, edge running WITH the crest!
    // Ahead of wave_radius (and before strike), sea stays calm bare paper with slow-moving grey strokes.
    float front_ew = min(ew, max(wave_r * 0.28, 0.12));
    float p_front = wave_r - r + (n_broad * 0.22 + n_torn * 0.10) * front_ew;
    if (p_front < 0.0)
    {
        return saturate(calm_col);
    }

    float3 w_paper = filmValue3(LOOK_WAVE_PAPER);
    float3 w_sky   = filmValue3(LOOK_WAVE_SKY);
    float3 w_wash  = filmValue3(LOOK_WAVE_WASH);
    float3 w_ink   = filmValue3(LOOK_WAVE_INK);
    float3 w_rim   = filmValue3(LOOK_WAVE_RIM);
    float3 sun_dir = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.62, -0.31, 0.72));
    float front_vis = 1.0 - smoothstep(2.0, 4.8, d_rel);

    // Surface slope relative to outward wave travel:
    // back_slope > 0: back of the wave facing us (jade body + water streaming back off the crest);
    // front_slope > 0: steep leading front wall of the crest (dark bottle-jade).
    float back_slope   = saturate(dot(n.xy, -dir_r) * 2.6);
    float front_slope  = saturate(dot(n.xy,  dir_r) * 2.6);
    float active_front = exp(-max(p_front, 0.0) / 34.0);
    // Hero crest height scale (grows smoothly with distance so the lower 2/3 stays bold jade wave body,
    // one connected swelling dark bottle-jade line runs under the lip, and foam caps strictly the upper third!).
    float r_cl         = min(r, 90.0);
    float crest_scale  = max(1.65 + 0.098 * r_cl - 0.00030 * r_cl * r_cl, 0.50);
    float h_rel        = saturate(h / crest_scale);

    // Wave-aligned flowing coordinates: stretched long across the wave lines, short in depth,
    // gently pulled up into crests and streaming back off them (never marbled soup!).
    // Calm trailing sea drifts at half speed after the wave passes, and at one-third speed near the camera.
    float near_slow = lerp(0.32, 1.0, smoothstep(0.10, 0.55, d_rel));
    float2 warp_uv = w_pos - n.xy * float2(1.5, 2.0) - dir_r * (h * 2.0);
    float2 s_warp = float2(max(28.0, px_m * 48.0), max(5.2, y_px_m * 3.8));
    float2 curl_v_base = -dir_r * (0.85 * near_slow + 3.0 * active_front);
    float curl_x = ink_flow_noise(warp_uv, curl_v_base + float2(0.38, 0.0) * near_slow, t, 5.6, s_warp, 401u);
    float curl_y = ink_flow_noise(warp_uv + float2(21.7, -13.4), curl_v_base - float2(0.38, 0.0) * near_slow, t, 5.6, s_warp, 409u);
    float2 flowed_uv = warp_uv + float2(curl_x * 3.4, curl_y * (0.85 + 0.75 * slope));

    // Broad strokes and tearing kept calm and monumental at every distance (no added small teeth near camera;
    // only `edge_w` sharpens near the camera so every broad stroke keeps a crisp torn edge!).
    float2 s_big   = float2(max(44.0, px_m * 66.0), max(4.5, y_px_m * 4.0));
    float2 s_small = float2(max(20.0, px_m * 32.0), max(2.1, y_px_m * 2.8));
    float2 s_torn  = float2(max(9.0,  px_m * 15.0), max(0.95, y_px_m * 2.1));

    float2 vel_big   = (-dir_r * 0.55 + float2(0.30, -0.08)) * near_slow - dir_r * (2.4 * active_front);
    float2 vel_small = (-dir_r * 1.25 + float2(0.60, -0.15)) * near_slow - dir_r * (7.5 * active_front + 6.5 * back_slope);
    float2 vel_torn  = (-dir_r * 1.65 - float2(0.50, -0.10)) * near_slow - dir_r * (8.5 * active_front + 7.0 * back_slope);

    float f_big   = ink_flow_noise(flowed_uv, vel_big, t, 8.4, s_big, 419u);
    float f_small = ink_flow_noise(flowed_uv + float2(17.3, -9.1), vel_small, t, 4.6, s_small, 433u);
    float f_torn  = ink_flow_noise(flowed_uv + float2(-11.4, 6.8), vel_torn, t, 3.8, s_torn, 439u);

    // Calm sea behind the wave: broad light two-tone jade + ~1/3 bare paper gaps in between, crisp borders at EVERY distance!
    // Reflections of island & foreground rocks feed directly into brush load so darkened areas follow crisp horizontal strokes
    // (zero blurry shadow smudges and zero vertical shadow bars!).
    float near_origin = 1.0 - smoothstep(8.0, 115.0, r);
    float wash_v = f_big * 0.56 + f_small * 0.32 + f_torn * 0.30 + near_origin * 0.08 + refl_wash * 0.24;
    float edge_w = lerp(0.0006, 0.022, smoothstep(0.55, 2.6, d_rel));
    // On the raised hero crest body (`h > 0.20 m`), close bare-paper gaps so the crest's back is BOLD JADE below the lip!
    float on_crest   = smoothstep(0.14, 0.42, h_rel);
    float tone1_mask = saturate(max(smoothstep(-0.18 - edge_w, -0.18 + edge_w, wash_v), on_crest));
    float tone2_mask = smoothstep( 0.16 - edge_w,  0.16 + edge_w, wash_v + on_crest * 0.48);

    float dist_str = lerp(1.0, 0.42, smoothstep(14.0, 250.0, r)) * (1.0 - 0.48 * smoothstep(2.0, 5.0, d_rel));
    float3 jade_light = lerp(w_paper, lerp(w_sky, w_wash, 0.32), 0.78 * dist_str);
    float3 jade_mid   = lerp(w_paper, lerp(w_sky, w_wash, 0.68), 0.94 * dist_str);
    float3 jade_dark  = lerp(w_wash, w_ink, lerp(0.56, 0.80, dist_str));

    float3 col = lerp(w_paper, jade_light, tone1_mask);
    col = lerp(col, jade_mid, tone2_mask);

    // ONE CONNECTED, SWELLING DARK BOTTLE-JADE LINE UNDER THE LIP FOLLOWING THE ENTIRE HERO CREST:
    // Swells thicker on tall humps (`h_rel ~ 0.62..0.82`) and stays continuously connected through dips
    // (never breaks into flat dashes!), leaving the bold mid-jade wave body clearly visible below it!
    float p_peak      = 2.5 + 0.030 * wave_r;
    float lip_width   = lerp(1.4, 2.8, h_rel);
    float crest_spine = smoothstep(-0.20, 0.45, p_front)
                      * (1.0 - smoothstep(p_peak + lip_width * 0.40, p_peak + lip_width * 1.45, p_front))
                      * smoothstep(0.32, 0.62, h_rel);
    float sky_grazing = smoothstep(0.54, 0.80, h_rel) * smoothstep(0.28, 0.05, abs(dot(n, way)));
    float under_lip   = smoothstep(0.58, 0.80, h_rel) * (1.0 - smoothstep(0.84, 0.96, h_rel)) * (0.76 + 0.24 * smoothstep(0.08, 0.30, slope));
    float front_trough = smoothstep(-0.24, -0.58, h) * smoothstep(0.40, 0.88, active_front);
    float dark_crest_v = max(max(crest_spine * 0.95, max(under_lip * 1.05, sky_grazing * 1.15)),
                             max(front_slope * 1.15 * smoothstep(0.18, 0.48, h_rel), front_trough));
    float dark_mask    = smoothstep(0.46 - edge_w, 0.46 + edge_w, dark_crest_v + f_torn * 0.06);
    // Crisp dark calligraphic streaks pulling down the upper back of a tall crest.
    float dark_rib_v   = smoothstep(0.38, 0.76, h_rel) * smoothstep(0.16, 0.42, back_slope) * smoothstep(-0.20, -0.44, f_small + f_torn * 0.40);
    float dark_rib     = smoothstep(0.35 - edge_w, 0.35 + edge_w, dark_rib_v);
    col = lerp(col, jade_dark, saturate(max(dark_mask, dark_rib * 0.85)) * front_vis);

    // FOAM: ONLY as a breaking cap on the very top lip (`h_rel > 0.78`) + torn paper-white lace trails over the UPPER THIRD
    // (with the connected dark jade line clearly visible beneath it and solid jade body below that!).
    float2 s_break = float2(max(14.0, px_m * 22.0), max(3.2, y_px_m * 2.8));
    float break_var = 0.5 + 0.5 * ink_flow_noise(w_pos, dir_t * 4.8 - dir_r * 3.0, t, 0.85, s_break, 443u);

    // Wave-aligned torn lace filaments + bold expanding holes (crisp edges at every distance, zero blur!).
    float wake_age = saturate(max(p_front, 0.0) / 24.0);
    float2 foam_uv = flowed_uv - dir_r * (wake_age * 4.5);
    float2 s_lace = float2(max(12.0, px_m * 19.0), max(1.8, y_px_m * 2.4));
    float2 s_hole = float2(max(10.0, px_m * 16.0), max(2.0, y_px_m * 2.5));
    float lace_raw = ink_flow_noise(foam_uv, -dir_r * 9.0 + dir_t * 2.0, t, 0.78, s_lace, 457u);
    float hole_raw = ink_flow_noise(foam_uv + float2(-14.2, 9.8), -dir_r * 6.4 - dir_t * 2.4, t, 0.90, s_hole, 467u);
    float web = 1.0 - abs(lace_raw);
    float foam_ew = lerp(0.004, 0.022, smoothstep(0.55, 2.6, d_rel));

    // 1) Breaking cap strictly on the very top ridge of tall crests (`h_rel > 0.78`, uneven along crest):
    //    leaves the connected dark-jade line clearly framing it underneath!
    float cap_zone = smoothstep(0.76, 0.94, h_rel) * smoothstep(0.10, 0.34, slope);
    float cap_sig  = cap_zone * lerp(0.55, 1.25, break_var) + lace_raw * 0.22 - smoothstep(0.22, 0.38, hole_raw) * 0.38;
    float cap_foam = smoothstep(0.55 - foam_ew, 0.55 + foam_ew, cap_sig);

    // 2) Torn lace trails strictly over the UPPER THIRD of the crest back (`h_rel > 0.62`):
    float upper_third = smoothstep(0.60, 0.84, h_rel) * smoothstep(0.10, 0.36, back_slope);
    float upper_hole  = smoothstep(0.04, 0.12, hole_raw);
    float upper_lace  = upper_third * smoothstep(0.57 - foam_ew, 0.57 + foam_ew, web * 0.86 + break_var * 0.22 - upper_hole * 0.58);

    // 3) Dissolving 1-second trailing lace wisps behind the front (`wake_age 0.08 -> 0.95`).
    float wake_env   = smoothstep(0.05, 0.15, wake_age) * (1.0 - smoothstep(0.12, 0.96, wake_age));
    float wake_hole  = smoothstep(lerp(0.16, -0.42, wake_age) - 0.03, lerp(0.16, -0.42, wake_age) + 0.03, hole_raw);
    float wake_thr   = lerp(0.52, 0.88, wake_age);
    float wake_lace  = wake_env * smoothstep(wake_thr - foam_ew, wake_thr + foam_ew, web * 0.84 - wake_hole * 0.62);

    float foam_mask = saturate(max(cap_foam, max(upper_lace, wake_lace))) * front_vis;
    float3 foam_col = lerp(w_rim, paper_col, 0.78);
    col = lerp(col, foam_col, foam_mask * 0.96);

    return saturate(col);
}

float3 shade_part(int2 p, Part part, float3 way, float3 paper_col, out float surf_flag)
{
    float focus_m = max(picture.focus, 0.05);
    float3 accent_col = filmValue3(LOOK_ACCENT);

    if (part.object == 0)
    {
        surf_flag = 0.0;
        return ink_sky(part.home, paper_col, filmValue3(LOOK_WASH));
    }
    if (part.water)
    {
        surf_flag = 2.0;
        return ink_water(p, part, way, paper_col);
    }

    // World-space second-palette wave (0.0 when `wave_radius <= 0` -> zero effect on plain ink).
    float2 wf = ink_wave_field(part.home);
    float w_mask = wf.x;
    float w_rim  = wf.y;
    float3 pap_c      = w_mask > 0.5 ? filmValue3(LOOK_WAVE_PAPER)  : paper_col;
    float3 ink_col    = w_mask > 0.5 ? filmValue3(LOOK_WAVE_INK)    : filmValue3(LOOK_INK);
    float3 wash_col   = w_mask > 0.5 ? filmValue3(LOOK_WAVE_WASH)   : filmValue3(LOOK_WASH);
    float3 bright_col = w_mask > 0.5 ? filmValue3(LOOK_WAVE_BRIGHT) : lerp(filmValue3(LOOK_WASH), filmValue3(LOOK_INK), 0.16);

    // Broad form normal, shadow, albedo, and envelope depth (decides big planes, never small rock camouflage).
    InkMacroInfo ms = pictureInkMacro(p, part);
    float3 n_raw    = normalize(part.normal + 1e-6);
    float3 n_macro  = ms.normal;

    float d_rel       = max(part.depth, 0.01) / focus_m;
    float outdoor_air = smoothstep(8.0, 45.0, focus_m);
    float near_anchor = (1.0 - smoothstep(0.14, 0.30, d_rel)) * smoothstep(4.0, 25.0, focus_m);
    float far_air     = smoothstep(1.50, 2.50, d_rel);

    // 100% WORLD-LOCKED 3D FORM LIGHTING (zero camera `right` or view `-way` -> planes turn solidly round
    // the 3D form across a 35-degree camera arc, with zero floating ovals on the shadow side!).
    float3 sun_dir   = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.62, -0.31, 0.72));
    float2 sun_h     = length(sun_dir.xy) > 1e-4 ? normalize(sun_dir.xy) : float2(0.8, 0.6);
    float2 side_h    = normalize(float2(sun_h.y, -sun_h.x) * 0.85 + sun_h * 0.52);
    // World-fixed raking key grazing the sunlit flank (+right/+sun-side/+up, never flattening the shadow front!).
    float3 rake_dir  = normalize(float3(side_h.x, side_h.y, 0.36));
    float ndl_sun    = dot(n_macro, sun_dir);
    float ndl_rake   = dot(n_macro, rake_dir);
    float up_hemi    = n_macro.z * 0.5 + 0.5;
    float3 alb_lin_safe = max(pow(saturate(ms.albedo_srgb), 2.2), float3(0.05));
    float irrad_lum  = as_seen(bright_of(ms.light / alb_lin_safe));

    float shadow_vis = smoothstep(0.02, 0.24, ms.share);
    float sun_key    = smoothstep(-0.08, 0.48, ndl_sun) * lerp(0.14, 1.0, shadow_vis);
    float rake_key   = smoothstep(-0.06, 0.62, ndl_rake) * lerp(0.62, 1.0, shadow_vis);
    float sky_ao     = smoothstep(0.24, 0.78, irrad_lum);

    float lit_world = picture.sun.w < 0.5
        ? saturate(0.56 * sky_ao + 0.28 * shadow_vis + 0.16 * up_hemi)
        : saturate(0.32 * sun_key + 0.42 * rake_key + 0.18 * sky_ao + 0.08 * up_hemi);

    // Classic indoor/front-lit brightness for neutral walls, floors, chairs, snow, and accents.
    float direct_std = smoothstep(-0.06, 0.44, ndl_sun) * lerp(0.14, 1.0, shadow_vis);
    float lit_bright = picture.sun.w < 0.5
        ? saturate(0.58 * irrad_lum + 0.28 * shadow_vis + 0.14 * up_hemi)
        : saturate(0.68 * direct_std + 0.22 * shadow_vis + 0.10 * up_hemi);

    float paint_keep = saturate(filmValue(LOOK_PAINT));
    float3 alb_raw_srgb = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);
    float3 alb_srgb = lerp(ms.albedo_srgb, alb_raw_srgb, paint_keep);
    float alb_val_raw = bright_of(alb_srgb);
    float alb_val = lerp(
        outdoor_air > 0.5 ? lerp(alb_val_raw, ink_step_crisp(alb_val_raw, 3.0, 0.02), 0.78) : alb_val_raw,
        alb_val_raw,
        paint_keep);
    float alb_max = max(alb_srgb.r, max(alb_srgb.g, alb_srgb.b));
    float alb_min = min(alb_srgb.r, min(alb_srgb.g, alb_srgb.b));
    float alb_sat = (alb_max - alb_min) / max(alb_max, 1e-3);
    float raw_alb_v = max(alb_raw_srgb.r, max(alb_raw_srgb.g, alb_raw_srgb.b));
    float macro_alb_v = max(ms.albedo_srgb.r, max(ms.albedo_srgb.g, ms.albedo_srgb.b));
    float sharp_seam = smoothstep(0.16, 0.28, macro_alb_v - raw_alb_v);
    float indoor_alb_v = lerp(macro_alb_v, raw_alb_v, sharp_seam);
    float dark_thresh = lerp(0.185, 0.29, outdoor_air);
    float alb_dark_val = lerp(indoor_alb_v, alb_val, outdoor_air);
    float dark_mat = 1.0 - smoothstep(dark_thresh - 0.012, dark_thresh + 0.012, alb_dark_val);

    // THE ONE ACCENT COLOUR: strictly on true red/crimson/coral focal subjects or emitters (stays warm even behind the wave!).
    float red_dom = alb_srgb.r - max(alb_srgb.g, alb_srgb.b);
    float is_warm_accent = smoothstep(0.32, 0.48, alb_sat) * smoothstep(0.09, 0.20, red_dom);
    if (part.emissive) is_warm_accent = max(is_warm_accent, 0.92);
    surf_flag = is_warm_accent > 0.45 ? 3.0 : 1.0;

    // World-locked torn brush edge & directional dry-brush bristle streaks (strictly at tone borders!).
    bool vertical_form = abs(n_macro.z) < 0.72;
    float torn_wave   = ink_world_brush(part.home, part.depth, 108.0, 3.0, vertical_form, 173u);
    float bristle_env = smoothstep(0.22, 0.72, ink_world_brush(part.home, part.depth, 210.0, 2.5, vertical_form, 191u));
    float bristles    = ink_world_brush(part.home, part.depth, 18.0, 8.5, vertical_form, 211u);
    float edge_disp   = (torn_wave * 0.018 + bristles * (0.024 * bristle_env)) * (1.0 - 0.85 * paint_keep);

    float3 col;
    if (far_air > 0.5 && outdoor_air > 0.5)
    {
        // Far landscape (shan-shui): calm flat pale-grey (or pale celadon behind wave) stepped planes bonded to mist.
        float hill_lit = saturate(0.45 * sun_key + 0.40 * rake_key + 0.15 * shadow_vis);
        float hill_shd = 1.0 - saturate((hill_lit - 0.12) * 1.45 + 0.14 * shadow_vis);
        float wash_steps = ink_step_crisp(hill_shd + torn_wave * 0.012, 3.0, 0.008);
        float mist_fade = 1.0 - smoothstep(2.6, 5.4, d_rel) * 0.42;
        float far_ink = saturate(lerp(0.20, 0.52, wash_steps) * mist_fade);
        col = far_ink < 0.52
            ? lerp(pap_c, wash_col, far_ink / 0.52)
            : lerp(wash_col, ink_col, (far_ink - 0.52) / 0.48);
        // White blossoms on distant stacks (`alb_raw_srgb` high value, low saturation) lift to paper white like near ones.
        float raw_val = bright_of(alb_raw_srgb);
        float raw_max = max(alb_raw_srgb.r, max(alb_raw_srgb.g, alb_raw_srgb.b));
        float raw_min = min(alb_raw_srgb.r, min(alb_raw_srgb.g, alb_raw_srgb.b));
        float raw_sat = (raw_max - raw_min) / max(raw_max, 1e-3);
        float far_blossom = smoothstep(0.76, 0.90, raw_val) * (1.0 - smoothstep(0.20, 0.35, raw_sat));
        if (far_blossom > 0.01)
        {
            float lift = far_blossom * lerp(0.94, 0.82, smoothstep(2.4, 5.2, d_rel));
            col = lerp(col, paper_col, lift);
            if (far_blossom > 0.45) surf_flag = 3.0;
        }
    }
    else if (dark_mat > 0.5)
    {
        // Sculpted 3D dark rock: 3 crisp world-locked ink values — deep shadow black (or bottle green),
        // broad lit mid-tone dark grey (or jade/moss), and crisp sky/sun-catching lighter bevels (or yellow-green),
        // plus sparse deep vertical cracks as dark ink accents. ZERO airbrush smears, ZERO whorls!
        float3 col_shadow = ink_col;
        float3 col_mid    = w_mask > 0.5 ? lerp(wash_col, ink_col, 0.30) : lerp(wash_col, ink_col, lerp(0.76, 0.46, outdoor_air));
        float3 col_light  = w_mask > 0.5 ? lerp(wash_col, bright_col, 0.65) : bright_col;

        if (bright_of(alb_raw_srgb) < 0.005)
        {
            // Literal zero-albedo pure ink silhouette (e.g. thin hanging ropes) stays unbroken shadow ink.
            col = col_shadow;
        }
        else
        {
            float form_val = lit_world - near_anchor * 0.12;

            // Step 1: Hard torn / dry-brush border between deep shadow side and lit side.
            // Cleanly separates shadowed left/underside & near silhouettes (black) from lit right/sky planes (dark grey).
            float is_lit_mid = step(0.245, form_val + edge_disp);
            col = lerp(col_shadow, col_mid, is_lit_mid);

            // Step 2: Crisp 3rd value on sunlit / sky-catching ridges, crown ledges, and upper rock shoulders
            // so the 3D volume turns clearly in space!
            float catch_val = saturate(sun_key * 0.42 + rake_key * 0.36 + saturate(n_macro.z) * 0.44) - near_anchor * 0.18;
            float is_catch  = is_lit_mid * step(0.47, catch_val + torn_wave * 0.016) * outdoor_air;
            col = lerp(col, col_light, is_catch);

            // Sparse geometric cracks as accents running down lit rock planes:
            // only deep recessed vertical crevices behind the smoothed rock envelope depth (macro-gated -> zero flicker!).
            float recess = (part.depth - ms.depth) / max(part.depth, 0.05);
            bool is_crack = (is_lit_mid > 0.5) && (outdoor_air > 0.5)
                         && (recess > 0.042) && (ms.share < 0.14) && (abs(n_macro.z) < 0.55);
            if (is_crack) col = col_shadow;
        }
    }
    else
    {
        // Bright / neutral walls, floors, snow, blossoms, and fresh foliage: crisp stepped washes strictly from broad form.
        float ink_load = lerp(0.58, 0.0, saturate(lit_bright * 1.15));
        // High-albedo white/pale blossoms (`alb_val > 0.76`) stay luminous paper-white even in backlit shadow.
        float blossom_lift = smoothstep(0.74, 0.90, alb_val);
        ink_load *= (1.0 - 0.80 * blossom_lift);
        float br = outdoor_air > 0.5 ? edge_disp * 0.55 : 0.0;
        float wash_q = ink_step_crisp(ink_load + br, 4.0, 0.008);
        float alb_gentle = (0.55 - alb_val) * lerp(0.14, 0.48, paint_keep) * (1.0 - far_air);
        float ink_final = saturate(wash_q + alb_gentle);
        col = ink_final < 0.52
            ? lerp(pap_c, wash_col, ink_final / 0.52)
            : lerp(wash_col, ink_col, (ink_final - 0.52) / 0.48);

        // Fresh saturated green/yellow-green foliage & sprouting leaves behind the wave read as vivid jade & yellow-green ink!
        float green_dom = alb_srgb.g - max(alb_srgb.r * 0.75, alb_srgb.b);
        float is_leaf = smoothstep(0.24, 0.45, alb_sat) * smoothstep(0.06, 0.18, green_dom);
        if (w_mask > 0.5 && is_leaf > 0.05)
        {
            float leaf_tone = step(0.40, lit_world + torn_wave * 0.015);
            float3 leaf_shd = lerp(ink_col, wash_col, 0.65);
            float3 leaf_lit = lerp(bright_col, saturate(alb_srgb * 1.05), 0.35);
            col = lerp(col, lerp(leaf_shd, leaf_lit, leaf_tone), is_leaf * 0.90);
        }
    }

    if (is_warm_accent > 0.05)
    {
        // Red stays the only warm colour even behind the paint wave!
        // Preserve lighter coral tones on bright coral flowers while keeping deep crimson on the cloak.
        float3 base_ink = filmValue3(LOOK_INK);
        float coral_lift = smoothstep(0.48, 0.76, alb_val);
        float3 warm_hue = lerp(accent_col, saturate(alb_srgb), coral_lift * 0.55);
        float accent_tone = step(0.56, saturate(0.28 + 0.72 * lit_world) + torn_wave * 0.015);
        float3 red_shd = lerp(base_ink, warm_hue, 0.62);
        float3 red_lit = lerp(warm_hue, paper_col, part.emissive ? 0.38 : lerp(0.08, 0.22, coral_lift));
        float3 red_col = lerp(red_shd, red_lit, accent_tone);
        col = lerp(col, red_col, is_warm_accent * 0.94);
    }
    else if (w_rim > 0.5)
    {
        // Thin luminous paper-celadon crest rim racing just ahead of the torn paint front
        // (fades softly away on distant misty sea stacks so far horizons never get a harsh white outline).
        float rim_amt = 0.78 * (1.0 - smoothstep(1.30, 1.95, d_rel));
        if (rim_amt > 0.01) col = lerp(col, filmValue3(LOOK_WAVE_RIM), rim_amt);
    }

    return saturate(col);
}

// Clean ink colour + surface flag BEFORE sheet-locked paper grain and vignette.
// Used directly by `ink_post.slang` (crumb cleanup + morphological contour AA) in Way::Fast.
float4 film_picture_ink_raw(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    float3 paper_col = filmValue3(LOOK_PAPER);
    float surf_flag = 0.0;

#if FAST_STYLE
    Part p0 = picturePart(p, 0);
    float3 col = shade_part(p, p0, way, paper_col, surf_flag);
    bool is_sky = (p0.object == 0u);
    float d_rel = is_sky ? 10.0 : p0.depth / max(picture.focus, 0.05);

    // Full-resolution calligraphic silhouette outline (zero 2x2 half-res blocks, zero detached sky pixels!).
    float line_px = filmValue(LOOK_LINE);
    if (line_px > 0.0 && !is_sky && !p0.water && !p0.spared)
    {
        float far_line = max(picture.focus * 2.2, 5.0);
        float depth_fade = 1.0 - smoothstep(1.8, 3.0, p0.depth / far_line);
        if (depth_fade > 0.02)
        {
            float hand = ink_world_brush(p0.home, p0.depth, 55.0, 2.2, true, 23u);
            float rad_px = clamp(0.45 * line_px * picture.unit * max(1.0 + 0.35 * hand, 0.5), 0.85, 2.2);
            float bright_here = bright_of(col);
            bool check_crease = (bright_here > 0.55) && (max(picture.focus, 0.05) < 12.0);
            if (pictureInkSilhouette(p, p0, rad_px, check_crease))
            {
                float w_mask = ink_wave_field(p0.home).x;
                float3 l_ink  = w_mask > 0.5 ? filmValue3(LOOK_WAVE_INK)  : filmValue3(LOOK_INK);
                float3 l_wash = w_mask > 0.5 ? filmValue3(LOOK_WAVE_WASH) : filmValue3(LOOK_WASH);
                float3 line_col = lerp(l_ink, l_wash, smoothstep(1.4, 2.8, d_rel) * 0.65);
                // Bold crisp outline on bright close objects (chair, ball, walls); ZERO internal wireframe seams on dark rock planes!
                float far_fade = 1.0 - 0.85 * smoothstep(1.35, 2.25, d_rel) * smoothstep(8.0, 45.0, max(picture.focus, 0.05));
                float line_strength = smoothstep(0.38, 0.56, bright_here) * 0.88 * depth_fade * far_fade;
                if (surf_flag > 2.5) line_strength *= 0.25;
                col = lerp(col, line_col, line_strength);
            }
        }
    }
#else
    float3 col = float3(0.0);
    float w_all = 0.0;
    bool is_sky = true;
    float d_rel = 10.0;
    for (uint i = 0; i < PICTURE_PARTS; ++i)
    {
        Part part = picturePart(p, i);
        if (part.cover <= 0.0) continue;
        float pf = 0.0;
        col += part.cover * shade_part(p, part, way, paper_col, pf);
        if (i == 0)
        {
            surf_flag = pf;
            is_sky = (part.object == 0u);
            if (!is_sky) d_rel = part.depth / max(picture.focus, 0.05);
        }
        w_all += part.cover;
    }
    if (w_all > 0.0) col /= w_all;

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
#endif

    // Ink fog: bare warm rice paper eating ink from below with soft torn wind-drifting wash edge.
    // Strictly keyed on `is_sky = (object == 0)` so distant water dissolves cleanly into paper with zero horizon bar!
    float4 air = pictureAir(p);
    float raw_cov = saturate(1.0 - air.a);
    float air_bright = bright_of(max(air.rgb, float3(0.0)));
    if (raw_cov > 0.012 || air_bright > 0.008)
    {
        float air_vis = saturate(as_seen(air_bright * 2.5));
        float eff_cov = saturate(max(pow(raw_cov, 0.56), air_vis * 0.96 * smoothstep(0.012, 0.15, raw_cov)));
        if (eff_cov > 0.03)
        {
            float fog_d = is_sky
                ? clamp(240.0 / max(abs(way.z), 0.14), 160.0, 1200.0)
                : clamp(d_rel * max(picture.focus, 8.0) * 0.60, 14.0, 320.0);
            float3 fog_pos = picture.cam_pos.xyz + way * fog_d - picture.wind.xyz * picture.time;
            float scale_m = max(picture.pixel * fog_d * 110.0, 0.5);
            float wisp = smooth_noise(float3(fog_pos.x / (scale_m * 3.0), fog_pos.y / scale_m, fog_pos.z / (scale_m * 0.7)), 541u).height;
            float cov_s = saturate(eff_cov + 0.16 * wisp * smoothstep(0.04, 0.32, eff_cov));
            float wash_cov = smoothstep(0.20, 0.90, cov_s) * 0.94;

            float wave_r = filmValue(LOOK_WAVE_RADIUS);
            float3 mist_base = paper_col;
            float3 mist_wash = filmValue3(LOOK_WASH);
            if (wave_r > 0.0)
            {
                float sky_prog = smoothstep(0.35 * max(picture.focus, 1.0), 1.85 * max(picture.focus, 1.0), wave_r);
                mist_base = lerp(paper_col, lerp(filmValue3(LOOK_WAVE_PAPER), filmValue3(LOOK_WAVE_SKY), 0.35), sky_prog * 0.65);
                mist_wash = lerp(mist_wash, filmValue3(LOOK_WAVE_WASH), sky_prog * 0.40);
            }
            if (is_sky)
            {
                col = lerp(col, lerp(mist_base, mist_wash, 0.18), wash_cov * 0.40);
            }
            else
            {
                float3 mist_paper = lerp(mist_base, mist_wash, 0.05 * (1.0 - wash_cov));
                col = lerp(col, mist_paper, wash_cov);
            }
        }
    }

    return float4(saturate(col), surf_flag);
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    float4 raw = film_picture_ink_raw(pixel, moment);
    float3 col = raw.rgb;
    float grain_w = (raw.a > 1.5 && raw.a < 2.5) ? 0.15 : 1.0;
    col = saturate(col * lerp(1.0, ink_paper_grain(float2(pixel)), grain_w));
    float2 uv = (float2(pixel) + 0.5) / float2(picture.size);
    float2 qv = uv - 0.5;
    float vig = 1.0 - 0.055 * dot(qv, qv);
    return saturate(col * vig);
}
