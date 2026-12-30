// ============================================================================
// WATERCOLOUR COLUMN — Standalone World-Space 3D Pencil & Wet-in-Wet Shader
//
// Full two-pass world-space watercolour & progressive graphite pencil shader:
//   1. Sheet-fixed cold-press cotton paper (tooth + weave grain)
//   2. Progressive 3D graphite pencil drawing (edges -> flutes -> varied-angle hatching)
//   3. Natural splashes with flying droplets -> 3-6 flute-channelled rivulets with
//      heavy falling pigment beads -> continuous base & plinth puddles
//   4. True two-pass wet-in-wet optical Beer-Lambert pigment mixing:
//        - Hard dark capillary rims ONLY against dry paper
//        - Feathered curl-warped fingers & blooms where two wet washes meet
//        - Strictly at most two pigments per seam (zero brown mud)
//        - Generous open white cotton paper breathing on sunlit crests
//        - Red + Ultramarine -> Violet, Red + Ochre -> Orange, Blue + Ochre -> Green
// ============================================================================

import film;
import hit;
import finished;
import names;
#include "brush.slang"

float wc_hash2(int2 p, uint salt)
{
    uint h = uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ salt * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00ffffffu) * (2.0 / 16777215.0) - 1.0;
}

float wc_noise2(float2 p, uint salt)
{
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = wc_hash2(i, salt);
    float b = wc_hash2(i + int2(1, 0), salt);
    float c = wc_hash2(i + int2(0, 1), salt);
    float d = wc_hash2(i + int2(1, 1), salt);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

// Calibrated Beer-Lambert optical pigment absorbance spectra (luminous primaries + jewel secondaries)
float3 wc_pigment_K(int pid)
{
    if (pid == 0) return float3(0.050, 1.860, 1.560); // Warm Red (Cadmium/Alizarin crimson)
    if (pid == 1) return float3(1.780, 0.920, 0.062); // French Ultramarine (+Red -> luminous Jewel Violet)
    if (pid == 2) return float3(0.068, 0.220, 1.760); // Golden Ochre (+Red -> Warm Orange, +Blue -> Moss Green)
    return float3(0.0);
}

// Distinct per-pigment granulation (Ultramarine grains deeply in paper tooth; Red flows silky smooth)
float wc_pigment_gran(int pid, float tooth, float weave)
{
    if (pid == 1) return 1.0 + 0.58 * tooth + 0.24 * weave;
    if (pid == 0) return 1.0 + 0.12 * tooth + 0.05 * weave;
    if (pid == 2) return 1.0 + 0.28 * tooth + 0.12 * weave;
    return 1.0;
}

// Cold-press cotton paper grain anchored to the sheet (pixel space)
float2 wc_paper_grain(float2 pixel)
{
    float2 sp = (pixel + 0.5) / max(picture.unit, 0.25);
    float2 r1 = float2(sp.x * 0.82 - sp.y * 0.57, sp.x * 0.57 + sp.y * 0.82);
    float2 r2 = float2(sp.x * 0.45 + sp.y * 0.89, -sp.x * 0.89 + sp.y * 0.45);
    float fine  = wc_noise2(r1 * (1.0 / 4.0), 7201u);
    float med   = wc_noise2(r2 * (1.0 / 10.5) + float2(7.3, 2.1), 7207u);
    float dimp  = wc_noise2(r1 * (1.0 / 26.0) + float2(-4.1, 11.7), 7211u);
    float cloud = wc_noise2(sp * (1.0 / 120.0) + float2(3.1, -6.4), 7213u);
    return float2(0.44 * fine + 0.35 * med + 0.21 * dimp, 0.60 * dimp + 0.40 * cloud);
}

float3 wc_noise3_scales(float3 p, float base_freq, uint salt)
{
    float nL = smooth_noise(p * base_freq, salt).height;
    float nM = smooth_noise(p * (base_freq * 2.50) + float3(5.3, -2.7, 3.1), salt + 17u).height;
    float nF = smooth_noise(p * (base_freq * 5.80) + float3(-8.1, 4.9, -1.7), salt + 37u).height;
    return float3(nL, nM, nF);
}

float3 wc_curl3(float3 p, float freq, uint salt)
{
    float3 q = p * freq;
    float nx = smooth_noise(q + float3(0.0, 3.7, -2.1), salt).height;
    float ny = smooth_noise(q + float3(-4.3, 0.0, 5.1), salt + 23u).height;
    float nz = smooth_noise(q + float3(2.9, -6.1, 0.0), salt + 47u).height;
    float3 q2 = p * (freq * 2.45) + float3(1.7, -3.3, 2.9);
    float fx = smooth_noise(q2, salt + 71u).height;
    float fy = smooth_noise(q2 + float3(5.2, 1.1, -4.4), salt + 89u).height;
    float fz = smooth_noise(q2 + float3(-2.8, 4.7, 1.6), salt + 107u).height;
    return float3(nx * 0.65 + fx * 0.35, ny * 0.65 + fy * 0.35, nz * 0.65 + fz * 0.35);
}

struct WcGeom
{
    float outline;
    float crease;
    float h_joint;
    float edge_near;
};

WcGeom wc_probe_geom(int2 p, Part p0)
{
    WcGeom g = { 0.0, 0.0, 0.0, 0.0 };
    if (p0.object == 0u) return g;
    float3 n0 = normalize(p0.normal + 1e-6);
    float d0 = max(p0.depth, 0.1);
    float px_m = max(picture.pixel * picture.unit * d0, 0.002);
    float jump_thr = max(3.5 * px_m, 0.042 * d0);

    int r1 = clamp(int(round(1.30 * picture.unit)), 1, 3);
    int r2 = clamp(int(round(2.60 * picture.unit)), 2, 5);
    static const int2 DIR4[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

    float sil = 0.0, conc = 0.0, n_diff = 0.0, hz_bend = 0.0;
    int same = 0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        Part q = picturePart(p + DIR4[i] * r1, 0);
        if (q.object == 0u) { sil = 1.0; continue; }
        if (q.object != p0.object)
        {
            sil = max(sil, (q.depth > d0 + jump_thr * 0.35) ? 1.0 : 0.72);
        }
        else
        {
            float dd = q.depth - d0;
            if (dd > jump_thr) sil = max(sil, saturate((dd - jump_thr) / max(jump_thr * 1.2, 0.05)));
            else if (abs(dd) < jump_thr * 1.4)
            {
                float3 nq = normalize(q.normal + 1e-6);
                n_diff = max(n_diff, 1.0 - saturate(dot(n0, nq)));
                if (i >= 2) hz_bend = max(hz_bend, abs(nq.z - n0.z));
                float3 dp = q.home - p0.home;
                float len_dp = length(dp);
                if (len_dp > 1e-4) { conc += max(dot(dp / len_dp, n0), 0.0); same++; }
            }
        }
    }

    float sil_w = sil;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        Part q2 = picturePart(p + DIR4[i] * r2, 0);
        if (q2.object == 0u || (q2.object != p0.object && q2.depth > d0 + jump_thr * 0.5) || (q2.object == p0.object && q2.depth > d0 + jump_thr * 1.5))
            sil_w = max(sil_w, 0.62);
    }

    Edges e = pictureEdges(p);
    float e_out = 1.0 - smoothstep(0.55, 1.85, e.outline);
    float e_cr  = 1.0 - smoothstep(0.45, 1.75, min(e.crease, e.joint));
    float conc_n = same > 0 ? saturate((conc / float(same)) * 3.1) : 0.0;
    float bend_n = smoothstep(0.12, 0.55, n_diff);

    g.outline   = saturate(max(sil, e_out * 0.82));
    g.crease    = saturate(max(max(conc_n, bend_n * 0.78), e_cr * 0.65));
    g.h_joint   = smoothstep(0.20, 0.65, hz_bend);
    g.edge_near = saturate(max(sil_w, 1.0 - smoothstep(0.8, 3.6, e.outline)));
    return g;
}

// Progressive lively 3D graphite pencil drawing (edges -> flutes one by one -> organic varied-angle hatching)
float wc_pencil_draw(float3 P, WcGeom geom, float lit_world, float tooth, float pencil_t, bool is_floor)
{
    if (pencil_t <= 0.001) return 0.0;
    float press_n = smooth_noise(P * 1.85, 7309u).height;
    float tip_var = saturate(0.55 + 0.58 * press_n + 0.42 * tooth);

    if (is_floor)
    {
        float near_plinth = smoothstep(1.05, 0.55, max(abs(P.x), abs(P.y)));
        return saturate(geom.outline * near_plinth * smoothstep(0.06, 0.45, pencil_t) * tip_var * 0.75);
    }

    float ang_c  = atan2(P.y, P.x);
    float z_norm = saturate(1.0 - (P.z / 4.4));

    // Stage 1: searching vertical silhouette & horizontal capital/base edges
    float edge_sweep  = smoothstep(0.00 + z_norm * 0.16, 0.10 + z_norm * 0.16, pencil_t);
    float joint_sweep = smoothstep(0.08 + z_norm * 0.24 + 0.05 * press_n, 0.18 + z_norm * 0.24 + 0.05 * press_n, pencil_t);
    float s1_out = geom.outline * 0.98 * edge_sweep;
    float s1_jnt = geom.h_joint * 0.88 * joint_sweep;

    // Stage 2: individual vertical flutes pulled down one after another around the cylinder
    float flute_id = floor((ang_c + 3.14159) * 3.18);
    float fl_order = frac(sin(flute_id * 12.9898) * 43758.5453) * 0.55 + saturate((ang_c + 1.4) / 2.8) * 0.45;
    float fl_start = 0.22 + fl_order * 0.34;
    float fl_pull  = smoothstep(fl_start + z_norm * 0.16, fl_start + 0.05 + z_norm * 0.16, pencil_t);
    float fl_press = saturate(0.72 + 0.36 * smooth_noise(P * 0.9, 7331u).height);
    float s2_flute = geom.crease * 0.82 * fl_pull * fl_press;

    // Stage 3: organic varied-angle shadow hatching (no uniform ladders or straight horizontal steps)
    float hatch = 0.0;
    if (pencil_t > 0.50 && (lit_world < 0.82 || geom.crease > 0.16))
    {
        float shadow_w = max(smoothstep(0.82, 0.14, lit_world), geom.crease * 0.76);
        float u_h   = ang_c * 3.8;
        float n_ang = smooth_noise(P * 0.95, 7349u).height;
        float n_wob = smooth_noise(P * 2.35 + float3(3.1, -1.7, 2.4), 7357u).height;
        float n_len = smooth_noise(P * 1.55 + float3(-2.3, 4.1, 0.7), 7361u).height;
        float slant = 0.55 + 0.65 * n_ang;
        float v_h   = P.z * (15.0 + 2.4 * n_ang) + u_h * slant + n_wob * 0.85;
        float row_id = floor(v_h);
        float row_f  = abs(frac(v_h) - 0.5);

        float patch_n = smooth_noise(P * 0.75 + float3(1.4, -2.2, 0.9), 7351u).height * 0.24
                      + smooth_noise(P * 1.80, 7353u).height * 0.10;
        float burst_start = 0.52 + saturate(z_norm * 0.52 + 0.24 + patch_n) * 0.36;
        float stroke_draw = smoothstep(burst_start - 0.04, burst_start + 0.10, pencil_t);

        float dash_n = smooth_noise(float3(u_h * (1.1 + 0.4 * n_ang) + row_id * 0.7, row_id * 0.42, P.z * 0.5), 7369u).height;
        float stroke_len = smoothstep(-0.18 + 0.18 * n_len, 0.34 + 0.12 * n_len, dash_n);
        float stroke_dark = 0.48 + 0.72 * (wc_hash2(int2(int(row_id) + 400, int(floor(u_h * 0.9)) + 17), 7393u) * 0.5 + 0.5);
        float line_w = lerp(0.16, 0.28, saturate(0.5 + 0.5 * n_len));
        float line_h = (1.0 - smoothstep(0.04, line_w, row_f)) * stroke_len;

        hatch = saturate(line_h * shadow_w * stroke_draw * stroke_dark * 0.72);
    }

    return saturate(max(max(s1_out, s1_jnt), max(s2_flute, hatch)) * tip_var * 1.12);
}

struct WcDrop
{
    float3 pos;
    float  t_hit;
    int    pid;    // 0=red, 1=ultramarine, 2=ochre
    float  water;  // splash & lateral corridor scale (m)
    float  speed;  // downward speed (m/s)
    float  reach;  // max vertical travel (m)
};

// Evaluate one drop: wide organic splash + flying droplets -> 3-6 flute rivulets with beaded tips -> plinth puddle.
// Returns float4(age, edge_norm, splash_mask, bead_tip)
float4 wc_eval_drop_age(
    WcDrop dr, float3 P_eval, float3 P_orig, WcGeom geom, float crease,
    float aqua_t, uint salt, bool is_floor, float wet_expand_m)
{
    float dt = aqua_t - dr.t_hit;
    if (dt <= -0.01) return float4(-1.0, 99.0, 0.0, 0.0);

    float3 d = P_eval - dr.pos;
    float r_xy = length(d.xy);
    float dz = d.z;
    float raw_d = length(d);
    if (raw_d > dr.reach * 1.55) return float4(-1.0, 99.0, 0.0, 0.0);

    float3 n3 = wc_noise3_scales(P_eval, 2.0, salt);
    float n_wob = 0.54 * n3.x + 0.30 * n3.y + 0.16 * n3.z;

    float z_travel   = max(-dz, 0.0);
    float z_up       = max( dz, 0.0);
    float front_down = dt * dr.speed;

    // 1. Feathered ground puddle spreading off each pigment's own side of the square plinth!
    if (is_floor)
    {
        float r_col = length(P_eval.xy);
        float drop_to_foot_t = max(dr.pos.z - 0.10, 0.4) / dr.speed;
        float dt_foot = dt - drop_to_foot_t;
        if (dt_foot <= -0.01) return float4(-1.0, 99.0, 0.0, 0.0);

        float2 d_dir = normalize(dr.pos.xy + float2(0.001, 0.0));
        float2 p_dir = normalize(P_eval.xy + float2(0.001, 0.0));
        float sector = dot(d_dir, p_dir);
        float ang_pen = max(0.55 - sector, 0.0) * 1.35;

        float r_out = max(r_col - 0.56, 0.0) + ang_pen;
        float n_fb = smooth_noise(P_eval * 2.8, salt + 131u).height * 0.42
                   + smooth_noise(P_eval * 6.4, salt + 149u).height * 0.18;
        float max_foot_r = dr.water * 1.35 + n_wob * 0.55 + n_fb + wet_expand_m * 1.5;
        if (r_out > max_foot_r + 0.25) return float4(-1.0, 1.0, 0.0, 0.0);

        float r_eff = r_out + n_wob * 0.22 + n_fb * 0.30;
        float age_f = min(dt_foot - r_eff / (dr.speed * 0.72), (max_foot_r - r_out) * 0.72);
        return float4(age_f, saturate(r_out / max(max_foot_r, 0.1)), 0.0, 0.0);
    }

    // 2. Bounded corridor width on the fluted shaft:
    //    - Wide splash head at impact (0.50*water)
    //    - Tightly bounded mid-shaft corridor (0.36*water) so Red & Blue NEVER swallow the whole column width!
    //    - Controlled upper-mid kiss (z in [2.55..3.35]) where Red & Blue bloom into luminous Jewel Violet
    //    - Smooth base/plinth flare (z < 0.90) for continuous flow over the torus & square plinth!
    float splash_open  = smoothstep(0.0, 0.32, dt);
    float splash_zone  = 1.0 - smoothstep(0.32, 0.95, z_travel);
    float base_zone    = smoothstep(0.95, 0.15, P_orig.z);
    float pass_base    = smoothstep(-0.15, 0.45, front_down - z_travel);
    float upper_kiss   = (dr.pid != 2) ? (smoothstep(2.45, 2.75, P_orig.z) * (1.0 - smoothstep(3.25, 3.55, P_orig.z))) : 0.0;
    float kiss_mature  = smoothstep(0.75, 1.85, front_down);

    float cap_lat = dr.water * lerp(0.35, 0.48, splash_zone) * splash_open
                  + upper_kiss * kiss_mature * 0.24 * dr.water
                  + base_zone * pass_base * 0.40 * dr.water
                  + wet_expand_m;
    float lat_edge = cap_lat + n_wob * (0.12 * dr.water);

    // Organic upper splash crown broken by 3D noise (never a straight horizontal line!)
    float n_up_brk = smooth_noise(P_eval * 4.4 + float3(0.0, float(salt & 7u), 1.3), salt + 157u).height * 0.16
                   + smooth_noise(P_eval * 8.6, salt + 167u).height * 0.07;
    float dome_r = length(float2(r_xy * 0.82, max(z_up - n_up_brk, 0.0) * 1.15));
    float dome_edge = dr.water * 0.48 * splash_open + n_wob * (0.18 * dr.water) + n_up_brk * 0.45;
    if (dz > 0.0 && dome_r > dome_edge + 0.10) return float4(-1.0, 1.0, 0.0, 0.0);

    // 3. 3 to 6 separate flute rivulets with staggered speeds & heavy beaded tips!
    float theta    = atan2(P_eval.y, P_eval.x);
    float flute_f  = theta * 10.0 + float(salt & 7u) * 0.43; // ~20 flutes around column -> 3-5 rivulets per drop!
    float flute_id = floor(flute_f);
    float flute_u  = abs(frac(flute_f) - 0.5) * 2.0; // 0 = flute center, 1 = dry ridge between flutes

    float f_rnd1 = wc_hash2(int2(int(flute_id) + 120, int(salt & 255u)), 8419u) * 0.5 + 0.5;
    float f_rnd2 = wc_hash2(int2(int(flute_id) + 340, int(salt & 255u)), 8431u) * 0.5 + 0.5;
    float riv_speed_k = lerp(0.58, 1.34, f_rnd1);
    float riv_wob = smooth_noise(float3(theta * 5.2, P_eval.z * 1.1, float(salt & 15u)), salt + 53u).height * 0.15;

    float split_zone = smoothstep(0.20, 0.55, z_travel) * (1.0 - smoothstep(1.90, 2.95, z_travel)) * (1.0 - base_zone);
    float merge_soft = saturate(wet_expand_m * 4.5);
    float split_amt  = split_zone * (1.0 - 0.72 * merge_soft);

    float riv_half_w = lerp(0.58, 0.88, f_rnd2) + smoothstep(0.30, 1.30, front_down - z_travel) * 0.25;
    float z_tip_est  = front_down * riv_speed_k;
    float near_tip   = exp(-pow((z_travel - z_tip_est + 0.06) / 0.14, 2.0));
    riv_half_w += near_tip * 0.22;

    float riv_margin  = (riv_half_w + riv_wob - flute_u);
    float age_riv_lat = lerp(10.0, riv_margin * 0.30, split_amt);

    float z_max = dr.reach + n_wob * 0.28 * dr.water;
    if (z_travel > z_max) return float4(-1.0, 1.0, 0.0, 0.0);

    float z_lead   = crease * 0.18 * smoothstep(0.08, 0.38, z_travel) * dr.water;
    float eff_spd  = dr.speed * lerp(1.0, riv_speed_k, smoothstep(0.18, 0.52, z_travel) * (1.0 - 0.55 * base_zone));
    float age_vert = dt - max(z_travel + max(z_up - n_up_brk, 0.0) * 1.25 - z_lead + n_wob * 0.12 * dr.water, 0.0) / max(eff_spd, 0.20);
    float age_lat  = (lat_edge - r_xy) / (dr.speed * 0.44);
    float age      = min(min(age_vert, age_lat), age_riv_lat);
    if (dz > 0.0) age = min(age, (dome_edge - dome_r) / (dr.speed * 0.44));

    // Heavy pooled pigment bead at the falling tip of each flute rivulet!
    float bead_tip = smoothstep(0.0, 0.025, age) * exp(-pow((age_vert - 0.055) / 0.085, 2.0))
                   * smoothstep(0.18, 0.55, z_travel) * (1.0 - base_zone * 0.7);

    // 4. Dramatic burst splash & satellite droplets thrown across the upper drum!
    float splash = 0.0;
    if (dt > 0.0 && raw_d > 0.10 && raw_d < 1.32 * dr.water)
    {
        float3 rad_dir = d / max(raw_d, 0.01);
        float ray_n  = smooth_noise(rad_dir * 6.4 + float3(float(salt) * 0.13), salt + 181u).height;
        float sp_n   = smooth_noise(P_orig * 16.0 + float3(float(salt) * 0.19), salt + 191u).height;
        float sp_f   = smooth_noise(P_orig * 30.0 + float3(float(salt) * 0.29), salt + 211u).height;
        float sp_rad = 1.0 - smoothstep(0.18 * dr.water, 1.28 * dr.water, raw_d);
        float sp_fly = smoothstep(0.0, 0.16, dt - (raw_d - 0.10) * 0.24);
        float arms   = smoothstep(0.22, 0.36, ray_n * 0.52 * sp_rad + sp_n * 0.48 * sp_rad + 0.14 * sp_rad)
                     * (1.0 - smoothstep(0.52 * dr.water, 0.90 * dr.water, raw_d));
        float dots   = smoothstep(0.33, 0.45, sp_n * 0.65 * sp_rad + sp_f * 0.45 * sp_rad + 0.14 * sp_rad);
        splash = saturate(max(arms, dots)) * sp_fly;
    }

    float edge_norm = max(saturate(r_xy / max(lat_edge, 0.05)), saturate(z_travel / max(z_max, 0.05)));
    return float4(age, edge_norm, splash, bead_tip);
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    Part p0 = picturePart(p, 0);

    float2 pg = wc_paper_grain(float2(pixel));
    float tooth = pg.x;
    float weave = pg.y;
    float3 paper = float3(0.966, 0.944, 0.896) * (1.0 + 0.013 * tooth + 0.006 * weave);

    if (p0.object == 0u) return paper;

    float3 P = p0.home;
    float3 N = normalize(p0.normal + 1e-6);
    float3 way = normalize(pictureWay(float2(pixel)));
    WcGeom geom = wc_probe_geom(p, p0);

    float3 sun_dir = picture.sun.w > 0.5 ? normalize(picture.sun.xyz) : normalize(float3(0.55, -0.58, 0.60));
    float lit_world = saturate(0.54 * smoothstep(-0.22, 0.72, dot(N, sun_dir)) * lerp(0.50, 1.0, smoothstep(0.04, 0.28, p0.share))
                             + 0.28 * (N.z * 0.5 + 0.5)
                             + 0.18 * saturate(dot(N, -way)));
    float shade = 1.0 - lit_world;
    bool is_floor = (p0.object == OBJECT_FLOOR);

    // Base warm paper model with subtle form shading + lively progressive 2B graphite pencil
    float pen_prog = saturate(filmValue(LOOK_PEN_PROG));
    float aqua_t   = filmValue(LOOK_AQUA_T);

    float3 paper_model = paper;
    if (is_floor)
    {
        float sh = (1.0 - smoothstep(0.06, 0.64, p0.share)) * smoothstep(4.2, 0.4, length(P.xy));
        paper_model = paper * exp(-sh * 0.20 * (1.0 + 0.22 * tooth + 0.08 * weave) * float3(0.95, 0.98, 1.04));
    }
    else
    {
        float form_ao = (0.065 * shade + 0.080 * geom.crease) * smoothstep(0.02, 0.35, pen_prog) * (1.0 + 0.20 * tooth);
        paper_model = paper * exp(-form_ao * float3(0.90, 0.94, 0.98));
    }

    float pencil = wc_pencil_draw(P, geom, lit_world, tooth, pen_prog, is_floor);
    float3 graphite = float3(0.15, 0.14, 0.145);

    // ------------------------------------------------------------------------
    // THREE WELL-SPACED DROPS -> SIX CLEAN COLOURS SIDE BY SIDE!
    //   Drop 0 (Red,         left upper  z=3.65, t=2.0s): pure red left + upper-mid kiss into Violet
    //   Drop 1 (Ultramarine, right upper z=3.48, t=3.0s): pure blue right + upper-mid kiss into Violet
    //   Drop 2 (Golden Ochre, low center z=1.95, t=3.9s): pure ochre center + Orange left + Moss Green right
    // ------------------------------------------------------------------------
    WcDrop drops[3];
    drops[0] = { float3(0.36, -0.34, 3.65), 2.0, 0, 0.68, 1.15, 4.0 };
    drops[1] = { float3(0.32,  0.38, 3.48), 3.0, 1, 0.68, 1.12, 3.8 };
    drops[2] = { float3(0.50, -0.02, 1.98), 3.9, 2, 0.64, 1.05, 2.3 };

    // Pass 1: Probe wet coverage AND proximity (~14 cm!) BEFORE rims collide!
    float drop_w[3] = { 0.0, 0.0, 0.0 };
    float drop_near[3] = { 0.0, 0.0, 0.0 };
    float pig_sum = 0.0, pig_max = 0.0, near_sum = 0.0, near_max = 0.0, mix_age = 0.0;
    float3 late_push = float3(0.0);
    float latest_t = -1.0;

    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        if (aqua_t < drops[k].t_hit) continue;
        float4 res = wc_eval_drop_age(drops[k], P, P, geom, geom.crease, aqua_t, 8201u + uint(k) * 97u, is_floor, 0.0);
        float a = res.x;
        float wn = smoothstep(-0.28, 0.18, a);
        float w  = smoothstep(-0.02, 0.06, a);
        drop_w[k] = w;
        drop_near[k] = wn;
        pig_sum += w;
        pig_max = max(pig_max, w);
        near_sum += wn;
        near_max = max(near_max, wn);
        if (a > 0.0)
        {
            mix_age = max(mix_age, a);
            if (drops[k].t_hit > latest_t)
            {
                latest_t = drops[k].t_hit;
                float3 fl = P - drops[k].pos;
                late_push = (fl / max(length(fl), 0.04)) * (w * 0.08 * drops[k].water);
            }
        }
    }

    // Living wet-in-wet curl & feathered tendril field along seams (tongues keep creeping with aqua_t!)
    float seam_prox = saturate((near_sum - near_max) * 2.4);
    float seam_ov   = saturate((pig_sum - pig_max) * 2.6);
    float seam_wet  = max(seam_ov, seam_prox * 0.88);
    float creep_t   = smoothstep(0.0, 1.8, mix_age) * seam_wet;
    float3 curl_v   = (seam_wet > 0.005)
        ? wc_curl3(P + float3(0.0, sin(aqua_t * 0.65) * 0.05, -aqua_t * 0.18), 3.8, 8901u)
        : float3(0.0);
    float finger_n  = (seam_wet > 0.005)
        ? smooth_noise(float3(P.x * 4.8, P.y * 4.8, P.z * 7.6 - aqua_t * 0.35), 8963u).height
        : 0.0;

    // Generous open white cotton paper breathing on sunlit crests!
    float n_lit = smooth_noise(P * 0.95, 8941u).height;
    float lit_spare = smoothstep(0.56, 0.88, lit_world + 0.15 * n_lit) * (1.0 - geom.crease * 0.78) * (1.0 - geom.h_joint * 0.82);

    // Pass 2: True wet-in-wet Beer-Lambert pigment accumulation (strictly max 2 pigments per seam!)
    float3 abs_pig[3] = { float3(0.0), float3(0.0), float3(0.0) };
    float  load_pig[3] = { 0.0, 0.0, 0.0 };
    float  wet_rim_all = 0.0;
    float  wet_any = 0.0;

    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        WcDrop dr = drops[k];
        if (aqua_t < dr.t_hit) continue;

        float other_wet  = saturate(pig_sum - drop_w[k]);
        float other_near = saturate(near_sum - drop_near[k]);
        float wet_in_wet = max(other_wet, other_near * 0.82);

        // Creeping feathered diffusion into wet neighbour (0 cm against dry paper -> up to 14 cm wet-in-wet!)
        float creep_expand = wet_in_wet * (0.075 + 0.075 * creep_t + 0.050 * finger_n);
        float sgn = ((k & 1) == 0) ? 1.0 : -1.0;
        float3 curl_off = curl_v * (sgn * (0.12 + 0.12 * creep_t) * seam_wet)
                        + float3(0.0, sgn * finger_n * 0.068 * seam_wet, 0.0);
        float3 disp_off = (dr.t_hit < latest_t - 0.05) ? (late_push * seam_ov) : float3(0.0);
        float3 P_mix = P + curl_off + disp_off;

        float4 res = wc_eval_drop_age(dr, P_mix, P, geom, geom.crease, aqua_t, 8201u + uint(k) * 97u, is_floor, creep_expand);
        float age = res.x;
        float splash = res.z;
        float bead_tip = res.w;
        if (age <= -0.22 && splash <= 0.001) continue;

        // CRISP wet edge against dry column stone (0.018s); WIDE FEATHERED BLOOM in wet-in-wet seams & floor!
        float feather_k = max(wet_in_wet, is_floor ? 0.88 : 0.0);
        float edge_lo = lerp(0.000, -0.22, feather_k);
        float edge_hi = lerp(0.018,  0.30, feather_k);
        float body = smoothstep(edge_lo, edge_hi, age);
        if (body <= 0.001 && splash <= 0.001) continue;

        // HARD DARK WET RIM STRICTLY AGAINST DRY PAPER — completely dissolves inside wet-in-wet seams!
        float dry_edge_only = (1.0 - smoothstep(0.04, 0.42, wet_in_wet)) * (is_floor ? 0.30 : 1.0);
        float dry_age = lerp(0.86, 1.32, smoothstep(0.05, 1.35, max(age, 0.0)));
        float rim_front = smoothstep(0.0, 0.012, age) * exp(-pow((age - 0.022) / 0.044, 2.0)) * dry_age * dry_edge_only;
        float reach_rim = body * smoothstep(0.88, 0.98, res.y) * dry_age * 0.65 * dry_edge_only;
        float bead_load = bead_tip * 0.95 * dry_edge_only;

        float interior    = body * lerp(1.00, 0.58, smoothstep(0.04, 0.36, max(age, 0.0)));
        float pool_crease = body * (geom.crease * 0.36 + geom.h_joint * 0.44 + geom.edge_near * 0.14) * lerp(1.0, 0.52, wet_in_wet);

        // Shared water-film dilution + breathing white paper on sunlit crests!
        float shared_film = 1.0 / (1.0 + 0.58 * other_wet);
        float base_load   = (dr.pid == 2) ? 0.80 : 0.58;

        float dens = (interior * base_load * lerp(1.0, 0.14, lit_spare) * shared_film
                    + (rim_front * 1.12 + reach_rim + bead_load) * lerp(1.0, 0.44, lit_spare)
                    + pool_crease * shared_film)
                    + splash * 0.92;
        if (is_floor) dens *= 0.72;

        float gran_k = wc_pigment_gran(dr.pid, tooth, weave);
        abs_pig[k]  = (gran_k * dens) * wc_pigment_K(dr.pid);
        load_pig[k] = dens;

        wet_rim_all = max(wet_rim_all, rim_front);
        wet_any     = max(wet_any, max(body, splash));
    }

    // STRICT 2-PIGMENT-PER-SEAM GUARD: suppress the weakest of 3 pigments wherever all 3 approach -> ZERO brown mud!
    float m_min = min(load_pig[0], min(load_pig[1], load_pig[2]));
    if (m_min > 0.005)
    {
        float sup = smoothstep(0.01, 0.18, m_min);
        if (load_pig[0] <= load_pig[1] && load_pig[0] <= load_pig[2]) abs_pig[0] *= (1.0 - 0.94 * sup);
        else if (load_pig[1] <= load_pig[0] && load_pig[1] <= load_pig[2]) abs_pig[1] *= (1.0 - 0.94 * sup);
        else abs_pig[2] *= (1.0 - 0.94 * sup);
    }

    float3 absorb_total = abs_pig[0] + abs_pig[1] + abs_pig[2];

    // Bold 2B graphite stays crisp beneath the transparent watercolour glaze!
    float pencil_wet = pencil * lerp(0.88, 0.56, saturate(wet_rim_all * 0.8 + wet_any * 0.35));
    float3 under_sheet = lerp(paper_model, graphite, pencil_wet);
    return saturate(under_sheet * exp(-absorb_total));
}
