// Shared volumetric cloud & ground-hugging valley steam density, terrain hollowness,
// Level 1 divergence-free 2-phase curl flow, weather map, 3D model mould SDF, outline shaping,
// and painterly/physically-based Nubis/Hillaire lighting.
#ifndef RENDOM_CLOUD_COMMON
#define RENDOM_CLOUD_COMMON

#include "air_common.slang"

Texture3D<float4> cloud_shape_tex;
Texture3D<float4> cloud_detail_tex;
Texture2D<float4> weather_map;
Texture3D<float>  mould_tex;
Texture2D<float4> terrain_map; // R: ground_z, G: hollowness (mean_z - ground_z), B: slope_x, A: slope_y
SamplerState      cloud_wrap_sampler;
SamplerState      cloud_clamp_sampler;

static const uint EXTRA_FLAG_MAP   = 1u << 24u;
static const uint EXTRA_FLAG_MOULD = 1u << 25u;
static const uint EXTRA_FLAG_GRID  = 1u << 26u;

float cloud_remap(float v, float lo, float hi, float nlo, float nhi)
{
    return nlo + (v - lo) * (nhi - nlo) / max(hi - lo, 1e-5);
}

// Hardware-trilinear divergence-free 3D curl velocity from the precomputed 32^3 L1-cached noise texture
// (4 tiny texture taps instead of 18 ALU smooth_noise calls -> 10x faster and truly divergence-free!).
float3 fast_curl_3d(float3 q, float scale, float3 seed_off)
{
    float3 u = q / max(scale * 1.25, 0.5) + seed_off;
    float e = 0.03125;
    float3 a  = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, u, 0.0).rgb;
    float3 bx = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, u + float3(e, 0.0, 0.0), 0.0).rgb;
    float3 by = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, u + float3(0.0, e, 0.0), 0.0).rgb;
    float3 bz = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, u + float3(0.0, 0.0, e), 0.0).rgb;
    float inv_e = 0.28 / e;
    return float3(
        (by.z - a.z) - (bz.y - a.y),
        (bz.x - a.x) - (bx.z - a.z),
        (bx.y - a.y) - (by.x - a.x)
    ) * inv_e;
}

// Two-phase divergence-free curl flow sampling (zero infinite stretching, zero popping, pure function of time!).
// Blends two half-cycle-shifted curl-advected lookups of the precomputed 128^3 3D noise texture.
float4 sample_flow_3d(
    Texture3D<float4> tex,
    float3 q,
    float scale,
    float3 curl_vel,
    float time,
    float curl_amp,
    float3 seed_off)
{
    if (curl_amp <= 0.01 || dot(curl_vel, curl_vel) <= 1e-6)
        return tex.SampleLevel(cloud_wrap_sampler, q / scale + seed_off, 0.0);

    float period = clamp(scale * 0.14, 3.5, 18.0);
    float ph0 = frac(time / period);
    float ph1 = frac(time / period + 0.5);
    float blend = abs(2.0 * ph0 - 1.0); // 0 when ph0=0.5 (ph1 resets), 1 when ph0=0 or 1 (ph0 resets)!

    float amp = scale * 0.24 * curl_amp;
    float3 u0 = (q - curl_vel * ((ph0 - 0.5) * amp)) / scale + seed_off;
    float3 u1 = (q - curl_vel * ((ph1 - 0.5) * amp)) / scale + seed_off;
    float4 s0 = tex.SampleLevel(cloud_wrap_sampler, u0, 0.0);
    float4 s1 = tex.SampleLevel(cloud_wrap_sampler, u1, 0.0);
    return lerp(s0, s1, blend);
}

// Exact 2D potential-flow parting + Karman alternating lee wake around solid figures & obstacles!
// Deflects noise coordinates smoothly around boots/legs/cloaks and creates swirling lee vortex tails.
void apply_obstacle_wake(
    FroxelParams fp,
    float3 p,
    float2 wdir,
    float2 wperp,
    float wind_speed,
    StructuredBuffer<AirObstacleGpu> air_obstacles,
    inout float3 q,
    inout float density_mul)
{
    uint count = (fp.flags >> 24u) & 0xffu;
    if (count == 0u) return;

    for (uint i = 0u; i < count; ++i)
    {
        AirObstacleGpu ob = air_obstacles[i];
        if (ob.vel_height.z > 1e-4) continue;
        float r = max(ob.pos_radius.w, 0.42);
        float h = max(ob.vel_height.w, 1.0);
        float dz = p.z - ob.pos_radius.z;
        if (dz < -0.5 || dz > h + 1.4) continue;

        float2 rel = p.xy - ob.pos_radius.xy;
        float along = dot(rel, wdir);
        if (along < -3.5 * r || along > 18.0 * r) continue;
        float across = dot(rel, wperp);
        if (abs(across) > 6.0 * r) continue;

        float z_env = smoothstep(-0.35, 0.15, dz) * (1.0 - smoothstep(h * 0.75, h + 1.1, dz));
        float dist2 = dot(rel, rel);
        float r2 = r * r;

        // 1. Potential-flow dipole deflection around the figure/obstacle (streamlines bend left & right!).
        float near_env = exp(-dist2 / max(r2 * 5.5, 0.25)) * z_env;
        if (near_env > 1e-3)
        {
            float denom = max(dist2, r2 * 0.45);
            // Push sample coords inward so streamlines visually bow outward around the cylinder!
            float side_sign = across >= 0.0 ? 1.0 : -1.0;
            float bow = (r2 / denom) * (1.0 - saturate(abs(along) / (2.8 * r))) * 1.35 * r;
            q.xy -= wperp * (side_sign * bow * z_env);
            // Solid silhouette core clear so sand snakes never clip through the figure's body!
            float core = 1.0 - smoothstep(r * 0.65, r * 1.15, sqrt(dist2));
            density_mul *= (1.0 - 0.96 * core * z_env);
        }

        // 2. Downwind Karman alternating twin-vortex wake (0.2*r .. 16*r behind the figure!).
        if (along > 0.15 * r)
        {
            float norm_s = along / max(r, 0.2);
            float w_wake = r * (0.92 + 0.24 * norm_s);
            float lat = exp(-0.5 * (across / w_wake) * (across / w_wake));
            float long_env = smoothstep(0.15 * r, 1.2 * r, along) * (1.0 - smoothstep(7.0 * r, 16.5 * r, along));
            float wake_env = lat * long_env * z_env;
            if (wake_env > 1e-3)
            {
                // Cleared lee pocket immediately behind the ankles/cloak, then closing vortices!
                float pocket_clear = exp(-0.5 * (across / (r * 0.78)) * (across / (r * 0.78)))
                    * smoothstep(0.15 * r, 0.8 * r, along) * (1.0 - smoothstep(2.5 * r, 7.5 * r, along)) * z_env;
                // Alternating Karman vortex shedding wagging downwind!
                float shed_freq = 1.15 / max(r, 0.35);
                float shed_phase = along * shed_freq - fp.time * max(wind_speed, 2.5) * 0.62;
                float wag = sin(shed_phase);
                float curl_z = cos(shed_phase) * (across / max(w_wake, 0.2));
                q.xy -= wperp * (wag * r * 1.15 * wake_env);
                q.z  -= curl_z * r * 0.45 * wake_env;
                // Raised twin-vortex shear rims flanking the cleared lee pocket!
                float rim = exp(-0.5 * pow((abs(across) - w_wake * 0.85) / (w_wake * 0.42), 2.0)) * long_env * z_env;
                density_mul *= (1.0 - 0.82 * pocket_clear) * (1.0 + 0.72 * rim);
            }
        }
    }
}

// Evaluates cloud, valley steam, OR desert crest sand plumes & ankle-high sand snakes at `p`.
void eval_cloud_volume(
    FroxelParams fp,
    AirVolumeGpu v,
    float3 p,
    float time,
    float3 wind_disp,
    float wake_tear,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines,
    StructuredBuffer<AirObstacleGpu> air_obstacles,
    bool detailed,
    inout AirSample acc,
    inout float w_sum)
{
    float3 half_ext = max(v.half_size_radius.xyz, float3(0.05));
    uint shape = uint(round(v.center_shape.w));
    uint mode = uint(round(v.ember_params.w));
    float3 rel = p - v.center_shape.xyz;
    float3 local = rotate(v.inv_turn, rel);

    float softness = max(v.shape_params.w, 0.02);
    float pad = max(softness * min(half_ext.x, min(half_ext.y, half_ext.z)) * 0.35, 0.5);
    if (any(abs(local) > half_ext + pad)) return;

    float h_frac = saturate((local.z + half_ext.z) / max(2.0 * half_ext.z, 1e-4));
    float coverage = v.shape_params.z;
    float h_fall = v.vertical_params.x;
    float anvil = v.vertical_params.y;
    float stylise = v.vertical_params.z;
    float detail_amt = v.shape_params.x;
    uint meta_flags = v.extra_meta.x & 0xff000000u;
    uint seed = v.extra_meta.x & 0x00ffffffu;

    // Optional painted 2D weather / coverage / height / type map (top-down UV over local XY).
    float map_height_scale = 1.0;
    float map_type = 0.5;
    if ((meta_flags & EXTRA_FLAG_MAP) != 0u)
    {
        float2 map_uv = saturate((local.xy / (2.0 * half_ext.xy)) + 0.5);
        float4 wm = weather_map.SampleLevel(cloud_clamp_sampler, map_uv, 0.0);
        coverage *= wm.r;
        map_height_scale = max(wm.g, 0.12);
        map_type = wm.b;
        if (coverage <= 1e-3) return;
    }

    // Wind advection with passing gusts & altitude shear (cloud tops & steam wisps lean downwind!).
    float scale = max(v.shape_params.y, 0.2);
    float gust = v.motion_params.x > 0.01 ? air_gust_factor(fp, p) : 1.0;
    float3 analytic_disp = fp.wind_drift * time;
    float3 eff_disp = dot(wind_disp, wind_disp) >= dot(analytic_disp, analytic_disp) * 0.25
        ? wind_disp
        : analytic_disp;
    float3 wind_off = eff_disp * v.motion_params.x;
    float3 shear = float3(wind_off.xy * (0.28 * h_frac * gust), 0.0);
    float3 q = p - wind_off - shear - float3(0.0, 0.0, v.motion_params.y * time);
    float3 seed_off = float3(float(seed & 255u), float((seed >> 8u) & 255u), float((seed >> 16u) & 255u)) * 0.037;
    float curl_amp = v.motion_params.z * (0.65 + 0.55 * fp.wind_gust.z) * gust;

    float base_density = 0.0;

    if (shape == AIR_SHAPE_MOULD && (meta_flags & EXTRA_FLAG_MOULD) != 0u)
    {
        float3 uvw = (local / (2.0 * half_ext)) + 0.5;
        if (any(uvw < 0.0) || any(uvw > 1.0)) return;
        float sdf = mould_tex.SampleLevel(cloud_clamp_sampler, uvw, 0.0);
        float shell = max(softness * 0.45, 0.04);
        if (sdf > shell * 1.2) return;
        float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(q, scale * 1.15, seed_off) : float3(0.0);
        float4 sh = sample_flow_3d(cloud_shape_tex, q, scale, curl_vel, time, curl_amp * 0.6, seed_off);
        float billow = 0.55 * sh.r + 0.30 * sh.g + 0.15 * sh.b;
        float displaced = sdf - (billow - 0.42) * shell * (0.75 + 0.85 * detail_amt);
        float d = 1.0 - smoothstep(-shell * 0.55, shell * 0.45, displaced);
        if (detailed && detail_amt > 0.02 && d > 0.01)
        {
            float4 det = sample_flow_3d(cloud_detail_tex, q, max(scale * 0.28, 0.15), curl_vel * 1.6, time, curl_amp, seed_off * 2.1);
            float det_fbm = 0.625 * det.r + 0.25 * det.g + 0.125 * det.b;
            float edge_band = 1.0 - smoothstep(0.0, 0.75, d);
            d = saturate(d - (1.0 - det_fbm) * 0.45 * detail_amt * edge_band);
        }
        if (stylise > 0.01)
            d = lerp(d, smoothstep(0.14, 0.32, d), stylise);
        base_density = d;
    }
    else if (shape == AIR_SHAPE_GRID && (meta_flags & EXTRA_FLAG_GRID) != 0u)
    {
        float3 uvw = (local / (2.0 * half_ext)) + 0.5;
        if (any(uvw < 0.0) || any(uvw > 1.0)) return;
        base_density = saturate(mould_tex.SampleLevel(cloud_clamp_sampler, uvw, 0.0));
    }
    else if (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && h_fall > 0.35 && anvil > 0.05)
    {
        // --- DESERT WIND: CREST SAND PLUMES (anvil >= 0.5) & ANKLE-HIGH SAND SNAKES (anvil < 0.5) ---
        // Driven by ONE scene wind + terrain height/slope/crest flow + pulsing gusts + figure wake!
        float2 edge_xy = 1.0 - smoothstep(1.0 - max(softness * 0.5, 0.12), 1.0, abs(local.xy) / half_ext.xy);
        float xy_mask = edge_xy.x * edge_xy.y;
        if (xy_mask <= 1e-4) return;

        float2 tuv = saturate((p.xy - fp.terrain_bounds.xy) * fp.terrain_bounds.zw);
        float4 terr = terrain_map.SampleLevel(cloud_clamp_sampler, tuv, 0.0);
        float ground_z = terr.x;
        float hollow = terr.y;
        float2 slope = terr.zw;
        float above = p.z - ground_z;

        float2 w2 = fp.wind_drift.xy;
        float wlen = length(w2);
        float2 wdir = wlen > 1e-4 ? (w2 / wlen) : float2(0.95, 0.30);
        float2 wperp = float2(-wdir.y, wdir.x);

        // Pulsing traveling gust waves (gusts come and go visibly, never one flat uniform stream).
        float gust_sz = max(fp.wind_gust.x, 12.0);
        float gust_str = saturate(fp.wind_gust.y);
        float g_phase = dot(p.xy - fp.wind_drift.xy * (time * 1.35), wdir) / gust_sz;
        float g_cross = dot(p.xy, wperp) / (gust_sz * 1.15);
        float4 g_tex = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, float3(g_phase * 0.28, g_cross * 0.22, time * 0.055) + seed_off, 0.0);
        float raw_gust = smoothstep(0.24, 0.78, g_tex.r * 0.72 + g_tex.g * 0.28);
        float gust_wave = lerp(0.55, raw_gust, gust_str);
        float gust_boost = 0.14 + 1.85 * gust_wave;

        float obs_mul = 1.0;

        if (anvil >= 0.5)
        {
            // 1. SAND PLUMES TORN FROM DUNE CREST LINES (silky sunlit veils lifting off knife-edge crests,
            //    arching & curling downward over the dark slip face, pulsing and thinning out in gusts)
            if (above < -0.35 || above > 14.0) return;

            float best_plume = 0.0;
            float best_downwind = 0.0;
            if (!detailed)
            {
                float crest_here = saturate((-hollow - 0.06) / 0.85);
                best_plume = crest_here * exp(-max(above, 0.0) * 0.45) * 0.45;
            }
            else
            {
                // 6 smoothly overlapping upwind taps along -wdir trace continuous silky banners
                // straight off every knife-edge crest and arch them over the shadowed slip face!
                static const float UP_DISTS[6] = { 0.5, 1.8, 4.0, 7.2, 11.8, 18.0 };
                float w_plume_sum = 0.0;
                float d_acc = 0.0;
                [unroll]
                for (int ui = 0; ui < 6; ++ui)
                {
                    float d_up = UP_DISTS[ui];
                    float2 up_xy = p.xy - wdir * d_up;
                    float2 uuv = saturate((up_xy - fp.terrain_bounds.xy) * fp.terrain_bounds.zw);
                    float4 ut = terrain_map.SampleLevel(cloud_clamp_sampler, uuv, 0.0);
                    // Sharp negative hollowness identifies knife-edge dune crests cleanly.
                    float crest = saturate((-ut.y - 0.12) / 0.90);
                    float lee_drop = ut.x - ground_z;
                    float is_lee = smoothstep(-0.25, 0.50, lee_drop + 0.15)
                        * saturate((0.12 - dot(wdir, slope)) * 2.8 + 0.40);
                    if (crest * is_lee <= 0.02) continue;

                    // Veil lifts off the knife-edge crest (higher during gusts), arcs, and curls over the slip face!
                    float lift = 0.28 + 0.17 * d_up * gust_boost - 0.011 * d_up * d_up;
                    float plume_z = ut.x + lift;
                    float plume_half_h = 0.42 + 0.14 * d_up;
                    float z_delta = p.z - plume_z;
                    float v_env = exp(-0.5 * (z_delta / plume_half_h) * (z_delta / plume_half_h));
                    float reach = 9.0 + 22.0 * gust_wave;
                    float fade_d = exp(-d_up / max(reach, 3.5)) * smoothstep(0.0, 0.7, d_up + 0.45);
                    float cand = crest * is_lee * v_env * fade_d;
                    best_plume = max(best_plume, cand);
                    w_plume_sum += cand;
                    d_acc += d_up * cand;
                }
                if (w_plume_sum > 1e-4)
                    best_downwind = d_acc / w_plume_sum;
            }
            if (best_plume <= 0.02) return;

            // Lee-rotor curl over the shadowed slip face: streamlines roll downward & curl back under the crest.
            float rotor_angle = best_downwind * 0.26 - time * 2.4;
            float3 q_plume = q - wind_off * 0.72; // Wind accelerates sharply over knife-edge crests!
            q_plume.xy -= wdir * (sin(rotor_angle) * 1.65 * saturate(best_downwind / 5.5));
            q_plume.z  += cos(rotor_angle) * 0.85 * saturate(best_downwind / 4.5);
            apply_obstacle_wake(fp, p, wdir, wperp, wlen, air_obstacles, q_plume, obs_mul);

            // Fine, wind-streaked thin sand veil (7:1 along wind) torn by divergence-free 2-phase curl.
            float3 qs = float3(
                dot(q_plume.xy, wdir) * 0.15,
                dot(q_plume.xy, wperp) * 1.45,
                q_plume.z * 1.85
            );
            float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(qs, scale * 0.80, seed_off) : float3(0.0);
            float4 sh = sample_flow_3d(cloud_shape_tex, qs, scale, curl_vel, time, curl_amp * 1.25, seed_off);
            float veil = 0.56 * sh.r + 0.29 * sh.g + 0.15 * sh.b;
            float thresh = saturate(1.0 - coverage * (0.45 + 0.65 * gust_wave));
            float d = saturate(cloud_remap(veil, thresh * 0.74, 0.90, 0.0, 1.0));
            d = pow(d, 1.15);
            if (detailed && detail_amt > 0.01 && d > 0.01)
            {
                float4 det = sample_flow_3d(cloud_detail_tex, qs * float3(0.75, 1.75, 1.9), max(scale * 0.26, 0.6), curl_vel * 1.6, time, curl_amp * 1.3, seed_off * 2.1);
                float strand = 0.62 * det.r + 0.26 * det.g + 0.12 * det.b;
                d *= lerp(1.0, smoothstep(0.16, 0.80, strand), detail_amt * 0.82);
            }
            float above_sand = smoothstep(-0.20, 0.16, above);
            base_density = d * best_plume * gust_boost * above_sand * xy_mask * obs_mul;
        }
        else
        {
            // 2. ANKLE-HIGH SNAKES OF SAND RUNNING LOW OVER THE GROUND & CURLING ROUND SOLID BODIES
            if (above < -0.10 || above > 1.45) return;

            float snake_h = 0.68 * (0.52 + 0.78 * gust_wave);
            float v_mask = smoothstep(-0.06, 0.04, above) * (1.0 - smoothstep(snake_h * 0.38, snake_h * 1.55, above));
            if (v_mask <= 1e-4) return;

            // Wind speeds up over crests and follows terrain slope cleanly.
            float crest_boost = 1.0 + 0.65 * saturate(-hollow / 1.6);
            float3 q_snake = p - wind_off * crest_boost;
            q_snake.z = above * 2.6;

            // Potential-flow parting around solid bodies + alternating Karman twin-vortex wake behind them.
            apply_obstacle_wake(fp, p, wdir, wperp, wlen * crest_boost, air_obstacles, q_snake, obs_mul);

            // Distinct luminous sinuous sand snakes weaving diagonally up the windward face!
            float s_along = dot(q_snake.xy, wdir);
            float s_across = dot(q_snake.xy, wperp);
            float slither = sin(s_along * 0.22 + s_across * 0.14) * 1.85 + cos(s_along * 0.50 - time * 3.6) * 0.65;
            float3 qs = float3(
                s_along * 0.12,
                (s_across + slither) * 2.15,
                q_snake.z
            );

            float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(qs, scale * 0.70, seed_off) : float3(0.0);
            float4 sh = sample_flow_3d(cloud_shape_tex, qs, scale, curl_vel, time, curl_amp * 1.20, seed_off);
            float ribbon = 0.55 * sh.r + 0.30 * sh.g + 0.15 * sh.b;
            float thresh = saturate(1.0 - coverage * (0.44 + 0.62 * gust_wave));
            float d = saturate(cloud_remap(ribbon, thresh * 0.76, 0.92, 0.0, 1.0));
            d = smoothstep(0.12, 0.74, d);
            if (detailed && detail_amt > 0.01 && d > 0.01)
            {
                float4 det = sample_flow_3d(cloud_detail_tex, qs * float3(0.65, 1.9, 1.5), max(scale * 0.24, 0.5), curl_vel * 1.5, time, curl_amp, seed_off * 1.7);
                float grain = 0.60 * det.r + 0.28 * det.g + 0.12 * det.b;
                d *= lerp(1.0, smoothstep(0.20, 0.80, grain), detail_amt * 0.78);
            }
            base_density = d * v_mask * gust_boost * xy_mask * obs_mul;
        }
    }
    else if (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && h_fall > 0.35)
    {
        // --- GROUND-HUGGING VALLEY STEAM: TORN WIND-SHREDDED WISPS BETWEEN TREES ---
        // Pools in valley hollows, tears into horizontal/diagonal shreds along terrain slopes & gusts!
        float2 edge_xy = 1.0 - smoothstep(1.0 - max(softness * 0.55, 0.15), 1.0, abs(local.xy) / half_ext.xy);
        float xy_mask = edge_xy.x * edge_xy.y;
        uint out_cnt = v.extra_meta.w & 0xffffu;
        if (out_cnt >= 3u)
        {
            uint out_off = v.extra_meta.w >> 16u;
            float d2d = outline_sdf_2d(local.xy, air_outlines, out_off, out_cnt);
            float feather = max(softness * min(half_ext.x, half_ext.y) * 0.45, 0.35);
            xy_mask *= 1.0 - smoothstep(-feather, feather, d2d);
        }
        if (xy_mask <= 1e-4) return;

        float2 tuv = saturate((p.xy - fp.terrain_bounds.xy) * fp.terrain_bounds.zw);
        float4 terr = terrain_map.SampleLevel(cloud_clamp_sampler, tuv, 0.0);
        float ground_z = terr.x;
        // Positive hollowness in valley basins & gullies; gentle bias so shreds travel across flanks too.
        float hollow = saturate((terr.y + 32.0) / 95.0);
        float above = p.z - ground_z;

        // Maximum possible steam bank height over ground (scaled by box height & hollow pooling!).
        float max_bank = half_ext.z * 0.48 * (0.42 + 0.88 * hollow);
        if (above < -18.0 || above > max_bank * 1.45) return;

        // Stretch strongly along wind direction so steam breaks into drifting horizontal/diagonal shreds
        // that visibly travel, tear over ridges, dissolve, and reform (never a stationary vertical column).
        float2 w2 = fp.wind_drift.xy;
        float wlen = length(w2);
        float2 wdir = wlen > 1e-4 ? (w2 / wlen) : float2(0.85, 0.52);
        float2 wperp = float2(-wdir.y, wdir.x);
        float slope_shear = clamp(dot(wdir, terr.zw), -1.0, 1.0);
        // Advect macro-shred packets cleanly across the full terrain at true wind speed (independent of small fog_air_grid).
        float3 drift_world = float3(fp.wind_drift.xy * (time * max(v.motion_params.x, 0.0)), 0.0);
        float3 q_world = p - drift_world - shear - float3(0.0, 0.0, v.motion_params.y * time);
        float3 q_stream = float3(
            dot(q_world.xy, wdir) * 0.34,
            dot(q_world.xy, wperp) * 1.55,
            (q_world.z - slope_shear * 24.0) * 2.75
        );

        // Large traveling macro-packet field carries whole steam masses across the valley so they drift & dissolve!
        float3 q_pack = float3(
            dot((p - drift_world * 1.35).xy, wdir) * 0.45,
            dot((p - drift_world * 1.35).xy, wperp) * 0.95,
            p.z * 0.35 + time * 4.5
        );
        float pack_n = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, q_pack / (scale * 1.85) + seed_off * 1.3, 0.0).r;
        float packet = smoothstep(0.24, 0.80, pack_n);

        // Two-phase curl-advected 3D billows + fine wispy tendrils at the top edge!
        float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(q_stream, scale * 1.05, seed_off) : float3(0.0);
        float4 sh = sample_flow_3d(cloud_shape_tex, q_stream, scale, curl_vel, time, curl_amp * 1.15, seed_off);
        float billow = 0.55 * sh.r + 0.30 * sh.g + 0.15 * sh.b;

        // Domain warp for organic wispy shreds along the ridge shoulders.
        float local_top = max_bank * (0.38 + 0.96 * billow) * (0.68 + 0.55 * packet);
        float edge_w = max(local_top * softness * 0.72, 4.0);
        float top_edge = 1.0 - smoothstep(max(local_top - edge_w, 1.0), local_top + edge_w * 0.45, above);
        float bot_edge = smoothstep(-14.0, 5.0, above);
        float vert_mask = top_edge * bot_edge;
        if (vert_mask <= 1e-4) return;

        // Open holes & traveling shreds: macro packets sweep across the valley and tear over ridges.
        float pocket = saturate(billow * (0.48 + 0.72 * packet) * (0.72 + 0.38 * hollow));
        float thresh = saturate(1.0 - coverage * (0.68 + 0.34 * hollow));
        float d = saturate(cloud_remap(pocket, thresh * 0.78, 0.94, 0.0, 1.0)) * vert_mask * xy_mask;

        if (detailed && detail_amt > 0.01 && d > 0.005)
        {
            float top_band = smoothstep(local_top * 0.30, local_top, above);
            float4 det = sample_flow_3d(
                cloud_detail_tex,
                q_stream * float3(0.85, 1.45, 1.75),
                max(scale * 0.24, 1.5),
                curl_vel * (1.3 + 1.5 * top_band),
                time,
                curl_amp * (1.0 + 0.8 * top_band),
                seed_off * 1.9
            );
            float wisp = 0.60 * det.r + 0.28 * det.g + 0.12 * det.b;
            float erode = (1.0 - wisp) * (0.28 + 0.30 * top_band) * detail_amt;
            d = saturate(cloud_remap(d, erode, 1.0, 0.0, 1.0));
        }

        // Extra vertical fade near top of volume box so no hard box ceiling ever shows.
        float box_top = 1.0 - smoothstep(0.80, 1.0, h_frac);
        base_density = d * box_top;
    }
    else if (mode == AIR_MODE_CLOUD)
    {
        float mask = 1.0;
        if (shape == AIR_SHAPE_SPHERE)
        {
            float r = length(local / half_ext);
            if (r >= 1.0) return;
            mask = 1.0 - smoothstep(max(0.0, 1.0 - softness * 1.4), 1.0, r);
        }
        else if (shape == AIR_SHAPE_SLAB)
        {
            float2 edge_xy = 1.0 - smoothstep(1.0 - softness * 0.45, 1.0, abs(local.xy) / half_ext.xy);
            mask = edge_xy.x * edge_xy.y;
        }
        else
        {
            float3 edge = 1.0 - smoothstep(max(0.0, 1.0 - softness), 1.0, abs(local) / half_ext);
            mask = edge.x * edge.y * edge.z;
        }

        uint out_cnt = v.extra_meta.w & 0xffffu;
        if (out_cnt >= 3u)
        {
            uint out_off = v.extra_meta.w >> 16u;
            float d2d = outline_sdf_2d(local.xy, air_outlines, out_off, out_cnt);
            float feather = max(softness * min(half_ext.x, half_ext.y) * 0.45, 0.35);
            mask *= 1.0 - smoothstep(-feather, feather, d2d);
        }
        if (mask <= 1e-4) return;

        float hz = h_frac / map_height_scale;
        if (hz > 1.02) return;
        float flat_bottom = smoothstep(0.0, lerp(0.22, 0.07, h_fall), hz);
        float top_round = 1.0 - smoothstep(lerp(0.55, 0.32, h_fall), 1.0, hz);
        float anvil_shelf = max(anvil, saturate((map_type - 0.65) * 3.0))
            * smoothstep(0.62, 0.84, hz) * (1.0 - smoothstep(0.88, 1.0, hz)) * 0.95;
        float height_grad = saturate(flat_bottom * (top_round + anvil_shelf));
        if (height_grad <= 1e-4) return;

        float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(q, scale * 1.15, seed_off) : float3(0.0);
        float4 sh = sample_flow_3d(cloud_shape_tex, q, scale, curl_vel, time, curl_amp * 0.5, seed_off);
        float low_freq_fbm = 0.625 * sh.g + 0.25 * sh.b + 0.125 * sh.a;
        float base_cloud = saturate(cloud_remap(sh.r, -(1.0 - low_freq_fbm), 1.0, 0.0, 1.0));

        float shaped = base_cloud * height_grad * mask;
        float thresh = 1.0 - saturate(coverage * mask);
        float d = saturate(cloud_remap(shaped, thresh * 0.82, 1.0, 0.0, 1.0));

        if (detailed && detail_amt > 0.01 && d > 0.005)
        {
            float4 det = sample_flow_3d(cloud_detail_tex, q, max(scale * 0.24, 0.25), curl_vel * 1.3, time, curl_amp, seed_off * 1.7);
            float hf_fbm = 0.625 * det.r + 0.25 * det.g + 0.125 * det.b;
            float hf_mod = lerp(hf_fbm, 1.0 - hf_fbm, saturate(hz * 2.2));
            float erode = hf_mod * 0.42 * detail_amt * (1.0 - 0.55 * d);
            d = saturate(cloud_remap(d, erode, 1.0, 0.0, 1.0));
        }

        if (stylise > 0.01)
            d = lerp(d, smoothstep(0.08, 0.24, d), stylise);
        base_density = d;
    }
    else
    {
        eval_air_volume(v, p, time, wind_disp, wake_tear, air_paths, air_outlines, acc, w_sum);
        return;
    }

    if (v.motion_params.x > 0.01 && abs(wake_tear) > 1e-3)
    {
        float torn = smoothstep(0.05, 0.65, wake_tear);
        float roll = smoothstep(0.05, 0.55, -wake_tear);
        base_density *= (1.0 - 0.90 * torn) * (1.0 + 0.50 * roll);
    }

    float sigma_t = max(v.albedo_dense.w * base_density, 0.0);
    if (sigma_t <= 1e-6) return;

    float absorb = saturate(v.scatter_params.x);
    float3 albedo = saturate(v.albedo_dense.rgb) * (1.0 - absorb);
    acc.scatter_coeff += albedo * sigma_t;
    acc.sigma_t       += sigma_t;
    acc.phase_g       += v.scatter_params.y * sigma_t;
    acc.phase_back    += v.scatter_params.z * sigma_t;
    acc.multi_scatter += v.scatter_params.w * sigma_t;
    acc.shadow_weight += v.vertical_params.w * sigma_t;
    acc.ambient_scale += v.motion_params.w * sigma_t;
    acc.stylise       += stylise * sigma_t;
    w_sum             += sigma_t;
}

// filter_mode: 0 = all volumes, 1 = clouds only (shadow map), 2 = clouds + ground-hugging steam/sand (skip near froxel)
AirSample eval_cloud_field(
    LookStage st,
    FroxelParams fp,
    float3 p,
    StructuredBuffer<AirVolumeGpu> volumes,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines,
    StructuredBuffer<AirObstacleGpu> air_obstacles,
    uint filter_mode,
    bool detailed,
    out float height_norm)
{
    AirSample acc = {};
    float w_sum = 0.0;
    float h_acc = 0.0;

    float4 wind4 = float4(fp.wind_drift * fp.time, 0.0);
#if FOG_WIND
    wind4 = fog_wind_sample(p);
#endif

    for (uint i = 0u; i < fp.volume_count; ++i)
    {
        AirVolumeGpu v = volumes[i];
        if (uint(round(v.center_shape.w)) == AIR_SHAPE_RIBBON) continue;
        uint mode = uint(round(v.ember_params.w));
        bool is_ground_steam = (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && v.vertical_params.x > 0.35);
        if (filter_mode == 1u && mode != AIR_MODE_CLOUD) continue;
        if (filter_mode == 2u && mode != AIR_MODE_CLOUD && !is_ground_steam) continue;
        float prev_w = w_sum;
        eval_cloud_volume(fp, v, p, fp.time, wind4.xyz, wind4.w, air_paths, air_outlines, air_obstacles, detailed, acc, w_sum);
        float dw = w_sum - prev_w;
        if (dw > 1e-7)
        {
            float3 local = rotate(v.inv_turn, p - v.center_shape.xyz);
            float hf = saturate((local.z + v.half_size_radius.z) / max(2.0 * v.half_size_radius.z, 1e-4));
            h_acc += hf * dw;
        }
    }

    height_norm = w_sum > 1e-7 ? saturate(h_acc / w_sum) : 0.5;
    if (w_sum > 1e-7)
    {
        float inv_w = 1.0 / w_sum;
        acc.phase_g       *= inv_w;
        acc.phase_back    *= inv_w;
        acc.multi_scatter *= inv_w;
        acc.shadow_weight *= inv_w;
        acc.ambient_scale *= inv_w;
        acc.stylise       *= inv_w;
    }
    return acc;
}

// World-space cloud shadow lookup from the 2D shadow map (`1.0` lit, `0.0` dark cloud shadow).
float sample_cloud_shadow(Texture2D<float> shadow_map, SamplerState samp, float4 bounds, float3 p, float3 sun_dir)
{
    if (bounds.z <= 0.0) return 1.0;
    // Project along sun_dir onto the cloud base plane `z = bounds.w`.
    float dz = max(bounds.w - p.z, 0.0);
    float2 proj = p.xy + sun_dir.xy * (dz / max(sun_dir.z, 0.12));
    float2 uv = (proj - bounds.xy) * bounds.z;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 1.0;
    float edge = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    float trans = shadow_map.SampleLevel(samp, uv, 0.0);
    return lerp(1.0, saturate(trans), edge);
}

#endif
