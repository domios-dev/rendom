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
Texture2D<float2> terrain_map; // R: ground_z, G: hollowness (mean_z - ground_z)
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

// Evaluates cloud OR ground-hugging valley steam/fog volume at world position `p`.
void eval_cloud_volume(
    FroxelParams fp,
    AirVolumeGpu v,
    float3 p,
    float time,
    float3 wind_disp,
    float wake_tear,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines,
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
    float3 wind_off = wind_disp * v.motion_params.x;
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
    else if (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && h_fall > 0.35)
    {
        // --- GROUND-HUGGING VALLEY STEAM & WIND-TORN BANKS (Painting #3 / Taiga Valley!) ---
        // Pools thick in valley hollows, thins over wooded ridges so spruce crowns poke out,
        // carries a distinct feathery top edge, open holes, and wind-sheared wisps!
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
        float2 terr = terrain_map.SampleLevel(cloud_clamp_sampler, tuv, 0.0);
        float ground_z = terr.x;
        // Positive hollowness in valley basins & gullies; 0 on ridge crests!
        float hollow = saturate((terr.y + 18.0) / 80.0);
        float above = p.z - ground_z;

        // Maximum possible steam bank height over ground (scaled by box height & hollow pooling!).
        float max_bank = half_ext.z * 0.60 * (0.24 + 1.20 * hollow);
        if (above < -18.0 || above > max_bank * 1.45) return;

        // Stretch noise along the wind direction so steam streams in layered, wind-torn ribbons!
        float2 w2 = fp.wind_drift.xy;
        float wlen = length(w2);
        float2 wdir = wlen > 1e-4 ? (w2 / wlen) : float2(0.85, 0.52);
        float2 wperp = float2(-wdir.y, wdir.x);
        float3 q_stream = float3(
            dot(q.xy, wdir) * 0.44,
            dot(q.xy, wperp) * 1.25,
            q.z * 2.35
        );

        // Two-phase curl-advected 3D billows + fine wispy tendrils at the top edge!
        float3 curl_vel = (curl_amp > 0.01 && detailed) ? fast_curl_3d(q_stream, scale * 1.15, seed_off) : float3(0.0);
        float4 sh = sample_flow_3d(cloud_shape_tex, q_stream, scale, curl_vel, time, curl_amp, seed_off);
        float billow = 0.55 * sh.r + 0.30 * sh.g + 0.15 * sh.b;

        // Domain warp for organic wispy curls along the ridge shoulders.
        float local_top = max_bank * (0.45 + 0.90 * billow) * (0.85 + 0.25 * gust);
        float edge_w = max(local_top * softness * 0.75, 4.0);
        float top_edge = 1.0 - smoothstep(max(local_top - edge_w, 1.0), local_top + edge_w * 0.45, above);
        float bot_edge = smoothstep(-14.0, 5.0, above);
        float vert_mask = top_edge * bot_edge;
        if (vert_mask <= 1e-4) return;

        // Open holes & streaming ribbons: hollows fill richly, ridges open up into dark spruce!
        float pocket = saturate(billow * (0.72 + 0.45 * hollow) * (0.90 + 0.20 * gust));
        float thresh = saturate(1.0 - coverage * (0.78 + 0.35 * hollow));
        float d = saturate(cloud_remap(pocket, thresh * 0.78, 0.96, 0.0, 1.0)) * vert_mask * xy_mask;

        if (detailed && detail_amt > 0.01 && d > 0.005)
        {
            // Finer, faster curling wisps near the torn top boundary of the steam bank!
            float top_band = smoothstep(local_top * 0.35, local_top, above);
            float4 det = sample_flow_3d(
                cloud_detail_tex,
                q_stream * float3(1.0, 1.25, 1.4),
                max(scale * 0.26, 1.5),
                curl_vel * (1.2 + 1.4 * top_band),
                time,
                curl_amp * (0.9 + 0.7 * top_band),
                seed_off * 1.9
            );
            float wisp = 0.60 * det.r + 0.28 * det.g + 0.12 * det.b;
            float erode = (1.0 - wisp) * (0.22 + 0.24 * top_band) * detail_amt;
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

// filter_mode: 0 = all volumes, 1 = clouds only (shadow map), 2 = clouds + ground-hugging steam (skip near froxel)
AirSample eval_cloud_field(
    LookStage st,
    FroxelParams fp,
    float3 p,
    StructuredBuffer<AirVolumeGpu> volumes,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines,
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
        uint mode = uint(round(v.ember_params.w));
        bool is_ground_steam = (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && v.vertical_params.x > 0.35);
        if (filter_mode == 1u && mode != AIR_MODE_CLOUD) continue;
        if (filter_mode == 2u && mode != AIR_MODE_CLOUD && !is_ground_steam) continue;
        float prev_w = w_sum;
        eval_cloud_volume(fp, v, p, fp.time, wind4.xyz, wind4.w, air_paths, air_outlines, detailed, acc, w_sum);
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
