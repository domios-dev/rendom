// Unified volumetric air types, froxel frustum mapping, phase scattering,
// multi-scattering approximation, procedural billow/smoke/fog evaluation,
// and shared 3D light grid bridge.
#ifndef RENDOM_AIR_COMMON
#define RENDOM_AIR_COMMON

#include "fog.slang"

static const uint AIR_SHAPE_BOX    = 0u;
static const uint AIR_SHAPE_SPHERE = 1u;
static const uint AIR_SHAPE_SLAB   = 2u;
static const uint AIR_SHAPE_PATH   = 3u;
static const uint AIR_SHAPE_MOULD  = 4u;
static const uint AIR_SHAPE_GRID   = 5u;
static const uint AIR_SHAPE_RIBBON = 6u;

static const uint AIR_MODE_FOG   = 0u;
static const uint AIR_MODE_CLOUD = 1u;
static const uint AIR_MODE_SMOKE = 2u;

struct FroxelParams
{
    uint3  dims;            uint volume_count;
    float  z_far;           float log_k;        float inv_log_k;    uint global_fog;
    float3 cam_forward;     float time;
    float3 wind_drift;      uint flags;         // bit 0: has_cloud_shadow, bit 1: has_light_grid, bit 2: has_clouds, bit 3: has_terrain
    float4 cloud_shadow_bounds; // xy: world origin, z: inv_size, w: ref_z (> 0 means active)
    float4 wind_gust;       // x: gust_size, y: gust_strength, z: turbulence, w: irregularity
    float4 terrain_bounds;  // xy: world origin, zw: inv_span_xy (z > 0 means active)
    float4 terrain_z_range; // x: min_z, y: max_z, z: cloud_step (2 at 1080p, 4 at 4K), w: has_froxel_media (1 or 0)
};

// One named 3D air volume in world space (160 bytes, 10 x float4).
struct AirVolumeGpu
{
    float4 center_shape;      // xyz: world center, w: shape kind (as float 0..5)
    float4 half_size_radius;  // xyz: local half-extents, w: tube radius for path
    float4 inv_turn;          // unit quaternion world -> local
    float4 albedo_dense;      // rgb: scattering albedo, w: extinction density (1/m)
    float4 scatter_params;    // x: absorb, y: forward, z: back, w: multi_scatter
    float4 shape_params;      // x: detail, y: scale, z: coverage, w: softness
    float4 vertical_params;   // x: height_fall, y: anvil, z: stylise, w: shadow
    float4 motion_params;     // x: wind, y: rise, z: curl, w: ambient
    float4 ember_params;      // rgb: ember_colour * embers, w: mode (0=fog,1=cloud,2=smoke)
    uint4  extra_meta;        // x: seed, y: path_offset, z: path_count, w: (outline_off << 16) | outline_count
};

struct AirSample
{
    float3 scatter_coeff; // albedo * sigma_s
    float  sigma_t;       // total extinction (sigma_s + sigma_a)
    float3 emission;      // emissive radiance (embers / firelight)
    float  phase_g;       // primary forward anisotropy
    float  phase_back;    // secondary back-scatter anisotropy
    float  multi_scatter; // multi-scatter energy weight
    float  shadow_weight; // self-shadow strength
    float  ambient_scale; // sky / probe-grid multiplier
    float  stylise;       // 0 naturalistic .. 1 carved/painted
};

// Sub-metre solid obstacle / person capsule for potential-flow parting and Karman lee wake!
struct AirObstacleGpu
{
    float4 pos_radius; // xyz: foot center (world), w: radius (m)
    float4 vel_height; // xyz: velocity (m/s), w: height (m)
};

// --- Froxel depth curve: continuous from 0 at camera lens to z_far, fine near / coarse far ---
float froxel_u_to_z(FroxelParams fp, float u)
{
    float k = exp(fp.log_k);
    return fp.z_far * (exp(saturate(u) * fp.log_k) - 1.0) / max(k - 1.0, 1e-5);
}

float froxel_z_to_u(FroxelParams fp, float vz)
{
    float k = exp(fp.log_k);
    float t = max(vz, 0.0) / max(fp.z_far, 1e-4);
    return saturate(log(1.0 + t * (k - 1.0)) * fp.inv_log_k);
}

// Unnormalized camera ray vector whose dot with cam_forward equals 1.0.
float3 froxel_ray_unnorm(float2 uv)
{
    return frame.middle + frame.right * (2.0 * uv.x - 1.0) + frame.up * (1.0 - 2.0 * uv.y);
}

// Deterministic 3D hash -> [0, 1) (stateless: zero temporal history dependency).
float3 air_hash3(uint3 p, uint seed)
{
    uint h = p.x * 1664525u ^ p.y * 1013904223u ^ p.z * 2246822519u ^ seed * 3266489917u;
    uint x = mix_bits(h);
    uint y = mix_bits(h + 0x9e3779b9u);
    uint z = mix_bits(h + 0x85ebca6bu);
    return float3(randomUnit(x), randomUnit(y), randomUnit(z));
}

// --- Phase functions & multi-scattering ---
float air_hg(float cos_theta, float g)
{
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

float air_dual_hg(float cos_theta, float g_fwd, float g_back, float blend)
{
    return lerp(air_hg(cos_theta, g_back), air_hg(cos_theta, g_fwd), blend);
}

// Energy-conserving 4-octave multi-scattering (Wrenninge 2013 / Hillaire 2020):
// Exact single scatter in thin air (tau -> 0); rich luminous multi-scatter inside thick clouds/fog/smoke.
float air_multi_scatter(float tau_sun, float cos_theta, float g_fwd, float g_back, float ms_weight)
{
    float single = exp(-tau_sun) * air_dual_hg(cos_theta, g_fwd, g_back, 0.75);
    if (tau_sun <= 1e-4 || ms_weight <= 1e-4) return single;
    float thick = 1.0 - exp(-tau_sun * 1.2);
    float ms = 0.0;
    float a = 0.52 * saturate(ms_weight * 0.8);
    float b = 0.45;
    float c = 0.52;
    [unroll]
    for (int oct = 1; oct < 4; ++oct)
    {
        ms += a * exp(-tau_sun * b) * air_dual_hg(cos_theta, g_fwd * c, g_back * c, 0.65);
        a *= 0.52;
        b *= 0.45;
        c *= 0.52;
    }
    return single + thick * ms;
}

// Beer-Powder term (Nubis 2015) for cloud silver-lining & billow contrast.
float air_powder(float tau, float cos_theta)
{
    float powder = 1.0 - exp(-tau * 2.0);
    return lerp(1.0, lerp(0.55, 1.0, powder), saturate(0.5 - 0.5 * cos_theta));
}

// --- Shared 3D Light Grid hook (matches Turner's light_grid.slang v1 contract) ---
#ifndef RENDOM_LIGHT_GRID
#define RENDOM_LIGHT_GRID
struct LightGridSample
{
    float3 irradiance;
    float  sky_vis;
    float  coverage;
};

// Stub until Turner's light_grid.slang is enabled: returns coverage=0 so air falls
// back cleanly to directional sky + ground-bounce ambient.
LightGridSample sampleLightGridVolume(float3 world_pos, float3 ray_dir, float phase_g)
{
    LightGridSample s = { float3(0.0), 1.0, 0.0 };
    return s;
}
#endif

// Directional sky + warm ground bounce fallback when outside light grid cascades.
float3 air_fallback_ambient(LookStage st, float3 p, float3 ray_dir, float height_frac, float stylise, float is_cloud)
{
    float3 sky_top = sky_light(st.sky, float3(0.0, 0.0, 1.0)) + st.sky.fill;
    float3 sky_hor = sky_light(st.sky, normalize(float3(ray_dir.xy, 0.12))) + st.sky.fill;
    float3 key_col = st.key.strength > 0.0 ? st.key.colour * st.key.strength : float3(0.0);
    // Warm terrain-bounced lift on undersides; stronger for open-sky clouds than dark night fog.
    float3 ground_bounce = (0.18 * sky_hor + (0.012 + 0.038 * is_cloud) * key_col) * float3(1.06, 0.96, 0.85);
    float up = saturate(height_frac);
    float3 env = lerp(ground_bounce + 0.28 * sky_hor, sky_top + 0.45 * sky_hor, lerp(0.20, 1.0, up));
    if (stylise > 0.0)
    {
        float3 cool_shadow = lerp(float3(0.20, 0.30, 0.52), float3(0.72, 0.80, 0.95), up)
            * max(brightness(sky_top + key_col * 0.22), 0.10);
        env = lerp(env, cool_shadow, 0.50 * stylise);
    }
    return env * lerp(0.55, 1.15, is_cloud);
}

// --- Level 1 Flow: Divergence-free 3D curl noise + traveling wind gusts ---
// Analytic curl of a 3D vector potential (Bridson et al. 2007): incompressible eddies with zero divergence.
float3 air_curl_velocity(float3 p, float scale, uint seed)
{
    float inv_s = 1.0 / max(scale, 0.25);
    float3 u = p * inv_s;
    float eps = 0.08;
    // Three decorrelated scalar potentials Psi = (px, py, pz).
    float px_yp = smooth_noise(u + float3(0.0, eps, 0.0), seed + 71u).height;
    float px_ym = smooth_noise(u - float3(0.0, eps, 0.0), seed + 71u).height;
    float px_zp = smooth_noise(u + float3(0.0, 0.0, eps), seed + 71u).height;
    float px_zm = smooth_noise(u - float3(0.0, 0.0, eps), seed + 71u).height;

    float py_xp = smooth_noise(u + float3(eps, 0.0, 0.0) + float3(11.3, 4.7, 2.1), seed + 89u).height;
    float py_xm = smooth_noise(u - float3(eps, 0.0, 0.0) + float3(11.3, 4.7, 2.1), seed + 89u).height;
    float py_zp = smooth_noise(u + float3(0.0, 0.0, eps) + float3(11.3, 4.7, 2.1), seed + 89u).height;
    float py_zm = smooth_noise(u - float3(0.0, 0.0, eps) + float3(11.3, 4.7, 2.1), seed + 89u).height;

    float pz_xp = smooth_noise(u + float3(eps, 0.0, 0.0) + float3(3.9, 13.1, 7.7), seed + 107u).height;
    float pz_xm = smooth_noise(u - float3(eps, 0.0, 0.0) + float3(3.9, 13.1, 7.7), seed + 107u).height;
    float pz_yp = smooth_noise(u + float3(0.0, eps, 0.0) + float3(3.9, 13.1, 7.7), seed + 107u).height;
    float pz_ym = smooth_noise(u - float3(0.0, eps, 0.0) + float3(3.9, 13.1, 7.7), seed + 107u).height;

    float inv_2e = 0.5 / eps;
    return float3(
        (pz_yp - pz_ym) - (py_zp - py_zm),
        (px_zp - px_zm) - (pz_xp - pz_xm),
        (py_xp - py_xm) - (px_yp - px_ym)
    ) * inv_2e;
}

// Coherent traveling gust multiplier driven by scene.wind (gust_size, gust_strength, turbulence).
float air_gust_factor(FroxelParams fp, float3 p)
{
    float g_str = fp.wind_gust.y;
    if (g_str <= 1e-4) return 1.0;
    float g_size = max(fp.wind_gust.x, 2.0);
    // Gust fronts travel slightly faster than mean wind so gusts visibly sweep across ridges & valleys!
    float3 gp = (p - fp.wind_drift * (fp.time * 1.45)) / g_size;
    float wave = 0.5 + 0.5 * smooth_noise(gp, 613u).height;
    float pulse = smoothstep(0.25, 0.85, wave);
    return 1.0 + g_str * (pulse * 1.4 - 0.35);
}

// --- Procedural 3D FBM + Billow noise (built on RENDOM's smooth_noise) ---
float air_fbm(float3 p, uint seed)
{
    float v = 0.55 * smooth_noise(p, seed).height;
    v += 0.30 * smooth_noise(p * 2.07 + float3(13.1, 7.4, 5.2), seed + 17u).height;
    v += 0.15 * smooth_noise(p * 4.19 + float3(3.7, 19.3, 11.8), seed + 37u).height;
    return v;
}

// Billowy cauliflower shape: inverted ridged cellular-like noise from smooth_noise.
float air_billow(float3 p, uint seed)
{
    float n0 = 1.0 - abs(smooth_noise(p, seed).height * 1.45);
    float n1 = 1.0 - abs(smooth_noise(p * 2.13 + float3(5.3, 11.7, 2.9), seed + 23u).height * 1.45);
    float n2 = 1.0 - abs(smooth_noise(p * 4.31 + float3(9.1, 3.3, 17.5), seed + 53u).height * 1.45);
    return saturate(0.56 * n0 + 0.29 * n1 + 0.15 * n2);
}

// Point-to-segment distance squared for path-shaped plumes (chimneys, trails).
float2 seg_dist_t(float3 p, float3 a, float3 b)
{
    float3 ab = b - a;
    float len2 = max(dot(ab, ab), 1e-8);
    float t = saturate(dot(p - a, ab) / len2);
    float3 d = p - (a + ab * t);
    return float2(length(d), t);
}

// Signed distance to a 2D polygon in local XY (negative inside).
float outline_sdf_2d(float2 p, StructuredBuffer<float2> outlines, uint offset, uint count)
{
    if (count < 3u) return -1e6;
    float d2 = 1e12;
    float s = 1.0;
    for (uint i = 0u, j = count - 1u; i < count; j = i++)
    {
        float2 a = outlines[offset + i];
        float2 b = outlines[offset + j];
        float2 e = b - a;
        float2 w = p - a;
        float2 q = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-8), 0.0, 1.0);
        d2 = min(d2, dot(q, q));
        bool c1 = p.y >= a.y;
        bool c2 = p.y < b.y;
        bool c3 = e.x * w.y > e.y * w.x;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) s = -s;
    }
    return s * sqrt(d2);
}

// Evaluates a single named AirVolumeGpu at world position `p`.
void eval_air_volume(
    AirVolumeGpu v,
    float3 p,
    float time,
    float3 wind_disp,
    float wake_tear,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines,
    inout AirSample acc,
    inout float weight_sum)
{
    float3 half_ext = max(v.half_size_radius.xyz, float3(0.05));
    uint shape = uint(round(v.center_shape.w));
    float3 rel = p - v.center_shape.xyz;
    float3 local = rotate(v.inv_turn, rel);

    // Quick bounding rejection (slab extends widely horizontally up to its box).
    float pad = max(v.shape_params.w * min(half_ext.x, min(half_ext.y, half_ext.z)), 0.5);
    if (any(abs(local) > half_ext + pad)) return;

    float h_frac = saturate((local.z + half_ext.z) / max(2.0 * half_ext.z, 1e-4));
    float softness = max(v.shape_params.w, 0.02);
    float mask = 1.0;
    float path_t = h_frac;

    if (shape == AIR_SHAPE_SPHERE)
    {
        float3 u = local / half_ext;
        float r = length(u);
        if (r >= 1.0) return;
        mask = 1.0 - smoothstep(max(0.0, 1.0 - softness * 1.4), 1.0, r);
    }
    else if (shape == AIR_SHAPE_SLAB)
    {
        float2 edge_xy = 1.0 - smoothstep(1.0 - softness * 0.5, 1.0, abs(local.xy) / half_ext.xy);
        float bot = smoothstep(0.0, max(0.08, softness * 0.45), h_frac);
        float top = 1.0 - smoothstep(max(0.15, 1.0 - softness * 0.7), 1.0, h_frac);
        mask = edge_xy.x * edge_xy.y * bot * top;
    }
    else if (shape == AIR_SHAPE_PATH)
    {
        uint p_off = v.extra_meta.y;
        uint p_cnt = v.extra_meta.z;
        if (p_cnt < 2u) return;
        float best_d = 1e9;
        float best_r = max(v.half_size_radius.w, 0.25);
        float best_u = 0.0;
        for (uint i = 0u; i + 1u < p_cnt; ++i)
        {
            float4 pa = air_paths[p_off + i];
            float4 pb = air_paths[p_off + i + 1u];
            float2 dt = seg_dist_t(p, pa.xyz, pb.xyz);
            float seg_r = max(lerp(pa.w, pb.w, dt.y), 0.1);
            float norm_d = dt.x / seg_r;
            if (norm_d < best_d)
            {
                best_d = norm_d;
                best_r = seg_r;
                best_u = (float(i) + dt.y) / float(p_cnt - 1u);
            }
        }
        if (best_d >= 1.25) return;
        path_t = best_u;
        mask = 1.0 - smoothstep(max(0.0, 0.85 - softness), 1.2, best_d);
        // Taper gently at the far tip of the plume while staying solid at the source.
        mask *= (1.0 - 0.55 * smoothstep(0.65, 1.0, path_t));
    }
    else
    {
        // AIR_SHAPE_BOX (and fallback before mould/grid textures are bound in Slice 2)
        float3 edge = 1.0 - smoothstep(max(0.0, 1.0 - softness), 1.0, abs(local) / half_ext);
        mask = edge.x * edge.y * edge.z;
    }

    // Optional 2D outline mask in local XY.
    uint out_cnt = v.extra_meta.w & 0xffffu;
    if (out_cnt >= 3u)
    {
        uint out_off = v.extra_meta.w >> 16u;
        float d2d = outline_sdf_2d(local.xy, air_outlines, out_off, out_cnt);
        float feather = max(softness * min(half_ext.x, half_ext.y) * 0.5, 0.25);
        mask *= 1.0 - smoothstep(-feather, feather, d2d);
    }

    if (mask <= 1e-4) return;

    // Vertical density shaping (ground-hugging fog vs flat-bottom rounded-top cumulus vs anvil).
    uint mode = uint(round(v.ember_params.w));
    float h_fall = v.vertical_params.x;
    float anvil = v.vertical_params.y;
    float stylise = v.vertical_params.z;
    if (mode == AIR_MODE_CLOUD)
    {
        // Flat cumulus base, full belly, rounded top (or spreading anvil shelf near top).
        float base_ramp = smoothstep(0.0, 0.14 + 0.12 * (1.0 - h_fall), h_frac);
        float top_taper = 1.0 - smoothstep(lerp(0.60, 0.38, h_fall), 1.0, h_frac);
        float anvil_shelf = anvil * smoothstep(0.68, 0.88, h_frac) * (1.0 - smoothstep(0.90, 1.0, h_frac));
        mask *= saturate(base_ramp * (top_taper + anvil_shelf));
    }
    else if (mode == AIR_MODE_FOG && h_fall > 0.01)
    {
        mask *= lerp(1.0, exp(-h_frac * 3.2 * h_fall), h_fall);
    }

    // Advect noise coordinates with scene wind, upward buoyancy, and curl turbulence.
    float scale = max(v.shape_params.y, 0.1);
    float3 q = p - wind_disp * v.motion_params.x - float3(0.0, 0.0, v.motion_params.y * time);
    uint seed = v.extra_meta.x;
    float curl_amp = v.motion_params.z;
    if (curl_amp > 0.01)
    {
        float3 warp_p = q / (scale * 1.45);
        float3 warp = float3(
            smooth_noise(warp_p + float3(1.7, 9.2, 3.1), seed + 71u).height,
            smooth_noise(warp_p + float3(8.3, 2.8, 6.4), seed + 89u).height,
            smooth_noise(warp_p + float3(4.1, 5.7, 9.9), seed + 107u).height
        );
        q += warp * (scale * 0.32 * curl_amp);
    }

    float detail = v.shape_params.x;
    float coverage = v.shape_params.z;
    float density_shape = 1.0;

    if (mode == AIR_MODE_CLOUD)
    {
        float base_n = air_billow(q / scale, seed);
        float fine_n = air_billow(q / max(scale * 0.28, 0.15) + float3(4.2, 7.1, 2.3), seed + 131u);
        float combined = saturate(base_n * mask * 1.35 - (1.0 - coverage) * 0.92);
        // Erode edges with high-frequency cauliflower billows (Nubis style).
        float erode = (1.0 - fine_n) * detail * 0.42 * (1.0 - combined * 0.65);
        float d = saturate((combined - erode) / max(1.0 - erode, 0.15));
        if (stylise > 0.01)
        {
            float crisp = smoothstep(0.10, 0.28, d);
            d = lerp(d, crisp, stylise);
        }
        density_shape = d;
    }
    else if (mode == AIR_MODE_SMOKE)
    {
        float bill = air_billow(q / scale, seed);
        float wisp = 0.5 + 0.5 * air_fbm(q / max(scale * 0.35, 0.1), seed + 157u);
        float d = saturate((mask * lerp(1.0, 0.45 + 0.95 * bill, detail) - (1.0 - coverage) * 0.65)
            / max(coverage, 0.15));
        d *= lerp(1.0, 0.65 + 0.7 * wisp, detail * 0.7);
        density_shape = d;
    }
    else
    {
        // Volumetric fog / mist: smooth drifting patches & wispy curls.
        float n = 0.5 + 0.5 * air_fbm(q / scale, seed);
        float d = mask * lerp(1.0, smoothstep(1.0 - coverage, 1.0, n * 1.15), detail);
        density_shape = saturate(d);
    }

    // Wake tearing from moving objects/obstacles clears the core and piles up curled flanks!
    if (v.motion_params.x > 0.01 && abs(wake_tear) > 1e-3)
    {
        float torn = smoothstep(0.05, 0.65, wake_tear);
        float roll = smoothstep(0.05, 0.55, -wake_tear);
        density_shape *= (1.0 - 0.92 * torn) * (1.0 + 0.55 * roll);
    }

    float sigma_t = max(v.albedo_dense.w * density_shape, 0.0);
    if (sigma_t <= 1e-6) return;

    float absorb = saturate(v.scatter_params.x);
    float3 albedo = saturate(v.albedo_dense.rgb) * (1.0 - absorb);
    acc.scatter_coeff += albedo * sigma_t;
    acc.sigma_t += sigma_t;

    // Internal glowing embers / fire-lit core inside thick smoke!
    if (any(v.ember_params.rgb > 1e-5))
    {
        // Hot core near the lower/source part + flickering drifting spark knots inside the plume.
        float core = (1.0 - smoothstep(0.05, 0.52, path_t)) * smoothstep(0.15, 0.65, density_shape);
        float3 eq = (p - wind_disp * v.motion_params.x - float3(0.0, 0.0, (v.motion_params.y * 1.4 + 0.8) * time)) / max(scale * 0.22, 0.08);
        float spark_n = smooth_noise(eq, seed + 211u).height;
        float sparks = pow(saturate(spark_n * 2.1 - 0.72), 4.0) * smoothstep(0.08, 0.45, density_shape) * (1.0 - 0.4 * path_t);
        float glow_strength = (0.45 * core + 5.5 * sparks) * sigma_t;
        acc.emission += v.ember_params.rgb * glow_strength;
    }

    // Density-weighted phase & lighting parameters.
    acc.phase_g       += v.scatter_params.y * sigma_t;
    acc.phase_back    += v.scatter_params.z * sigma_t;
    acc.multi_scatter += v.scatter_params.w * sigma_t;
    acc.shadow_weight += v.vertical_params.w * sigma_t;
    acc.ambient_scale += v.motion_params.w * sigma_t;
    acc.stylise       += stylise * sigma_t;
    weight_sum        += sigma_t;
}

// Evaluates global air.fog (when fog.froxel > 0.5) + all named AirVolumeGpu objects at world pos `p`.
AirSample eval_all_air(
    LookStage st,
    FroxelParams fp,
    float3 p,
    float3 cell_step,
    StructuredBuffer<AirVolumeGpu> volumes,
    StructuredBuffer<float4> air_paths,
    StructuredBuffer<float2> air_outlines)
{
    AirSample acc = {};
    float w_sum = 0.0;

    float4 wind4 = float4(fp.wind_drift * fp.time, 0.0);
#if FOG_WIND
    wind4 = fog_wind_sample(p);
#endif

    // Optional scene-wide air.fog injected into the same froxel grid!
    if (fp.global_fog != 0u)
    {
        Fog f = st.fog;
        float profile_light = 1.0;
        float layer_d = max(0.0, fog_layer(f, p.z) + fog_uneven(f, p, fp.time, cell_step, profile_light));
        float d = max(0.0, f.haze + layer_d);
        if (d > 1e-6)
        {
            // Match air.fog physics: dense mist scatters direct lights strongly (`body`);
            // thin distance haze carries sky glow and fog colour without washing out night skies.
            float body = saturate(layer_d / max(d, 1e-9));
            float3 fog_albedo = float3(0.86, 0.90, 0.96) * (0.20 + 0.80 * body) * max(f.key, 0.05);
            acc.scatter_coeff += fog_albedo * d;
            acc.sigma_t       += d;
            acc.emission      += f.colour * d;
            acc.phase_g       += f.forward * d;
            acc.phase_back    += -0.15 * d;
            acc.multi_scatter += 0.80 * d;
            acc.shadow_weight += 0.25 * d;
            acc.ambient_scale += f.glow * profile_light * d;
            w_sum             += d;
        }
    }

    for (uint i = 0u; i < fp.volume_count; ++i)
    {
        // Ribbons draw in the dedicated full-res hardware alpha-blended ribbon pass.
        if (uint(round(volumes[i].center_shape.w)) == AIR_SHAPE_RIBBON) continue;
        // Cloud volumes and terrain-hugging valley steam march continuously in cloud_march.slang
        // (zero double-counting between froxel grid and cloud/steam pass).
        uint mode = uint(round(volumes[i].ember_params.w));
        if (mode == AIR_MODE_CLOUD) continue;
        if (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && volumes[i].vertical_params.x > 0.35) continue;
        eval_air_volume(volumes[i], p, fp.time, wind4.xyz, wind4.w, air_paths, air_outlines, acc, w_sum);
    }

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

#endif
