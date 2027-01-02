// Unified 3D Light Grid header for surfaces (`shade.slang`), volumetric air (`froxel_light.slang`),
// and foliage. Stores L1 spherical harmonics (`L0` + `L1x/y/z`, `L0.w = sky_vis`) plus
// 8x8 octahedral Chebyshev depth moments (`RG16F`) and per-probe relocation offsets across
// up to 16 resident zones/cascades (sorted finest spacing first).
#ifndef RENDOM_LIGHT_GRID
#define RENDOM_LIGHT_GRID

static const uint LIGHT_GRID_MAX_ZONES = 16u;
static const uint LIGHT_GRID_OCT_RES   = 8u;
static const uint LIGHT_GRID_OCT_SIZE  = LIGHT_GRID_OCT_RES * LIGHT_GRID_OCT_RES; // 64
static const uint LIGHT_GRID_ZONE_ACTIVE = 1u;
static const uint LIGHT_GRID_ZONE_LIVE   = 2u;

struct LightGridSample
{
    float3 irradiance;
    float  sky_vis;
    float  coverage;
};

struct LightGridZoneGpu
{
    float3 box_min;
    float  spacing;
    float3 inv_step;
    float  fade;
    uint3  dims;
    uint   probe_base;
    float3 box_max;
    uint   flags;
    float4 reserved; // x: max_dist for Chebyshev clamp
};

struct LightGridHeader
{
    uint enabled;
    uint zone_count;
    uint live_zone_count;
    uint flags;
    uint4 baked_lamp_mask; // 128-bit mask of LightMode::Baked lamps (direct+bounce kept in zone)
    LightGridZoneGpu zones[LIGHT_GRID_MAX_ZONES];
};

ConstantBuffer<LightGridHeader> lg_header;
#ifndef RENDOM_FAST_ARGS
StructuredBuffer<uint4>  lg_sh;      // 2 x uint4 (32 B) per probe: f16 L0.rgb, sky_vis, L1x/y/z
StructuredBuffer<float4> lg_offsets; // xyz = world relocation offset (m), w = 1 open / 0 trapped
StructuredBuffer<uint>   lg_vis;     // 64 x uint (RG16F: mean_dist, mean_dist^2) per probe
#endif

bool lgIsLampBaked(uint idx)
{
    if (lg_header.enabled == 0u || idx >= 128u) return false;
    return ((lg_header.baked_lamp_mask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

float2 lgUnpackHalf2(uint p)
{
    return float2(f16tof32(p & 0xffffu), f16tof32(p >> 16u));
}

uint lgPackHalf2(float2 v)
{
    return (f32tof16(v.x) & 0xffffu) | ((f32tof16(v.y) & 0xffffu) << 16u);
}

// Equal-area octahedral projection: unit direction -> [0, 1]^2.
float2 lgOctEncode(float3 n)
{
    n /= (abs(n.x) + abs(n.y) + abs(n.z) + 1e-8);
    if (n.z < 0.0)
    {
        float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return n.xy * 0.5 + 0.5;
}

// Smooth bilinear 8x8 octahedral Chebyshev visibility lookup.
// Eliminates nearest-bin ripples on wall jambs and tightens shadow cutoff past pillars & thin walls.
float lgChebyshevWeight(uint probe_idx, float3 dir_from_probe, float dist)
{
    float2 uv = saturate(lgOctEncode(dir_from_probe)) * float(LIGHT_GRID_OCT_RES) - 0.5;
    int2 c0 = int2(floor(uv));
    float2 f = frac(uv);
    int max_c = int(LIGHT_GRID_OCT_RES) - 1;
    uint base = probe_idx * LIGHT_GRID_OCT_SIZE;

    int2 p00 = clamp(c0,               int2(0), int2(max_c));
    int2 p10 = clamp(c0 + int2(1, 0),  int2(0), int2(max_c));
    int2 p01 = clamp(c0 + int2(0, 1),  int2(0), int2(max_c));
    int2 p11 = clamp(c0 + int2(1, 1),  int2(0), int2(max_c));

    float2 m00 = lgUnpackHalf2(lg_vis[base + uint(p00.y) * LIGHT_GRID_OCT_RES + uint(p00.x)]);
    float2 m10 = lgUnpackHalf2(lg_vis[base + uint(p10.y) * LIGHT_GRID_OCT_RES + uint(p10.x)]);
    float2 m01 = lgUnpackHalf2(lg_vis[base + uint(p01.y) * LIGHT_GRID_OCT_RES + uint(p01.x)]);
    float2 m11 = lgUnpackHalf2(lg_vis[base + uint(p11.y) * LIGHT_GRID_OCT_RES + uint(p11.x)]);

    float2 m0 = lerp(m00, m10, f.x);
    float2 m1 = lerp(m01, m11, f.x);
    float2 mom = lerp(m0, m1, f.y);

    float mean_d  = mom.x;
    float mean_d2 = mom.y;
    if (dist <= mean_d) return 1.0;

    float variance = max(mean_d2 - mean_d * mean_d, 0.005);
    float diff = dist - mean_d;
    float cheb = variance / (variance + diff * diff);
    // Cube Chebyshev upper bound so light stops cleanly at thin walls and pillars.
    return cheb * cheb * cheb;
}

// Non-negative Geomerics L1 spherical harmonics irradiance evaluation for one RGB channel.
// Normalization: L0 = (1/4pi) int L(w) dw, L1 = (1/4pi) int L(w) w dw  (|L1| <= L0).
// Under uniform sky L=1 -> L0=1, L1=0 -> returns 1.0 (matches RENDOM's matte irradiance scale).
float lgEvalSH1Channel(float r0, float3 r1, float3 n)
{
    if (r0 <= 1e-6) return 0.0;
    float r1_len = length(r1);
    if (r1_len <= 1e-6) return r0;
    float q = 0.5 * (1.0 + dot(r1 / r1_len, n));
    float a = saturate(r1_len / max(r0, 1e-6));
    float p = 1.0 + 2.0 * a;
    float lin = r0 * (1.0 - a);
    float lobe = r0 * a * (p + 1.0) * pow(max(q, 0.0), p);
    return max(lin + lobe, 0.0);
}

void lgDecodeProbeSH(uint probe_idx, out float3 L0, out float sky_vis,
                     out float3 L1x, out float3 L1y, out float3 L1z)
{
    uint4 a = lg_sh[2u * probe_idx + 0u];
    uint4 b = lg_sh[2u * probe_idx + 1u];
    float2 a0 = lgUnpackHalf2(a.x);
    float2 a1 = lgUnpackHalf2(a.y);
    float2 a2 = lgUnpackHalf2(a.z);
    float2 a3 = lgUnpackHalf2(a.w);
    float2 b0 = lgUnpackHalf2(b.x);
    float2 b1 = lgUnpackHalf2(b.y);
    float2 b2 = lgUnpackHalf2(b.z);
    float2 b3 = lgUnpackHalf2(b.w);

    L0      = float3(a0.x, a0.y, a1.x);
    sky_vis = saturate(a1.y);
    L1x     = float3(a2.x, a2.y, a3.x);
    L1y     = float3(b0.x, b0.y, b1.x);
    L1z     = float3(b2.x, b2.y, b3.x);
}

float lgZoneBorderCoverage(LightGridZoneGpu z, float3 world_pos)
{
    // Core [box_min, box_max] has full coverage = 1.0 (so walls/floors on the boundary never fade out);
    // outside the core, coverage fades smoothly to 0.0 over `z.fade` metres across doors/windows.
    float3 outside = max(max(z.box_min - world_pos, world_pos - z.box_max), float3(0.0));
    float dist_out = length(outside);
    if (dist_out <= 1e-5) return 1.0;
    float fade = max(z.fade, 1e-3);
    if (dist_out >= fade) return 0.0;
    return 1.0 - smoothstep(0.0, fade, dist_out);
}

LightGridSample lgSampleZoneSurface(LightGridZoneGpu z, float3 world_pos, float3 normal, float3 view_dir)
{
    LightGridSample out_s = { float3(0.0), 1.0, 0.0 };
    float border = lgZoneBorderCoverage(z, world_pos);
    if (border <= 1e-4) return out_s;

    float3 step = float3(1.0) / max(z.inv_step, float3(1e-6));
    float3 bias_pos = world_pos + (0.18 * normal + 0.08 * view_dir) * z.spacing;
    float3 coord = clamp((bias_pos - z.box_min) * z.inv_step,
                         float3(0.0), float3(z.dims - 1u) - 1e-4);
    int3 base_i = int3(floor(coord));
    float3 frac_c = frac(coord);

    float3 sum_irr = float3(0.0);
    float  sum_sky = 0.0;
    float  sum_w   = 0.0;

    [unroll]
    for (int dz = 0; dz <= 1; ++dz)
    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    [unroll]
    for (int dx = 0; dx <= 1; ++dx)
    {
        int3 pi = clamp(base_i + int3(dx, dy, dz), int3(0), int3(z.dims) - 1);
        uint local_idx = (uint(pi.z) * z.dims.y + uint(pi.y)) * z.dims.x + uint(pi.x);
        uint probe_idx = z.probe_base + local_idx;

        float4 off = lg_offsets[probe_idx];
        if (off.w <= 0.01) continue;

        float3 probe_pos = z.box_min + float3(pi) * step + off.xyz;
        float3 to_probe = probe_pos - world_pos;
        float  dist_unbiased = length(to_probe);
        float3 dir_to_probe = to_probe / max(dist_unbiased, 1e-5);

        // Smooth backface weight avoids hard cutoff creases on curved figures and walls.
        float w_back = 0.5 * (dot(dir_to_probe, normal) + 1.0);
        w_back = w_back * w_back + 0.02;

        // Chebyshev depth-moment test from probe toward biased surface point.
        float3 from_probe = bias_pos - probe_pos;
        float  dist_b = length(from_probe);
        float3 dir_from_probe = from_probe / max(dist_b, 1e-5);
        float  w_vis = lgChebyshevWeight(probe_idx, dir_from_probe, dist_b);

        float3 tri = float3(
            dx == 0 ? (1.0 - frac_c.x) : frac_c.x,
            dy == 0 ? (1.0 - frac_c.y) : frac_c.y,
            dz == 0 ? (1.0 - frac_c.z) : frac_c.z
        );
        float w = tri.x * tri.y * tri.z * w_back * w_vis * off.w;
        // Crush very small residual bleed weights past pillars and thin walls.
        if (w < 0.05) w *= w * 20.0;
        if (w <= 1e-6) continue;

        float3 L0, L1x, L1y, L1z;
        float  sky_vis;
        lgDecodeProbeSH(probe_idx, L0, sky_vis, L1x, L1y, L1z);

        float3 irr = float3(
            lgEvalSH1Channel(L0.r, float3(L1x.r, L1y.r, L1z.r), normal),
            lgEvalSH1Channel(L0.g, float3(L1x.g, L1y.g, L1z.g), normal),
            lgEvalSH1Channel(L0.b, float3(L1x.b, L1y.b, L1z.b), normal)
        );
        sum_irr += w * irr;
        sum_sky += w * sky_vis;
        sum_w   += w;
    }

    if (sum_w <= 1e-5) return out_s;
    out_s.irradiance = sum_irr / sum_w;
    out_s.sky_vis    = saturate(sum_sky / sum_w);
    out_s.coverage   = border;
    return out_s;
}

LightGridSample lgSampleZoneVolume(LightGridZoneGpu z, float3 world_pos, float3 ray_dir, float phase_g)
{
    LightGridSample out_s = { float3(0.0), 1.0, 0.0 };
    float border = lgZoneBorderCoverage(z, world_pos);
    if (border <= 1e-4) return out_s;

    float3 step = float3(1.0) / max(z.inv_step, float3(1e-6));
    float3 coord = clamp((world_pos - z.box_min) * z.inv_step,
                         float3(0.0), float3(z.dims - 1u) - 1e-4);
    int3 base_i = int3(floor(coord));
    float3 frac_c = frac(coord);

    float3 sum_irr = float3(0.0);
    float  sum_sky = 0.0;
    float  sum_w   = 0.0;
    float  g_clamped = clamp(phase_g, -0.85, 0.85);

    [unroll]
    for (int dz = 0; dz <= 1; ++dz)
    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    [unroll]
    for (int dx = 0; dx <= 1; ++dx)
    {
        int3 pi = clamp(base_i + int3(dx, dy, dz), int3(0), int3(z.dims) - 1);
        uint local_idx = (uint(pi.z) * z.dims.y + uint(pi.y)) * z.dims.x + uint(pi.x);
        uint probe_idx = z.probe_base + local_idx;

        float4 off = lg_offsets[probe_idx];
        if (off.w <= 0.01) continue;

        float3 probe_pos = z.box_min + float3(pi) * step + off.xyz;
        float3 from_probe = world_pos - probe_pos;
        float  dist = length(from_probe);
        float3 dir_from_probe = from_probe / max(dist, 1e-5);
        float  w_vis = lgChebyshevWeight(probe_idx, dir_from_probe, dist);

        float3 tri = float3(
            dx == 0 ? (1.0 - frac_c.x) : frac_c.x,
            dy == 0 ? (1.0 - frac_c.y) : frac_c.y,
            dz == 0 ? (1.0 - frac_c.z) : frac_c.z
        );
        float w = tri.x * tri.y * tri.z * w_vis * off.w;
        if (w <= 1e-6) continue;

        float3 L0, L1x, L1y, L1z;
        float  sky_vis;
        lgDecodeProbeSH(probe_idx, L0, sky_vis, L1x, L1y, L1z);

        // First-order Henyey-Greenstein scattering along camera ray_dir (eye -> point),
        // non-negative clamped so strong forward g never rings negative on the back-scatter side.
        float3 dir_l1 = L1x * ray_dir.x + L1y * ray_dir.y + L1z * ray_dir.z;
        float3 irr = max(L0 + (3.0 * g_clamped) * dir_l1, 0.05 * L0);
        sum_irr += w * irr;
        sum_sky += w * sky_vis;
        sum_w   += w;
    }

    if (sum_w <= 1e-5) return out_s;
    out_s.irradiance = sum_irr / sum_w;
    out_s.sky_vis    = saturate(sum_sky / sum_w);
    out_s.coverage   = border;
    return out_s;
}

// Public surface entry point: composites overlapping zones finest-spacing-first, plus any live-lamp zones.
LightGridSample sampleLightGridSurface(float3 world_pos, float3 normal, float3 view_dir)
{
    LightGridSample result = { float3(0.0), 1.0, 0.0 };
    if (lg_header.enabled == 0u || lg_header.zone_count == 0u) return result;

    float3 baked_irr = float3(0.0);
    float  baked_sky = 0.0;
    float  baked_cov = 0.0;
    float3 live_irr  = float3(0.0);

    uint count = min(lg_header.zone_count, LIGHT_GRID_MAX_ZONES);
    for (uint i = 0u; i < count; ++i)
    {
        LightGridZoneGpu z = lg_header.zones[i];
        if ((z.flags & LIGHT_GRID_ZONE_ACTIVE) == 0u) continue;
        float3 pad = float3(max(z.fade, 1e-3));
        if (any(world_pos < z.box_min - pad) || any(world_pos > z.box_max + pad)) continue;

        LightGridSample s = lgSampleZoneSurface(z, world_pos, normal, view_dir);
        if (s.coverage <= 1e-4) continue;

        if ((z.flags & LIGHT_GRID_ZONE_LIVE) != 0u)
        {
            live_irr += s.irradiance * s.coverage;
        }
        else if (baked_cov < 0.999)
        {
            // Finest zone stands earlier in zones[]; remaining coverage blends into coarser parent zone.
            float take = (1.0 - baked_cov) * s.coverage;
            baked_irr += s.irradiance * take;
            baked_sky += s.sky_vis * take;
            baked_cov += take;
        }
    }

    if (baked_cov > 1e-4)
    {
        result.irradiance = baked_irr / baked_cov + live_irr;
        result.sky_vis    = saturate(baked_sky / baked_cov);
        result.coverage   = saturate(baked_cov);
    }
    else if (any(live_irr > 1e-6))
    {
        result.irradiance = live_irr;
        result.sky_vis    = 1.0;
        result.coverage   = 1.0;
    }
    return result;
}

// Public volume entry point (shared with volumetric froxel air).
LightGridSample sampleLightGridVolume(float3 world_pos, float3 ray_dir, float phase_g)
{
    LightGridSample result = { float3(0.0), 1.0, 0.0 };
    if (lg_header.enabled == 0u || lg_header.zone_count == 0u) return result;

    float3 baked_irr = float3(0.0);
    float  baked_sky = 0.0;
    float  baked_cov = 0.0;
    float3 live_irr  = float3(0.0);

    uint count = min(lg_header.zone_count, LIGHT_GRID_MAX_ZONES);
    for (uint i = 0u; i < count; ++i)
    {
        LightGridZoneGpu z = lg_header.zones[i];
        if ((z.flags & LIGHT_GRID_ZONE_ACTIVE) == 0u) continue;
        float3 pad = float3(max(z.fade, 1e-3));
        if (any(world_pos < z.box_min - pad) || any(world_pos > z.box_max + pad)) continue;

        LightGridSample s = lgSampleZoneVolume(z, world_pos, ray_dir, phase_g);
        if (s.coverage <= 1e-4) continue;

        if ((z.flags & LIGHT_GRID_ZONE_LIVE) != 0u)
        {
            live_irr += s.irradiance * s.coverage;
        }
        else if (baked_cov < 0.999)
        {
            float take = (1.0 - baked_cov) * s.coverage;
            baked_irr += s.irradiance * take;
            baked_sky += s.sky_vis * take;
            baked_cov += take;
        }
    }

    if (baked_cov > 1e-4)
    {
        result.irradiance = baked_irr / baked_cov + live_irr;
        result.sky_vis    = saturate(baked_sky / baked_cov);
        result.coverage   = saturate(baked_cov);
    }
    else if (any(live_irr > 1e-6))
    {
        result.irradiance = live_irr;
        result.sky_vis    = 1.0;
        result.coverage   = 1.0;
    }
    return result;
}

float3 sampleLightGridVolume(float3 world_pos, float3 ray_dir, float phase_g, out float sky_vis)
{
    LightGridSample s = sampleLightGridVolume(world_pos, ray_dir, phase_g);
    sky_vis = s.sky_vis;
    return s.irradiance;
}
#endif
