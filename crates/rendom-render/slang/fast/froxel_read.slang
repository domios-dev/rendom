// Hardware-trilinear froxel read + depth-aware bilateral upsample of dedicated cloud & valley-steam pass
// + 2D world-space cloud shadow lookup for terrain, trees and buildings.
// Included by shade.slang ONLY when FROXEL_AIR != 0 (zero overhead / bit-equal for legacy scenes).
#ifndef RENDOM_FROXEL_READ
#define RENDOM_FROXEL_READ

#include "air_common.slang"

ConstantBuffer<FroxelParams> froxel_params;
Texture3D<float4> froxel_scatter;
Texture2D<float4> cloud_scatter;
Texture2D<float>  cloud_depth;
Texture2D<float>  cloud_shadow_map;
Texture2D<float4> air_ribbons;
SamplerState froxel_sampler;

float airCloudShadow(float3 p, float3 sun_dir)
{
    float4 bounds = froxel_params.cloud_shadow_bounds;
    if (bounds.z <= 0.0) return 1.0;
    float dz = max(bounds.w - p.z, 0.0);
    float2 proj = p.xy + sun_dir.xy * (dz / max(sun_dir.z, 0.12));
    float2 uv = (proj - bounds.xy) * bounds.z;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 1.0;
    float edge = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    float trans = cloud_shadow_map.SampleLevel(froxel_sampler, uv, 0.0);
    return lerp(1.0, saturate(trans), edge);
}

// Depth-aware 4-tap bilateral upsample of the half/quarter-res cloud & valley-steam buffer.
// Keeps foreground tree trunks, branches and mountain silhouettes razor-sharp with zero haloing!
float4 sampleCloudBilateral(uint2 pixel, float limit)
{
    if ((froxel_params.flags & 4u) == 0u) return float4(0.0, 0.0, 0.0, 1.0);
    uint cw, ch;
    cloud_scatter.GetDimensions(cw, ch);
    float step = max(froxel_params.terrain_z_range.z, 2.0);
    float2 cf = (float2(pixel) + 0.5) / step - 0.5;
    int2 c0 = int2(floor(cf));
    float2 fr = saturate(cf - float2(c0));
    float log_me = log(max(limit, 0.25));

    float4 acc = float4(0.0);
    float w_sum = 0.0;
    float best_wd = 0.0;
    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx)
        {
            int2 tc = clamp(c0 + int2(dx, dy), int2(0), int2(int(cw) - 1, int(ch) - 1));
            float td = cloud_depth.Load(int3(tc, 0));
            float dl = abs(log(max(td, 0.25)) - log_me);
            float wd = exp(-dl * dl * 14.0);
            best_wd = max(best_wd, wd);
            float ws = (dx == 0 ? 1.0 - fr.x : fr.x) * (dy == 0 ? 1.0 - fr.y : fr.y);
            float w = max(ws, 0.05) * wd;
            acc += cloud_scatter.Load(int3(tc, 0)) * w;
            w_sum += w;
        }
    }
    if (best_wd >= 0.12 && w_sum >= 1e-4)
        return acc / w_sum;

    // Foreground silhouette against distant cloud/sky (e.g. pine branch over valley steam):
    // do not bleed distant steam onto the close foreground trunk!
    if (limit < froxel_params.z_far * 0.4)
        return float4(0.0, 0.0, 0.0, 1.0);

    // Distant silhouette: pick the closest matching neighbor in a 1-ring.
    int2 cc = clamp(int2(round(cf)), int2(0), int2(int(cw) - 1, int(ch) - 1));
    return cloud_scatter.Load(int3(cc, 0));
}

// Applies unified froxel air (0..z_far) + bilateral cloud/valley-steam + air ribbons front-to-back.
// Returns float4(in_scatter_rgb, transmittance) for painted styles.
float4 applyFroxelAir(LookStage st, Ray ray, float hit_dist, uint2 pixel, inout float3 colour)
{
    float far_limit = hit_dist >= 0.0 ? hit_dist : max(st.fog.far, 28000.0);
    float3 air_s = float3(0.0);
    float  air_t = 1.0;

    // 1. Clouds & far ground-hugging valley steam (behind near froxels, in front of occluded terrain!).
    float4 cl = sampleCloudBilateral(pixel, far_limit);
    if (all(isfinite(cl)))
    {
        float t1 = saturate(cl.a);
        colour = cl.rgb + t1 * colour;
        air_s = cl.rgb + t1 * air_s;
        air_t *= t1;
    }

    // 2. Near unified froxel air (global froxel fog, local hall mist, thick lamp fog, smoke).
    if (froxel_params.terrain_z_range.w > 0.5)
    {
        float cos_fwd = max(dot(ray.way, froxel_params.cam_forward), 1e-4);
        float view_z = far_limit * cos_fwd;
        float2 uv = (float2(pixel) + 0.5) / float2(frame.size);
        float u_depth = froxel_z_to_u(froxel_params, min(view_z, froxel_params.z_far));
        float half_slice = 0.5 / float(froxel_params.dims.z);

        float4 sc;
        if (u_depth <= half_slice)
        {
            float4 s0 = froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0);
            float t = saturate(u_depth / max(half_slice, 1e-6));
            sc = float4(s0.rgb * t, lerp(1.0, s0.a, t));
        }
        else
        {
            sc = froxel_scatter.SampleLevel(froxel_sampler, float3(uv, u_depth), 0.0);
        }

        if (all(isfinite(sc)))
        {
            float t2 = saturate(sc.a);
            colour = sc.rgb + t2 * colour;
            air_s = sc.rgb + t2 * air_s;
            air_t *= t2;
        }
    }

    // 3. Full-resolution alpha-blended air ribbon sheets (crest sand plumes, ground sand snakes, torn wisps).
    if ((froxel_params.flags & 32u) != 0u)
    {
        float4 rb = air_ribbons.Load(int3(pixel, 0));
        if (all(isfinite(rb)) && rb.a > 1e-5)
        {
            float t3 = saturate(1.0 - rb.a);
            colour = rb.rgb + t3 * colour;
            air_s = rb.rgb + t3 * air_s;
            air_t *= t3;
        }
    }
    return float4(air_s, air_t);
}

// Applies only the froxel air & cloud segment strictly behind a clear glass surface [front_dist, total_dist].
// When primary `applyFroxelAir` subsequently applies [0, front_dist], the composition matches the unobstructed view.
void applyFroxelAirBehind(LookStage st, Ray ray, float front_dist, float behind_dist, uint2 pixel, inout float3 colour)
{
    float far_limit = behind_dist >= 0.0 ? (front_dist + behind_dist) : max(st.fog.far, 28000.0);

    float4 cl = sampleCloudBilateral(pixel, far_limit);
    if (all(isfinite(cl)))
        colour = cl.rgb + saturate(cl.a) * colour;

    if (froxel_params.terrain_z_range.w > 0.5)
    {
        float cos_fwd = max(dot(ray.way, froxel_params.cam_forward), 1e-4);
        float2 uv = (float2(pixel) + 0.5) / float2(frame.size);
        float half_slice = 0.5 / float(froxel_params.dims.z);
        float u_front = froxel_z_to_u(froxel_params, min(front_dist * cos_fwd, froxel_params.z_far));
        float u_back = froxel_z_to_u(froxel_params, min(far_limit * cos_fwd, froxel_params.z_far));
        float4 sf = u_front <= half_slice
            ? float4(froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0).rgb * saturate(u_front / max(half_slice, 1e-6)),
                     lerp(1.0, froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0).a, saturate(u_front / max(half_slice, 1e-6))))
            : froxel_scatter.SampleLevel(froxel_sampler, float3(uv, u_front), 0.0);
        float4 sb = u_back <= half_slice
            ? float4(froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0).rgb * saturate(u_back / max(half_slice, 1e-6)),
                     lerp(1.0, froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0).a, saturate(u_back / max(half_slice, 1e-6))))
            : froxel_scatter.SampleLevel(froxel_sampler, float3(uv, u_back), 0.0);
        if (all(isfinite(sf)) && all(isfinite(sb)))
        {
            float t_front = max(saturate(sf.a), 1e-4);
            float t_behind = saturate(sb.a / t_front);
            float3 l_behind = max(sb.rgb - sf.rgb, 0.0) / t_front;
            colour = l_behind + t_behind * colour;
        }
    }
}

#endif

