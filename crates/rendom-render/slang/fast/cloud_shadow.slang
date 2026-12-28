// 512x512 world-aligned cloud shadow transmittance map (R16F).
// Marches sun rays through all active cloud volumes so clouds cast wandering shadows
// onto terrain, buildings, water, froxel sunbeams, and the shared 3D light grid.
#include "cloud_common.slang"

ConstantBuffer<FroxelParams> fp;
StructuredBuffer<LookStage> stage;
StructuredBuffer<AirVolumeGpu> volumes;
StructuredBuffer<float4> air_paths;
StructuredBuffer<float2> air_outlines;
StructuredBuffer<AirObstacleGpu> air_obstacles;

RWTexture2D<float> out_shadow;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    out_shadow.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;

    LookStage st = stage[0];
    if (fp.cloud_shadow_bounds.z <= 0.0 || st.key.strength <= 0.0)
    {
        out_shadow[id.xy] = 1.0;
        return;
    }

    float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    float world_span = 1.0 / max(fp.cloud_shadow_bounds.z, 1e-8);
    float2 world_xy = fp.cloud_shadow_bounds.xy + uv * world_span;
    float ref_z = fp.cloud_shadow_bounds.w;

    float3 sun_dir = way_of(st.key);
    if (sun_dir.z <= 0.04)
    {
        out_shadow[id.xy] = 1.0;
        return;
    }

    // Ray starts at reference plane (cloud base) and marches toward sun through cloud layer!
    float3 ro = float3(world_xy, ref_z);
    float t_lo = 1e9;
    float t_hi = 0.0;
    for (uint i = 0u; i < fp.volume_count; ++i)
    {
        AirVolumeGpu v = volumes[i];
        uint mode = uint(round(v.ember_params.w));
        if (mode != AIR_MODE_CLOUD || v.vertical_params.w <= 1e-3) continue;
        float3 half_ext = v.half_size_radius.xyz;
        float3 lo_o = rotate(v.inv_turn, ro - v.center_shape.xyz);
        float3 lo_d = rotate(v.inv_turn, sun_dir);
        float3 inv_d = select(abs(lo_d) > 1e-6, 1.0 / lo_d, float3(1e9));
        float3 a3 = (-half_ext - lo_o) * inv_d;
        float3 b3 = ( half_ext - lo_o) * inv_d;
        float a = max(max(min(a3.x, b3.x), min(a3.y, b3.y)), min(a3.z, b3.z));
        float b = min(min(max(a3.x, b3.x), max(a3.y, b3.y)), max(a3.z, b3.z));
        if (b > max(a, -5000.0))
        {
            t_lo = min(t_lo, a);
            t_hi = max(t_hi, b);
        }
    }

    if (t_hi <= t_lo)
    {
        out_shadow[id.xy] = 1.0;
        return;
    }

    static const uint STEPS = 12u;
    float ds = (t_hi - t_lo) / float(STEPS);
    float tau = 0.0;
    for (uint s = 0u; s < STEPS; ++s)
    {
        float t = t_lo + (float(s) + 0.5) * ds;
        float3 p = ro + sun_dir * t;
        float hn;
        AirSample samp = eval_cloud_field(st, fp, p, volumes, air_paths, air_outlines, air_obstacles, 1u, false, hn);
        tau += samp.sigma_t * samp.shadow_weight * ds;
    }

    // Soften cloud shadows slightly (real cloud shadows have soft penumbras + sky fill).
    float trans = lerp(0.18, 1.0, exp(-tau * 0.85));
    out_shadow[id.xy] = isfinite(trans) ? saturate(trans) : 1.0;
}
