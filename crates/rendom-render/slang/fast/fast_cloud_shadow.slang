// World-space cloud visibility for both direct and reflected receivers.
#ifndef RENDOM_FAST_CLOUD_SHADOW
#define RENDOM_FAST_CLOUD_SHADOW
#include "air_common.slang"
ConstantBuffer<FroxelParams> froxel_params;
Texture2D<float> cloud_shadow_map;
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

#endif
