// GPU terrain height & valley-hollowness map (256x256 RG16F, < 0.15 ms):
//   TERRAIN_HOLLOW == 0: 1 vertical downward hardware RayQuery per texel -> ground_z (R32F)
//   TERRAIN_HOLLOW == 1: 9x9 neighborhood average -> RG16F(ground_z, mean_z - ground_z)
//     (positive hollowness in valley floors & gullies, negative on ridges & peaks)
#ifndef TERRAIN_HOLLOW
#define TERRAIN_HOLLOW 0
#endif
#undef FOG_WIND

#include "air_common.slang"

ConstantBuffer<FroxelParams> fp;

#if TERRAIN_HOLLOW == 0
#include "fast_shadows.slang"

RWTexture2D<float> out_height;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    out_height.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;

    if (fp.terrain_bounds.z <= 0.0)
    {
        out_height[id.xy] = 0.0;
        return;
    }

    float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    float2 world_xy = fp.terrain_bounds.xy + uv / fp.terrain_bounds.zw;
    float top_z = fp.terrain_z_range.y + 120.0;
    float max_dist = max(top_z - fp.terrain_z_range.x + 240.0, 200.0);

    float3 origin = float3(world_xy, top_z);
    float3 down = float3(0.0, 0.0, -1.0);
    float t = closestBlocker(origin, down, max_dist);
    float gz = (t < max_dist - 1e-2) ? (top_z - t) : fp.terrain_z_range.x;
    out_height[id.xy] = isfinite(gz) ? gz : fp.terrain_z_range.x;
}
#else
Texture2D<float> in_height;
RWTexture2D<float2> out_terrain;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    out_terrain.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;

    float center_z = in_height.Load(int3(id.xy, 0));
    float sum_z = 0.0;
    float count = 0.0;
    // Wide 9x9 kernel (~150-350 m radius) measures true valley hollowness vs ridge crests!
    [unroll]
    for (int dy = -4; dy <= 4; ++dy)
    {
        [unroll]
        for (int dx = -4; dx <= 4; ++dx)
        {
            int2 nc = clamp(int2(id.xy) + int2(dx, dy) * 2, int2(0), int2(w - 1u, h - 1u));
            sum_z += in_height.Load(int3(nc, 0));
            count += 1.0;
        }
    }
    float mean_z = sum_z / max(count, 1.0);
    // Clamp into half-float safe range while keeping full metre precision in valleys.
    float hollow = clamp(mean_z - center_z, -500.0, 500.0);
    out_terrain[id.xy] = float2(clamp(center_z, -30000.0, 30000.0), hollow);
}
#endif
