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
RWTexture2D<float4> out_terrain; // R: ground_z, G: hollowness (mean_z - ground_z), B: slope_x, A: slope_y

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
    // 7x7 neighborhood measures valley hollows (>0) AND razor dune crests (<0)!
    [unroll]
    for (int dy = -3; dy <= 3; ++dy)
    {
        [unroll]
        for (int dx = -3; dx <= 3; ++dx)
        {
            int2 nc = clamp(int2(id.xy) + int2(dx, dy) * 3, int2(0), int2(w - 1u, h - 1u));
            sum_z += in_height.Load(int3(nc, 0));
            count += 1.0;
        }
    }
    float mean_z = sum_z / max(count, 1.0);
    float hollow = clamp(mean_z - center_z, -500.0, 500.0);

    // Terrain gradient (dz/dx, dz/dy) in m/m for windward speed-up & lee slip-face separation!
    int2 xp = int2(min(id.x + 1u, w - 1u), id.y);
    int2 xm = int2(id.x > 0u ? id.x - 1u : 0u, id.y);
    int2 yp = int2(id.x, min(id.y + 1u, h - 1u));
    int2 ym = int2(id.x, id.y > 0u ? id.y - 1u : 0u);
    float cell_x = max(1.0 / max(fp.terrain_bounds.z * float(w), 1e-6), 0.1);
    float cell_y = max(1.0 / max(fp.terrain_bounds.w * float(h), 1e-6), 0.1);
    float sx = clamp((in_height.Load(int3(xp, 0)) - in_height.Load(int3(xm, 0))) / (2.0 * cell_x), -8.0, 8.0);
    float sy = clamp((in_height.Load(int3(yp, 0)) - in_height.Load(int3(ym, 0))) / (2.0 * cell_y), -8.0, 8.0);

    out_terrain[id.xy] = float4(clamp(center_z, -30000.0, 30000.0), hollow, sx, sy);
}
#endif
