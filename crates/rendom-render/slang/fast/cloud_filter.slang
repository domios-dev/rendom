// Half-res depth-aware 3x3 spatial bilateral filter for volumetric clouds & far air.
// Removes any blue-noise step jitter with ZERO temporal history (single frame == clip frame)
// while preserving razor-sharp mountain/building silhouettes against bright clouds.
#include "air_common.slang"

Texture2D<float4> in_cloud;
Texture2D<float>  in_depth;
RWTexture2D<float4> out_cloud;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    out_cloud.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;

    float4 center = in_cloud.Load(int3(id.xy, 0));
    float  c_depth = in_depth.Load(int3(id.xy, 0));
    float  log_c = log(max(c_depth, 0.25));

    float4 acc = float4(0.0);
    float  w_sum = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        float wy = (dy == 0) ? 0.50 : 0.25;
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float wx = (dx == 0) ? 0.50 : 0.25;
            int2 nc = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(w - 1u, h - 1u));
            float4 s = in_cloud.Load(int3(nc, 0));
            float  nd = in_depth.Load(int3(nc, 0));
            float  dl = abs(log(max(nd, 0.25)) - log_c);
            float  wd = exp(-dl * dl * 18.0);
            // Also keep sharp opacity edges (carved stylised clouds stay crisp!).
            float  da = abs(s.a - center.a) * 4.5;
            float  wa = exp(-da * da);
            float  wt = wx * wy * wd * wa;
            acc   += s * wt;
            w_sum += wt;
        }
    }

    float4 res = w_sum > 1e-6 ? acc / w_sum : center;
    out_cloud[id.xy] = all(isfinite(res)) ? res : center;
}
