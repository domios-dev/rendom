// Half/quarter-res 5x5 depth-aware Gaussian bilateral filter for clouds, valley steam and sand veils.
// Eliminates raymarch jitter dots at thin cloud edges with ZERO temporal history (single frame == clip frame)
// while preserving razor-sharp foreground silhouettes via log-depth weighting.
#include "air_common.slang"

ConstantBuffer<FroxelParams> fp;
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

    // Tight 3x3 depth-aware kernel keeps razor-sharp desert sand snakes & crest veils crisp;
    // wider 5x5 depth-aware Gaussian eliminates all screen-door jitter dots on distant cloud edges.
    bool tight = (fp.flags & 16u) != 0u;
    int rad = tight ? 1 : 2;
    static const float G5[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };
    static const float G3[3] = { 0.25, 0.50, 0.25 };

    float4 acc = float4(0.0);
    float  w_sum = 0.0;

    for (int dy = -rad; dy <= rad; ++dy)
    {
        float wy = tight ? G3[dy + 1] : G5[dy + 2];
        for (int dx = -rad; dx <= rad; ++dx)
        {
            float wx = tight ? G3[dx + 1] : G5[dx + 2];
            int2 nc = clamp(int2(id.xy) + int2(dx, dy), int2(0), int2(w - 1u, h - 1u));
            float4 s = in_cloud.Load(int3(nc, 0));
            float  nd = in_depth.Load(int3(nc, 0));
            float  dl = abs(log(max(nd, 0.25)) - log_c);
            float  wd = exp(-dl * dl * 22.0);
            float  wt = wx * wy * wd;
            acc   += s * wt;
            w_sum += wt;
        }
    }

    float4 res = w_sum > 1e-6 ? acc / w_sum : center;
    out_cloud[id.xy] = all(isfinite(res)) ? res : center;
}
