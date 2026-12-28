// Pass 3 of unified froxel air: depth-slice-preserving 3x3x1 bilateral spatial filter.
// Smooths single-froxel shadow penumbras & sub-cell jitter with zero temporal history
// (so frame N alone is bit-identical to frame N in a sequence or after a camera cut).
#include "air_common.slang"

ConstantBuffer<FroxelParams> fp;
Texture3D<float4> in_light;
RWTexture3D<float4> out_light;

[shader("compute")]
[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= fp.dims)) return;

    float4 center = in_light.Load(int4(id, 0));
    if (center.a <= 1e-6 && !any(center.rgb > 1e-6))
    {
        out_light[id] = center;
        return;
    }

    float3 acc_rgb = float3(0.0);
    float  acc_sig = 0.0;
    float  w_sum   = 0.0;
    float  c_sig   = center.a;
    float  sig_tol = 0.04 + 0.35 * c_sig;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        float wy = (dy == 0) ? 0.50 : 0.25;
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float wx = (dx == 0) ? 0.50 : 0.25;
            int3 nc = int3(
                clamp(int(id.x) + dx, 0, int(fp.dims.x) - 1),
                clamp(int(id.y) + dy, 0, int(fp.dims.y) - 1),
                int(id.z)
            );
            float4 s = in_light.Load(int4(nc, 0));
            float ds = abs(s.a - c_sig) / sig_tol;
            float w = wx * wy * exp(-ds * ds);
            acc_rgb += s.rgb * w;
            acc_sig += s.a * w;
            w_sum   += w;
        }
    }

    float inv = 1.0 / max(w_sum, 1e-6);
    float4 res = float4(acc_rgb * inv, acc_sig * inv);
    out_light[id] = all(isfinite(res)) ? res : center;
}
