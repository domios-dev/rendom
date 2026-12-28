// Pass 4 of unified froxel air: exact energy-conserving front-to-back ray accumulation
// (Hillaire 2015). Each slice k stores cumulative (inscatter.rgb, transmittance) at
// texel center vz((k + 0.5) / dims.z) so hardware trilinear lookup has zero half-texel shift.
#include "air_common.slang"

ConstantBuffer<FroxelParams> fp;
Texture3D<float4> in_light;
RWTexture3D<float4> out_scatter; // rgb: accumulated in-scatter, a: transmittance

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= fp.dims.xy)) return;

    float2 uv = (float2(id.xy) + 0.5) / float2(fp.dims.xy);
    // True ray segment length per unit view-Z along this frustum column.
    float ray_scale = length(froxel_ray_unnorm(uv));

    float3 accum_scatter = float3(0.0);
    float  accum_trans   = 1.0;
    float  prev_z        = 0.0;

    [loop]
    for (uint k = 0u; k < fp.dims.z; ++k)
    {
        float u1 = (float(k) + 0.5) / float(fp.dims.z);
        float next_z = froxel_u_to_z(fp, u1);
        float ds = max((next_z - prev_z) * ray_scale, 1e-5);

        float4 cell = in_light.Load(int4(id.xy, k, 0));
        float  sigma_t = max(cell.a, 0.0);
        float3 S       = max(cell.rgb, 0.0);

        float slice_trans = exp(-sigma_t * ds);
        float3 slice_int = sigma_t > 1e-6
            ? S * ((1.0 - slice_trans) / sigma_t)
            : S * ds;

        accum_scatter += accum_trans * slice_int;
        accum_trans   *= slice_trans;

        out_scatter[uint3(id.xy, k)] = float4(accum_scatter, accum_trans);
        prev_z = next_z;
    }
}
