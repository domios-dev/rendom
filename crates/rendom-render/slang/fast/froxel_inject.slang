// Pass 1 of unified froxel air: injects density, scattering albedo, emission and phase
// from global air.fog + all named AirVolumeGpu volumes into the 3D froxel textures.
// Uses 4 deterministic stratified sub-slice taps per froxel (zero temporal history).
#include "air_common.slang"

ConstantBuffer<FroxelParams> fp;
StructuredBuffer<LookStage> stage;
StructuredBuffer<AirVolumeGpu> volumes;
StructuredBuffer<float4> air_paths;
StructuredBuffer<float2> air_outlines;
StructuredBuffer<AirObstacleGpu> air_obstacles;

RWTexture3D<float4> out_media;  // rgb: albedo * sigma_s, a: sigma_t
RWTexture3D<float4> out_emit;   // rgb: emission, a: packed phase_g
RWTexture3D<float4> out_extra;  // r: phase_back, g: multi_scatter, b: shadow_weight, a: ambient_scale

[shader("compute")]
[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= fp.dims)) return;

    LookStage st = stage[0];
    float2 uv = (float2(id.xy) + 0.5) / float2(fp.dims.xy);
    float3 ray_u = froxel_ray_unnorm(uv);

    // Slice k spans [z0, z1] centered on texel k's depth endpoint.
    float u0 = id.z == 0u ? 0.0 : (float(id.z) - 0.5) / float(fp.dims.z);
    float u1 = (float(id.z) + 0.5) / float(fp.dims.z);
    float z0 = froxel_u_to_z(fp, u0);
    float z1 = froxel_u_to_z(fp, u1);
    float dz = max(z1 - z0, 1e-4);
    float3 cell_step = ray_u * (dz * 0.25);

    // Deterministic per-froxel sub-slice stratification (stateless, frame-independent).
    float3 jitter = air_hash3(id, frame.seed.x);
    float3 scatter_sum = float3(0.0);
    float  sigma_sum   = 0.0;
    float3 emit_sum    = float3(0.0);
    float4 extra_sum   = float4(0.0);
    float  phase_g_sum = 0.0;

    static const uint TAPS = 4u;
    [unroll]
    for (uint t = 0u; t < TAPS; ++t)
    {
        float frac_z = (float(t) + frac(jitter.z + float(t) * 0.61803398875)) / float(TAPS);
        float2 sub_uv = uv + (frac(jitter.xy + float2(float(t) * 0.75487766, float(t) * 0.56984029)) - 0.5) / float2(fp.dims.xy);
        float3 p = frame.eye + froxel_ray_unnorm(sub_uv) * lerp(z0, z1, frac_z);

        AirSample s = eval_all_air_with_wake(st, fp, p, cell_step, volumes, air_paths, air_outlines, air_obstacles);
        scatter_sum += s.scatter_coeff;
        sigma_sum   += s.sigma_t;
        emit_sum    += s.emission;
        phase_g_sum += s.phase_g * s.sigma_t;
        extra_sum   += float4(s.phase_back, s.multi_scatter, s.shadow_weight, s.ambient_scale) * s.sigma_t;
    }

    float inv_taps = 1.0 / float(TAPS);
    float sigma_t = sigma_sum * inv_taps;
    float3 scatter = scatter_sum * inv_taps;
    float3 emit = emit_sum * inv_taps;
    float phase_g = sigma_sum > 1e-7 ? phase_g_sum / sigma_sum : 0.45;
    float4 extra = sigma_sum > 1e-7 ? extra_sum / sigma_sum : float4(-0.15, 0.85, 1.0, 1.0);

    out_media[id] = all(isfinite(scatter)) && isfinite(sigma_t) ? float4(scatter, sigma_t) : float4(0.0);
    out_emit[id]  = all(isfinite(emit)) && isfinite(phase_g)    ? float4(emit, phase_g)    : float4(0.0, 0.0, 0.0, 0.45);
    out_extra[id] = all(isfinite(extra))                        ? extra                    : float4(-0.15, 0.85, 1.0, 1.0);
}
