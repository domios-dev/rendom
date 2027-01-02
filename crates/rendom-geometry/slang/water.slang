// World-fixed pool corners. Wave phases arrive reduced in 64 bits for this sample.
struct WaterParams
{
    float3 size;
    float cell;
    uint stride;
    uint count;
    uint first;
    uint pad;
};
RENDOM_PUSH_CONSTANT ConstantBuffer<WaterParams> params;
StructuredBuffer<float4> waves;
RWStructuredBuffer<float3> blas_corners;
RWStructuredBuffer<float3> mesh_corners;
RWStructuredBuffer<uint> mesh_normals;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint corner = id.x;
    if (corner >= params.count) return;
    float2 local = min(float2(corner % params.stride, corner / params.stride) * params.cell, params.size.xy);
    precise float offset = 0.0;
    float2 slope = float2(0.0);
    for (uint i = 0; i < WAVE_COUNT; ++i)
    {
        float4 wave = waves[i];
        precise float angle = (wave.x * local.x + wave.y * local.y) + wave.w;
        float s, c;
        sincos(angle, s, c);
        offset += wave.z * s;
        slope += (wave.z * c) * wave.xy;
    }
    float3 vertex = float3(2.0 * (local - 0.5 * params.size.xy) / params.size.xy,
                           2.0 * offset / params.size.z);
    blas_corners[corner] = vertex;
    uint out_corner = params.first + corner;
    mesh_corners[out_corner] = vertex;

    // Octahedral packing for an upward-facing normal.
    float2 folded = -slope / (abs(slope.x) + abs(slope.y) + 1.0);
    int2 normal = int2(round(folded * 32767.0));
    mesh_normals[out_corner] = (uint(normal.x) & 0xffffu) | ((uint(normal.y) & 0xffffu) << 16);
}
