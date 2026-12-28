// The camera's rays for clay: no lens and no shutter. A sample is one of four fixed places in the pixel, for smooth edges.
import hit;

struct Params
{
    float3 eye;
    uint sample;
    float3 right;
    uint unused;
    float3 middle;
    float farthest;
    float3 up;
    uint unused2;
    uint2 size;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
RWStructuredBuffer<Ray> rays;

static const float2 PLACES[4] = { float2(0.375, 0.125), float2(0.875, 0.375), float2(0.125, 0.625), float2(0.625, 0.875) };

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
#if CENTER_SAMPLE
    float2 offset = float2(0.5);
#else
    float2 offset = PLACES[params.sample & 3];
#endif
    float2 at = (float2(id.xy) + offset) / float2(params.size);
    float3 way = params.middle + params.right * (2.0 * at.x - 1.0) + params.up * (1.0 - 2.0 * at.y);
    rays[id.y * params.size.x + id.x] = { params.eye, params.farthest, normalize(way), 0.0 };
}
