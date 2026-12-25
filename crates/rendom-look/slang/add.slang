// Adds the light of one round. Rounds come in the order 0, 1, 2 ... In the first ones every pixel has one sample; in
// the others plan.slang decides, and then each pixel looks up where its samples were drawn.
#include "tiles.slang"
struct Add { uint2 size; uint2 tile; uint sample; uint samples; uint first; };
ConstantBuffer<Add> add;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float> share_sum;
#if PLANNED
StructuredBuffer<uint> starts;
#else
RWStructuredBuffer<float2> moments;     // the sum of the brightness, and of its square
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= add.size)) return;
    uint at = id.y * add.size.x + id.x;
#if PLANNED
    uint tile = tile_at(id.xy, add.size, add.tile), rounds = add.samples - add.first, round = add.sample - add.first;
    uint start = starts[tile], end = starts[tile + 1];
    for (uint i = start + (round + rounds - start % rounds) % rounds; i < end; i += rounds)
    {
        uint2 p = pixel_in(i / rounds, id.xy, add.size, add.tile);
        uint from = p.y * add.size.x + p.x;
        sum[at] += light[from];
        share_sum[at] += share[from];
    }
    if (add.sample + 1 == add.samples)
    {
        // now every pixel holds the sum of as many samples again
        float same = float(add.samples) / float(add.first + end - start);
        sum[at] *= same;
        share_sum[at] *= same;
    }
#else
    float3 c = light[at];
    float b = max(c.r, max(c.g, c.b));
    bool begin = add.sample == 0;
    sum[at] = (begin ? float3(0.0) : sum[at]) + c;
    share_sum[at] = (begin ? 0.0 : share_sum[at]) + share[at];
    moments[at] = (begin ? float2(0.0) : moments[at]) + float2(b, b * b);
#endif
}
