// Adds the dust of all samples to the light of the frame.
#include "grain.slang"
struct Whole { uint2 size; float share; };
ConstantBuffer<Whole> whole;
StructuredBuffer<uint> low;
StructuredBuffer<uint> high;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= whole.size)) return;
    uint at = id.y * whole.size.x + id.x;
    float3 c;
    for (uint i = 0; i < 3; i++) c[i] = light_of(low[3 * at + i], high[3 * at + i]);
    sum[at] += c * whole.share;
}
