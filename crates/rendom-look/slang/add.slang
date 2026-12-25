// Adds the light of one sample. Samples come in the order 0, 1, 2 ...
#include "tiles.slang"
struct Add { uint2 size; uint sample; };
ConstantBuffer<Add> add;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
StructuredBuffer<uint> resting;
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float> share_sum;
RWStructuredBuffer<float2> moments;     // the sum of the brightness, and of its square

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= add.size)) return;
    uint at = id.y * add.size.x + id.x;
    if (add.sample == 0) { sum[at] = float3(0.0); share_sum[at] = 0.0; moments[at] = float2(0.0); }
    if (resting[tile_at(id.xy, add.size)] != 0)
    {
        // a pixel at rest adds its own mean, so every pixel holds the sum of as many samples
        float more = float(add.sample + 1) / float(add.sample);
        sum[at] *= more;
        share_sum[at] *= more;
        moments[at] *= more;
        return;
    }
    float3 c = light[at];
    float b = max(c.r, max(c.g, c.b));
    sum[at] += c;
    share_sum[at] += share[at];
    moments[at] += float2(b, b * b);
}
