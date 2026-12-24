// Adds the light of one sample. Samples come in the order 0, 1, 2 ...
import hit;
#include "tiles.slang"
struct Add { uint2 size; uint sample; float softened; };
ConstantBuffer<Add> add;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
StructuredBuffer<uint> resting;
StructuredBuffer<float3> bounced;
StructuredBuffer<float4> dull;
StructuredBuffer<Hit> hits;             // of the camera
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float> share_sum;
RWStructuredBuffer<float2> moments;     // the sum of the brightness, and of its square
RWStructuredBuffer<float3> bounced_sum;  // these four are for soften.slang
RWStructuredBuffer<float4> tint;
RWStructuredBuffer<float3> place_sum;
RWStructuredBuffer<float3> normal_sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= add.size)) return;
    uint at = id.y * add.size.x + id.x;
    if (add.sample == 0) { sum[at] = float3(0.0); share_sum[at] = 0.0; moments[at] = float2(0.0); bounced_sum[at] = float3(0.0); tint[at] = float4(0.0); place_sum[at] = float3(0.0); normal_sum[at] = float3(0.0); }
    if (resting[tile_at(id.xy, add.size)] != 0)
    {
        // a pixel at rest adds its own mean, so every pixel holds the sum of as many samples
        float more = float(add.sample + 1) / float(add.sample);
        sum[at] *= more;
        share_sum[at] *= more;
        moments[at] *= more;
        bounced_sum[at] *= more;
        tint[at] *= more;
        place_sum[at] *= more;
        normal_sum[at] *= more;
        return;
    }
    float3 c = light[at];
    if (any(dull[at].rgb > 0.0))
    {
        bounced_sum[at] += bounced[at];
        tint[at] += float4(dull[at].rgb, 1.0);
        place_sum[at] += hits[at].place;
        normal_sum[at] += hits[at].normal;
    }
    // noise that is smoothed later needs no samples
    c -= bounced[at] * add.softened;
    float b = max(c.r, max(c.g, c.b));
    sum[at] += light[at];
    share_sum[at] += share[at];
    moments[at] += float2(b, b * b);
}
