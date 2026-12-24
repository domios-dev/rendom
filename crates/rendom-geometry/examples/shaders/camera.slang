// One ray for each pixel, at a place of its own in each sample.
#include "stage.slang"
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<float3> weights;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint2 seed = uint2(11, 0);
    float2 at = 0.5;
    if (params.samples > 1)
        at = float2(randomUnit(randomOfSample(seed, 0, id.xy, params.sample, RANDOM_PIXEL)),
                    randomUnit(randomOfSample(seed, 0, id.xy, params.sample, RANDOM_PIXEL + 1)));
    at = (float2(id.xy) + at) / float2(params.size) * 2.0 - 1.0;
    float3 aside = params.right * at.x - params.up * at.y;
    Ray ray = { params.eye, 1e4, normalize(params.middle + aside), 0.0 };
    if (params.parallel != 0) { ray.from += aside; ray.way = normalize(params.middle); }
    uint i = id.y * params.size.x + id.x;
    rays[i] = ray;
    weights[i] = float3(1.0);
}
