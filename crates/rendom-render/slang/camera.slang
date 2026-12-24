// One ray for each pixel: its own place in the pixel and on the lens for each sample.
import hit;
import random;

struct Params
{
    float3 pos;
    float radius;       // of the lens
    float3 right;       // these three come from Camera::frame
    float focus;
    float3 up;
    uint frame;
    float3 middle;
    uint sample;
    uint2 size;
    uint2 seed;
};

ConstantBuffer<Params> params;
RWStructuredBuffer<Ray> rays;

static const float FARTHEST = 100000.0;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    float4 r;
    for (uint i = 0; i < 4; i++)
        r[i] = randomUnit(randomOfSample(params.seed, params.frame, id.xy, params.sample, RANDOM_PIXEL + i));
    float2 screen = (float2(id.xy) + r.xy) / float2(params.size);
    float3 way = params.middle + params.right * (2.0 * screen.x - 1.0) + params.up * (1.0 - 2.0 * screen.y);
    float angle = 6.28318531 * r.w;
    float2 spot = params.radius * sqrt(r.z) * float2(cos(angle), sin(angle));
    float3 lens = normalize(params.right) * spot.x + normalize(params.up) * spot.y;
    rays[id.y * params.size.x + id.x] = { params.pos + lens, FARTHEST, normalize(way * params.focus - lens), 0.0 };
}
