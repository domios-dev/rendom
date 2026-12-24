// Plain light for judging a motion: one sun with shadow, a sky, a floor. Not the engine's look.
import piece;
import random;

struct Params
{
    float3 from; uint sample;
    float3 right; uint samples;
    float3 middle; float floor;
    float3 up; uint frame;
    uint2 size; uint2 unused;
};
ConstantBuffer<Params> params;
RaytracingAccelerationStructure scene;
StructuredBuffer<PieceRest> rest;
RWTexture2D<float4> sum;

static const float3 SUN = normalize(float3(-0.55, -0.6, 0.75));

bool blocked(float3 place)
{
    RayDesc r = { place, 0.0, SUN, 400.0 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, r);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_NOTHING;
}

float3 light(float3 from, float3 way)
{
    float3 sky = lerp(float3(0.10, 0.13, 0.19), float3(0.02, 0.03, 0.06), saturate(way.z * 2.0));
    RayDesc r = { from, 0.0, way, 1000.0 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, r);
    q.Proceed();
    float t = way.z < 0.0 ? (params.floor - from.z) / way.z : 1e9;
    float3 normal = float3(0, 0, 1), colour = float3(0.07, 0.075, 0.08);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && q.CommittedRayT() < t)
    {
        t = q.CommittedRayT();
        uint side = q.CommittedPrimitiveIndex() / 2;
        float3 axis = float3(side / 2 == 0, side / 2 == 1, side / 2 == 2) * ((side & 1) != 0 ? 1.0 : -1.0);
        normal = normalize(mul(axis, (float3x3)q.CommittedWorldToObject3x4()));
        PieceRest piece = rest[q.CommittedInstanceID()];
        colour = piece.colour * (0.7 + 0.6 * randomUnit(randomOfElement(piece.seed, 20)));
    }
    if (t > 900.0) return sky;
    float3 place = from + way * t + normal * 0.01;
    float sun = max(0.0, dot(normal, SUN));
    if (sun > 0.0 && blocked(place)) sun = 0.0;
    float3 lit = colour * (sun * float3(3.0, 2.7, 2.3) + float3(0.25, 0.32, 0.45) * (0.7 + 0.3 * normal.z));
    return lerp(sky, lit, exp(-t * 0.002));
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint2 seed = uint2(7, 0);
    float2 jitter = float2(randomUnit(randomOfSample(seed, params.frame, id.xy, params.sample, 0)),
                           randomUnit(randomOfSample(seed, params.frame, id.xy, params.sample, 1)));
    float2 at = (float2(id.xy) + jitter) / float2(params.size) * 2.0 - 1.0;
    float3 way = normalize(params.middle + params.right * at.x - params.up * at.y);
    float4 before = params.sample == 0 ? float4(0.0) : sum[id.xy];
    sum[id.xy] = before + float4(light(params.from, way), 1.0) / float(params.samples);
}
