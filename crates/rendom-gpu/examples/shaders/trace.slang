// One ray for each pixel and one to the sun, added to the sum over the time samples.
#include "params.slang"
RaytracingAccelerationStructure scene;
RWTexture2D<float4> sum;

static const float3 SUN = normalize(float3(0.5, 0.8, 0.35));

bool shadowed(float3 p)
{
    RayDesc r = { p, 0.001, SUN, 1000.0 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, r);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_NOTHING;
}

float3 look(float3 from, float3 dir)
{
    RayDesc r = { from, 0.0, dir, 1000.0 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, r);
    q.Proceed();
    float3 sky = lerp(float3(0.30, 0.36, 0.45), float3(0.05, 0.09, 0.18), saturate(dir.y * 2.0));
    float3 p, n, colour;
    float t;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        t = q.CommittedRayT();
        uint side = q.CommittedPrimitiveIndex() / 2;               // two triangles for each side: -x +x -y +y -z +z
        float3 axis = float3(side / 2 == 0, side / 2 == 1, side / 2 == 2) * ((side & 1) != 0 ? 1.0 : -1.0);
        n = normalize(mul(axis, (float3x3)q.CommittedWorldToObject3x4()));
        colour = 0.35 + 0.35 * float3(random(q.CommittedInstanceID(), 5), random(q.CommittedInstanceID(), 6), 0.4);
    }
    else if (dir.y < 0.0)
    {
        t = -from.y / dir.y;
        n = float3(0, 1, 0);
        colour = float3(0.22, 0.21, 0.20);
    }
    else return sky;
    p = from + dir * t + n * 0.002;
    float sun = max(0.0, dot(n, SUN));
    if (sun > 0.0 && shadowed(p)) sun = 0.0;
    float3 lit = colour * (sun * float3(1.6, 1.4, 1.1) + float3(0.16, 0.2, 0.28) * (0.6 + 0.4 * n.y));
    return lerp(sky, lit, exp(-t * 0.004));
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.width || id.y >= params.height) return;
    float2 jitter = float2(random(params.sample, 11), random(params.sample, 12));
    float2 uv = (float2(id.xy) + jitter - 0.5 * float2(params.width, params.height)) / params.height;
    float reach = side() * 1.5 + 6.0;
    float3 from = float3(0.45 * reach, 0.42 * reach + 3.0, 1.1 * reach), at = float3(0, 1.0, 0);
    float3 z = normalize(at - from), x = normalize(cross(z, float3(0, 1, 0))), y = cross(x, z);
    float3 dir = normalize(z * 1.1 + x * uv.x - y * uv.y);
    float4 before = params.sample == 0 ? float4(0.0) : sum[id.xy];
    sum[id.xy] = before + float4(look(from, dir), 1.0);
}
