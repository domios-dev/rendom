static const uint SHADOW_MASK = 4u | (4u << 4u); // SHADOW bit for both boxes/shapes and meshes

struct FastShadeParams
{
    uint has_landed;
    uint has_flying;
    uint planes;
    uint foggy;
    uint edge_mode;
    uint max_edges;
    uint shaft_grid;
    uint has_unlit;
    uint surface_bounce;
    uint indirect;
    uint2 soft_shadows;
    uint2 shadow_carriers;
};
ConstantBuffer<FastShadeParams> sparams;

#if !SHADOW_PARAMS_ONLY
#ifndef CUTS
#define CUTS 0
#endif
#ifndef CUT_SHADOW_CHEAP
#define CUT_SHADOW_CHEAP 0
#endif
#if CUTS
#define CUT_RAYS 1
#include "fast_cuts.slang"
#if CUT_SHADOW_CHEAP
static const float CUT_SHADOW_CAM_DIST = 30.0;
static const float CUT_SHADOW_RAY_DIST = 25.0;
static const uint CUT_SHADOW_MAX_STEPS = 8u;
#endif
#endif
struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;
};

StructuredBuffer<PlaneRest> planes;
RaytracingAccelerationStructure landed;
RaytracingAccelerationStructure flying;
bool anyAccelHit(RaytracingAccelerationStructure accel, float3 origin, float3 dir, float tmax)
{
    RayDesc desc = { origin, 0.0, dir, tmax };
#if CUTS && CUT_SHADOW_CHEAP
    if (length(origin - frame.eye) > CUT_SHADOW_CAM_DIST)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
        q.Proceed();
        return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    }
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    uint steps = 0u;
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        float rt = q.CandidateTriangleRayT();
        if (rt > CUT_SHADOW_RAY_DIST || steps >= CUT_SHADOW_MAX_STEPS ||
            cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics(), origin, dir, rt, frame.pixel))
            q.CommitNonOpaqueTriangleHit();
        steps++;
    }
#elif CUTS
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics(), origin, dir, q.CandidateTriangleRayT(), frame.pixel))
            q.CommitNonOpaqueTriangleHit();
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    q.Proceed();
#endif
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float planeHitDistance(PlaneRest p, float3 origin, float3 dir, float tmax)
{
    if ((p.seen & 4u) == 0u) return tmax;
    float3 from = rotateBack(p.turn, origin - p.middle);
    float3 way = rotateBack(p.turn, dir);
    if (abs(way.z) < 1e-8) return tmax;
    float t = (0.5 * p.size.z - from.z) / way.z;
    if (t <= 0.0 || t >= tmax) return tmax;
    float2 place = from.xy + t * way.xy;
    return all(abs(place) <= 0.5 * p.size.xy) ? t : tmax;
}

bool anyPlaneHit(float3 origin, float3 dir, float tmax)
{
    for (uint i = 0u; i < sparams.planes; i++)
        if (planeHitDistance(planes[i], origin, dir, tmax) < tmax) return true;
    return false;
}

// 1-ray hardware VK_KHR_ray_query visibility check (1.0 = lit, 0.0 = shadowed).
float traceShadow(float3 origin, float3 dir, float tmax)
{
    if (tmax <= 0.0) return 1.0;
    if (sparams.has_flying != 0u && anyAccelHit(flying, origin, dir, tmax)) return 0.0;
    if (sparams.has_landed != 0u && anyAccelHit(landed, origin, dir, tmax)) return 0.0;
    if (sparams.planes != 0u && anyPlaneHit(origin, dir, tmax)) return 0.0;
    return 1.0;
}

// Short-range ambient/contact blocker query: hardware-opaque when CUT_SHADOW_CHEAP is enabled,
// exact alpha-tested cutouts by default.
float closestAccelBlocker(RaytracingAccelerationStructure accel, float3 origin, float3 dir, float limit)
{
    RayDesc desc = {origin, 0.0, dir, limit};
#if CUTS && !CUT_SHADOW_CHEAP
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics(), origin, dir, q.CandidateTriangleRayT(), frame.pixel))
            q.CommitNonOpaqueTriangleHit();
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    q.Proceed();
#endif
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedRayT() : limit;
}

float closestBlocker(float3 origin, float3 dir, float limit)
{
    float t = limit;
    if (sparams.has_flying != 0u) t = closestAccelBlocker(flying, origin, dir, t);
    if (sparams.has_landed != 0u) t = closestAccelBlocker(landed, origin, dir, t);
    for (uint i = 0u; i < sparams.planes; i++)
        t = planeHitDistance(planes[i], origin, dir, t);
    return t;
}
#endif

