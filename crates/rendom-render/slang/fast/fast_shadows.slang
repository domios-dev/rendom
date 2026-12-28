static const uint SHADOW_MASK = 4u | (4u << 4u); // SHADOW bit for both boxes/shapes and meshes

struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;
};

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
};
ConstantBuffer<FastShadeParams> sparams;

StructuredBuffer<PlaneRest> planes;
RaytracingAccelerationStructure landed;
RaytracingAccelerationStructure flying;
bool anyAccelHit(RaytracingAccelerationStructure accel, float3 origin, float3 dir, float tmax)
{
    RayDesc desc = { origin, 0.0, dir, tmax };
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

bool anyPlaneHit(float3 origin, float3 dir, float tmax)
{
    for (uint i = 0; i < sparams.planes; i++)
    {
        PlaneRest p = planes[i];
        if ((p.seen & 4u) == 0u) continue;
        float3 from = rotateBack(p.turn, origin - p.middle);
        float3 way = rotateBack(p.turn, dir);
        if (abs(way.z) < 1e-8) continue;
        float t = (0.5 * p.size.z - from.z) / way.z;
        if (t > 0.0 && t < tmax)
        {
            float2 place = from.xy + way.xy * t;
            if (all(abs(place) <= 0.5 * p.size.xy)) return true;
        }
    }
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

