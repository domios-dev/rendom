#if MESHES
#include "receiver_faces.slang"
#endif

float skyBlocker(RaytracingAccelerationStructure accel, RayDesc ray, uint receiver, float local, bool closest)
{
    uint flags = closest ? RAY_FLAG_NONE : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(accel, flags, SHADOW_MASK, ray);
    q.Proceed();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return ray.TMax;
#if MESHES
    if (q.CommittedInstanceID() != receiver || q.CommittedTriangleFrontFace() || q.CommittedRayT() >= local)
        return q.CommittedRayT();

    // The simplified surface started just inside the original mesh. Keep
    // looking from the original ray origin so another caster still counts.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> retry;
    retry.TraceRayInline(accel, flags, SHADOW_MASK, ray);
    while (retry.Proceed())
    {
        if (retry.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (retry.CandidateInstanceID() != receiver || retry.CandidateTriangleFrontFace() ||
            retry.CandidateTriangleRayT() >= local)
            retry.CommitNonOpaqueTriangleHit();
    }
    return retry.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? retry.CommittedRayT() : ray.TMax;
#else
    return q.CommittedRayT();
#endif
}

#if MESHES
float lodShadow(Hit hit, float3 way, float far, float local)
{
    float3 from = off_surface(hit, 0.0, way);
    RayDesc ray = {from, 0.0, way, far};
    if (sparams.has_flying != 0u && skyBlocker(flying, ray, hit.row, local, false) < far) return 0.0;
    if (sparams.has_landed != 0u && skyBlocker(landed, ray, hit.row, local, false) < far) return 0.0;
    if (sparams.planes != 0u && anyPlaneHit(from, way, far)) return 0.0;
    return 1.0;
}

#endif

float skyBlockerDistance(Hit hit, float3 way, float far, float local)
{
    RayDesc ray = {off_surface(hit, 0.0, way), 0.0, way, far};
    if (sparams.has_flying != 0u) ray.TMax = skyBlocker(flying, ray, hit.row, local, true);
    if (sparams.has_landed != 0u) ray.TMax = skyBlocker(landed, ray, hit.row, local, true);
    for (uint i = 0u; i < sparams.planes; i++)
        ray.TMax = planeHitDistance(planes[i], ray.Origin, way, ray.TMax);
    return ray.TMax;
}

float3 ambientSky(LookStage st, float3 way)
{
    return sky_light(st.sky, way) + moon_glow(st.moon, way)
        + st.sky.fill * lerp(1.0, 0.5 + 0.5 * way.z, st.sky.fill_up);
}

// Cosine-weighted hemisphere quadrature in the surface frame. A gentle
// rotation in material space spreads the directions across nearby samples.
float4 skyProbe(LookStage st, Hit h, float3 normal, uint packed_face)
{
    float3 tangent, bitangent;
    frame_of(normal, tangent, bitangent);
    float angle = 1.5 * sin(dot(h.pattern_point, float3(1.7, 2.3, 2.9)));
    float2 axis = float2(cos(angle), sin(angle));
    float4 sky = 0.0;
    float local = 0.0;
#if MESHES
    if (packed_face == LOD_RECEIVER_FACE)
        local = min(0.02, 0.5 * frame.pixel * h.distance);
#endif
    float reach = 30.0;
    [unroll]
    for (uint i = 0u; i < 2u; i++)
    {
        float r2 = 0.25 + 0.5 * float(i);
        float3 way = sqrt(r2) * (axis.x * tangent + axis.y * bitangent) + sqrt(1.0 - r2) * normal;
        float distance = skyBlockerDistance(h, way, reach, local);
        if (distance >= reach)
        {
            sky.rgb += ambientSky(st, way);
        }
        else
        {
            // The broad spill approximation should not fill the contact
            // between two nearby faces with unshadowed key light.
            float spill = smoothstep(0.0, 0.6, distance);
            sky += float4(st.sky.fill * 0.25, 1.0) * spill;
        }
        axis = -axis;
    }
    return sky * 0.5;
}
