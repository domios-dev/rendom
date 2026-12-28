#if MESHES
#include "rest.slang"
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
    uint inst = pieceRow(receiver);
    if (q.CommittedInstanceID() != inst || q.CommittedTriangleFrontFace() || q.CommittedRayT() >= local)
        return q.CommittedRayT();

    // The simplified surface started just inside the original mesh. Keep
    // looking from the original ray origin so another caster still counts.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> retry;
    retry.TraceRayInline(accel, flags, SHADOW_MASK, ray);
    while (retry.Proceed())
    {
        if (retry.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (retry.CandidateInstanceID() != inst || retry.CandidateTriangleFrontFace() ||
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
