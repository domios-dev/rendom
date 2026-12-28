#if MESHES
#include "rest.slang"
#include "receiver_faces.slang"

// Back-face self-hit skip distance against the full BLAS.
// - Cluster-LOD receivers (`is_lod`): follows the 0.5-pixel geometric error
//   divided by grazing slope, plus float precision at world distance.
// - Non-LOD receivers far from the origin (`> 200 m`): covers float32
//   BLAS/raster error on multi-km meshes while staying 0 on small scenes.
// Only back-face hits on the receiver's own instance are skipped, so separate
// casters and front-facing overhangs keep full contact shadows at every scale.
float localSelfSkip(Hit hit, float3 way, bool is_lod)
{
    float3 size = abs(hit.place);
    float coord = max(size.x, max(size.y, size.z));
    float slope = max(abs(dot(hit.normal, way)), 0.15);
    if (is_lod)
    {
        float pixel_err = frame.pixel * hit.distance;
        float skip = max(1e-3 + 4e-6 * coord, 1.5 * pixel_err / slope);
        return min(skip, 0.05 * hit.distance);
    }
    if (coord > 200.0)
        return min(4e-6 * coord / slope, 0.05 * hit.distance);
    return 0.0;
}
#endif

float skyBlocker(RaytracingAccelerationStructure accel, RayDesc ray, uint receiver, float local, bool closest)
{
    uint flags = closest ? RAY_FLAG_NONE : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    bool has_hit = false;
    uint hit_inst = 0u;
    bool hit_front = false;
    float hit_t = ray.TMax;
#if CUTS
    if (length(ray.Origin - frame.eye) > CUT_SHADOW_CAM_DIST)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(accel, flags, SHADOW_MASK, ray);
        q.Proceed();
        has_hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        if (has_hit) { hit_inst = q.CommittedInstanceID(); hit_front = q.CommittedTriangleFrontFace(); hit_t = q.CommittedRayT(); }
    }
    else
    {
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(accel, flags, SHADOW_MASK, ray);
        uint steps = 0u;
        while (q.Proceed())
        {
            if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
            float rt = q.CandidateTriangleRayT();
            if (rt > CUT_SHADOW_RAY_DIST || steps >= CUT_SHADOW_MAX_STEPS ||
                cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                            q.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, rt, frame.pixel))
                q.CommitNonOpaqueTriangleHit();
            steps++;
        }
        has_hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        if (has_hit) { hit_inst = q.CommittedInstanceID(); hit_front = q.CommittedTriangleFrontFace(); hit_t = q.CommittedRayT(); }
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(accel, flags, SHADOW_MASK, ray);
    q.Proceed();
    has_hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (has_hit) { hit_inst = q.CommittedInstanceID(); hit_front = q.CommittedTriangleFrontFace(); hit_t = q.CommittedRayT(); }
#endif
    if (!has_hit) return ray.TMax;
#if MESHES
    uint inst = pieceRow(receiver);
    if (local <= 0.0 || hit_inst != inst || hit_front || hit_t >= local)
        return hit_t;

    // The simplified or distant mesh started just inside the original BLAS. Keep
    // looking from the original ray origin so another caster still counts.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> retry;
    retry.TraceRayInline(accel, flags, SHADOW_MASK, ray);
    uint rsteps = 0u;
    while (retry.Proceed())
    {
        if (retry.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        float rt = retry.CandidateTriangleRayT();
        if (retry.CandidateInstanceID() != inst || retry.CandidateTriangleFrontFace() ||
            rt >= local)
        {
#if CUTS
            if (retry.CandidateGeometryIndex() != 0u && rt <= CUT_SHADOW_RAY_DIST && rsteps < CUT_SHADOW_MAX_STEPS &&
                length(ray.Origin - frame.eye) <= CUT_SHADOW_CAM_DIST &&
                !cutThereRay(retry.CandidateInstanceID(), retry.CandidatePrimitiveIndex(), retry.CandidateGeometryIndex(),
                             retry.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, rt, frame.pixel))
            {
                rsteps++;
                continue;
            }
#endif
            retry.CommitNonOpaqueTriangleHit();
        }
    }
    return retry.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? retry.CommittedRayT() : ray.TMax;
#else
    return hit_t;
#endif
}

#if MESHES
float lodShadowFrom(Hit hit, float3 from, float3 way, float far, float local)
{
    if (far <= 0.0) return 1.0;
    RayDesc ray = {from, 0.0, way, far};
    if (sparams.has_flying != 0u && skyBlocker(flying, ray, hit.row, local, false) < far) return 0.0;
    if (sparams.has_landed != 0u && skyBlocker(landed, ray, hit.row, local, false) < far) return 0.0;
    if (sparams.planes != 0u && anyPlaneHit(from, way, far)) return 0.0;
    return 1.0;
}

float lodShadow(Hit hit, float3 way, float far, float local)
{
    return lodShadowFrom(hit, off_surface(hit, 0.0, way), way, far, local);
}

float lodClosestBlocker(Hit hit, float3 from, float3 way, float far, float local)
{
    RayDesc ray = {from, 0.0, way, far};
    if (sparams.has_flying != 0u) ray.TMax = skyBlocker(flying, ray, hit.row, local, true);
    if (sparams.has_landed != 0u) ray.TMax = skyBlocker(landed, ray, hit.row, local, true);
    for (uint i = 0u; i < sparams.planes; i++)
        ray.TMax = planeHitDistance(planes[i], from, way, ray.TMax);
    return ray.TMax;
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
