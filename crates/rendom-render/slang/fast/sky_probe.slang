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

// Broad sky/bounce probe: hardware-opaque when film.forest = light (or near-30m
// alpha-tested shadows when `near_cut` is true), exact alpha-tested cutouts by default.
float skyBlocker(RaytracingAccelerationStructure accel, RayDesc ray, uint receiver, float local, bool closest, bool near_cut = false)
{
    uint base_flags = closest ? RAY_FLAG_NONE : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
#if MESHES
    uint inst = pieceRow(receiver);
    uint max_attempts = local > 0.0 ? 2u : 1u;
#else
    uint max_attempts = 1u;
#endif
#if CUTS
    bool cheap = cheapLeafShadows();
    bool far_opaque = cheap && (!near_cut || length(ray.Origin - frame.eye) > CUT_SHADOW_CAM_DIST);
#endif
    for (uint attempt = 0u; attempt < max_attempts; ++attempt)
    {
        uint flags = base_flags;
#if MESHES
        if (attempt != 0u) flags |= RAY_FLAG_FORCE_NON_OPAQUE;
#endif
#if CUTS
        if (attempt == 0u && far_opaque) flags |= RAY_FLAG_FORCE_OPAQUE;
#else
        if (attempt == 0u) flags |= RAY_FLAG_FORCE_OPAQUE;
#endif
        RayQuery<RAY_FLAG_NONE> q;
        q.TraceRayInline(accel, flags, SHADOW_MASK, ray);
        uint steps = 0u;
        while (q.Proceed())
        {
            if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
#if MESHES
            if (attempt != 0u && q.CandidateInstanceID() == inst && !q.CandidateTriangleFrontFace() &&
                q.CandidateTriangleRayT() < local)
                continue;
#endif
#if CUTS
            if (!far_opaque && (attempt == 0u || q.CandidateGeometryIndex() != 0u))
            {
                float rt = q.CandidateTriangleRayT();
                bool hit_cut = (cheap && near_cut && (rt > CUT_SHADOW_RAY_DIST || steps >= CUT_SHADOW_MAX_STEPS))
                    || cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                                   q.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, rt, frame.pixel);
                steps++;
                if (!hit_cut) continue;
            }
#endif
            q.CommitNonOpaqueTriangleHit();
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return ray.TMax;
#if MESHES
        // If a simplified or distant mesh started just inside the original BLAS,
        // retry with FORCE_NON_OPAQUE from the original origin so another caster still counts.
        if (attempt == 0u && local > 0.0 && q.CommittedInstanceID() == inst &&
            !q.CommittedTriangleFrontFace() && q.CommittedRayT() < local)
            continue;
#endif
        return q.CommittedRayT();
    }
    return ray.TMax;
}

#if MESHES
float lodBlocker(Hit hit, float3 from, float3 way, float far, float local, bool closest, bool near_cut = false)
{
    if (far <= 0.0) return far;
    RayDesc ray = {from, 0.0, way, far};
    if (sparams.has_flying != 0u)
    {
        ray.TMax = skyBlocker(flying, ray, hit.row, local, closest, near_cut);
        if (!closest && ray.TMax < far) return ray.TMax;
    }
    if (sparams.has_landed != 0u)
    {
        ray.TMax = skyBlocker(landed, ray, hit.row, local, closest, near_cut);
        if (!closest && ray.TMax < far) return ray.TMax;
    }
    for (uint i = 0u; i < sparams.planes; i++)
    {
        ray.TMax = planeHitDistance(planes[i], from, way, ray.TMax);
        if (!closest && ray.TMax < far) return ray.TMax;
    }
    return ray.TMax;
}

float lodShadowFrom(Hit hit, float3 from, float3 way, float far, float local, bool near_cut = false)
{
    if (far <= 0.0) return 1.0;
    return lodBlocker(hit, from, way, far, local, false, near_cut) < far ? 0.0 : 1.0;
}

float lodShadow(Hit hit, float3 way, float far, float local)
{
    return lodShadowFrom(hit, off_surface(hit, 0.0, way), way, far, local);
}

float lodClosestBlocker(Hit hit, float3 from, float3 way, float far, float local)
{
    return lodBlocker(hit, from, way, far, local, true);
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
