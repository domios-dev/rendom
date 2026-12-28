// A single reflected path, shared across the acceleration structures. Shading at
// its nearest hit is local: there are no recursive or reflected shadow rays.
#include "rest.slang"
#if MESHES
#include "mesh.slang"
StructuredBuffer<uint3> refl_triangles;
StructuredBuffer<float3> refl_corners;
StructuredBuffer<uint> refl_colours;
#endif
RaytracingAccelerationStructure refl_unlit;
StructuredBuffer<PieceNow> refl_now;
StructuredBuffer<Named> refl_named;
StructuredBuffer<Plain> refl_plain;
StructuredBuffer<Stone> refl_stone;
StructuredBuffer<Pane> refl_pane;
StructuredBuffer<Metal> refl_metal;
StructuredBuffer<Mesh> refl_mesh_look;

static const uint MIRROR_MASK = 2u | (2u << 4u); // mirror bit of boxes and meshes

struct WaterReflectionHit
{
    float distance;
    uint object;
    uint seed;
    float3 colour;
    float3 normal;
};

void reflect_accel(RaytracingAccelerationStructure accel, RayDesc ray, bool at_rest,
                   inout WaterReflectionHit hit)
{
    ray.TMax = hit.distance;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, MIRROR_MASK, ray);
    q.Proceed();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
    uint row = q.CommittedInstanceID();
    uint triangle = q.CommittedPrimitiveIndex();
#if COPY_BITS
    if (copy_rest[row].first != NO_COPY)
    {
        uint body = triangle / 12u;
#if MESHES
        if (mesh_of[copy_rest[row].first] != 0u) body = 0u;
#endif
        row = rowInCopy(row, body);
    }
#endif
    PieceRest r = restOf(row);
    float4 turn = r.rest_turn;
    if (!at_rest)
    {
        turn = refl_now[pieceRow(row)].turn;
#if COPY_BITS
        if (isInCopy(row)) turn = turnOf(turn, rest[storedRow(row)].rest_turn);
#endif
    }
    hit.distance = q.CommittedRayT();
    hit.object = r.object;
    hit.seed = r.seed;
    hit.colour = r.colour;
    float3 normal = float3(0.0);
#if MESHES
    if (isMesh(row))
    {
        MeshRest m = meshOf(row);
        if (q.CommittedGeometryIndex() != 0u) triangle += m.solid;
        uint3 corners = refl_triangles[m.first_triangle + triangle];
        float3 a = refl_corners[m.first_corner + corners.x];
        float3 b = refl_corners[m.first_corner + corners.y];
        float3 c = refl_corners[m.first_corner + corners.z];
        normal = normalize(cross((b - a) * r.full_size, (c - a) * r.full_size));
        if (m.first_colour != 0xffffffffu)
        {
            float2 uv = q.CommittedTriangleBarycentrics();
            float3 shares = float3(1.0 - uv.x - uv.y, uv);
            float3 tint = float3(0.0);
            [unroll]
            for (uint i = 0u; i < 3u; i++)
            {
                uint packed = refl_colours[m.first_colour + corners[i]];
                float3 root = float3(uint3(packed, packed >> 10u, packed >> 20u) & 1023u) / 1023.0;
                tint += shares[i] * root * root;
            }
            hit.colour *= tint;
        }
    }
    else
#endif
    {
        uint side = (triangle % 12u) / 2u;
        normal[side / 2u] = (side & 1u) != 0u ? 1.0 : -1.0;
    }
    hit.normal = rotate(turn, normal);
}

WaterReflectionHit reflect_scene(RayDesc ray)
{
    WaterReflectionHit hit = {ray.TMax, 0u, 0u, float3(1.0), float3(0.0, 0.0, 1.0)};
    if (sparams.has_landed != 0u) reflect_accel(landed, ray, true, hit);
    if (sparams.has_flying != 0u) reflect_accel(flying, ray, false, hit);
    if (sparams.has_unlit != 0u) reflect_accel(refl_unlit, ray, false, hit);
    for (uint i = 0u; i < sparams.planes; i++)
    {
        PlaneRest plane = planes[i];
        if ((plane.seen & 2u) == 0u) continue;
        float3 origin = rotateBack(plane.turn, ray.Origin - plane.middle);
        float3 way = rotateBack(plane.turn, ray.Direction);
        if (abs(way.z) < 1e-8) continue;
        float t = (0.5 * plane.size.z - origin.z) / way.z;
        if (t <= ray.TMin || t >= hit.distance || any(abs(origin.xy + way.xy * t) > 0.5 * plane.size.xy)) continue;
        hit = {t, plane.object, plane.object, float3(1.0), rotate(plane.turn, float3(0.0, 0.0, 1.0))};
    }
    return hit;
}

float3 reflected_surface(LookStage st, WaterReflectionHit hit, float3 place, float3 direction)
{
    float3 colour = hit.colour;
    float3 glow = float3(0.0);
    uint low = 0u, high = frame.objects;
    while (low < high)
    {
        uint middle = (low + high) / 2u;
        Named n = refl_named[middle];
        if (hit.object < n.object) high = middle;
        else if (hit.object > n.object) low = middle + 1u;
        else
        {
            if (n.family == PLAIN)
            {
                Plain p = refl_plain[n.slot];
                colour *= p.colour;
                glow = p.glow;
            }
            else if (n.family == STONE)
            {
                Stone stone = refl_stone[n.slot];
                colour *= 0.5 * (stone.colour_dark + stone.colour_light);
            }
            else if (n.family == METAL) colour *= refl_metal[n.slot].colour;
            else if (n.family == PANE)
            {
                Pane p = refl_pane[n.slot];
                colour *= 0.01;
                glow = hit.colour * glowing(p.warmth) * pane_light(hit.seed, p);
            }
            else if (n.family == 7u) colour *= refl_mesh_look[n.slot].tint;
            break;
        }
    }
    float3 n = dot(direction, hit.normal) > 0.0 ? -hit.normal : hit.normal;
    float3 light = sky_light(st.sky, n) + st.sky.fill + moon_glow(st.moon, n);
    light += far_light(st.key, place) * saturate(dot(n, way_of(st.key))) / PI;
    float facing_rim = saturate(dot(n, way_of(st.rim)));
    float3 rim = far_light(st.rim, place);
    light += rim * facing_rim / PI;
    float side = 1.0 - saturate(dot(n, -direction));
    float drawn = st.rim.draw * smoothstep(1.0 - st.rim.draw_wide, 1.0, side) * saturate(3.0 * facing_rim);
    return colour * light + glow + (0.25 + colour) * rim * drawn;
}

float3 water_reflection(LookStage st, Ray camera, Hit water_hit, Skin water_skin)
{
    float3 way = reflect(camera.way, water_skin.normal);
    if (dot(water_hit.normal, way) <= 0.0) return float3(0.0);
    float3 from = off_surface(water_hit, 0.0, way);
    RayDesc ray = {from, 0.0, way, FARTHEST};
    WaterReflectionHit hit = reflect_scene(ray);
    float sky_share = smoothstep(0.06, 0.43, water_skin.roughness);
    float3 sky = sky_light(st.sky, way) + moon_glow(st.moon, way) + (1.0 - sky_share) * moon_disc(st.moon, way);
    float3 light = hit.object == 0u ? sky : lerp(reflected_surface(st, hit, from + hit.distance * way, way), sky, sky_share);
    if (sparams.foggy != 0u)
    {
        float span = min(hit.distance, st.fog.far);
        float depth = fog_even(st.fog, from.z, way.z, span);
        float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
        float3 air = fog_shows(st, from + 0.5 * span * way, way, body);
        light = lerp(air, light, exp(-depth));
    }
    float fresnel = pow(1.0 - saturate(dot(-camera.way, water_skin.normal)), 5.0);
    return light * lerp(water_skin.mirror, float3(1.0), fresnel);
}
