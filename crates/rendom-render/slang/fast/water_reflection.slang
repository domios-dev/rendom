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
StructuredBuffer<FastHit> refl_view_hits;
StructuredBuffer<FastShown> refl_view_surfaces;
#if WATER_REFLECTION || TRACE_SURFACE_BOUNCE || CLEAR_SCREEN_TRACE
StructuredBuffer<Plain> refl_plain;
StructuredBuffer<Stone> refl_stone;
StructuredBuffer<Pane> refl_pane;
StructuredBuffer<Metal> refl_metal;
StructuredBuffer<Mesh> refl_mesh_look;
#endif
#if TRACE_SURFACE_BOUNCE
#include "bounce_tints.slang"
StructuredBuffer<uint4> bounce_tints;
#endif

static const uint MIRROR_MASK = 2u | (2u << 4u); // mirror bit of boxes and meshes

struct WaterReflectionHit
{
    float distance;
    uint object;
    uint fallback_object;
    uint seed;
    float3 colour;
    float3 normal;
};

void reflect_accel_hit(uint row, uint triangle, uint geom_idx, float ray_t, float2 uv, bool at_rest,
                       inout WaterReflectionHit hit)
{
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
    hit.distance = ray_t;
    hit.object = r.object;
#if COPY_BITS
    hit.fallback_object = isInCopy(row) ? rest[pieceRow(row)].object : 0u;
#else
    hit.fallback_object = 0u;
#endif
    hit.seed = r.seed;
    hit.colour = r.colour;
    float3 normal = float3(0.0);
#if MESHES
    if (isMesh(row))
    {
        MeshRest m = meshOf(row);
        if (geom_idx != 0u) triangle += m.solid;
        uint3 corners = refl_triangles[m.first_triangle + triangle];
        float3 a = refl_corners[m.first_corner + corners.x];
        float3 b = refl_corners[m.first_corner + corners.y];
        float3 c = refl_corners[m.first_corner + corners.z];
        normal = normalize(cross((b - a) * r.full_size, (c - a) * r.full_size));
        if (m.first_colour != 0xffffffffu)
        {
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

void reflect_accel(RaytracingAccelerationStructure accel, RayDesc ray, bool at_rest, uint mask,
                   uint receiver, float local, inout WaterReflectionHit hit)
{
    ray.TMax = hit.distance;
    uint skip_inst = receiver != NO_PIECE ? pieceRow(receiver) : NO_PIECE;
    if (local < 0.0 && skip_inst != NO_PIECE)
    {
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> skip_q;
        skip_q.TraceRayInline(accel, RAY_FLAG_FORCE_NON_OPAQUE, mask, ray);
        while (skip_q.Proceed())
        {
            if (skip_q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
            if (skip_q.CandidateInstanceID() == skip_inst) continue;
#if CUTS
            if (skip_q.CandidateGeometryIndex() != 0u &&
                !cutThereRay(skip_q.CandidateInstanceID(), skip_q.CandidatePrimitiveIndex(), skip_q.CandidateGeometryIndex(),
                             skip_q.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, skip_q.CandidateTriangleRayT(), frame.pixel))
                continue;
#endif
            skip_q.CommitNonOpaqueTriangleHit();
        }
        if (skip_q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
        reflect_accel_hit(skip_q.CommittedInstanceID(), skip_q.CommittedPrimitiveIndex(),
                          skip_q.CommittedGeometryIndex(), skip_q.CommittedRayT(),
                          skip_q.CommittedTriangleBarycentrics(), at_rest, hit);
        return;
    }
#if CUTS
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, mask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, q.CandidateTriangleRayT(), frame.pixel))
            q.CommitNonOpaqueTriangleHit();
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, mask, ray);
    q.Proceed();
#endif
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
#if MESHES
    uint inst = receiver != NO_PIECE ? pieceRow(receiver) : NO_PIECE;
    if (local > 0.0 && q.CommittedInstanceID() == inst && !q.CommittedTriangleFrontFace() &&
        q.CommittedRayT() < local)
    {
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> retry;
        retry.TraceRayInline(accel, RAY_FLAG_NONE, mask, ray);
        while (retry.Proceed())
        {
            if (retry.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
            if (retry.CandidateInstanceID() != inst || retry.CandidateTriangleFrontFace() ||
                retry.CandidateTriangleRayT() >= local)
            {
#if CUTS
                if (retry.CandidateGeometryIndex() != 0u &&
                    !cutThereRay(retry.CandidateInstanceID(), retry.CandidatePrimitiveIndex(), retry.CandidateGeometryIndex(),
                                 retry.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, retry.CandidateTriangleRayT(), frame.pixel))
                    continue;
#endif
                retry.CommitNonOpaqueTriangleHit();
            }
        }
        if (retry.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
        reflect_accel_hit(retry.CommittedInstanceID(), retry.CommittedPrimitiveIndex(),
                          retry.CommittedGeometryIndex(), retry.CommittedRayT(),
                          retry.CommittedTriangleBarycentrics(), at_rest, hit);
        return;
    }
#endif
    reflect_accel_hit(q.CommittedInstanceID(), q.CommittedPrimitiveIndex(),
                      q.CommittedGeometryIndex(), q.CommittedRayT(),
                      q.CommittedTriangleBarycentrics(), at_rest, hit);
}

WaterReflectionHit reflect_scene_filtered(RayDesc ray, uint mask, uint receiver, float local)
{
    WaterReflectionHit hit = {ray.TMax, 0u, 0u, 0u, float3(1.0), float3(0.0, 0.0, 1.0)};
    if (sparams.has_landed != 0u) reflect_accel(landed, ray, true, mask, receiver, local, hit);
    if (sparams.has_flying != 0u) reflect_accel(flying, ray, false, mask, receiver, local, hit);
    if (mask == MIRROR_MASK && sparams.has_unlit != 0u) reflect_accel(refl_unlit, ray, false, mask, receiver, local, hit);
    for (uint i = 0u; i < sparams.planes; i++)
    {
        PlaneRest plane = planes[i];
        if ((plane.seen & mask & 15u) == 0u) continue;
        float3 origin = rotateBack(plane.turn, ray.Origin - plane.middle);
        float3 way = rotateBack(plane.turn, ray.Direction);
        if (abs(way.z) < 1e-8) continue;
        float t = (0.5 * plane.size.z - origin.z) / way.z;
        if (t <= ray.TMin || t >= hit.distance || any(abs(origin.xy + way.xy * t) > 0.5 * plane.size.xy)) continue;
        hit = {t, plane.object, 0u, plane.object, float3(1.0), rotate(plane.turn, float3(0.0, 0.0, 1.0))};
    }
    return hit;
}

WaterReflectionHit reflect_scene(RayDesc ray, uint mask)
{
    return reflect_scene_filtered(ray, mask, NO_PIECE, 0.0);
}

// Custom surfaces have already run their own shader for the camera. When
// the reflected hit is also visible there, reuse its painted tint and emission.
bool reflected_film(float3 place, uint object, out float3 tint, out float3 emission)
{
    tint = float3(0.0);
    emission = float3(0.0);
    float3 forward = normalize(cross(frame.up, frame.right));
    float3 view = place - frame.eye;
    float depth = dot(view, forward);
    if (depth <= 1e-4) return false;
    float3 basis = view * (dot(frame.middle, forward) / depth) - frame.middle;
    float2 ndc = float2(dot(basis, frame.right) / dot(frame.right, frame.right),
                        dot(basis, frame.up) / dot(frame.up, frame.up));
    float2 at = (0.5 + 0.5 * float2(ndc.x, -ndc.y)) * float2(frame.size) - 0.5;
    if (any(at < -0.5) || any(at >= float2(frame.size) - 0.5)) return false;
    int2 base = int2(floor(at));
    float2 share = frac(at);
    float total = 0.0;
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 pixel = uint2(clamp(base + int2(dx, dy), int2(0), int2(frame.size) - 1));
            uint at = index_of(pixel);
            FastHit seen = refl_view_hits[at];
            if (seen.distance < 0.0 || seen.object != object) continue;
            // Do not read another face of the object well in front of this one.
            if (abs(dot(seen.place - place, forward)) > max(0.15, 0.04 * depth)) continue;
            Surface surface = fastUnpackShown(refl_view_surfaces[at]).surface;
            float w = (dx == 0 ? 1.0 - share.x : share.x) * (dy == 0 ? 1.0 - share.y : share.y);
            tint += w * surface.colour;
            emission += w * surface.glow;
            total += w;
        }
    if (total <= 0.0) return false;
    tint /= total;
    emission /= total;
    return true;
}

#if WATER_REFLECTION || CLEAR_SCREEN_TRACE
void reflected_material(WaterReflectionHit hit, float3 place, float footprint,
                        out float3 colour, out float3 glow, out float detail)
{
    colour = hit.colour;
    glow = float3(0.0);
    detail = 1.0;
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
                detail = saturate(p.flame_size / max(footprint, 1e-6));
            }
            else if (n.family == 1001u) colour *= refl_mesh_look[n.slot].tint;
            else if (n.family >= 5u)
            {
                float3 tint, emission;
                if (reflected_film(place, hit.object, tint, emission))
                {
                    colour = tint;
                    glow = emission;
                }
            }
            break;
        }
    }
}

float3 reflected_surface(LookStage st, WaterReflectionHit hit, float3 place, float3 direction, float footprint)
{
    float3 colour, glow;
    float detail;
    reflected_material(hit, place, footprint, colour, glow, detail);
    float3 n = dot(direction, hit.normal) > 0.0 ? -hit.normal : hit.normal;
    float3 light = sky_light(st.sky, n) + st.sky.fill + moon_glow(st.moon, n);
    light += far_light(st.key, place) * saturate(dot(n, way_of(st.key))) / PI;
    bool screen_only_rim = st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5;
    float facing_rim = screen_only_rim ? 0.0 : saturate(dot(n, way_of(st.rim)));
    float3 rim = screen_only_rim ? float3(0.0) : far_light(st.rim, place);
    light += rim * facing_rim / PI;
    float side = 1.0 - saturate(dot(n, -direction));
    float drawn = st.rim.draw * smoothstep(1.0 - st.rim.draw_wide, 1.0, side) * saturate(3.0 * facing_rim);
    // A one-ray reflection cannot integrate the stylized edge light over a
    // pixel. Fade it over the reflected footprint to avoid isolated sparks.
    float narrow_rim = drawn / (1.0 + footprint / max(st.rim.edge_wide, 0.04));
    return colour * light + glow * detail + (0.25 + colour) * rim * narrow_rim;
}

float3 water_reflection(LookStage st, Ray camera, Hit water_hit, Skin water_skin)
{
    float3 way = reflect(camera.way, water_skin.normal);
    if (dot(water_hit.normal, way) <= 0.0) return float3(0.0);
    float3 from = off_surface(water_hit, 0.0, way);
    RayDesc ray = {from, 0.0, way, FARTHEST};
    WaterReflectionHit hit = reflect_scene(ray, MIRROR_MASK);
    float sky_share = smoothstep(0.06, 0.43, water_skin.roughness);
    float3 sky = sky_light(st.sky, way) + moon_glow(st.moon, way) + (1.0 - sky_share) * moon_disc(st.moon, way);
    float footprint = frame.pixel * (water_hit.distance + hit.distance)
        + water_skin.roughness * water_skin.roughness * hit.distance;
    float3 light = hit.object == 0u ? sky : lerp(reflected_surface(st, hit, from + hit.distance * way, way, footprint), sky, sky_share);
    if (sparams.foggy != 0u)
    {
        float span = min(hit.distance, st.fog.far);
        float depth = fog_even(st.fog, from.z, way.z, span);
        float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
        float3 air = fog_shows(st, from + 0.5 * span * way, way, body);
        light = lerp(air, light, exp(-depth));
    }
    float fresnel = pow(1.0 - saturate(dot(-camera.way, water_skin.normal)), 5.0);
    float3 sample = light * lerp(water_skin.mirror, float3(1.0), fresnel);
    return sample * min(1.0, st.sampling.dots / max(max(sample.r, max(sample.g, sample.b)), 1e-6));
}
#endif

#if TRACE_SURFACE_BOUNCE
WaterReflectionHit reflect_scene_bounce(RayDesc ray, uint mask, uint receiver, float local)
{
    return reflect_scene_filtered(ray, mask, receiver, local);
}

float3 bounceSky(LookStage st, float3 direction)
{
    return sky_light(st.sky, direction) + moon_glow(st.moon, direction)
        + st.sky.fill * lerp(1.0, 0.5 + 0.5 * direction.z, st.sky.fill_up);
}

float3 bounceReturn(LookStage st, Hit h, float3 from, float3 way, WaterReflectionHit hit, uint sky_slot)
{
    uint object = bounceObject(refl_named, hit.object);
    uint4 sampled = object < frame.objects ? bounce_tints[2u * object] : uint4(0u);
    if (sampled.w == 0u && hit.fallback_object != 0u)
    {
        uint fb = bounceObject(refl_named, hit.fallback_object);
        if (fb < frame.objects)
        {
            object = fb;
            sampled = bounce_tints[2u * object];
        }
    }
    float3 returned = float3(0.0);
    if (object < frame.objects)
    {
        float3 place = from + way * hit.distance;
        float3 colour = float3(0.0);
        float3 glow = float3(0.0);
        bool have_colour = false;
        if (reflected_film(place, hit.object, colour, glow))
        {
            have_colour = true;
        }
        else if (sampled.w != 0u)
        {
            float scale = rcp(BOUNCE_TINT_SCALE * float(sampled.w));
            colour = float3(sampled.xyz) * scale;
            glow = float3(bounce_tints[2u * object + 1u].xyz) * scale;
            have_colour = true;
        }
        else
        {
            // Fall back to the look's base albedo for off-screen surfaces (e.g. a wall behind the camera).
            Named n = refl_named[object];
            if (n.family == PLAIN)
            {
                Plain p = refl_plain[n.slot];
                colour = hit.colour * p.colour * (1.0 - p.metal);
                glow = p.glow;
                have_colour = true;
            }
            else if (n.family == STONE)
            {
                Stone stone = refl_stone[n.slot];
                colour = hit.colour * 0.5 * (stone.colour_dark + stone.colour_light);
                have_colour = true;
            }
            else if (n.family == 1001u)
            {
                colour = hit.colour * refl_mesh_look[n.slot].tint;
                have_colour = true;
            }
        }
        if (have_colour)
        {
            // The carried emitter already supplies this glow through direct
            // lighting. Keep the fixture's reflected tint and its visible glow.
            if (any(sparams.shadow_carriers == hit.object)) glow = float3(0.0);
            float3 normal = dot(hit.normal, way) > 0.0 ? -hit.normal : hit.normal;
            float3 light = float3(0.0);
            float3 place_abs = abs(place);
            float gap = max(0.001 + 2e-6 * max(place_abs.x, max(place_abs.y, place_abs.z)),
                            0.1 * frame.pixel * (h.distance + hit.distance));
            float3 origin = place + gap * normal;
            bool lit_albedo = any(colour > 1e-5);
            // Check sky visibility at the first bounce hit so closed rooms stay dark under a
            // bright outdoor sky while open surfaces keep accurate second-bounce sky fill.
            float3 sky_energy = st.sky.low + st.sky.high + st.sky.fill + st.moon.colour;
            if (lit_albedo && any(sky_energy > 1e-5))
            {
                uint s_ring = sky_slot & 7u;
                uint s_az = (sky_slot * 23u + 7u) & 63u;
                float r2 = (float(s_ring) + 0.5) * (1.0 / 8.0);
                float phi = TURN * (float(s_az) + 0.5) * (1.0 / 64.0);
                float r = sqrt(r2);
                float bk = rcp(max(1.0 + normal.z, 1e-5));
                float3 bt = float3(1.0 - normal.x * normal.x * bk, -normal.x * normal.y * bk, -normal.x);
                float3 bb = float3(-normal.x * normal.y * bk, 1.0 - normal.y * normal.y * bk, -normal.y);
                if (normal.z < -0.99999) frame_of(normal, bt, bb);
                float3 sky_way = (r * cos(phi)) * bt + (r * sin(phi)) * bb + sqrt(1.0 - r2) * normal;
                if (traceShadow(origin, sky_way, 30.0) > 0.5)
                {
                    light += bounceSky(st, sky_way);
                }
            }
            if (lit_albedo && st.key.strength > 0.0)
            {
                float3 key_way = way_of(st.key);
                float nl = dot(normal, key_way);
                if (nl > 0.0 && pool_of(st.key, place) > 0.0)
                {
                    float lit = traceShadow(origin, key_way, FARTHEST);
                    float angle = lerp(nl, 0.8 * smoothstep(0.08, 0.42, nl), st.key.shape);
                    light += far_light(st.key, place) * (lit * angle);
                }
            }
            if (lit_albedo && frame.spots > 0u)
            {
                uint max_spots = min(frame.spots, 4u);
                for (uint i = 0u; i < max_spots; i++)
                {
                    Spot sp = spots[i];
                    if (sp.strength <= 0.0) continue;
                    float3 col = spot_light(sp, place);
                    if (!any(col > 1e-5)) continue;
                    float3 to = sp.place - origin;
                    float d = length(to);
                    if (d < 1e-3) continue;
                    float3 lway = to / d;
                    float nl = dot(normal, lway);
                    if (nl <= 0.0) continue;
                    float lit = traceShadow(origin, lway, max(d - sp.size, 1e-3));
                    light += col * (lit * nl);
                }
            }
            if (lit_albedo && frame.lamps > 0u)
            {
                uint max_lamps = min(frame.lamps, 32u);
                if (max_lamps <= 4u)
                {
                    for (uint i = 0u; i < max_lamps; i++)
                    {
                        Lamp l = lamps[i];
                        if (!any(l.power > 1e-5)) continue;
                        float3 to = l.place - origin;
                        float d2 = dot(to, to);
                        float d = sqrt(max(d2, 1e-6));
                        float3 lway = to / d;
                        float nl = dot(normal, lway);
                        if (nl <= 0.0) continue;
                        float3 col = l.power / (PI * max(d2, l.radius * l.radius + 1e-4));
                        if (any(l.across != 0.0))
                        {
                            float3 pn = normalize(cross(l.across, l.along));
                            col *= abs(dot(pn, lway));
                        }
                        if (brightness(col) * nl < 1e-4) continue;
                        float lit = traceShadow(origin, lway, max(d - l.radius, 1e-3));
                        light += col * (lit * nl);
                    }
                }
                else
                {
                    uint best = NONE;
                    float best_score = 0.0;
                    for (uint i = 0u; i < max_lamps; i++)
                    {
                        Lamp l = lamps[i];
                        if (!any(l.power > 1e-5)) continue;
                        float3 to = l.place - origin;
                        float d2 = dot(to, to);
                        float d = sqrt(max(d2, 1e-6));
                        float nl = dot(normal, to / d);
                        if (nl <= 0.0) continue;
                        float sc = brightness(l.power) * nl / max(d2, l.radius * l.radius + 1e-4);
                        if (sc > best_score) { best_score = sc; best = i; }
                    }
                    if (best != NONE)
                    {
                        Lamp l = lamps[best];
                        float3 to = l.place - origin;
                        float d2 = dot(to, to);
                        float d = sqrt(max(d2, 1e-6));
                        float3 lway = to / d;
                        float nl = dot(normal, lway);
                        float3 col = l.power / (PI * max(d2, l.radius * l.radius + 1e-4));
                        if (any(l.across != 0.0))
                        {
                            float3 pn = normalize(cross(l.across, l.along));
                            col *= abs(dot(pn, lway));
                        }
                        float lit = traceShadow(origin, lway, max(d - l.radius, 1e-3));
                        light += col * (lit * nl);
                    }
                }
            }
            returned = colour * light + glow;
        }
    }
    if (sparams.foggy != 0u)
    {
        float depth = fog_even(st.fog, from.z, way.z, min(hit.distance, st.fog.far));
        returned = lerp(st.fog.colour, returned, exp(-depth));
    }
    return returned;
}
#endif
