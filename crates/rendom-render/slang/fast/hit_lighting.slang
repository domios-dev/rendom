float lampShadow(float3 from, float3 to, float3 way, float distance, Lamp lamp)
{
    bool soft = lamp.thick > 0.0 && !any(lamp.across != 0.0);
    // Fixed samples on a carried ball give a stable penumbra as it swings.
    // Test only up to the near surface, where the light begins.
    uint taps = soft ? 13u : 1u;
    float visibility = 0.0;
    for (uint i = 0u; i < taps; ++i)
    {
        float3 ray = way;
        float end = distance - lamp.radius;
        if (i > 0u)
        {
            uint k = i - 1u;
            uint axis = k / 4u;
            // Vertices of an icosahedron inscribed in the emitter.
            float3 offset = float3(0.0);
            offset[(axis + 1u) % 3u] = ((k & 1u) == 0u ? -0.4732 : 0.4732) * lamp.thick;
            offset[(axis + 2u) % 3u] = ((k & 2u) == 0u ? -0.7656 : 0.7656) * lamp.thick;
            float3 sample = to + offset;
            ray = dot(sample, sample) > 1e-8 ? normalize(sample) : way;
            float along = dot(to, ray);
            float3 across = cross(to, ray);
            float across2 = dot(across, across);
            end = along - sqrt(max(lamp.radius * lamp.radius - across2, 0.0));
        }
        visibility += traceShadow(from, ray, max(end, 1e-3));
    }
    return soft ? (visibility / 13.0) : visibility;
}

float3 leavesLight(Hit h, Shown s, Skin k, float3 view, float lit, float3 way, uint index, float3 colour)
{
#if FILM_LIGHT
    Light l = { way, index, colour };
    return film_light(h, s.surface, view, lit, l, moment_here());
#else
    return lit > 0.0 ? surface_light(k, way, view) * colour : float3(0.0);
#endif
}

float mirrorShows(Far l, float roughness)
{
    return lerp(l.glint * l.glint * l.glint * l.glint, 1.0, smoothstep(0.25, 0.45, roughness));
}

// Final deepens only partially shadowed air when the authored strength exceeds one.

float fromHere(float roughness) { return smoothstep(0.25, 0.45, roughness); }

float3 drawnLight(Far l, Skin k, float3 view, float3 way, float3 col_in, inout float3 colour)
{
    float nl = saturate(dot(k.normal, way));
    if (l.shape > 0.0) colour *= lerp(1.0, 0.8 * smoothstep(0.08, 0.42, nl) / max(nl, 0.02), l.shape);
    if (l.draw <= 0.0) return float3(0.0);
    float side = 1.0 - saturate(dot(k.normal, view));
    return col_in * (fromHere(k.roughness) * l.draw * smoothstep(1.0 - l.draw_wide, 1.0, side) * saturate(3.0 * nl)) * (0.25 + k.colour);
}

float3 edgeLight(Far l, Hit h, Skin k, float3 view, float pixel)
{
    if (l.edges <= 0.0 || l.strength <= 0.0 || h.row == NO_PIECE) return float3(0.0);
    // Final's shape table gives smooth meshes and letters two disjoint faces.
    // They have no block edge to paint across the surface.
    if (shape_at(h.row).y == 2u) return float3(0.0);
    PieceRest r = restOf(h.row);
#if !MIRROR_STAGE
    PieceNow pn = now[pieceRow(h.row)];
    h.pattern_offset = r.pattern_offset;
    {
        float4 t_a = pn.turn;
#if COPY_BITS
        if (isInCopy(h.row))
        {
            CopyRest ck = copy_rest[pieceRow(h.row)];
            PieceRest body = rest[storedRow(h.row)];
            t_a = turnOf(pn.turn, body.rest_turn);
            float3 m_grown = pn.size / max(rest[pieceRow(h.row)].full_size, float3(1e-8));
            float3 lp = rotateBack(body.rest_turn, rotateBack(pn.turn, leanBy(-ck.lean, h.place - pn.place)) / max(m_grown, float3(1e-8)) - body.rest_place * ck.scale);
            h.pattern_point = rotateBack(r.anchor_turn, lp - r.anchor_place);
        }
        else
#endif
        {
            float3 lp = rotateBack(pn.turn, h.place - pieceMiddle(r, pn)) / max(pn.size / max(r.full_size, float3(1e-8)), float3(1e-8));
            h.pattern_point = rotateBack(r.anchor_turn, lp - r.anchor_place);
        }
        h.turn = float4(t_a.w * r.anchor_turn.xyz + r.anchor_turn.w * t_a.xyz + cross(t_a.xyz, r.anchor_turn.xyz),
                        t_a.w * r.anchor_turn.w - dot(t_a.xyz, r.anchor_turn.xyz));
    }
#endif
    float3 p = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
    float3 half_size = 0.5 * r.full_size;
    float3 q = half_size - abs(p);
    uint face = q.x <= q.y && q.x <= q.z ? 0u : q.y <= q.z ? 1u : 2u;
    uint a = (face + 1u) % 3u, b = (face + 2u) % 3u;
    float wide = max(l.edge_wide, 1.2 * pixel), thin = l.edge_wide / wide;
    float worn = 0.55 + 0.9 * smooth_noise((h.pattern_point + h.pattern_offset) / 0.22, 941).height;
    float sum = 0.0;
    [unroll]
    for (uint i = 0; i < 2; i++)
    {
        uint side = i == 0 ? a : b;
        float far = max(q[side], 0.0);
        float3 beyond = float3(0.0);
        beyond[side] = p[side] < 0.0 ? -1.0 : 1.0;
        float line = 1.0 - smoothstep(0.35 * wide, wide, far);
        if (line <= 0.0) continue;
        beyond = rotate(h.turn, rotateBack(r.anchor_turn, beyond));
        sum = max(sum, line * smoothstep(-0.15, 0.75, dot(beyond, way_of(l))));
    }
    float to_light = dot(h.normal, way_of(l));
    float around = lerp(0.12, 1.0, smoothstep(-1.0, 0.1, to_light));
    sum *= (1.0 - smoothstep(0.1, 0.5, to_light)) * smoothstep(0.03, 0.22, dot(h.normal, view));
    return far_light(l, h.place) * (l.edges * thin * sum * around * around * saturate(worn) * fromHere(k.roughness)) * (0.25 + k.colour);
}


float3 shadeContact(Skin k, float3 irradiance)
{
    return k.colour * irradiance;
}
