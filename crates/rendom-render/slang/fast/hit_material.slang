#if MIRROR_STAGE || (FAMILY != 0 && FAMILY != 7)
float4 fastTurnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

float3 fastPatternPoint(PieceRest r, PieceNow n, float3 place)
{
    float3 p = rotateBack(n.turn, place - pieceMiddle(r, n));
    float3 grown = n.size / max(r.full_size, float3(1e-8));
    return rotateBack(r.anchor_turn, p / max(grown, float3(1e-8)) - r.anchor_place);
}

void reconstructPattern(inout Hit h, PieceNow n)
{
    PieceRest r = restOf(h.row);
    h.piece = r.id;
    h.seed = r.seed;
    h.pattern_offset = r.pattern_offset;
#if COPY_BITS
    if (isInCopy(h.row))
    {
        CopyRest k = copy_rest[pieceRow(h.row)];
        PieceRest body = rest[storedRow(h.row)];
        float4 m_turn = turnOf(n.turn, body.rest_turn);
        h.turn = fastTurnAfter(m_turn, r.anchor_turn);
        float3 m_grown = n.size / max(rest[pieceRow(h.row)].full_size, float3(1e-8));
        float3 local_p = rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, h.place - n.place)) / max(m_grown, float3(1e-8)) - body.rest_place * k.scale);
        h.pattern_point = rotateBack(r.anchor_turn, local_p - r.anchor_place);
    }
    else
#endif
    {
        h.turn = fastTurnAfter(n.turn, r.anchor_turn);
        h.pattern_point = fastPatternPoint(r, n, h.place);
    }
}

#if PATTERNS
bool fastMeshPatternFromTri(uint row, uint3 tri, float2 shares, out float3 pattern)
{
    uint first = mesh_pattern_first[mesh_of[storedRow(row)] - 1];
    if (first == NO_PATTERNS) { pattern = float3(0.0); return false; }
    uint3 corners = tri + first;
    float3 share = float3(1.0 - shares.x - shares.y, shares);
    float3 a = mesh_patterns[corners.x];
    precise float3 value = a + share.y * (mesh_patterns[corners.y] - a)
                            + share.z * (mesh_patterns[corners.z] - a);
    pattern = value;
    return true;
}
#endif

#endif

#if MIRROR_STAGE || (FAMILY != 0 && FAMILY != 2 && FAMILY != 5 && FAMILY != 7)
#include "edges.slang"

struct Inside
{
    float3 normal;
    float3 point;
    float3 from_middle;
    float edge;
};
Inside own_of(Hit h)
{
    Inside o;
    o.from_middle = h.pattern_point;
    o.edge = 1e9;
    if (h.row != NO_PIECE)
    {
        PieceRest r = restOf(h.row);
        o.from_middle = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
        o.edge = piece_edge(h.row, o.from_middle, r.full_size);
    }
    o.normal = rotateBack(h.turn, h.normal);
    o.point = h.pattern_point + h.pattern_offset;
    return o;
}
#endif

Shown shown_of(Skin k, float3 tint, float metal)
{
    Shown s;
    s.surface.colour = metal > 0.0 ? k.mirror : saturate(k.colour * tint);
    s.surface.roughness = k.roughness;
    s.surface.normal = k.normal;
    s.surface.metal = metal;
    s.surface.glow = k.glow;
    s.surface.mirror = k.mirror.x;
    s.surface.chalk = k.chalk;
    s.is_lamp = 0;
    return s;
}


#if MIRROR_STAGE || FAMILY == 0
Shown hitPlain(Hit h, Plain p)
{
    Shown s;
    s.surface = { p.colour * h.colour, p.roughness, h.normal, p.metal, p.glow, p.mirror, p.chalk };
    s.is_lamp = p.rim_receiver >= 0.5 ? RIM_MARKED : 0u;
    return s;
}
#endif

#if MIRROR_STAGE || FAMILY == 1
Shown hitStone(Hit h, float pixel, Stone look)
{
    Inside o = own_of(h);
    if (h.row != NO_PIECE && shape_at(h.row).y != 0) o.edge = max(o.edge - look.bevel, 0.0);
    Skin k = stone(o.point, o.normal, rotateBack(h.turn, float3(0, 0, 1)), o.edge, pixel, h.seed, look);
    k.normal = rotate(h.turn, k.normal);
    return shown_of(k, h.colour, 0.0);
}
#endif

#if MIRROR_WATER_HIT || (!MIRROR_STAGE && FAMILY == 2)
Shown hitWater(Hit h, float pixel, Water look)
{
    Shown s = shown_of(water(h.place.xy, time_here(), pixel, h.seed, look), float3(1.0), 0.0);
    s.is_lamp = FAST_WATER | (look.ripple_height > 0.0 ? RUNS : 0) | (uint(255.0 * look.dark + 0.5) << DIM_AT);
    return s;
}
#endif

#if MIRROR_STAGE || FAMILY == 3
Shown hitPane(Hit h, float pixel, Pane look)
{
    Inside o = own_of(h);
    Skin k = pane(o.point, o.from_middle, o.normal, pixel, h.seed, look);
    k.normal = rotate(h.turn, k.normal);
    k.glow *= h.colour;
    return shown_of(k, h.colour, 0.0);
}
#endif

#if MIRROR_STAGE || FAMILY == 4
Shown hitMetal(Hit h, float pixel, Metal look)
{
    Inside o = own_of(h);
    Skin k = metal(o.point, o.normal, pixel, h.seed, look);
    k.normal = rotate(h.turn, k.normal);
    return shown_of(k, h.colour, 1.0);
}
#endif

#if MIRROR_STAGE || FAMILY == 6
Shown hitScreen(Hit h, float3 view, float flat_pixel, ScreenAt material)
{
    Shown s;
    float finer = clamp(1920.0 / float(max(frame.size.y, 1u)), 1.0, 4.0);
    float3 place = h.place, normal = h.normal, eye = view;
    if (h.row != NO_PIECE)
    {
        Inside o = own_of(h);
        PieceRest r = restOf(h.row);
#if COPY_BITS
        // the screen of a model lies in the model, whatever its copy does
        if (isInCopy(h.row))
        {
            float scale = copy_rest[pieceRow(h.row)].scale;
            r = rest[storedRow(h.row)];
            o.from_middle /= scale;
            finer /= scale;
        }
#endif
        place = r.rest_place + rotate(r.rest_turn, o.from_middle);
        normal = rotate(r.rest_turn, rotate(r.anchor_turn, o.normal));
        eye = rotate(r.rest_turn, rotate(r.anchor_turn, rotateBack(h.turn, view)));
    }
    s.surface = screen(material, place, normal, eye, flat_pixel * finer);
    s.surface.normal = h.normal;
    s.surface.glow *= h.colour;
    s.is_lamp = material.cast > 0.0 ? 1 : 0;
    if (material.clear > 0.0)
    {
        float pic_luma = brightness(s.surface.glow);
        float opacity = saturate(pic_luma / (0.35 + pic_luma));
        float transmit = material.clear * (1.0 - 0.85 * opacity);
        s.is_lamp |= CLEAR_SCREEN | (uint(round(saturate(transmit) * 255.0)) << DIM_AT);
    }
    return s;
}
#endif

#if MIRROR_STAGE || FAMILY == 0 || FAMILY == 1 || FAMILY == 4 || FAMILY == 7
void snow_over(inout Shown s, Hit h, float amount, float pixel)
{
    if (amount <= 0.0) return;
    Relief drift = bumps(h.place, 0.9, 0.55, 0.0, 5, pixel, 951);
    float line = lerp(1.25, 0.16, amount), up = h.normal.z + 0.30 * drift.height;
    float lies = smoothstep(line - 0.07, line + 0.07, up) * smoothstep(0.03, 0.16, h.normal.z);
    if (lies <= 0.0) return;
    Relief fine = bumps(h.place, 0.05, 0.6, 0.0, 4, pixel, 961);
    float3 n = h.normal;
    float3 slope = drift.slope * 0.04 + fine.slope * 0.0018;
    n = normalize(n + float3(0, 0, 0.35) - (slope - n * dot(n, slope)));
    s.surface.colour = lerp(s.surface.colour, float3(0.70, 0.78, 0.88) * (1.0 + 0.06 * fine.height), lies);
    s.surface.normal = normalize(lerp(s.surface.normal, n, lies));
    s.surface.roughness = lerp(s.surface.roughness, 0.92, lies);
    s.surface.metal *= 1.0 - lies;
    s.surface.mirror = lerp(s.surface.mirror, 0.02, lies);
    s.surface.chalk = lerp(s.surface.chalk, 0.8, lies);
    s.surface.glow *= 1.0 - lies;
}

#endif

#if REFLECTED_FILM_SURFACES || (!MIRROR_STAGE && FAMILY == 5)
Shown hitFilm(Surface surface)
{
    return { surface, 0u };
}
#endif

#if (MIRROR_STAGE && SKINS) || (!MIRROR_STAGE && FAMILY == 7)
void applyMeshLook(inout Surface surface, Mesh look)
{
    surface.colour = saturate(surface.colour * look.tint);
    surface.roughness = clamp(surface.roughness * look.roughness, 0.03, 1.0);
    surface.glow *= look.glow;
    surface.mirror = look.mirror;
    surface.chalk = look.chalk;
}

#if HAS_OVERPAINT && !STYLE_OVERPAINT
void applyMeshOverpaint(inout Surface surface, float4 paint)
{
    if (paint.a > 0.0)
        surface.colour = lerp(surface.colour, overpaint_srgb_to_linear(paint.rgb), paint.a);
}
#endif
#endif
