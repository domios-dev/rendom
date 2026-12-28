// One hit for each ray: the nearest of pieces, planes and field.
#include "world.slang"
RWStructuredBuffer<Hit> hits;
// SKINS 1: a look asks which triangle of a mesh was met, and where.
#ifndef SKINS
#define SKINS 0
#endif
#if SKINS
RWStructuredBuffer<uint2> skins;
#endif
#if SHAPES
StructuredBuffer<Hit> before;     // where the rays come from, if `goes_on` says so
#endif

#if WIRE_VIEW
RWStructuredBuffer<float> wire_coverage;
#if MESHES
import view_wire;

struct WireCamera
{
    float3 right;
    float pixel;
    float3 forward;
    float _unused;
    float3 up;
    float _unused2;
};
ConstantBuffer<WireCamera> wire_camera;

// Project the actual triangle around the current ray's pixel centre.
float3 wire_project(float3 relative, float2 slope)
{
    float d = dot(relative, wire_camera.forward);
    float x = dot(relative, wire_camera.right) - slope.x * d;
    float y = dot(relative, wire_camera.up) - slope.y * d;
    return float3(float2(x, y) / wire_camera.pixel, d);
}

float wire_at(Ray ray, Found piece)
{
    OwnRay own = ownRay(ray, piece.row, piece.at_rest);
    MeshRest m = meshOf(piece.row);
    uint3 corners = mesh_triangles[m.first_triangle + piece.triangle] + m.first_corner;
    float3 half_size = own.block.size * 0.5;
    float3 relative[3];
    PieceNow now = pieceAt(pieceRow(piece.row), piece.at_rest);
    [unroll]
    for (uint i = 0u; i < 3u; ++i)
    {
        float3 v = mesh_corners[corners[i]] * half_size - own.from;
#if COPY_BITS
        if (isInCopy(piece.row))
        {
            Copied c = copiedAt(piece.row, piece.at_rest);
            relative[i] = leanBy(c.rest.lean, rotate(c.now.turn, rotate(c.body.rest_turn, v) * c.grown));
        }
        else
#endif
        {
            relative[i] = rotate(now.turn, v);
        }
    }
    float z = max(1e-5, dot(ray.way, wire_camera.forward));
    float2 slope = float2(dot(ray.way, wire_camera.right), dot(ray.way, wire_camera.up)) / z;
    return wireCoverage(wire_project(relative[0], slope), wire_project(relative[1], slope),
                        wire_project(relative[2], slope), float2(0), 0.02);
}
#endif
#endif

// First `b`, then `a`.
float4 turnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint at = id.y * params.size.x + id.x;
    bool inside = all(id.xy < params.size) && at < params.rays;
    Ray ray = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    if (inside) ray = rays[at];
    // the sign tells that this ray comes from a dull surface
    if (asuint(ray.travelled) >> 31 != 0) seen_by = params.seen_dull;
    ray.travelled = abs(ray.travelled);
#if SHAPES
    if (inside && params.goes_on != 0 && before[at].distance >= 0.0)
    {
        comes_from = before[at].row;
        comes_inside = dot(before[at].normal, ray.way) < 0.0;
    }
#endif
    uint kind = kindOf(ray);
    Hit hit = { float3(0.0), -1.0, float3(0.0), 0, float3(0.0), NO_PIECE, float3(0.0), 0, float3(0.0), NO_PIECE, float4(0, 0, 0, 1) };
#if WIRE_VIEW
    float wire = 0.0;
#endif
    bool marched = false, ran_out = false;
    Carving carving = { false, false };
    if (kind == 1)
    {
        Found piece = nearestPieces(ray, false, carving);
        float most = piece.t;
        uint plane = 0xffffffffu;
        for (uint i = 0; i < params.planes; i++)
        {
            float t;
            if (meetPlane(planes[i], ray, most, t)) { most = t; plane = i; }
        }
        bool field = false;
#if FIELD
        // Tried and taken back: lanes that take the next ray when they are done (3 to 4 times slower on a quiet card), and one
        // place for the film's function in walk, hit and normal: that changed 41,212 pixels of one scene, and nobody knows why.
        // A `static` of the film also has to start anew for each ray then.
        Marched m = march(ray, most);
        marched = m.started;
        ran_out = m.ran_out;
        field = m.hit;
        FieldPoint point = {};
        if (field)
        {
            point = fieldAt(ray.from + ray.way * m.t, momentNow());
#if FIELD_MASK
            field = point.object != 0u;
#endif
        }
        if (field) most = m.t;
#endif
        float3 place = ray.from + ray.way * most;
        if (field)
        {
#if FIELD
            hit.normal = fieldNormal(place, ray.travelled + most);
            hit.object = point.object;
            hit.pattern_point = point.pattern_point;
            if (m.ran_out && point.distance > 0.0 && ray.travelled == 0.0 && counts[12] == 0u)
            {
                // One example per frame, from a camera ray whose fallback hit is outside.
                uint claimed;
                InterlockedCompareExchange(counts[12], 0u, 1u, claimed);
                if (claimed == 0u)
                {
                    counts[13] = point.object;
                    counts[14] = asuint(params.tick);
                    counts[15] = asuint(place.x);
                    counts[16] = asuint(place.y);
                    counts[17] = asuint(place.z);
                    counts[18] = asuint(point.distance);
                }
            }
#endif
        }
        else if (plane != 0xffffffffu)
        {
            PlaneRest p = planes[plane];
            hit.normal = rotate(p.turn, float3(0, 0, 1));
            hit.object = p.object;
            hit.pattern_point = rotateBack(p.turn, place - p.middle);
            hit.turn = p.turn;
        }
        else if (piece.row != NO_PIECE)
        {
#if COPY_BITS
            PieceRest r = restOf(piece.row);
            PieceNow n = pieceAt(pieceRow(piece.row), piece.at_rest);
            float3 shift = float3(0.0);
#if MESHES
            if (isMesh(piece.row))
            {
                meshFace(ownRay(ray, piece.row, piece.at_rest), piece.row, piece.triangle, piece.shares, piece.normal, shift);
                float3 way = shift;
                if (isInCopy(piece.row))
                {
                    Copied c = copiedAt(piece.row, piece.at_rest);
                    way = rotate(c.body.rest_turn, shift) * c.grown;
                }
                way = rotate(n.turn, way);
                place += isInCopy(piece.row) ? leanBy(copy_rest[pieceRow(piece.row)].lean, way) : way;
            }
#endif
            hit.normal = rotate(n.turn, piece.normal);
            hit.pattern_point = patternPoint(r, n, place);
            if (isInCopy(piece.row))
            {
                Copied c = copiedAt(piece.row, piece.at_rest);
                OwnRay own = ownRay(ray, piece.row, piece.at_rest);
                hit.normal = normalOf(c, piece.normal);
                hit.pattern_point = rotateBack(r.anchor_turn, own.from + own.way * most + shift - r.anchor_place);
                n.turn = turnOf(n.turn, c.body.rest_turn);
            }
#else
            PieceRest r = rest[piece.row];
            PieceNow n = pieceAt(piece.row, piece.at_rest);
#if MESHES
            if (isMesh(piece.row))
            {
                float3 shift;
                meshFace(ownRay(ray, piece.row, piece.at_rest), piece.row, piece.triangle, piece.shares, piece.normal, shift);
                place += rotate(n.turn, shift);
            }
#endif
            hit.normal = rotate(n.turn, piece.normal);
            hit.pattern_point = patternPoint(r, n, place);
#endif
#if MESHES
            if (isMesh(piece.row)) hit.normal = facingRay(hit.normal, ray.way);
#if PATTERNS
            if (isMesh(piece.row))
            {
                float3 baked_pattern;
                if (meshPattern(piece.row, piece.triangle, piece.shares, baked_pattern))
                    hit.pattern_point = baked_pattern;
            }
#endif
#endif
            hit.object = r.object;
            hit.piece = r.id;
            hit.pattern_offset = r.pattern_offset;
            hit.seed = r.seed;
            hit.colour = r.colour;
#if MESHES
            if (isMesh(piece.row)) hit.colour *= meshColour(piece.row, piece.triangle, piece.shares);
#if SKINS
            uint2 shares = uint2(saturate(piece.shares) * 65535.0 + 0.5);
            if (inside) skins[at] = uint2(piece.triangle, shares.x | shares.y << 16);
#endif
#endif
#if WIRE_VIEW && MESHES
            if (isMesh(piece.row)) wire = wire_at(ray, piece);
#endif
            hit.row = piece.row;
            hit.turn = turnAfter(n.turn, r.anchor_turn);
        }
        if (field || plane != 0xffffffffu || piece.row != NO_PIECE)
        {
            hit.place = place;
            hit.distance = most;
            if (hit.row == NO_PIECE)
            {
                hit.seed = hit.object;
                hit.colour = float3(1.0);
            }
        }
    }
    if (inside)
    {
        hits[at] = hit;
#if WIRE_VIEW
        wire_coverage[at] = wire;
#endif
    }
    count(COUNT_RAYS, kind == 1);
    count(COUNT_MARCHED, marched);
    count(COUNT_RAN_OUT, ran_out);
    count(COUNT_REFUSED, kind == 2);
    count(COUNT_CARVED, carving.any);
    count(COUNT_CARVED_OUT, carving.ran_out);
}
