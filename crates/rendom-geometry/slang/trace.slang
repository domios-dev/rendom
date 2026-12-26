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

// First `b`, then `a`.
float4 turnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

static const Hit NO_HIT = { float3(0.0), -1.0, float3(0.0), 0, float3(0.0), NO_PIECE, float3(0.0), 0, float3(0.0), NO_PIECE, float4(0, 0, 0, 1) };

// The nearest of pieces and planes. `most`: how far a ray goes that looks for something nearer.
Hit nearestHit(uint at, Ray ray, inout Carving carving, out float most)
{
    // the sign tells that this ray comes from a dull surface
    seen_by = asuint(ray.travelled) >> 31 != 0 ? params.seen_dull : params.seen;
    ray.travelled = abs(ray.travelled);
#if SHAPES
    comes_from = NO_PIECE;
    comes_inside = false;
    if (params.goes_on != 0 && before[at].distance >= 0.0)
    {
        comes_from = before[at].row;
        comes_inside = dot(before[at].normal, ray.way) < 0.0;
    }
#endif
    Hit hit = NO_HIT;
    Found piece = nearestPieces(ray, false, carving);
    most = piece.t;
    uint plane = 0xffffffffu;
    for (uint i = 0; i < params.planes; i++)
    {
        float t;
        if (meetPlane(planes[i], ray, most, t)) { most = t; plane = i; }
    }
    float3 place = ray.from + ray.way * most;
    if (plane != 0xffffffffu)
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
        skins[at] = uint2(piece.triangle, shares.x | shares.y << 16);
#endif
#endif
        hit.row = piece.row;
        hit.turn = turnAfter(n.turn, r.anchor_turn);
    }
    if (plane != 0xffffffffu || piece.row != NO_PIECE)
    {
        hit.place = place;
        hit.distance = most;
        if (hit.row == NO_PIECE)
        {
            hit.seed = hit.object;
            hit.colour = float3(1.0);
        }
    }
    return hit;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 group = id.xy / 8, thread = id.xy % 8;
    uint asked = 0, refused = 0, carved = 0, carved_out = 0, marched = 0, ran_out = 0;
#if FIELD
    start_of_ray = 1;
    if (all(thread == 0)) { waiting_count = 0; waiting_taken = 0; }
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint own = 0; own < EACH; own++)
    {
        uint2 pixel = 8 * (ACROSS * group + uint2(own % ACROSS, own / ACROSS)) + thread;
        uint at = pixel.y * params.size.x + pixel.x;
        if (any(pixel >= params.size) || at >= params.rays) continue;
        Ray ray = rays[at];
        uint kind = kindOf(ray);
        Hit hit = NO_HIT;
        Carving carving = { false, false };
        if (kind == 1)
        {
            float most;
            hit = nearestHit(at, ray, carving, most);
#if FIELD
            marched += uint(waitForWalk(ray, most, own, thread));
#endif
        }
        hits[at] = hit;
        asked += uint(kind == 1);
        refused += uint(kind == 2);
        carved += uint(carving.any);
        carved_out += uint(carving.ran_out);
    }
#if FIELD
    GroupMemoryBarrierWithGroupSync();
    uint many = waiting_count, at = 0, corner = 0;
    FilmMoment moment = momentNow();
    uint does = 0;                       // 0: takes the next ray, 1: walks, 2: is at the hit, 3: at the corners beside it
    Ray ray = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    Walk w = walkFrom(0.0, 0.0);
    Hit hit = NO_HIT;
    float3 slope = float3(0.0);
    float e = 0.0;
    // the function of the film stands here once: the driver writes out every place where it stands
    [loop] while (true)
    {
        if (does == 0)
        {
            uint next;
            InterlockedAdd(waiting_taken, 1, next);
            if (next >= many) break;
            start_of_ray = 2;
            uint in_square = waiting[next];
            uint2 pixel = placeInPicture(group, in_square);
            at = pixel.y * params.size.x + pixel.x;
            ray = rays[at];
            ray.travelled = abs(ray.travelled);
            float t, end;
            meetsField(ray, ends[in_square], t, end);
            w = walkFrom(t, end);
            does = 1;
        }
        float3 place = does == 1 ? ray.from + ray.way * w.ask : does == 2 ? hit.place : hit.place + cornerWay(corner) * e;
        FieldPoint point = fieldAt(place, moment);
        if (does == 1)
        {
            if (!walk(w, ray, point.distance, false)) continue;
            ran_out += uint(w.ran_out);
            does = w.hit ? 2 : 0;
            if (w.hit) hit.place = ray.from + ray.way * w.t;
        }
        else if (does == 2)
        {
            hit.object = hit.seed = point.object;
            hit.pattern_point = point.pattern_point;
            hit.colour = float3(1.0);
            hit.distance = w.t;
            e = besideField(hit.place, ray.travelled + w.t);
            slope = float3(0.0);
            corner = 0;
            does = 3;
        }
        else
        {
            slope += cornerWay(corner) * point.distance;
            if (++corner < min(4, params.steps)) continue;
            float length2 = dot(slope, slope);
            hit.normal = length2 > 0.0 ? slope / sqrt(length2) : float3(0, 0, 1);
            hits[at] = hit;
            does = 0;
        }
    }
#endif
    count(COUNT_RAYS, asked);
    count(COUNT_MARCHED, marched);
    count(COUNT_RAN_OUT, ran_out);
    count(COUNT_REFUSED, refused);
    count(COUNT_CARVED, carved);
    count(COUNT_CARVED_OUT, carved_out);
}
