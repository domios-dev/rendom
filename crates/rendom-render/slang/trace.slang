// What each ray meets first. One answer for each ray.
#include "world.slang"

StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<Hit> hits;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= world.rays) return;
    Ray ray = rays[id.x];
    Hit hit = {};
    hit.distance = -1.0;
    hit.piece = hit.row = NO_PIECE;
    hit.colour = float3(1.0);
    if (ray.farthest <= 0.0) { hits[id.x] = hit; return; }

    uint row;
    float best = meetPiece(ray, ray.farthest, false, row);
    if (row != NO_PIECE)
    {
        PieceRest piece = rest[row];
        PieceNow state = now[row];
        hit.place = ray.from + ray.way * best;
        float3 own = rotateBack(state.turn, hit.place - pieceMiddle(piece, state)) / state.size;
        float3 far = abs(own);          // the side is the axis on which the place lies furthest out
        float3 side = far.x >= far.y && far.x >= far.z ? float3(sign(own.x), 0, 0)
                    : far.y >= far.z ? float3(0, sign(own.y), 0) : float3(0, 0, sign(own.z));
        hit.distance = best;
        hit.normal = rotate(state.turn, side);
        hit.object = piece.object;
        hit.pattern_point = patternPoint(piece, state, hit.place);
        hit.piece = piece.id;
        hit.pattern_offset = piece.pattern_offset;
        hit.seed = piece.seed;
        hit.colour = piece.colour;
        hit.row = row;
    }
    for (uint i = 0; i < world.spaces; i++)
    {
        Space plane = spaces[i];
        if (plane.kind != PLANE) continue;
        float t = meetPlane(ray, best, plane);
        if (t >= best) continue;
        best = t;
        hit = {};
        hit.place = ray.from + ray.way * t;
        hit.distance = t;
        hit.normal = rotate(plane.turn, float3(0, 0, 1));
        hit.object = hit.seed = plane.object;
        hit.pattern_point = rotateBack(plane.turn, hit.place - plane.middle);
        hit.piece = hit.row = NO_PIECE;
        hit.colour = float3(1.0);
    }
#if FIELD
    float t = meetField(ray, best);
    if (t < best)
    {
        hit = {};
        hit.place = ray.from + ray.way * t;
        FieldPoint point = film_distance(hit.place, world.moment);
        hit.distance = t;
        hit.normal = fieldNormal(hit.place);
        hit.object = hit.seed = point.object;
        hit.pattern_point = point.pattern_point;
        hit.piece = hit.row = NO_PIECE;
        hit.colour = float3(1.0);
    }
#endif
    hits[id.x] = hit;
}
