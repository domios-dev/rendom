// What a ray meets: pieces in two ray structures, planes, and the distance field of the film.
// Included by trace.slang and shadow.slang, which differ only in what they write.
import cut;
import hit;
import piece;
import film;
#if FIELD
import film_field;
#endif

struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint unused;
};

struct WorldParams
{
    uint2 size;          // rays in a row, rows
    int tick;
    uint frame;
    float3 field_low;    // the box the field lies in
    uint steps;          // most steps of a march
    float3 field_high;
    uint planes;
    uint has_flying;
    uint has_landed;
    uint rays;
    uint unused;
};
[[vk::push_constant]] ConstantBuffer<WorldParams> params;

RaytracingAccelerationStructure flying;
RaytracingAccelerationStructure landed;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
StructuredBuffer<Cut> cuts;
StructuredBuffer<PlaneRest> planes;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<uint> counts;     // two words for each number, the low one first

static const uint COUNT_RAYS = 0, COUNT_MARCHED = 1, COUNT_RAN_OUT = 2, COUNT_REFUSED = 3;

void count(uint which, bool yes)
{
    uint more = WaveActiveCountBits(yes);
    if (more == 0 || !WaveIsFirstLane()) return;
    uint before;
    InterlockedAdd(counts[2 * which], more, before);
    if (before + more < before) InterlockedAdd(counts[2 * which + 1], 1);
}

// 0: no ray. 1: a good one. 2: numbers no ray can have; the hardware must never see them.
uint kindOf(Ray ray)
{
    if (ray.farthest == 0.0) return 0;
    float length2 = dot(ray.way, ray.way);
    bool good = ray.farthest > 0.0 && length2 > 0.99 && length2 < 1.01 && all(abs(ray.from) < 1e7);
    return good ? 1 : 2;
}

// ------------------------------------------------------------------------------ pieces

struct Found
{
    float t;             // below 0: nothing
    uint row;
    bool at_rest;
    float3 normal;       // in the piece's own space
};

PieceNow pieceAt(uint row, bool at_rest)
{
    if (!at_rest) return now[row];
    PieceRest r = rest[row];
    PieceNow n = { r.rest_place, row, r.rest_turn, r.full_size, 1 };
    return n;
}

struct OwnRay
{
    Block block;
    float3 from;
    float3 way;
};

OwnRay ownRay(Ray ray, uint row, uint cut, bool at_rest)
{
    PieceRest r = rest[row];
    PieceNow n = pieceAt(row, at_rest);
    OwnRay own;
    own.block.middle = r.anchor_place * (1.0 - n.size / r.full_size);
    own.block.half_size = 0.5 * n.size;
    own.block.full_half = 0.5 * r.full_size;
    own.block.seed = r.seed;
    own.block.cut = cuts[cut];
    own.from = rotateBack(n.turn, ray.from - n.place);
    own.way = rotateBack(n.turn, ray.way);
    return own;
}

// The nearest piece of one structure before `best.t`. The box of a piece holds its true shape,
// so where a box is met far from its edges that is the answer. Only near an edge, and for a
// start inside a box, the shape itself is asked, for each box on the way.
void nearestPiece(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray, bool any, inout Found best)
{
    RayDesc desc = { ray.from, 0.0, ray.way, best.t };
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(pieces, any ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 255, desc);
        q.Proceed();
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
        uint row = q.CommittedInstanceID();
        OwnRay own = ownRay(ray, row, q.CommittedInstanceContributionToHitGroupIndex(), at_rest);
        // the unit box has two triangles for each side: -x +x -y +y -z +z
        uint side = q.CommittedPrimitiveIndex() / 2, axis = side / 2;
        float3 normal = float3(0.0);
        normal[axis] = (side & 1) != 0 ? 1.0 : -1.0;
        float3 from = own.from - own.block.middle;
        float t = (normal[axis] * own.block.half_size[axis] - from[axis]) / own.way[axis];
        float reach = cutReach(own.block);
        float3 room = own.block.half_size - abs(from + own.way * t);
        room[axis] = 1e30;
        bool untouched = dot(normal, own.way) < 0.0 && min(room.x, min(room.y, room.z)) > reach;
        if (reach == 0.0 || untouched)
        {
            best.t = max(t, 0.0);
            best.row = row;
            best.at_rest = at_rest;
            best.normal = normal;
            return;
        }
    }
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, 255, desc);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        uint row = q.CandidateInstanceID();
        OwnRay own = ownRay(ray, row, q.CandidateInstanceContributionToHitGroupIndex(), at_rest);
        float t;
        float3 normal;
        if (!meetBlock(own.block, own.from, own.way, t, normal) || t >= best.t) continue;
        best.t = t;
        best.row = row;
        best.at_rest = at_rest;
        best.normal = normal;
        if (any) { q.Abort(); break; }
        // The hardware stops at the box. Where the stone begins behind it, another one may
        // still come first, so the search goes on.
        if (t <= q.CandidateTriangleRayT() + 1e-4) q.CommitNonOpaqueTriangleHit();
    }
}

Found nearestPieces(Ray ray, bool any)
{
    Found best = { ray.farthest, NO_PIECE, false, float3(0.0) };
    if (params.has_flying != 0) nearestPiece(flying, false, ray, any, best);
    if (params.has_landed != 0 && !(any && best.row != NO_PIECE)) nearestPiece(landed, true, ray, any, best);
    return best;
}

// ------------------------------------------------------------------------------ planes

// The top of the plane's box, seen from both sides.
bool meetPlane(PlaneRest plane, Ray ray, float most, out float t)
{
    float3 from = rotateBack(plane.turn, ray.from - plane.middle), way = rotateBack(plane.turn, ray.way);
    t = (0.5 * plane.size.z - from.z) / way.z;
    float2 place = from.xy + way.xy * t;
    return way.z != 0.0 && t > 0.0 && t < most && all(abs(place) <= 0.5 * plane.size.xy);
}

// ------------------------------------------------------------------------------ the field

#if FIELD
FilmMoment momentNow()
{
    FilmMoment moment = { params.tick, params.frame };
    return moment;
}

struct Marched
{
    bool hit;
    bool started;
    bool ran_out;
    float t;
};

// Goes along the ray by the distance to the field until the sign changes, then halves the last
// step. So a hit is a place where the surface was really passed, not a place near it.
Marched march(Ray ray, float most)
{
    Marched m = { false, false, false, 0.0 };
    float3 a = (params.field_low - ray.from) / ray.way, b = (params.field_high - ray.from) / ray.way;
    float3 near = min(a, b), far = max(a, b);
    for (uint i = 0; i < 3; i++)
        if (ray.way[i] == 0.0)
        {
            bool within = ray.from[i] >= params.field_low[i] && ray.from[i] <= params.field_high[i];
            near[i] = within ? -1e30 : 1e30;
            far[i] = 1e30;
        }
    float t = max(0.0, max(near.x, max(near.y, near.z)));
    float end = min(most, min(far.x, min(far.y, far.z)));
    if (t >= end) return m;
    m.started = true;

    FilmMoment moment = momentNow();
    float d = fieldAt(ray.from + ray.way * t, moment).distance;
    if (d < 0.0 && t > 0.0)          // the field sticks out of its box: show it cut, not hollow
    {
        m.hit = true;
        m.t = t;
        return m;
    }
    float side = d < 0.0 ? -1.0 : 1.0;   // a start inside looks for the way out
    d *= side;
    float before = t;
    for (uint i = 0; i < params.steps; i++)
    {
        if (t >= end) return m;
        before = t;
        // At least a tenth of a pixel of a normal lens, and up to a whole one for a ray that
        // runs along the surface for long. Only a corner thinner than this can be stepped over.
        float patience = clamp(exp2((float(i) - 64.0) / 32.0), 1.0, 10.0);
        t = min(t + max(d, patience * max(1e-4, 3e-5 * (ray.travelled + t))), end);
        d = side * fieldAt(ray.from + ray.way * t, moment).distance;
        if (d < 0.0)
        {
            for (uint k = 0; k < 24 && t - before > 5e-5; k++)
            {
                float middle = 0.5 * (before + t);
                if (side * fieldAt(ray.from + ray.way * middle, moment).distance < 0.0) t = middle;
                else before = middle;
            }
            m.hit = true;
            m.t = before;
            return m;
        }
    }
    if (t >= end) return m;
    // Out of steps. Within some pixels of the surface it counts as met: a wrong hit there is
    // less bad than a hole.
    m.ran_out = true;
    m.hit = d < 0.001 + 0.002 * (ray.travelled + t);
    m.t = t;
    return m;
}

float3 fieldNormal(float3 place, float way_length)
{
    float3 size = abs(place);
    float e = max(max(5e-4, 1.5e-4 * way_length), 1e-5 * max(size.x, max(size.y, size.z)));
    FilmMoment moment = momentNow();
    float3 slope = float3(0.0);
    for (uint i = 0; i < 4; i++)     // the corners of a tetrahedron
    {
        float3 to = float3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, i == 0 || i == 3 ? 1.0 : -1.0);
        slope += to * fieldAt(place + to * e, moment).distance;
    }
    float length2 = dot(slope, slope);
    return length2 > 0.0 ? slope / sqrt(length2) : float3(0, 0, 1);
}
#endif
