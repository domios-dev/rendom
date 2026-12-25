// What a ray meets: pieces in two ray structures, planes, and the distance field of the film.
// Included by trace.slang and shadow.slang, which differ only in what they write.
#include "carve.slang"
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
    uint seen;           // as in RowRange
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
    float pixel;         // size of a pixel one metre away
    uint seen;           // the bit of these rays, see src/world.rs
    uint seen_dull;      // the bit of those among them that come from a dull surface
    uint has_unlit;
    uint only_unlit;     // 1: these rays ask for nothing else
    uint each;           // rays of one pixel in a list for shadow
    uint unused, unused2, unused3;
};
[[vk::push_constant]] ConstantBuffer<WorldParams> params;

// The bit of the ray at hand.
static uint seen_by = params.seen;

RaytracingAccelerationStructure flying;
RaytracingAccelerationStructure landed;
RaytracingAccelerationStructure unlit;   // pieces that light does not notice
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
StructuredBuffer<float> depths;      // of the relief of each object, 0: plain boxes
StructuredBuffer<Stone> stones;
StructuredBuffer<PlaneRest> planes;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<uint> counts;     // two words for each number, the low one first

static const uint COUNT_RAYS = 0, COUNT_MARCHED = 1, COUNT_RAN_OUT = 2, COUNT_REFUSED = 3,
                  COUNT_CARVED = 4, COUNT_CARVED_OUT = 5;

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

// A ray in the space of a box: from its middle, along its edges.
struct OwnRay
{
    Block block;
    float3 from;
    float3 way;
};

OwnRay ownRay(Ray ray, uint row, bool at_rest)
{
    PieceRest r = rest[row];
    PieceNow n = pieceAt(row, at_rest);
    float3 middle = r.anchor_place * (1.0 - n.size / r.full_size);
    OwnRay own;
    own.block.size = n.size;
    own.block.to_anchor = middle - r.anchor_place;
    own.block.anchor_turn = r.anchor_turn;
    own.block.pattern_offset = r.pattern_offset;
    own.block.seed = r.seed;
    own.from = rotateBack(n.turn, ray.from - n.place) - middle;
    own.way = rotateBack(n.turn, ray.way);
    return own;
}

struct Carving
{
    bool any;
    bool ran_out;
};

// True when the ray goes through the part of the box that is solid stone under any relief.
bool meetsSolid(OwnRay own, Stone stone, float most)
{
    float3 half_size = 0.5 * own.block.size - solidDepth(stone);
    if (any(half_size <= 0.0)) return false;
    float3 safe = select(abs(own.way) < 1e-9, float3(1e-9), own.way);
    float3 a = (-half_size - own.from) / safe, b = (half_size - own.from) / safe;
    float3 near = min(a, b), far = max(a, b);
    return max(0.0, max(near.x, max(near.y, near.z))) < min(most, min(far.x, min(far.y, far.z)));
}

// For rays that only ask whether something stands in the way: 0 no, 1 yes, 2 only the relief can
// tell. Boxes come in any order, and most stones in the way are met in their solid middle, so
// only rays that graze stones and nothing else have to walk along a relief.
uint anyPiece(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray)
{
    RayDesc desc = { ray.from, 0.0, ray.way, ray.farthest };
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, seen_by, desc);
    uint answer = 0, seen_row = NO_PIECE;
    while (q.Proceed())
    {
        uint row = q.CandidateInstanceID();
        if (row == seen_row) continue;
        seen_row = row;
        uint object = q.CandidateInstanceContributionToHitGroupIndex();
        float depth = depths[object];
        bool plain = carvedShare(depth, params.pixel * (ray.travelled + q.CandidateTriangleRayT())) <= 0.0;
        if (plain || meetsSolid(ownRay(ray, row, at_rest), stones[object], ray.farthest)) { answer = 1; q.Abort(); break; }
        answer = 2;
    }
    return answer;
}

// The nearest piece before `ray.farthest`. The hardware finds the box. Far away the box is the
// answer. Near by the ray goes on along the relief in the box, and when it comes out again
// without a hit, or another box begins before that hit, the next box is asked.
//
// Flying and landed pieces go through the same lines, one after the other: the relief is long, and
// neighbours that stand in two copies of it wait for each other.
//
// What light does not notice comes last, and lies in a structure of its own. The build of a structure decides which of
// two stones that share a face is met, and a walk along a relief ends at the nearest thing found so far. So a flake of
// snow changes no bit of a stone behind it, and whoever has kept the stone need not know of the flake.
Found nearestPieces(Ray ray, bool any, inout Carving carving)
{
    Found best = { ray.farthest, NO_PIECE, false, float3(0.0) };
    bool at_rest = params.has_flying == 0, last = at_rest && params.has_landed == 0;
    bool lone = params.has_unlit != 0 && seen_by != params.seen_dull;
    if (last) { if (!lone) return best; at_rest = false; }
    float start = 0.0;
    uint passed = NO_PIECE, event = 0;
    while (true)
    {
        RayDesc desc = { ray.from, start, ray.way, best.t };
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        if (at_rest) q.TraceRayInline(landed, RAY_FLAG_NONE, seen_by, desc);
        else if (last) q.TraceRayInline(unlit, RAY_FLAG_NONE, seen_by, desc);
        else q.TraceRayInline(flying, RAY_FLAG_NONE, seen_by, desc);
        q.Proceed();
        bool done = q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
        if (!done)
        {
            uint row = q.CommittedInstanceID(), object = q.CommittedInstanceContributionToHitGroupIndex();
            float depth = depths[object], way_there = ray.travelled + q.CommittedRayT();
            bool plain = carvedShare(depth, params.pixel * way_there) <= 0.0;
            if (plain && any)
            {
                best.row = row;
                return best;
            }
            OwnRay own = ownRay(ray, row, at_rest);
            // the unit box has two triangles for each side: -x +x -y +y -z +z
            uint side = q.CommittedPrimitiveIndex() / 2, axis = side / 2;
            float3 face = float3(0.0), half_size = 0.5 * own.block.size;
            face[axis] = (side & 1) != 0 ? 1.0 : -1.0;
            if (plain)
            {
                float t = max((face[axis] * half_size[axis] - own.from[axis]) / own.way[axis], 0.0);
                best.t = min(t, best.t);
                best.row = row;
                best.at_rest = at_rest;
                best.normal = face;
                done = true;
            }
            else
            {
                if (row != passed)
                {
                    passed = row;
                    float3 safe = select(abs(own.way) < 1e-9, float3(1e-9), own.way);
                    float3 a = (-half_size - own.from) / safe, b = (half_size - own.from) / safe;
                    float3 near = min(a, b), far = max(a, b);
                    float enter = max(0.0, max(near.x, max(near.y, near.z)));
                    float leave = min(best.t, min(far.x, min(far.y, far.z)));
                    float pixel = params.pixel * (ray.travelled + enter);
                    Carved c = carve(own.block, stones[object], carvedShare(depth, pixel), pixel, own.from, own.way, enter, leave, face, any);
                    carving.any = true;
                    carving.ran_out = carving.ran_out || c.ran_out;
                    if (c.hit && c.t < best.t)
                    {
                        best.t = c.t;
                        best.row = row;
                        best.at_rest = at_rest;
                        best.normal = c.normal;
                        if (any) return best;
                    }
                }
                start = q.CommittedRayT() * (1.0 + 5e-7) + 1e-5;
                done = start >= best.t;
                if (!done && ++event == 48) { carving.ran_out = true; done = true; }
            }
        }
        if (!done) continue;
        if (!last && !at_rest && params.has_landed != 0) at_rest = true;
        else
        {
            if (last || !lone) return best;
            last = true;
            at_rest = false;
        }
        start = 0.0;
        passed = NO_PIECE;
        event = 0;
    }
}

// ------------------------------------------------------------------------------ planes

// The top of the plane's box, seen from both sides.
bool meetPlane(PlaneRest plane, Ray ray, float most, out float t)
{
    if ((plane.seen & seen_by) == 0) { t = most; return false; }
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

// Goes along the ray by the distance to the field until the sign changes, then finds the
// place between the last two. So a hit is a place where the surface was really passed, not a place near it.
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
        float last = d, shortest = patience * max(1e-4, 3e-5 * (ray.travelled + t));
        t = min(t + max(d, shortest), end);
        d = side * fieldAt(ray.from + ray.way * t, moment).distance;
        if (d < 0.0)
        {
            // after a long step, which only a field makes that promises too much, look closer
            for (uint k = 0; k < 24 && t - before > 5.0 * shortest; k++)
            {
                float middle = 0.5 * (before + t), there = side * fieldAt(ray.from + ray.way * middle, moment).distance;
                if (there < 0.0) { t = middle; d = there; } else { before = middle; last = there; }
            }
            m.hit = true;
            m.t = before + (t - before) * last / (last - d);     // the last bit is straight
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
