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
    uint unused;
};

// A part of the field lies in it.
struct FieldBox
{
    float3 low;
    float unused;
    float3 high;
    float unused2;
};

struct WorldParams
{
    uint2 size;          // rays in a row, rows
    int tick;
    uint frame;
    uint steps;          // most steps of a march
    uint planes;
    uint boxes;          // of the field
    uint unused;
    uint has_flying;
    uint has_landed;
    uint rays;
    float pixel;         // size of a pixel one metre away
};
[[vk::push_constant]] ConstantBuffer<WorldParams> params;

RaytracingAccelerationStructure flying;
RaytracingAccelerationStructure landed;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
StructuredBuffer<float> depths;      // of the relief of each object, 0: plain boxes
StructuredBuffer<Stone> stones;
StructuredBuffer<PlaneRest> planes;
StructuredBuffer<Ray> rays;
StructuredBuffer<FieldBox> boxes;
RWStructuredBuffer<uint> counts;     // two words for each number, the low one first

static const uint COUNT_RAYS = 0, COUNT_MARCHED = 1, COUNT_RAN_OUT = 2, COUNT_REFUSED = 3,
                  COUNT_CARVED = 4, COUNT_CARVED_OUT = 5, COUNT_ASKED = 6;

void countUp(uint which, uint more);
void count(uint which, bool yes) { countUp(which, WaveActiveCountBits(yes)); }

// `more` is the sum over the wave.
void countUp(uint which, uint more)
{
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

// The nearest piece of one structure before `best.t`. The hardware finds the box. Far away the
// box is the answer. Near by the ray goes on along the relief in the box, and when it comes out
// again without a hit, or another box begins before that hit, the next box is asked.
void nearestPiece(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray, bool any, inout Found best, inout Carving carving)
{
    float start = 0.0;
    uint passed = NO_PIECE;
    bool in_order = !any;
    for (uint event = 0; event < 48; event++)
    {
        RayDesc desc = { ray.from, start, ray.way, best.t };
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(pieces, in_order ? RAY_FLAG_NONE : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 255, desc);
        q.Proceed();
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return;
        uint row = q.CommittedInstanceID(), object = q.CommittedInstanceContributionToHitGroupIndex();
        float depth = depths[object], way_there = ray.travelled + q.CommittedRayT();
        bool plain = carvedShare(depth, params.pixel * way_there) <= 0.0;
        if (plain && any)
        {
            best.row = row;
            return;
        }
        if (!plain && !in_order)
        {
            in_order = true;               // any box is not enough here: from the first one on
            continue;
        }
        OwnRay own = ownRay(ray, row, at_rest);
        // the unit box has two triangles for each side: -x +x -y +y -z +z
        uint side = q.CommittedPrimitiveIndex() / 2, axis = side / 2;
        float3 face = float3(0.0), half_size = 0.5 * own.block.size;
        face[axis] = (side & 1) != 0 ? 1.0 : -1.0;
        float t = max((face[axis] * half_size[axis] - own.from[axis]) / own.way[axis], 0.0);
        if (plain)
        {
            best.t = min(t, best.t);
            best.row = row;
            best.at_rest = at_rest;
            best.normal = face;
            return;
        }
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
                if (any) return;
            }
        }
        start = q.CommittedRayT() * (1.0 + 5e-7) + 1e-5;
        if (start >= best.t) return;
    }
    carving.ran_out = true;
}

Found nearestPieces(Ray ray, bool any, inout Carving carving)
{
    Found best = { ray.farthest, NO_PIECE, false, float3(0.0) };
    if (params.has_flying != 0) nearestPiece(flying, false, ray, any, best, carving);
    if (params.has_landed != 0 && !(any && best.row != NO_PIECE)) nearestPiece(landed, true, ray, any, best, carving);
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

static uint field_asked = 0;       // by this ray
static const float FAR_SHARE = 128.0;   // closer than so many exactnesses is the last bit

// The first stretch of the ray after `after` that lies in boxes of the field. Boxes that touch
// or overlap make one stretch.
bool nextStretch(Ray ray, float after, float most, out float start, out float end)
{
    start = end = most;
    for (uint pass = 0; pass <= params.boxes; pass++)
    {
        float before = end;
        for (uint i = 0; i < params.boxes; i++)
        {
            float near = after, far = most;
            for (uint k = 0; k < 3; k++)
            {
                float low = boxes[i].low[k] - ray.from[k], high = boxes[i].high[k] - ray.from[k];
                if (ray.way[k] == 0.0) { if (low > 0.0 || high < 0.0) far = -1.0; continue; }
                float a = low / ray.way[k], b = high / ray.way[k];
                near = max(near, min(a, b));
                far = min(far, max(a, b));
            }
            if (near >= far) continue;
            if (pass == 0) { if (near < start) { start = near; end = far; } }
            else if (near <= end) end = max(end, far);
        }
        if (start >= most || (pass > 0 && end == before)) break;
    }
    return start < most;
}

// Goes along the ray until the field is met. `share` of a pixel is the exactness; near by it is
// 0.2 mm. The answer is always the last place that was seen to lie before the surface, so a ray
// that starts there starts outside.
//
// Neighbours go together: first all of them through the empty space, then all of them through the
// last bit, where a field is mostly dearest. This changes the time, never the answer.
Marched march(Ray ray, float most, float share)
{
    Marched m = { false, false, false, 0.0 };
    float t = 0.0, d = 0.0;              // the last place seen before the surface, and its distance
    float next, end;
    if (!nextStretch(ray, 0.0, most, next, end)) return m;
    m.started = true;
    FilmMoment moment = momentNow();
    float side = 1.0;                    // -1: a start inside, which looks for the way out
    uint steps = 0;
    bool more = true;
    while (more && steps < params.steps)
    {
        float speed = 0.0;               // how fast the field came nearer in the last step
        float inside = 1e30;             // the nearest place seen behind the surface
        bool first = true;
        float exact = max(2e-4, share * params.pixel * (ray.travelled + next));
        for (; steps < params.steps; steps++)
        {
            float there = side * fieldAt(ray.from + ray.way * next, moment).distance;
            if (first && there < 0.0 && next <= 0.0) { side = -1.0; there = -there; }
            if (there < 0.0)
            {
                // At once: the field sticks out of its box; show it cut, not hollow.
                if (first) t = next;
                inside = next;
                break;
            }
            if (!first) speed = (d - there) / max(next - t, 1e-9);
            first = false;
            t = next;
            d = there;
            if (d < FAR_SHARE * exact || t >= end) break;
            next = min(t + d, end);
        }
        for (; steps < params.steps; steps++)
        {
            exact = max(2e-4, share * params.pixel * (ray.travelled + t));
            // A step has the length of the exactness at least, and up to ten times that for a ray
            // that runs along the surface for long. Only a corner thinner than this is stepped over.
            float shortest = exact * clamp(exp2((float(steps) - 64.0) / 32.0), 1.0, 10.0);
            // Met: the surface lies within the exactness, by the speed of the last step or because
            // it was passed. A ray that starts on a surface may be leaving it and has no speed yet.
            if ((speed > 0.1 && d < speed * exact) || inside - t <= shortest) { m.hit = true; break; }
            if (inside >= 1e30 && t >= end) break;
            // passed by a long step, which only a field makes that promises too much: look closer
            next = inside < 1e30 ? 0.5 * (t + inside) : min(t + max(d, shortest), end);
            float there = side * fieldAt(ray.from + ray.way * next, moment).distance;
            if (there < 0.0) { inside = next; continue; }
            speed = (d - there) / max(next - t, 1e-9);
            t = next;
            d = there;
        }
        more = !m.hit && steps < params.steps;
        if (more)
        {
            float after = end;
            more = nextStretch(ray, after, most, next, end);
            if (!more) { m.t = t; field_asked = steps; return m; }
        }
    }
    field_asked = steps;
    m.t = t;
    if (!m.hit)
    {
        // Out of steps. Within some pixels of the surface it counts as met: a wrong hit there is
        // less bad than a hole.
        m.ran_out = true;
        m.hit = d < 0.001 + 0.002 * (ray.travelled + t);
    }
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
