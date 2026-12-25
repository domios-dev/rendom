// What a ray meets: pieces in two ray structures, planes, and the distance field of the film.
// Included by trace.slang and shadow.slang, which differ only in what they write.
//
// SHAPES 1: some pieces are other convex bodies than boxes. A film without shapes is compiled without these lines.
#ifndef SHAPES
#define SHAPES 0
#endif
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
    float widest;        // of all pieces with a shape: no ray stays longer in one of their boxes
    uint has_boxes;      // beside the shapes
    uint goes_on;        // 1: each ray starts at a hit that is known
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
#if SHAPES
    bool leaves;         // the ray started in the body and comes out here
#endif
};
#if SHAPES
#define NOTHING_YET { ray.farthest, NO_PIECE, false, float3(0.0), false }
#define ONLY_BOXES RAY_FLAG_CULL_NON_OPAQUE
#else
#define NOTHING_YET { ray.farthest, NO_PIECE, false, float3(0.0) }
#define ONLY_BOXES RAY_FLAG_NONE
#endif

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
#if SHAPES
    own.block.shaped = false;
#endif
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

#if SHAPES
// ------------------------------------------------------------------------------ shapes

// Where the ray at hand comes from, if it goes on from a hit: this body it has just come into, or just left. A body is
// convex, so whoever has left it on a straight line never meets it again; and whoever is in it meets its way out,
// however near that is. No place has to be moved off a surface for this.
static uint comes_from = NO_PIECE;
static bool comes_inside = false;

// Bevels finer than this part of a pixel are left away.
static const float LEAST_BEVEL = 0.25;

// The body of a row and what is known of it before its planes are asked.
struct Shaped
{
    OwnRay own;
    ShapeRest shape;
    Stone stone;
    Edges edges;
    float depth;         // of the relief
    float near;
};

// Deeper than this under all planes a body is solid, whatever relief and breaks do. Two faces may meet at any angle,
// so this is a little more than solidDepth says for a box.
float solidUnder(Shaped s)
{
    Stone relief = s.stone;
    relief.chip_depth = 0.0;
    return solidDepth(relief) + 1.7 * s.stone.chip_depth;
}

Shaped shapedAt(Ray ray, uint row, bool at_rest, uint object)
{
    Shaped s;
    s.own = ownRay(ray, row, at_rest);
    s.own.block.shaped = true;
    s.shape = shapes[shape_of[row]];
    s.stone = stones[object];
    s.edges = edgesOf(s.shape, s.stone, s.own.block.size);
    s.stone.chip_depth = s.edges.chip_depth;
    s.stone.bevel = 0.0;     // bevels are planes here
    s.depth = solidUnder(s) > 0.0 ? depths[object] : 0.0;
    s.near = roundingAt(ray.from, ray.travelled);
    return s;
}

// The way of the ray through the body, with every plane moved inward by `in_by`. `edges`: with bevels and broken corners.
Clip clipShape(Shaped s, bool edges, float in_by, Clip c)
{
    float3 half_size = 0.5 * s.own.block.size;
    for (uint i = 0; i < s.shape.faces && !misses(c); i++)
    {
        float4 f = faceOf(s.shape, i, half_size);
        f.w -= in_by;
        clipBy(c, f);
    }
    for (uint k = 0; edges && k < s.shape.cuts && !misses(c); k++)
    {
        float4 f;
        if (!cutOf(s.shape, k, half_size, s.own.block.seed, s.edges, f)) continue;
        f.w -= in_by;
        clipBy(c, f);
    }
    return c;
}

bool showsEdges(Shaped s, float pixel) { return max(s.edges.bevel, 0.5 * s.edges.chip_depth) > LEAST_BEVEL * pixel; }

// Keeps the planes to which a march from `t` to `end` comes nearer than `deep`.
void gather(Shaped s, float t, float end, float deep)
{
    float3 half_size = 0.5 * s.own.block.size, a = s.own.from + s.own.way * t, b = s.own.from + s.own.way * end;
    float worth[MOST_NEAR];
    near_count = 0;
    nick_count = 0;
    for (uint i = 0; i < s.shape.faces + s.shape.cuts; i++)
    {
        float4 f;
        bool face = i < s.shape.faces;
        uint k = i - s.shape.faces;
        if (face) f = faceOf(s.shape, i, half_size);
        else
        {
            uint which = shape_cuts[s.shape.first_cut + k].faces;
            if (which >> 16 == 255 && nick_count < MOST_NICKS && edgeChance(s.own.block.seed, k, 5) < s.edges.chip_share)
            {
                float4 e = faceOf(s.shape, which & 255, half_size) + faceOf(s.shape, which >> 8 & 255, half_size);
                float size = length(e.xyz);
                // edges between nearly equal faces do not break
                if (size > 0.2 && size < 1.93)
                {
                    e /= size;
                    if (max(dot(e.xyz, a), dot(e.xyz, b)) - e.w > -deep) nicks[nick_count++] = e;
                }
            }
            if (!cutOf(s.shape, k, half_size, s.own.block.seed, s.edges, f)) continue;
        }
        float close = max(dot(f.xyz, a), dot(f.xyz, b)) - f.w;
        if (close <= -deep) continue;
        uint place = near_count;
        if (near_count < MOST_NEAR) near_count++;
        else
        {
            place = 0;
            for (uint j = 1; j < MOST_NEAR; j++) if (worth[j] < worth[place]) place = j;
            if (worth[place] >= close) continue;
        }
        near_planes[place] = f;
        worth[place] = close;
    }
}

// Asks one body and takes its answer if it is nearer than the best so far.
void askShape(Ray ray, uint row, bool at_rest, uint object, bool any, inout Found best, inout Carving carving)
{
    bool known = row == comes_from;
    if (known && !comes_inside) return;
    Shaped s = shapedAt(ray, row, at_rest, object);
    float3 way = s.own.way;
    Clip c = startClip(s.own.from, way, s.near);
    c.inside = known;
    c = clipShape(s, false, 0.0, c);
    // where two bodies touch, the way out of the one is told before the way into the other
    float slack = 2.0 * s.near / max(abs(dot(c.in_normal, way)), 0.05);
    if (misses(c) || c.enter >= best.t + slack) return;
    float pixel = params.pixel * (ray.travelled + max(c.enter, 0.0));
    if (showsEdges(s, pixel)) c = clipShape(s, true, 0.0, c);
    if (misses(c)) return;
    bool leaves = known || c.enter < 0.0;
    float t = leaves ? max(c.leave, 0.0) : c.enter;
    float3 normal = leaves ? c.out_normal : c.in_normal;
    float share = known ? 0.0 : carvedShare(s.depth, pixel);
    if (share > 0.0)
    {
        float start = max(c.enter, 0.0), end = min(c.leave, best.t);
        if (start >= end) return;
        gather(s, start, end, solidUnder(s) + 0.001 + pixel);
        Carved d = carve(s.own.block, s.stone, share, pixel, s.own.from, way, start, end, normal, any);
        carving.any = true;
        carving.ran_out = carving.ran_out || d.ran_out;
        if (!d.hit) return;
        t = d.t;
        normal = d.normal;
        leaves = d.leaves;
    }
    bool nearer = t < best.t;
    if (best.row != NO_PIECE && leaves != best.leaves) nearer = t < best.t + (leaves ? slack : -slack);
    if (!nearer) return;
    // whoever reads the hit tells way in and way out by the side of the normal
    float3 out_way = leaves ? way : -way;
    float side = dot(normal, out_way);
    best.normal = side < 1e-4 ? normalize(normal + out_way * (2e-4 - side)) : normal;
    best.t = t;
    best.row = row;
    best.at_rest = at_rest;
    best.leaves = leaves;
}

// The nearest shape before `best`. Every box on the way is asked, in any order, until the ray is one box behind the
// best answer: a body in whose box the ray starts shows only the far side of that box.
void nearestShapes(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray, bool any, inout Found best, inout Carving carving)
{
    RayDesc desc = { ray.from, 0.0, ray.way, best.t + params.widest };
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(pieces, RAY_FLAG_CULL_OPAQUE, seen_by, desc);
    uint4 asked = uint4(NO_PIECE);
    while (q.Proceed())
    {
        uint row = q.CandidateInstanceID();
        if (all(asked != row))
        {
            asked = uint4(row, asked.xyz);
            askShape(ray, row, at_rest, q.CandidateInstanceContributionToHitGroupIndex(), any, best, carving);
            if (any && best.row != NO_PIECE) return;
        }
        if (q.CandidateTriangleRayT() >= best.t + params.widest) q.CommitNonOpaqueTriangleHit();
    }
}

// As in anyPiece: 0 no, 1 yes, 2 only the relief can tell.
uint shapeInWay(Ray ray, uint row, bool at_rest, uint object)
{
    Shaped s = shapedAt(ray, row, at_rest, object);
    Clip open = startClip(s.own.from, s.own.way, s.near), c = clipShape(s, false, 0.0, open);
    if (misses(c)) return 0;
    float pixel = params.pixel * (ray.travelled + max(c.enter, 0.0));
    bool edges = showsEdges(s, pixel);
    if (edges) c = clipShape(s, true, 0.0, c);
    if (misses(c) || (c.enter < 0.0 ? c.leave : c.enter) >= ray.farthest) return 0;
    if (carvedShare(s.depth, pixel) <= 0.0) return 1;
    c = clipShape(s, edges, solidUnder(s), open);
    return !misses(c) && max(c.enter, 0.0) < ray.farthest ? 1 : 2;
}
#endif

// For rays that only ask whether something stands in the way: 0 no, 1 yes, 2 only the relief can
// tell. Boxes come in any order, and most stones in the way are met in their solid middle, so
// only rays that graze stones and nothing else have to walk along a relief.
uint anyPiece(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray)
{
    RayDesc desc = { ray.from, 0.0, ray.way, ray.farthest };
#if SHAPES
    desc.TMax += params.widest;
#endif
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, seen_by, desc);
    uint answer = 0, seen_row = NO_PIECE;
    while (q.Proceed())
    {
        uint row = q.CandidateInstanceID();
        if (row == seen_row) continue;
        seen_row = row;
        uint object = q.CandidateInstanceContributionToHitGroupIndex();
#if SHAPES
        if (shape_of[row] != 0 && params.only_unlit == 0)
        {
            uint there = shapeInWay(ray, row, at_rest, object);
            if (there == 1) { answer = 1; q.Abort(); break; }
            answer = max(answer, there);
            continue;
        }
        if (q.CandidateTriangleRayT() > ray.farthest) { seen_row = NO_PIECE; continue; }
#endif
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
#if SHAPES
Found nearestBoxes(Ray ray, bool any, Found best, inout Carving carving)
{
#else
Found nearestPieces(Ray ray, bool any, inout Carving carving)
{
    Found best = NOTHING_YET;
#endif
    bool at_rest = params.has_flying == 0, last = at_rest && params.has_landed == 0;
    bool lone = params.has_unlit != 0 && seen_by != params.seen_dull;
    if (last) { if (!lone) return best; at_rest = false; }
    float start = 0.0;
    uint passed = NO_PIECE, event = 0;
    while (true)
    {
        RayDesc desc = { ray.from, start, ray.way, best.t };
#if SHAPES
        RayQuery<RAY_FLAG_NONE> q;
#else
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
#endif
        if (at_rest) q.TraceRayInline(landed, ONLY_BOXES, seen_by, desc);
        else if (last) q.TraceRayInline(unlit, ONLY_BOXES, seen_by, desc);
        else q.TraceRayInline(flying, ONLY_BOXES, seen_by, desc);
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

#if SHAPES
Found nearestPieces(Ray ray, bool any, inout Carving carving)
{
    Found best = NOTHING_YET;
    if (params.has_flying != 0) nearestShapes(flying, false, ray, any, best, carving);
    if (any && best.row != NO_PIECE) return best;
    if (params.has_landed != 0) nearestShapes(landed, true, ray, any, best, carving);
    if (any && best.row != NO_PIECE) return best;
    if (params.has_boxes != 0) best = nearestBoxes(ray, any, best, carving);
    if (params.has_unlit != 0 && seen_by != params.seen_dull) nearestShapes(unlit, false, ray, any, best, carving);
    return best;
}
#endif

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
