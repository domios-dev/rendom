// The last bit of the way to a stone: along the relief that rendom-shading gives it.
// The relief is set into the box by its own reach, so the stone never leaves the box, and the ray
// structures know all they must know. It fades with the size of a pixel, down to the plain box.
#include "rendom/shading/block.slang"
import piece;
#ifndef SHAPES
#define SHAPES 0
#endif
#if SHAPES
#include "shape.slang"
#endif

static const int CARVE_SETS = 3;      // sets of bumps; rendom-shading calls 3 enough for an outline
static const uint CARVE_STEPS = 96;

// The box of a piece at this moment. Places are counted from the middle of the box.
struct Block
{
    float3 size;
    float3 to_anchor;       // from the anchor to the middle
    float4 anchor_turn;
    float3 pattern_offset;
    uint seed;
#if SHAPES
    bool shaped;            // its planes stand in `near_planes`
    bool cut_box;           // a part of a box: the relief is that of the box, only the cuts stand in `near_planes`
#endif
};

// How much of the relief is there: 0 where its depth is a pixel or less, all of it from two on.
float carvedShare(float depth, float pixel)
{
    if (depth <= 0.0) return 0.0;
    return pixel > 0.0 ? saturate(depth / pixel - 1.0) : 1.0;
}

Stone carvedStone(Stone s, float share)
{
    s.bevel *= share;
    s.chip_depth *= share;
    s.hew_depth *= share;
    s.layer_depth *= share;
    s.grain_depth *= share;
    s.pit_depth *= share;
    return s;
}

float3 stonePoint(Block b, float3 p) { return rotateBack(b.anchor_turn, p + b.to_anchor) + b.pattern_offset; }

// `s` comes from carvedStone.
#if SHAPES
float carvedDistance(Block b, Stone s, float3 p, float pixel, float at)
#else
float carvedDistance(Block b, Stone s, float3 p, float pixel)
#endif
{
#if SHAPES
    if (b.shaped)
    {
        float3 point = stonePoint(b, p);
        float d = bodyDistanceOnRay(at, p, point, s), reach = stone_reach(s), split;
        if (reach <= 0.0 || d > 2.0 * reach) d += body_inset - reach;
        else d += body_inset - stone_relief(point, pixel, b.seed, s, CARVE_SETS, split).height;
        return withCuts(d, at);
    }
#endif
#if SHAPES
    if (b.cut_box) return withCuts(block_distance(p, b.size, stonePoint(b, p), pixel, b.seed, s, CARVE_SETS) + stone_reach(s), at);
#endif
    return block_distance(p, b.size, stonePoint(b, p), pixel, b.seed, s, CARVE_SETS) + stone_reach(s);
}

// Deeper than this under each side of its box a stone is solid, whatever its relief, bevels and
// chips do. The numbers are what the patterns of rendom-shading reach at most, rounded up.
float solidDepth(Stone s)
{
    float strong = max(1.0, 1.3 * s.calm);
    float relief = strong * (s.hew_depth * (2.1 + s.split_gap) + 0.67 * s.layer_depth) + 1.25 * s.grain_depth + 2.0 * s.pit_depth;
    float deep = relief + stone_reach(s);
    return max(s.bevel, max(deep, 0.7072 * (deep + 1.7 * s.chip_depth)));
}

struct Carved
{
    bool hit;
    bool ran_out;
    float t;
    float3 normal;     // of the block with its bevels and chips; the finer relief belongs to the look
#if SHAPES
    bool leaves;       // it started in the stone and came out
#endif
};

// The stone in its box between `t` and `end`. `face` is the normal of the plain box.
Carved carve(Block b, Stone s, float share, float pixel, float3 from, float3 way, float t, float end, float3 face, bool any)
{
#if SHAPES
    Carved c = { false, false, t, face, false };
#else
    Carved c = { false, false, t, face };
#endif
    s = carvedStone(s, share);
    // Each question to the relief is dear, so the ray goes no finer than a picture can show. A
    // ray that comes from outside stops a tenth of a pixel before the stone; one that starts in
    // the box starts on a stone and must really pass a surface, or it would meet its own.
    float speed = t > 0.0 ? -dot(face, way) : 0.0;
    float fine = max(1e-4, 0.1 * pixel), stop = t > 0.0 ? fine : 0.0;
    float d = 0.0, before = t, last = 0.0, side = 1.0;
    uint steps = 0, halves = 0;
    // The relief is asked in one place only, whatever the ray is about to do: it is long, and
    // neighbours that stand in two copies of it wait for each other.
    while (true)
    {
        bool halving = halves > 0;
        float at = halving ? 0.5 * (before + t) : t;
#if SHAPES
        float there = side * carvedDistance(b, s, from + way * at, pixel, at);
#else
        float there = side * carvedDistance(b, s, from + way * at, pixel);
#endif
        if (halving)
        {
            if (there < 0.0) { t = at; d = there; } else { before = at; last = there; }
        }
        else
        {
            if (steps == 0 && there < 0.0 && t <= 0.0) { side = -1.0; there = -there; }  // a start in the stone looks for the way out
            d = there;
            if (steps > 0) speed = (last - d) / max(t - before, 1e-9);
        }
        if (d < stop)
        {
            c.hit = true;
            c.t = t;
            if (steps == 0) break;                          // the box itself cuts the stone here
            // stepped over a ledge: go back to its face
            if (d < -fine && halves < 6) { halves++; continue; }
            // the last bit is straight
            if (d < 0.0) c.t = before + (t - before) * last / (last - d);
            break;
        }
        if (steps == CARVE_STEPS)
        {
            c.ran_out = t < end;
            c.hit = c.ran_out && d < max(5e-4, pixel);
            c.t = t;
            if (c.hit) break;
            return c;
        }
        if (t >= end) return c;
        before = t;
        last = d;
        // By the speed at which the stone came nearer in the last step: on a flat face that is the
        // whole way. A step of a part of a pixel at least, and longer ones for a ray that runs
        // along the stone for long. A shadow need not know the finest ledges.
        float patience = clamp(0.25 * float(steps) - 1.0, 1.0, 5.0);
        float ahead = clamp(0.9 * d / max(speed, 0.36), 0.7 * d, 2.5 * d);
        t = min(t + max(ahead, (any ? 5.0 : 2.0) * patience * fine), end);
        steps++;
    }
    float3 p = from + way * c.t;
#if SHAPES
    c.leaves = side < 0.0;
    if (b.shaped)
    {
        // the relief of a shape is faded before, so all of it is there
        c.normal = normalize(bodyNormal(p, stonePoint(b, p), pixel, s));
        return c;
    }
    if (b.cut_box && cut_answers >= 0)
    {
        c.normal = near_planes[cut_answers].xyz;
        return c;
    }
#endif
    float3 normal = block_normal(p, b.size, stonePoint(b, p), pixel, b.seed, s);
    // where the relief begins, the normal comes in softly, too
    c.normal = normalize(lerp(face, normal, saturate(4.0 * share)));
    return c;
}
