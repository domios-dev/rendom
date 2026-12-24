// The last bit of the way to a stone: along the relief that rendom-shading gives it.
// The relief is set into the box by its own reach, so the stone never leaves the box, and the ray
// structures know all they must know. It fades with the size of a pixel, down to the plain box.
#include "rendom/shading/block.slang"
import piece;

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
float carvedDistance(Block b, Stone s, float3 p, float pixel)
{
    return block_distance(p, b.size, stonePoint(b, p), pixel, b.seed, s, CARVE_SETS) + stone_reach(s);
}

struct Carved
{
    bool hit;
    bool ran_out;
    float t;
    float3 normal;     // of the block with its bevels and chips; the finer relief belongs to the look
};

// The stone in its box between `t` and `end`. `face` is the normal of the plain box.
Carved carve(Block b, Stone s, float share, float pixel, float3 from, float3 way, float t, float end, float3 face, bool any)
{
    Carved c = { false, false, t, face };
    s = carvedStone(s, share);
    float d = carvedDistance(b, s, from + way * t, pixel), before = t;
    float side = d < 0.0 && t <= 0.0 ? -1.0 : 1.0;      // a start in the stone looks for the way out
    d *= side;
    // Each question to the relief is dear, so the ray goes no finer than a picture can show. A
    // ray that comes from outside stops a tenth of a pixel before the stone; one that starts in
    // the box starts on a stone and must really pass a surface, or it would meet its own.
    float speed = c.t > 0.0 ? -dot(face, way) : 0.0;
    float fine = max(1e-4, 0.1 * pixel), stop = t > 0.0 ? fine : 0.0;
    if (d < stop) c.hit = true;                         // or the box itself cuts the stone here
    for (uint i = 0; i < CARVE_STEPS && !c.hit; i++)
    {
        if (t >= end) return c;
        before = t;
        // By the speed at which the stone came nearer in the last step: on a flat face that is the
        // whole way. A step of a part of a pixel at least, and longer ones for a ray that runs
        // along the stone for long. A shadow need not know the finest ledges.
        float last = d, patience = clamp(0.25 * float(i) - 1.0, 1.0, 5.0);
        float ahead = clamp(0.9 * d / max(speed, 0.36), 0.7 * d, 2.5 * d);
        t = min(t + max(ahead, (any ? 5.0 : 2.0) * patience * fine), end);
        d = side * carvedDistance(b, s, from + way * t, pixel);
        speed = (last - d) / max(t - before, 1e-9);
        if (d < stop)
        {
            // stepped over a ledge: go back to its face
            for (uint k = 0; k < 6 && d < -fine; k++)
            {
                float middle = 0.5 * (before + t), there = side * carvedDistance(b, s, from + way * middle, pixel);
                if (there < 0.0) { t = middle; d = there; } else { before = middle; last = there; }
            }
            // the last bit is straight
            c.t = d < 0.0 ? before + (t - before) * last / (last - d) : t;
            c.hit = true;
        }
    }
    if (!c.hit)
    {
        c.ran_out = t < end;
        c.hit = c.ran_out && d < max(5e-4, pixel);
        c.t = t;
        if (!c.hit) return c;
    }
    float3 p = from + way * c.t;
    float3 normal = block_normal(p, b.size, stonePoint(b, p), pixel, b.seed, s);
    // where the relief begins, the normal comes in softly, too
    c.normal = normalize(lerp(face, normal, saturate(4.0 * share)));
    return c;
}
