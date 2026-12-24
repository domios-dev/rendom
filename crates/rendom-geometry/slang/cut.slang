// The solid shape of a piece: its box, with a bevel along each edge and a scoop out of some.
// Everything is cut away, nothing is added, so the shape never leaves the box.
// src/cut.rs describes the values and lists the same bevels and scoops on the processor.
module cut;
import random;

public struct Cut
{
    public float bevel;
    public float chip;
    public float chips;
    public uint unused;
};

static const uint CUT_RANDOM = 16;   // four numbers for each of the 12 edges

// The box of a piece at this moment, in the piece's own space.
public struct Block
{
    public float3 middle;
    public float3 half_size;
    public float3 full_half;
    public uint seed;
    public Cut cut;
};

float least(float3 v) { return min(v.x, min(v.y, v.z)); }

// The deepest a scoop may go: a small stone gets small chips.
float deepest(Block b) { return min(b.cut.chip, 0.4 * least(b.full_half)); }

// The largest leg of a bevel, before each edge gets its own share of 0.5 to 1.
float widest(Block b) { return min(b.cut.bevel, 0.5 * least(b.half_size)); }

// Farther than this from every edge a face is untouched.
public float cutReach(Block b) { return max(widest(b), 1.5 * deepest(b)); }

struct Edge
{
    float3 out_way;    // away from the block, across the edge
    float leg;         // of the bevel
    float3 scoop;      // middle of the ball that is taken away
    float radius;      // 0: no chip here
};

Edge edgeOf(Block b, uint i)
{
    uint along = i / 4, one = (along + 1) % 3, two = (along + 2) % 3;
    uint random = CUT_RANDOM + 4 * i;
    Edge e;
    e.out_way = float3(0.0);
    e.out_way[one] = (i & 1) != 0 ? 1.0 : -1.0;
    e.out_way[two] = (i & 2) != 0 ? 1.0 : -1.0;
    e.leg = widest(b) * (0.5 + 0.5 * randomUnit(randomOfElement(b.seed, random)));
    e.scoop = b.half_size * e.out_way;
    e.out_way *= 0.70710678;
    e.radius = 0.0;
    if (randomUnit(randomOfElement(b.seed, random + 1)) < b.cut.chips)
    {
        uint shape = randomOfElement(b.seed, random + 2);
        float depth = deepest(b) * (0.4 + 0.6 * float(shape & 0xffffu) / 65536.0);
        e.radius = depth * (2.0 + 3.0 * float(shape >> 16) / 65536.0);
        // its place is that of the finished block, so it does not slide while the block grows
        float place = 2.0 * randomUnit(randomOfElement(b.seed, random + 3)) - 1.0;
        e.scoop[along] = place * b.full_half[along] - b.middle[along];
        e.scoop += e.out_way * (e.radius - depth);
    }
    return e;
}

struct Span
{
    float enter;
    float leave;
    float3 enter_normal;
    float3 leave_normal;
};

// Keeps what lies behind a plane. False: the ray runs outside of it.
bool behind(inout Span s, float3 normal, float reach, float3 from, float3 way)
{
    float height = dot(normal, from) - reach, speed = dot(normal, way);
    if (abs(speed) < 1e-9) return height <= 0.0;
    float t = -height / speed;
    if (speed < 0.0) { if (t > s.enter) { s.enter = t; s.enter_normal = normal; } }
    else if (t < s.leave) { s.leave = t; s.leave_normal = normal; }
    return true;
}

// Where a ray first passes the surface of the piece, all in its own space: from outside the
// near side, from inside the far one. The normal always points out of the stone.
public bool meetBlock(Block b, float3 from, float3 way, out float t, out float3 normal)
{
    t = -1.0;
    normal = float3(0.0);
    from -= b.middle;
    Span s = { -1e30, 1e30, float3(0.0), float3(0.0) };
    for (uint i = 0; i < 6; i++)
    {
        float3 out_way = float3(0.0);
        out_way[i / 2] = (i & 1) != 0 ? 1.0 : -1.0;
        if (!behind(s, out_way, b.half_size[i / 2], from, way)) return false;
    }
    for (uint i = 0; i < 12; i++)
    {
        Edge e = edgeOf(b, i);
        if (e.leg <= 0.0) continue;
        float reach = dot(abs(e.out_way), b.half_size) - e.leg * 0.70710678;
        if (!behind(s, e.out_way, reach, from, way)) return false;
    }
    if (s.enter >= s.leave || s.leave <= 0.0) return false;

    // through the hollows of the chips, from one into the next
    t = max(s.enter, 0.0);
    normal = s.enter_normal;
    bool outside = s.enter > 0.0;
    float hollow = s.leave;             // for a start inside the stone: where the first one opens
    float3 hollow_normal = s.leave_normal;
    for (uint again = 0; again < 4; again++)
    {
        bool moved = false;
        for (uint i = 0; i < 12; i++)
        {
            Edge e = edgeOf(b, i);
            if (e.radius <= 0.0) continue;
            float3 to = from - e.scoop;
            float half_b = dot(to, way), root = half_b * half_b - dot(to, to) + e.radius * e.radius;
            if (root <= 0.0) continue;
            root = sqrt(root);
            float near = -half_b - root, far = -half_b + root;
            if (near <= t && t < far - 1e-6)
            {
                t = far;
                normal = -(to + way * far) / e.radius;
                moved = outside = true;
            }
            else if (near > 0.0 && near < hollow)
            {
                hollow = near;
                hollow_normal = -(to + way * near) / e.radius;
            }
        }
        if (!moved) break;
    }
    if (!outside) { t = hollow; normal = hollow_normal; }
    return t < s.leave || !outside;
}
