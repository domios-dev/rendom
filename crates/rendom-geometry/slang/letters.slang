// Words as one solid body, cut out of a sheet by a layer of distances, with rounded edges.
// Included by world.slang, and only when a film has letters. rendom-letters writes the layer and shows how it is read.

struct Letters
{
    uint first;          // of its numbers in `letter_grid`
    uint2 size;          // of the grid
    float bevel;         // metres
    float4 bounds;       // of the grid: left, bottom, right, top
    float4 ink;          // the part of it that fills the box of the piece
};

StructuredBuffer<Letters> letters;
StructuredBuffer<float4> letter_grid;     // rows from the top: three distances that keep corners, and the true one

static const uint LETTER_STEPS = 160;

bool isLetters(uint shape) { return shape >> 31 != 0; }

// The words in the box of a piece. Its x is the way they are read, its z is up, and they are read from -y.
struct Word
{
    Letters layer;
    float3 half_size;
    float2 into;         // from metres in the box to those of the layer
    float2 middle;
    float grown;         // metres in the box for one in the layer, the shorter side
    float bevel;
};

Word wordOf(uint shape, float3 size)
{
    Word w;
    w.layer = letters[shape & 0x7fffffffu];
    w.half_size = 0.5 * size;
    float4 ink = w.layer.ink;
    w.into = (ink.zw - ink.xy) / size.xz;
    w.middle = 0.5 * (ink.xy + ink.zw);
    w.grown = 1.0 / max(w.into.x, w.into.y);
    w.bevel = min(w.layer.bevel, 0.85 * w.half_size.y);
    return w;
}

float4 layerAt(Letters l, float2 p)
{
    float2 most = float2(l.size) - 1.0;
    float2 u = float2(p.x - l.bounds.x, l.bounds.w - p.y) / (l.bounds.zw - l.bounds.xy) * float2(l.size) - 0.5;
    u = clamp(u, 0.0, most);
    uint2 a = uint2(u), b = min(a + 1, l.size - 1);
    float2 f = u - float2(a);
    uint top = l.first + a.y * l.size.x, low = l.first + b.y * l.size.x;
    return lerp(lerp(letter_grid[top + a.x], letter_grid[top + b.x], f.x),
                lerp(letter_grid[low + a.x], letter_grid[low + b.x], f.x), f.y);
}

// Metres of the layer to the outline, below 0 in a letter. `DistanceLayer::sample_sharp` does the same: near the outline
// the middle one of three distances, whose corners stay sharp, farther away the true one.
float outlineAt(Letters l, float2 p)
{
    float4 s = layerAt(l, p);
    float2 cells = (l.bounds.zw - l.bounds.xy) / float2(l.size);
    float cell = max(cells.x, cells.y);
    float sharp = max(min(s.x, s.y), min(max(s.x, s.y), s.z));
    return lerp(sharp, s.w, saturate((abs(s.w) - 1.4 * cell) / (0.8 * cell)));
}

// How far a place in the box is from the outline and from the two faces, when the body is made smaller by its bevel.
float2 insetAt(Word w, float3 p)
{
    return float2(outlineAt(w.layer, p.xz * w.into + w.middle) * w.grown + w.bevel, abs(p.y) - w.half_size.y + w.bevel);
}

float wordDistance(Word w, float3 p)
{
    float2 d = insetAt(w, p);
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - w.bevel;
}

float3 wordNormal(Word w, float3 p)
{
    float2 d = insetAt(w, p);
    float side = p.y < 0.0 ? -1.0 : 1.0;
    // on the bevel something of both, else of the nearer one
    float2 share = w.bevel > 0.0 && all(d > 0.0) ? d : d.x > d.y ? float2(1, 0) : float2(0, 1);
    if (share.x <= 0.0) return float3(0.0, side, 0.0);
    float2 at = p.xz * w.into + w.middle;
    float2 h = 0.5 * (w.layer.bounds.zw - w.layer.bounds.xy) / float2(w.layer.size);
    float2 way = float2(outlineAt(w.layer, at + float2(h.x, 0)) - outlineAt(w.layer, at - float2(h.x, 0)),
                        outlineAt(w.layer, at + float2(0, h.y)) - outlineAt(w.layer, at - float2(0, h.y))) / h * w.into;
    float size = length(way);
    if (size < 1e-6) return float3(0.0, side, 0.0);
    way *= share.x / size;
    return normalize(float3(way.x, side * share.y, way.y));
}

struct Written
{
    bool asked;          // the ray came into the box
    bool hit;
    bool ran_out;
    bool leaves;         // it started in a letter and comes out here
    float t;
    float3 normal;
};

// `known`: the ray goes on from a hit on these very words, `inside` them or out of them.
Written meetWord(Word w, float3 from, float3 way, float most, float travelled, float pixel, bool known, bool inside)
{
    Written m = { false, false, false, false, 0.0, float3(0.0) };
    float3 safe = select(abs(way) < 1e-9, float3(1e-9), way);
    float3 a = (-w.half_size - from) / safe, b = (w.half_size - from) / safe;
    float3 near = min(a, b), far = max(a, b);
    float enter = max(near.x, max(near.y, near.z)), leave = min(far.x, min(far.y, far.z));
    float t = max(enter, 0.0), end = min(leave, most);
    if (t >= end) return m;
    m.asked = true;
    float d = wordDistance(w, from + way * t);
    // the front of a letter is the box itself; whoever goes on from there has met it
    if (!known && enter > 0.0 && d <= 1e-5) m.hit = true;
    m.leaves = !m.hit && (known ? inside : d < 0.0);
    float side = m.leaves ? -1.0 : 1.0, before = t, last = max(side * d, 0.0);
    // Whoever starts on the skin has to pass it before it counts. A hit is a change of the sign, so none is seen where
    // nothing was passed. A ray that skims along a face has a long way in small steps, so they grow.
    for (uint i = 0; !m.hit && t < end; i++)
    {
        if (i == LETTER_STEPS) { m.ran_out = true; break; }
        before = t;
        last = max(side * d, 0.0);
        float fine = max(3e-5, 0.1 * pixel * (travelled + t)) * max(1.0, 0.01 * float(i * i));
        t = min(t + max(0.9 * last, fine), end);
        d = wordDistance(w, from + way * t);
        if (side * d >= 0.0) continue;
        for (uint k = 0; k < 12; k++)
        {
            float middle = 0.5 * (before + t), there = wordDistance(w, from + way * middle);
            if (side * there < 0.0) { t = middle; d = there; } else { before = middle; last = side * there; }
        }
        t = before + (t - before) * last / max(last - side * d, 1e-12);
        m.hit = true;
    }
    // the way out of a letter may be the box itself
    if (m.leaves && !m.hit && !m.ran_out && end == leave) { m.hit = true; t = leave; }
    m.t = t;
    if (m.hit) m.normal = wordNormal(w, from + way * t);
    return m;
}
