// Adds one sample to what the last pass reads: the things in each pixel, and the borders between pixels.
// Borders are looked for in every sample and not in the finished picture. Their sum is a smooth number that follows an
// edge through the pixels, and it blurs with a moving stone; so a line drawn from it neither steps nor flickers.
import hit;
import piece;
#include "records.slang"
#include "shown.slang"

struct Gather { uint2 size; uint sample; float pixel; uint4 spared; float4 right; float4 middle; float4 up; uint objects; uint3 _pad; };
struct StyleNamed { uint object; uint family; uint slot; float snow; uint unlit; uint parts; uint mesh; };
ConstantBuffer<Gather> gather;
#if FAST_GBUF
struct FastHit
{
    float3 place;
    float distance;
    uint normal_oct;
    uint object;
    uint row;
    uint colour_packed;
};
struct FastShown
{
    uint2 colour_rough;
    uint2 glow_metal;
    uint normal_oct;
    uint mirror_chalk_lamp;
};
float3 fastGatherUnpackOct16(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}
float4 fastGatherUnpackHalf4(uint2 p)
{
    return float4(
        f16tof32(p.x & 0xffffu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xffffu),
        f16tof32(p.y >> 16u)
    );
}
StructuredBuffer<FastHit> hits;
#include "rest.slang"
StructuredBuffer<PieceNow> now;
StructuredBuffer<FastShown> shown;
#else
StructuredBuffer<Hit> hits;
#include "rest.slang"
StructuredBuffer<Shown> shown;
#endif
StructuredBuffer<StyleNamed> style_named;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
StructuredBuffer<Air2> fog;
RWStructuredBuffer<Cell> cells;
RWStructuredBuffer<Border> borders;
RWStructuredBuffer<Air2> fog_sum;

uint style_family(uint object)
{
    if (gather.objects == 0 || object == 0) return 0xffffffffu;
    uint low = 0, high = gather.objects;
    while (low < high)
    {
        uint mid = (low + high) / 2;
        if (style_named[mid].object < object) low = mid + 1; else high = mid;
    }
    StyleNamed n = style_named[min(low, gather.objects - 1)];
    return n.object == object ? n.family : 0xffffffffu;
}

// The place in the finished building, in metres: the same for all stones of a wall, and it flies with each stone.
#if FAST_GBUF
float3 home_of_at(uint at)
{
    FastHit h = hits[at];
    if (h.row == NO_PIECE) return h.place;
    PieceRest r = restOf(h.row);
    PieceNow n = now[pieceRow(h.row)];
#if COPY_BITS
    if (isInCopy(h.row))
    {
        CopyRest k = copy_rest[pieceRow(h.row)];
        PieceRest body = rest[storedRow(h.row)];
        float3 m_grown = n.size / max(rest[pieceRow(h.row)].full_size, float3(1e-8));
        float3 local_p = rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, h.place - n.place)) / max(m_grown, float3(1e-8)) - body.rest_place * k.scale);
        return r.rest_place + rotate(r.rest_turn, local_p);
    }
#endif
    float3 p = rotateBack(n.turn, h.place - pieceMiddle(r, n));
    float3 grown = n.size / max(r.full_size, float3(1e-8));
    return r.rest_place + rotate(r.rest_turn, p / max(grown, float3(1e-8)));
}
#else
float3 home_of(Hit h)
{
    if (h.row == NO_PIECE) return h.pattern_point;
    PieceRest r = restOf(h.row);
    return r.rest_place + rotate(r.rest_turn, r.anchor_place + rotate(r.anchor_turn, h.pattern_point));
}
float3 home_of_at(uint at) { return home_of(hits[at]); }
#endif

float3 way_there(uint2 pixel)
{
    float2 at = (float2(pixel) + 0.5) / float2(gather.size);
    return normalize(gather.middle.xyz + gather.right.xyz * (2.0 * at.x - 1.0) + gather.up.xyz * (1.0 - 2.0 * at.y));
}

// Only what a border needs of a hit: this runs for every sample.
struct Side { float3 place; float distance; float3 normal; uint object; uint row; uint at; };
Side side_of(uint at)
{
#if FAST_GBUF
    FastHit fh = hits[at];
    float3 n = fh.distance >= 0.0 ? fastGatherUnpackOct16(fh.normal_oct) : float3(0.0, 0.0, 1.0);
    return { fh.place, fh.distance, n, fh.object, fh.row, at };
#else
    return { hits[at].place, hits[at].distance, hits[at].normal, hits[at].object, hits[at].row, at };
#endif
}

// A piece on its way, or fallen: not where it belongs in the finished building.
bool is_away(uint at) { return hits[at].row != NO_PIECE && distance(home_of_at(at), hits[at].place) > 0.05; }

void border(Side a, uint2 to, uint way, inout Border sum)
{
    if (any(to >= gather.size)) return;
    Side b = side_of(to.y * gather.size.x + to.x);
    bool sky_a = a.distance < 0.0, sky_b = b.distance < 0.0;
    if (sky_a && sky_b) return;
    bool a_near = sky_b || (!sky_a && a.distance <= b.distance);
    Side near = a_near ? a : b;
    // falling snow and the like has no line, or each flake becomes a black dot
    if (near.object != 0 && any(gather.spared == near.object)) return;
    float jump = 1000.0, crease = 0.0;
    if (!sky_a && !sky_b)
    {
        // off the plane of the one and of the other: 0 along a wall seen from the side, however far the places are apart
        float3 d = b.place - a.place;
        jump = min(abs(dot(a.normal, d)), abs(dot(b.normal, d)));
        crease = smoothstep(0.15, 0.45, 1.0 - dot(a.normal, b.normal));
    }
    float pixel = gather.pixel * near.distance;
    float outline = smoothstep(1.5 * pixel, 5.0 * pixel, jump);
    float joint = a.row != b.row || a.object != b.object ? 1.0 - outline : 0.0;
    crease *= 1.0 - outline;
    if ((joint > 0.0 || crease > 0.0 || outline > 0.0) && !sky_a && !sky_b && is_away(near.at))
    {
        // stones in flight are drawn whole: no joints, and a line only where one flies well before the next
        joint = crease = 0.0;
        outline *= smoothstep(0.6, 2.5, jump);
    }
    if (outline > 0.0 && near.row != NO_PIECE && is_away(near.at))
    {
        // the smaller it looks, the thinner its line: many small full lines would close to a dark lump
        float3 size = restOf(near.row).full_size;
        outline *= lerp(0.30, 1.0, smoothstep(6.0, 22.0, max(size.x, max(size.y, size.z)) / pixel));
    }
    if (near.row != NO_PIECE && !sky_a && !sky_b && a.object == b.object)
    {
        // grass, thatch, leaves far away: no line between two of a kind, only around all of them
        float alone = drawn_alone(width_of(restOf(near.row).full_size) / pixel);
        outline *= alone; joint *= alone; crease *= alone;
    }
    float weight = outline + 0.05 * (joint + crease);
    if (weight <= 0.0) return;
    sum.outline[way] += outline;
    sum.joint[way] += joint;
    sum.crease[way] += crease;
    sum.jump += weight * log2(1.0 + jump);
    sum.depth += weight * near.distance;
    sum.home += weight * home_of_at(near.at);
    sum.weight += weight;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gather.size)) return;
    uint at = id.y * gather.size.x + id.x;
    bool fast_mode = gather.sample == 0xFFFFFFFFu;
    bool first = fast_mode || gather.sample == 0;
    Side h = side_of(at);
    bool sky = h.distance < 0.0;

    Air2 air = fast_mode ? Air2(sky ? 0.0 : 1.0, 0.0) : fog[at];
    if (!first) { air.clear += fog_sum[at].clear; air.light += fog_sum[at].light; }
    fog_sum[at] = air;

    // the sky is a thing as well; its home is the way there
    uint object = sky ? 0 : h.object, row = sky ? NO_PIECE : h.row;
    // In quick motion a pixel meets more pieces than it has room for. Those are added to their own kind, or to the last:
    // leaving them out would let chance decide which three are seen, and that is grain.
    uint place = PARTS, kind = PARTS;
    for (uint i = 0; i < PARTS && place == PARTS; i++)
    {
        uint to = PARTS * at + i;
        if (first || cells[to].count <= 0.0) { place = i; break; }
        if (cells[to].object != object) continue;
        if (cells[to].row == row) place = i; else if (kind == PARTS) kind = i;
    }
    if (place == PARTS) place = kind < PARTS ? kind : PARTS - 1;
    {
        uint to = PARTS * at + place;
        float count = first ? 0.0 : cells[to].count;
        Cell c;
        if (count > 0.0) c = cells[to];
        else
        {
#if FAST_GBUF
            uint seed = sky ? 0u : (h.row != NO_PIECE ? restOf(h.row).seed : h.object);
#else
            uint seed = sky ? 0u : hits[at].seed;
#endif
            c = { object, row, 0.0, seed, float3(0), 0, float3(0), 0, float3(0), 0, float3(0), 0 };
        }
        c.home += sky ? way_there(id.xy) : home_of_at(at);
        c.away += !sky && is_away(at) ? 1.0 : 0.0;
        c.share += share[at];
        c.normal += sky ? float3(0.0) : h.normal;
        c.depth += sky ? 1.0 : h.distance;
        c.light += light[at];
        c.count += 1.0;
        if (!sky)
        {
#if FAST_GBUF
            FastShown fs = shown[at];
            float4 cr = fastGatherUnpackHalf4(fs.colour_rough);
            float4 gm = fastGatherUnpackHalf4(fs.glow_metal);
            float mir_q = float(fs.mirror_chalk_lamp & 0xffu) / 255.0;
            float mirror = mir_q * mir_q;
            c.albedo += cr.xyz;
            if (style_family(object) == 2u) c.flags |= 1u;
            if (cr.w < 0.18 && mirror > 0.30) c.flags |= 2u;
            if (dot(gm.xyz, float3(0.333, 0.333, 0.334)) > 0.08) c.flags |= 4u;
#else
            Surface s = shown[at].surface;
            c.albedo += s.colour;
            if (style_family(object) == 2u) c.flags |= 1u;
            if (s.roughness < 0.18 && s.mirror > 0.30) c.flags |= 2u;
            if (dot(s.glow, float3(0.333, 0.333, 0.334)) > 0.08) c.flags |= 4u;
#endif
        }
        cells[to] = c;
    }
    if (first) for (uint i = 1; i < PARTS; i++) cells[PARTS * at + i].count = 0.0;

    Border b = { float2(0), float2(0), float2(0), 0, 0, float3(0), 0 };
    border(h, id.xy + uint2(1, 0), 0, b);
    border(h, id.xy + uint2(0, 1), 1, b);
    if (first) borders[at] = b;
    else if (b.weight > 0.0)
    {
        // most pixels lie on no border and end before this
        Border s = borders[at];
        s.outline += b.outline; s.joint += b.joint; s.crease += b.crease;
        s.jump += b.jump; s.depth += b.depth; s.home += b.home; s.weight += b.weight;
        borders[at] = s;
    }
}
