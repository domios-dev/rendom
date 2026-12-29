// What a last pass over the finished picture may read. The film's file writes `import finished;` and
//
//   float3 film_picture(uint2 pixel, FilmMoment moment);                     film.picture
//
// which gives the colour of the pixel as the numbers of a PNG, 0 to 1. Every function here takes any pixel, also one
// beside its own; outside the picture the nearest one answers. Nothing here traces.
module finished;
import film;
import hit;
import piece;
#include "records.slang"
#if FAST_STYLE
#include "shown.slang"
#endif

public struct PictureFrame
{
    public uint2 size;
    public float samples;
    public float pixel;        // size of a pixel one metre away, in a picture of 1920 rows
    public float4 right;       // of the camera; middle and up are the other two axes of the picture
    public float4 middle;
    public float4 up;
    public FilmMoment moment;
    public float time;         // seconds
    public uint4 spared;       // objects without a line, `film.picture_spared`; 0: none
    public float unit;         // pixels of this picture for one of a picture of 1920 rows
    public float4 sun;         // xyz: unit key light direction, w: 1 if scene has a key light else 0
    public float focus;        // steady per-shot depth scale in metres (initial camera target distance)
    public uint  objects;      // length of style_named in FAST_STYLE
    public uint2 half_size;    // half-res edge buffer size in FAST_STYLE
    public uint2 qtr_size;     // quarter-res macro buffer size in FAST_STYLE
    public uint2 _pad2;
    public float4 cam_pos;     // xyz: world camera position in metres
    public float4 wind;        // xyz: world wind velocity (m/s), w: turbulence
};
public ConstantBuffer<PictureFrame> picture;

StructuredBuffer<float3> finished_colour;
StructuredBuffer<float3> finished_linear;
StructuredBuffer<float> finished_share;
#include "rest.slang"

#if FAST_STYLE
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
float3 fastStyleUnpackOct16(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}
float4 fastStyleUnpackHalf4(uint2 p)
{
    return float4(
        f16tof32(p.x & 0xffffu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xffffu),
        f16tof32(p.y >> 16u)
    );
}
struct StyleNamed { uint object; uint family; uint slot; float snow; uint unlit; uint parts; uint mesh; };
StructuredBuffer<FastHit> fast_hits;
StructuredBuffer<FastShown> fast_shown;
StructuredBuffer<PieceNow> fast_now;
StructuredBuffer<StyleNamed> fast_named;
StructuredBuffer<FastEdges> fast_edges;
StructuredBuffer<MacroSample> fast_macro;
StructuredBuffer<float4> fast_air;

uint fast_style_family(uint object)
{
    if (picture.objects == 0 || object == 0) return 0xffffffffu;
    uint low = 0, high = picture.objects;
    while (low < high)
    {
        uint mid = (low + high) / 2;
        if (fast_named[mid].object < object) low = mid + 1; else high = mid;
    }
    StyleNamed n = fast_named[min(low, picture.objects - 1)];
    return n.object == object ? n.family : 0xffffffffu;
}

float3 fast_home_of(FastHit h)
{
    if (h.row == NO_PIECE) return h.place;
    PieceRest r = restOf(h.row);
    PieceNow n = fast_now[pieceRow(h.row)];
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
StructuredBuffer<Air2> fog_sum;
StructuredBuffer<Cell> cells;
StructuredBuffer<Border> borders;
#endif

public uint pictureIndex(int2 p)
{
    p = clamp(p, int2(0), int2(picture.size) - 1);
    return uint(p.y) * picture.size.x + uint(p.x);
}

public float3 pictureColour(int2 p) { return finished_colour[pictureIndex(p)]; }   // finished, 0 to 1 as in a PNG
public float3 pictureLight(int2 p) { return finished_linear[pictureIndex(p)]; }    // before tone curve and grain
public float pictureShare(int2 p) { return finished_share[pictureIndex(p)]; }      // 1 fully lit, 0 deep shadow or sky
#if FAST_STYLE
public float4 pictureAir(int2 p) { return fast_air[pictureIndex(p)]; } // rgb: in-scatter linear light, a: transmittance (1=clear, 0=opaque)
public float pictureClear(int2 p) { return saturate(fast_air[pictureIndex(p)].a); }
public float pictureFog(int2 p) { return dot(fast_air[pictureIndex(p)].rgb, float3(0.2126, 0.7152, 0.0722)); }
#else
public float pictureClear(int2 p) { return fog_sum[pictureIndex(p)].clear / picture.samples; }  // 1 no fog before it
public float pictureFog(int2 p) { return fog_sum[pictureIndex(p)].light / picture.samples; }    // light of the fog
public float4 pictureAir(int2 p) { float l = pictureFog(p); return float4(l, l, l, pictureClear(p)); }
#endif

// The way from the camera through a pixel, length 1.
public float3 pictureWay(float2 p)
{
    float2 at = (p + 0.5) / float2(picture.size);
    return normalize(picture.middle.xyz + picture.right.xyz * (2.0 * at.x - 1.0) + picture.up.xyz * (1.0 - 2.0 * at.y));
}

// One of the things seen in a pixel. At an edge there are several: style each one, and add them up by `cover`.
public struct Part
{
    public float cover;        // its share of the pixel; 0: there is none
    public uint object;        // OBJECT_<NAME>; 0 for the sky
    public uint piece;         // NO_PIECE for sky, planes and fields
    public uint seed;
    public uint row;
    public bool spared;        // the scene wants it bare: no line and no colour
    public float away;         // 1: its piece is not at its place in the building, but on its way or fallen
    public float3 home;        // its place in the finished building in metres. It flies with the piece. Sky: the way there
    public float3 normal;      // where it is now, in the world; 0 for the sky
    public float depth;        // metres from the camera; 1 for the sky
    public float share;        // 1 fully lit, 0 deep shadow
    public float3 light;       // linear, with fog
    public float3 albedo;      // linear surface albedo before lighting and fog; 0 for sky
    public bool water;         // true when the object uses material.water
    public bool mirror;        // true when the surface is mirror-smooth
    public bool emissive;      // true when the surface itself emits light (`surface.glow`)
};
public bool pictureSpared(uint object) { return object != 0 && any(picture.spared == object); }
#if FAST_STYLE
public static const uint PICTURE_PARTS = 1;
public Part picturePart(int2 p, uint which)
{
    if (which != 0) return { 0, 0, NO_PIECE, 0, NO_PIECE, false, 0, float3(0), float3(0), 1, 0, float3(0), float3(0), false, false, false };
    int2 cp = clamp(p, int2(0), int2(picture.size) - 1);
    uint at = uint(cp.y) * picture.size.x + uint(cp.x);
    FastHit h = fast_hits[at];
    bool sky = h.distance < 0.0;
    if (sky)
    {
        return { 1.0, 0u, NO_PIECE, 0u, NO_PIECE, false, 0.0, pictureWay(float2(cp)), float3(0.0), 1.0,
                 finished_share[at], finished_linear[at], float3(0.0), false, false, false };
    }
    float3 home = fast_home_of(h);
    float away = (h.row != NO_PIECE && distance(home, h.place) > 0.05) ? 1.0 : 0.0;
    FastShown fs = fast_shown[at];
    float4 cr = fastStyleUnpackHalf4(fs.colour_rough);
    float4 gm = fastStyleUnpackHalf4(fs.glow_metal);
    float mir_q = float(fs.mirror_chalk_lamp & 0xffu) / 255.0;
    float mirror = mir_q * mir_q;
    bool is_water = fast_style_family(h.object) == 2u;
    bool is_mirror = cr.w < 0.18 && mirror > 0.30;
    bool is_emissive = dot(gm.xyz, float3(0.333, 0.333, 0.334)) > 0.08;
    uint seed = h.row != NO_PIECE ? restOf(h.row).seed : h.object;
    return { 1.0, h.object, h.row == NO_PIECE ? NO_PIECE : restOf(h.row).id, seed, h.row, pictureSpared(h.object),
             away, home, fastStyleUnpackOct16(h.normal_oct), h.distance, finished_share[at], finished_linear[at],
             cr.xyz, is_water, is_mirror, is_emissive };
}
#else
public static const uint PICTURE_PARTS = PARTS;
public Part picturePart(int2 p, uint which)
{
    uint first = PARTS * pictureIndex(p);
    float all = 0.0;
    for (uint i = 0; i < PARTS; i++) all += cells[first + i].count;
    Cell c = cells[first + which];
    Part o;
    if (c.count <= 0.0) return { 0, 0, NO_PIECE, 0, NO_PIECE, false, 0, float3(0), float3(0), 1, 0, float3(0), float3(0), false, false, false };
    float one = 1.0 / c.count;
    float long = length(c.normal);
    o = { c.count / all, c.object, c.row == NO_PIECE ? NO_PIECE : restOf(c.row).id, c.seed, c.row, pictureSpared(c.object), c.away * one, c.home * one, long > 0.0 ? c.normal / long : float3(0.0),
          c.depth * one, c.share * one, c.light * one, c.albedo * one, (c.flags & 1u) != 0u, (c.flags & 2u) != 0u, (c.flags & 4u) != 0u };
    return o;
}
#endif

// The place in the pattern of the piece, with the offset of its own that the materials use.
public float3 picturePattern(Part part)
{
    if (part.row == NO_PIECE) return part.home;
    PieceRest r = restOf(part.row);
    float3 own = rotateBack(r.rest_turn, part.home - r.rest_place);
    return rotateBack(r.anchor_turn, own - r.anchor_place) + r.pattern_offset;
}

// The first thing met in a pixel, without the rest of it; and whether it is the sky, a plane or a field.
#if FAST_STYLE
public uint pictureObject(int2 p)
{
    FastHit h = fast_hits[pictureIndex(p)];
    return h.distance < 0.0 ? 0u : h.object;
}
public bool pictureFlat(int2 p) { return fast_hits[pictureIndex(p)].row == NO_PIECE; }
public float pictureAway(int2 p)
{
    FastHit h = fast_hits[pictureIndex(p)];
    if (h.distance < 0.0 || h.row == NO_PIECE) return 0.0;
    return distance(fast_home_of(h), h.place) > 0.05 ? 1.0 : 0.0;
}
#else
public uint pictureObject(int2 p) { return cells[PARTS * pictureIndex(p)].object; }
public bool pictureFlat(int2 p) { return cells[PARTS * pictureIndex(p)].row == NO_PIECE; }
public float pictureAway(int2 p) { Cell c = cells[PARTS * pictureIndex(p)]; return c.count > 0.0 ? c.away / c.count : 0.0; }
#endif

public struct Edges
{
    public float outline;      // pixels from the nearest outline, as of a picture of 1920 rows
    public float joint;        // the same from the border of two pieces that lie in one face
    public float crease;       // the same from a corner of a thing
    public float crowd;        // how many outlines run here for each pixel, 0 to 1: 0.1 is one line alone
    public float grid;         // the same for joints and corners
    public float jump;         // log2(1 + metres) from the near to the far side of the outline
    public float depth;        // metres to the near side
    public float3 home;        // the near side's place in the finished building
};
public static const float NO_EDGE = 1000.0;

#if !FAST_STYLE
float from_line(float2 found, float width)
{
    float g = length(found);
    if (g < 0.02) return NO_EDGE;
    return width * sqrt(2.0 * max(0.0, -log(g)));
}
float from_fine_line(float2 found, float width) { return from_line(found * (1.0 - smoothstep(1.15, 1.7, length(found))), width); }
#endif

// The lines near a pixel, up to about 4 pixels of a picture of 1920 rows away.
public Edges pictureEdges(int2 p)
{
#if FAST_STYLE
    int2 hp = clamp(p >> 1, int2(0), int2(picture.half_size) - 1);
    FastEdges fe = fast_edges[uint(hp.y) * picture.half_size.x + uint(hp.x)];
    return { fe.outline, fe.joint, fe.crease, fe.crowd, fe.grid, fe.jump, fe.depth, fe.home };
#else
    float width = max(1.6 * picture.unit, 0.8);
    int reach = int(ceil(2.6 * width));
    float2 outline = float2(0.0), joint = float2(0.0), crease = float2(0.0);
    float jump = 0.0, depth = 0.0, sum = 0.0, crowd = 0.0, grid = 0.0, all = 0.0;
    float3 home = float3(0.0);
    for (int y = -reach; y <= reach; y++)
        for (int x = -reach; x <= reach; x++)
        {
            int2 q = p + int2(x, y);
            if (any(q < 0) || any(q >= int2(picture.size))) continue;
            uint at = pictureIndex(q);
            all += 1.0;
            if (borders[at].weight <= 0.0) continue;
            Border b = borders[at];
            float kx = exp(-0.5 * ((x + 0.5) * (x + 0.5) + y * y) / (width * width));
            float ky = exp(-0.5 * (x * x + (y + 0.5) * (y + 0.5)) / (width * width));
            float2 k = float2(kx, ky);
            outline += k * b.outline;
            joint += k * b.joint;
            crease += k * b.crease;
            crowd += length(b.outline); grid += length(b.joint + b.crease);
            float w = 0.5 * (kx + ky);
            jump += w * b.jump; depth += w * b.depth; home += w * b.home; sum += w * b.weight;
        }
    float even = 1.0 / (2.50663 * width * picture.samples);
    if (sum <= 0.0) return { NO_EDGE, NO_EDGE, NO_EDGE, 0, 0, 0, 1, float3(0) };
    float back = 1.0 / picture.unit, near = 1.0 / (max(all, 1.0) * picture.samples);
    return { back * from_line(outline * even, width), back * from_fine_line(joint * even, width),
             back * from_fine_line(crease * even, width), crowd * near, grid * near, jump / sum, depth / sum, home / sum };
#endif
}

// Bilateral-smoothed macro surface (~2.6% picture height, edge-preserving across silhouettes, 33-deg crests, 90-deg corners).
// In FAST_STYLE this is a 4-tap bilateral upsample from the precomputed quarter-res separable pass!
public struct MacroInfo
{
    public float3 normal;
    public float share;
    public float3 light;
    public float3 albedo_srgb;
};

public MacroInfo pictureMacro(int2 p, Part part)
{
    float3 n0 = normalize(part.normal + 1e-6);
    float3 a0 = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);
    float depth_tol = max(0.14 * part.depth, 0.05 * picture.focus);

#if FAST_STYLE
    float2 qf = (float2(p) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(qf));
    float2 f = saturate(qf - float2(base));

    // Tiny safety fallback prevents quarter-res cell corners from snapping back to raw full-res
    // normals/shadows whenever one neighbor is rejected, while still falling back if all 4 miss.
    float3 n_sum = n0 * 1e-4;
    float  s_sum = part.share * 1e-4;
    float3 l_sum = part.light * 1e-4;
    float  w_all = 1e-4;
    float3 a_sum = a0 * 1e-4;
    float  wa_all = 1e-4;

    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx)
        {
            int2 qp = clamp(base + int2(dx, dy), int2(0), int2(picture.qtr_size) - 1);
            MacroSample ms = fast_macro[uint(qp.y) * picture.qtr_size.x + uint(qp.x)];
            if (ms.object != part.object || ms.depth < 0.0) continue;
            float dd = abs(ms.depth - part.depth) / depth_tol;
            if (dd > 2.2) continue;
            float3 nq = normalize(ms.normal + 1e-6);
            float w_ang = smoothstep(0.42, 0.74, dot(n0, nq));
            if (w_ang <= 0.001) continue;
            float wb = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
            float w = wb * w_ang * exp(-2.5 * dd * dd);
            n_sum += w * nq;
            s_sum += w * ms.share;
            l_sum += w * ms.light;
            w_all += w;
            float w_col = smoothstep(1.15, 0.48, length(ms.albedo - a0));
            float wa = w * w_col;
            a_sum += wa * ms.albedo;
            wa_all += wa;
        }
    }
    float n_len = length(n_sum);
    float3 n_macro = n_len > 1e-5 ? n_sum / n_len : n0;
    float  s_macro = s_sum / w_all;
    float3 l_macro = l_sum / w_all;

    float3 a_macro_srgb = a_sum / wa_all;
    float3 a_macro_lin  = max(pow(saturate(a_macro_srgb), 2.2), float3(0.05));
    float3 a_pix_lin    = max(part.albedo, float3(0.05));

    // Decide shadow/light step borders at FULL RESOLUTION (5-tap depth/normal-guided cross in L1 cache)
    // so cast shadows on ground & walls never show 4x4 quarter-res square blocks, while fine relief
    // ripples or bump-mapped surfaces (where geometric or shaded normal diverges from n_macro) smoothly
    // use prefiltered macro share & light. Normalize `l_full` by `a_macro_lin / a_pix_lin` so small
    // per-pixel albedo stains never leak into irradiance!
    float  s_full = part.share;
    float3 l_full = part.light * (a_macro_lin / a_pix_lin);
    float  wf_all = 1.0;
    float  n_cross_var = 0.0;
    float  n_cross_cnt = 0.0;
    static const int2 CROSS4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    [unroll]
    for (uint ci = 0; ci < 4; ++ci)
    {
        uint qat = pictureIndex(p + CROSS4[ci]);
        FastHit qh = fast_hits[qat];
        if (qh.distance < 0.0 || qh.object != part.object) continue;
        if (abs(qh.distance - part.depth) > depth_tol) continue;
        float3 qn = fastStyleUnpackOct16(qh.normal_oct);
        float nd = dot(n0, qn);
        n_cross_var += saturate(1.0 - nd);
        n_cross_cnt += 1.0;
        float w_f = 0.65 * smoothstep(0.65, 0.92, nd);
        if (w_f <= 0.001) continue;
        float3 qa_lin = max(fastStyleUnpackHalf4(fast_shown[qat].colour_rough).xyz, float3(0.05));
        s_full += w_f * finished_share[qat];
        l_full += w_f * (finished_linear[qat] * (a_macro_lin / qa_lin));
        wf_all += w_f;
    }
    s_full /= wf_all;
    l_full /= wf_all;

    float3 n_bump = fastStyleUnpackOct16(fast_shown[pictureIndex(p)].normal_oct);
    float bump_dev = saturate(1.0 - dot(n0, n_bump));
    float avg_cross = n_cross_cnt > 0.0 ? (n_cross_var / n_cross_cnt) : 0.0;
    float relief_dev = max(max(saturate(1.0 - dot(n0, n_macro)), avg_cross * 2.5), bump_dev);
    float macro_mix = smoothstep(0.0004, 0.0030, relief_dev);
    float  s_out = lerp(s_full, s_macro, macro_mix);
    float3 l_out = lerp(l_full, l_macro, macro_mix);
    return { n_macro, s_out, l_out, a_macro_srgb };
#else
    static const float2 MDISC[16] = {
        float2(0.177, 0.0), float2(-0.226, 0.207), float2(0.035, -0.394), float2(0.284, 0.371), float2(-0.522, -0.093),
        float2(0.495, -0.315), float2(-0.166, 0.615), float2(-0.316, -0.607), float2(0.688, 0.25), float2(-0.712, 0.294),
        float2(0.343, -0.734), float2(0.254, 0.809), float2(-0.764, -0.443), float2(0.897, -0.197), float2(-0.547, 0.779),
        float2(-0.126, -0.976) };
    float3 n_sum = n0;
    float  s_sum = part.share;
    float3 l_sum = part.light;
    float  w_all = 1.0;
    float3 a_sum = a0;
    float  wa_all = 1.0;
    float radius = clamp(0.026 * float(picture.size.y), 6.0, 50.0);
    for (uint i = 0; i < 16; ++i)
    {
        int2 q = p + int2(round(MDISC[i] * radius));
        Part other = picturePart(q, 0);
        if (other.cover <= 0.0 || other.object != part.object) continue;
        if (part.away > 0.5 && other.row != part.row) continue;
        if (abs(other.depth - part.depth) > depth_tol) continue;
        float3 nq = normalize(other.normal + 1e-6);
        float w_ang = smoothstep(0.42, 0.74, dot(n0, nq));
        if (w_ang <= 0.001) continue;
        float r2 = dot(MDISC[i], MDISC[i]);
        float w = other.cover * w_ang * exp(-1.4 * r2);
        n_sum += w * nq;
        s_sum += w * other.share;
        l_sum += w * other.light;
        w_all += w;
        float3 aq = pow(saturate(max(other.albedo, float3(0.0))), 1.0 / 2.2);
        float w_col = smoothstep(1.15, 0.48, length(aq - a0));
        float wa = w * w_col;
        a_sum += wa * aq;
        wa_all += wa;
    }
    float n_len = length(n_sum);
    return { n_len > 1e-5 ? n_sum / n_len : n0, s_sum / w_all, l_sum / w_all, a_sum / wa_all };
#endif
}

// Broad depth-aware form sample exclusively for ink styles: smooths jagged rock facets into
// coherent macro planes without snapping back to per-facet normals, and returns smooth envelope depth.
public struct InkMacroInfo
{
    public float3 normal;
    public float  share;
    public float3 light;
    public float3 albedo_srgb;
    public float  depth;
};

public InkMacroInfo pictureInkMacro(int2 p, Part part)
{
    float3 n0 = normalize(part.normal + 1e-6);
    float3 a0 = pow(saturate(max(part.albedo, float3(0.0))), 1.0 / 2.2);
    float a0_val = dot(a0, float3(0.2126, 0.7152, 0.0722));
    float a0_max = max(a0.r, max(a0.g, a0.b));
    float a0_min = min(a0.r, min(a0.g, a0.b));
    bool is_red = ((a0_max - a0_min) / max(a0_max, 1e-3)) > 0.35 && (a0.r - max(a0.g, a0.b)) > 0.08;
    bool is_foliage = (picture.focus > 8.0) && !is_red && (a0_val <= 0.72) && ((a0.g - max(a0.r, a0.b)) > 0.06);
    bool is_dark = (a0_val <= 0.35 && !is_red) || is_foliage;
    float depth_tol = max(0.11 * part.depth, 0.03 * picture.focus);

#if FAST_STYLE
    float2 qf = (float2(p) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(qf));
    float2 f = saturate(qf - float2(base));

    float3 n_sum = n0 * 1e-4;
    float  s_sum = part.share * 1e-4;
    float3 l_sum = part.light * 1e-4;
    float3 a_sum = a0 * 1e-4;
    float  d_sum = part.depth * 1e-4;
    float  w_all = 1e-4;

    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx)
        {
            int2 qp = clamp(base + int2(dx, dy), int2(0), int2(picture.qtr_size) - 1);
            MacroSample ms = fast_macro[uint(qp.y) * picture.qtr_size.x + uint(qp.x)];
            if (ms.object == 0u || ms.depth < 0.0) continue;
            if (!is_dark && ms.object != part.object) continue;
            float dd = abs(ms.depth - part.depth) / depth_tol;
            if (dd > 2.2) continue;
            float w_col = is_dark
                ? smoothstep(0.58, 0.18, length(ms.albedo - a0))
                : smoothstep(0.36, 0.14, length(ms.albedo - a0));
            if (w_col <= 0.001) continue;
            float3 nq = normalize(ms.normal + 1e-6);
            float w_ang = is_dark
                ? 1.0
                : smoothstep(0.25, 0.58, dot(n0, nq));
            if (w_ang <= 0.001) continue;
            float wb = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
            float w = wb * w_ang * w_col * exp(-2.2 * dd * dd);
            n_sum += w * nq;
            s_sum += w * ms.share;
            l_sum += w * ms.light;
            a_sum += w * ms.albedo;
            d_sum += w * ms.depth;
            w_all += w;
        }
    }
    // Thin dark foliage/rock tips (e.g. pine crowns against sky) whose 2x2 quarter-res footprint hit sky:
    // inherit the nearest dark macro mass sample in 3x3 quarter-res instead of snapping back to raw micro-normals.
    if (is_dark && w_all < 0.05)
    {
        int2 qc = clamp(int2(round(qf)), int2(0), int2(picture.qtr_size) - 1);
        [unroll]
        for (int dy3 = -1; dy3 <= 1; ++dy3)
        {
            [unroll]
            for (int dx3 = -1; dx3 <= 1; ++dx3)
            {
                int2 qp = clamp(qc + int2(dx3, dy3), int2(0), int2(picture.qtr_size) - 1);
                MacroSample ms = fast_macro[uint(qp.y) * picture.qtr_size.x + uint(qp.x)];
                if (ms.object == 0u || ms.depth < 0.0) continue;
                float dd = abs(ms.depth - part.depth) / (depth_tol * 1.5);
                if (dd > 2.2) continue;
                float w_col = is_dark
                ? smoothstep(0.58, 0.18, length(ms.albedo - a0))
                : smoothstep(0.36, 0.14, length(ms.albedo - a0));
                if (w_col <= 0.001) continue;
                float w = w_col * exp(-1.5 * dd * dd);
                n_sum += w * normalize(ms.normal + 1e-6);
                s_sum += w * ms.share;
                l_sum += w * ms.light;
                a_sum += w * ms.albedo;
                d_sum += w * ms.depth;
                w_all += w;
            }
        }
    }
    float n_len = length(n_sum);
    float3 n_macro = n_len > 1e-5 ? n_sum / n_len : n0;
    float  s_macro = s_sum / w_all;
    float3 l_macro = l_sum / w_all;
    float3 a_macro_srgb = a_sum / w_all;
    float  d_macro = d_sum / w_all;

    // On bright architectural/flat surfaces (floors, walls, chairs, balls), keep crisp full-res cast shadow borders.
    // On dark rock, keep the smooth broad-form macro shadow so small rock facets never scatter camouflage patches.
    if (!is_dark)
    {
        float3 a_macro_lin = max(pow(saturate(a_macro_srgb), 2.2), float3(0.05));
        float3 a_pix_lin   = max(part.albedo, float3(0.05));
        float  s_full = part.share;
        float3 l_full = part.light * (a_macro_lin / a_pix_lin);
        float  wf_all = 1.0;
        float  n_cross_var = 0.0;
        float  n_cross_cnt = 0.0;
        static const int2 CROSS4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (uint ci = 0; ci < 4; ++ci)
        {
            uint qat = pictureIndex(p + CROSS4[ci]);
            FastHit qh = fast_hits[qat];
            if (qh.distance < 0.0 || qh.object != part.object) continue;
            if (abs(qh.distance - part.depth) > depth_tol) continue;
            float3 qn = fastStyleUnpackOct16(qh.normal_oct);
            float nd = dot(n0, qn);
            n_cross_var += saturate(1.0 - nd);
            n_cross_cnt += 1.0;
            float w_f = 0.65 * smoothstep(0.65, 0.92, nd);
            if (w_f <= 0.001) continue;
            float3 qa_lin = max(fastStyleUnpackHalf4(fast_shown[qat].colour_rough).xyz, float3(0.05));
            s_full += w_f * finished_share[qat];
            l_full += w_f * (finished_linear[qat] * (a_macro_lin / qa_lin));
            wf_all += w_f;
        }
        s_full /= wf_all;
        l_full /= wf_all;
        float3 n_bump = fastStyleUnpackOct16(fast_shown[pictureIndex(p)].normal_oct);
        float bump_dev = saturate(1.0 - dot(n0, n_bump));
        float avg_cross = n_cross_cnt > 0.0 ? (n_cross_var / n_cross_cnt) : 0.0;
        float relief_dev = max(max(saturate(1.0 - dot(n0, n_macro)), avg_cross * 2.5), bump_dev);
        float macro_mix = smoothstep(0.0004, 0.0030, relief_dev);
        s_macro = lerp(s_full, s_macro, macro_mix);
        l_macro = lerp(l_full, l_macro, macro_mix);
    }
    return { n_macro, s_macro, l_macro, a_macro_srgb, d_macro };
#else
    static const float2 IMDISC[16] = {
        float2(0.177, 0.0), float2(-0.226, 0.207), float2(0.035, -0.394), float2(0.284, 0.371), float2(-0.522, -0.093),
        float2(0.495, -0.315), float2(-0.166, 0.615), float2(-0.316, -0.607), float2(0.688, 0.25), float2(-0.712, 0.294),
        float2(0.343, -0.734), float2(0.254, 0.809), float2(-0.764, -0.443), float2(0.897, -0.197), float2(-0.547, 0.779),
        float2(-0.126, -0.976) };
    float3 n_sum = n0;
    float  s_sum = part.share;
    float3 l_sum = part.light;
    float3 a_sum = a0;
    float  d_sum = part.depth;
    float  w_all = 1.0;
    float depth_scale = clamp(sqrt(picture.focus / max(part.depth, 0.08 * picture.focus)), 0.55, 1.50);
    float radius = clamp((is_dark ? 0.036 : 0.024) * float(picture.size.y) * depth_scale, 8.0, 72.0);
    for (uint i = 0; i < 16; ++i)
    {
        int2 q = p + int2(round(IMDISC[i] * radius));
        Part other = picturePart(q, 0);
        if (other.cover <= 0.0 || other.object == 0u) continue;
        if (!is_dark && other.object != part.object) continue;
        if (part.away > 0.5 && other.row != part.row) continue;
        float dd = abs(other.depth - part.depth) / depth_tol;
        if (dd > 2.0) continue;
        float3 aq = pow(saturate(max(other.albedo, float3(0.0))), 1.0 / 2.2);
        float w_col = smoothstep(0.32, 0.12, length(aq - a0));
        if (w_col <= 0.001) continue;
        float3 nq = normalize(other.normal + 1e-6);
        float w_ang = is_dark
            ? smoothstep(-0.20, 0.25, dot(n0, nq))
            : smoothstep(0.25, 0.58, dot(n0, nq));
        if (w_ang <= 0.001) continue;
        float r2 = dot(IMDISC[i], IMDISC[i]);
        float w = other.cover * w_ang * w_col * exp(-1.4 * r2 - 2.0 * dd * dd);
        n_sum += w * nq;
        s_sum += w * other.share;
        l_sum += w * other.light;
        a_sum += w * aq;
        d_sum += w * other.depth;
        w_all += w;
    }
    float n_len = length(n_sum);
    return { n_len > 1e-5 ? n_sum / n_len : n0, s_sum / w_all, l_sum / w_all, a_sum / w_all, d_sum / w_all };
#endif
}

#if FAST_STYLE
// Full-resolution silhouette (and optional 90-deg indoor crease) probe for ink outlines (avoids 2x2 half-res blocks).
public bool pictureInkSilhouette(int2 p, Part part, float radius_px, bool check_crease)
{
    if (part.object == 0u || part.water || part.spared) return false;
    float px_m = max(picture.pixel * picture.unit * part.depth, 1e-4);
    float min_jump = max(3.0 * px_m, 0.06 * part.depth);
    int r = clamp(int(round(radius_px)), 1, 3);
    float3 n0 = normalize(part.normal + 1e-6);
    static const int2 DIR8[8] = {
        int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
        int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
    };
    [unroll]
    for (uint i = 0; i < 8; ++i)
    {
        int2 q = p + DIR8[i] * r;
        uint qat = pictureIndex(q);
        FastHit qh = fast_hits[qat];
        if (qh.distance < 0.0) return true;
        if (qh.object != part.object && qh.distance > part.depth + min_jump * 0.5) return true;
        if (qh.object == part.object && qh.distance > part.depth + min_jump) return true;
        if (check_crease && i < 4 && qh.object == part.object && abs(qh.distance - part.depth) < min_jump)
        {
            float3 qn = fastStyleUnpackOct16(qh.normal_oct);
            if (dot(n0, qn) < 0.35) return true;
        }
    }
    return false;
}
#endif
