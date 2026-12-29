// Fast style prepasses for Way::Fast (runs at half & quarter resolution so 4K styles stay <= 3 ms):
//   GATHER_HALF : half-res borders + half-res MacroSample from full-res hits/shown/linear/share
//   EDGES_SEP   : 2-pass separable 1D Gaussian border filter at half-res -> FastEdges (replaces 11x11 2D loop)
//   MACRO_SEP   : 2-pass separable 1D bilateral macro surface filter at quarter-res -> MacroSample
import film;
import hit;
import piece;
#include "records.slang"
#include "shown.slang"

struct FastPrep
{
    uint2 full_size;
    uint2 half_size;
    uint2 qtr_size;
    float pixel;        // camera pixel_size(1.0, full_size.y)
    float detail_pixel; // camera pixel_size(1.0, 1920)
    float unit;         // full_size.y / 1920.0
    float focus;        // steady per-shot depth scale
    uint  objects;
    uint  _pad;
    uint4 spared;
};
ConstantBuffer<FastPrep> prep;

#if GATHER_HALF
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
float3 fastPrepUnpackOct16(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}
float4 fastPrepUnpackHalf4(uint2 p)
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
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
RWStructuredBuffer<Border> half_borders;
RWStructuredBuffer<MacroSample> half_macro;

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

struct Side { float3 place; float distance; float3 normal; uint object; uint row; uint at; };
Side side_of(uint at)
{
    FastHit fh = hits[at];
    float3 n = fh.distance >= 0.0 ? fastPrepUnpackOct16(fh.normal_oct) : float3(0.0, 0.0, 1.0);
    return { fh.place, fh.distance, n, fh.object, fh.row, at };
}

bool is_away(uint at) { return hits[at].row != NO_PIECE && distance(home_of_at(at), hits[at].place) > 0.05; }

void check_border(Side a, uint2 to, uint way, inout Border sum)
{
    if (any(to >= prep.full_size)) return;
    Side b = side_of(to.y * prep.full_size.x + to.x);
    bool sky_a = a.distance < 0.0, sky_b = b.distance < 0.0;
    if (sky_a && sky_b) return;
    bool a_near = sky_b || (!sky_a && a.distance <= b.distance);
    Side near = a_near ? a : b;
    if (near.object != 0 && any(prep.spared == near.object)) return;
    float jump = 1000.0, crease = 0.0;
    if (!sky_a && !sky_b)
    {
        float3 d = b.place - a.place;
        jump = min(abs(dot(a.normal, d)), abs(dot(b.normal, d)));
        crease = smoothstep(0.15, 0.45, 1.0 - dot(a.normal, b.normal));
    }
    // Half-res spacing is 2 full pixels, so scale jump threshold accordingly.
    // On the same mesh (`a.object == b.object`), require a genuine silhouette depth jump (6% of distance)
    // so grazing micro-ripples never emit false dark outline smudges.
    float pixel = 2.0 * prep.pixel * near.distance;
    float min_jump = (!sky_a && !sky_b && a.object == b.object) ? max(3.0 * pixel, 0.06 * near.distance) : 1.5 * pixel;
    float outline = smoothstep(min_jump, max(min_jump * 2.5, 5.0 * pixel), jump);
    float joint = a.row != b.row || a.object != b.object ? 1.0 - outline : 0.0;
    crease *= 1.0 - outline;
    if ((joint > 0.0 || crease > 0.0 || outline > 0.0) && !sky_a && !sky_b && is_away(near.at))
    {
        joint = crease = 0.0;
        outline *= smoothstep(0.6, 2.5, jump);
    }
    if (outline > 0.0 && near.row != NO_PIECE && is_away(near.at))
    {
        float3 size = restOf(near.row).full_size;
        outline *= lerp(0.30, 1.0, smoothstep(6.0, 22.0, max(size.x, max(size.y, size.z)) / pixel));
    }
    if (near.row != NO_PIECE && !sky_a && !sky_b && a.object == b.object)
    {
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
    if (any(id.xy >= prep.half_size)) return;
    uint2 fp = min(id.xy * 2u, prep.full_size - 1u);
    uint full_at = fp.y * prep.full_size.x + fp.x;
    uint half_at = id.y * prep.half_size.x + id.x;

    Side h = side_of(full_at);
    bool sky = h.distance < 0.0;

    Border b = { float2(0), float2(0), float2(0), 0, 0, float3(0), 0 };
    check_border(h, fp + uint2(2, 0), 0, b);
    check_border(h, fp + uint2(0, 2), 1, b);
    half_borders[half_at] = b;

    MacroSample m;
#if INK_GATHER
    // Ink look only: average ALL 4 full-res pixels in the 2x2 cell cleanly (median/majority depth rather than
    // nearest-depth `min_d`, so a single 1-px hanging rope or leaf pixel never hijacks 3 rock pixels behind it!).
    Side qhs[4];
    uint qats[4];
    int solid_cnt = 0;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        uint2 q = min(fp + uint2(i & 1u, i >> 1u), prep.full_size - 1u);
        qats[i] = q.y * prep.full_size.x + q.x;
        qhs[i] = side_of(qats[i]);
        if (qhs[i].distance >= 0.0) solid_cnt += 1;
    }

    if (solid_cnt == 0)
    {
        m = { float3(0), -1.0, float3(0), 0.0, light[full_at], 0u };
    }
    else
    {
        // Pick the solid sample with the most depth-compatible neighbors in the 2x2 cell (majority surface,
        // breaking ties by farthest/background mass when 1 stray foreground rope pixel overlaps 1+ rock pixels).
        uint best_i = 0u;
        int best_peers = -1;
        float best_d = -1.0;
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            if (qhs[i].distance < 0.0) continue;
            float dtol = max(0.11 * qhs[i].distance, 0.03 * prep.focus);
            int peers = 0;
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
            {
                if (qhs[j].distance >= 0.0 && abs(qhs[j].distance - qhs[i].distance) <= dtol * 1.6)
                    peers += 1;
            }
            if (peers > best_peers || (peers == best_peers && qhs[i].distance > best_d))
            {
                best_peers = peers;
                best_d = qhs[i].distance;
                best_i = i;
            }
        }
        Side seed_h = qhs[best_i];
        float d_tol_h = max(0.11 * seed_h.distance, 0.03 * prep.focus);
        float3 n_acc = float3(0.0);
        float3 a_acc = float3(0.0);
        float  s_acc = 0.0;
        float3 l_acc = float3(0.0);
        float  d_acc = 0.0;
        float  w_acc = 0.0;
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            if (qhs[i].distance < 0.0) continue;
            float dd = abs(qhs[i].distance - seed_h.distance) / d_tol_h;
            if (dd > 1.8) continue;
            float3 alb_lin = max(fastPrepUnpackHalf4(shown[qats[i]].colour_rough).xyz, float3(0.0));
            float3 alb = pow(saturate(alb_lin), 1.0 / 2.2);
            float w = exp(-2.0 * dd * dd);
            n_acc += w * normalize(qhs[i].normal + 1e-6);
            a_acc += w * alb;
            s_acc += w * share[qats[i]];
            l_acc += w * light[qats[i]];
            d_acc += w * qhs[i].distance;
            w_acc += w;
        }
        float inv_w = 1.0 / max(w_acc, 1e-5);
        float3 n_avg = length(n_acc) > 1e-5 ? normalize(n_acc) : normalize(seed_h.normal + 1e-6);
        m = { n_avg, d_acc * inv_w, a_acc * inv_w, s_acc * inv_w, l_acc * inv_w, seed_h.object };
    }
#else
    if (sky)
    {
        m = { float3(0), -1.0, float3(0), 0.0, light[full_at], 0u };
    }
    else
    {
        float3 alb_lin = max(fastPrepUnpackHalf4(shown[full_at].colour_rough).xyz, float3(0.0));
        float3 alb = pow(saturate(alb_lin), 1.0 / 2.2);
        m = { normalize(h.normal + 1e-6), h.distance, alb, share[full_at], light[full_at], h.object };
    }
#endif
    half_macro[half_at] = m;
}
#endif

#if EDGES_SEP
// Separable 1D Gaussian blur on half-res borders (replaces 11x11=121-tap 2D loop with 7+7=14 half-res taps!).
static const float NO_EDGE_VAL = 1000.0;

float from_line_fast(float2 found, float width)
{
    float g = length(found);
    if (g < 0.02) return NO_EDGE_VAL;
    return width * sqrt(2.0 * max(0.0, -log(g)));
}
float from_fine_line_fast(float2 found, float width)
{
    return from_line_fast(found * (1.0 - smoothstep(1.15, 1.7, length(found))), width);
}

StructuredBuffer<Border> borders_in;
#if AXIS == 0
RWStructuredBuffer<Border> borders_out;
#else
RWStructuredBuffer<FastEdges> edges_out;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= prep.half_size)) return;
    // Half-res width matches full-res `max(1.6 * unit, 0.8)` divided by 2.
    float width = max(0.8 * prep.unit, 0.55);
    int reach = clamp(int(ceil(2.4 * width)), 2, 4);
    float inv_2w2 = 0.5 / (width * width);

    float2 outline = float2(0.0), joint = float2(0.0), crease = float2(0.0);
    float jump = 0.0, depth = 0.0, sum = 0.0, crowd = 0.0, grid = 0.0, all_n = 0.0;
    float3 home = float3(0.0);

    for (int d = -reach; d <= reach; ++d)
    {
        int2 q = int2(id.xy) + (AXIS == 0 ? int2(d, 0) : int2(0, d));
        if (any(q < 0) || any(q >= int2(prep.half_size))) continue;
        all_n += 1.0;
        Border b = borders_in[uint(q.y) * prep.half_size.x + uint(q.x)];
        if (b.weight <= 0.0 && b.jump <= 0.0 && all(b.outline == 0.0) && all(b.joint == 0.0) && all(b.crease == 0.0)) continue;

        float fd = float(d);
        float k0 = exp(-fd * fd * inv_2w2);
        float k1 = exp(-(fd + 0.5) * (fd + 0.5) * inv_2w2);
        float2 k = AXIS == 0 ? float2(k1, k0) : float2(k0, k1);
        float w = 0.5 * (k0 + k1);

        outline += k * b.outline;
        joint   += k * b.joint;
        crease  += k * b.crease;
        jump    += w * b.jump;
        depth   += w * b.depth;
        home    += w * b.home;
        sum     += w * b.weight;
#if AXIS == 0
        // Stash 1D crowd/grid densities into unused sign-free accumulators? Better: compute crowd from outline/joint lengths in AXIS 1.
        crowd += length(b.outline);
        grid  += length(b.joint + b.crease);
#endif
    }

    uint out_at = id.y * prep.half_size.x + id.x;
#if AXIS == 0
    // Pack horizontal crowd/grid into nothing extra — approximate crowd/grid cleanly on vertical pass from blurred magnitudes.
    Border out_b = { outline, joint, crease, jump, depth, home, sum };
    borders_out[out_at] = out_b;
#else
    if (sum <= 0.0)
    {
        edges_out[out_at] = { NO_EDGE_VAL, NO_EDGE_VAL, NO_EDGE_VAL, 0, 0, 0, 1, 0, float3(0), 0 };
        return;
    }
    // Separable Gaussian normalization matches 2D `even = 1 / (2.50663 * width)` per axis, scaled back to 1920-row pixels.
    float norm = 1.0 / (2.50663 * width);
    float back = 2.0 / max(prep.unit, 1e-3);
    float2 o_n = outline * norm;
    float2 j_n = joint * norm;
    float2 c_n = crease * norm;
    float crowd_est = saturate(length(o_n) * 0.25);
    float grid_est  = saturate(length(j_n + c_n) * 0.25);
    edges_out[out_at] = {
        back * from_line_fast(o_n, width),
        back * from_fine_line_fast(j_n, width),
        back * from_fine_line_fast(c_n, width),
        crowd_est,
        grid_est,
        jump / sum,
        depth / sum,
        0.0,
        home / sum,
        0.0
    };
#endif
}
#endif

#if MACRO_SEP
// Separable 1D bilateral macro surface filter at quarter-res (~2.6% picture height, preserves 33-deg crests & 90-deg corners!).
// Contiguous integer quarter-res taps with a tapered Gaussian eliminate even/odd Nyquist checkerboard aliasing.
StructuredBuffer<MacroSample> macro_in;
RWStructuredBuffer<MacroSample> macro_out;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= prep.qtr_size)) return;
    float radius_q = clamp(0.026 * float(prep.qtr_size.y), 2.0, 14.0);
    int reach = clamp(int(round(radius_q)), 2, 12);
    float inv_win = 1.0 / float(reach + 1);
#if AXIS == 0
    uint2 src_size = prep.half_size;
    int2 center = min(int2(id.xy * 2u), int2(src_size) - 1);
#else
    uint2 src_size = prep.qtr_size;
    int2 center = int2(id.xy);
#endif
    uint out_at = id.y * prep.qtr_size.x + id.x;
#if AXIS == 0
    // Pre-average the 2x2 half-res neighborhood into m0 so quarter-res macro aligns cleanly and
    // never point-samples a single sub-ripple trough or rock facet.
    MacroSample m_seed = macro_in[uint(center.y) * src_size.x + uint(center.x)];
    if (m_seed.object == 0u || m_seed.depth < 0.0)
    {
        macro_out[out_at] = m_seed;
        return;
    }
    float3 n_seed = normalize(m_seed.normal + 1e-6);
    float d_tol0 = max(0.14 * m_seed.depth, 0.05 * prep.focus);
    float3 n0_acc = n_seed;
    float3 a0_acc = m_seed.albedo;
    float  s0_acc = m_seed.share;
    float3 l0_acc = m_seed.light;
    float  d0_acc = m_seed.depth;
    float  w0_acc = 1.0;
    [unroll]
    for (int dy0 = 0; dy0 <= 1; ++dy0)
    {
        [unroll]
        for (int dx0 = 0; dx0 <= 1; ++dx0)
        {
            if (dx0 == 0 && dy0 == 0) continue;
            int2 q0 = min(center + int2(dx0, dy0), int2(src_size) - 1);
            MacroSample mq0 = macro_in[uint(q0.y) * src_size.x + uint(q0.x)];
            if (mq0.object != m_seed.object || mq0.depth < 0.0) continue;
            float dd0 = abs(mq0.depth - m_seed.depth) / d_tol0;
            if (dd0 > 2.2) continue;
            float3 nq0 = normalize(mq0.normal + 1e-6);
            float w0 = smoothstep(0.35, 0.70, dot(n_seed, nq0)) * exp(-2.5 * dd0 * dd0);
            if (w0 <= 0.001) continue;
            n0_acc += w0 * nq0;
            a0_acc += w0 * mq0.albedo;
            s0_acc += w0 * mq0.share;
            l0_acc += w0 * mq0.light;
            d0_acc += w0 * mq0.depth;
            w0_acc += w0;
        }
    }
    float inv_w0 = 1.0 / w0_acc;
    MacroSample m0 = {
        length(n0_acc) > 1e-5 ? normalize(n0_acc) : n_seed,
        d0_acc * inv_w0,
        a0_acc * inv_w0,
        s0_acc * inv_w0,
        l0_acc * inv_w0,
        m_seed.object
    };
#else
    MacroSample m0 = macro_in[uint(center.y) * src_size.x + uint(center.x)];
    if (m0.object == 0u || m0.depth < 0.0)
    {
        macro_out[out_at] = m0;
        return;
    }
#endif

    float3 n0 = normalize(m0.normal + 1e-6);
    float3 a0 = m0.albedo;
    float depth_tol = max(0.14 * m0.depth, 0.05 * prep.focus);

    float3 n_sum = n0;
    float  s_sum = m0.share;
    float3 l_sum = m0.light;
    float  w_all = 1.0;

    float3 a_sum = a0;
    float  wa_all = 1.0;

    for (int k = -reach; k <= reach; ++k)
    {
        if (k == 0) continue;
#if AXIS == 0
        int2 q = clamp(center + int2(k * 2, 0), int2(0), int2(src_size) - 1);
#else
        int2 q = clamp(center + int2(0, k), int2(0), int2(src_size) - 1);
#endif
        MacroSample mq = macro_in[uint(q.y) * src_size.x + uint(q.x)];
        if (mq.object != m0.object || mq.depth < 0.0) continue;
        float dd = abs(mq.depth - m0.depth) / depth_tol;
        if (dd > 2.2) continue;

        float3 nq = normalize(mq.normal + 1e-6);
        float w_ang = smoothstep(0.42, 0.74, dot(n0, nq));
        if (w_ang <= 0.001) continue;

        float fk = float(k);
        float t = fk / radius_q;
        float tw = abs(fk) * inv_win;
        float win = max(1.0 - tw * tw, 0.0);
        float w_spatial = exp(-1.2 * t * t) * win;
        float w = w_ang * exp(-2.5 * dd * dd) * w_spatial;
        n_sum += w * nq;
        s_sum += w * mq.share;
        l_sum += w * mq.light;
        w_all += w;

        float w_col = smoothstep(1.15, 0.48, length(mq.albedo - a0));
        float wa = w * w_col;
        a_sum += wa * mq.albedo;
        wa_all += wa;
    }

    float n_len = length(n_sum);
    macro_out[out_at] = {
        n_len > 1e-5 ? n_sum / n_len : n0,
        m0.depth,
        a_sum / wa_all,
        s_sum / w_all,
        l_sum / w_all,
        m0.object
    };
}
#endif

#if INK_MACRO_SEP
// Broad depth-aware form smoother exclusively for built-in ink styles (quarter-res separable 2-pass).
// Averages jagged small rock facets across overlapping cladding pieces into monumental light/shadow planes
// while preserving depth silhouettes, material/accent boundaries, and 90-degree corners on bright architecture.
StructuredBuffer<MacroSample> macro_in;
RWStructuredBuffer<MacroSample> macro_out;

float ink_macro_luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
bool  ink_macro_is_red(float3 c)
{
    float mx = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float sat = (mx - mn) / max(mx, 1e-3);
    return sat > 0.35 && (c.r - max(c.g, c.b)) > 0.08;
}

bool  ink_macro_is_foliage(float3 c, float focus)
{
    if (focus <= 8.0) return false;
    float v = ink_macro_luma(c);
    return v <= 0.72 && !ink_macro_is_red(c) && (c.g - max(c.r, c.b)) > 0.06;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= prep.qtr_size)) return;
#if AXIS == 0
    uint2 src_size = prep.half_size;
    int2 center = min(int2(id.xy * 2u), int2(src_size) - 1);
#else
    uint2 src_size = prep.qtr_size;
    int2 center = int2(id.xy);
#endif
    uint out_at = id.y * prep.qtr_size.x + id.x;

#if AXIS == 0
    // Pick majority-depth solid sample among all 4 half-res taps (never letting 1 thin foreground rope hijack
    // 3 rock pixels behind it, and never dropping to sky unless all 4 taps are sky!).
    MacroSample taps[4];
    int solid4 = 0;
    [unroll]
    for (uint ti = 0u; ti < 4u; ++ti)
    {
        int2 qs = min(center + int2(int(ti & 1u), int(ti >> 1u)), int2(src_size) - 1);
        taps[ti] = macro_in[uint(qs.y) * src_size.x + uint(qs.x)];
        if (taps[ti].object != 0u && taps[ti].depth >= 0.0) solid4 += 1;
    }
    if (solid4 == 0)
    {
        macro_out[out_at] = taps[0];
        return;
    }
    uint best_ti = 0u;
    int best_p4 = -1;
    float best_d4 = -1.0;
    [unroll]
    for (uint ti = 0u; ti < 4u; ++ti)
    {
        if (taps[ti].object == 0u || taps[ti].depth < 0.0) continue;
        float dt4 = max(0.11 * taps[ti].depth, 0.03 * prep.focus);
        int peers = 0;
        [unroll]
        for (uint tj = 0u; tj < 4u; ++tj)
        {
            if (taps[tj].object != 0u && taps[tj].depth >= 0.0 && abs(taps[tj].depth - taps[ti].depth) <= dt4 * 1.6)
                peers += 1;
        }
        if (peers > best_p4 || (peers == best_p4 && taps[ti].depth > best_d4))
        {
            best_p4 = peers;
            best_d4 = taps[ti].depth;
            best_ti = ti;
        }
    }
    MacroSample m_seed = taps[best_ti];
    float3 n_seed = normalize(m_seed.normal + 1e-6);
    float a_seed_val = ink_macro_luma(m_seed.albedo);
    bool seed_dark = (a_seed_val <= 0.35 && !ink_macro_is_red(m_seed.albedo))
                  || ink_macro_is_foliage(m_seed.albedo, prep.focus);
    float d_tol0 = max(0.11 * m_seed.depth, 0.03 * prep.focus);

    float3 n0_acc = float3(0.0);
    float3 a0_acc = float3(0.0);
    float  s0_acc = 0.0;
    float3 l0_acc = float3(0.0);
    float  d0_acc = 0.0;
    float  w0_acc = 0.0;
    [unroll]
    for (int dy0 = 0; dy0 <= 1; ++dy0)
    {
        [unroll]
        for (int dx0 = 0; dx0 <= 1; ++dx0)
        {
            int2 q0 = min(center + int2(dx0, dy0), int2(src_size) - 1);
            MacroSample mq0 = macro_in[uint(q0.y) * src_size.x + uint(q0.x)];
            if (mq0.object == 0u || mq0.depth < 0.0) continue;
            float dd0 = abs(mq0.depth - m_seed.depth) / d_tol0;
            if (dd0 > 2.0) continue;
            if (!seed_dark && mq0.object != m_seed.object) continue;
            if (seed_dark && (ink_macro_is_red(mq0.albedo) || (ink_macro_luma(mq0.albedo) > 0.38 && !ink_macro_is_foliage(mq0.albedo, prep.focus)))) continue;
            float w_col0 = seed_dark
                ? smoothstep(0.55, 0.18, length(mq0.albedo - m_seed.albedo))
                : smoothstep(0.32, 0.12, length(mq0.albedo - m_seed.albedo));
            if (w_col0 <= 0.001) continue;
            float3 nq0 = normalize(mq0.normal + 1e-6);
            float w_ang0 = seed_dark
                ? 1.0
                : smoothstep(0.25, 0.58, dot(n_seed, nq0));
            float w0 = w_ang0 * w_col0 * exp(-2.5 * dd0 * dd0);
            if (w0 <= 0.001) continue;
            n0_acc += w0 * nq0;
            a0_acc += w0 * mq0.albedo;
            s0_acc += w0 * mq0.share;
            l0_acc += w0 * mq0.light;
            d0_acc += w0 * mq0.depth;
            w0_acc += w0;
        }
    }
    float inv_w0 = 1.0 / max(w0_acc, 1e-5);
    MacroSample m0 = {
        length(n0_acc) > 1e-5 ? normalize(n0_acc) : n_seed,
        w0_acc > 1e-4 ? d0_acc * inv_w0 : m_seed.depth,
        w0_acc > 1e-4 ? a0_acc * inv_w0 : m_seed.albedo,
        w0_acc > 1e-4 ? s0_acc * inv_w0 : m_seed.share,
        w0_acc > 1e-4 ? l0_acc * inv_w0 : m_seed.light,
        m_seed.object
    };
#else
    MacroSample m0 = macro_in[uint(center.y) * src_size.x + uint(center.x)];
    if (m0.object == 0u || m0.depth < 0.0)
    {
        macro_out[out_at] = m0;
        return;
    }
#endif

    float3 n0 = normalize(m0.normal + 1e-6);
    float3 a0 = m0.albedo;
    float a0_val = ink_macro_luma(a0);
    bool is_red = ink_macro_is_red(a0);
    bool is_dark = (a0_val <= 0.35 && !is_red) || ink_macro_is_foliage(a0, prep.focus);

    // World/depth-tied filter radius: larger on near rocks, steady in camera motion.
    float depth_scale = clamp(sqrt(prep.focus / max(m0.depth, 0.08 * prep.focus)), 0.55, 1.50);
    float base_frac = is_dark ? 0.044 : 0.024;
    float radius_q = clamp(base_frac * float(prep.qtr_size.y) * depth_scale, 3.0, 26.0);
    int reach = clamp(int(round(radius_q)), 3, 26);
    float inv_win = 1.0 / float(reach + 1);
    float depth_tol = max(0.11 * m0.depth, 0.03 * prep.focus);

    float3 n_sum = n0;
    float  d_sum = m0.depth;
    float  s_sum = m0.share;
    float3 l_sum = m0.light;
    float3 a_sum = a0;
    float  w_all = 1.0;

#if AXIS == 0
    // Step EVERY contiguous half-res pixel (never skipping every other column with `k * 2`, which caused
    // 12 Hz Nyquist even/odd aliasing on 2-px ropes, rock overhangs, and vines moving at 2 px/frame!).
    int h_reach = reach * 2;
    float h_rad = radius_q * 2.0;
    float h_inv_win = 1.0 / float(h_reach + 1);
    for (int k = -h_reach; k <= h_reach; ++k)
    {
        if (k == 0) continue;
        // Average both vertical rows (center.y and center.y + 1) of the 2x2 band for true 2D pre-filtering!
        int2 q = clamp(center + int2(k, 0), int2(0), int2(src_size) - 1);
        MacroSample mq = macro_in[uint(q.y) * src_size.x + uint(q.x)];
        int2 q_b = clamp(center + int2(k, 1), int2(0), int2(src_size) - 1);
        MacroSample mq_b = macro_in[uint(q_b.y) * src_size.x + uint(q_b.x)];
        if (mq.object == 0u || mq.depth < 0.0) mq = mq_b;
        else if (mq_b.object != 0u && mq_b.depth >= 0.0 && abs(mq_b.depth - mq.depth) <= depth_tol)
        {
            mq.normal = normalize(mq.normal + mq_b.normal + 1e-6);
            mq.depth  = 0.5 * (mq.depth + mq_b.depth);
            mq.albedo = 0.5 * (mq.albedo + mq_b.albedo);
            mq.share  = 0.5 * (mq.share + mq_b.share);
            mq.light  = 0.5 * (mq.light + mq_b.light);
        }
        if (mq.object == 0u || mq.depth < 0.0) continue;
        float dd = abs(mq.depth - m0.depth) / depth_tol;
        if (dd > 2.0) continue;

        if (!is_dark && mq.object != m0.object) continue;
        if (is_dark && (ink_macro_is_red(mq.albedo) || (ink_macro_luma(mq.albedo) > 0.38 && !ink_macro_is_foliage(mq.albedo, prep.focus)))) continue;

        float w_col = is_dark
            ? smoothstep(0.55, 0.18, length(mq.albedo - a0))
            : smoothstep(0.32, 0.12, length(mq.albedo - a0));
        if (w_col <= 0.001) continue;

        float3 nq = normalize(mq.normal + 1e-6);
        float w_ang = is_dark
            ? lerp(0.55, 1.0, smoothstep(-0.55, 0.35, dot(n0, nq)))
            : smoothstep(0.25, 0.58, dot(n0, nq));
        if (w_ang <= 0.001) continue;

        float fk = float(k);
        float t = fk / h_rad;
        float tw = abs(fk) * h_inv_win;
        float win = max(1.0 - tw * tw, 0.0);
        float w_spatial = exp(-1.25 * t * t) * win;
        float w = w_ang * w_col * exp(-2.5 * dd * dd) * w_spatial;

        n_sum += w * nq;
        d_sum += w * mq.depth;
        s_sum += w * mq.share;
        l_sum += w * mq.light;
        a_sum += w * mq.albedo;
        w_all += w;
    }
#else
    for (int k = -reach; k <= reach; ++k)
    {
        if (k == 0) continue;
        int2 q = clamp(center + int2(0, k), int2(0), int2(src_size) - 1);
        MacroSample mq = macro_in[uint(q.y) * src_size.x + uint(q.x)];
        if (mq.object == 0u || mq.depth < 0.0) continue;
        float dd = abs(mq.depth - m0.depth) / depth_tol;
        if (dd > 2.0) continue;

        if (!is_dark && mq.object != m0.object) continue;
        if (is_dark && (ink_macro_is_red(mq.albedo) || (ink_macro_luma(mq.albedo) > 0.38 && !ink_macro_is_foliage(mq.albedo, prep.focus)))) continue;

        float w_col = is_dark
            ? smoothstep(0.55, 0.18, length(mq.albedo - a0))
            : smoothstep(0.32, 0.12, length(mq.albedo - a0));
        if (w_col <= 0.001) continue;

        float3 nq = normalize(mq.normal + 1e-6);
        float w_ang = is_dark
            ? lerp(0.55, 1.0, smoothstep(-0.55, 0.35, dot(n0, nq)))
            : smoothstep(0.25, 0.58, dot(n0, nq));
        if (w_ang <= 0.001) continue;

        float fk = float(k);
        float t = fk / radius_q;
        float tw = abs(fk) * inv_win;
        float win = max(1.0 - tw * tw, 0.0);
        float w_spatial = exp(-1.25 * t * t) * win;
        float w = w_ang * w_col * exp(-2.5 * dd * dd) * w_spatial;

        n_sum += w * nq;
        d_sum += w * mq.depth;
        s_sum += w * mq.share;
        l_sum += w * mq.light;
        a_sum += w * mq.albedo;
        w_all += w;
    }
#endif

    float n_len = length(n_sum);
    macro_out[out_at] = {
        n_len > 1e-5 ? n_sum / n_len : n0,
        d_sum / w_all,
        a_sum / w_all,
        s_sum / w_all,
        l_sum / w_all,
        m0.object
    };
}
#endif
