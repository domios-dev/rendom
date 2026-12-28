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
StructuredBuffer<Hit> hits;
#include "rest.slang"
StructuredBuffer<Shown> shown;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
RWStructuredBuffer<Border> half_borders;
RWStructuredBuffer<MacroSample> half_macro;

float3 home_of(Hit h)
{
    if (h.row == NO_PIECE) return h.pattern_point;
    PieceRest r = restOf(h.row);
    return r.rest_place + rotate(r.rest_turn, r.anchor_place + rotate(r.anchor_turn, h.pattern_point));
}

struct Side { float3 place; float distance; float3 normal; uint object; uint row; uint at; };
Side side_of(uint at)
{
    return { hits[at].place, hits[at].distance, hits[at].normal, hits[at].object, hits[at].row, at };
}

bool is_away(uint at) { return hits[at].row != NO_PIECE && distance(home_of(hits[at]), hits[at].place) > 0.05; }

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
    float pixel = 2.0 * prep.pixel * near.distance;
    float outline = smoothstep(1.5 * pixel, 5.0 * pixel, jump);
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
    sum.home += weight * home_of(hits[near.at]);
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
    if (sky)
    {
        m = { float3(0), -1.0, float3(0), 0.0, light[full_at], 0u };
    }
    else
    {
        // 2x2 full-res pre-filter averages sub-ripple micro-bumps (e.g. 16 cm sand ripples) before quarter-res macro,
        // eliminating Nyquist Moire dark stripes while keeping 90-deg edges and silhouettes crisp.
        float3 n0 = normalize(h.normal + 1e-6);
        float depth_tol = max(0.14 * h.distance, 0.05 * prep.focus);
        float3 n_acc = n0;
        float3 a_acc = max(shown[full_at].surface.colour, float3(0.0));
        float3 l_acc = light[full_at];
        float  s_acc = share[full_at];
        float  w_acc = 1.0;

        [unroll]
        for (uint dy = 0; dy <= 1; ++dy)
        {
            [unroll]
            for (uint dx = 0; dx <= 1; ++dx)
            {
                if (dx == 0 && dy == 0) continue;
                uint2 qp = min(fp + uint2(dx, dy), prep.full_size - 1u);
                uint qat = qp.y * prep.full_size.x + qp.x;
                Hit qh = hits[qat];
                if (qh.distance < 0.0 || qh.object != h.object) continue;
                if (abs(qh.distance - h.distance) > depth_tol) continue;
                float3 nq = normalize(qh.normal + 1e-6);
                float w = smoothstep(0.25, 0.65, dot(n0, nq));
                if (w <= 0.001) continue;
                n_acc += w * nq;
                a_acc += w * max(shown[qat].surface.colour, float3(0.0));
                l_acc += w * light[qat];
                s_acc += w * share[qat];
                w_acc += w;
            }
        }
        float inv_w = 1.0 / w_acc;
        float3 alb = pow(saturate(a_acc * inv_w), 1.0 / 2.2);
        float n_len = length(n_acc);
        m = { n_len > 1e-5 ? n_acc / n_len : n0, h.distance, alb, s_acc * inv_w, l_acc * inv_w, h.object };
    }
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
StructuredBuffer<MacroSample> macro_in;
RWStructuredBuffer<MacroSample> macro_out;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= prep.qtr_size)) return;
#if AXIS == 0
    uint2 src_size = prep.half_size;
    int2 center = min(int2(id.xy * 2u), int2(src_size) - 1);
    float radius = clamp(0.026 * float(src_size.y), 3.0, 28.0);
#else
    uint2 src_size = prep.qtr_size;
    int2 center = int2(id.xy);
    float radius = clamp(0.026 * float(src_size.y), 2.0, 14.0);
#endif
    MacroSample m0 = macro_in[uint(center.y) * src_size.x + uint(center.x)];
    uint out_at = id.y * prep.qtr_size.x + id.x;
    if (m0.object == 0u || m0.depth < 0.0)
    {
        macro_out[out_at] = m0;
        return;
    }

    float3 n0 = normalize(m0.normal + 1e-6);
    float3 a0 = m0.albedo;
    float depth_tol = max(0.14 * m0.depth, 0.05 * prep.focus);

    float3 n_sum = n0;
    float  s_sum = m0.share;
    float3 l_sum = m0.light;
    float  w_all = 1.0;

    float3 a_sum = a0;
    float  wa_all = 1.0;

    float step_px = max(radius * 0.25, 1.0);
    for (int k = -4; k <= 4; ++k)
    {
        if (k == 0) continue;
        int off = int(round(float(k) * step_px));
        int2 q = clamp(center + (AXIS == 0 ? int2(off, 0) : int2(0, off)), int2(0), int2(src_size) - 1);
        MacroSample mq = macro_in[uint(q.y) * src_size.x + uint(q.x)];
        if (mq.object != m0.object || mq.depth < 0.0) continue;
        if (abs(mq.depth - m0.depth) > depth_tol) continue;

        float3 nq = normalize(mq.normal + 1e-6);
        float w_ang = smoothstep(0.42, 0.74, dot(n0, nq));
        if (w_ang <= 0.001) continue;

        float t = float(k) * 0.25;
        float w = w_ang * exp(-1.4 * t * t);
        n_sum += w * nq;
        s_sum += w * mq.share;
        l_sum += w * mq.light;
        w_all += w;

        float w_col = smoothstep(0.72, 0.25, length(mq.albedo - a0));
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
