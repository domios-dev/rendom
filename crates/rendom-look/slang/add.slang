// Adds the light of one round. Rounds come in the order 0, 1, 2 ... In the first ones every pixel has one sample; in
// the others plan.slang decides, and then each pixel looks up where its samples were drawn.
import hit;
#include "tiles.slang"
struct Add { uint2 size; uint2 tile; uint sample; uint samples; uint first; float softens; uint calms; uint shafts; };
ConstantBuffer<Add> add;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float> share_sum;
// for calm.slang, only with `calms`: the light that came by way of a mirror
StructuredBuffer<float4> front;
RWStructuredBuffer<float4> mirrored;

// for shade.slang, only with `shafts`
StructuredBuffer<float4> hidden_light;
RWStructuredBuffer<float4> hidden_sum;
StructuredBuffer<float> shone_light;
RWStructuredBuffer<float> shone_sum;

void add_mirrored(uint at, uint from)
{
    if (add.calms != 0 && front[from].w > 0.0) mirrored[at] += float4(max(light[from] - front[from].rgb, 0.0), front[from].w);
}
#if SOFTENS
// for soften.slang: its light, the colour it falls on, and where the face is
StructuredBuffer<float3> bounced;
StructuredBuffer<float4> dull;
StructuredBuffer<Hit> hits;             // of the camera's rays
RWStructuredBuffer<float3> bounced_sum;
RWStructuredBuffer<float4> tint;
RWStructuredBuffer<float3> place_sum;
RWStructuredBuffer<float3> normal_sum;

void add_dull(uint at, uint from)
{
    if (all(dull[from].rgb == 0.0)) return;
    bounced_sum[at] += bounced[from];
    tint[at] += float4(dull[from].rgb, 1.0);
    place_sum[at] += hits[from].place;
    normal_sum[at] += hits[from].normal;
}
#elif MARKS
StructuredBuffer<Hit> hits;             // of the camera's rays
#endif
#if PLANNED
StructuredBuffer<uint> starts;
RWStructuredBuffer<float2> moments;     // the sum of the brightness, and of its square
#else
RWStructuredBuffer<float2> moments;     // the sum of the brightness, and of its square
#if MARKS
RWStructuredBuffer<uint4> marks;        // object+1 (0=sky), packed normal, sample-0 share bits, flags | max_spread<<16
#endif
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= add.size)) return;
    uint at = id.y * add.size.x + id.x;
#if PLANNED
    uint2 tiles = add.size / add.tile;
    uint total_tiles = tiles.x * tiles.y;
    uint total_work = starts[total_tiles];
    uint active_rounds = active_rounds_of(total_work, total_tiles);
    uint round = add.sample - add.first;
    uint tile = tile_at(id.xy, add.size, add.tile);
    uint start = starts[tile], end = starts[tile + 1];
    if (round < active_rounds && start < end)
    {
        for (uint i = start + (round + active_rounds - start % active_rounds) % active_rounds; i < end; i += active_rounds)
        {
            uint2 p = pixel_in(i / active_rounds, id.xy, add.size, add.tile);
            uint from = p.y * add.size.x + p.x;
            float3 c = light[from], rough = c;
#if SOFTENS
            rough -= bounced[from] * (0.7 * add.softens);
#endif
            float b = max(rough.r, max(rough.g, rough.b));
            sum[at] += c;
            moments[at] += float2(b, b * b);
            share_sum[at] += share[from];
            add_mirrored(at, from);
            if (add.shafts != 0) { hidden_sum[at] += hidden_light[from]; shone_sum[at] += shone_light[from]; }
#if SOFTENS
            add_dull(at, from);
#endif
        }
    }
    if (add.sample + 1 == add.samples)
    {
        // now every pixel holds the sum of as many samples again
        float same = float(add.samples) / float(add.first + end - start);
        sum[at] *= same;
        moments[at] *= same;
        share_sum[at] *= same;
        if (add.calms != 0) mirrored[at] *= same;
        if (add.shafts != 0) { hidden_sum[at] *= same; shone_sum[at] *= same; }
#if SOFTENS
        bounced_sum[at] *= same;
        tint[at] *= same;
        place_sum[at] *= same;
        normal_sum[at] *= same;
#endif
    }
#else
    float3 c = light[at], rough = c;
#if SOFTENS
    rough -= bounced[at] * (0.7 * add.softens);
#endif
#if MARKS
    {
        Hit h = hits[at];
        uint obj = h.distance < 0.0 ? 0u : (h.object + 1u);
        if (add.sample == 0)
        {
            uint norm = h.distance < 0.0 ? 0u : pack_normal(h.normal);
            marks[at] = uint4(obj, norm, asuint(share[at]), 0u);
        }
        else
        {
            uint4 prev = marks[at];
            uint flags = prev.w & 0xffffu;
            if (obj != prev.x) flags |= 1u;
            if (abs(share[at] - asfloat(prev.z)) > 0.10) flags |= 2u;
            float inv_n = 1.0 / float(add.sample);
            float3 prev_s = sum[at] * inv_n;
#if SOFTENS
            prev_s -= (bounced_sum[at] * inv_n) * (0.7 * add.softens);
#endif
            float3 diff = abs(sqrt(max(rough, 0.0)) - sqrt(max(prev_s, 0.0)));
            float spread = max(diff.r, max(diff.g, diff.b));
            uint q = uint(clamp(spread * 16384.0, 0.0, 65535.0));
            uint old_q = prev.w >> 16;
            marks[at].w = flags | (max(old_q, q) << 16);
        }
    }
#endif
#if SOFTENS
    if (add.sample == 0) { bounced_sum[at] = float3(0.0); tint[at] = float4(0.0); place_sum[at] = float3(0.0); normal_sum[at] = float3(0.0); }
    add_dull(at, at);
#endif
    if (add.calms != 0 && add.sample == 0) mirrored[at] = float4(0.0);
    add_mirrored(at, at);
    if (add.shafts != 0)
    {
        hidden_sum[at] = (add.sample == 0 ? float4(0.0) : hidden_sum[at]) + hidden_light[at];
        shone_sum[at] = (add.sample == 0 ? 0.0 : shone_sum[at]) + shone_light[at];
    }
    float b = max(rough.r, max(rough.g, rough.b));
    bool begin = add.sample == 0;
    sum[at] = (begin ? float3(0.0) : sum[at]) + c;
    share_sum[at] = (begin ? 0.0 : share_sum[at]) + share[at];
    moments[at] = (begin ? float2(0.0) : moments[at]) + float2(b, b * b);
#endif
}
