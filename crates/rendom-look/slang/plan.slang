// Which parts of the picture take samples after the first ones, and when calm tiles may stop.
// Flat tones keep the first samples alone (0 extra); edges, outlines, soft shadows and noisy tiles take up to the
// requested sample count, with neighbours included so thin moving things do not crawl or vanish. The remaining rounds
// pack active tiles densely from the start and leave empty slots once calm tiles are done, so a frame drawn alone is
// bit-identical to one in a row.
#include "tiles.slang"
struct Plan { uint2 size; uint2 tile; uint first; uint rounds; uint round; uint base_extra; uint max_extra; float focus; };
ConstantBuffer<Plan> plan;

// How many extra samples a tile with mark m wants (0 for calm, base_extra at m=1, up to max_extra at worst edges/noise).
uint wish(float m)
{
    if (m <= 0.0) return 0;
    return uint(clamp(round(m * float(plan.base_extra)), 0.0, float(plan.max_extra)));
}

#if NOISE
// Marks each tile in [0, 1]: 0 for a calm flat tone, 1 for an edge, outline, soft shadow or noisy place.
#include "rendom/shading/post.slang"
StructuredBuffer<float2> moments;
StructuredBuffer<float3> sum;
StructuredBuffer<float> share_sum;
StructuredBuffer<uint4> marks;
StructuredBuffer<Post> post;
RWStructuredBuffer<float> noise;

// Grain in the dark disturbs more than the same grain in a bright reflection.
static const float DARK_COUNTS = 1.6;

float shown(float bright) { return encode(tone_curve(float3(max(bright, 0.0)), post[0])).g; }
float3 shown3(float3 rgb) { return encode(tone_curve(max(rgb, float3(0.0)), post[0])); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    float all = 0.0, bright = 0.0, n = float(plan.first);
    float edge_geo = 0.0, edge_shadow = 0.0, max_tone = 0.0, max_sh = 0.0, max_spread = 0.0;
    for (uint y = 0; y < plan.tile.y; y++)
        for (uint x = 0; x < plan.tile.x; x++)
        {
            uint2 p = id.xy * plan.tile + uint2(x, y);
            uint idx = p.y * plan.size.x + p.x;
            float2 s = moments[idx] / n;
            float error = sqrt(max(s.y - s.x * s.x, 0.0) / max(n - 1.0, 1.0));
            float seen = 0.5 * (shown(s.x + error) - shown(s.x - error));
            all += seen * seen;
            float3 c = shown3(sum[idx] / n);
            bright += c.g;
            uint4 m = marks[idx];
            bool hit_flip = (m.w & 1u) != 0;
            if ((m.w & 2u) != 0) edge_shadow = 1.0;
            float spread = float(m.w >> 16) * (255.0 / 16384.0);
            max_spread = max(max_spread, spread);
            if (hit_flip) edge_geo = max(edge_geo, lerp(0.35, 1.5, saturate((spread - 3.0) / 24.0)));
            float sh = share_sum[idx] / n;
            float3 np = m.x != 0 ? unpack_normal(m.y) : float3(0.0);

            // Check right and bottom neighbours (crosses tile borders too).
            uint2 nbrs[2] = { uint2(min(p.x + 1, plan.size.x - 1), p.y), uint2(p.x, min(p.y + 1, plan.size.y - 1)) };
            for (uint k = 0; k < 2; k++)
            {
                uint qidx = nbrs[k].y * plan.size.x + nbrs[k].x;
                uint4 mq = marks[qidx];
                float3 cq = shown3(sum[qidx] / n);
                float3 dc = abs(c - cq);
                float dt = max(dc.r, max(dc.g, dc.b)) * 255.0;
                max_tone = max(max_tone, dt);
                if (m.x != mq.x)
                {
                    // Every object/sky silhouette gets a floor; high-contrast silhouettes get extra samples to stop crawl.
                    edge_geo = max(edge_geo, lerp(0.25, 1.5, saturate((dt - 3.0) / 40.0)));
                }
                else if (m.x != 0)
                {
                    if (dt > 6.0)
                    {
                        float nd = dot(np, unpack_normal(mq.y));
                        edge_geo = max(edge_geo, smoothstep(0.86, 0.68, nd) * lerp(0.25, 1.0, saturate((dt - 6.0) / 18.0)));
                    }
                    max_sh = max(max_sh, abs(sh - share_sum[qidx] / n));
                }
            }
        }
    float pixels = float(plan.tile.x * plan.tile.y);
    float dark = lerp(DARK_COUNTS, 1.0, smoothstep(0.08, 0.3, bright / pixels));
    float noise_rms = sqrt(all / pixels * n) * 255.0 * dark;
    float edge_tone = saturate((max_tone - 7.5) / 16.5) + 0.5 * saturate((max_tone - 26.0) / 44.0);
    float edge_sh = max(edge_shadow * lerp(0.85, 1.5, saturate((max_spread - 3.0) / 16.0)), saturate((max_sh - 0.08) / 0.16));
    float edge_noise = max(
        saturate((noise_rms - 1.4) / 4.2) + 0.5 * saturate((noise_rms - 5.0) / 8.0),
        saturate((max_spread - 10.0) / 20.0) + 0.5 * saturate((max_spread - 26.0) / 34.0)
    );
    float mark = max(max(edge_geo, edge_tone), max(edge_sh, edge_noise));
    // `focus` 0: all alike (1.0); `focus` 1: full early stop with worst-edge boost
    noise[id.y * tiles.x + id.x] = lerp(1.0, mark, plan.focus);
}
#endif

#if AROUND
// Neighbours count too: a thin pole, scarf or moving outline near a tile border must never be missed.
StructuredBuffer<float> noise;
RWStructuredBuffer<float> wanted;

static const float NEIGHBOR_WEIGHT = 0.25;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    float most = noise[id.y * tiles.x + id.x];
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            if (x == 0 && y == 0) continue;
            int2 p = clamp(int2(id.xy) + int2(x, y), int2(0), int2(tiles) - 1);
            float nv = noise[p.y * tiles.x + p.x];
            // High-contrast/penumbra tiles (>1.0) give neighbours a slightly stronger guard so moving outlines/shadows stay clean.
            float w = nv > 1.0 ? 0.35 : NEIGHBOR_WEIGHT;
            most = max(most, w * nv);
        }
    wanted[id.y * tiles.x + id.x] = most;
}
#endif

#if ROWS
// The wishes of each row of tiles, in whole extra samples.
StructuredBuffer<float> wanted;
RWStructuredBuffer<uint> rows;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (id.x >= tiles.y) return;
    uint sum = 0;
    for (uint x = 0; x < tiles.x; x++) sum += wish(wanted[id.x * tiles.x + x]);
    rows[id.x] = sum;
}
#endif

#if BEFORE
// The wishes of all rows before each row; the last number is the sum of all.
StructuredBuffer<uint> rows;
RWStructuredBuffer<uint> rows_before;

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    uint count = plan.size.y / plan.tile.y, sum = 0;
    for (uint y = 0; y < count; y++) { rows_before[y] = sum; sum += rows[y]; }
    rows_before[count] = sum;
}
#endif

#if STARTS
// The first place of each tile in the line of all extra samples. When calm tiles leave room, total work is
// strictly below capacity so later rounds end early with empty slots.
StructuredBuffer<float> wanted;
StructuredBuffer<uint> rows_before;
RWStructuredBuffer<uint> starts;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (id.x >= tiles.y) return;
    uint capacity = tiles.x * tiles.y * plan.rounds;
    uint all = rows_before[tiles.y], sum = rows_before[id.x];
    if (all <= capacity)
    {
        for (uint x = 0; x < tiles.x; x++)
        {
            uint i = id.x * tiles.x + x;
            starts[i] = sum;
            sum += wish(wanted[i]);
        }
        if (id.x == tiles.y - 1) starts[tiles.x * tiles.y] = all;
    }
    else
    {
        float share = float(capacity) / float(max(all, 1));
        for (uint x = 0; x < tiles.x; x++)
        {
            uint i = id.x * tiles.x + x;
            starts[i] = min(uint(float(sum) * share), capacity);
            sum += wish(wanted[i]);
        }
        if (id.x == tiles.y - 1) starts[tiles.x * tiles.y] = capacity;
    }
}
#endif

#if SLOTS
// Which tile and which of its samples each place of this round draws, or EMPTY_SLOT when active work is done.
StructuredBuffer<uint> starts;
RWStructuredBuffer<uint2> slots;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    uint total_tiles = tiles.x * tiles.y;
    uint slot = id.y * tiles.x + id.x;
    uint total_work = starts[total_tiles];
    uint active_rounds = active_rounds_of(total_work, total_tiles);
    if (plan.round >= active_rounds)
    {
        slots[slot] = uint2(EMPTY_SLOT, 0);
        return;
    }
    uint at = slot * active_rounds + plan.round;
    if (at >= total_work)
    {
        slots[slot] = uint2(EMPTY_SLOT, 0);
        return;
    }
    // the last tile that starts at or before this place
    uint low = 0, high = total_tiles;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        if (starts[middle] <= at) low = middle; else high = middle;
    }
    slots[slot] = uint2(low, plan.first + at - starts[low]);
}
#endif
