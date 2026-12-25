// The shape of one cut block: rounded edges, broken corners, and the relief of the stone carried out in full.
// A renderer that draws plain boxes takes only `block_edge` and `block_normal`; the light then sees the same block.
#ifndef RENDOM_BLOCK
#define RENDOM_BLOCK
#include "rendom/shading/stone.slang"

// Metres from a point on the surface to the nearest edge. p: from the middle of the block. size: its full size.
float block_edge(float3 p, float3 size)
{
    float3 q = 0.5 * size - abs(p);
    float least = min(q.x, min(q.y, q.z)), most = max(q.x, max(q.y, q.z));
    return max(0.0, q.x + q.y + q.z - least - most);
}

// Distance to the block without relief, in metres; negative inside. point: pattern point plus offset of p, as for `stone`.
float block_shape(float3 p, float3 size, float3 point, uint seed, Stone s)
{
    float3 q = abs(p) - 0.5 * size;
    float r = min(s.bevel, 0.5 * min(size.x, min(size.y, size.z)));
    float d = length(max(q + r, 0.0)) + min(max(q.x, max(q.y, q.z)) + r, 0.0) - r;
    float none;
    uint3 side = uint3(p > 0.0);
    for (uint i = 0; i < 3; i++)
    {
        uint a = (i + 1) % 3, b = (i + 2) % 3;
        float corner = (q[a] + q[b]) * 0.70710678;
        if (corner + s.chip_depth * 1.3 <= d) continue;
        if (piece_random(seed, 40 + i * 4 + side[a] * 2 + side[b]) >= s.chip_share) continue;
        // a break comes and goes along the edge and is made of facets itself
        float where = smoothstep(-0.05, 0.45, smooth_noise(point / s.chip_size, 301).height);
        // the facets reach 1.74 at most, taken as 2: often that alone says that this break stays away
        if (where <= 0.0 || corner + s.chip_depth * where * 1.7 <= d) continue;
        float cut = where * (1.0 + 0.35 * facets(point, s.chip_size * 0.45, 14.0, 0.0, 0.0, 311, none).height);
        d = max(d, corner + s.chip_depth * cut);
    }
    return d;
}

// Distance to the block with relief. `sets` as in `stone_relief`: 3 are enough for the outline.
// The relief makes it steeper than a true distance: go 0.7 of it at a time.
float block_distance(float3 p, float3 size, float3 point, float pixel, uint seed, Stone s, int sets)
{
    float d = block_shape(p, size, point, seed, s), reach = stone_reach(s), split;
    return d > 2.0 * reach ? d - reach : d - stone_relief(point, pixel, seed, s, sets, split).height;
}

// The normal of the block without relief, as `stone` wants it. It also rounds the edges of a plain box.
float3 block_normal(float3 p, float3 size, float3 point, float pixel, uint seed, Stone s)
{
    float e = max(0.0004, 0.5 * pixel);
    static const float3 WAYS[4] = { float3(1, -1, -1), float3(-1, -1, 1), float3(-1, 1, -1), float3(1, 1, 1) };
    float3 n = float3(0.0);
    for (uint i = 0; i < 4; i++) n += WAYS[i] * block_shape(p + WAYS[i] * e, size, point + WAYS[i] * e, seed, s);
    if (dot(n, n) > 1e-4 * e * e) return normalize(n);
    // A block thinner than the steps to its sides looks the same from all four: then the nearest side counts.
    float3 q = abs(p) - 0.5 * size;
    uint near = q.x >= q.y && q.x >= q.z ? 0 : q.y >= q.z ? 1 : 2;
    float3 side = float3(0.0);
    side[near] = p[near] < 0.0 ? -1.0 : 1.0;
    return side;
}
#endif
