#include "fog.slang"
#include "shaft_columns.slang"

RWStructuredBuffer<ShaftColumn> shaft_output;

#if SHAFT_FILTER
StructuredBuffer<ShaftColumn> shaft_input;

ShaftColumn filter_column(ShaftColumn center, uint2 pixel, uint2 size)
{
    uint count = size.x * size.y;
    float4 ends = lerp(center.range.x, center.range.y, float4(0.0625, 0.25, 0.5625, 1.0));
    float4 sum = float4(0.0);
    float weights = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; dy++)
        [unroll]
        for (int dx = -1; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(int2(pixel) + int2(dx, dy), int2(0), int2(size) - 1));
            ShaftColumn other = shaft_column_at(shaft_input, p.y * size.x + p.x, count, center.range.z);
            float spatial = dx == 0 && dy == 0 ? 2.0 : 1.0;
            float w = spatial * shaft_depth_weight(center.range.z, other.range.z);
            sum += w * float4(shaft_at(other, ends.x), shaft_at(other, ends.y),
                              shaft_at(other, ends.z), shaft_at(other, ends.w));
            weights += w;
        }
    center.blocked = sum / weights;
    return center;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = shaft_size();
    if (any(id.xy >= size)) return;
    uint at = id.y * size.x + id.x;
    uint count = size.x * size.y;
    ShaftColumn far = shaft_input[at];
    shaft_output[at] = filter_column(far, id.xy, size);
    if (far.range.w < far.range.z)
        shaft_output[at + count] = filter_column(shaft_input[at + count], id.xy, size);
}
#else
#include "fast_shadows.slang"
#if FILM_AIR
#include "film_air.slang"
#endif

StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<LookStage> stage;

// Void-and-cluster ranks on an 8 by 8 torus. Reflect each tile by a fixed
// hash to avoid repeating the same phase at regular screen coordinates.
static const uint SHAFT_PHASE[64] = {
    13u, 61u, 28u, 47u, 10u, 24u, 38u, 50u,
    42u,  7u, 16u, 59u, 32u, 52u,  8u, 20u,
    54u, 33u, 40u, 22u,  4u, 43u, 57u, 30u,
    17u, 49u,  3u, 55u, 35u, 12u, 26u,  1u,
    62u, 11u, 27u, 46u, 18u, 60u, 48u, 36u,
    41u, 31u, 58u,  9u, 39u,  5u, 21u, 14u,
     6u, 19u, 44u, 23u, 53u, 29u, 45u, 56u,
    34u, 51u,  0u, 37u, 15u, 63u,  2u, 25u
};

float shaft_phase(uint2 pixel)
{
    uint turn = hash(pixel.x / 8u, pixel.y / 8u);
    uint2 p = pixel & 7u;
    if ((turn & 1u) != 0u) p.x = 7u - p.x;
    if ((turn & 2u) != 0u) p.y = 7u - p.y;
    if ((turn & 4u) != 0u) p = p.yx;
    return (float(SHAFT_PHASE[p.y * 8u + p.x]) + 0.5) / 64.0;
}

float shaft_limit(uint at, float far)
{
    float d = hits[at].distance;
    return d >= 0.0 ? min(d, far) : far;
}

ShaftColumn integrate_shaft(LookStage st, Ray ray, float limit, float near, float phase, uint steps)
{
    Fog f = st.fog;
    float start = 0.0, end = limit;
    float top = fog_top(f);
    if (ray.way.z > 1e-6) end = min(end, (top - ray.from.z) / ray.way.z);
    else if (ray.way.z < -1e-6) start = max(start, (top - ray.from.z) / ray.way.z);
    else if (ray.from.z > top) end = 0.0;
#if FILM_AIR
    start = 0.0;
    end = limit;
#endif
    ShaftColumn column = {float4(0.0), float4(start, max(start, end), limit, near)};
    if (start >= end) return column;

    float3 sun = way_of(st.key);
    float3 a, b;
    frame_of(sun, a, b);
    float radius = tan(radians(0.5 * st.key.size));
    float previous = start;
    float even_before = fog_even(f, ray.from.z, ray.way.z, start);
    float taken = even_before;
    float blocked = 0.0;
    uint per_prefix = steps / 4u;
    uint prefix = 0u;
    uint next = per_prefix;
    [loop]
    for (uint i = 0u; i < steps; i++)
    {
        float x = float(i + 1u) / float(steps);
        float t = lerp(start, end, x * x);
        float width = t - previous;
        float3 p = ray.from + ray.way * (previous + phase * width);
        float even = fog_even(f, ray.from.z, ray.way.z, t);
        float depth = even - even_before;
        depth = max(0.05 * depth, depth + width * fog_uneven(f, p, frame.time, width * ray.way));
#if FILM_AIR
        depth += max(film_air(p, moment_here()).density, 0.0) * width;
#endif
        float weight = exp(-taken) * (1.0 - exp(-depth));
        float body = saturate(1.0 - f.haze * width / max(depth, 1e-9));
        float pool = pool_of(st.key, p);
        if (weight * body * pool > 1e-6)
        {
            float r = radius * sqrt((float(i) + phase) / float(steps));
            float angle = TURN * frac(phase + float(i) * 0.61803398875);
            float3 way = normalize(sun + r * (a * cos(angle) + b * sin(angle)));
            if (traceShadow(p, way, FARTHEST) < 0.5) blocked += weight * body * pool;
        }
        if (i + 1u == next)
        {
            column.blocked[prefix++] = blocked;
            next += per_prefix;
        }
        taken += depth;
        even_before = even;
        previous = t;
    }
    return column;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = shaft_size();
    if (any(id.xy >= size)) return;
    uint out_at = id.y * size.x + id.x;
    LookStage st = stage[0];
    uint2 first = id.xy * 4u;
    uint at = index_of(min(first + 2u, frame.size - 1u));
    uint near_at = at;
    float limit = shaft_limit(at, st.fog.far);
    float near = limit;
    [unroll]
    for (uint j = 0u; j < 4u; j++)
    {
        uint2 corner = uint2(j & 1u, j >> 1u) * 3u;
        uint other = index_of(min(first + corner, frame.size - 1u));
        float depth = shaft_limit(other, st.fog.far);
        if (depth < near) { near_at = other; near = depth; }
        if (depth > limit) { at = other; limit = depth; }
    }

    // At a depth discontinuity keep two shorter integrations so a near
    // silhouette can reconstruct from rays that see the same surface.
    bool split = shaft_depth_weight(near, limit) < 0.25;
    float phase = shaft_phase(id.xy);
    shaft_output[out_at] = integrate_shaft(st, rays[at], limit, split ? near : limit, phase, split ? 12u : 16u);
    if (split)
        shaft_output[out_at + size.x * size.y] = integrate_shaft(st, rays[near_at], near, near, phase, 12u);
}
#endif
