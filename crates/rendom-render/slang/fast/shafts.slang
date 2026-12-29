#include "fog.slang"
#include "shaft_columns.slang"

RWStructuredBuffer<ShaftColumn> shaft_output;

#if SHAFT_FILTER
StructuredBuffer<ShaftColumn> shaft_input;

void filter_tap(ShaftColumn center, uint2 pixel, uint2 size, float4 ends, float spatial,
                inout float4 sum, inout float weights, inout float low, inout float high)
{
    uint owner = center.range.w;
    ShaftColumn other = shaft_column_at(shaft_input, pixel.y * size.x + pixel.x, size.x * size.y,
                                         shaft_depth(center), owner);
    float w = spatial * shaft_receiver_weight(other, shaft_depth(center), owner);
    if (w <= 0.0) return;
    float4 blocked = float4(shaft_at(other, ends.x), shaft_at(other, ends.y),
                            shaft_at(other, ends.z), shaft_at(other, ends.w));
    sum += w * blocked;
    weights += w;
    low = min(low, blocked.w);
    high = max(high, blocked.w);
}

ShaftColumn filter_column(ShaftColumn center, uint2 pixel, uint2 size)
{
    float4 ends = lerp(asfloat(center.range.x), asfloat(center.range.y), float4(0.0625, 0.25, 0.5625, 1.0));
    float4 sum = float4(0.0);
    float weights = 0.0;
    float low = center.blocked.w, high = low;
    [unroll]
    for (int dy = -1; dy <= 1; dy++)
        [unroll]
        for (int dx = -1; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(int2(pixel) + int2(dx, dy), int2(0), int2(size) - 1));
            filter_tap(center, p, size, ends, 1.0, sum, weights, low, high);
        }

    // Expand across stable depths around a partially shadowed beam. A soft
    // disagreement threshold keeps the support from popping during motion.
    float ring = smoothstep(0.035, 0.16, high - low);
    if (ring > 0.0)
    {
        [loop]
        for (int d = -2; d <= 2; d++)
        {
            uint2 a = uint2(clamp(int2(pixel) + int2(d, -2), int2(0), int2(size) - 1));
            uint2 b = uint2(clamp(int2(pixel) + int2(d,  2), int2(0), int2(size) - 1));
            filter_tap(center, a, size, ends, ring, sum, weights, low, high);
            filter_tap(center, b, size, ends, ring, sum, weights, low, high);
        }
        [loop]
        for (int d = -1; d <= 1; d++)
        {
            uint2 a = uint2(clamp(int2(pixel) + int2(-2, d), int2(0), int2(size) - 1));
            uint2 b = uint2(clamp(int2(pixel) + int2( 2, d), int2(0), int2(size) - 1));
            filter_tap(center, a, size, ends, ring, sum, weights, low, high);
            filter_tap(center, b, size, ends, ring, sum, weights, low, high);
        }
    }
    center.blocked = sum / max(weights, 1e-8);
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
    shaft_output[at] = shaftForStore(filter_column(far, id.xy, size));
    if (shaft_has_near(far))
        shaft_output[at + count] = shaftForStore(filter_column(shaft_input[at + count], id.xy, size));
}
#else
#include "fast_shadows.slang"
#include "fast_gbuf.slang"
#if FILM_AIR
#include "film_air.slang"
#endif

StructuredBuffer<FastHit> hits;
StructuredBuffer<LookStage> stage;

// Every rolling 5 by 5 filter footprint sees all 25 strata. The second
// rank permutes the same strata for the sun disc without adding a time seed.
float2 shaft_phase(uint2 pixel)
{
    uint rank = (7u * pixel.x + 5u * pixel.y) % 25u;
    return (float2(rank, (11u * rank + 6u) % 25u) + 0.5) / 25.0;
}

float shaft_limit(FastHit hit, float far)
{
    return hit.distance >= 0.0 ? min(hit.distance, far) : far;
}

ShaftColumn integrate_shaft(LookStage st, Ray ray, float limit, uint owner, bool split, float2 phase, uint steps)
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
    ShaftColumn column = {float4(0.0), uint4(asuint(start), asuint(max(start, end)),
                                                  asuint(limit) | (split ? SHAFT_NEAR : 0u), owner)};
    if (start >= end) return column;

    float3 sun = way_of(st.key);
    float3 a, b;
    frame_of(sun, a, b);
    float radius = tan(radians(0.5 * st.key.size));
    float previous = start;
    float even_before = fog_even(f, ray.from.z, ray.way.z, start);
    float taken = even_before;
    bool deepen = f.shafts > 1.0;
    float nominal_before = deepen ? fog_choice(f, ray.from.z, ray.way.z, start) : 0.0;
    float blocked = 0.0, available = 0.0;
    uint per_prefix = steps / 4u;
    uint prefix = 0u;
    uint next = per_prefix;
    [loop]
    for (uint i = 0u; i < steps; i++)
    {
        float x = float(i + 1u) / float(steps);
        float t = lerp(start, end, x * x);
        float width = t - previous;
        float3 p = ray.from + ray.way * (previous + frac(phase.x + float(i) * 0.61803398875) * width);
        float even = fog_even(f, ray.from.z, ray.way.z, t);
        float depth = even - even_before;
        depth = max(0.05 * depth, depth + width * fog_uneven(f, p, frame.time, width * ray.way));
#if FILM_AIR
        depth += max(film_air(p, moment_here()).density, 0.0) * width;
#endif
        float weight = exp(-taken) * (1.0 - exp(-depth));
        float body = saturate(1.0 - f.haze * width / max(depth, 1e-9));
        float pool = pool_of(st.key, p);
        float light = weight * body * pool;
        float nominal = 0.0;
        float shadow = light;
        if (deepen)
        {
            // Final chooses its shadow points from the mean layer, then
            // scales the result by the opacity actually seen along the ray.
            nominal = fog_choice(f, ray.from.z, ray.way.z, t);
            float banks = p.z > f.band_low && p.z < f.band_high ? BANDS_MEAN * f.bands : 0.0;
            float thick = fog_layer(f, p.z) + banks;
            shadow = (exp(-nominal_before) - exp(-nominal)) * pool * thick / max(thick + f.haze, 1e-9);
        }
        if (light > 1e-6) available += light;
        if (shadow > 1e-6)
        {
            float r = radius * sqrt(frac(phase.y + float(i) * 0.754877666));
            float angle = TURN * frac(phase.x + phase.y + float(i) * 0.569840296);
            float3 way = normalize(sun + r * (a * cos(angle) + b * sin(angle)));
            if (traceShadow(p, way, FARTHEST) < 0.5) blocked += shadow;
        }
        taken += depth;
        if (i + 1u == next)
        {
            float opacity = deepen ? (1.0 - exp(-taken)) / max(1.0 - exp(-nominal), 1e-8) : 1.0;
            column.blocked[prefix++] = saturate(opacity * blocked / max(available, 1e-8));
            next += per_prefix;
        }
        nominal_before = nominal;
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
    uint2 far_px = min(first + 2u, frame.size - 1u);
    uint2 near_px = far_px;
    uint at = index_of(far_px);
    FastHit center = hits[at];
    float limit = shaft_limit(center, st.fog.far);
    float near = limit;
    uint far_owner = shaft_owner(center.distance, center.object, st.fog.far);
    uint near_owner = far_owner;
    // Cover the complete tile: the sleeve or coat can miss its four corners.
    [unroll]
    for (uint j = 0u; j < 16u; j++)
    {
        uint2 offset = uint2(j % 4u, j / 4u);
        uint2 px = min(first + offset, frame.size - 1u);
        uint other = index_of(px);
        FastHit hit = hits[other];
        float depth = shaft_limit(hit, st.fog.far);
        if (depth < near)
        {
            near_px = px;
            near = depth;
            near_owner = shaft_owner(hit.distance, hit.object, st.fog.far);
        }
        if (depth > limit)
        {
            far_px = px;
            limit = depth;
            far_owner = shaft_owner(hit.distance, hit.object, st.fog.far);
        }
    }

    bool split = near_owner != far_owner || shaft_depth_weight(near, limit) < 0.25;
    float2 phase = shaft_phase(id.xy);
    Ray far_ray = fastCameraRay(far_px, float2(0.5, 0.5));
    shaft_output[out_at] = shaftForStore(integrate_shaft(st, far_ray, limit, far_owner, split, phase, split ? 12u : 16u));
    if (split)
    {
        Ray near_ray = fastCameraRay(near_px, float2(0.5, 0.5));
        shaft_output[out_at + size.x * size.y] = shaftForStore(integrate_shaft(st, near_ray, near, near_owner, false, phase.yx, 12u));
    }
}
#endif
