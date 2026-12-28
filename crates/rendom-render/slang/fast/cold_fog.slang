#include "fog.slang"
#include "cold_columns.slang"
#include "fast_gbuf.slang"
StructuredBuffer<LookStage> stage;

// Small coarse cells avoid walking each height texel on rays that clear the
// stairs. The fine traversal uses the conservative bilinear corner bounds.
static const int COARSE = 8, GRID = 95, BLOCKS = 12;

#if COLD_BOUNDS
RWStructuredBuffer<float2> coarse_out;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= uint(BLOCKS))) return;
    float2 range = float2(1e9, -1e9);
    float floor = stage[0].fog.floor;
    [loop]
    for (int y = 0; y < COARSE; y++)
        [loop]
        for (int x = 0; x < COARSE; x++)
        {
            float2 cell = fog_ground_cell_bounds(int2(id.xy) * COARSE + int2(x, y), floor);
            range = float2(min(range.x, cell.x), max(range.y, cell.y));
        }
    coarse_out[id.y * BLOCKS + id.x] = all(isfinite(range)) ? range : float2(floor);
}
#else
StructuredBuffer<float2> coarse_in;
StructuredBuffer<FastHit> hits;
RWStructuredBuffer<ColdColumn> cold_output;

float2 cold_clip(float origin, float way, float2 span, float2 range)
{
    if (abs(way) <= 1e-8)
        return (origin >= span.x && origin <= span.y) ? range : float2(1.0, 0.0);
    float2 ts = (span - origin) / way;
    return float2(max(range.x, min(ts.x, ts.y)), min(range.y, max(ts.x, ts.y)));
}

static const uint COLD_RANGES = 6u;

struct ColdRanges
{
    float2 spans[COLD_RANGES];
    uint count;
};

void add_span(float2 range, inout ColdRanges all)
{
    if (range.x >= range.y) return;
    uint last = max(1u, all.count) - 1u;
    if (all.count > 0u && (range.x <= all.spans[last].y + 1e-4 || all.count == COLD_RANGES))
        all.spans[last].y = max(all.spans[last].y, range.y);
    else all.spans[all.count++] = range;
}

#if FOG_WIND
float cold_next(float2 origin, float2 way, int2 cell, int width, float2 interval)
{
    float2 edge = float2(cell + int2(way.x > 0.0 ? 1 : 0, way.y > 0.0 ? 1 : 0)) * float(width);
    float2 next = (edge - origin) / select(abs(way) > 1e-8, way, float2(1.0));
    next = select(abs(way) > 1e-8, next, float2(1e9));
    return min(interval.y, max(interval.x + 1e-5, min(next.x, next.y)));
}

void cold_visit(Fog f, Ray ray, float2 lo, float2 way, float2 interval, inout ColdRanges all)
{
    float t = interval.x;
    [loop]
    for (uint j = 0u; j < 20u && t < interval.y; j++)
    {
        int2 cell = clamp(int2(floor(lo + way * (t + 1e-5))), int2(0), int2(GRID - 1));
        float next = cold_next(lo, way, cell, 1, float2(t, interval.y));
        float2 z = cold_fog_cell_span(f, cell);
        // Rgba16Float cached heights can round towards the interior.
        z += float2(-1.0, 1.0) * (0.001 * max(1.0, max(abs(z.x), abs(z.y))));
        add_span(cold_clip(ray.from.z, ray.way.z, z, float2(t, next)), all);
        t = next;
    }
}
#endif

ColdRanges cold_ranges(Fog f, Ray ray, float limit)
{
    ColdRanges all = {};
    float2 floor_band = float2(f.floor - COLD_FOG_BELOW, f.floor + COLD_FOG_TOP * f.height);
#if FOG_WIND
    if (fogWindMap.groundGrid.z > 0.0)
    {
        float2 lo = (ray.from.xy - fogWindMap.groundGrid.xy) / fogWindMap.groundGrid.zw;
        float2 way = ray.way.xy / fogWindMap.groundGrid.zw;
        float2 domain = cold_clip(lo.x, way.x, float2(0.0, GRID), float2(0.0, limit));
        domain = cold_clip(lo.y, way.y, float2(0.0, GRID), domain);
        // Just beyond the grid, a wisp can still reach the scene floor.
        float2 pad = 0.4 / fogWindMap.groundGrid.zw;
        float2 fringe = cold_clip(lo.x, way.x, float2(-pad.x, GRID + pad.x), float2(0.0, limit));
        fringe = cold_clip(lo.y, way.y, float2(-pad.y, GRID + pad.y), fringe);
        if (domain.x >= domain.y)
        {
            add_span(cold_clip(ray.from.z, ray.way.z, floor_band, fringe), all);
            return all;
        }
        add_span(cold_clip(ray.from.z, ray.way.z, floor_band, float2(fringe.x, min(fringe.y, domain.x))), all);
        float t = domain.x;
        [loop]
        for (uint i = 0u; i < 26u && t < domain.y; i++)
        {
            int2 block = clamp(int2(floor(lo + way * (t + 1e-5))) / COARSE, int2(0), int2(BLOCKS - 1));
            float next = cold_next(lo, way, block, COARSE, float2(t, domain.y));
            float2 z = coarse_in[block.y * BLOCKS + block.x];
            z += float2(-COLD_FOG_BELOW, COLD_FOG_TOP * f.height);
            z += float2(-1.0, 1.0) * (0.001 * max(1.0, max(abs(z.x), abs(z.y))));
            float2 overlap = cold_clip(ray.from.z, ray.way.z, z, float2(t, next));
            if (overlap.x < overlap.y) cold_visit(f, ray, lo, way, overlap, all);
            t = next;
        }
        add_span(cold_clip(ray.from.z, ray.way.z, floor_band, float2(max(fringe.x, domain.y), fringe.y)), all);
        return all;
    }
#endif
    add_span(cold_clip(ray.from.z, ray.way.z, floor_band, float2(0.0, limit)), all);
    return all;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = cold_size();
    if (any(id.xy >= size)) return;
    uint dst = id.y * size.x + id.x;
    uint2 pixel = min(id.xy * 4u + 2u, frame.size - 1u);
    uint at = index_of(pixel);
    Fog f = stage[0].fog;
    Ray ray = fastCameraRay(pixel, float2(0.5, 0.5));
    float distance = hits[at].distance;
    float limit = distance < 0.0 ? f.far : min(distance, f.far);
    ColdRanges ranges = cold_ranges(f, ray, limit);
    ColdColumn column = {};
    column.slab.z = limit;
    if (ranges.count != 0u)
    {
        float length = 0.0;
        [loop]
        for (uint i = 0u; i < ranges.count; i++) length += ranges.spans[i].y - ranges.spans[i].x;
        column.slab.xy = float2(ranges.spans[0].x, ranges.spans[ranges.count - 1u].y);
        float wide = length / 12.0;
        uint span = 0u;
        float walked = 0.0;
        [loop]
        for (uint j = 0u; j < 12u; j++)
        {
            float wanted = wide * (float(j) + 0.5);
            [loop]
            while (span + 1u < ranges.count && wanted > walked + ranges.spans[span].y - ranges.spans[span].x)
            {
                walked += ranges.spans[span].y - ranges.spans[span].x;
                span++;
            }
            float t = ranges.spans[span].x + wanted - walked;
            float2 value = cold_fog(f, ray.from + ray.way * t, frame.time);
            column.slab.w += value.x * wide;
            column.optical.x += value.x * value.y * wide;
        }
    }
    ColdColumn empty = {};
    cold_output[dst] = all(isfinite(column.slab)) && all(isfinite(column.optical)) ? column : empty;
}
#endif
