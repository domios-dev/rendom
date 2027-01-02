#include "look.slang"
#define SHADOW_PARAMS_ONLY FILTER_GRID
#include "fast_shadows.slang"
#include "bounce_samples.slang"
#include "area_visibility.slang"
#include "fast_gbuf.slang"

StructuredBuffer<FastHit> hits;
RWStructuredBuffer<AreaVisibility> area_out;

#if FILTER_GRID
StructuredBuffer<AreaVisibility> area_in;
#else
#include "sky_probe.slang"
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
#if AREA_COVERAGE
#include "foliage_coverage.slang"
StructuredBuffer<uint> covered_rows;

bool areaTraceCovered(uint2 cell, uint2 grid)
{
    for (int i = -AREA_FILTER_REACH; i <= AREA_FILTER_REACH + 1; ++i)
    {
        uint y = uint(clamp(int(cell.y) + i, 0, int(grid.y)));
        if (covered_rows[y * grid.x + cell.x] == 0u) return false;
    }
    return true;
}
#endif
#if MESHES
StructuredBuffer<uint> face_normals;
#endif

float3 visibilitySample(Hit h, uint2 cell, uint light, uint packed_face)
{
    const bool key = light == AREA_KEY;
    float3 from = off_surface(h, 0.0, h.normal);
    float3 way, to;
    float distance, radius;
    Far sun;
    uint taps = 8u;
    if (key)
    {
        sun = stage[0].key;
        if (pool_of(sun, h.place) <= 0.0) return float3(1.0, 0.0, 0.0);
        way = way_of(sun);
        distance = FARTHEST;
        radius = tan(radians(0.5 * sun.size));
    }
    else
    {
        Lamp lamp = lamps[light];
        to = lamp.place - from;
        distance = length(to);
        if (distance < 1e-3) return float3(1.0, 0.0, 0.0);
        way = to / distance;
        radius = lamp.radius;
        // A carried fixture crosses its own emitter in screen space. Extra
        // samples here keep those fast-moving, broad shadows steady.
        if (lamp.thick > 0.0) taps = 16u;
        if (brightness(lamp.power) / max(distance * distance, radius * radius) < 1e-4)
            return float3(1.0, 0.0, 0.0);
    }
    float3 a, b;
    areaBasis(way, a, b);

    // Each 4x4 tile visits all sixteen strata in each ring. The sequence
    // depends only on the pixel, so a held light has no temporal noise.
    uint phase = (cell.x & 3u) + 4u * (cell.y & 3u);
    float visible = 0.0, blocker = 0.0, blocked = 0.0;
    float near_blocker = 0.0;
    for (uint i = 0u; i < taps; ++i)
    {
        float u = (float(i * 16u + ((phase * 11u + 7u * i) & 15u)) + 0.5) / float(taps * 16u);
        float v = frac(float(i) * 0.618034 + (float((phase * 5u) & 15u) + 0.5) / 16.0);
        float2 disc = on_disc(float2(u, v));
        float3 offset = disc.x * a + disc.y * b;
        float3 sample = key ? way + radius * offset : to + radius * offset;
        float end = key ? FARTHEST : length(sample);
        float3 dir = key ? normalize(sample) : sample / end;
        if (dot(h.normal, dir) <= 0.0) continue;
#if MESHES
        float local = localSelfSkip(h, dir, packed_face == LOD_RECEIVER_FACE);
        float t = local > 0.0 ? lodClosestBlocker(h, from, dir, end, local) : closestBlocker(from, dir, end);
#else
        float t = closestBlocker(from, dir, end);
#endif
        if (t == end)
        {
            visible += 1.0;
        }
        else
        {
            // Similar triangles give the radius on the receiver from the
            // separation between the receiver, blocker and source.
            blocker += key ? radius * t : radius * t / max(end - t, 0.25 * radius);
            blocked += 1.0;
            if (t < 0.20) near_blocker = 1.0;
        }
    }
    float footprint = max(4.0 * frame.pixel * h.distance, 1e-4);
    return float3(visible / float(taps), min(blocker / max(blocked, 1.0) / footprint, 16.0), near_blocker);
}
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = areaGridSize();
    if (any(id.xy >= size)) return;
    uint at = id.y * size.x + id.x;
#if AREA_COVERAGE && !FILTER_GRID
    if ((sparams.edge_mode & FOLIAGE_COVERAGE_FLAG) != 0u && areaTraceCovered(id.xy, size))
    {
        AreaVisibility empty = {};
        area_out[at] = empty;
        return;
    }
#endif
    Hit h = fastUnpackHitBasic(hits[index_of(areaPixel(id.xy))]);
    AreaVisibility sample = {};
#if FILTER_GRID
    sample = area_in[at];
    if (sample.guide.object != 0u)
    {
        int2 axis = (sparams.edge_mode & 1u) == 0u ? int2(1, 0) : int2(0, 1);
        float3 point = h.place - frame.eye;
        float3 view = normalize(-point);
        float3 cam_axis = normalize((sparams.edge_mode & 1u) == 0u ? frame.right : frame.up);
        float foreshorten = screenForeshorten(h.normal, view, cam_axis);
        float2 total = sample.lit, weights = 1.0;
        float2 pen_total = sample.penumbra;
        float2 pen_weights = float2(sample.penumbra.x > 0.0 ? 1.0 : 0.0,
                                    sample.penumbra.y > 0.0 ? 1.0 : 0.0);
        for (int i = -AREA_FILTER_REACH; i <= AREA_FILTER_REACH; i++)
        {
            if (i == 0) continue;
            int2 cell = int2(id.xy) + axis * i;
            if (any(cell < 0) || any(cell >= int2(size))) continue;
            AreaVisibility other = area_in[uint(cell.y) * size.x + uint(cell.x)];
            float same = areaReceiverWeight(other.guide, h, point, sample.guide.normal, sample.guide.plane);
            float2 penumbra = max(sample.penumbra, other.penumbra) * foreshorten;
            float2 width = clamp(1.25 + 0.65 * sqrt(penumbra), 1.25, 3.6);
            float2 spread = float(i) / width;
            float2 w = same * exp2(-spread * spread);
            total += w * other.lit;
            weights += w;
            float2 has_pen = float2(other.penumbra.x > 0.0 ? 1.0 : 0.0,
                                    other.penumbra.y > 0.0 ? 1.0 : 0.0);
            pen_total += w * has_pen * other.penumbra;
            pen_weights += w * has_pen;
            if (abs(i) <= 1 && same > 0.2) sample.near_blocker = max(sample.near_blocker, other.near_blocker);
        }
        sample.lit = total / weights;
        sample.penumbra = pen_total / max(pen_weights, 1e-6);
    }
#else
    if (h.distance >= 0.0)
    {
        uint packed = pack_normal(h.normal);
        sample.guide = {h.distance, dot(unpack_normal(packed), h.place - frame.eye), receiverKey(h), packed};
        uint packed_face = 0u;
#if MESHES
        packed_face = face_normals[index_of(areaPixel(id.xy))];
#endif
        for (uint i = 0u; i < 2u; ++i)
        {
            uint light = sparams.soft_shadows[i];
            if (light == NONE) break;
            float3 result = visibilitySample(h, id.xy, light, packed_face);
            sample.lit[i] = result.x;
            sample.penumbra[i] = result.y;
            sample.near_blocker[i] = result.z;
        }
    }
#endif
    area_out[at] = areaForStore(sample);
}
