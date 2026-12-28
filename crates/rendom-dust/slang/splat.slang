// Draws the grains of one object into one sample: each a soft disc, or a stroke along its way until the next sample.
import piece;
#include "grain.slang"
#if MIRROR
#include "mirrored.slang"
#elif RASTER_DEPTH
import hit;
#endif
struct Splat
{
    View open;                    // the camera at the sample
    View close;                   // and where the next one begins
    Values values;
    uint2 size;
    float begins; float ends;     // the part of the open shutter between the two, from 0 to 1
    float water;                  // height of the mirror
};
ConstantBuffer<Splat> splat;
StructuredBuffer<PointNow> before;
StructuredBuffer<PointNow> after;
StructuredBuffer<Grain> grains;
StructuredBuffer<uint> free;
StructuredBuffer<PointRest> rest;
#if MIRROR
StructuredBuffer<Mirrored> kept;
float far_at(uint at) { return kept[at].far; }
#elif RASTER_DEPTH
// Matches 32-byte FastHit and 4-byte packed msaa_meta in rendom-render/slang/fast/fast_gbuf.slang.
struct FastHitDepth
{
    float3 place;
    float distance;
    uint4 _rest;
};
StructuredBuffer<FastHitDepth> depth_hits;
StructuredBuffer<FastHitDepth> depth_edges;
StructuredBuffer<uint> depth_meta;

bool in_front(float far, float hit) { return hit < 0.0 || far <= hit; }

float coverage(uint at, float far)
{
    uint meta = depth_meta[at];
    uint count = ((meta >> 22u) & 3u) + 1u;
    if (count <= 1u)
        return in_front(far, depth_hits[at].distance) ? 1.0 : 0.0;
    uint base = meta & 0x3fffffu;
    uint w1 = (meta >> 26u) & 3u;
    uint w2 = (meta >> 28u) & 3u;
    uint w3 = (meta >> 30u) & 3u;
    uint w0 = 4u - w1 - w2 - w3;
    uint samples = in_front(far, depth_hits[at].distance) ? w0 : 0u;
    if (in_front(far, depth_edges[base].distance)) samples += w1;
    if (count > 2u && in_front(far, depth_edges[base + 1u].distance)) samples += w2;
    if (count > 3u && in_front(far, depth_edges[base + 2u].distance)) samples += w3;
    return float(samples) * 0.25;
}
#else
StructuredBuffer<float> depth;
float far_at(uint at) { return depth[at]; }
#endif
RWStructuredBuffer<uint> low;     // three for each pixel
RWStructuredBuffer<uint> high;

static const float PI = 3.14159265;
static const float WIDEST = 64.0;             // radius in pixels
// No disc is smaller, or a grain would flash as it glides over the pixels. It is as large in a small picture as in one of
// 1920 rows, so a preview shows the same, but never under a pixel and a third.
static const float FINEST = 1.9, FINEST_ROWS = 1920.0, LEAST = 1.35;
static const float MOST_STEPS = 512.0;        // discs in one stroke

float disc(float d, float inner, float outer)
{
    float u = saturate((outer - d) / (outer - inner));
    return u * u * (3.0 - 2.0 * u);
}

void add_light(uint at, float3 c)
{
    uint3 parts = uint3(parts_of(c.x), parts_of(c.y), parts_of(c.z));
    for (uint i = 0; i < 3; i++)
    {
        if (parts[i] == 0) continue;
        uint old;
        InterlockedAdd(low[3 * at + i], parts[i], old);
        if (old + parts[i] < old) InterlockedAdd(high[3 * at + i], 1);
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Values v = splat.values;
    if (id.x >= v.count) return;
    uint row = v.first + id.x;
    PointNow a = before[row], b = after[row];
    Grain g = grains[row];
#if MIRROR
    float2 reaches = halves(g.mirrored);
#else
    float2 reaches = halves(g.seen);
#endif
    float3 light = g.own * reaches.x + g.lamp * (reaches.y * float(free[row]));
    if (a.radius <= 0.0 || all(light <= 0.0)) return;
    if (b.radius <= 0.0) b = a;
#if RASTER_DEPTH
    if (v.streak == 0.0) b = a;
#endif
    // its way, longer or shorter than it was
    float3 step = (b.place - a.place) * ((v.streak - 1.0) / (splat.ends - splat.begins));
    a.place += step * splat.begins;
    b.place += step * splat.ends;
#if MIRROR
    a.place.z = 2.0 * splat.water - a.place.z;
    b.place.z = 2.0 * splat.water - b.place.z;
#endif
    float3 from = project(splat.open, splat.size, a.place), to = project(splat.close, splat.size, b.place);
    float far_from = length(a.place - splat.open.eye), far_to = length(b.place - splat.close.eye);
    if (min(from.z, to.z) < 0.02) return;

    float middle = 0.5 * (from.z + to.z), size = a.radius * v.size;
    if (v.thin > 0.0)
    {
        float wide_as = lerp(a.radius, max(a.radius, rest[row].radius), v.thin), less = a.radius / wide_as;
        light *= less * less;
        size = wide_as * v.size;
    }
    float radius = size / (middle * splat.open.pixel);
    // so large it would hide the picture: it goes before it gets there
    light *= 1.0 - smoothstep(0.5 * v.screen_radius, v.screen_radius, radius);
    float blur = splat.open.lens * abs(1.0 / middle - 1.0 / splat.open.focus) / splat.open.pixel;
    float whole = sqrt(radius * radius + blur * blur), wide = min(whole, WIDEST);
    // the light of the disc as it is, spread over the disc that is drawn
    light *= PI * radius * radius * (wide * wide / max(whole * whole, 1e-12));
    float outer = max(wide + 0.75, max(FINEST * float(splat.size.y) / FINEST_ROWS, LEAST)), inner = clamp(wide * (1.0 - v.soft) - 0.75, 0.0, outer - 0.5);

    float2 way = to.xy - from.xy;
    float reach = outer + 1.0;
    float2 lowest = min(from.xy, to.xy) - reach, highest = max(from.xy, to.xy) + reach;
    if (any(highest < 0.0) || any(lowest > float2(splat.size))) return;
    uint steps = uint(clamp(ceil(length(way) / (0.25 * outer)), 1.0, MOST_STEPS));
    for (uint k = 0; k < steps; k++)
    {
        float along = (float(k) + 0.5) / float(steps);
        float2 at = from.xy + way * along;
        if (any(at < -reach) || any(at > float2(splat.size) + reach)) continue;
        float far = lerp(far_from, far_to, along) - size;
        int2 first = int2(floor(at - outer)), last = int2(floor(at + outer));
        // the shares of all pixels are one together, wherever the grain lies between them
        float sum = 0.0;
        for (int y = first.y; y <= last.y; y++)
            for (int x = first.x; x <= last.x; x++) sum += disc(distance(float2(x, y) + 0.5, at), inner, outer);
        float3 part = light / (sum * float(steps));
        first = max(first, int2(0));
        last = min(last, int2(splat.size) - 1);
        for (int y = first.y; y <= last.y; y++)
            for (int x = first.x; x <= last.x; x++)
            {
                float share = disc(distance(float2(x, y) + 0.5, at), inner, outer);
                uint pixel = uint(y) * splat.size.x + uint(x);
#if RASTER_DEPTH
                if (share > 0.0)
                {
                    float visible = coverage(pixel, far);
                    if (visible > 0.0) add_light(pixel, part * (share * visible));
                }
#else
                if (share > 0.0 && far <= far_at(pixel)) add_light(pixel, part * share);
#endif
            }
    }
}
