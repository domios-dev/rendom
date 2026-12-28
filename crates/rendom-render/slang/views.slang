// Diagnostic views of the same primary and edge hits used by film shading.
import hit;
#include "shown.slang"
#if RASTER_VIEW
#include "fast/fast_gbuf.slang"
#endif

struct ViewParams
{
    uint2 size;
    uint view;
    uint write_linear;
    float3 eye;
    float near;
    float3 forward;
    float far;
    float3 key;
    uint ground_count;
    float pixel;
};
ConstantBuffer<ViewParams> view_params;

#if RASTER_VIEW
StructuredBuffer<FastHit> hits;
StructuredBuffer<FastShown> shown;
StructuredBuffer<float> wire_coverage;
StructuredBuffer<uint> ground_ids;
StructuredBuffer<FastHit> edge_hits;
StructuredBuffer<FastShown> edge_shown;
StructuredBuffer<uint> msaa_meta;
#else
StructuredBuffer<Hit> hits;
StructuredBuffer<Shown> shown;
StructuredBuffer<float> wire_coverage;
StructuredBuffer<uint> ground_ids;
#endif
RWStructuredBuffer<float3> picture;
RWStructuredBuffer<float3> colour;

// Matches rendom_render::View, plus internal VIEW_ALBEDO (6) for shot-paint capture.
static const uint VIEW_WIRE = 2u;
static const uint VIEW_DEPTH = 3u;
static const uint VIEW_NORMALS = 4u;
static const uint VIEW_ALBEDO = 6u;

// Deterministic near-field probe from visible neighbours. Only samples
// above the receiver's tangent plane contribute, so flat faces stay flat.
float contact(Hit receiver, uint2 pixel)
{
    float metres_per_pixel = view_params.pixel * receiver.distance;
    float radius = max(0.035, 8.0 * metres_per_pixel);
    static const int2 offsets[8] = {
        int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2),
        int2(-5, -4), int2(5, -4), int2(-5, 4), int2(5, 4),
    };
    float blocked = 0.0;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        int2 at = clamp(int2(pixel) + offsets[i], int2(0), int2(view_params.size) - 1);
#if RASTER_VIEW
        FastHit near = hits[uint(at.y) * view_params.size.x + uint(at.x)];
#else
        Hit near = hits[uint(at.y) * view_params.size.x + uint(at.x)];
#endif
        float3 delta = near.place - receiver.place;
        float reach = length(delta);
        if (near.distance < 0.0 || reach > radius) continue;
        float lifts = dot(receiver.normal, delta);
        float horizon = smoothstep(0.002 + 0.45 * metres_per_pixel, 0.008 + 2.0 * metres_per_pixel, lifts);
        blocked = max(blocked, horizon * (1.0 - smoothstep(0.15 * radius, radius, reach)));
    }
    return blocked;
}

float3 sample_view(uint index, bool edge, uint2 pixel)
{
#if RASTER_VIEW
    Hit hit = fastUnpackHitBasic(edge ? edge_hits[index] : hits[index]);
#else
    Hit hit = hits[index];
#endif
    if (hit.distance < 0.0)
        return (view_params.view == VIEW_DEPTH || view_params.view == VIEW_ALBEDO) ? float3(0.0) : float3(0.19);

    if (view_params.view == VIEW_ALBEDO)
    {
#if RASTER_VIEW
        return max(fastUnpackShown(edge ? edge_shown[index] : shown[index]).surface.colour, 0.0);
#else
        return max(shown[index].surface.colour, 0.0);
#endif
    }

    if (view_params.view == VIEW_DEPTH)
    {
        float depth = dot(hit.place - view_params.eye, view_params.forward);
        float depth01 = saturate((depth - view_params.near) / (view_params.far - view_params.near));
        return float3(1.0 - log2(1.0 + 8.0 * depth01) / log2(9.0));
    }
    if (view_params.view == VIEW_NORMALS)
    {
#if RASTER_VIEW
        float3 n = fastUnpackShown(edge ? edge_shown[index] : shown[index]).surface.normal;
#else
        float3 n = shown[index].surface.normal;
#endif
        if (dot(n, n) < 1e-6) n = hit.normal;
        return saturate(0.5 + 0.5 * normalize(n));
    }
    float light = saturate(0.23 + 0.77 * dot(hit.normal, normalize(view_params.key)));
    float clay = 0.27 + 0.56 * sqrt(light);
    for (uint i = 0u; i < view_params.ground_count; ++i)
        if (ground_ids[i] == hit.object) { clay *= 0.73; break; }
    return float3(clay * (1.0 - 0.28 * contact(hit, pixel)));
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= view_params.size)) return;
    uint at = id.y * view_params.size.x + id.x;
    float3 result = sample_view(at, false, id.xy);
#if RASTER_VIEW
    uint meta = msaa_meta[at];
    uint count = fastMsaaUniqueCount(meta);
    if (count > 1u)
    {
        uint base = fastMsaaEdgeBase(meta);
        result *= float(fastMsaaWt0(meta));
        result += sample_view(base, true, id.xy) * float(fastMsaaWt1(meta));
        if (count > 2u) result += sample_view(base + 1u, true, id.xy) * float(fastMsaaWt2(meta));
        if (count > 3u) result += sample_view(base + 2u, true, id.xy) * float(fastMsaaWt3(meta));
        result *= 0.25;
    }
#endif
    if (view_params.view == VIEW_WIRE)
        result = lerp(result, float3(0.16), wire_coverage[at]);
    if (view_params.view == VIEW_ALBEDO)
    {
        float3 lin = max(result, 0.0);
        float3 enc = select(lin <= 0.0031308, lin * 12.92, 1.055 * pow(max(lin, 0.0031308), 1.0 / 2.4) - 0.055);
        picture[at] = saturate(enc);
        if (view_params.write_linear != 0u) colour[at] = lin;
    }
    else
    {
        picture[at] = result;
        if (view_params.write_linear != 0u)
        {
            // Keep the floating point colour layer consistent with the displayed view.
            float3 c = max(result, 0.0);
            colour[at] = select(c > 0.04045, pow((c + 0.055) / 1.055, 2.4), c / 12.92);
        }
    }
}
