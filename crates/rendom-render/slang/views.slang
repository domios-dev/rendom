// Diagnostic views of the same primary and edge hits used by film shading.
import hit;
#if RASTER_VIEW
#include "shown.slang"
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
};
ConstantBuffer<ViewParams> view_params;

StructuredBuffer<Hit> hits;
#if RASTER_VIEW
StructuredBuffer<Hit> edge_hits;
StructuredBuffer<Shown> shown;
StructuredBuffer<Shown> edge_shown;
StructuredBuffer<uint4> msaa_meta;
StructuredBuffer<float> wire_coverage;
#endif
RWStructuredBuffer<float3> picture;
RWStructuredBuffer<float3> colour;

// Matches rendom_render::View.
static const uint VIEW_WIRE = 2u;
static const uint VIEW_DEPTH = 3u;
static const uint VIEW_NORMALS = 4u;

float3 sample_view(uint index, bool edge)
{
#if RASTER_VIEW
    Hit hit = edge ? edge_hits[index] : hits[index];
#else
    Hit hit = hits[index];
#endif
    if (hit.distance < 0.0)
        return view_params.view == VIEW_DEPTH ? float3(0.0) : float3(0.19);

    if (view_params.view == VIEW_DEPTH)
    {
        float depth = dot(hit.place - view_params.eye, view_params.forward);
        float depth01 = saturate((depth - view_params.near) / (view_params.far - view_params.near));
        return float3(1.0 - log2(1.0 + 8.0 * depth01) / log2(9.0));
    }
#if RASTER_VIEW
    if (view_params.view == VIEW_NORMALS)
    {
        float3 n = edge ? edge_shown[index].surface.normal : shown[index].surface.normal;
        if (dot(n, n) < 1e-6) n = hit.normal;
        return saturate(0.5 + 0.5 * normalize(n));
    }
#endif
    float light = 0.5 + 0.5 * dot(hit.normal, normalize(float3(-0.4, -0.5, 0.8)));
    return float3(0.32 + 0.46 * light);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= view_params.size)) return;
    uint at = id.y * view_params.size.x + id.x;
    float3 result = sample_view(at, false);
#if RASTER_VIEW
    uint4 meta = msaa_meta[at];
    uint count = meta.x >> 16u;
    if (count > 1u)
    {
        result *= float(meta.x & 15u);
        for (uint i = 1u; i < count; ++i)
            result += sample_view(meta[i], true) * float((meta.x >> (4u * i)) & 15u);
        result *= 0.25;
    }
    if (view_params.view == VIEW_WIRE)
        result = lerp(result, float3(0.13), wire_coverage[at]);
#endif
    picture[at] = result;
    if (view_params.write_linear != 0u)
    {
        // Keep the floating point colour layer consistent with the displayed view.
        float3 c = max(result, 0.0);
        colour[at] = select(c > 0.04045, pow((c + 0.055) / 1.055, 2.4), c / 12.92);
    }
}
