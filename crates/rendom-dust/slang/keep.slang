// What each pixel of the water sees of its mirror image: how far the way over the water goes, which pixel of a smooth
// mirror shows the same, and how much of it arrives. Runs between two reflections, because the next one writes over it.
#include "look.slang"
#include "grain.slang"
#include "mirrored.slang"
struct Keep { View view; uint2 size; uint object; float water; float3 middle; };
ConstantBuffer<Keep> keep;
StructuredBuffer<Hit> hits;                       // of the camera's rays
StructuredBuffer<Hit> next;                       // of the rays from there
StructuredBuffer<Ray> rays;
StructuredBuffer<Path> paths;
StructuredBuffer<float4> veil;
RWStructuredBuffer<Mirrored> kept;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= keep.size)) return;
    uint at = id.y * keep.size.x + id.x;
    Mirrored m = { NOTHING, NO_PIXEL, uint2(0) };
    Hit h = hits[at];
    Ray ray = rays[at];
    if (h.distance >= 0.0 && h.object == keep.object && h.row == NO_PIECE && ray.farthest > 0.0 && ray.way.z > 0.0)
    {
        if (next[at].distance >= 0.0) m.far = h.distance + next[at].distance;
        // Ripples bend the ray. A grain about as far as the middle of the dust is seen where a smooth mirror would show it there.
        float3 there = ray.from + ray.way * length(keep.middle - ray.from);
        float3 seen = project(keep.view, keep.size, float3(there.xy, 2.0 * keep.water - there.z));
        if (seen.z > 0.0)
        {
            // a ripple may look over the edge of the picture; there it sees what is beside it
            uint2 p = uint2(clamp(seen.xy, float2(0.0), float2(keep.size) - 1.0));
            m.pixel = p.y * keep.size.x + p.x;
            float3 carry = paths[at].carry * veil[at].w;
            m.carry = uint2(pack(carry.xy), pack(float2(carry.z, 0.0)));
        }
    }
    kept[at] = m;
}
