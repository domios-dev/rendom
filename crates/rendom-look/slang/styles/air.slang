// Keeps what the fog did before the first thing: how much light it let through, and how much it gave.
#include "look.slang"
#include "records.slang"
StructuredBuffer<Path> paths;
StructuredBuffer<float3> light;
StructuredBuffer<float4> veil;
RWStructuredBuffer<Air2> fog;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    if (frame.splits != 0) fog[at] = { veil[at].w, brightness(veil[at].xyz) };
    else fog[at] = { paths[at].carry.g, brightness(light[at]) };
}
