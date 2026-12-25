// Puts the remembered hits on water back, after the camera's rays have been traced without them. The place on the water is
// calculated here for every such hit, also for one that was just traced: two shaders may round the same line in two ways.
#include "named.slang"
StructuredBuffer<Remembered> memory;
StructuredBuffer<float4> veil;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<Hit> hits;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    if (veil[at].w < 0.0) return;
    float far;
    if (frame.memory == MEMORY_READ && is_water(memory[at]))
    {
        uint object = memory[at].light.y;
        far = abs(asfloat(memory[at].far));
        hits[at] = { float3(0.0), far, float3(0, 0, 1), object, float3(0.0), NO_PIECE, float3(0.0), object, float3(1.0), NO_PIECE, float4(0, 0, 0, 1) };
        rays[at].farthest = FARTHEST;
    }
    else
    {
        Named n;
        if (rays[at].farthest <= 0.0 || !is_level(hits[at]) || !find(hits[at].object, n) || n.family != WATER) return;
        far = hits[at].distance;
    }
    hits[at].place = rays[at].from + rays[at].way * far;
}
