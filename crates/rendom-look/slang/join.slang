// The end of a sample: the light of the path, calculated or remembered, behind the fog before its first thing.
#include "look.slang"
StructuredBuffer<float4> veil;          // light of that fog, and the share it lets through
StructuredBuffer<Remembered> memory;
RWStructuredBuffer<float3> light;
#if STORE
StructuredBuffer<Hit> hits;             // of the camera's rays
StructuredBuffer<uint> free;            // the answers of their shadow rays
StructuredBuffer<Path> paths;
RWStructuredBuffer<Remembered> kept;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    float3 own = light[at];
    if (frame.memory == MEMORY_READ && is_kept(memory[at])) own = memory[at].light;
    // one line for both ways, so that both round alike
    light[at] = veil[at].xyz + veil[at].w * own;
#if STORE
    Remembered r = { asfloat(NOT_KEPT), float3(0.0) };
    if (!runs(paths[at].soft))
    {
        r.far = hits[at].distance < 0.0 ? SKY : hits[at].distance;
        if (frame.place_beam != NONE && free[at * frame.places + frame.place_beam] == 0) r.far = -r.far;
        r.light = own;
    }
    kept[at] = r;
#endif
}
