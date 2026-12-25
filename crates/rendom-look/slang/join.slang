// The end of a sample: the light of the path, calculated or remembered, behind the fog before its first thing.
#include "named.slang"
StructuredBuffer<float4> veil;          // light of that fog, and the share it lets through
RWStructuredBuffer<float3> light;
#if KEEP
StructuredBuffer<Hit> hits;             // of the camera's rays
StructuredBuffer<uint> free;            // the answers of their shadow rays
StructuredBuffer<Path> paths;
RWStructuredBuffer<Remembered> memory;
StructuredBuffer<uint> bare;            // 0: something that light does not notice stands before what is kept

uint lit(uint at, uint place, uint bit) { return place != NONE && free[at * frame.places + place] != 0 ? bit : 0; }
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    float3 own = light[at];
    bool none = veil[at].w < 0.0;
#if KEEP
    if (frame.memory == MEMORY_READ && is_dry(memory[at]) && (frame.covers == 0 || bare[at] != 0)) own = asfloat(memory[at].light);
    else if (frame.memory != MEMORY_READ || !is_kept(memory[at]))
    {
        // a pixel at rest leaves a hole; another frame that wants this sample fills it
        Remembered r = { NOT_KEPT, uint3(0) };
        bool dry = !runs(paths[at].soft);
        Named n;
        bool water = !dry && frame.keeps_water != 0 && is_level(hits[at]) && find(hits[at].object, n) && n.family == WATER;
        if (!none && (dry || water))
        {
            float far = hits[at].distance < 0.0 ? SKY : hits[at].distance;
            if (frame.place_beam != NONE && lit(at, frame.place_beam, 1) == 0) far = -far;
            r.far = asuint(far);
            if (dry) r.light = asuint(own);
            else r.light = uint3(IS_WATER, hits[at].object, lit(at, frame.place_key, LIT_KEY) | lit(at, frame.place_rim, LIT_RIM)
                | lit(at, frame.place_spot, LIT_SPOT) | lit(at, frame.place_lamp, LIT_LAMP));
        }
        memory[at] = r;
    }
#endif
    // one line for both ways, so that both round alike
    light[at] = none ? float3(0.0) : veil[at].xyz + veil[at].w * own;
}
