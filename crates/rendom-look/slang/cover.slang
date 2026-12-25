// Things that light does not notice, such as falling snow, are in no memory. Where one of them stands before what is kept,
// the pixel is calculated whole, by the same passes as without a memory. PART 0: the ways to what is kept, a little
// longer, because one ray too many costs time and one too few would cost the thing. PART 1: the answers.
#include "look.slang"
#if PART == 0
StructuredBuffer<Remembered> memory;
StructuredBuffer<float4> veil;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<Ray> ways;
#else
StructuredBuffer<uint> bare;
RWStructuredBuffer<Ray> rays;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
#if PART == 0
    Ray ray = rays[at];
    ray.farthest = 0.0;
    if (veil[at].w >= 0.0 && is_kept(memory[at])) ray.farthest = min(abs(asfloat(memory[at].far)) * 1.0001 + 0.001, FARTHEST);
    ways[at] = ray;
#else
    if (bare[at] == 0) rays[at].farthest = FARTHEST;
#endif
}
