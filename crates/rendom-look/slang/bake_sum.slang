// The mean over the samples of a bake.
#include "look.slang"
struct Cells { uint count; uint first; uint samples; };
ConstantBuffer<Cells> cells;
StructuredBuffer<float3> light;
StructuredBuffer<Hit> next;             // what the first reflection met
RWStructuredBuffer<float4> sum;
RWStructuredBuffer<float3> baked;

// Nearer than this another stone lies on the face. Such a place is seen by nobody, and a cell half covered by a
// neighbour must not be half dark.
static const float COVERED = 0.03;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint at = index_of(id.xy);
    if (any(id.xy >= frame.size) || at >= cells.count) return;
    float4 all = frame.sample == 0 ? float4(0.0) : sum[at];
    float there = next[at].distance;
    if (there < 0.0 || there > COVERED) all += float4(light[at], 1.0);
    sum[at] = all;
    if (frame.sample + 1 == cells.samples) baked[cells.first + at] = all.xyz / max(all.w, 1.0);
}
