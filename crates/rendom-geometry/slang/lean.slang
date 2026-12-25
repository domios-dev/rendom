// The copies at this moment: what is known of them at rest, with the lean that the wind gives them now.
struct LeanParams { uint count; };
[[vk::push_constant]] ConstantBuffer<LeanParams> params;
#include "rest.slang"
StructuredBuffer<float3> lean;              // for each row of the world
RWStructuredBuffer<CopyRest> copies_now;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    CopyRest copy = copy_rest[id.x];
    if (copy.first != NO_COPY) copy.lean = lean[id.x].xy;
    copies_now[id.x] = copy;
}
