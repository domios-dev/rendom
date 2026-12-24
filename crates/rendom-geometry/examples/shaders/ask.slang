// One shadow ray towards the sun for each hit that faces it.
#include "stage.slang"
import start;
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<Ray> questions;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint i = id.y * params.size.x + id.x;
    Hit hit = hits[i];
    bool lit = hit.distance >= 0.0 && dot(hit.normal, params.sun) > 0.0;
    questions[i] = { lit ? leaveHit(hit, params.sun) : float3(0.0), lit ? 1e4 : 0.0, params.sun, rays[i].travelled + hit.distance };
}
