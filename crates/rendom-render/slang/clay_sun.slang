// The shadow of the key light for raw. With ASK it sends a ray from each hit to the light. The ray structures answer it with free
// or not, and without ASK this pass writes that as hits, so that the pass which marches the camera's rays through the film's distance
// function (clay_field.slang) marches these as well: nothing more has to be compiled for a shadow.
import hit;

struct Params
{
    float3 light;
    uint pixels;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

#if ASK
StructuredBuffer<Hit> hits;
RWStructuredBuffer<Ray> rays;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    Ray ray = { float3(0.0), 0.0, params.light, 0.0 };
    // a face turned away is dark without a ray
    if (hit.distance >= 0.0 && dot(hit.normal, params.light) > 0.0)
        // the hit lies as far from the surface as the march was allowed to end
        ray = { hit.place + hit.normal * max(4e-3, 1e-3 * hit.distance), 1e6, params.light, hit.distance };
    rays[id.x] = ray;
}
#else
StructuredBuffer<Ray> asked;
StructuredBuffer<uint> free;
RWStructuredBuffer<Hit> before;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = {};
    hit.distance = asked[id.x].farthest > 0.0 && free[id.x] != 0 ? -1.0 : 0.0;
    before[id.x] = hit;
}
#endif
