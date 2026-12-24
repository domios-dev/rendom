// Object, piece and depth of sample 0, for the layers `ids` and `depth`.
import hit;

struct Params
{
    float3 pos;
    uint pixels;
    float3 forward;
};

ConstantBuffer<Params> params;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<uint2> ids;
RWStructuredBuffer<float> depth;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    bool met = hit.distance >= 0.0;
    ids[id.x] = met ? uint2(hit.object, hit.piece) : uint2(0);
    depth[id.x] = met ? dot(hit.place - params.pos, params.forward) : 0.0;
}
