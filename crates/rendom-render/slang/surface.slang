// The surfaces of all looks of the engine: plain numbers. Runs first and writes every pixel; the
// passes of the film's own looks come after it and replace theirs.
import film;
import hit;

struct Material
{
    float3 colour;
    uint object;
    float roughness;
    float metal;
};

struct Params
{
    uint pixels;
    uint materials;
};

ConstantBuffer<Params> params;
StructuredBuffer<Material> materials;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<Surface> surfaces;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    Surface surface = {};
    for (uint i = 0; i < params.materials && hit.distance >= 0.0; i++)
    {
        Material m = materials[i];
        if (m.object == hit.object) surface = { m.colour * hit.colour, m.roughness, hit.normal, m.metal, float3(0.0) };
    }
    surfaces[id.x] = surface;
}
