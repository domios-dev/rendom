// How far the ray of each pixel goes in this sample. What a memory of the light has kept was not traced again.
#include "look.slang"
#include "grain.slang"
struct Depth { uint2 size; uint keeps; };
ConstantBuffer<Depth> depths;
StructuredBuffer<Hit> hits;
StructuredBuffer<Remembered> memory;
RWStructuredBuffer<float> depth;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= depths.size)) return;
    uint at = id.y * depths.size.x + id.x;
    float far = hits[at].distance;
    if (far < 0.0)
    {
        far = NOTHING;
        if (depths.keeps != 0 && is_kept(memory[at])) far = abs(asfloat(memory[at].far));
    }
    depth[at] = far;
}
