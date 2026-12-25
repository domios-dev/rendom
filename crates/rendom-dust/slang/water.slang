// Puts the mirror image of the dust into the water, bent by the ripples of this sample.
#include "grain.slang"
#include "mirrored.slang"
struct Whole { uint2 size; float share; };
ConstantBuffer<Whole> whole;
StructuredBuffer<Mirrored> kept;
StructuredBuffer<uint> image_low;
StructuredBuffer<uint> image_high;
RWStructuredBuffer<uint> low;
RWStructuredBuffer<uint> high;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= whole.size)) return;
    uint at = id.y * whole.size.x + id.x;
    Mirrored m = kept[at];
    if (m.pixel == NO_PIXEL) return;
    float3 carry = float3(halves(m.carry.x), halves(m.carry.y).x);
    for (uint i = 0; i < 3; i++)
    {
        uint from = 3 * m.pixel + i, to = 3 * at + i;
        uint more = parts_of(light_of(image_low[from], image_high[from]) * carry[i]), old = low[to];
        low[to] = old + more;
        if (old + more < old) high[to] = high[to] + 1;
    }
}
