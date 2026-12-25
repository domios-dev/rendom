// Puts the mirror image of the dust into the water, bent by the ripples of this sample.
//
// One pixel has one chance direction in a sample, and the image is made of single grains, so alone it would find much or
// nothing. The pixels around it have met other ripples of the same water: each bends the ray at this place as it did at its
// own, and the mean of all counts. On smooth water all bends are alike, and the image stays as sharp as it is.
#include "grain.slang"
#include "mirrored.slang"
struct Whole { uint2 size; float share; };
ConstantBuffer<Whole> whole;
StructuredBuffer<Mirrored> kept;
StructuredBuffer<uint> image_low;
StructuredBuffer<uint> image_high;
RWStructuredBuffer<uint> low;
RWStructuredBuffer<uint> high;

static const int AROUND = 2;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= whole.size)) return;
    int2 here = int2(id.xy), size = int2(whole.size);
    uint at = id.y * whole.size.x + id.x;
    if (kept[at].pixel == NO_PIXEL) return;
    float3 sum = float3(0.0);
    float count = 0.0;
    for (int y = -AROUND; y <= AROUND; y++)
        for (int x = -AROUND; x <= AROUND; x++)
        {
            int2 there = here + int2(x, y);
            if (any(there < 0) || any(there >= size)) continue;
            Mirrored m = kept[there.y * size.x + there.x];
            if (m.pixel == NO_PIXEL) continue;
            int2 bent = int2(int(m.pixel) % size.x, int(m.pixel) / size.x) - int2(x, y);
            bent = clamp(bent, int2(0), size - 1);
            uint from = 3 * (uint(bent.y) * whole.size.x + uint(bent.x));
            float3 carry = float3(halves(m.carry.x), halves(m.carry.y).x);
            for (uint i = 0; i < 3; i++) sum[i] += carry[i] * light_of(image_low[from + i], image_high[from + i]);
            count += 1.0;
        }
    for (uint i = 0; i < 3; i++)
    {
        uint to = 3 * at + i, more = parts_of(sum[i] / count), old = low[to];
        low[to] = old + more;
        if (old + more < old) high[to] = high[to] + 1;
    }
}
