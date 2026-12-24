// The share of each pixel that some objects or groups of pieces cover, over all samples.
import hit;
import piece;

struct MaskParams
{
    uint2 size;
    uint objects;
    uint groups;       // bits
    uint sample;
    uint samples;
};
[[vk::push_constant]] ConstantBuffer<MaskParams> params;
StructuredBuffer<uint> objects;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<float> share;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint at = id.y * params.size.x + id.x;
    Hit hit = hits[at];
    bool covered = false;
    if (hit.distance >= 0.0)
    {
        for (uint i = 0; i < params.objects; i++) covered = covered || objects[i] == hit.object;
        if (hit.row != NO_PIECE) covered = covered || (rest[hit.row].group & params.groups) != 0;
    }
    // whole numbers until the last sample, so that a full pixel is exactly 1
    float sum = (params.sample == 0 ? 0.0 : share[at]) + (covered ? 1.0 : 0.0);
    share[at] = params.sample + 1 == params.samples ? sum / float(params.samples) : sum;
}
