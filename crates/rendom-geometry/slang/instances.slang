// Pieces as entries of a ray structure. LANDED: from their rest, otherwise from this moment.
#include "rendom/accel.slang"
import piece;
import ranges;

struct InstanceParams
{
    uint64_t shape;
    uint count;
    uint range_count;
};
[[vk::push_constant]] ConstantBuffer<InstanceParams> params;
StructuredBuffer<PieceRest> rest;
#if !LANDED
StructuredBuffer<PieceNow> now;
#endif
StructuredBuffer<RowRange> ranges;
RWStructuredBuffer<Instance> instances;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    RowRange range = ranges[findRange(ranges, params.range_count, id.x, false)];
    uint row = range.first_row + id.x - range.start;
    PieceRest r = rest[row];
#if LANDED
    PieceNow n = { r.rest_place, row, r.rest_turn, r.full_size, 1 };
#else
    PieceNow n = now[row];
#endif
    // a piece without size is not there: an entry without a shape is skipped by the build
    bool there = all(n.size > 0.0);
    float3 half_size = there ? 0.5 * n.size : float3(1.0);
    Instance i = makeInstance(rotate(n.turn, float3(half_size.x, 0, 0)), rotate(n.turn, float3(0, half_size.y, 0)),
                              rotate(n.turn, float3(0, 0, half_size.z)), pieceMiddle(r, n), row,
                              there ? params.shape : 0, there ? range.seen : 0);
    i.offsetAndFlags |= range.object;
    instances[id.x] = i;
}
