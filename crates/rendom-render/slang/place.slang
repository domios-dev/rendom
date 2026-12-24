// Pieces of this moment as instances of the unit box, whose corners lie at -1 and 1.
#include "rendom/accel.slang"
import piece;

struct Params
{
    uint64_t shape;
    uint count;
    uint unused;
};

ConstantBuffer<Params> params;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
RWStructuredBuffer<Instance> instances;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    PieceNow piece = now[id.x];
    float3 half = 0.5 * piece.size;
    bool there = all(piece.size > 0.0);
    instances[id.x] = makeInstance(
        rotate(piece.turn, float3(half.x, 0, 0)), rotate(piece.turn, float3(0, half.y, 0)),
        rotate(piece.turn, float3(0, 0, half.z)), pieceMiddle(rest[id.x], piece),
        id.x, there ? params.shape : 0, there ? 255 : 0);   // address 0: the hardware skips it
}
