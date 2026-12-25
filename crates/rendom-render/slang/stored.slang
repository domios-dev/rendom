// Puts the pieces of one object, read from the store of a simulation, into the joined buffer.
import piece;

struct Params
{
    uint first;
    uint count;
};

ConstantBuffer<Params> params;
StructuredBuffer<PieceNow> from;
RWStructuredBuffer<PieceNow> now;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < params.count) now[params.first + id.x] = from[id.x];
}
