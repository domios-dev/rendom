// A box of the ray structure for every piece, as large and as turned as it is now.
#include "rendom/accel.slang"
import piece;

struct Params { ShapeRef shape; uint count; uint unused; };
ConstantBuffer<Params> params;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
RWStructuredBuffer<RayInstance> instances;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    PieceNow piece = now[id.x];
    bool there = all(piece.size > 0.0);
    float3 size = there ? piece.size : float3(1e-6);
    place_instance(instances, id.x, rotate(piece.turn, float3(size.x, 0, 0)), rotate(piece.turn, float3(0, size.y, 0)),
        rotate(piece.turn, float3(0, 0, size.z)), pieceMiddle(rest[id.x], piece), params.shape, id.x, there ? 255 : 0, 0, InstanceOpacity::Opaque);
}
