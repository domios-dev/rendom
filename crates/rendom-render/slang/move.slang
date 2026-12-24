// Where every piece of one object is at one moment. With ARRIVAL: by the operator of rendom-motion;
// without: at rest. The records of all objects lie in one buffer; this pass writes its own rows.
import piece;

struct Params
{
    uint first;     // the object's first row in the joined buffers
    uint count;
    int tick;
#if ARRIVAL
    Arrival with;
#endif
};

#if ARRIVAL
import arrival;
// The columns of the object, without gaps, from its own row 0 on.
StructuredBuffer<float3> start_place;
StructuredBuffer<float3> spin;
StructuredBuffer<float> lift;
StructuredBuffer<int> arrive;
#endif

ConstantBuffer<Params> params;
StructuredBuffer<PieceRest> rest;
RWStructuredBuffer<PieceNow> now;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    uint row = params.first + id.x;
    PieceRest piece = rest[row];
#if ARRIVAL
    ArrivalStart start = { start_place[id.x], spin[id.x], lift[id.x], arrive[id.x] };
    now[row] = arrival(piece, row, start, params.with, params.tick);
#else
    bool there = params.tick >= piece.birth;
    now[row] = { piece.rest_place, row, piece.rest_turn, there ? piece.full_size : float3(0.0), there ? 1 : 0 };
#endif
}
