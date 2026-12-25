// The film's distance function at a list of places, for the grid of a simulation and for baking a form into triangles.
import film;
import film_field;

struct Params
{
    FilmMoment moment;
    uint count;
    uint first;                          // where the places of this moment begin
};

ConstantBuffer<Params> params;
StructuredBuffer<float4> places;
RWStructuredBuffer<uint2> answers;       // the bits of the distance, and the object it belongs to

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    FieldPoint found = fieldAt(places[params.first + id.x].xyz, params.moment);
    answers[params.first + id.x] = uint2(asuint(found.distance), found.object);
}
