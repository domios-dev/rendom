// The film's pattern_point at a list of places, for baking a form into triangles with --pattern.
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
RWStructuredBuffer<float4> answers;      // xyz = pattern_point, w = 0

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    FieldPoint found = fieldAt(places[params.first + id.x].xyz, params.moment);
    answers[params.first + id.x] = float4(found.pattern_point, 0.0);
}
