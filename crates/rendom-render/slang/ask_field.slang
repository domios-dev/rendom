// The film's distance function at a list of places, for the grid of a simulation.
import film;
import film_field;

struct Params
{
    FilmMoment moment;
    uint count;
};

ConstantBuffer<Params> params;
StructuredBuffer<float4> places;
RWStructuredBuffer<float> distances;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < params.count) distances[id.x] = fieldAt(places[id.x].xyz, params.moment).distance;
}
