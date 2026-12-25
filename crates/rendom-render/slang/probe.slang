// The film's distance field at a list of places.
import film;
import film_field;

struct Params
{
    uint count;
    int tick;
};

ConstantBuffer<Params> params;
StructuredBuffer<float3> places;
RWStructuredBuffer<float> distances;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    FilmMoment moment = { params.tick, 0 };
    distances[id.x] = fieldAt(places[id.x], moment).distance;
}
