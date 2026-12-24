// The surfaces of one look of the film: its own function, only for the objects that have this look.
import film;
import hit;
#include "film_surface.slang"

struct Params
{
    FilmMoment moment;
    uint pixels;
    uint objects;
    float pixel_size;       // of a pixel one metre away
};

ConstantBuffer<Params> params;
StructuredBuffer<uint> objects;
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<Surface> surfaces;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    if (hit.distance < 0.0) return;
    for (uint i = 0; i < params.objects; i++)
        if (objects[i] == hit.object)
        {
            float pixel = params.pixel_size * (rays[id.x].travelled + hit.distance);
            surfaces[id.x] = film_surface(hit, pixel, params.moment);
            return;
        }
}
