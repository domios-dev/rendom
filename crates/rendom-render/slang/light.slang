// One light far away. Entry `ask` writes the shadow rays, entry `main` reads their answers.
import film;
import hit;

struct Params
{
    Light light;
    FilmMoment moment;
    uint pixels;
    float pixel_size;       // of a pixel one metre away
};

ConstantBuffer<Params> params;
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;

#if ASK
static const float FARTHEST = 100000.0;

RWStructuredBuffer<Ray> asked;      // one place for each pixel

[shader("compute")] [numthreads(256, 1, 1)]
void ask(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    float way = rays[id.x].travelled + hit.distance;
    // off the surface by half a pixel, but never so little that a hit on a field hides itself
    float off = max(0.5 * params.pixel_size * way, 0.0005);
    bool facing = hit.distance >= 0.0 && dot(hit.normal, params.light.way) > 0.0;
    asked[id.x] = { hit.place + hit.normal * off, facing ? FARTHEST : 0.0, params.light.way, way };
}
#else
#if FILM_LIGHT
#include "film_light.slang"
#else
// The simple light of the engine: matte, with a little light from everywhere.
float3 film_light(Hit hit, Surface surface, float3 view, float lit, Light light, FilmMoment moment)
{
    static const float3 AROUND = float3(0.10, 0.11, 0.13);
    return surface.colour * (light.colour * lit * saturate(dot(surface.normal, light.way)) + AROUND);
}
#endif

static const float3 BACKGROUND = float3(0.012, 0.014, 0.018);

StructuredBuffer<Surface> surfaces;
StructuredBuffer<uint> free;
RWStructuredBuffer<float3> light;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    Hit hit = hits[id.x];
    light[id.x] = BACKGROUND;
    if (hit.distance < 0.0) return;
    Surface surface = surfaces[id.x];
    light[id.x] = surface.glow
        + film_light(hit, surface, -rays[id.x].way, float(free[id.x]), params.light, params.moment);
}
#endif
