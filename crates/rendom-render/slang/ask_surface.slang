// The film's surface function at a list of places on its own distance function: colours for a form that becomes triangles.
import film;
import hit;
import film_field;
#include "film_mesh.slang"
#include "film_surface.slang"

struct Params
{
    FilmMoment moment;
    uint count;
    float pixel;             // relief and detail finer than this fade out
};

struct Asked
{
    float3 place;
    uint object;             // what the field does not know better
    float3 normal;
    uint none;
};

struct Painted
{
    float3 colour;
    float roughness;
    float3 glow;
    float none;
};

ConstantBuffer<Params> params;
StructuredBuffer<Asked> asked;
RWStructuredBuffer<Painted> painted;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    Asked a = asked[id.x];
    FieldPoint found = fieldAt(a.place, params.moment);
    Hit h;
    h.place = a.place;
    h.distance = 1.0;
    h.normal = a.normal;
    h.object = a.object;
    h.pattern_point = found.pattern_point;
    h.piece = NO_PIECE;
    h.pattern_offset = float3(0.0);
    h.seed = a.object;
    h.colour = float3(1.0);
    h.row = NO_PIECE;
    h.turn = float4(0.0, 0.0, 0.0, 1.0);
    Surface s = film_surface(h, params.pixel, params.moment);
    painted[id.x] = { s.colour, s.roughness, s.glow, 0.0 };
}
