// Takes the place of camera, trace and surface for a bake: each "pixel" is a cell, and what it sees is a white matte
// face at a place in this cell. From here on the passes of a picture go on as always.
#include "bake.slang"
StructuredBuffer<PieceRest> rest;
RWStructuredBuffer<Hit> hits;
RWStructuredBuffer<Shown> shown;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float> share;
RWStructuredBuffer<float4> veil;
struct Cells { uint count; uint rows; };
ConstantBuffer<Cells> cells;

// The way a cell is seen from: so far that stones have no relief, which the boxes of the cells do not have either.
static const float AWAY = 1000.0;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    Hit h = { float3(0.0), -1.0, float3(0.0), 0, float3(0.0), NO_PIECE, float3(0.0), 0, float3(1.0), NO_PIECE, float4(0, 0, 0, 1) };
    Shown s;
    s.surface = { float3(1.0), 1.0, float3(0, 0, 1), 0.0, float3(0.0), 0.0, 0.0 };
    s.is_lamp = 0;
    Ray ray = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    paths[at] = { float3(1.0), 0.0, float3(1.0), 0.0 };
    light[at] = float3(0.0);
    share[at] = 0.0;
    veil[at] = float4(0.0, 0.0, 0.0, 1.0);
    if (at < cells.count)
    {
        // the last row that begins at this cell or before it
        uint low = 0, high = cells.rows;
        while (high - low > 1)
        {
            uint middle = (low + high) / 2;
            if (bake_first[middle] <= at) low = middle; else high = middle;
        }
        PieceRest r = rest[low];
        uint3 n = cells_of(r.full_size);
        uint own = at - bake_first[low], axis = 0;
        for (; axis < 2; axis++)
        {
            uint faces = 2 * n[(axis + 1) % 3] * n[(axis + 2) % 3];
            if (own < faces) break;
            own -= faces;
        }
        uint u = (axis + 1) % 3, v = (axis + 2) % 3, face = n[u] * n[v];
        float side = own >= face ? 1.0 : -1.0;
        own %= face;
        float2 in_cell = even(id.xy, PAIR_PIXEL);
        float3 place = float3(0.0), normal = float3(0.0);
        place[axis] = 0.5 * side * r.full_size[axis];
        place[u] = r.full_size[u] * ((float(own % n[u]) + in_cell.x) / float(n[u]) - 0.5);
        place[v] = r.full_size[v] * ((float(own / n[u]) + in_cell.y) / float(n[v]) - 0.5);
        normal[axis] = side;
        h.place = r.rest_place + rotate(r.rest_turn, place);
        h.normal = rotate(r.rest_turn, normal);
        h.distance = 0.0;
        h.object = r.object;
        h.row = low;
        s.surface.normal = h.normal;
        ray = { h.place, FARTHEST, -h.normal, AWAY };
    }
    hits[at] = h;
    shown[at] = s;
    rays[at] = ray;
}
