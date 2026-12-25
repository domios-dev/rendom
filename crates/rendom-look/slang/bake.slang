// Light baked onto resting stones. Each face of a stone's box is divided into cells, and each cell holds the light that a
// white matte face there would send back: from all lamps, with their shadows, and over one more reflection. A path that
// comes from a dull surface ends at the next resting stone and takes its light from there. Nobody sees a cell: what the
// camera sees, by itself or in water, is always calculated.
//
// That second hits may be coarse is an old finding: Ward, Rubinstein and Clear, "A Ray Tracing Solution for Diffuse
// Interreflection" (1988); Christensen, "Faster Photon Map Global Illumination" (1999). Written from the idea.
#ifndef RENDOM_BAKE
#define RENDOM_BAKE
#include "look.slang"

static const float CELL = 1.0;             // metres
static const uint MOST_CELLS = 4;          // along an edge
static const float DULL = 0.3;             // from this roughness on nobody can see a cell in a surface

StructuredBuffer<uint> bake_first;         // the first cell of each row, and one more: rows without cells are empty

// As `cells_of` in src/bake.rs.
uint3 cells_of(float3 size) { return clamp(uint3(ceil(size / CELL - 1e-4)), uint3(1), uint3(MOST_CELLS)); }

// The path ends here with baked light. `soft`: of the path, that is of the surface it comes from.
bool ends_baked(Hit h, float soft)
{
    return frame.baked != 0 && frame.bounce > 0 && h.distance >= 0.0 && h.row != NO_PIECE && abs(soft) >= DULL
        && bake_first[h.row + 1] > bake_first[h.row];
}

// The cell of a place on a stone; `from_middle` in the stone's own space.
uint cell_at(uint row, float3 from_middle, float3 full_size)
{
    uint3 n = cells_of(full_size);
    float3 q = from_middle / (0.5 * full_size), a = abs(q);
    uint axis = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2, u = (axis + 1) % 3, v = (axis + 2) % 3;
    uint before = (axis > 0 ? 2 * n.y * n.z : 0) + (axis > 1 ? 2 * n.z * n.x : 0);
    uint i = min(uint(saturate(0.5 * q[u] + 0.5) * float(n[u])), n[u] - 1);
    uint j = min(uint(saturate(0.5 * q[v] + 0.5) * float(n[v])), n[v] - 1);
    return bake_first[row] + before + (q[axis] > 0.0 ? n[u] * n[v] : 0) + j * n[u] + i;
}
#endif
