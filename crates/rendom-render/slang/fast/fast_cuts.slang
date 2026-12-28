// Alpha-mask (`alphaMode: MASK`) cut-out evaluation shared by fast visibility rasterization
// and fast shadow / sky / reflection ray queries.
// Uses the precomputed coverage-preserving mip pyramid in `cut_dots` (built by `rendom-geometry`),
// with a coarse-level resolution floor so distant leaf/grass cards keep their silhouette instead
// of collapsing to a uniform semi-opaque box.
#ifndef RENDOM_FAST_CUTS
#define RENDOM_FAST_CUTS

struct CutMesh
{
    uint first_triangle;     // of this mesh among those of all
    uint first_uv;           // of its corners
    uint first_part;
    uint parts;
};

struct CutPart
{
    uint first;              // its first triangle, counted in its mesh
    uint first_dot;          // four dots packed per uint
    uint levels;
    uint2 size;
    uint beyond;             // two bits for u and two for v: 0 repeat, 1 mirror, 2 clamp
};

#if CUT_SET1
[[vk::binding(1, 1)]] StructuredBuffer<CutMesh> cut_meshes;
[[vk::binding(2, 1)]] StructuredBuffer<CutPart> cut_parts;
[[vk::binding(4, 1)]] StructuredBuffer<float2> cut_uv;
[[vk::binding(3, 1)]] StructuredBuffer<uint> cut_dots;
#else
StructuredBuffer<CutMesh> cut_meshes;
StructuredBuffer<CutPart> cut_parts;
StructuredBuffer<float2> cut_uv;
StructuredBuffer<uint> cut_dots;
#endif

int cutBeyond(int at, int size, uint how)
{
    if (how == 2u) return clamp(at, 0, size - 1);
    int turn = how == 1u ? 2 * size : size;
    int own = at % turn;
    if (own < 0) own += turn;
    return own < size ? own : 2 * size - 1 - own;
}

float cutDotAt(CutPart p, uint first, int2 size, int2 at)
{
    uint dot_idx = first + uint(cutBeyond(at.y, size.y, p.beyond >> 2u) * size.x
                              + cutBeyond(at.x, size.x, p.beyond & 3u));
    return float((cut_dots[dot_idx >> 2u] >> (8u * (dot_idx & 3u))) & 255u) * (1.0 / 255.0);
}

uint cutLevelOffset(CutPart p, uint level)
{
    uint first = p.first_dot;
    for (uint i = 0u; i < level; i++)
    {
        uint2 s = max(p.size >> i, 1u);
        first += s.x * s.y;
    }
    return first;
}

float cutBilinear(CutPart p, uint level, float2 at)
{
    uint first = cutLevelOffset(p, level);
    int2 whole = int2(max(p.size >> level, 1u));
    float2 place = at * float2(whole) - 0.5;
    float2 fl = floor(place);
    float2 f = place - fl;
    int2 o = int2(fl);
    float top = lerp(cutDotAt(p, first, whole, o), cutDotAt(p, first, whole, o + int2(1, 0)), f.x);
    float foot = lerp(cutDotAt(p, first, whole, o + int2(0, 1)), cutDotAt(p, first, whole, o + int2(1, 1)), f.x);
    return lerp(top, foot, f.y);
}

// Floor on coarse mip resolution (MIN_CUT_MIP_SIDE = 16 texels, matching `dots_of` in meshes.rs)
// so minified leaf/grass cards retain their silhouette and transparent corners stay empty rather
// than smearing into boxes.
static const uint MIN_CUT_MIP_SIDE = 16u;

uint cutMaxLevel(CutPart p)
{
    if (p.levels < 2u) return 0u;
    uint max_lvl = 0u;
    for (uint i = 1u; i < p.levels; i++)
    {
        uint2 s = max(p.size >> i, 1u);
        if (min(s.x, s.y) < MIN_CUT_MIP_SIDE) break;
        max_lvl = i;
    }
    return max_lvl;
}

CutPart cutFindPart(CutMesh c, uint mesh_tri)
{
    uint low = 0u, high = c.parts;
    while (high - low > 1u)
    {
        uint mid = (low + high) >> 1u;
        if (cut_parts[c.first_part + mid].first <= mesh_tri) low = mid; else high = mid;
    }
    return cut_parts[c.first_part + low];
}

#if CUT_RAYS
#include "rest.slang"
#include "mesh.slang"
StructuredBuffer<uint3> cut_triangles;
StructuredBuffer<float3> cut_corners;

float cutHash(float3 from, float3 way, uint row, uint tri)
{
    uint h = asuint(way.x) ^ (asuint(way.y) * 31u) ^ (asuint(from.x) * 131u)
           ^ (asuint(from.z) * 977u) ^ (row * 2654435761u) ^ (tri * 2246822519u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Evaluates alpha-mask hit for a non-opaque candidate triangle during a ray query.
// Returns true if the ray is blocked (opaque), false if it passes through a cut-out hole.
bool cutThereRay(uint inst_id, uint prim_idx, uint geom_idx, float2 shares,
                 float3 ray_from, float3 ray_way, float t, float pixel_per_m)
{
#if COPY_BITS
    uint row = copy_rest[inst_id].first != NO_COPY ? rowInCopy(inst_id, 0u) : inst_id;
#else
    uint row = inst_id;
#endif
    if (!isMesh(row)) return true;
    MeshRest m = meshOf(row);
    if (m.asks == 0u) return true;
    uint mesh_idx = mesh_of[storedRow(row)] - 1u;
    CutMesh c = cut_meshes[mesh_idx];
    if (c.parts == 0u) return true;

    uint tri = prim_idx + (geom_idx != 0u ? m.solid : 0u);
    uint mine = m.first_triangle - c.first_triangle + tri;
    CutPart p = cutFindPart(c, mine);

    uint3 corners = cut_triangles[m.first_triangle + tri];
    float2 a = cut_uv[c.first_uv + corners.x];
    float2 b = cut_uv[c.first_uv + corners.y] - a;
    float2 d = cut_uv[c.first_uv + corners.z] - a;
    float2 at = a + shares.x * b + shares.y * d;

    uint max_lvl = cutMaxLevel(p);
    float2 size = float2(p.size);
    float3 half_size = 0.5 * restOf(row).full_size;
    float3 q0 = cut_corners[m.first_corner + corners.x] * half_size;
    float3 along = cut_corners[m.first_corner + corners.y] * half_size - q0;
    float3 up = cut_corners[m.first_corner + corners.z] * half_size - q0;
    float dots = abs(b.x * d.y - b.y * d.x) * size.x * size.y / max(length(cross(along, up)), 1e-12);
    float px = max(pixel_per_m * max(t, 1e-3), 1e-5);
    float level = 0.5 * log2(max(dots * px * px, 1e-12));

    if (level <= 0.0 || max_lvl == 0u)
    {
        return cutBilinear(p, 0u, at) >= 0.5;
    }
    uint lvl = min(uint(ceil(level)), max_lvl);
    float share = cutBilinear(p, lvl, at);
    if (share <= 0.04) return false;
    if (share >= 0.96) return true;
    return share > cutHash(ray_from, ray_way, row, tri);
}
#endif
#endif
