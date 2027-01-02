// Alpha-mask (`alphaMode: MASK`) cut-out evaluation shared by fast visibility rasterization
// and fast shadow / sky / reflection ray queries.
// Uses the precomputed coverage-preserving mip pyramid in `cut_dots` (built by `rendom-geometry`),
// with a coarse-level resolution floor so distant leaf/grass cards keep their silhouette instead
// of collapsing to a uniform semi-opaque box.
#ifndef RENDOM_FAST_CUTS_TYPES
#define RENDOM_FAST_CUTS_TYPES
struct CutMesh
{
    uint first_triangle;     // of this mesh among those of all
    uint first_uv;           // of its corners
    uint first_part;
    uint parts;
    uint voxel_dot;          // byte offset into cut_dots of prefiltered 3D voxel density grid (0xffffffff if none)
    uint3 voxel_dims;
    float3 voxel_min;        // voxel grid bounds in normalized [-1, 1]^3 mesh_corners space
    uint _pad0;
    float3 voxel_max;
    uint _pad1;
};

struct CutPart
{
    uint first;              // its first triangle, counted in its mesh
    uint first_dot;          // four dots packed per uint
    uint levels;
    uint2 size;
    uint beyond;             // two bits for u and two for v: 0 repeat, 1 mirror, 2 clamp
};
#endif

#if !RENDOM_TYPES_ONLY
#ifndef RENDOM_FAST_CUTS
#define RENDOM_FAST_CUTS

#if CUT_SET1
#include "rendom/bindings.slang"
RENDOM_READ_BUFFER(CutMesh, cut_meshes, 1, 1);
RENDOM_READ_BUFFER(CutPart, cut_parts, 2, 1);
RENDOM_READ_BUFFER(float2, cut_uv, 4, 1);
RENDOM_READ_BUFFER(uint, cut_dots, 3, 1);
#elif !defined(RENDOM_FAST_ARGS)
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
    uint hx = p.beyond & 3u;
    uint hy = p.beyond >> 2u;
    int x0 = cutBeyond(o.x, whole.x, hx);
    int x1 = cutBeyond(o.x + 1, whole.x, hx);
    int y0 = cutBeyond(o.y, whole.y, hy) * whole.x;
    int y1 = cutBeyond(o.y + 1, whole.y, hy) * whole.x;
    uint i00 = first + uint(y0 + x0);
    uint i10 = first + uint(y0 + x1);
    uint i01 = first + uint(y1 + x0);
    uint i11 = first + uint(y1 + x1);
    float d00 = float((cut_dots[i00 >> 2u] >> (8u * (i00 & 3u))) & 255u) * (1.0 / 255.0);
    float d10 = float((cut_dots[i10 >> 2u] >> (8u * (i10 & 3u))) & 255u) * (1.0 / 255.0);
    float d01 = float((cut_dots[i01 >> 2u] >> (8u * (i01 & 3u))) & 255u) * (1.0 / 255.0);
    float d11 = float((cut_dots[i11 >> 2u] >> (8u * (i11 & 3u))) & 255u) * (1.0 / 255.0);
    return lerp(lerp(d00, d10, f.x), lerp(d01, d11, f.x), f.y);
}

// Single source of truth for the 16-dot coarse mip floor lives in `rendom-geometry::meshes::dots_of`;
// `p.levels` already stops at >= 16 dots across so raster and ray paths cut identically.
uint cutMaxLevel(CutPart p)
{
    return p.levels > 1u ? (p.levels - 1u) : 0u;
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
#ifndef RENDOM_FAST_ARGS
StructuredBuffer<uint3> cut_triangles;
StructuredBuffer<float3> cut_corners;
#endif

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
    if (!meshHasCutouts(m)) return true;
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

    bool level0 = level <= 0.0 || max_lvl == 0u;
    uint lvl = level0 ? 0u : min(uint(ceil(level)), max_lvl);
    float share = cutBilinear(p, lvl, at);
    if (level0) return share >= 0.5;
    // Cross-fade into prefiltered 3D voxel density before a foliage card falls below ~16 dots across.
    if (c.voxel_dot != 0xffffffffu)
    {
        float card_dots = float(min(p.size.x, p.size.y)) * exp2(-level);
        if (card_dots < 18.0)
        {
            float3 c0 = cut_corners[m.first_corner + corners.x];
            float3 c1 = cut_corners[m.first_corner + corners.y];
            float3 c2 = cut_corners[m.first_corner + corners.z];
            float3 p_norm = c0 * (1.0 - shares.x - shares.y) + c1 * shares.x + c2 * shares.y;
            float3 u = saturate((p_norm - c.voxel_min) / max(c.voxel_max - c.voxel_min, float3(1e-5)));
            uint3 cell = min(uint3(floor(u * float3(c.voxel_dims))), c.voxel_dims - 1u);
            uint vdot = c.voxel_dot + (cell.z * c.voxel_dims.y + cell.y) * c.voxel_dims.x + cell.x;
            float vcov = float((cut_dots[vdot >> 2u] >> (8u * (vdot & 3u))) & 255u) * (1.0 / 255.0);
            share = lerp(share, vcov, smoothstep(18.0, 14.0, card_dots));
        }
    }
    if (share <= 0.04) return false;
    if (share >= 0.96) return true;
    return share > cutHash(ray_from, ray_way, row, tri);
}
#endif
#endif
#endif
