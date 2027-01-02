// Resolves 4x MSAA visibility buffer (Texture2DMS<uint2>) into exact 1x Hit/Ray/skins,
// compacts 4x MSAA edge subsamples into a tight list, and records per-8x8-tile family bitmasks.
#include "look.slang"
#include "rest.slang"
#include "fast_gbuf.slang"
#include "fast_shadow_types.slang"
#include "mesh_skin_types.slang"

// Fixed read-only argument block keeping all resolve_hits variants well within
// Metal's 31 direct buffer slots (0..30); `resolve_hits` writes `hits`/`skins`
// so it cannot share the reader block `FastArgs`.
#define RESOLVE_ARGS_BUFFERS(ONE) \
    ONE(PieceNow, now) \
    ONE(PlaneRest, planes) \
    ONE(Named, named) \
    ONE(uint3, mesh_triangles) \
    ONE(uint3, lod_triangles) \
    ONE(uint, lod_meshlet_first_tri) \
    ONE(float3, mesh_corners) \
    ONE(uint, mesh_normals) \
    ONE(uint, mesh_colours) \
    ONE(MeshSkin, mesh_skins) \
    ONE(MeshPart, mesh_parts) \
    ONE(Named, part_named) \
    ONE(uint, lod_meshlet_parts) \
    ONE(uint, mesh_pattern_first) \
    ONE(float3, mesh_patterns)

#define RESOLVE_ARGS_FIELD(T, N) StructuredBuffer<T> N;
#define RESOLVE_ARGS_ALIAS(T, N) static const StructuredBuffer<T> N = resolve_args.N;

struct ResolveArgs
{
    RESOLVE_ARGS_BUFFERS(RESOLVE_ARGS_FIELD)
};

ParameterBlock<ResolveArgs> resolve_args;
RESOLVE_ARGS_BUFFERS(RESOLVE_ARGS_ALIAS)

#undef RESOLVE_ARGS_FIELD
#undef RESOLVE_ARGS_ALIAS
#undef RESOLVE_ARGS_BUFFERS

#if MESHES
#include "mesh.slang"
#include "receiver_faces.slang"
static const uint NO_COLOURS = 0xffffffffu;
static const uint LOD_SKIN_BIT = 0x80000000u;
#if LOD_MESHLETS
uint3 lodTriangleOf(uint prim)
{
#if LOD_PARTS
    uint m_id = prim >> 6u;
    uint local_tri = prim & 63u;
    return lod_triangles[lod_meshlet_first_tri[m_id] + local_tri];
#else
    return lod_triangles[prim];
#endif
}
#endif
#if SKINS
#if LOD_MESHLETS
uint lodPartOf(uint prim)
{
#if LOD_PARTS
    return lod_meshlet_parts[prim >> 6u];
#else
    return 0u;
#endif
}
#endif

uint meshPartOf(uint row, uint triangle)
{
    MeshSkin s = mesh_skins[mesh_of[storedRow(row)] - 1];
    triangle += meshOf(row).first_triangle - s.first_triangle;
    uint low = 0, high = s.parts;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        if (mesh_parts[s.first_part + middle].first <= triangle) low = middle; else high = middle;
    }
    return low;
}
#endif
#if PATTERNS
static const uint NO_PATTERNS = 0xffffffffu;
#endif
#endif

static const uint KIND_MESH     = 1u;
static const uint KIND_BOX      = 2u;
static const uint KIND_PLANE    = 3u;
static const uint KIND_MESH_LOD = 4u;
static const uint EMPTY_VIS     = 0xffffffffu;

// Standard Vulkan 4x MSAA sample locations within a pixel [0, 1]^2.
static const float2 MSAA4[4] = {
    float2(0.375, 0.125),
    float2(0.875, 0.375),
    float2(0.125, 0.625),
    float2(0.625, 0.875)
};

struct ResolveParams
{
    uint max_edges;
    uint write_layers;
    uint tiles_x;
    uint total_tiles;
    uint surface_count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint4 surface_families[16];
};
ConstantBuffer<ResolveParams> rparams;

Texture2DMS<uint2> vis_ms;

#if MESHES
RWStructuredBuffer<uint> edge_face_normals;
#endif
#if SKINS || PATTERNS
RWStructuredBuffer<uint2> edge_skins;
#endif
RWStructuredBuffer<uint> msaa_meta;
RWStructuredBuffer<FastHit> edge_hits;
RWStructuredBuffer<uint> edge_pixels;
RWStructuredBuffer<uint> edge_counter; // [0]=count, [1]=overflow, [2]=edge_fam_lo, [3]=edge_fam_hi

#if EDGE_REPLAY
StructuredBuffer<uint> edge_tile_offsets;
StructuredBuffer<uint> edge_block_offsets;
groupshared uint g_pixel_demand[64];
#else
RWStructuredBuffer<FastHit> hits;
#if MESHES
RWStructuredBuffer<uint> face_normals;
#endif
#if SKINS || PATTERNS
RWStructuredBuffer<uint2> skins;
#endif
RWStructuredBuffer<uint> tile_lists;
RWStructuredBuffer<uint> tile_indirect;
RWStructuredBuffer<uint2> out_ids;
RWStructuredBuffer<float> out_depth;
RWStructuredBuffer<uint> edge_tile_demand;
groupshared uint g_tile_lo;
groupshared uint g_tile_hi;
groupshared uint g_tile_demand;
#endif

float4 turnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

bool findNamed(uint object, out Named found)
{
    uint low = 0, high = frame.objects;
    while (low < high)
    {
        uint mid = (low + high) / 2;
        uint id = named[mid].object;
        if (id == object) { found = named[mid]; return true; }
        if (id < object) low = mid + 1; else high = mid;
    }
    found = { 0, NONE, 0, 0.0, 0, 0 };
    return false;
}

#if MESHES
float3 unfoldNormal(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}

float3 facingRay(float3 normal, float3 way)
{
    float away = dot(normal, way) + 0.01;
    return away > 0.0 ? normalize(normal - away * way) : normal;
}

float3 meshColourFromTri(MeshRest m, uint3 tri, float2 shares)
{
    if (m.first_colour == NO_COLOURS) return float3(1.0);
    uint3 corners = tri + m.first_colour;
    float3 share = float3(1.0 - shares.x - shares.y, shares);
    float3 colour = float3(0.0);
    [unroll]
    for (uint i = 0; i < 3; i++)
    {
        uint c = mesh_colours[corners[i]];
        float3 root = float3(uint3(c, c >> 10, c >> 20) & 1023) / 1023.0;
        colour += share[i] * root * root;
    }
    return colour;
}

#if PATTERNS
bool meshPatternFromTri(uint row, uint3 tri, float2 shares, out float3 pattern)
{
    uint first = mesh_pattern_first[mesh_of[storedRow(row)] - 1];
    if (first == NO_PATTERNS) { pattern = float3(0.0); return false; }
    uint3 corners = tri + first;
    float3 share = float3(1.0 - shares.x - shares.y, shares);
    float3 a = mesh_patterns[corners.x];
    // Pattern components can encode integer labels. Preserve a constant component exactly.
    precise float3 value = a + share.y * (mesh_patterns[corners.y] - a)
                            + share.z * (mesh_patterns[corners.z] - a);
    pattern = value;
    return true;
}
#endif
#endif

Ray cameraRay(uint2 pixel, float2 offset)
{
    float2 screen = (float2(pixel) + offset) / float2(frame.size);
    float3 way = frame.middle + frame.right * (2.0 * screen.x - 1.0) + frame.up * (1.0 - 2.0 * screen.y);
    Ray r = { frame.eye, FARTHEST, normalize(way), 0.0 };
    return r;
}

#if MESHES
struct MeshTriangle
{
    uint3 corners;
    float3 p0;
    float3 p1;
    float3 p2;
};

MeshTriangle receiverTriangle(uint2 vis, MeshRest mesh, float3 half_size)
{
    uint3 corners;
#if LOD_MESHLETS
    if ((vis.x >> 28u) == KIND_MESH_LOD)
        corners = lodTriangleOf(vis.y);
    else
#endif
        corners = mesh_triangles[mesh.first_triangle + vis.y];
    uint3 at = corners + mesh.first_corner;
    MeshTriangle triangle = { corners, mesh_corners[at.x] * half_size,
        mesh_corners[at.y] * half_size, mesh_corners[at.z] * half_size };
    return triangle;
}

// Moller-Trumbore. Keep the unclamped shares to test centre coverage.
float3 receiverIntersection(MeshTriangle triangle, float3 ro, float3 rd)
{
    float3 e1 = triangle.p1 - triangle.p0;
    float3 e2 = triangle.p2 - triangle.p0;
    float3 hvec = cross(rd, e2);
    float det = dot(e1, hvec);
    float inv_det = abs(det) > 1e-12 ? (1.0 / det) : 0.0;
    float3 svec = ro - triangle.p0;
    float3 qvec = cross(svec, e1);
    return float3(dot(svec, hvec), dot(rd, qvec), dot(e2, qvec)) * inv_det;
}

bool coversCenter(float3 uvt)
{
    return all(uvt >= 0.0) && uvt.z > 0.0 && uvt.x + uvt.y <= 1.0 && isfinite(uvt.z);
}
#endif

#if WIRE_VIEW
import view_wire;
#include "raster_camera.slang"
#include "raster_faces.slang"
RWStructuredBuffer<float> wire_coverage;

// In homogeneous pixel coordinates each triangle side is a line, including
// the sides of triangles that cross the near plane.
float3 wire_project(float3 point)
{
    float3 relative = point - cam.eye;
    float depth = dot(relative, cam.forward);
    float x = (dot(relative, cam.right) - cam.shift_x * depth) * cam.inv_half_x;
    float y = -(dot(relative, cam.up) - cam.shift_y * depth) * cam.inv_half_y;
    return float3((float2(x, y) + depth) * (0.5 * float2(frame.size)), depth);
}

float wire_at(uint2 vis, float2 sample_at)
{
    if (vis.x == EMPTY_VIS) return 0.0;
    uint kind = vis.x >> 28u;
    uint row = vis.x & 0x0fffffffu;
    float3 a, b, c;
    if (kind == KIND_PLANE)
    {
        PlaneRest p = planes[row];
        uint first = 3u * vis.y;
        a = p.middle + rotate(p.turn, float3(QUAD_UV[first] * p.size.xy, 0.5 * p.size.z));
        b = p.middle + rotate(p.turn, float3(QUAD_UV[first + 1u] * p.size.xy, 0.5 * p.size.z));
        c = p.middle + rotate(p.turn, float3(QUAD_UV[first + 2u] * p.size.xy, 0.5 * p.size.z));
    }
    else
    {
        PieceRest r = rest[row];
        PieceNow n = now[row];
        float3 middle = pieceMiddle(r, n);
        float3 half_size = 0.5 * n.size;
#if MESHES
        if (kind == KIND_MESH || kind == KIND_MESH_LOD)
        {
#if COPY_BITS
            uint hit_row = copy_rest[row].first != NO_COPY ? rowInCopy(row, 0u) : row;
            if (isInCopy(hit_row))
            {
                CopyRest k = copy_rest[row];
                PieceRest body = rest[storedRow(hit_row)];
                float3 m_grown = n.size / max(r.full_size, float3(1e-8));
                MeshTriangle triangle = receiverTriangle(vis, meshOf(hit_row), 0.5 * body.full_size * k.scale);
                a = n.place + leanBy(k.lean, rotate(n.turn, (body.rest_place * k.scale + rotate(body.rest_turn, triangle.p0)) * m_grown));
                b = n.place + leanBy(k.lean, rotate(n.turn, (body.rest_place * k.scale + rotate(body.rest_turn, triangle.p1)) * m_grown));
                c = n.place + leanBy(k.lean, rotate(n.turn, (body.rest_place * k.scale + rotate(body.rest_turn, triangle.p2)) * m_grown));
            }
            else
            {
                MeshTriangle triangle = receiverTriangle(vis, meshOf(hit_row), half_size);
                a = middle + rotate(n.turn, triangle.p0);
                b = middle + rotate(n.turn, triangle.p1);
                c = middle + rotate(n.turn, triangle.p2);
            }
#else
            MeshTriangle triangle = receiverTriangle(vis, meshOf(row), half_size);
            a = middle + rotate(n.turn, triangle.p0);
            b = middle + rotate(n.turn, triangle.p1);
            c = middle + rotate(n.turn, triangle.p2);
#endif
        }
        else
#endif
        {
            float3 points[3];
            [unroll]
            for (uint i = 0u; i < 3u; ++i)
            {
                uint corner = BOX_CORNERS[3u * vis.y + i];
                float3 sign = select((corner & uint3(1u, 2u, 4u)) != 0u, float3(1.0), float3(-1.0));
                points[i] = middle + rotate(n.turn, half_size * sign);
            }
            a = points[0]; b = points[1]; c = points[2];
        }
    }

    return wireCoverage(wire_project(a), wire_project(b), wire_project(c), sample_at, cam.z_near);
}
#endif

// Reconstructs compact 32-byte FastHit (and optional skin uint2 + material family) from one visibility sample.
void reconstruct(uint2 vis, inout Ray ray, uint2 pixel, bool at_center, uint2 samples[4],
    out FastHit hit, out uint piece_out, out uint2 skin_out, out uint family_out, out uint face_normal, out bool used_msaa0)
{
    hit = { float3(0.0), -1.0, 0u, 0u, NO_PIECE, 0u };
    piece_out = NO_PIECE;
    skin_out = uint2(0, 0);
    family_out = NONE;
    face_normal = 0u;
    used_msaa0 = false;
    if (vis.x == EMPTY_VIS) return;

    uint kind = vis.x >> 28u;
    uint id = vis.x & 0x0fffffffu;
    uint prim = vis.y;

    if (kind == KIND_PLANE)
    {
        PlaneRest p = planes[id];
        float3 from = rotateBack(p.turn, ray.from - p.middle);
        float3 way = rotateBack(p.turn, ray.way);
        float denom = abs(way.z) > 1e-8 ? way.z : (way.z >= 0.0 ? 1e-8 : -1e-8);
        float t = max((0.5 * p.size.z - from.z) / denom, 1e-4);
        float3 place = ray.from + ray.way * t;
        hit = fastPackHit(place, t, rotate(p.turn, float3(0, 0, 1)), p.object, NO_PIECE, float3(1.0));
        Named n;
        if (findNamed(hit.object, n)) family_out = n.family;
        return;
    }

    PieceRest r = rest[id];
    PieceNow n = now[id];
    float3 mid = pieceMiddle(r, n);
    float3 half_size = 0.5 * n.size;

#if MESHES
    if (kind == KIND_MESH || kind == KIND_MESH_LOD)
    {
#if COPY_BITS
        uint hit_row = copy_rest[id].first != NO_COPY ? rowInCopy(id, 0u) : id;
        bool in_copy = isInCopy(hit_row);
        PieceRest mr = restOf(hit_row);
        CopyRest k = copy_rest[id];
        PieceRest body = in_copy ? rest[storedRow(hit_row)] : r;
        float3 m_grown = n.size / max(r.full_size, float3(1e-8));
        float4 m_turn = in_copy ? turnOf(n.turn, body.rest_turn) : n.turn;
        float3 m_size = in_copy ? body.full_size * k.scale : n.size;
        float3 m_half = 0.5 * m_size;
        float3 ro = in_copy
            ? rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, ray.from - n.place)) / m_grown - body.rest_place * k.scale)
            : rotateBack(n.turn, ray.from - mid);
        float3 rd = in_copy
            ? rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, ray.way)) / m_grown)
            : rotateBack(n.turn, ray.way);
#else
        uint hit_row = id;
        bool in_copy = false;
        PieceRest mr = r;
        float4 m_turn = n.turn;
        float3 m_size = n.size;
        float3 m_half = half_size;
        float3 ro = rotateBack(n.turn, ray.from - mid);
        float3 rd = rotateBack(n.turn, ray.way);
#endif
        MeshRest m = meshOf(hit_row);
        MeshTriangle triangle = receiverTriangle(vis, m, m_half);
        float3 uvt = receiverIntersection(triangle, ro, rd);
        if (at_center && !coversCenter(uvt))
        {
            // A surface bucket may span several triangles. Clamping a centre
            // ray to the first sample's triangle can move the shadow origin
            // far along an edge. Try the other triangles from this bucket.
            float nearest = FARTHEST;
            uint2 previous = vis;
            for (uint i = 1u; i < 4u; i++)
            {
                uint2 candidate = samples[i];
                if (all(candidate == vis) || all(candidate == previous)) continue;
                previous = candidate;
                MeshTriangle other = receiverTriangle(candidate, m, m_half);
                float3 other_uvt = receiverIntersection(other, ro, rd);
                if (coversCenter(other_uvt) && other_uvt.z < nearest)
                {
                    triangle = other;
                    uvt = other_uvt;
                    nearest = other_uvt.z;
                    prim = candidate.y;
                    kind = candidate.x >> 28u;
                }
            }
            if (nearest == FARTHEST)
            {
                // Coverage can surround a subpixel gap. Use the actual
                // raster sample, just as when the pixel spans two buckets.
                ray = cameraRay(pixel, MSAA4[0]);
                used_msaa0 = true;
#if COPY_BITS
                rd = in_copy
                    ? rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, ray.way)) / m_grown)
                    : rotateBack(n.turn, ray.way);
#else
                rd = rotateBack(m_turn, ray.way);
#endif
                uvt = receiverIntersection(triangle, ro, rd);
            }
        }

        bool is_lod = (kind == KIND_MESH_LOD);
        uint3 tri = triangle.corners;
        uint3 cidx = tri + m.first_corner;
        float3 p0 = triangle.p0, p1 = triangle.p1, p2 = triangle.p2;
        float3 e1 = p1 - p0, e2 = p2 - p0;
        float u = uvt.x, v = uvt.y, t = uvt.z;
        if (!isfinite(u) || !isfinite(v) || !isfinite(t) || t <= 0.0)
        {
            u = 1.0 / 3.0;
            v = 1.0 / 3.0;
            float3 center = (p0 + p1 + p2) * (1.0 / 3.0);
            t = max(dot(center - ro, rd), 1e-4);
        }
        u = saturate(u);
        v = saturate(v);
        if (u + v > 1.0)
        {
            float inv = 1.0 / (u + v);
            u *= inv;
            v *= inv;
        }
        float2 shares = float2(u, v);
        float3 w = float3(1.0 - u - v, u, v);

        // Smooth normal + Hanika shadow terminator shift (matches meshFace in world.slang).
        float3 n0 = normalize(unfoldNormal(mesh_normals[cidx.x]) * m.size / m_size);
        float3 n1 = normalize(unfoldNormal(mesh_normals[cidx.y]) * m.size / m_size);
        float3 n2 = normalize(unfoldNormal(mesh_normals[cidx.z]) * m.size / m_size);
        float3 local_place = w.x * p0 + w.y * p1 + w.z * p2;
        float3 local_norm = w.x * n0 + w.y * n1 + w.z * n2;
        float3 face = cross(e1, e2);
        if (dot(face, rd) > 0.0) face = -face;
        float3 world_face = float3(0.0);
        if (dot(face, face) > 0.0)
        {
#if COPY_BITS
            float3 wf = in_copy
                ? rotate(n.turn, rotate(body.rest_turn, normalize(face)) / m_grown)
                : rotate(n.turn, normalize(face));
            if (in_copy) wf.z -= dot(k.lean, wf.xy);
            world_face = normalize(wf);
#else
            world_face = rotate(m_turn, normalize(face));
#endif
        }
        if (is_lod)
            face_normal = LOD_RECEIVER_FACE;
        else if (dot(face, face) > 0.0)
            face_normal = pack_normal(world_face);
        if (dot(local_norm, local_norm) < 1e-8) local_norm = face;
        float side = dot(local_norm, face) < 0.0 ? -1.0 : 1.0;
        local_norm = normalize(side * local_norm);

        float3 shift = float3(0.0);
        float3 sn0 = side * n0;
        float3 sn1 = side * n1;
        float3 sn2 = side * n2;
        shift -= w.x * min(dot(local_place - p0, sn0), 0.0) * sn0;
        shift -= w.y * min(dot(local_place - p1, sn1), 0.0) * sn1;
        shift -= w.z * min(dot(local_place - p2, sn2), 0.0) * sn2;
        float face_len2 = dot(face, face);
        float bend = face_len2 > 0.0 ? smoothstep(0.998, 0.985, dot(face * rsqrt(face_len2), local_norm)) : 0.0;
        float3 lifted = local_place + shift;
        float rem = 2.5 * bend * (w.x * max(dot(p0 - lifted, local_norm), 0.0)
                                + w.y * max(dot(p1 - lifted, local_norm), 0.0)
                                + w.z * max(dot(p2 - lifted, local_norm), 0.0));
        shift += rem * local_norm;

#if POOL_MESHES
        if (meshKeepsHitPlace(m)) shift = float3(0.0);
#endif

#if COPY_BITS
        float3 world_place = in_copy
            ? n.place + leanBy(k.lean, rotate(n.turn, (body.rest_place * k.scale + rotate(body.rest_turn, local_place + shift)) * m_grown))
            : mid + rotate(n.turn, local_place + shift);
        float3 world_norm = in_copy
            ? rotate(n.turn, rotate(body.rest_turn, local_norm) / m_grown)
            : rotate(n.turn, local_norm);
        if (in_copy) world_norm.z -= dot(k.lean, world_norm.xy);
        // When a multi-km mesh (or copy) sits far from the origin, mid + local_place cancels
        // large float32 coordinates near the camera. Keep the hit past that ULP.
        float3 wp_abs = abs(world_place);
        float world_scale = max(wp_abs.x, max(wp_abs.y, wp_abs.z));
        float3 ms_abs = in_copy
            ? (abs(n.place) + abs(body.rest_place * k.scale * m_grown) + m_half * m_grown)
            : (abs(mid) + half_size);
        float mesh_scale = max(ms_abs.x, max(ms_abs.y, ms_abs.z));
        if (mesh_scale > 2.0 * max(world_scale, 1.0) && dot(face, face) > 0.0
#if POOL_MESHES
            && !meshKeepsHitPlace(m)
#endif
        )
            world_place += world_face * (2e-6 * (mesh_scale - world_scale));
        float3 hit_n = facingRay(normalize(world_norm), ray.way);
        float3 hit_col = mr.colour * meshColourFromTri(m, tri, shares);
        hit = fastPackHit(world_place, t, hit_n, mr.object, hit_row, hit_col);
#else
        float3 world_place = mid + rotate(m_turn, local_place + shift);
        float3 wp_abs = abs(world_place);
        float world_scale = max(wp_abs.x, max(wp_abs.y, wp_abs.z));
        float3 ms_abs = abs(mid) + half_size;
        float mesh_scale = max(ms_abs.x, max(ms_abs.y, ms_abs.z));
        if (mesh_scale > 2.0 * max(world_scale, 1.0) && dot(face, face) > 0.0
#if POOL_MESHES
            && !meshKeepsHitPlace(m)
#endif
        )
            world_place += world_face * (2e-6 * (mesh_scale - world_scale));
        float3 hit_n = facingRay(rotate(m_turn, local_norm), ray.way);
        float3 hit_col = mr.colour * meshColourFromTri(m, tri, shares);
        hit = fastPackHit(world_place, t, hit_n, mr.object, hit_row, hit_col);
#endif
        piece_out = mr.id;
        uint2 qshares = uint2(saturate(shares) * 65535.0 + 0.5);
        skin_out = uint2(is_lod ? (prim | LOD_SKIN_BIT) : prim, qshares.x | (qshares.y << 16u));

        Named nm;
        if (findNamed(hit.object, nm))
        {
#if SKINS
            if (nm.parts != 0u)
            {
#if LOD_MESHLETS
                uint part = is_lod ? lodPartOf(prim) : meshPartOf(hit_row, prim);
#else
                uint part = meshPartOf(hit_row, prim);
#endif
                nm = part_named[nm.parts - 1u + part];
            }
#endif
            family_out = nm.family;
        }
        return;
    }
#endif

    // KIND_BOX: intersect ray with box in piece-local space.
    float3 ro = rotateBack(n.turn, ray.from - mid);
    float3 rd = rotateBack(n.turn, ray.way);
    float3 safe = select(abs(rd) < 1e-9, float3(1e-9), rd);
    float3 t0 = (-half_size - ro) / safe;
    float3 t1 = ( half_size - ro) / safe;
    float3 tmin3 = min(t0, t1);
    float3 tmax3 = max(t0, t1);
    float t_enter = max(tmin3.x, max(tmin3.y, tmin3.z));
    float t_exit = min(tmax3.x, min(tmax3.y, tmax3.z));

    uint side = prim / 2u;
    float3 face_n = float3(0.0);
    if (side == 0u) face_n = float3(-1, 0, 0);
    else if (side == 1u) face_n = float3(1, 0, 0);
    else if (side == 2u) face_n = float3(0, -1, 0);
    else if (side == 3u) face_n = float3(0, 1, 0);
    else if (side == 4u) face_n = float3(0, 0, -1);
    else face_n = float3(0, 0, 1);

    float t;
    float3 local_n = face_n;
    if (t_enter <= t_exit && t_exit > 0.0)
    {
        t = t_enter > 0.0 ? t_enter : t_exit;
        if (t_enter > 0.0)
        {
            if (tmin3.x >= tmin3.y && tmin3.x >= tmin3.z) local_n = float3(rd.x < 0.0 ? 1.0 : -1.0, 0.0, 0.0);
            else if (tmin3.y >= tmin3.z) local_n = float3(0.0, rd.y < 0.0 ? 1.0 : -1.0, 0.0);
            else local_n = float3(0.0, 0.0, rd.z < 0.0 ? 1.0 : -1.0);
        }
    }
    else
    {
        // Grazing edge fallback: intersect plane of rasterized face directly.
        float plane_d = dot(abs(face_n), half_size);
        float denom = dot(rd, face_n);
        t = abs(denom) > 1e-8 ? max((plane_d - dot(ro, face_n)) / denom, 1e-4) : max(dot(-ro, rd), 1e-4);
    }

    float3 world_place = ray.from + ray.way * t;
#if COPY_BITS
    uint hit_row = copy_rest[id].first != NO_COPY ? rowInCopy(id, 0u) : id;
    PieceRest br = restOf(hit_row);
#else
    uint hit_row = id;
    PieceRest br = r;
#endif
    hit = fastPackHit(world_place, t, rotate(n.turn, local_n), br.object, hit_row, br.colour);
    piece_out = br.id;
    Named nm;
    if (findNamed(hit.object, nm)) family_out = nm.family;
}

// Key identifying whether two MSAA samples belong to the same surface bucket.
uint sampleKey(uint2 vis)
{
    if (vis.x == EMPTY_VIS) return EMPTY_VIS;
    uint kind = vis.x >> 28u;
    uint id = vis.x & 0x0fffffffu;
#if MESHES && SKINS
    if (kind == KIND_MESH || kind == KIND_MESH_LOD)
    {
#if COPY_BITS
        uint part_row = copy_rest[id].first != NO_COPY ? rowInCopy(id, 0u) : id;
#else
        uint part_row = id;
#endif
#if LOD_MESHLETS
        uint part = (kind == KIND_MESH_LOD) ? lodPartOf(vis.y) : meshPartOf(part_row, vis.y);
#else
        uint part = meshPartOf(part_row, vis.y);
#endif
        return (id & 0x00ffffffu) | ((part & 0x0fu) << 24u) | (KIND_MESH << 28u);
    }
#endif
    if (kind == KIND_BOX)
    {
        // Include box face (0..5) so sharp step tread/riser edges get full 4x MSAA!
        uint face = vis.y / 2u;
        return (id & 0x00ffffffu) | ((face & 0x07u) << 24u) | (kind << 28u);
    }
    return vis.x;
}

uint edgeGroups(uint2 s[4], out uint rep[4], out uint wt[4])
{
    uint k[4];
    [unroll]
    for (uint i = 0; i < 4; i++) k[i] = sampleKey(s[i]);
    uint unique_count = 0u;
    [unroll]
    for (uint i = 0; i < 4; i++)
    {
        uint found = 4u;
        for (uint j = 0; j < unique_count; j++)
        {
            if (k[rep[j]] == k[i])
            {
                found = j;
                break;
            }
        }
        if (found < 4u)
        {
            wt[found] += 1u;
        }
        else
        {
            rep[unique_count] = i;
            wt[unique_count] = 1u;
            unique_count += 1u;
        }
    }

    return unique_count;
}

void writeEdges(uint at, uint2 pixel, uint2 s[4], uint rep[4], uint wt[4], uint unique_count, uint base)
{
    uint e_lo = 0u, e_hi = 0u;
    uint ewt[3] = { 0u, 0u, 0u };
    for (uint j = 1u; j < unique_count; j++)
    {
        uint slot = base + (j - 1u);
        Ray rj = cameraRay(pixel, MSAA4[rep[j]]);
        FastHit hj;
        uint piecej;
        uint2 skinj;
        uint famj;
        uint facej;
        bool dummy_msaa0;
        reconstruct(s[rep[j]], rj, pixel, false, s, hj, piecej, skinj, famj, facej, dummy_msaa0);
        edge_hits[slot] = hj;
        edge_pixels[slot] = fastPackEdgePixel(at, rep[j]);
#if MESHES
        edge_face_normals[slot] = facej;
#endif
#if SKINS || PATTERNS
        edge_skins[slot] = skinj;
#endif
        if (famj != NONE)
        {
            uint b = min(famj, 63u);
            if (b < 32u) e_lo |= (1u << b); else e_hi |= (1u << (b - 32u));
        }
        ewt[j - 1u] = wt[j];
    }
    if (e_lo != 0u) InterlockedOr(edge_counter[2], e_lo);
    if (e_hi != 0u) InterlockedOr(edge_counter[3], e_hi);
    msaa_meta[at] = fastPackMsaaMeta(base, unique_count, rep[0], ewt[0], ewt[1], ewt[2], false);
}

#if EDGE_REPLAY
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint lane = gtid.y * 8u + gtid.x;
    uint2 samples[4];
    uint rep[4];
    uint wt[4];
    uint extra = 0u;
    if (all(id.xy < frame.size))
    {
        [unroll]
        for (uint i = 0u; i < 4u; i++) samples[i] = vis_ms.Load(int2(id.xy), int(i));
        extra = edgeGroups(samples, rep, wt) - 1u;
    }
    g_pixel_demand[lane] = extra;
    GroupMemoryBarrierWithGroupSync();
    if (extra == 0u) return;

    // The global tile prefix and the lane order define a stable whole-pixel range.
    uint tile = gid.y * rparams.tiles_x + gid.x;
    uint base = edge_block_offsets[tile / 256u] + edge_tile_offsets[tile];
    for (uint before = 0u; before < lane; before++) base += g_pixel_demand[before];

    uint at = id.y * frame.size.x + id.x;
    if (base + extra <= rparams.max_edges)
    {
        writeEdges(at, id.xy, samples, rep, wt, extra + 1u, base);
        InterlockedAdd(edge_counter[0], extra);
    }
    else
    {
        InterlockedAdd(edge_counter[1], extra);
        msaa_meta[at] = fastPackMsaaMeta(0u, 1u, rep[0], 0u, 0u, 0u, true);
    }
}
#else
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    if (gtid.x == 0u && gtid.y == 0u)
    {
        g_tile_lo = 0u;
        g_tile_hi = 0u;
        g_tile_demand = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint fam_lo = 0u, fam_hi = 0u;
    bool inside = all(id.xy < frame.size);
    if (inside)
    {
        uint at = id.y * frame.size.x + id.x;
        uint2 s[4];
        [unroll]
        for (uint i = 0; i < 4; i++)
            s[i] = vis_ms.Load(int2(id.xy), int(i));

        // Sky fast path: all 4 MSAA samples empty -> write only 8 bytes (distance=-1, msaa_meta=0).
        if (s[0].x == EMPTY_VIS && s[1].x == EMPTY_VIS && s[2].x == EMPTY_VIS && s[3].x == EMPTY_VIS)
        {
#if WIRE_VIEW
            wire_coverage[at] = 0.0;
#endif
            hits[at].distance = -1.0;
            msaa_meta[at] = 0u;
            if (rparams.write_layers != 0u)
            {
                out_ids[at] = uint2(0u, 0u);
                out_depth[at] = 0.0;
            }
        }
        else
        {
#if WIRE_VIEW
        float wire = 0.0;
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            wire += wire_at(s[i], float2(id.xy) + MSAA4[i]);
        wire_coverage[at] = 0.25 * wire;
#endif

        uint rep[4];
        uint wt[4];
        uint unique_count = edgeGroups(s, rep, wt);

        // Bucket 0: if all 4 samples agree, evaluate at pixel center (0.5, 0.5) for crispest shading;
        // otherwise evaluate at the representative MSAA sample offset.
        float2 off0 = unique_count == 1u ? float2(0.5, 0.5) : MSAA4[rep[0]];
        Ray ray0 = cameraRay(id.xy, off0);
        FastHit hit0;
        uint piece0;
        uint2 skin0;
        uint fam0;
        uint face0;
        bool used_msaa0;
        reconstruct(s[0], ray0, id.xy, unique_count == 1u, s, hit0, piece0, skin0, fam0, face0, used_msaa0);
        hits[at] = hit0;
#if MESHES
        face_normals[at] = face0;
#endif
#if SKINS || PATTERNS
        skins[at] = skin0;
#endif
        if (fam0 != NONE)
        {
            uint b = min(fam0, 63u);
            if (b < 32u) fam_lo |= (1u << b); else fam_hi |= (1u << (b - 32u));
        }

        if (rparams.write_layers != 0u)
        {
            out_ids[at] = hit0.distance >= 0.0 ? uint2(hit0.object, piece0) : uint2(0u, 0u);
            float3 cam_fwd = normalize(frame.middle);
            out_depth[at] = hit0.distance >= 0.0 ? dot(hit0.place - frame.eye, cam_fwd) : 0.0;
        }

        if (unique_count == 1u)
        {
            msaa_meta[at] = fastPackMsaaMeta(0u, 1u, 0u, 0u, 0u, 0u, used_msaa0);
        }
        else
        {
            uint extra = unique_count - 1u;
            uint base;
            InterlockedAdd(g_tile_demand, extra);
            InterlockedAdd(edge_counter[0], extra, base);
            if (base + extra <= rparams.max_edges)
            {
                writeEdges(at, id.xy, s, rep, wt, unique_count, base);
            }
            else
            {
                InterlockedAdd(edge_counter[1], extra);
                msaa_meta[at] = fastPackMsaaMeta(0u, 1u, rep[0], 0u, 0u, 0u, true);
            }
        }
        }
    }

    if (fam_lo != 0u) InterlockedOr(g_tile_lo, fam_lo);
    if (fam_hi != 0u) InterlockedOr(g_tile_hi, fam_hi);
    GroupMemoryBarrierWithGroupSync();

    if (gtid.x == 0u && gtid.y == 0u && gid.x < rparams.tiles_x)
    {
        edge_tile_demand[gid.y * rparams.tiles_x + gid.x] = g_tile_demand;
        uint tile_coord = gid.x | (gid.y << 16u);
        for (uint s = 0u; s < rparams.surface_count; s++)
        {
            uint fam = rparams.surface_families[s >> 2u][s & 3u];
            uint b = min(fam, 63u);
            uint word = b < 32u ? g_tile_lo : g_tile_hi;
            if ((word & (1u << (b & 31u))) != 0u)
            {
                uint pos;
                InterlockedAdd(tile_indirect[s * 3u], 1u, pos);
                tile_lists[s * rparams.total_tiles + pos] = tile_coord;
            }
        }
    }
}

#endif
