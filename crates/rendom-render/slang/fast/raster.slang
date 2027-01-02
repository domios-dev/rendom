// Vulkan 1.3 dynamic-rendering 4x MSAA visibility rasterizer.
// Writes compact per-sample (packed_kind_and_row, prim_id) into R32G32_UINT with reversed-Z depth.
import piece;

static const uint KIND_MESH     = 1u;
static const uint KIND_BOX      = 2u;
static const uint KIND_PLANE    = 3u;
static const uint KIND_MESH_LOD = 4u;
static const uint SEEN_CAMERA   = 1u;

#if MODE != 3 && MODE != 8
#include "raster_camera.slang"
#endif

#if MODE == 0 || MODE == 5 || MODE == 6 || MODE == 7
struct DrawPush
{
    uint row;
    uint first_corner;
    uint kind;
    uint first_tri;
};
RENDOM_PUSH_CONSTANT ConstantBuffer<DrawPush> draw;
#elif MODE == 4
struct LodDrawPush
{
    uint base_draw;
};
RENDOM_PUSH_CONSTANT ConstantBuffer<LodDrawPush> lod_base;
struct MeshletDrawMeta
{
    uint row;
    uint first_corner;
    uint first_prim;
    uint _pad;
};
#endif

#if MODE == 2
struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;
};
#endif

#if MODE == 0 || MODE == 1 || MODE == 4 || MODE == 5 || MODE == 6 || MODE == 7
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
#endif
#if MODE == 0
StructuredBuffer<float3> mesh_corners;
#elif MODE == 5
struct CopyRest
{
    uint first;
    uint model;
    float scale;
    float2 lean;
    uint number;
    uint row_of;
};
StructuredBuffer<CopyRest> copy_rest;
StructuredBuffer<uint> copy_mesh_rows;
StructuredBuffer<float3> mesh_corners;
#elif MODE == 6
StructuredBuffer<uint> mesh_of;
StructuredBuffer<float3> mesh_corners;
#define CUT_SET1 1
#include "fast_cuts.slang"
#elif MODE == 7
struct CopyRest
{
    uint first;
    uint model;
    float scale;
    float2 lean;
    uint number;
    uint row_of;
};
StructuredBuffer<CopyRest> copy_rest;
StructuredBuffer<uint> copy_mesh_rows;
StructuredBuffer<uint> mesh_of;
StructuredBuffer<float3> mesh_corners;
#define CUT_SET1 1
#include "fast_cuts.slang"
#elif MODE == 8
#include "rendom/bindings.slang"
#include "rendom/shape_ref.slang"
struct MeshRest
{
    ShapeRef shape;
    uint first_triangle;
    uint first_corner;
    float3 size;
    uint first_colour;
    uint solid;
    uint asks;
};
RENDOM_READ_BUFFER(MeshRest, meshes, 0, 1);
#define CUT_SET1 1
#include "fast_cuts.slang"
#elif MODE == 4
StructuredBuffer<float3> mesh_corners;
StructuredBuffer<MeshletDrawMeta> lod_draws;
#elif MODE == 1
StructuredBuffer<uint> box_rows;
#elif MODE == 2
StructuredBuffer<PlaneRest> planes;
#endif

#if MODE == 1 || MODE == 2
#include "raster_faces.slang"
#endif

struct VSOut
{
    float4 pos : SV_Position;
    nointerpolation uint packed : TEXCOORD0;
    nointerpolation uint first_tri : TEXCOORD1;
};

#if MODE == 6 || MODE == 7 || MODE == 8
struct VSOutCutout
{
    float4 pos : SV_Position;
    nointerpolation uint packed : TEXCOORD0;
    nointerpolation uint first_tri : TEXCOORD1;
    nointerpolation uint mesh_idx : TEXCOORD2;
    float2 uv : TEXCOORD3;
};
#endif

#if MODE != 3 && MODE != 8
// Projects a world-space point into Vulkan NDC (Y down, reversed-Z: near -> 1.0, inf -> 0.0).
float4 projectWorld(float3 w)
{
    float3 rel = w - cam.eye;
    float d = dot(rel, cam.forward);
    float cx = (dot(rel, cam.right) - cam.shift_x * d) * cam.inv_half_x;
    float cy = -(dot(rel, cam.up) - cam.shift_y * d) * cam.inv_half_y;
    return float4(cx, cy, cam.z_near, d);
}
#endif

#if MODE == 0
[shader("vertex")]
VSOut vs_mesh(uint vid : SV_VertexID)
{
    VSOut o;
    uint row = draw.row;
    o.packed = (draw.kind << 28u) | row;
    o.first_tri = draw.first_tri;
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    float3 u = mesh_corners[draw.first_corner + vid];
    float3 w = pieceMiddle(r, n) + rotate(n.turn, u * (0.5 * n.size));
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 4
[shader("vertex")]
VSOut vs_mesh_lod(uint vid : SV_VertexID, uint draw_id : SV_DrawIndex)
{
    VSOut o;
    MeshletDrawMeta meta = lod_draws[lod_base.base_draw + draw_id];
    uint row = meta.row;
    o.packed = (KIND_MESH_LOD << 28u) | row;
    o.first_tri = meta.first_prim;
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    float3 u = mesh_corners[meta.first_corner + vid];
    float3 w = pieceMiddle(r, n) + rotate(n.turn, u * (0.5 * n.size));
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 5
[shader("vertex")]
VSOut vs_mesh_instanced(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    uint row = copy_mesh_rows[draw.row + iid];
    o.packed = (draw.kind << 28u) | row;
    o.first_tri = draw.first_tri;
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    CopyRest k = copy_rest[row];
    PieceRest body = rest[k.first];
    float3 u = mesh_corners[draw.first_corner + vid];
    float3 local = u * (0.5 * body.full_size * k.scale);
    float3 in_model = rotate(body.rest_turn, local) + body.rest_place * k.scale;
    float3 grown = n.size / max(r.full_size, float3(1e-8));
    float3 p = rotate(n.turn, in_model * grown);
    float3 w = n.place + float3(p.xy + k.lean * p.z, p.z);
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 1
[shader("vertex")]
VSOut vs_boxes(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    uint row = box_rows[iid];
    o.packed = (KIND_BOX << 28u) | row;
    o.first_tri = 0u;
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    uint c = BOX_CORNERS[vid];
    float3 u = float3((c & 1u) != 0u ? 1.0 : -1.0, (c & 2u) != 0u ? 1.0 : -1.0, (c & 4u) != 0u ? 1.0 : -1.0);
    float3 w = pieceMiddle(r, n) + rotate(n.turn, u * (0.5 * n.size));
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 2
[shader("vertex")]
VSOut vs_planes(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    o.packed = (KIND_PLANE << 28u) | iid;
    o.first_tri = 0u;
    PlaneRest p = planes[iid];
    if ((p.seen & SEEN_CAMERA) == 0u)
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    float2 uv = QUAD_UV[vid];
    float3 local = float3(uv.x * p.size.x, uv.y * p.size.y, 0.5 * p.size.z);
    float3 w = p.middle + rotate(p.turn, local);
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 3
[shader("fragment")]
[earlydepthstencil]
uint2 fs_vis(VSOut inp, uint prim_id : SV_PrimitiveID) : SV_Target0
{
    return uint2(inp.packed, inp.first_tri + prim_id);
}
#endif

#if MODE == 6
[shader("vertex")]
VSOutCutout vs_mesh_cutout(uint vid : SV_VertexID)
{
    VSOutCutout o;
    uint row = draw.row;
    uint mesh_idx = mesh_of[row] - 1u;
    o.packed = (draw.kind << 28u) | row;
    o.first_tri = draw.first_tri;
    o.mesh_idx = mesh_idx;
    o.uv = cut_uv[cut_meshes[mesh_idx].first_uv + vid];
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    float3 u = mesh_corners[draw.first_corner + vid];
    float3 w = pieceMiddle(r, n) + rotate(n.turn, u * (0.5 * n.size));
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 7
[shader("vertex")]
VSOutCutout vs_mesh_instanced_cutout(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOutCutout o;
    uint row = copy_mesh_rows[draw.row + iid];
    CopyRest k = copy_rest[row];
    uint mesh_idx = mesh_of[k.first] - 1u;
    o.packed = (draw.kind << 28u) | row;
    o.first_tri = draw.first_tri;
    o.mesh_idx = mesh_idx;
    o.uv = cut_uv[cut_meshes[mesh_idx].first_uv + vid];
    PieceNow n = now[row];
    if (any(n.size <= 0.0))
    {
        o.pos = float4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    PieceRest r = rest[row];
    PieceRest body = rest[k.first];
    float3 u = mesh_corners[draw.first_corner + vid];
    float3 local = u * (0.5 * body.full_size * k.scale);
    float3 in_model = rotate(body.rest_turn, local) + body.rest_place * k.scale;
    float3 grown = n.size / max(r.full_size, float3(1e-8));
    float3 p = rotate(n.turn, in_model * grown);
    float3 w = n.place + float3(p.xy + k.lean * p.z, p.z);
    o.pos = projectWorld(w);
    return o;
}
#endif

#if MODE == 8
static const float2 CUT_MSAA4[4] = {
    float2(-0.125, -0.375),
    float2( 0.375, -0.125),
    float2(-0.375,  0.125),
    float2( 0.125,  0.375),
};

struct FSVisCutoutOut
{
    uint2 vis : SV_Target0;
    uint cov : SV_Coverage;
};

[shader("fragment")]
FSVisCutoutOut fs_vis_cutout(VSOutCutout inp, uint prim_id : SV_PrimitiveID)
{
    uint tri = inp.first_tri + prim_id;
    MeshRest m = meshes[inp.mesh_idx];
    CutMesh c = cut_meshes[inp.mesh_idx];
    CutPart p = cutFindPart(c, m.first_triangle - c.first_triangle + tri);

    float2 du_raw = ddx(inp.uv);
    float2 dv_raw = ddy(inp.uv);
    float2 du = du_raw * float2(p.size);
    float2 dv = dv_raw * float2(p.size);
    float foot2 = max(abs(du.x * dv.y - du.y * dv.x), 0.25 * max(dot(du, du), dot(dv, dv)));
    float level = 0.5 * log2(max(foot2, 1e-12));
    uint max_lvl = cutMaxLevel(p);

    uint cov = 0u;
    if (level <= 0.0 || max_lvl == 0u)
    {
        [unroll]
        for (uint s = 0u; s < 4u; s++)
        {
            float2 uv_s = inp.uv + CUT_MSAA4[s].x * du_raw + CUT_MSAA4[s].y * dv_raw;
            if (cutBilinear(p, 0u, uv_s) >= 0.5) cov |= (1u << s);
        }
    }
    else
    {
        float clvl = min(level, float(max_lvl));
        float share;
        if (clvl < 1.0)
        {
            float c0 = 0.0;
            [unroll]
            for (uint s = 0u; s < 4u; s++)
            {
                float2 uv_s = inp.uv + CUT_MSAA4[s].x * du_raw + CUT_MSAA4[s].y * dv_raw;
                if (cutBilinear(p, 0u, uv_s) >= 0.5) c0 += 0.25;
            }
            float c1 = cutBilinear(p, 1u, inp.uv);
            share = lerp(c0, c1, clvl);
        }
        else
        {
            uint l0 = uint(floor(clvl));
            uint l1 = min(l0 + 1u, max_lvl);
            share = lerp(cutBilinear(p, l0, inp.uv), cutBilinear(p, l1, inp.uv), frac(clvl));
        }
        if (share <= 0.04) discard;
        // Spatially-stable, frame-invariant 4-sample coverage dither (zero temporal flicker).
        float h = frac(52.9829189 * frac(
            dot(floor(inp.pos.xy), float2(0.06711056, 0.00583715))
            + float((inp.packed ^ prim_id) & 0xfffu) * 0.0173));
        [unroll]
        for (uint s = 0u; s < 4u; s++)
        {
            if (share > (float(s) + h) * 0.25) cov |= (1u << s);
        }
    }
    if (cov == 0u) discard;
    FSVisCutoutOut o;
    o.vis = uint2(inp.packed, tri);
    o.cov = cov;
    return o;
}
#endif
