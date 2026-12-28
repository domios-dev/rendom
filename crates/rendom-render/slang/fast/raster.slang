// Vulkan 1.3 dynamic-rendering 4x MSAA visibility rasterizer.
// Writes compact per-sample (packed_kind_and_row, prim_id) into R32G32_UINT with reversed-Z depth.
import piece;

static const uint KIND_MESH     = 1u;
static const uint KIND_BOX      = 2u;
static const uint KIND_PLANE    = 3u;
static const uint KIND_MESH_LOD = 4u;
static const uint SEEN_CAMERA   = 1u;

#if MODE != 3
#include "raster_camera.slang"
#endif

#if MODE == 0 || MODE == 5
struct DrawPush
{
    uint row;
    uint first_corner;
    uint kind;
    uint first_tri;
};
[[vk::push_constant]] ConstantBuffer<DrawPush> draw;
#elif MODE == 4
struct LodDrawPush
{
    uint base_draw;
};
[[vk::push_constant]] ConstantBuffer<LodDrawPush> lod_base;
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

#if MODE == 0 || MODE == 1 || MODE == 4 || MODE == 5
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

#if MODE != 3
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
