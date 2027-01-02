// Shared read-only scene, lighting, reflection, cutout, skin, and light-grid
// buffers for Fast shading and light-grid bake passes (`shade`, `mirror`,
// `bounce_columns`, `light_grid_bake`).
//
// One fixed `ParameterBlock` layout keeps every Fast shader within Metal's
// 31 direct buffer slots (0..30) while mapping to descriptor set 1 on Vulkan
// with identical generated math and zero per-shader exceptions.
#ifndef RENDOM_FAST_ARGS
#define RENDOM_FAST_ARGS

#include "look.slang"
#include "fast_gbuf.slang"
#include "bounce_samples.slang"
#include "fast_shadow_types.slang"
#include "fast_cut_types.slang"
#include "mesh_skin_types.slang"

// Single source of truth generating both `struct FastArgs` fields and their
// module-level aliases in exact order (47 fields, 376 bytes on Metal).
#define FAST_ARGS_BUFFERS(ONE) \
    /* Core G-buffer, stage, lighting, and piece/shape tables */ \
    ONE(FastHit, hits) \
    ONE(FastShown, shown) \
    ONE(LookStage, stage) \
    ONE(Lamp, lamps) \
    ONE(Spot, spots) \
    ONE(Brief, briefs) \
    ONE(Cluster, clusters) \
    ONE(BounceSample, bounce_columns) \
    ONE(Named, named) \
    ONE(PieceNow, now) \
    ONE(PlaneRest, planes) \
    ONE(uint, face_normals) \
    ONE(uint2, shape_rows) \
    ONE(float4, shape_faces) \
    ONE(uint, msaa_meta) \
    ONE(uint, edge_pixels) \
    /* Alpha-cutout ray queries (`fast_cuts.slang`) */ \
    ONE(CutMesh, cut_meshes) \
    ONE(CutPart, cut_parts) \
    ONE(float2, cut_uv) \
    ONE(uint, cut_dots) \
    ONE(uint3, cut_triangles) \
    ONE(float3, cut_corners) \
    /* Reflection & surface-bounce scene tables (`water_reflection.slang`) */ \
    ONE(uint3, refl_triangles) \
    ONE(float3, refl_corners) \
    ONE(uint, refl_colours) \
    ONE(PieceNow, refl_now) \
    ONE(Named, refl_named) \
    ONE(FastHit, refl_view_hits) \
    ONE(FastShown, refl_view_surfaces) \
    ONE(Plain, refl_plain) \
    ONE(Stone, refl_stone) \
    ONE(Pane, refl_pane) \
    ONE(Metal, refl_metal) \
    ONE(Mesh, refl_mesh_look) \
    ONE(uint, bounce_tints) \
    /* Mesh skin & material tables (`mesh_skin.slang`) */ \
    ONE(uint2, skins) \
    ONE(uint3, mesh_triangles) \
    ONE(float3, mesh_corners) \
    ONE(MeshSkin, mesh_skins) \
    ONE(MeshPart, mesh_parts) \
    ONE(MeshMaterial, mesh_materials) \
    ONE(float2, mesh_uv) \
    ONE(uint, mesh_texels) \
    ONE(MeshPaint, mesh_overpaints) \
    /* Light grid (`light_grid.slang`) */ \
    ONE(uint4, lg_sh) \
    ONE(float4, lg_offsets) \
    ONE(uint, lg_vis)

#define FAST_ARGS_FIELD(T, N) StructuredBuffer<T> N;
#define FAST_ARGS_ALIAS(T, N) static const StructuredBuffer<T> N = fast_args.N;

struct FastArgs
{
    FAST_ARGS_BUFFERS(FAST_ARGS_FIELD)
};

ParameterBlock<FastArgs> fast_args;
FAST_ARGS_BUFFERS(FAST_ARGS_ALIAS)

#undef FAST_ARGS_FIELD
#undef FAST_ARGS_ALIAS
#undef FAST_ARGS_BUFFERS

#endif
