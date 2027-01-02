// Shared read-only scene, lighting, reflection, cutout, skin, and light-grid
// buffers for Fast shading passes (`shade`, `mirror`, `bounce_columns`).
//
// One fixed `ParameterBlock` layout keeps every Fast shader within Metal's
// 31 direct buffer slots (0..30) while mapping to descriptor set 1 on Vulkan
// with identical generated math and zero per-shader exceptions.
#ifndef RENDOM_FAST_ARGS
#define RENDOM_FAST_ARGS

#include "look.slang"
#include "fast_gbuf.slang"
#include "bounce_samples.slang"

#define RENDOM_TYPES_ONLY 1
#include "fast_shadows.slang"
#include "fast_cuts.slang"
#include "mesh_skin.slang"
#undef RENDOM_TYPES_ONLY

struct FastArgs
{
    // Core G-buffer, stage, lighting, and piece/shape tables
    StructuredBuffer<FastHit> hits;
    StructuredBuffer<FastShown> shown;
    StructuredBuffer<LookStage> stage;
    StructuredBuffer<Lamp> lamps;
    StructuredBuffer<Spot> spots;
    StructuredBuffer<Brief> briefs;
    StructuredBuffer<Cluster> clusters;
    StructuredBuffer<BounceSample> bounce_columns;
    StructuredBuffer<Named> named;
    StructuredBuffer<PieceNow> now;
    StructuredBuffer<PlaneRest> planes;
    StructuredBuffer<uint> face_normals;
    StructuredBuffer<uint2> shape_rows;
    StructuredBuffer<float4> shape_faces;
    StructuredBuffer<uint> msaa_meta;
    StructuredBuffer<uint> edge_pixels;

    // Alpha-cutout ray queries (`fast_cuts.slang`)
    StructuredBuffer<CutMesh> cut_meshes;
    StructuredBuffer<CutPart> cut_parts;
    StructuredBuffer<float2> cut_uv;
    StructuredBuffer<uint> cut_dots;
    StructuredBuffer<uint3> cut_triangles;
    StructuredBuffer<float3> cut_corners;

    // Reflection & surface-bounce scene tables (`water_reflection.slang`)
    StructuredBuffer<uint3> refl_triangles;
    StructuredBuffer<float3> refl_corners;
    StructuredBuffer<uint> refl_colours;
    StructuredBuffer<PieceNow> refl_now;
    StructuredBuffer<Named> refl_named;
    StructuredBuffer<FastHit> refl_view_hits;
    StructuredBuffer<FastShown> refl_view_surfaces;
    StructuredBuffer<Plain> refl_plain;
    StructuredBuffer<Stone> refl_stone;
    StructuredBuffer<Pane> refl_pane;
    StructuredBuffer<Metal> refl_metal;
    StructuredBuffer<Mesh> refl_mesh_look;
    StructuredBuffer<uint> bounce_tints;

    // Mesh skin & material tables (`mesh_skin.slang`)
    StructuredBuffer<uint2> skins;
    StructuredBuffer<uint3> mesh_triangles;
    StructuredBuffer<float3> mesh_corners;
    StructuredBuffer<MeshSkin> mesh_skins;
    StructuredBuffer<MeshPart> mesh_parts;
    StructuredBuffer<MeshMaterial> mesh_materials;
    StructuredBuffer<float2> mesh_uv;
    StructuredBuffer<uint> mesh_texels;
    StructuredBuffer<MeshPaint> mesh_overpaints;

    // Light grid (`light_grid.slang`)
    StructuredBuffer<uint4> lg_sh;
    StructuredBuffer<float4> lg_offsets;
    StructuredBuffer<uint> lg_vis;
};

ParameterBlock<FastArgs> fast_args;

static const StructuredBuffer<FastHit> hits = fast_args.hits;
static const StructuredBuffer<FastShown> shown = fast_args.shown;
static const StructuredBuffer<LookStage> stage = fast_args.stage;
static const StructuredBuffer<Lamp> lamps = fast_args.lamps;
static const StructuredBuffer<Spot> spots = fast_args.spots;
static const StructuredBuffer<Brief> briefs = fast_args.briefs;
static const StructuredBuffer<Cluster> clusters = fast_args.clusters;
static const StructuredBuffer<BounceSample> bounce_columns = fast_args.bounce_columns;
static const StructuredBuffer<Named> named = fast_args.named;
static const StructuredBuffer<PieceNow> now = fast_args.now;
static const StructuredBuffer<PlaneRest> planes = fast_args.planes;
static const StructuredBuffer<uint> face_normals = fast_args.face_normals;
static const StructuredBuffer<uint2> shape_rows = fast_args.shape_rows;
static const StructuredBuffer<float4> shape_faces = fast_args.shape_faces;
static const StructuredBuffer<uint> msaa_meta = fast_args.msaa_meta;
static const StructuredBuffer<uint> edge_pixels = fast_args.edge_pixels;

static const StructuredBuffer<CutMesh> cut_meshes = fast_args.cut_meshes;
static const StructuredBuffer<CutPart> cut_parts = fast_args.cut_parts;
static const StructuredBuffer<float2> cut_uv = fast_args.cut_uv;
static const StructuredBuffer<uint> cut_dots = fast_args.cut_dots;
static const StructuredBuffer<uint3> cut_triangles = fast_args.cut_triangles;
static const StructuredBuffer<float3> cut_corners = fast_args.cut_corners;

static const StructuredBuffer<uint3> refl_triangles = fast_args.refl_triangles;
static const StructuredBuffer<float3> refl_corners = fast_args.refl_corners;
static const StructuredBuffer<uint> refl_colours = fast_args.refl_colours;
static const StructuredBuffer<PieceNow> refl_now = fast_args.refl_now;
static const StructuredBuffer<Named> refl_named = fast_args.refl_named;
static const StructuredBuffer<FastHit> refl_view_hits = fast_args.refl_view_hits;
static const StructuredBuffer<FastShown> refl_view_surfaces = fast_args.refl_view_surfaces;
static const StructuredBuffer<Plain> refl_plain = fast_args.refl_plain;
static const StructuredBuffer<Stone> refl_stone = fast_args.refl_stone;
static const StructuredBuffer<Pane> refl_pane = fast_args.refl_pane;
static const StructuredBuffer<Metal> refl_metal = fast_args.refl_metal;
static const StructuredBuffer<Mesh> refl_mesh_look = fast_args.refl_mesh_look;
static const StructuredBuffer<uint> bounce_tints = fast_args.bounce_tints;

static const StructuredBuffer<uint2> skins = fast_args.skins;
static const StructuredBuffer<uint3> mesh_triangles = fast_args.mesh_triangles;
static const StructuredBuffer<float3> mesh_corners = fast_args.mesh_corners;
static const StructuredBuffer<MeshSkin> mesh_skins = fast_args.mesh_skins;
static const StructuredBuffer<MeshPart> mesh_parts = fast_args.mesh_parts;
static const StructuredBuffer<MeshMaterial> mesh_materials = fast_args.mesh_materials;
static const StructuredBuffer<float2> mesh_uv = fast_args.mesh_uv;
static const StructuredBuffer<uint> mesh_texels = fast_args.mesh_texels;
static const StructuredBuffer<MeshPaint> mesh_overpaints = fast_args.mesh_overpaints;

static const StructuredBuffer<uint4> lg_sh = fast_args.lg_sh;
static const StructuredBuffer<float4> lg_offsets = fast_args.lg_offsets;
static const StructuredBuffer<uint> lg_vis = fast_args.lg_vis;

#endif
