// What a film's surface function may ask about a mesh of triangles: the surface its file gives it, and the place in its
// pictures. A text to include before that function. Both answer for anything that is no mesh too, so one function may
// serve all things.
//
//   Surface s = meshSurface(hit);            the colours, roughness and glow of the file, pictures included
//   float2 place = meshUv(hit).at;           in the pictures of the file, 0 to 1 from their upper left corner
#ifndef RENDOM_FILM_MESH
#define RENDOM_FILM_MESH
import film;
import hit;
#ifndef FILM_MESH_SKINS
#define FILM_MESH_SKINS MESHES
#endif
#if FILM_MESH_SKINS
#include "mesh_skin.slang"

// The hit at hand, set before the film's function is called.
static uint2 mesh_skin_here;
static float3 mesh_eye_here;
static float mesh_pixel_here;

void mesh_is_here(uint2 skin, float3 view, float pixel)
{
    mesh_skin_here = skin;
    mesh_eye_here = view;
    mesh_pixel_here = pixel;
}

MeshUv meshUv(Hit hit)
{
    if (hit.row == NO_PIECE || !isMesh(hit.row)) return { float2(0.0), float2(0.0), float2(0.0) };
    float3 eye = rotate(restOf(hit.row).anchor_turn, rotateBack(hit.turn, mesh_eye_here));
    return meshUvAt(hit.row, mesh_skin_here, eye, mesh_pixel_here);
}

// The colour is not cut at 1 yet.
Surface meshSurface(Hit hit)
{
    if (hit.row == NO_PIECE || !isMesh(hit.row)) return plainSurface(hit.colour, 0.6, hit.normal);
    MeshUv uv = meshUv(hit);
    MeshSkin skin = mesh_skins[mesh_of[storedRow(hit.row)] - 1];
    MeshMaterial own = mesh_materials[mesh_parts[skin.first_part + meshPartOf(hit.row, mesh_skin_here.x)].material];
    float3 rough = mesh_paint(own.roughs, uv);
    Surface s = plainSurface(own.colour * mesh_paint(own.colours, uv) * hit.colour, clamp(own.roughness * rough.g, 0.03, 1.0), hit.normal);
    if (own.normals.levels != 0)
    {
        uint3 triangle = mesh_triangles[meshOf(hit.row).first_triangle + mesh_skin_here.x];
        s.normal = meshMappedNormal(hit, triangle, uv, own);
    }
    s.metal = saturate(own.metal * rough.b);
    s.glow = own.glow * mesh_paint(own.glows, uv);
    return s;
}

#if HAS_OVERPAINT
float4 meshOverpaint(Hit hit)
{
    if (hit.row == NO_PIECE || !isMesh(hit.row)) return float4(0.0);
    MeshUv uv = meshUv(hit);
    MeshSkin skin = mesh_skins[mesh_of[storedRow(hit.row)] - 1];
    uint mat_idx = mesh_parts[skin.first_part + meshPartOf(hit.row, mesh_skin_here.x)].material;
    return mesh_paint_rgba(mesh_overpaints[mat_idx], uv);
}
#endif
#else
struct MeshUv { float2 at; float2 along; float2 across; };
MeshUv meshUv(Hit hit) { return { float2(0.0), float2(0.0), float2(0.0) }; }
Surface meshSurface(Hit hit) { return plainSurface(hit.colour, 0.6, hit.normal); }
#endif
#endif
