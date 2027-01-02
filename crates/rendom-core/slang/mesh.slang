// Meshes of triangles: each stored once, scaled into the box from -1 to 1, and met by the hardware alone.
// A text to include behind rest.slang, only when a film has meshes: `mesh_of` and `meshes` are buffers of the pass.
#ifndef RENDOM_MESH
#define RENDOM_MESH
#include "rendom/shape_ref.slang"

struct MeshRest
{
    ShapeRef shape_ref;      // reference in the instance shape table
    uint first_triangle;
    uint first_corner;
    float3 size;             // of its box in the unit of its normals
    uint first_colour;       // of its corners; NO_COLOURS: it has none
    uint solid;              // so many of its triangles are solid; those behind them have an edge of a picture in them
    uint asks;               // bit 0: cutouts; bit 1: the hit stays on the triangle
};

StructuredBuffer<uint> mesh_of;          // for each row of pieces and bodies: 0 no mesh, else its number counted from 1
StructuredBuffer<MeshRest> meshes;

bool isMesh(uint row) { return mesh_of[storedRow(row)] != 0; }
MeshRest meshOf(uint row) { return meshes[mesh_of[storedRow(row)] - 1]; }
bool meshHasCutouts(MeshRest mesh) { return (mesh.asks & 1u) != 0u; }
bool meshKeepsHitPlace(MeshRest mesh) { return (mesh.asks & 2u) != 0u; }
#endif
