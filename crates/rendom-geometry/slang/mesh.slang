// Meshes of triangles: each stored once, scaled into the box from -1 to 1, and met by the hardware alone.
// Included by world.slang and instances.slang, and only when a film has meshes.

struct MeshRest
{
    uint64_t shape;          // its ray structure
    uint first_triangle;
    uint first_corner;
    float3 size;             // of its box in the unit of its normals
    uint first_colour;       // of its corners; NO_COLOURS: it has none
};

StructuredBuffer<uint> mesh_of;          // for each row of pieces and bodies: 0 no mesh, else its number counted from 1
StructuredBuffer<MeshRest> meshes;

bool isMesh(uint row) { return mesh_of[storedRow(row)] != 0; }
MeshRest meshOf(uint row) { return meshes[mesh_of[storedRow(row)] - 1]; }
