// Shared struct layouts for mesh skin and material tables (`src/simple/skins.rs` of rendom-render).
#ifndef RENDOM_MESH_SKIN_TYPES
#define RENDOM_MESH_SKIN_TYPES

struct MeshSkin
{
    uint first_triangle;    // of this mesh among those of all
    uint first_uv;          // of its corners; NO_UV: it has none
    uint first_part;
    uint parts;
};
struct MeshPart { uint first; uint material; };     // its first triangle, counted in its mesh
struct MeshPaint
{
    uint first;             // its first dot
    uint levels;            // how many versions, each half as large; 0: there is no picture
    uint2 size;
    uint beyond;            // past its sides, two bits for u and two for v: 0 again, 1 mirrored, 2 its last row
    uint light;             // 1: its numbers are those of a screen, 0: plain ones
};
struct MeshMaterial
{
    float3 colour;
    float roughness;
    float3 glow;
    float metal;
    MeshPaint colours;      // multiplies the colour
    MeshPaint roughs;       // green: roughness, blue: metal
    MeshPaint glows;
    MeshPaint normals;
    float normal_scale;
};

#endif
