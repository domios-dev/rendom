// Shared struct layouts for alpha-mask (`alphaMode: MASK`) cut-out tables.
#ifndef RENDOM_FAST_CUT_TYPES
#define RENDOM_FAST_CUT_TYPES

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
