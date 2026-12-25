// The edges of a piece, whatever its shape. Its faces come from src/shapes.rs, not from the geometry.
#ifndef RENDOM_EDGES
#define RENDOM_EDGES
#include "look.slang"
StructuredBuffer<uint2> shape_rows;     // for each row its first face and how many; none: a box
StructuredBuffer<float4> shape_faces;   // in the box from -1 to 1

uint2 shape_at(uint row) { return frame.shapes != 0 ? shape_rows[row] : uint2(0); }

// Face `i` in metres from the middle: a slanted one turns when its box is stretched.
float4 shape_face(uint2 shape, uint i, float3 half_size)
{
    float4 f = shape_faces[shape.x + i];
    float3 n = f.xyz / half_size;
    return float4(n, f.w) / length(n);
}

// The face a place on the surface lies on.
uint shape_own(uint2 shape, float3 p, float3 half_size)
{
    uint own = 0;
    float most = -1e30;
    for (uint i = 0; i < shape.y; i++)
    {
        float4 f = shape_face(shape, i, half_size);
        float d = dot(f.xyz, p) - f.w;
        if (d > most) { most = d; own = i; }
    }
    return own;
}

// Metres along face `own` to where it meets face `other`; far away where the two are nearly one, for that is no edge.
float shape_edge(float4 own, float4 other, float3 p)
{
    float c = dot(own.xyz, other.xyz), s = sqrt(max(1.0 - c * c, 0.0));
    return s < 0.45 && c > 0.0 ? 1e9 : max(other.w - dot(other.xyz, p), 0.0) / max(s, 1e-3);
}

// Metres from a point on the surface to the nearest edge, as `block_edge`. p: from the middle of the piece.
float piece_edge(uint row, float3 p, float3 size)
{
    uint2 shape = shape_at(row);
    if (shape.y == 0) return block_edge(p, size);
    uint mine = shape_own(shape, p, 0.5 * size);
    float4 own = shape_face(shape, mine, 0.5 * size);
    float least = 1e9;
    for (uint i = 0; i < shape.y; i++) if (i != mine) least = min(least, shape_edge(own, shape_face(shape, i, 0.5 * size), p));
    return least;
}
#endif
