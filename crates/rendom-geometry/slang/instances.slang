// Pieces as entries of a ray structure. LANDED: from their rest, otherwise from this moment.
#include "rendom/accel.slang"
import piece;
import ranges;

struct InstanceParams
{
    ShapeRef shape;
    uint count;
    uint range_count;
};
RENDOM_PUSH_CONSTANT ConstantBuffer<InstanceParams> params;
#include "rest.slang"
#if COPY_BITS
StructuredBuffer<ShapeRef> copy_models;     // the ray structure of each model
#endif
#if SHAPES
StructuredBuffer<uint> shape_of;
#endif
#ifndef MESHES
#define MESHES 0
#endif
#if MESHES
#include "mesh.slang"
#endif
#if !LANDED
StructuredBuffer<PieceNow> now;
#endif
StructuredBuffer<RowRange> ranges;
RWStructuredBuffer<RayInstance> instances;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    RowRange range = ranges[findRange(ranges, params.range_count, id.x, false)];
    uint row = range.first_row + id.x - range.start;
    PieceRest r = rest[row];
#if LANDED
    PieceNow n = { r.rest_place, row, r.rest_turn, r.full_size, 1 };
#else
    PieceNow n = now[row];
#endif
    // a piece without size is not there: an entry without a shape is skipped by the build
    bool there = all(n.size > 0.0);
    if (!there)
    {
        place_instance(instances, id.x, 0, 0, 0, 0, 0, 0, 0, 0, InstanceOpacity::Opaque);
        return;
    }
    float3 half_size = 0.5 * n.size;
#if SHAPES
    // The box of a shape is a little larger than the body, so that rounding loses no ray that grazes it. Its sides
    // are no hits: the body decides.
    bool shaped = shape_of[row] != 0;
    float3 middle = abs(pieceMiddle(r, n));
    if (shaped) half_size += 2e-5 + 1e-6 * max(middle.x, max(middle.y, middle.z));
#endif
    float3 x = rotate(n.turn, float3(half_size.x, 0, 0));
    float3 y = rotate(n.turn, float3(0, half_size.y, 0));
    float3 z = rotate(n.turn, float3(0, 0, half_size.z));
    float3 place = pieceMiddle(r, n);
    ShapeRef shape = params.shape;
    uint mask = range.seen;
    InstanceOpacity opacity = InstanceOpacity::Opaque;
#if SHAPES
    if (shaped) opacity = InstanceOpacity::NonOpaque;
#endif
#if MESHES
    if (isMesh(row))
    {
        // the box from -1 to 1 again, and nobody asks a shader about its triangles
        shape = meshOf(row).shape_ref;
        mask = range.seen << 4;
        // but about those that a picture cuts: they say so themselves
        opacity = meshHasCutouts(meshOf(row)) ? InstanceOpacity::FromShape : InstanceOpacity::Opaque;
    }
#endif
#if COPY_BITS
    CopyRest k = copy_rest[row];
    if (k.first != NO_COPY)
    {
        // The zero of the model is that of the copy. Both turn, grow and lean about it.
        float3 g = k.scale * n.size / r.full_size;
        x = leanBy(k.lean, rotate(n.turn, float3(g.x, 0, 0)));
        y = leanBy(k.lean, rotate(n.turn, float3(0, g.y, 0)));
        z = leanBy(k.lean, rotate(n.turn, float3(0, 0, g.z)));
        place = n.place;
        shape = copy_models[k.model];
        mask = range.seen;
#if SHAPES
        // the parts of the model say themselves which of their triangles are opaque
        opacity = InstanceOpacity::FromShape;
#else
        opacity = InstanceOpacity::Opaque;
#endif
#if MESHES
        if (mesh_of[k.first] != 0)
        {
            // its model is the mesh itself, and the place of the mesh in the model goes into the instance
            PieceRest body = scaledBody(rest[k.first], k.scale);
            float3 grown = n.size / r.full_size, h = 0.5 * body.full_size;
            float3 ways[4] = { float3(h.x, 0, 0), float3(0, h.y, 0), float3(0, 0, h.z), float3(0.0) };
            for (uint a = 0; a < 4; a++)
            {
                float3 own = rotate(body.rest_turn, ways[a]) + (a == 3 ? body.rest_place : float3(0.0));
                ways[a] = leanBy(k.lean, rotate(n.turn, own * grown));
            }
            x = ways[0];
            y = ways[1];
            z = ways[2];
            place = n.place + ways[3];
            MeshRest mesh = meshes[mesh_of[k.first] - 1];
            shape = mesh.shape_ref;
            mask = range.seen << 4;
            opacity = meshHasCutouts(mesh) ? InstanceOpacity::FromShape : InstanceOpacity::Opaque;
        }
#endif
    }
#endif
    place_instance(instances, id.x, x, y, z, place, shape, row, mask, range.object, opacity);
}
