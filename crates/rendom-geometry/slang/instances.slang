// Pieces as entries of a ray structure. LANDED: from their rest, otherwise from this moment.
#include "rendom/accel.slang"
import piece;
import ranges;

static const uint INSTANCE_NOT_OPAQUE = 8;

struct InstanceParams
{
    uint64_t shape;
    uint count;
    uint range_count;
};
[[vk::push_constant]] ConstantBuffer<InstanceParams> params;
#include "rest.slang"
#if COPY_BITS
StructuredBuffer<uint64_t> copy_models;     // the ray structure of each model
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
RWStructuredBuffer<Instance> instances;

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
    float3 half_size = there ? 0.5 * n.size : float3(1.0);
#if SHAPES
    // The box of a shape is a little larger than the body, so that rounding loses no ray that grazes it. Its sides
    // are no hits: the body decides.
    bool shaped = shape_of[row] != 0;
    float3 middle = abs(pieceMiddle(r, n));
    if (shaped) half_size += 2e-5 + 1e-6 * max(middle.x, max(middle.y, middle.z));
#endif
    Instance i = makeInstance(rotate(n.turn, float3(half_size.x, 0, 0)), rotate(n.turn, float3(0, half_size.y, 0)),
                              rotate(n.turn, float3(0, 0, half_size.z)), pieceMiddle(r, n), row,
                              there ? params.shape : 0, there ? range.seen : 0);
    i.offsetAndFlags |= range.object;
#if SHAPES
    if (shaped) i.offsetAndFlags = range.object | (INSTANCE_NOT_OPAQUE << 24);
#endif
#if MESHES
    if (there && isMesh(row))
    {
        // the box from -1 to 1 again, and nobody asks a shader about its triangles
        i.shape = meshOf(row).shape;
        i.idAndMask = row & 0xffffffu | range.seen << 28;
        // but about those that a picture cuts: they say so themselves
        i.offsetAndFlags = range.object | (meshOf(row).asks != 0 ? 0 : INSTANCE_OPAQUE << 24);
    }
#endif
    // whatever does not exist yet must have no say in how the structure is built
    if (!there) i = makeInstance(float3(0.0), float3(0.0), float3(0.0), float3(0.0), 0, 0, 0, 0);
#if COPY_BITS
    CopyRest k = copy_rest[row];
    if (k.first != NO_COPY && there)
    {
        // The zero of the model is that of the copy. Both turn, grow and lean about it.
        float3 g = k.scale * n.size / r.full_size;
        i = makeInstance(leanBy(k.lean, rotate(n.turn, float3(g.x, 0, 0))), leanBy(k.lean, rotate(n.turn, float3(0, g.y, 0))),
                         leanBy(k.lean, rotate(n.turn, float3(0, 0, g.z))), n.place, row, copy_models[k.model], range.seen);
#if SHAPES
        // the parts of the model say themselves which of their triangles are opaque
        i.offsetAndFlags = range.object;
#else
        i.offsetAndFlags |= range.object;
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
            i = makeInstance(ways[0], ways[1], ways[2], n.place + ways[3], row, meshes[mesh_of[k.first] - 1].shape, range.seen << 4,
                             meshes[mesh_of[k.first] - 1].asks != 0 ? 0 : INSTANCE_OPAQUE);
            i.offsetAndFlags |= range.object;
        }
#endif
    }
#endif
    instances[id.x] = i;
}
