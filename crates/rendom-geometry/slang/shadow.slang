// One answer for each ray of a list: 1 the way is free, 0 something stands in it.
// A ray of length 0 is answered with 1. The pass knows neither pixels nor lights.
#include "world.slang"
RWStructuredBuffer<uint> free;

bool isFree(Ray ray, inout Carving carving, inout bool marched, inout bool ran_out)
{
    // whoever asks this draws again where the answer is no: the box is enough, and may not miss
#if MESHES
    if (params.only_unlit != 0 && anyMesh(unlit, ray)) return false;
#endif
    if (params.only_unlit != 0) return anyPiece(unlit, false, ray) == 0;
    for (uint i = 0; i < params.planes; i++)
    {
        float t;
        if (meetPlane(planes[i], ray, ray.farthest, t)) return false;
    }
#if MESHES
    // these first: the hardware answers alone
    if (params.has_landed != 0 && anyMesh(landed, ray)) return false;
    if (params.has_flying != 0 && anyMesh(flying, ray)) return false;
#endif
#if SHAPES
    uint flew = 0, stood = 0;
    if (params.has_boxes != 0)
    {
        flew = params.has_flying != 0 ? anyPiece(flying, false, ray) : 0;
        if (flew == 1) return false;
        stood = params.has_landed != 0 ? anyPiece(landed, true, ray) : 0;
        if (stood == 1) return false;
    }
    if (nearestOf(ray, true, flew + stood != 0, carving).row != NO_PIECE) return false;
#else
    uint flew = params.has_flying != 0 ? anyPiece(flying, false, ray) : 0;
    if (flew == 1) return false;
    uint stood = params.has_landed != 0 ? anyPiece(landed, true, ray) : 0;
    if (stood == 1) return false;
    if (flew + stood != 0 && nearestPieces(ray, true, carving).row != NO_PIECE) return false;
#endif
#if FIELD
    Marched m = march(ray, ray.farthest);
    marched = m.started;
    ran_out = m.ran_out;
    return !m.hit;
#else
    return true;
#endif
}

// In the list the rays of one pixel lie together: to the moon, to a lamp, into the fog. The card is
// fast when neighbours go the same way, so the work goes ray by ray over the whole picture, in small
// squares. This changes the order and no answer.
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint which = id.y / params.size.y, row = id.y % params.size.y;
    uint at = (row * params.size.x + id.x) * params.each + which;
    bool inside = id.x < params.size.x && which < params.each;
    Ray ray = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    if (inside) ray = rays[at];
    uint kind = kindOf(ray);
    bool marched = false, ran_out = false, open = true;
    Carving carving = { false, false };
    if (kind == 1) open = isFree(ray, carving, marched, ran_out);
    if (inside) free[at] = open ? 1 : 0;
    count(COUNT_RAYS, kind == 1);
    count(COUNT_MARCHED, marched);
    count(COUNT_RAN_OUT, ran_out);
    count(COUNT_REFUSED, kind == 2);
    count(COUNT_CARVED, carving.any);
    count(COUNT_CARVED_OUT, carving.ran_out);
}
