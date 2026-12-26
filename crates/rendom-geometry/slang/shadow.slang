// One answer for each ray of a list: 1 the way is free, 0 something stands in it.
// A ray of length 0 is answered with 1. The pass knows neither pixels nor lights.
#include "world.slang"
RWStructuredBuffer<uint> free;

// Is there no piece and no plane in the way?
bool isFree(Ray ray, inout Carving carving)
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
    return true;
}

// In the list the rays of one pixel lie together: to the moon, to a lamp, into the fog. The card is
// fast when neighbours go the same way, so the work goes ray by ray over the whole picture, in small
// squares. This changes the order and no answer.
bool placeOf(uint2 id, out uint at)
{
    uint which = id.y / params.size.y, row = id.y % params.size.y;
    at = (row * params.size.x + id.x) * params.each + which;
    return id.x < params.size.x && which < params.each;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 group = id.xy / 8, thread = id.xy % 8;
    uint asked = 0, refused = 0, carved = 0, carved_out = 0, marched = 0, ran_out = 0;
#if FIELD
    start_of_ray = 1;
    if (all(thread == 0)) { waiting_count = 0; waiting_taken = 0; }
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint own = 0; own < EACH; own++)
    {
        uint at;
        if (!placeOf(8 * (ACROSS * group + uint2(own % ACROSS, own / ACROSS)) + thread, at)) continue;
        Ray ray = rays[at];
        uint kind = kindOf(ray);
        bool open = true;
        Carving carving = { false, false };
        if (kind == 1)
        {
            open = isFree(ray, carving);
#if FIELD
            if (open && params.only_unlit == 0) marched += uint(waitForWalk(ray, ray.farthest, own, thread));
#endif
        }
        free[at] = open ? 1 : 0;
        asked += uint(kind == 1);
        refused += uint(kind == 2);
        carved += uint(carving.any);
        carved_out += uint(carving.ran_out);
    }
#if FIELD
    GroupMemoryBarrierWithGroupSync();
    uint many = waiting_count, at = 0;
    FilmMoment moment = momentNow();
    bool walks = false;
    Ray ray = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    Walk w = walkFrom(0.0, 0.0);
    // the function of the film stands here once: the driver writes out every place where it stands
    [loop] while (true)
    {
        if (!walks)
        {
            uint next;
            InterlockedAdd(waiting_taken, 1, next);
            if (next >= many) break;
            start_of_ray = 2;
            placeOf(placeInPicture(group, waiting[next]), at);
            ray = rays[at];
            float t, end;
            meetsField(ray, ray.farthest, t, end);
            w = walkFrom(t, end);
            walks = true;
        }
        if (!walk(w, ray, fieldAt(ray.from + ray.way * w.ask, moment).distance, true)) continue;
        if (w.hit) free[at] = 0;
        ran_out += uint(w.ran_out);
        walks = false;
    }
#endif
    count(COUNT_RAYS, asked);
    count(COUNT_MARCHED, marched);
    count(COUNT_RAN_OUT, ran_out);
    count(COUNT_REFUSED, refused);
    count(COUNT_CARVED, carved);
    count(COUNT_CARVED_OUT, carved_out);
}
