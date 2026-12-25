// The slow, obvious way to the relief: 20 steps to a pixel, straight through every box.
#include "carve.slang"
import hit;

ConstantBuffer<float4> params;     // rays, pieces, pixel, greatest depth of the relief
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
StructuredBuffer<Ray> rays;
StructuredBuffer<Stone> stones;
RWStructuredBuffer<float2> found;  // distance and row, below 0: nothing

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    Ray ray = rays[id.x];
    float2 best = float2(-1.0);
    for (uint row = 0; row < uint(params.y); row++)
    {
        PieceRest r = rest[row];
        PieceNow n = now[row];
        float3 middle = pieceMiddle(r, n);
        float3 from = rotateBack(n.turn, ray.from - middle), way = rotateBack(n.turn, ray.way);
        float3 a = (-0.5 * n.size - from) / way, b = (0.5 * n.size - from) / way;
        float3 near = min(a, b), far = max(a, b);
        float t = max(near.x, max(near.y, near.z)), end = min(far.x, min(far.y, far.z));
        if (t >= end) continue;
        float pixel = params.z * (ray.travelled + t);
        Stone s = carvedStone(stones[0], carvedShare(params.w, pixel));
        for (; t < end && (best.x < 0.0 || t < best.x); t += 0.05 * pixel)
        {
            float3 p = from + way * t, own = rotateBack(n.turn, ray.from + ray.way * t - n.place);
            float3 pattern = rotateBack(r.anchor_turn, own - r.anchor_place) + r.pattern_offset;
            if (block_distance(p, n.size, pattern, pixel, r.seed, s, 3) + stone_reach(s) < 0.0)
            {
                best = float2(t, row);
                break;
            }
        }
    }
    found[id.x] = best;
}
