// Is the way free? One answer for each ray of a list: 1 free, 0 blocked. A ray of length 0 is free.
#include "world.slang"

StructuredBuffer<Ray> rays;
RWStructuredBuffer<uint> free;

bool blocked(Ray ray)
{
    if (ray.farthest <= 0.0) return false;
    uint row;
    if (meetPiece(ray, ray.farthest, true, row) < ray.farthest) return true;
    for (uint i = 0; i < world.spaces; i++)
        if (spaces[i].kind == PLANE && meetPlane(ray, ray.farthest, spaces[i]) < ray.farthest) return true;
#if FIELD
    return meetField(ray, ray.farthest) < ray.farthest;
#else
    return false;
#endif
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < world.rays) free[id.x] = blocked(rays[id.x]) ? 0 : 1;
}
