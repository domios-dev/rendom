#include "look.slang"
#include "fast_gbuf.slang"
#include "foliage_coverage.slang"
#include "area_layout.slang"

#if COVERAGE_ROWS
StructuredBuffer<uint> covered_tiles;
RWStructuredBuffer<uint> covered_rows;
#else
ConstantBuffer<FoliageCam> foliage_cam;
Texture2D<float> foliage_depth;
StructuredBuffer<FastHit> hits;
RWStructuredBuffer<uint> covered_tiles;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 grid = areaGridSize();
    uint2 tiles = grid + 1u;
#if COVERAGE_ROWS
    if (id.x >= grid.x || id.y >= tiles.y) return;
    uint covered = 1u;
    // The full-resolution gather can use either adjacent cell. That adds one
    // shifted tile to the footprint from the horizontal filter.
    for (int i = -AREA_FILTER_REACH; i <= AREA_FILTER_REACH + 1; ++i)
    {
        uint x = uint(clamp(int(id.x) + i, 0, int(grid.x)));
        if (covered_tiles[id.y * tiles.x + x] == 0u)
        {
            covered = 0u;
            break;
        }
    }
    covered_rows[id.y * grid.x + id.x] = covered;
#else
    if (any(id.xy >= tiles)) return;
    // Gather cell j contributes to tiles j and j + 1. Tiles are shifted two
    // pixels from the image origin. The last tile covers the clamped edge.
    int2 first = int2(id.xy) * AREA_GRID_STEP - AREA_GRID_CENTER;
    uint index = id.y * tiles.x + id.x;
    for (int y = 0; y < AREA_GRID_STEP; ++y)
    {
        for (int x = 0; x < AREA_GRID_STEP; ++x)
        {
            int2 pixel = first + int2(x, y);
            if (any(pixel < 0) || any(pixel >= int2(frame.size))) continue;
            float fol_d = foliageViewDepth(foliage_depth.Load(int3(pixel, 0)), foliage_cam.z_near);
            if (fol_d < 1e30)
            {
                FastHit receiver = hits[uint(pixel.y) * frame.size.x + uint(pixel.x)];
                if (fol_d < foliageSceneDepth(foliage_cam, receiver.place, receiver.distance)) continue;
            }
            covered_tiles[index] = 0u;
            return;
        }
    }
    covered_tiles[index] = 1u;
#endif
}
