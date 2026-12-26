// Squares of pixels that take the same number of samples.
#ifndef RENDOM_TILES
#define RENDOM_TILES
static const uint EMPTY_SLOT = 0xffffffffu;
uint tile_at(uint2 pixel, uint2 size, uint2 tile) { return pixel.y / tile.y * (size.x / tile.x) + pixel.x / tile.x; }
uint2 pixel_in(uint tile_number, uint2 pixel, uint2 size, uint2 tile)
{
    uint wide = size.x / tile.x;
    return uint2(tile_number % wide, tile_number / wide) * tile + pixel % tile;
}
uint active_rounds_of(uint total_work, uint total_tiles)
{
    return total_work == 0 ? 0 : (total_work + total_tiles - 1) / total_tiles;
}
uint pack_normal(float3 n)
{
    int3 q = int3(clamp(round(n * 511.0), -511.0, 511.0)) + 511;
    return uint(q.x) | (uint(q.y) << 10) | (uint(q.z) << 20);
}
float3 unpack_normal(uint p)
{
    float3 q = float3(int(p & 1023u) - 511, int((p >> 10) & 1023u) - 511, int((p >> 20) & 1023u) - 511);
    float len = length(q);
    return len > 1e-4 ? q / len : float3(0.0, 0.0, 1.0);
}
#endif
