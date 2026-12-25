// Squares of pixels that take the same number of samples.
#ifndef RENDOM_TILES
#define RENDOM_TILES
uint tile_at(uint2 pixel, uint2 size, uint2 tile) { return pixel.y / tile.y * (size.x / tile.x) + pixel.x / tile.x; }
uint2 pixel_in(uint tile_number, uint2 pixel, uint2 size, uint2 tile)
{
    uint wide = size.x / tile.x;
    return uint2(tile_number % wide, tile_number / wide) * tile + pixel % tile;
}
#endif
