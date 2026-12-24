// Squares of pixels that take the same number of samples; as large as the groups of the passes.
#ifndef RENDOM_TILES
#define RENDOM_TILES
static const uint TILE_SIZE = 8;
uint2 tiles_of(uint2 size) { return (size + TILE_SIZE - 1) / TILE_SIZE; }
uint tile_at(uint2 pixel, uint2 size) { return pixel.y / TILE_SIZE * tiles_of(size).x + pixel.x / TILE_SIZE; }
#endif
