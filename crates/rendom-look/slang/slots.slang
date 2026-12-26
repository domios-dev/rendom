// In the rounds that plan.slang fills, a place in the buffers of the paths draws some other pixel, and one of its
// samples. A place is only a place; ask for its pixel before the first random number.
#ifndef RENDOM_SLOTS
#define RENDOM_SLOTS
#include "look.slang"
#include "tiles.slang"
StructuredBuffer<uint2> slots;          // for each tile of places: the tile it draws, and the number of its sample

bool slot_empty(uint2 place)
{
    if (frame.tile_x == 0) return false;
    uint2 tile = uint2(frame.tile_x, frame.tile_y);
    return slots[tile_at(place, frame.size, tile)].x == EMPTY_SLOT;
}

uint2 pixel_of(uint2 place)
{
    if (frame.tile_x == 0) return place;
    uint2 tile = uint2(frame.tile_x, frame.tile_y), own = slots[tile_at(place, frame.size, tile)];
    if (own.x == EMPTY_SLOT) return place;
    planned_sample = own.y;
    return pixel_in(own.x, place, frame.size, tile);
}
#endif
