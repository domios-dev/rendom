// src/follow.rs
#include "../field.slang"

static const int STEPS = 240;

FollowOut follow<Before : IBefore>(FollowIn my, Before before)
{
    int64_t since = int64_t(my.tick) - my.at;
    if (since <= 0) return { my.place };
    Shape shape = { uint(my.shape), my.middle, my.size };
    float room = my.reach + my.gap;
    uint way = uint(my.way);
    if (way == 2) return { fieldOnto(shape, my.place, room, my.tick) };
    if (way == 3) return { fieldClear(shape, my.place, room, my.tick) };
    int length = max(my.lasts / STEPS, 1);
    int whole = int(min(since - 1, int64_t(STEPS) * length)) / length;
    float3 last = before.place(my.at), place = last;
    for (int i = 1; i <= whole + 1; i++)
    {
        int tick = i <= whole ? my.at + i * length : my.tick;
        float3 next = i <= whole ? before.place(tick) : my.place;
        // as long as nothing was met the piece is where the nodes before say, to the bit
        float3 there = all(place == last) ? next : place + (next - last);
        place = fieldClear(shape, there, room, tick);
        last = next;
        if (way == 1 && any(place != there)) break;
    }
    return { place };
}
