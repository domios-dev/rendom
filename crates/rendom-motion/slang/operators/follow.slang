// src/follow.rs
#include "../field.slang"

static const int STEPS = 240, PIECES = 16, PIECE = 100;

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
    int pieces = min((length + PIECE - 1) / PIECE, PIECES);
    int whole = int(min(since - 1, int64_t(STEPS) * length)) / length;
    float3 last = before.place(my.at), place = last;
    for (int i = 1; i <= whole + 1; i++)
    {
        int tick = i <= whole ? my.at + i * length : my.tick;
        float3 next = i <= whole ? before.place(tick) : my.place;
        // as long as nothing was met the piece is where the nodes before say, to the bit
        float3 there = all(place == last) ? next : place + (next - last);
        last = next;
        float3 way_on = there - place;
        // farther away than it goes: it can meet nothing
        if (fieldFar(shape, there, tick) - room >= length3(way_on)) { place = there; continue; }
        bool met = false;
        for (int piece = 1; piece <= pieces; piece++)
        {
            float3 goal = piece == pieces && !met ? there : place + way_on * (1.0 / pieces);
            place = fieldClear(shape, goal, room, tick);
            met = met || any(place != goal);
            if (way == 1 && met) return { place };
        }
    }
    return { place };
}
