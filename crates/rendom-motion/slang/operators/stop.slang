// src/motions.rs, `stop`
StopOut stop(StopIn my)
{
    if (my.tick < my.at) return { my.place, my.turn, my.size };
    return { my.rest_place, my.rest_turn, my.full_size };
}
