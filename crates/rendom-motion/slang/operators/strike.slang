// src/motions.rs, `strike`
import motion;

StrikeOut strike(StrikeIn my)
{
    StrikeOut to = { my.place, my.turn, my.size };
    int64_t left = int64_t(my.land) - my.tick;
    if (left <= 0)
    {
        to.place = my.rest_place;
        to.turn = my.rest_turn;
        to.size = my.full_size;
    }
    else if (left < my.flight)
    {
        float way = wayGone(left, my.flight, my.power);
        to.place = straight(my.place, my.rest_place, way);
        to.turn = turnBetween(my.turn, my.rest_turn, way);
    }
    return to;
}
