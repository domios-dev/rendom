// src/motions.rs, `swap`
import motion;

SwapOut swap(SwapIn my)
{
    SwapOut to = { my.place, my.turn };
    int64_t left = int64_t(my.land) - my.tick;
    bool stays = all(my.swap_place == my.rest_place) && all(my.swap_turn == my.rest_turn);
    if (stays || left >= my.flight) return to;
    if (left <= 0) return { my.swap_place, my.swap_turn };
    float way = wayGone(left, my.flight, my.power);
    // to the right of its own way, so that the two pass around each other
    float3 along = my.swap_place - my.rest_place;
    float3 right = float3(along.y, -along.x, 0.0);
    float wide = length(right);
    right = wide > 0.001 ? right / wide : float3(along.z < 0.0 ? -1.0 : 1.0, 0.0, 0.0);
    to.place = straight(my.place, my.swap_place, way) + right * (my.side * sin(PI * way));
    to.turn = turnBetween(my.turn, my.swap_turn, way);
    return to;
}
