// src/arrival.rs
import "../arrival.slang";
import piece;

ArrivalOut arrival(ArrivalIn my)
{
    ArrivalOut to = { my.place, my.turn, my.size };
    // With an input the piece does what the input says until it takes off.
    if (my.inputs > 0 && int64_t(my.land) + my.arrive - my.tick >= my.flight) return to;
    PieceRest rest;
    rest.rest_place = my.rest_place;
    rest.rest_turn = my.rest_turn;
    rest.full_size = my.full_size;
    rest.birth = my.birth;
    ArrivalStart start = { my.start_place, my.spin, my.lift, my.arrive };
    Arrival with = { my.land, my.flight, my.power };
    PieceNow now = arrival(rest, my.row, start, with, my.tick);
    to.place = now.place;
    to.turn = now.turn;
    to.size = now.size;
    return to;
}
