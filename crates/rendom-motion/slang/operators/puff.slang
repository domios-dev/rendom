// src/puff.rs
import motion;

PuffOut puff(PuffIn my)
{
    PuffOut to = { my.rest_place, 0.0 };
    int64_t since = int64_t(my.tick) - my.at - my.born;
    int64_t whole = int64_t(float(my.life) * my.lasts);
    if (since <= 0 || since >= whole) return to;
    float age = float(since) / TICKS_PER_SECOND, part = float(since) / float(whole);

    // out fast, then ever slower: it never quite stands
    float3 at = my.rest_place + my.throw * (my.force * age / (age + my.brake));
    // the wind takes it along bit by bit, and it sinks
    float taken = age * age / (age + 1.0);
    at += my.wind * taken;
    at.z -= my.sink * taken;
    // it curls, neighbours alike
    float3 k = at / my.swirl;
    float slow = 0.6 * age;
    at += (my.curl * age / (age + 1.5)) * float3(sin(2.1 * k.y + slow) + 0.5 * sin(4.7 * k.z - slow),
                                                 sin(2.3 * k.z - slow) + 0.5 * sin(4.3 * k.x + slow),
                                                 0.5 * sin(1.9 * k.x + 1.7 * k.y + slow));
    to.place = at;
    // it swells, and thins out until nothing is left
    float left = 1.0 - part;
    to.radius = my.radius * sqrt(min(age / 0.12, 1.0)) * (0.45 + 0.55 * age / (age + my.brake)) * sqrt(left);
    return to;
}

#ifdef POINT_AIR
PuffOut puffInAir(PuffIn my, StructuredBuffer<uint2> history, AirHistory info)
{
    PuffOut to = { my.rest_place, 0.0 };
    int64_t birth = int64_t(my.at) + int64_t(my.born);
    int64_t since = int64_t(my.tick) - birth;
    int64_t whole = int64_t(float(my.life) * my.lasts);
    if (since <= 0 || since >= whole) return to;
    float age = float(since) / TICKS_PER_SECOND, part = float(since) / float(whole);
    float3 place = puffFlight(my.rest_place, my.throw, age, my.force, my.brake, my.sink);
    if (info.samples != 0)
        place += airHistoryAt(history, info, my.row, my.tick, birth);
    else if (my.carry != 0.0)
    {
        float time = float(my.tick) / TICKS_PER_SECOND;
        float begin = float(birth) / TICKS_PER_SECOND;
        WindSpan span = airSpan(airSpans, airClock.spanCount, time);
        float height = airHeight(place, airClock);
        float3 travel = airTravel(time, span) - airTravel(begin, airSpan(airSpans, airClock.spanCount, begin));
        float3 local = airVelocity(place + travel * (height * my.carry), time, airClock, span, airSources, 0)
                     - airMean(time, span) * height;
        place += (travel * height + local * min(age, 0.45)) * my.carry;
    }
    to.place = place;
    to.radius = my.radius * sqrt(min(age / 0.12, 1.0))
              * (0.45 + 0.55 * age / (age + my.brake)) * sqrt(1.0 - part);
    return to;
}
#endif
