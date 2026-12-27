// src/drift.rs
import motion;

DriftOut drift(DriftIn my)
{
    float3 low = my.air_place - 0.5 * my.air;
    float3 at = my.place + my.wind * (float(my.tick) / TICKS_PER_SECOND) - low;
    at -= my.air * floor(at / my.air);
    float3 side = min(at, my.air - at);
    return { low + at, my.radius * saturate(min(side.x, min(side.y, side.z)) / my.edge) };
}

#ifdef POINT_AIR
DriftOut driftInAir(DriftIn my, int birth)
{
    float time = float(my.tick) / TICKS_PER_SECOND;
    float begin = birth == int(0x80000000u) ? 0.0 : float(birth) / TICKS_PER_SECOND;
    WindSpan span = airSpan(airSpans, airClock.spanCount, time);
    float3 travelled = airTravel(time, span) - airTravel(begin, airSpan(airSpans, airClock.spanCount, begin));
    float height = airHeight(my.place, airClock);
    float3 low = my.air_place - 0.5 * my.air;
    float3 at = my.place + travelled * (height * my.carry) - low;
    at -= my.air * floor(at / my.air);
    float3 local = airVelocity(low + at, time, airClock, span, airSources, 0)
                 - airMean(time, span) * height;
    at += local * (my.carry * clamp(time - begin, 0.0, 0.45));
    at -= my.air * floor(at / my.air);
    float3 side = min(at, my.air - at);
    return { low + at, my.radius * saturate(min(side.x, min(side.y, side.z)) / my.edge) };
}
#endif
