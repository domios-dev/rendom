// src/sway.rs
import motion;

SwayOut sway(SwayIn my)
{
    uint which = asuint(my.which);
    float seconds = float(my.tick) / TICKS_PER_SECOND;
    float speed = length(my.wind.xy);
    float2 way = speed > 0.0 ? my.wind.xy / speed : float2(1.0, 0.0);
    float2 at = (my.rest_place.xy - my.wind.xy * seconds) / my.swirl;
    int rest;
    int beats = periods(my.tick, 144000, rest);
    float3 gust = noiseVector(which, int4(int2(floor(at)), 0, beats), float4(at - floor(at), 0.0, float(rest) / 144000.0));
    // each copy begins to tremble at another moment
    beats = periods(my.tick + int(my.seed % uint(my.quick)), my.quick, rest);
    int4 cell = int4(int(my.seed & 0xffff), int(my.seed >> 16), 1, beats);
    float3 own = noiseVector(which, cell, float4(0.0, 0.0, 0.0, float(rest) / float(my.quick)));
    float along = my.strength * (1.0 + my.gusts * gust.x);
    float across = 0.4 * my.strength * my.gusts * gust.y;
    return { float3(my.lean.xy + along * way + across * float2(-way.y, way.x) + my.flutter * own.xy, 0.0) };
}

#ifdef POINT_AIR
SwayOut swayInAir(SwayIn my)
{
    float time = float(my.tick) / TICKS_PER_SECOND;
    WindSpan span = airSpan(airSpans, airClock.spanCount, time);
    float3 air = airVelocity(my.rest_place, time, airClock, span, airSources, 0);
    // strength is lean per metre of blade for a four metre per second wind.
    return { float3(my.lean.xy + air.xy * (my.strength * 0.25), 0.0) };
}
#endif
