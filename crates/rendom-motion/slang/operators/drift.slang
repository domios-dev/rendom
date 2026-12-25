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
