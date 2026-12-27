import piece;
import motion;
import wind;
import point_air;

struct BakePuff
{
    int start;
    int keep;
    int at;
    int life;
    uint rows;
    uint steps;
    uint inputFirst;
    uint padding;
    float force;
    float brake;
    float sink;
    float carry;
};

ConstantBuffer<BakePuff> bake;
ConstantBuffer<AirClock> airClock;
StructuredBuffer<AirSpan> airSpans;
StructuredBuffer<WindVortex> airSources;
StructuredBuffer<PointRest> rest;
StructuredBuffer<int> born;
StructuredBuffer<float> lasts;
StructuredBuffer<float3> thrown;
RWStructuredBuffer<float4> placeOffset;
RWStructuredBuffer<float4> driftVelocity;
RWStructuredBuffer<uint2> history;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= bake.rows) return;
    uint row = id.x;
    PointRest point = rest[bake.inputFirst + row];
    int64_t birth = int64_t(bake.at) + int64_t(born[row]);
    int64_t death = birth + int64_t(float(bake.life) * lasts[row]);
    float3 offset = placeOffset[row].xyz;
    float3 velocity = driftVelocity[row].xyz;
    float3 impulse = thrown[row];
    int64_t tick = int64_t(bake.start);
    for (uint step = 0; step < bake.steps; ++step, tick += AIR_STEP)
    {
        int64_t elapsed = tick - int64_t(bake.keep);
        if (elapsed >= 0 && elapsed % AIR_SAVED_STEP == 0)
        {
            uint kept = uint(elapsed / AIR_SAVED_STEP);
            uint3 packed = f32tof16(clamp(offset, -65504.0, 65504.0));
            history[kept * bake.rows + row] = uint2(packed.x | (packed.y << 16), packed.z);
        }
        int64_t begin = max(tick, birth);
        int64_t end = min(tick + AIR_STEP, death);
        if (end <= begin) continue;
        float age = float(begin - birth) / TICKS_PER_SECOND;
        float time = float(tick) / TICKS_PER_SECOND;
        float seconds = float(end - begin) / TICKS_PER_SECOND;
        float3 place = puffFlight(point.rest_place, impulse, age, bake.force, bake.brake, bake.sink) + offset;
        place.z = max(place.z, airClock.noise.w);
        WindSpan span = airSpan(airSpans, airClock.spanCount, time);
        float3 air = airVelocity(place, time, airClock, span, airSources, step * airClock.sourceCount);
        float brake = seconds / lerp(0.45, 0.065, bake.carry);
        velocity = (velocity + (brake * bake.carry) * air) / (1.0 + brake);
        offset += velocity * seconds;
    }
    placeOffset[row] = float4(offset, 0.0);
    driftVelocity[row] = float4(velocity, 0.0);
}
