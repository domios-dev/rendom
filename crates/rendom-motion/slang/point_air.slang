module point_air;
import wind;
import motion;

public struct AirClock
{
    public float4 noise;
    public float2 heights;
    public uint seed;
    public uint spanCount;
    public uint sourceCount;
    public uint3 padding;
};

public struct AirSpan
{
    public float4 constantAt;
    public float4 linearSeconds;
    public float4 quadraticSpeed;
    public float4 travelChange;
    public float4 gust;
};

public struct AirHistory
{
    public int start;
    public uint rows;
    public uint samples;
    public uint padding;
};

public static const int AIR_STEP = 800;
public static const int AIR_SAVED_STEP = 4 * AIR_STEP;

public WindSpan airSpan(StructuredBuffer<AirSpan> spans, uint count, float time)
{
    uint low = 0, high = count;
    // Row zero is pre-roll before the first key.
    while (high - low > 1)
    {
        uint middle = low + (high - low) / 2;
        if (spans[middle].constantAt.w <= time) low = middle;
        else high = middle;
    }
    AirSpan s = spans[low];
    return { s.constantAt.w, s.linearSeconds.w, s.travelChange.xyz,
             s.constantAt.xyz, s.linearSeconds.xyz, s.quadraticSpeed.xyz,
             float2(s.quadraticSpeed.w, s.travelChange.w), s.gust.xy };
}

public float3 airMean(float time, WindSpan span)
{
    float part = span.seconds > 0.0 ? (time - span.at) / span.seconds : 0.0;
    return span.constantVelocity + (span.linearVelocity + span.quadraticVelocity * part) * part;
}

public float3 airTravel(float time, WindSpan span)
{
    float elapsed = time - span.at;
    float part = span.seconds > 0.0 ? elapsed / span.seconds : 0.0;
    float3 average = span.constantVelocity
        + (span.linearVelocity * 0.5 + span.quadraticVelocity * (part / 3.0)) * part;
    return span.travel + average * elapsed;
}

public float airHeight(float3 place, AirClock clock)
{
    return pow(max((place.z - clock.noise.w) / clock.heights.x, 0.01), clock.heights.y);
}

public float3 airVelocity(float3 place, float time, AirClock clock, WindSpan span,
                          StructuredBuffer<WindVortex> sources, uint first)
{
    SceneWind settings = { clock.noise.x, clock.noise.y, clock.noise.z, clock.noise.w,
                           clock.heights.x, clock.heights.y, clock.seed };
    return wind(place, time, settings, span, sources, first, clock.sourceCount);
}

public float3 puffFlight(float3 origin, float3 impulse, float age, float force, float brake, float sink)
{
    float3 place = origin + impulse * (force * age / (age + brake));
    place.z -= sink * (age * age / (age + 1.0));
    return place;
}

float3 savedOffset(StructuredBuffer<uint2> history, AirHistory info, uint row, uint sample)
{
    uint2 packed = history[sample * info.rows + row];
    return f16tof32(uint3(packed.x & 0xffff, packed.x >> 16, packed.y));
}

public float3 airHistoryAt(StructuredBuffer<uint2> history, AirHistory info, uint row, int tick, int64_t birth)
{
    int64_t elapsed = clamp(int64_t(tick) - int64_t(info.start), int64_t(0),
                            int64_t(info.samples - 1) * AIR_SAVED_STEP);
    uint sample = uint(elapsed / AIR_SAVED_STEP);
    uint next = min(sample + 1, info.samples - 1);
    float3 a = savedOffset(history, info, row, sample);
    if (sample == next) return a;
    float3 b = savedOffset(history, info, row, next);
    int64_t start = int64_t(info.start) + int64_t(sample) * AIR_SAVED_STEP;
    int64_t end = start + AIR_SAVED_STEP;
    int64_t livingStart = max(start, birth);
    float part = saturate(float(int64_t(tick) - livingStart) / float(end - livingStart));
    float3 before = savedOffset(history, info, row, sample > 0 ? sample - 1 : sample);
    float3 after = savedOffset(history, info, row, min(next + 1, info.samples - 1));
    // Reconstruct tangent velocities from neighbouring saved positions.
    float3 entering = sample == 0 ? b - a : 0.5 * (b - before);
    float3 leaving = next + 1 == info.samples ? b - a : 0.5 * (after - a);
    if (livingStart > start)
    {
        entering = float3(0.0);
        leaving *= float(end - livingStart) / AIR_SAVED_STEP;
    }
    return lerp(a, b, part * part * (3.0 - 2.0 * part))
        + part * (1.0 - part) * ((1.0 - part) * entering - part * leaving);
}
