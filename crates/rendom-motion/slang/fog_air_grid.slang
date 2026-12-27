import wind;
import point_air;

struct FogWindMap
{
    float4 originTime;
    float4 stepGround;
    float4 travelHeight;
};

ConstantBuffer<FogWindMap> fogWindMap;
ConstantBuffer<AirClock> airClock;
StructuredBuffer<AirSpan> airSpans;
StructuredBuffer<WindVortex> airSources;
RWTexture2D<float4> fogMotion;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    fogMotion.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    float3 where = fogWindMap.originTime.xyz + fogWindMap.stepGround.xyz * float3(id.x, id.y % width, id.y / width);
    float3 from = where;
    float time = fogWindMap.originTime.w;
    float travelled = 0.0;
    // Follow the nearby source and gust history backward. Beyond this interval
    // the broad flow carries the fog texture by its analytic travel.
    for (uint step = 0; step < 7; ++step)
    {
        float at = time - (float(step) + 0.5) * 0.15;
        WindSpan span = airSpan(airSpans, airClock.spanCount, at);
        float3 air = airVelocity(from, at, airClock, span, airSources, step * airClock.sourceCount);
        from -= 0.15 * air;
        from.z = max(from.z, fogWindMap.stepGround.w);
        travelled += 0.15;
    }
    float start = time - travelled;
    WindSpan then = airSpan(airSpans, airClock.spanCount, start);
    float3 motion = where - from + airTravel(start, then) * airHeight(from, airClock);
    fogMotion[id.xy] = float4(clamp(motion, -65504.0, 65504.0), 0.0);
}
