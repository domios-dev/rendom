import wind;
import point_air;

struct FogWindMap
{
    float4 originTime;
    float4 stepGround;
    float4 travelHeight;
    float4 groundGrid;
    float4 carrier;
};

ConstantBuffer<FogWindMap> fogWindMap;
ConstantBuffer<AirClock> airClock;
StructuredBuffer<AirSpan> airSpans;
StructuredBuffer<WindVortex> airSources;
RWTexture2D<float4> fogMotion;
StructuredBuffer<float> groundHeights;

float wakeOpening(float3 p, WindVortex s, float age)
{
    float3 axis = s.axisHeight.xyz;
    float3 side = wakeSide(axis), up = cross(side, axis);
    float3 delta = p - s.positionRadius.xyz;
    float along = dot(delta, axis) / s.axisHeight.w;
    float across = abs(dot(delta, side)) / s.positionRadius.w;
    float height = abs(dot(delta, up)) / s.positionRadius.w;
    float trail = smoothstep(-1.04, -0.75, along) * (1.0 - smoothstep(-0.15, 0.19, along));
    float fades = 1.0 - smoothstep(0.13, 0.94, age);
    float speed = smoothstep(0.15, 1.6, s.speeds.x);
    float opening = (1.0 - smoothstep(0.60, 1.22, across)) * (1.0 - smoothstep(0.8, 1.58, height));
    float flank = across - 0.40 * age - 0.21 * saturate(-along);
    float edges = smoothstep(0.82, 1.26, flank) * (1.0 - smoothstep(1.26, 2.0, flank));
    return (opening - 0.78 * edges) * trail * fades * speed;
}

// Negative while a ledge is drawing a trail, positive while its air coasts
// past the stopped ledge. The falling return is negative again.
float ledgePhase(float3 p, WindVortex s)
{
    float3 delta = p - s.positionRadius.xyz;
    float2 edge = s.axisHeight.xy;
    float across = dot(delta.xy, edge) / s.speeds.y;
    float front = dot(delta.xy, float2(edge.y, -edge.x)) / s.positionRadius.w;
    float high = delta.z / s.axisHeight.w;
    float envelope = (1.0 - smoothstep(0.65, 1.65, abs(across)))
        * (1.0 - smoothstep(0.78, 2.4, abs(front - 0.3)))
        * (1.0 - smoothstep(0.6, 1.6, abs(high)));
    return envelope * clamp(s.speeds.z - 0.52 * s.speeds.x, -3.0, 3.0);
}

float groundHeight(uint x, uint y, uint side, float floor)
{
    float z = groundHeights[y * side + x];
    return z == -65504.0 ? floor : z + fogWindMap.carrier.z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    fogMotion.GetDimensions(width, height);
    if (id.x >= width || id.y >= height) return;
    if (id.y >= 192)
    {
        uint x = id.x, y = id.y - 192;
        uint right = min(x + 1, width - 1), above = min(y + 1, width - 1);
        float floor = asfloat(airClock.padding.y);
        bool moving = fogWindMap.carrier.w > 0.0;
        float missing = moving ? -65504.0 : floor;
        float z = groundHeight(x, y, width, missing);
        float east = groundHeight(right, y, width, missing);
        float north = groundHeight(x, above, width, missing);
        float diagonal = groundHeight(right, above, width, missing);
        float upper = max(max(z, east), max(north, diagonal));
        float4 corners = float4(z, east, north, diagonal);
        if (moving) corners = select(corners == missing, float4(65504.0), corners);
        float lower = min(min(corners.x, corners.y), min(corners.z, corners.w));
        float valid = groundHeights[y * width + x] != -65504.0 ? 1.0 : 0.0;
        if (moving && upper == missing) { lower = floor; upper = floor; }
        fogMotion[id.xy] = float4(moving && valid == 0.0 ? 0.0 : z, lower, upper, valid);
        return;
    }
    if (id.x >= 24) return;
    float3 where = fogWindMap.originTime.xyz + fogWindMap.stepGround.xyz * float3(id.x, id.y % 24, id.y / 24);
    float3 from = where;
    float time = fogWindMap.originTime.w;
    float travelled = 0.0;
    float opening = 0.0, edges = 0.0, ledge = 0.0;
    WindSpan now = airSpan(airSpans, airClock.spanCount, time);
    // Follow the nearby source and gust history backward. Beyond this interval
    // the broad flow carries the fog texture by its analytic travel.
    for (uint step = 0; step < 7; ++step)
    {
        float at = time - (float(step) + 0.5) * 0.15;
        WindSpan span = airSpan(airSpans, airClock.spanCount, at);
        uint first = step * airClock.sourceCount;
        if (airClock.padding.x != 0)
        {
            float3 drift = (airTravel(time, now) - airTravel(at, span)) * airHeight(where, airClock);
            for (uint j = 0; j < airClock.sourceCount; ++j)
            {
                WindVortex s = airSources[first + j];
                if (s.speeds.w == 3.0 && step == 0 && fogWindMap.carrier.w > 0.0)
                {
                    float pulse = ledgePhase(where, s);
                    if (abs(pulse) > abs(ledge)) ledge = pulse;
                }
                if (s.speeds.w != 2.0) continue;
                float tear = wakeOpening(where - drift, s, time - at);
                opening = max(tear, opening);
                edges = max(-tear, edges);
            }
        }
        float3 air = airVelocity(from, at, airClock, span, airSources, first);
        from -= 0.15 * air;
        from.z = max(from.z, fogWindMap.stepGround.w);
        travelled += 0.15;
    }
    float start = time - travelled;
    WindSpan then = airSpan(airSpans, airClock.spanCount, start);
    float3 motion = where - from + airTravel(start, then) * airHeight(from, airClock);
    fogMotion[id.xy] = float4(clamp(motion, -65504.0, 65504.0), fogWindMap.carrier.w > 0.0 ? ledge : opening - edges * (1.0 - opening));
}
