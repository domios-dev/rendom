module wind;
import motion;
import random;

public struct WindSpan
{
    public float at;
    public float seconds;
    public float3 travel;
    public float3 constantVelocity;
    public float3 linearVelocity;
    public float3 quadraticVelocity;
    public float2 scalar;
    public float2 gust;
};

public struct SceneWind
{
    public float gustSize;
    public float irregularity;
    public float turbulence;
    public float ground;
    public float referenceHeight;
    public float heightExponent;
    public uint seed;
};

float3 sampleWindNoise(uint seed, float3 place, float time)
{
    float4 here = float4(place, time);
    float4 cell = floor(here);
    return noiseVector(seed, int4(cell), here - cell);
}

void windEddy(uint seed, float3 place, float time, out float3 curl, out float3 potential)
{
    float4 here = float4(place, time);
    int4 cell = int4(floor(here));
    float4 t = here - floor(here);
    float4 soft = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    float3 dSoft = 30.0 * t.xyz * t.xyz * (t.xyz - 1.0) * (t.xyz - 1.0);
    curl = 0.0;
    potential = 0.0;
    for (uint corner = 0; corner < 16; ++corner)
    {
        int4 side = int4(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1, corner >> 3);
        int4 at = cell + side;
        float4 w = select(side == 1, soft, 1.0 - soft);
        float3 d = select(side.xyz == 1, dSoft, -dSoft);
        uint h = randomOfSample(uint2(seed, 0), uint(at.w), uint2(at.xy), uint(at.z), 0);
        float3 noise = float3(h & 1023, (h >> 10) & 1023, (h >> 20) & 1023) / 511.5 - 1.0;
        float3 gradient = float3(d.x * w.y * w.z, w.x * d.y * w.z, w.x * w.y * d.z) * w.w;
        curl += cross(gradient, noise);
        potential += noise * (w.x * w.y * w.z * w.w);
    }
}

public struct WindVortex
{
    public float4 positionRadius;
    public float4 axisHeight;
    public float4 speeds;
};

float3 wakeRoll(float3 side, float3 up, float across, float high)
{
    float core = max(1.0 - 1.4 * (across * across + high * high), 0.0);
    return (up * across - side * high) * (core * core);
}

public float3 wakeSide(float3 axis)
{
    float3 side = cross(axis, float3(0, 0, 1));
    return dot(side, side) > 0.01 ? normalize(side) : float3(1, 0, 0);
}

float3 windVortex(float3 place, float aboveGround, WindVortex source)
{
    float radius = source.positionRadius.w;
    float3 axis = source.axisHeight.xyz;
    float3 delta = place - source.positionRadius.xyz;
    if (source.speeds.w == 3.0)
    {
        float3 edge = float3(axis.xy, 0.0);
        float3 front = float3(axis.y, -axis.x, 0.0);
        float3 up = float3(0.0, 0.0, axis.z);
        float across = dot(delta, edge) / source.speeds.y;
        float outside = dot(delta, front) / radius;
        float high = dot(delta, up) / source.axisHeight.w;
        float aa = across * across;
        float span = saturate(1.0 - 0.60 * aa * aa);
        float od = outside - 0.15, hd = high + 0.52;
        float draw = max(1.0 - 0.39 * od * od - 0.90 * hd * hd, 0.0);
        float oc = outside - 0.48, hc = high - 0.11;
        float curl = max(1.0 - 0.54 * oc * oc - 1.65 * hc * hc, 0.0);
        float speed = source.speeds.x, coast = source.speeds.z;
        float normal = speed * draw * (-0.62 - 0.26 * high) + coast * curl * curl * (0.34 - 1.85 * high);
        float vertical = speed * draw * (0.68 + 0.14 * outside) + coast * curl * curl * (0.86 - 0.99 * outside);
        return (front * normal + up * vertical) * span;
    }
    if (source.speeds.w == 1.0)
    {
        float across = dot(delta, axis) / radius;
        float high = aboveGround / source.axisHeight.w;
        float ridge = max(1.0 - across * across, 0.0);
        float roof = max(1.0 - high, 0.0);
        float along = ridge * ridge * roof * (1.0 - 3.0 * high);
        float up = (4.0 * 0.6) * across * ridge * high * roof * roof;
        return (axis * along + float3(0, 0, up)) * source.speeds.x;
    }
    float axial = dot(delta, axis);
    if (source.speeds.w == 2.0)
    {
        float length = source.axisHeight.w;
        float offset = (axial + 0.46 * length) / (0.63 * length);
        float3 side = wakeSide(axis), up = cross(side, axis);
        float across = dot(delta, side) / radius, high = dot(delta, up) / radius;
        float envelope = max(1.0 - offset * offset, 0.0) *
            max(1.0 - (across * across + high * high) * 0.25, 0.0);
        float3 roll = wakeRoll(side, up, across + 0.78, high) - wakeRoll(side, up, across - 0.78, high);
        float3 radial = side * across + up * high;
        float3 draw = axis * 0.68 - radial * 0.18;
        float3 axialFlow = (draw + roll * 2.3) * (envelope * envelope);
        float vertical = axis.z * axis.z;
        float collarOffset = sqrt(across * across + high * high) - 0.76;
        float collar = max(1.0 - 2.7 * collarOffset * collarOffset, 0.0);
        float underneath = clamp(-axial / length, 0.0, 0.65);
        float3 entrained = axis * (2.15 * collar) - radial * (1.72 * underneath);
        return (axialFlow + entrained * (vertical * envelope)) * source.speeds.x;
    }
    float3 radial = (delta - axis * axial) * (1.0 / radius);
    float radiusFade = max(1.0 - dot(radial, radial), 0.0);
    float rise = 2.0 * axial / source.axisHeight.w;
    float heightFade = max(1.0 - rise * rise, 0.0);
    float fade = radiusFade * heightFade;
    float3 velocity = cross(axis, radial) * source.speeds.x - radial * source.speeds.y + axis * source.speeds.z;
    velocity.z *= min(aboveGround / radius, 1.0);
    return velocity * (fade * fade);
}

// The span is the last one starting at or before time. Pre-roll before the first
// key uses the initial wind without a ramp, including for negative film times.
public float3 wind(float3 place, float time, SceneWind s, WindSpan span)
{
    float elapsed = time - span.at;
    float part = span.seconds > 0.0 ? elapsed / span.seconds : 0.0;
    float3 mean = span.constantVelocity + (span.linearVelocity + span.quadraticVelocity * part) * part;
    float3 average = span.constantVelocity + (span.linearVelocity * 0.5 + span.quadraticVelocity * (part / 3.0)) * part;
    float3 travel = span.travel + average * elapsed;
    float speed = span.scalar.x + span.scalar.y * part;
    float strength = span.gust.x + span.gust.y * part;
    float height = pow(max((place.z - s.ground) / s.referenceHeight, 0.01), s.heightExponent);
    float3 advected = (place - travel) * (1.0 / s.gustSize);
    mean *= height;
    float3 velocity = mean;
    if (strength != 0.0 && speed != 0.0)
    {
        float3 gust = sampleWindNoise(s.seed, advected, time * s.irregularity / 5.0);
        velocity += mean * (gust.x * strength);
    }
    if (s.turbulence != 0.0 && speed != 0.0)
    {
        float wall = min(max(place.z - s.ground, 0.0) / s.referenceHeight, 1.0);
        float fade = wall * wall * (3.0 - 2.0 * wall);
        float gradient = 6.0 * wall * (1.0 - wall) / (s.referenceHeight * (3.0 / s.gustSize));
        float3 curl, potential;
        windEddy(s.seed ^ 0x7ea9d48bu, advected * 3.0, time * s.irregularity, curl, potential);
        velocity += (curl * fade + cross(float3(0.0, 0.0, gradient), potential)) * (speed * s.turbulence);
    }
    return velocity;
}


float shelterFactor(float3 place, float2 way, WindVortex s)
{
    float3 d = place - s.positionRadius.xyz;
    float3 halfSize = s.axisHeight.xyz;
    float2 side = float2(-way.y, way.x);
    float deep = dot(halfSize.xy, abs(way));
    float wide = dot(halfSize.xy, abs(side));
    float lee = dot(d.xy, way) - deep;
    float core = max(0.0, wide - max(lee, 0.0) * 0.085);
    float edges = 1.0 - smoothstep(core * 0.66, core + 0.22 * halfSize.z, abs(dot(d.xy, side)));
    float top = 1.0 - smoothstep(0.54 * halfSize.z, 1.12 * halfSize.z, d.z);
    float tail = smoothstep(-0.2 * halfSize.z, 0.25 * halfSize.z, lee)
        * (1.0 - smoothstep(2.52 * halfSize.z, 9.0 * halfSize.z, lee));
    return 1.0 - 0.95 * edges * top * tail;
}

// A caller can upload the sampled source list once and reuse it across its queries.
public float3 wind(float3 place, float time, SceneWind s, WindSpan span,
                   StructuredBuffer<WindVortex> sources, uint first, uint count)
{
    float3 velocity = wind(place, time, s, span);
    float aboveGround = max(0.0, place.z - s.ground);
    uint i = 0;
    for (; i < count; ++i)
    {
        WindVortex source = sources[first + i];
        if (source.speeds.w == 4.0) break;
        velocity += windVortex(place, aboveGround, source);
    }
    if (i < count && length(velocity.xy) > 1e-4)
    {
        float2 way = normalize(velocity.xy);
        for (; i < count; ++i)
            velocity *= shelterFactor(place, way, sources[first + i]);
    }
    return velocity;
}
