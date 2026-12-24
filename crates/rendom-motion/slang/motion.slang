// What the motions share. The same calculations as in src/motions.rs and rendom-core/src/math.rs.
module motion;
import random;

public static const float PI = 3.14159265;
public static const float TICKS_PER_SECOND = 48000.0;

// Progress of a flight that ends in `left` ticks: 0 at its start, 1 at its end. A power above 1
// speeds up. The distance between two ticks does not fit into 32 bits, but no more than `flight` counts.
public float wayGone(int64_t left, int flight, float power)
{
    // The outer min stays: on the card x / x may be a little above 1, and pow gives NaN below 0.
    float share = min(float(int(min(left, int64_t(flight)))) / float(flight), 1.0);
    return pow(1.0 - share, power);
}

public float3 straight(float3 a, float3 b, float t)
{
    return a + (b - a) * t;
}

public float4 turnAround(float3 axis, float radians)
{
    return float4(axis * sin(radians * 0.5), cos(radians * 0.5));
}

// `a` after `b`.
public float4 turnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// The turn from `a` to `b` by the shorter way at even speed.
public float4 turnBetween(float4 a, float4 b, float t)
{
    float c = dot(a, b);
    float s = c < 0.0 ? -1.0 : 1.0;
    c *= s;
    float2 w = float2(1.0 - t, t);
    if (c <= 0.9995)
    {
        float angle = acos(c);
        w = sin(w * angle);
    }
    return normalize(a * w.x + b * (w.y * s));
}

// Whole periods before a tick, rounded down. `rest`: the ticks since then, from 0 to period - 1.
public int periods(int tick, int period, out int rest)
{
    int whole = tick / period;
    rest = tick - whole * period;
    if (rest >= 0) return whole;
    rest += period;
    return whole - 1;
}

float3 noiseCorner(uint which, int4 cell)
{
    uint h = randomOfSample(uint2(which, 0), uint(cell.w), uint2(cell.xy), uint(cell.z), 0);
    return float3(h & 1023, (h >> 10) & 1023, (h >> 20) & 1023) / 511.5 - 1.0;
}

// Smooth random vectors in space and time, each part from -1 to 1. Neighbours get nearly the
// same. `cell` and `part` are the whole and the broken part of the place in the noise.
public float3 noiseVector(uint which, int4 cell, float4 part)
{
    float4 s = part * part * part * (part * (part * 6.0 - 15.0) + 10.0);
    float3 sum = float3(0.0);
    for (uint corner = 0; corner < 16; corner++)
    {
        int4 side = int4(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1, corner >> 3);
        float4 near = select(side == 1, s, 1.0 - s);
        sum += noiseCorner(which, cell + side) * (near.x * near.y * near.z * near.w);
    }
    return sum;
}
