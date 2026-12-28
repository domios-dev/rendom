#ifndef RENDOM_WORKSHOP_FORMS
#define RENDOM_WORKSHOP_FORMS

// Rounded board. halfSize includes the bevel. Dimensions and radii are metres.
float modelBoard(float3 p, float3 halfSize, float radius)
{
    radius = clamp(radius, 0.0, min(halfSize.x, min(halfSize.y, halfSize.z)));
    float3 q = abs(p) - halfSize + radius;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - radius;
}

// Round post along Z, with the same radius around both end rims.
float modelPost(float3 p, float radius, float halfHeight, float rim)
{
    rim = clamp(rim, 0.0, min(radius, halfHeight));
    float2 q = float2(length(p.xy) - radius, abs(p.z) - halfHeight) + rim;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - rim;
}

// Turned leg along Z. Three radii describe foot, middle and top.
float modelTurnedLeg(float3 p, float halfHeight, float3 radii)
{
    float z = clamp(p.z / max(halfHeight, 0.00001), -1.0, 1.0);
    float t = abs(z);
    t = t * t * (3.0 - 2.0 * t);
    float radius = lerp(radii.y, z < 0.0 ? radii.x : radii.z, t);
    float slope = 1.5 * max(abs(radii.x - radii.y), abs(radii.z - radii.y)) / max(halfHeight, 0.00001);
    return max(abs(p.z) - halfHeight, (length(p.xy) - radius) / sqrt(1.0 + slope * slope));
}

// Separate material grain from the surface. Orient coordinates so grain runs along Z.
float3 modelPlankGrain(float3 p, float3 lightWood, float3 darkWood)
{
    float ring = sin(95.0 * length(p.xy) + 1.7 * sin(11.0 * p.y + 2.0 * p.z));
    float pores = sin(291.0 * p.x + 123.0 * p.y + 4.0 * p.z);
    return lerp(lightWood, darkWood, saturate(0.25 + 0.33 * ring + 0.12 * pores));
}

// Small geometric wear on a rounded stone. Bound the gradient of the wear.
float modelStone(float3 p, float3 halfSize, float radius, float wear, float frequency)
{
    float3 waves = sin(frequency * p);
    float detail = waves.x * waves.y * waves.z;
    return (modelBoard(p, halfSize, radius) + wear * detail) / (1.0 + 1.732051 * abs(wear * frequency));
}

float modelRoundedUnion(float a, float b, float radius)
{
    if (radius <= 0.0) return min(a, b);
    float t = max(radius - abs(a - b), 0.0) / radius;
    return min(a, b) - 0.25 * radius * t * t;
}

float modelChamferedUnion(float a, float b, float width)
{
    return min(min(a, b), (a + b - max(0.0, width)) * 0.70710678);
}
#endif
