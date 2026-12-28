// How light leaves a surface, for one direction of light and one direction of view.
#ifndef RENDOM_SURFACE
#define RENDOM_SURFACE
#include "rendom/shading/noise.slang"

// What a material gives. The normal is in the space it was asked in.
struct Skin
{
    float3 normal;
    float3 colour;       // share of the light that comes back from inside, for each colour
    float3 mirror;      // share that is mirrored, seen from straight above
    float roughness;    // of the mirror: 0.03 to 1
    float chalk;        // 0 smooth and even, 1 dusty: brighter from the side
    float3 glow;        // light of its own
};

// The size of a pixel on a surface, in metres. `spread`: size of a pixel at one metre, 2 tan(half the view angle) /
// picture height. `facing`: cosine between the normal and the way to the eye.
float pixel_size(float distance, float spread, float facing) { return distance * spread / sqrt(clamp(facing, 0.12, 1.0)); }

// Roughness when unevenness finer than a pixel is no longer drawn: a far ripple becomes a softer mirror.
float widen(float roughness, float lost)
{
    float a = roughness * roughness;
    return min(1.0, sqrt(sqrt(a * a + 2.0 * min(lost, 0.5))));
}

// A normal on the side of the eye. Relief can turn it away; then the surface would look black.
float3 face_eye(float3 n, float3 to_eye)
{
    float d = dot(n, to_eye);
    return d >= 0.02 ? n : normalize(n + to_eye * (0.02 - d));
}

// The share of light that a mirror of this roughness gives back when every facet mirrors all, without the light that
// hits a second facet. Our own fit to the integral over all directions for the facets below; off by at most 0.003 for
// `facing` above 0.012.
float mirror_share(float facing, float r)
{
    float t = 1.3 * r * r / (facing + 1.3 * r * r);
    static const float4x4 FIT = float4x4(
        0.0723506, -4.2171, -10.0892, 22.9319,
        0.559887, 27.7071, -28.3802, -58.3589,
        -0.61277, -50.5535, 103.681, -7.83607,
        -0.0677745, 27.7938, -69.1369, 36.5933);
    float4 powers = float4(1.0, r, r * r, r * r * r);
    float4 c = mul(FIT, powers) + float4(113.399, -129.458, 97.6066, -38.1686) * (r * r * r * r);
    float loss = t * (c.x + t * (c.y + t * (c.z + t * c.w)));
    loss += r * dot(float4(-0.00729339, 1.58994, 9.41564, -44.4399) + facing * float4(0.0170965, -3.08568, 11.4256, -4.50348), powers);
    return saturate(1.0 - loss);
}

// What share is mirrored in total when looking at this angle: more from the side, less so on a rough surface.
float3 mirrored(float3 mirror, float facing, float r)
{
    if (all(mirror <= 0.0)) return float3(0.0);
    float q = saturate(1.0 - facing + r * (-0.368 + 0.756 * facing - r * (0.135 + 0.058 * facing)));
    float q2 = q * q;
    return mirror + (1.0 - mirror) * (q2 * q2 * q);
}

// The integral behind the rough diffuse part: how much more a dusty surface sends to the side.
float side_share(float c)
{
    float s2 = max(0.0, 1.0 - c * c), s = sqrt(s2);
    return s * (acos(clamp(c, -1.0, 1.0)) - s * c - 2.0 / 3.0) + (2.0 / 3.0) * s / max(c, 1e-4) * (1.0 - s2 * s);
}

// What a light of brightness 1 shows, the cosine of the light included: multiply it with the colour of the light. A white
// matte face turned to the light shows exactly 1; the factor pi of the physical formula is already in here.
// A white surface in even white light gives back exactly what it got (to about 0.3 %): what the mirror takes is missing
// below it, and light that hits the surface twice is not lost. The share of the mirror follows the way to the eye only,
// so light and eye cannot be exchanged; trace from the eye.
//
// The dusty part follows Portsmouth, Kutz and Hill, "EON: A Practical Energy-Preserving Rough Diffuse BRDF" (2024);
// the facets are GGX with Smith's shadowing for both directions together (Walter 2007, Heitz 2014). Written from the
// formulas.
float3 surface_light(Skin s, float3 to_light, float3 to_eye)
{
    float nl = dot(s.normal, to_light), nv = clamp(dot(s.normal, to_eye), 0.012, 1.0);
    if (nl <= 0.0) return float3(0.0);
    float r = clamp(s.roughness, 0.03, 1.0), a = r * r, a2 = a * a;
    float3 share = mirrored(s.mirror, nv, r);

    float3 h = normalize(to_light + to_eye);
    // the cross product keeps small mirrors exact where 1 - cosine would be rounded away
    float3 x = cross(s.normal, h);
    float nh = saturate(dot(s.normal, h)), d = dot(x, x) + a2 * nh * nh;
    float facets = a2 / (d * d);
    float seen = 0.5 / (nl * sqrt(a2 + (1.0 - a2) * nv * nv) + nv * sqrt(a2 + (1.0 - a2) * nl * nl));
    float3 light = share * (facets * seen / mirror_share(nv, r));

    float k = 1.0 / (1.0 + (0.5 - 4.0 / (3.0 * TURN)) * s.chalk);
    float along = dot(to_light, to_eye) - nl * nv;
    float once = k * (1.0 + s.chalk * (along > 0.0 ? along / max(nl, nv) : along));
    // light that leaves only after a second hit
    float even = k * (1.0 + (2.0 / 3.0 - 56.0 / (15.0 * TURN)) * s.chalk);
    float out_v = 1.0 - k * (1.0 + s.chalk * (2.0 / TURN) * side_share(nv));
    float out_l = 1.0 - k * (1.0 + s.chalk * (2.0 / TURN) * side_share(nl));
    float3 again = s.colour * s.colour * even / (1.0 - s.colour * (1.0 - even));
    float3 inside = s.colour * once + again * (max(0.0, out_v) * max(0.0, out_l) / max(1e-6, 1.0 - even));
    return (light + (1.0 - share) * inside) * nl;
}
#endif
