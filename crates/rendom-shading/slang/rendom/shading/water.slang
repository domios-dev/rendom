// Black water with fine ripples.
#ifndef RENDOM_WATER
#define RENDOM_WATER
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"
#include "rendom/shading/surface.slang"

// Water at one point of a level surface with z up.
// point: metres on the water. time: film time in seconds; the ripples run with it as real ones do, and any time can be
// asked for alone. pixel: `pixel_size` at this point.
Skin water(float2 point, float time, float pixel, uint seed, Water w)
{
    static const int WAVES = 28;
    float ruffled = 1.0 - w.patches * smoothstep(0.25, -0.25, bumps(float3(point, 0.03 * time), w.patch_size, 0.5, 0.0, 3, pixel, 401).height);
    float2 slope = float2(0.0);
    float lost = 0.0;
    float steep = 0.5 * TURN * w.ripple_height / w.ripple_size * ruffled;
    for (int i = 0; i < WAVES; i++)
    {
        uint h = hash(seed, 500u + uint(i));
        float part = (float(i) + unit(h)) / float(WAVES);
        float size = w.ripple_size * exp2(-4.0 * part);            // from the longest down to a sixteenth of it
        float turn = radians(w.wind + w.ripple_spread * (2.0 * unit(mix_bits(h + 1u)) - 1.0));
        float2 way = float2(cos(turn), sin(turn));
        float k = TURN / size;
        // weight and skin of the water give the speed: short ripples are driven by the skin
        float speed = sqrt(9.81 * k + 7.3e-5 * k * k * k);
        float high = steep * lerp(1.0, w.ripple_fine, part);
        float seen = visible(size, pixel);
        slope += way * (high * seen * cos(k * dot(way, point) - speed * time + TURN * unit(mix_bits(h + 2u))));
        lost += 0.25 * high * high * (1.0 - seen * seen);
    }
    Skin o;
    o.normal = normalize(float3(-slope, 1.0));
    o.colour = w.colour;
    o.mirror = float3(w.mirror);
    o.roughness = widen(w.roughness, lost);
    o.chalk = 0.0;
    o.glow = float3(0.0);
    return o;
}
#endif
