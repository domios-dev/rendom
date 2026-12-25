// Window panes with warm light behind them.
#ifndef RENDOM_GLOW
#define RENDOM_GLOW
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"
#include "rendom/shading/surface.slang"

// The colour of a glowing body, linear, with brightness 1. `kelvin`: 1500 to 10000.
// The place in the colour chart follows Krystek, "An algorithm to calculate correlated colour temperature" (1985).
float3 glowing(float kelvin)
{
    float t = kelvin;
    float u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
    float v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
    float d = 2.0 * u - 8.0 * v + 4.0;
    float x = 3.0 * u / d, y = 2.0 * v / d;
    float3 c = float3(x / y, 1.0, (1.0 - x - y) / y);
    return max(float3(dot(c, float3(3.2406, -1.5372, -0.4986)), dot(c, float3(-0.9689, 1.8758, 0.0415)), dot(c, float3(0.0557, -0.2040, 1.0570))), 0.0);
}

// Windows light up one after another as `lit` goes from 0 to 1, each with a short flare.
float pane_lit(uint seed, Pane p)
{
    if (p.lit >= 1.0) return 1.0;
    // each needs a quarter of the way
    float x = (p.lit - 0.75 * piece_random(seed, 64)) * 4.0;
    if (x <= 0.0) return 0.0;
    return smoothstep(0.0, 0.3, x) * (1.0 + p.flare * smoothstep(0.1, 0.35, x) * (1.0 - smoothstep(0.35, 1.0, x)));
}

// How bright the whole window is, 0 for a dark one. The same seed always gives the same window.
float pane_light(uint seed, Pane p)
{
    return piece_random(seed, 61) < p.dark_share ? 0.0 : p.glow * (1.0 - p.glow_spread * piece_random(seed, 62)) * pane_lit(seed, p);
}

// A pane at one point. point, normal, pixel and seed as for `stone`. from_middle: metres from the middle of the pane, in
// its own unturned space with z up. The light is that of a flame behind the glass, a little below the middle.
Skin pane(float3 point, float3 from_middle, float3 normal, float pixel, uint seed, Pane p)
{
    Relief wave = bumps(point, p.wave_size, 0.35, 0.0, 2, pixel, 601) * p.wave_depth;
    float cloud = bumps(point, p.cloud_size, 0.45, 0.0, 3, pixel, 611).height;
    Skin o;
    o.normal = normalize(normal - (wave.slope - normal * dot(normal, wave.slope)));
    o.colour = float3(0.01);
    o.mirror = float3(p.mirror);
    o.roughness = widen(p.roughness, wave.lost);
    o.chalk = 0.0;
    float3 q = from_middle + float3(0, 0, p.flame_low);
    q -= normal * dot(q, normal);       // only along the glass
    // a flame reaches further up than down
    q.z *= q.z > 0.0 ? 0.65 : 1.0;
    float near = exp(-dot(q, q) / (p.flame_size * p.flame_size));
    float kelvin = p.warmth - p.warmth_fall * (1.0 - near) + p.warmth_spread * (2.0 * piece_random(seed, 63) - 1.0);
    o.glow = glowing(max(kelvin, 1500.0)) * (pane_light(seed, p) * lerp(p.flame_rest, 1.0, near) * max(0.0, 1.0 + p.cloud * cloud));
    return o;
}
#endif
