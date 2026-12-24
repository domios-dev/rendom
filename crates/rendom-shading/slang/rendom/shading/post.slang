// The finish of a picture: glow around bright places, tone curve, film grain. All lengths are shares of the picture
// height, so a small preview and the final picture look the same.
#ifndef RENDOM_POST
#define RENDOM_POST
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"

// Rows of the small picture the bloom is made in. The same for every size, so the bloom is the same.
static const uint BLOOM_ROWS = 480;

// Mean colour of the part of a picture that one pixel of a smaller picture covers. Works for every ratio of sizes.
float3 shrink(Texture2D<float4> from, uint2 from_size, uint2 pixel, uint2 to_size)
{
    float2 step = float2(from_size) / float2(to_size), a = float2(pixel) * step, b = a + step;
    uint2 lo = uint2(a), hi = min(uint2(ceil(b - 1e-3)), from_size);
    float4 sum = float4(0.0);
    for (uint y = lo.y; y < hi.y; y++)
        for (uint x = lo.x; x < hi.x; x++)
        {
            float2 part = min(b, float2(x, y) + 1.0) - max(a, float2(x, y));
            sum += float4(from[uint2(x, y)].rgb, 1.0) * (part.x * part.y);
        }
    return sum.rgb / sum.a;
}

// Bell curve along one way. `width`: one standard deviation, in pixels of this picture. The edge goes on outside.
float3 spread(Texture2D<float4> from, uint2 size, uint2 pixel, int2 way, float width)
{
    int reach = int(ceil(3.0 * width));
    float4 sum = float4(0.0);
    for (int i = -reach; i <= reach; i++)
    {
        int2 q = clamp(int2(pixel) + way * i, int2(0), int2(size) - 1);
        float w = exp(-0.5 * float(i * i) / max(1e-6, width * width));
        sum += float4(from[uint2(q)].rgb, 1.0) * w;
    }
    return sum.rgb / sum.a;
}

// Puts the three glows together: strengths that add up to 1.
float3 bloom_weights(Post p)
{
    float3 w = float3(1.0, p.bloom_fall, p.bloom_fall * p.bloom_fall);
    return w / (w.x + w.y + w.z);
}

// The light that spreads is taken away where it came from: bloom adds no light.
float3 with_bloom(float3 colour, float3 glow, Post p) { return lerp(colour, glow, p.bloom); }

// Light of the scene to light of the screen, 0 to `white`. Black stays black, and nothing reaches `white`.
float3 tone_curve(float3 colour, Post p)
{
    float3 x = max(colour, 0.0) * exp2(p.exposure);
    float grey = dot(x, float3(0.2126, 0.7152, 0.0722));
    x = max(lerp(float3(grey), x, p.saturation), 0.0);
    // y = x^c / (x^c / white + k), with k such that middle_in becomes middle_out
    float k = pow(p.middle_in, p.contrast) * (1.0 / p.middle_out - 1.0 / p.white);
    float3 t = pow(x, float3(p.contrast));
    float3 each = t / (t / p.white + k);
    // the same curve on the brightest colour alone keeps the hue
    float most = max(x.r, max(x.g, x.b));
    float tm = pow(most, p.contrast), y = tm / (tm / p.white + k);
    float3 hue = most > 0.0 ? x * (y / most) : float3(0.0);
    // half way to each colour on its own, as film does; then very bright light pales
    float3 c = 0.5 * (hue + each);
    return lerp(c, float3(y), 0.75 * p.fade_colour * smoothstep(0.35, 1.0, y / p.white));
}

// Light of the screen to the numbers in a PNG (sRGB).
float3 encode(float3 c)
{
    return select(c <= 0.0031308, c * 12.92, 1.055 * pow(max(c, 0.0031308), 1.0 / 2.4) - 0.055);
}

// Film grain at one pixel, mean 0. It is a pattern on the film, not on the pixels: a small picture shows the mean of
// what a large one shows. pixel: from the top left. height: of the picture, in pixels. frame: number of the film frame.
float grain(uint2 pixel, float height, uint frame, Post p)
{
    // four points across the finest bump
    float step = 1.0 / (height * p.grain_size);
    int n = clamp(int(ceil(step * 2.5)), 1, 6);
    float sum = 0.0;
    for (int i = 0; i < n * n; i++)
    {
        float2 q = (float2(pixel) + (float2(i % n, i / n) + 0.5) / float(n)) * step;
        sum += smooth_noise(float3(q, 0.37), hash(frame, 801)).height + 0.6 * smooth_noise(float3(q * 1.9, 0.61), hash(frame, 802)).height;
    }
    return sum / float(n * n) * 2.6;
}

// Adds the grain to encoded colours. Pure black stays black.
float3 with_grain(float3 encoded, float grain, Post p)
{
    float y = dot(encoded, float3(0.2126, 0.7152, 0.0722));
    float strength = lerp(p.grain_shadow, 1.0, smoothstep(0.05, 0.40, y)) * (1.0 - 0.6 * smoothstep(0.6, 1.0, y)) * saturate(y * 40.0);
    return encoded + grain * p.grain * strength;
}
#endif
