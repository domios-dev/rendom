// What the styles share: strokes that belong to a thing, paper that belongs to the sheet, tones without noise.
#ifndef RENDOM_BRUSH
#define RENDOM_BRUSH
#include "rendom/shading/noise.slang"

// Blots drawn out downwards, about -1 to 1, in the finished building. They keep nearly one size in the picture: two
// sizes, the one twice the other, are mixed by the distance, so the pattern never slides over the thing when the
// camera comes near; new strokes grow while the old ones pale.
float strokes_at(float3 home, float size, uint salt)
{
    // a lean, as a hand makes it
    float3 p = float3(home.x + 0.22 * home.z, home.y + 0.13 * home.z, home.z * 0.38);
    float octave = log2(size), low = floor(octave), part = smoothstep(0.0, 1.0, octave - low);
    float sum = 0.0;
    for (uint i = 0; i < 2; i++)
    {
        float s = exp2(low + float(i)), w = i == 0 ? 1.0 - part : part;
        if (w < 0.001) continue;
        // the salt belongs to the size, or the pattern would change where the next pair begins
        uint own = salt + 16u * uint(int(low) + int(i) + 64);
        float3 q = p / s;
        sum += w * (1.3 * smooth_noise(q, own).height + 0.6 * smooth_noise(q * float3(2.7, 2.7, 1.3) + 5.3, own + 1u).height);
    }
    // the mean of two unlike patterns is flatter than each of them
    return sum / sqrt(part * part + (1.0 - part) * (1.0 - part));
}

// Washes of the sky: broad and lying across. `home` is the way there, so they stay in the sky when the camera turns.
// `size`: how high a stroke is, in pixels of a picture of 1920 rows.
float strokes_sky(float3 home, float size, uint salt)
{
    float s = size * picture.pixel;
    float3 q = float3(home.xy / (3.6 * s), (home.z + 0.05 * home.x) / s);
    return 1.3 * smooth_noise(q, salt).height + 0.5 * smooth_noise(q * 2.1 + 3.7, salt + 1u).height + 0.22 * smooth_noise(q * 4.7 + 9.1, salt + 2u).height;
}

// The same on a floor or on water. Seen from the side a pixel covers a long stretch of it, so both directions have a
// size of their own, or the strokes far away would be finer than a pixel and glitter.
float strokes_flat(float2 home, float2 size, uint salt)
{
    float2 octave = log2(size), low = floor(octave), part = smoothstep(0.0, 1.0, octave - low);
    float sum = 0.0, square = 0.0;
    for (uint i = 0; i < 4; i++)
    {
        float2 which = float2(i & 1, i >> 1), v = lerp(1.0 - part, part, which);
        float w = v.x * v.y;
        if (w < 0.001) continue;
        float2 at = low + which;
        uint own = salt + 16u * uint(int(at.x) + 64) + 4096u * uint(int(at.y) + 64);
        float3 q = float3(home / exp2(at), 0.5);
        sum += w * (1.3 * smooth_noise(q, own).height + 0.6 * smooth_noise(q * 2.3 + 5.3, own + 1u).height);
        square += w * w;
    }
    return sum / sqrt(square);
}

// Strokes on a thing; `pixels`: how wide, in pixels of a picture of 1920 rows. `way`: from the camera to the thing.
float strokes(Part part, float3 way, float pixels, uint salt)
{
    float size = pixels * picture.pixel * part.depth;
    if (part.piece != NO_PIECE || part.object == 0 || abs(part.normal.z) < 0.9) return strokes_at(part.home, size, salt);
    float lean = 1.0 / max(abs(dot(part.normal, way)), 0.004);
    float2 along = abs(normalize(way.xy + 1e-6));
    return strokes_flat(part.home.xy, size * float2(3.0, 0.6) * (1.0 + along * (lean - 1.0)), salt);
}

// The tooth of the paper, about -1 to 1. It belongs to the sheet: it stands still whatever the film does.
float paper_tooth(float2 pixel)
{
    float2 p = pixel / picture.unit;
    return 1.1 * smooth_noise(float3(p / 5.5, 0.5), 7001).height + 0.8 * smooth_noise(float3(p / 2.6, 3.5), 7002).height
         + 0.5 * smooth_noise(float3(p.x / 38.0, p.y / 30.0, 1.5), 7003).height;
}

struct Tone { float share; float3 light; float clear; };

static const float2 DISC[16] = {
    float2(0.177, 0.0), float2(-0.226, 0.207), float2(0.035, -0.394), float2(0.284, 0.371), float2(-0.522, -0.093),
    float2(0.495, -0.315), float2(-0.166, 0.615), float2(-0.316, -0.607), float2(0.688, 0.25), float2(-0.712, 0.294),
    float2(0.343, -0.734), float2(0.254, 0.809), float2(-0.764, -0.443), float2(0.897, -0.197), float2(-0.547, 0.779),
    float2(-0.126, -0.976) };

// Light and share around a pixel, only from the same thing: takes the noise of few samples away and keeps its edges.
Tone calm(int2 p, Part part, float reach)
{
    if (part.object != 0 && part.piece == NO_PIECE)
    {
        // A mirror is seen by single chance rays: a wide bell along its waves.
        float3 light = float3(0.0);
        float clear = 0.0, all = 0.0;
        int2 most = int2(ceil(picture.unit * float2(11.0, 6.0)));
        for (int y = -most.y; y <= most.y; y++)
            for (int x = -most.x; x <= most.x; x++)
            {
                int2 q = p + int2(x, y);
                if (pictureObject(q) != part.object) continue;
                float w = exp(-(float(x * x) / 60.0 + float(y * y) / 18.0) / (picture.unit * picture.unit));
                light += w * pictureLight(q); clear += w * pictureClear(q); all += w;
            }
        if (all > 0.0) return { part.share, light / all, clear / all };
    }
    Tone t = { part.share, part.light, pictureClear(p) };
    float sum = 1.0;
    for (uint i = 0; i < 16; i++)
    {
        int2 q = p + int2(round(DISC[i] * reach * picture.unit));
        Part other = picturePart(q, 0);
        // a flying stone has the light of its own faces only
        if (other.object != part.object || (part.away > 0.5 && other.row != part.row)) continue;
        float w = other.cover * saturate(1.0 - 4.0 * (1.0 - (part.object == 0 ? 1.0 : dot(other.normal, part.normal))));
        t.share += w * other.share; t.light += w * other.light; t.clear += w * pictureClear(q);
        sum += w;
    }
    return { t.share / sum, t.light / sum, t.clear / sum };
}

float bright_of(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
// A line by its pressure, its place and its company: far things and small steps are drawn thinner, a crowd of lines much
// thinner, and what is several times further away than `far` has none. Widths in pixels of a picture of 1920 rows.
float pen(Edges e, float line, float far, float hand, float press, float small)
{
    float depth = e.depth / max(far, 1.0);
    float place = pow(1.0 / max(depth, 1.0), 0.6) * (1.0 - smoothstep(2.6, 3.4, depth));
    float step = lerp(small, 1.0, saturate(e.jump / 4.0));
    float room = lerp(1.0, 0.22, smoothstep(0.12, 0.30, e.crowd));
    return 0.5 * line * step * place * room * max(1.0 + press * hand, 0.4);
}
// Ink of a line of this half width at this distance. No width, no ink.
float stroke_ink(float half, float distance) { return saturate((half - distance) * picture.unit + 0.5) * smoothstep(0.0, 0.25, half); }
Part near_side(Edges e)
{
    Part p = { 1.0, 1, 0, 0, NO_PIECE, false, 0.0, e.home, float3(0.0), e.depth, 0.0, float3(0.0), float3(0.0), false, false, false };
    return p;
}

// What shines by itself: bright, though no lamp lights it.
float glows(float tone, float share) { return smoothstep(0.22, 0.40, tone) * (1.0 - smoothstep(0.1, 0.4, share)); }
// Water and other planes mostly mirror: what a lamp gives them is not seen, only what they mirror.
float matte(Part part) { return part.piece == NO_PIECE ? 0.0 : 1.0; }
// Brightness in steps that look equal.
float as_seen(float bright) { return pow(max(bright, 0.0), 0.42); }
// 1 for candle light, 0 for grey and blue.
float warmth(float3 c) { return smoothstep(0.12, 0.5, (c.r - c.b) / max(c.r + c.b, 1e-4)); }
#endif
