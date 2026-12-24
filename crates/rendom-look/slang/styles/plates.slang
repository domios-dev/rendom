// Two flat inks on black stock, as a screen print: hard shapes of light, dots only where light is half or in fog, and
// a second plate that may lie a little off the first.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

struct Plates { float light; float candle; float clear; float dim; };

// The mean around any place, also between pixels. Shapes are cut from this smooth number: so their edge follows it to a
// fraction of a pixel, and the noise of few samples cannot fray it.
Plates around(float2 at)
{
    float width = max(filmValue(LOOK_ROUND) * picture.unit, 0.7);
    int reach = int(ceil(2.0 * width));
    int2 middle = int2(round(at));
    Plates sum = { 0, 0, 0, 0 };
    float all = 0.0;
    for (int y = -reach; y <= reach; y++)
        for (int x = -reach; x <= reach; x++)
        {
            int2 q = middle + int2(x, y);
            float2 d = float2(q) - at;
            float w = exp(-0.5 * dot(d, d) / (width * width));
            float3 c = pictureLight(q);
            float tone = as_seen(bright_of(c)), warm = warmth(c), clear = pictureClear(q);
            // what a lamp lights fully is solid, whatever its own colour
            float raw = pictureShare(q), share = picturePart(q, 0).piece == NO_PIECE ? 0.0 : raw;
            sum.light += w * max(0.9 * tone + 0.10 * glows(tone, raw), 1.9 * share * smoothstep(0.05, 0.3, clear)) * (1.0 - warm);
            sum.candle += w * tone * warm;
            sum.clear += w * clear;
            sum.dim += w * pictureFog(q) * (1.0 - warm);
            all += w;
        }
    return { sum.light / all, sum.candle / all, sum.clear / all, sum.dim / all };
}

// How much of a cell of dots is covered, for a share from 0 to 1. The dots belong to the sheet and only grow and shrink.
float dots(float2 pixel, float share, float turn)
{
    float size = filmValue(LOOK_DOT), a = radians(turn);
    float2 p = (pixel + 0.5) / picture.unit;
    float2 q = float2(cos(a) * p.x + sin(a) * p.y, cos(a) * p.y - sin(a) * p.x) / size;
    float2 c = abs(frac(q) - 0.5);
    share = saturate(share);
    // round dots up to the half, round holes beyond it
    bool holes = share > 0.5;
    float r = sqrt((holes ? 1.0 - share : share) / 3.14159265);
    float d = holes ? length(0.5 - c) : length(c);
    float on = saturate((r - d) * size * picture.unit + 0.5) * smoothstep(0.0, 0.02, holes ? 1.0 - share : share);
    return holes ? 1.0 - on : on;
}

// Solid above the half shadow, bare below it, dots between.
float plate(float2 pixel, float tone, float at, float wide, float turn, float fog)
{
    float solid = smoothstep(at - 0.012, at + 0.012, tone);
    float half = saturate((tone - (at - wide)) / max(wide, 1e-3));
    half = wide > 0.0 ? 0.62 * smoothstep(0.0, 1.0, half) : 0.0;
    return max(solid, dots(pixel, max(half, fog), turn));
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float2 slide = float2(filmValue(LOOK_SLIDE_X), filmValue(LOOK_SLIDE_Y)) * picture.unit;
    Plates here = around(float2(p)), there = here;
    if (any(slide != 0.0)) there = around(float2(p) - slide);
    float at = 1.0 - filmValue(LOOK_LIGHT), wide = filmValue(LOOK_HALF) * 0.4;

    float fog = filmValue(LOOK_FOG) * 6.5 * here.dim * smoothstep(0.12, 0.6, 1.0 - here.clear);
    float first = plate(float2(pixel), here.light, at, wide, 22.5, min(fog, 0.45));
    float second = plate(float2(pixel) - slide, there.candle, 0.45, 0.35, 67.5, 0.0);

    // Black lines cut the lit shapes into stones; in the dark the same line stands in the first ink.
    Edges e = pictureEdges(p);
    float line = filmValue(LOOK_LINE);
    float far = pow(saturate(filmValue(LOOK_FAR) / max(e.depth, 1.0)), 0.6);
    Part near;
    near.home = e.home; near.depth = e.depth; near.piece = 0; near.object = 1; near.normal = float3(0.0);
    float hand = e.outline < 20.0 ? strokes(near, float3(0, 1, 0), 80.0, 31) : 0.0;
    float half = 0.5 * line * far * lerp(0.45, 1.0, saturate(e.jump / 4.0)) * max(1.0 + 0.6 * hand, 0.45);
    float outline = saturate((half - e.outline) * picture.unit + 0.5);
    float cut = saturate((0.45 * filmValue(LOOK_JOINTS) - min(e.joint, e.crease)) * picture.unit + 0.5) * step(0.01, filmValue(LOOK_JOINTS));
    float lit = smoothstep(at - 0.5 * wide - 0.05, at, here.light);
    first = lerp(first, 1.0 - lit, outline);
    first *= 1.0 - cut * lit * smoothstep(0.02, 0.10, pictureShare(p));

    float3 colour = lerp(filmValue3(LOOK_STOCK), filmValue3(LOOK_INK_ONE), first);
    colour = lerp(colour, filmValue3(LOOK_INK_TWO), second);
    // a dry print: the tooth of the sheet shows a little through solid ink
    float thin = filmValue(LOOK_GRAIN) * 0.10 * smoothstep(0.1, 0.9, paper_tooth(float2(pixel)));
    return lerp(colour, filmValue3(LOOK_STOCK), thin * max(first, second));
}
