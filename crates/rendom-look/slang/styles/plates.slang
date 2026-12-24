// Two flat inks on black stock, as a screen print: hard shapes of light, dots only in the half shadow and in fog, and
// plates that may lie a little off each other.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

struct Shape { float light; float candle; };

// The mean around any place, also between pixels. Shapes are cut from this smooth number: so their edge follows it to a
// fraction of a pixel, and the noise of few samples cannot fray it. Water is smoothed along its waves.
Shape around(float2 at)
{
    int2 middle = int2(round(at));
    Part here = picturePart(middle, 0);
    bool water = here.piece == NO_PIECE && here.object != 0;
    float width = max(filmValue(LOOK_ROUND) * picture.unit, 0.7);
    float2 wide = water ? width * float2(2.4, 1.3) : float2(width);
    int2 reach = min(int2(ceil(2.0 * wide)), int2(9, 6));
    Shape sum = { 0, 0 };
    float all = 0.0;
    for (int y = -reach.y; y <= reach.y; y++)
        for (int x = -reach.x; x <= reach.x; x++)
        {
            int2 q = middle + int2(x, y);
            float2 d = (float2(q) - at) / wide;
            float w = exp(-0.5 * dot(d, d));
            float3 c = pictureLight(q);
            float tone = as_seen(bright_of(c)), warm = warmth(c), share = pictureShare(q);
            uint object = pictureObject(q);
            bool flat = object == 0 || pictureFlat(q);
            // the sky is never solid: it has its dots
            float lit = object == 0 ? 0.0 : flat ? 0.0 : 1.9 * share * smoothstep(0.05, 0.3, pictureClear(q));
            float plain = object == 0 ? 0.0 : 0.9 * tone + 0.12 * glows(tone, flat ? 0.0 : share);
            if (pictureSpared(object)) { sum.light += w; all += w; continue; }
            sum.light += w * max(plain, lit) * (1.0 - warm);
            sum.candle += w * tone * warm;
            all += w;
        }
    if (water)
    {
        // The mirror in flat shapes: brighter than the light needs elsewhere, and broken by the strokes of the water.
        float broken = strokes(here, pictureWay(at), 26.0, 61);
        sum.light = sum.light * filmValue(LOOK_WATER) * 3.0 + all * 0.13 * broken;
        sum.candle = sum.candle * 2.0 + all * 0.10 * broken * step(1e-3, sum.candle);
    }
    return { sum.light / all, sum.candle / all };
}

// How much of a cell of dots is covered, for a share from 0 to 1.
float dot_at(float2 inside, float size, float share)
{
    bool holes = share > 0.5;
    float r = sqrt((holes ? 1.0 - share : share) / 3.14159265);
    float d = length(holes ? 0.5 - abs(inside) : inside);
    float on = saturate((r - d) * size * picture.unit + 0.5) * smoothstep(0.0, 0.02, holes ? 1.0 - share : share);
    return holes ? 1.0 - on : on;
}

// Three sizes of dots, and quick steps between them, so that a dot grows and does not pop.
float three_sizes(float share)
{
    float x = saturate(share / 0.42) * 3.0, low = floor(x);
    return (low + smoothstep(0.30, 0.70, x - low)) / 3.0 * 0.42;
}

// The dots belong to the sheet: they stand still and only grow and shrink. One dot asks for its size once, at its
// middle, so it stays round; at the border of a thing the pixel asks for itself.
float dots(float2 pixel, float turn)
{
    float size = filmValue(LOOK_DOT), c = cos(radians(turn)), s = sin(radians(turn));
    float2 p = (pixel + 0.5) / picture.unit;
    float2 q = float2(c * p.x + s * p.y, c * p.y - s * p.x) / size, cell = floor(q) + 0.5;
    float2 middle = float2(c * cell.x - s * cell.y, s * cell.x + c * cell.y) * size * picture.unit - 0.5;
    int2 here = int2(round(pixel)), at = int2(round(middle));
    if (pictureObject(at) != pictureObject(here)) at = here;
    // the fog of a few samples is uneven: the mean of the cell is not
    float share = 0.0, all = 0.0;
    uint object = pictureObject(at);
    bool sky = object == 0;
    for (uint i = 0; i < 16; i++)
    {
        int2 o = at + int2(round(DISC[i] * 0.9 * size * picture.unit));
        if (pictureObject(o) != object) continue;
        // the night air lies before the sky, with all its light; before things only what fog there is
        float fog = 1.0 - pictureClear(o);
        share += sky ? 1.35 * bright_of(pictureLight(o)) * 5.0 : 6.5 * pictureFog(o) * smoothstep(0.12, 0.6, fog);
        all += 1.0;
    }
    share = all > 0.0 ? share / all : 0.0;
    if (sky) share *= lerp(1.0, 0.45, smoothstep(0.0, 0.7, pictureWay(float2(at)).z));
    return dot_at(q - cell, size, three_sizes(filmValue(LOOK_FOG) * share));
}

float dots_of(float2 pixel, float share, float turn)
{
    float size = filmValue(LOOK_DOT), c = cos(radians(turn)), s = sin(radians(turn));
    float2 p = (pixel + 0.5) / picture.unit;
    float2 q = float2(c * p.x + s * p.y, c * p.y - s * p.x) / size;
    return dot_at(frac(q) - 0.5, size, three_sizes(share));
}

float first_plate(float2 at, float light)
{
    int2 p = int2(round(at));
    float edge = 1.0 - filmValue(LOOK_LIGHT), solid = smoothstep(edge - 0.012, edge + 0.012, light);
    float wide = filmValue(LOOK_HALF) * 0.4, half = 0.0;
    Part part = picturePart(p, 0);
    if (wide > 0.0 && matte(part) > 0.0 && solid < 1.0)
    {
        // Half shadow is what a thing has on itself. The soft step to the thing behind it is none.
        Tone t = calm(p, part, 6.0);
        float own = 1.9 * t.share * smoothstep(0.05, 0.3, t.clear);
        if (own < edge) half = dots_of(at, 0.42 * smoothstep(edge - wide, edge, own), 22.5);
    }
    return max(solid, max(half, dots(at, 22.5)));
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float2 off_one = float2(filmValue(LOOK_BLUE_X), filmValue(LOOK_BLUE_Y)) * float(picture.size.x);
    float2 off_two = float2(filmValue(LOOK_SLIDE_X), filmValue(LOOK_SLIDE_Y)) * float(picture.size.x);
    float2 at_one = float2(pixel) - off_one, at_two = float2(pixel) - off_two;
    Shape one = around(at_one), two = one;
    if (any(off_one != off_two)) two = around(at_two);
    float first = first_plate(at_one, one.light);
    float second = smoothstep(0.468, 0.492, two.candle);

    // Black lines cut the lit shapes; in the dark the same line stands in the first ink. Black is the sheet: it stays.
    Edges e = pictureEdges(p);
    float hand = e.outline < 20.0 ? strokes(near_side(e), float3(0, 1, 0), 80.0, 31) : 0.0;
    // small steps have no line at all, so that the great shapes carry the picture
    float great = smoothstep(filmValue(LOOK_SMALL) - 1.0, filmValue(LOOK_SMALL) + 1.0, e.jump);
    float half = pen(e, filmValue(LOOK_LINE), filmValue(LOOK_FAR), hand, 0.6, 0.5) * great * (1.0 - 0.75 * smoothstep(0.14, 0.32, e.crowd));
    float outline = stroke_ink(half, e.outline);
    float joints = filmValue(LOOK_JOINTS) * (1.0 - smoothstep(0.15, 0.21, e.grid));
    float cut = stroke_ink(0.5 * joints, min(e.joint, e.crease));
    float edge = 1.0 - filmValue(LOOK_LIGHT), lit = smoothstep(edge - 0.10, edge, one.light);
    first = lerp(first, 1.0 - lit, outline);
    first *= 1.0 - cut * lit * smoothstep(0.02, 0.10, pictureShare(p));

    float3 stock = filmValue3(LOOK_STOCK);
    float tooth = paper_tooth(float2(pixel)), grain = filmValue(LOOK_GRAIN);
    stock *= 1.0 + 0.25 * grain * tooth;
    float3 colour = lerp(stock, filmValue3(LOOK_INK_ONE), first);
    colour = lerp(colour, filmValue3(LOOK_INK_TWO), second);
    // a dry print: the tooth of the sheet shows a little through solid ink
    return lerp(colour, stock, grain * (0.04 + 0.08 * smoothstep(-0.2, 1.0, tooth)) * max(first, second));
}
