// Pencil on paper: a thin grey line and one or two layers of hatching, for a plan or a work in progress.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

// Hatching belongs to the thing: planes at even distances through the finished building, cut by its faces. When the
// camera comes near, every second line grows out of nothing and the others stay where they are.
float hatch(Part part, float3 way, float apart, float share)
{
    float size = apart * picture.pixel * part.depth, octave = log2(size), low = floor(octave), fine = octave - low;
    float near = exp2(low), x = dot(part.home, way) / near;
    float d = abs(frac(x) - 0.5) * near / (picture.pixel * part.depth);
    // even lines are always there; odd ones pale until the next size begins without them
    bool odd = (int(floor(x)) & 1) != 0;
    float half = 0.5 * apart * share * (odd ? 1.0 - smoothstep(0.1, 0.9, fine) : 1.0) * lerp(0.8, 1.2, fine);
    return saturate((half - d) * picture.unit + 0.5) * smoothstep(0.0, 0.6, half);
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    Edges e = pictureEdges(p);
    float dark = 0.0, one = 0.0, two = 0.0, apart = filmValue(LOOK_HATCH);
    for (uint i = 0; i < PICTURE_PARTS; i++)
    {
        Part part = picturePart(p, i);
        // the sky stays paper
        if (part.cover <= 0.0 || part.object == 0 || part.spared) continue;
        Tone t = calm(p, part, 6.0);
        float solid = matte(part), open = as_seen(bright_of(t.light)) + 0.8 * solid * smoothstep(0.05, 0.30, t.share);
        float d = saturate(1.0 - open / max(1.25 - filmValue(LOOK_BARE), 0.2)) * (solid > 0.0 ? 1.0 : 0.45);
        d = saturate(d + 0.22 * strokes(part, way, 46.0, 71));
        // a stone in flight is one even grey of its own: hatching that turns with thousands of stones is a flicker
        if (part.away > 0.5) d = 0.75 * d + 0.35 * piece_random(part.seed, 77);
        dark += part.cover * d;
        if (solid <= 0.0) continue;
        float first = 0.55 * smoothstep(0.25, 0.75, d), second = 0.5 * smoothstep(0.60, 1.0, d);
        if (part.away > 0.5)
        {
            // as much lead as the hatching would take, so that nothing jumps when the stone lands
            one += part.cover * first; two += part.cover * second;
            continue;
        }
        one += part.cover * hatch(part, float3(0.62, 0.35, 0.70), apart, first);
        two += part.cover * hatch(part, float3(-0.55, 0.30, 0.78), apart * 1.15, second);
    }
    float tooth = paper_tooth(float2(pixel));
    float tone = filmValue(LOOK_DARK);
    float grey = (0.30 * smoothstep(0.15, 0.9, dark) + 0.42 * one + 0.34 * two) * tone;
    float hand = min(e.outline, min(e.joint, e.crease)) < 20.0 ? strokes(near_side(e), way, 60.0, 72) : 0.0;
    float line = filmValue(LOOK_LINE);
    float drawn = stroke_ink(pen(e, line, filmValue(LOOK_FAR), hand, 0.7, 0.5), e.outline) * (0.80 + 0.3 * hand);
    float fine = stroke_ink(0.25 * line, min(e.joint, e.crease)) * 0.5 * filmValue(LOOK_JOINTS) * saturate(0.7 + hand);
    grey = 1.0 - (1.0 - saturate(grey)) * (1.0 - saturate(drawn)) * (1.0 - saturate(fine));
    // graphite catches on the tooth of the paper
    grey *= saturate(1.0 + 0.8 * filmValue(LOOK_GRAIN) * (tooth - 0.1));
    return lerp(filmValue3(LOOK_PAPER) * (1.0 + 0.03 * filmValue(LOOK_GRAIN) * tooth), filmValue3(LOOK_LEAD), saturate(grey));
}
