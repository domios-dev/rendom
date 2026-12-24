// Ink and wash: an ink outline that swells and thins, thin washes one over the other, and bare paper as the light.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

// Two thin layers of colour over the paper: how much light each takes away in red, green and blue.
float3 glaze(float3 paper, float cold, float warm)
{
    float3 shadow = -log(clamp(filmValue3(LOOK_SHADOW), 0.01, 0.99)), candle = -log(clamp(filmValue3(LOOK_CANDLE), 0.01, 0.99));
    return paper * exp(-cold * shadow - warm * candle);
}

struct Laid { float cold; float warm; float deep; };

// How much pigment lies on one thing.
Laid laid_on(int2 p, Part part, float3 way, float edge_near)
{
    Tone t = calm(p, part, 5.0);
    float tone = as_seen(bright_of(t.light)), warm = warmth(t.light);
    // the lamp's share makes the light, the picture beneath only leans it: stone of any colour can be bare paper
    float glow = glows(tone, t.share), solid = matte(part);
    float open = tone * lerp(1.45, 0.85, t.clear) + 0.70 * solid * smoothstep(0.08, 0.40, t.share) + lerp(0.0, 0.45, saturate(1.6 * tone - 0.35)) * glow;
    float dark = saturate(1.0 - open / max(1.25 - filmValue(LOOK_BARE), 0.2));

    float wide = filmValue(LOOK_STROKE), rough = filmValue(LOOK_ROUGH);
    float blot = strokes(part, way, wide, 11);
    float fine = strokes(part, way, 0.34 * wide, 12);
    // one stone takes a little more than the next
    float own = solid * (1.0 - glow) * 0.12 * (piece_random(part.seed, 77) - 0.5);
    // the sky is laid wet in wet: wide and soft; on stone the brush leaves its shape
    float hard = part.object == 0 ? 0.0 : 0.7 + 0.3 * solid;
    float wet = dark + rough * (lerp(0.13, 0.15, hard) * blot + 0.06 * hard * fine) * smoothstep(0.0, 0.25, dark) * (1.0 - 0.6 * glow) + own * rough;

    // Three washes, each laid when the one below is dry. Pigment runs to the rim of each and dries there.
    static const float AT[3] = { 0.16, 0.44, 0.72 }, LOAD[3] = { 0.34, 0.46, 0.62 };
    float rim_size = filmValue(LOOK_EDGE), pigment = 0.0;
    for (uint i = 0; i < 3; i++)
    {
        float over = wet - AT[i];
        float soft = lerp(0.20, 0.022, hard), body = smoothstep(-soft, soft, over);
        float rim = hard * body * exp(-over * over / 0.0016);
        pigment += LOAD[i] * (body * (1.0 - 0.10 * rim_size) + 0.62 * rim_size * rim);
    }
    // it also gathers along the outlines of the thing
    pigment *= 1.0 + 0.55 * rim_size * exp(-edge_near * edge_near / 9.0);
    // each wash is thicker where the brush went twice
    pigment = lerp(pigment, 1.5 * saturate(wet), 0.35) * filmValue(LOOK_DARK);
    Laid l;
    l.warm = warm * lerp(0.35, 1.1, saturate(0.8 * dark + 0.25 * (1.0 + blot))) * smoothstep(0.02, 0.2, tone);
    l.cold = pigment * (1.0 - 0.8 * warm);
    l.deep = dark;
    return l;
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    Edges e = pictureEdges(p);

    Laid all = { 0, 0, 0 };
    for (uint i = 0; i < PICTURE_PARTS; i++)
    {
        Part part = picturePart(p, i);
        if (part.cover <= 0.0) continue;
        Laid l = laid_on(p, part, way, min(e.outline, 1.5 * e.crease));
        all.cold += part.cover * l.cold; all.warm += part.cover * l.warm; all.deep += part.cover * l.deep;
    }

    // the sheet: its tooth, and a margin the brush did not reach
    float tooth = paper_tooth(float2(pixel)), grain = filmValue(LOOK_GRAIN);
    float all_grain = 1.0 + 0.30 * grain * tooth;
    float2 at = (float2(pixel) + 0.5) / picture.unit, whole = float2(picture.size) / picture.unit;
    float2 side = min(at, whole - at);
    float margin = filmValue(LOOK_MARGIN);
    float ragged = min(side.x, side.y) - margin * (1.0 + 0.55 * smooth_noise(float3(at / 90.0, 9.5), 7010).height + 0.25 * smooth_noise(float3(at / 21.0, 2.5), 7011).height);
    float inside = margin > 0.0 ? smoothstep(-1.5, 1.5, ragged) : 1.0;
    float shore = margin > 0.0 ? inside * exp(-ragged * ragged / 30.0) : 0.0;
    float3 paper = filmValue3(LOOK_PAPER) * (1.0 + 0.035 * grain * tooth);
    float3 colour = glaze(paper, all.cold * all_grain * inside * (1.0 + 0.5 * filmValue(LOOK_EDGE) * shore), all.warm * all_grain * inside);

    // The pen. Its pressure belongs to the thing it draws; far things and small steps get a thin line.
    float line = filmValue(LOOK_LINE), press = filmValue(LOOK_PRESSURE);
    Part near;
    near.home = e.home; near.depth = e.depth; near.piece = 0; near.object = 1; near.normal = float3(0.0);
    float hand = e.outline < 20.0 || e.joint < 20.0 || e.crease < 20.0 ? strokes(near, way, 70.0, 21) : 0.0;
    float far = pow(saturate(filmValue(LOOK_FAR) / max(e.depth, 1.0)), 0.6);
    float half = 0.5 * line * lerp(0.42, 1.0, saturate(e.jump / 4.0)) * far * max(1.0 + 0.85 * press * hand, 0.4);
    float unit = picture.unit;
    float ink = saturate((half - e.outline) * unit + 0.5);
    // joints and corners are only hinted at: here and there, most in the half dark
    float hint = saturate(0.55 + 1.1 * hand) * filmValue(LOOK_JOINTS) * (0.35 + 0.65 * smoothstep(0.0, 0.25, all.deep) * (1.0 - smoothstep(0.7, 1.0, all.deep)));
    ink = max(ink, hint * saturate((0.22 * line - min(e.joint, e.crease)) * unit + 0.5));
    // ink skips the hollows of the paper where the pen is light
    ink *= saturate(1.0 + 0.35 * grain * (tooth + 0.2)) * inside;
    return lerp(colour, filmValue3(LOOK_INK), ink);
}
