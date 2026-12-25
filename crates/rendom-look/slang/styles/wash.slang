// Ink and wash: an ink outline that swells and thins, two or three washes one over the other, each with a dried edge,
// and bare paper as the light.
import film;
import hit;
import finished;
import names;
#include "brush.slang"

float3 taken(float3 colour) { return -log(clamp(colour, 0.01, 0.99)); }

struct Laid { float cold; float second; float warm; float dawn; float dark; };

// Three washes, each laid when the one below was dry. Pigment runs to the rim of each and dries there.
float washes(float wet, float soft, float edge)
{
    static const float AT[3] = { 0.20, 0.50, 0.80 }, LOAD[3] = { 0.38, 0.52, 0.62 };
    float pigment = 0.0;
    for (uint i = 0; i < 3; i++)
    {
        float over = wet - AT[i], body = smoothstep(-soft, soft, over);
        float rim = body * exp(-over * over / 0.0011);
        pigment += LOAD[i] * (body * (1.0 - 0.12 * edge) + 0.95 * edge * rim);
    }
    return pigment;
}

Laid laid_on(int2 p, Part part, float3 way, float edge_near)
{
    bool sky = part.object == 0;
    float solid = matte(part), rough = filmValue(LOOK_ROUGH), wide = filmValue(LOOK_STROKE), edge = filmValue(LOOK_EDGE);
    Tone t = calm(p, part, solid > 0.0 ? 5.0 : 9.0);
    float tone = as_seen(bright_of(t.light)), glow = glows(tone, t.share), warm = warmth(t.light);
    // on a thing the colour of candles is as strong as their light there, or it would lie in blots like damp
    if (solid > 0.0) warm *= smoothstep(0.08, 0.45, tone);
    float blot, fine = 0.0, open = tone, spread = 0.0;
    if (sky)
    {
        blot = strokes_sky(part.home, 5.5 * wide, 41);
        // paler towards the horizon, and around whatever shines there
        open = 1.15 * tone + 0.34 * (1.0 - smoothstep(-0.02, 0.62, part.home.z));
        // one thin wash lies everywhere, so that what shines stays the only bare paper
        open = min(open, 0.62 * (1.22 - filmValue(LOOK_BARE)));
        spread = 0.36;
    }
    else
    {
        // a stone in flight is laid in with one touch of the brush
        blot = part.away > 0.5 ? 0.0 : strokes(part, way, solid > 0.0 ? wide : 1.4 * wide, 11);
        fine = part.away > 0.5 ? 0.0 : strokes(part, way, 0.34 * wide, 12);
        // the share of the lamp makes the light and the picture beneath only leans it: dark stone can be bare paper
        open = tone * lerp(1.45, 0.95, t.clear) + 0.85 * solid * smoothstep(0.05, 0.28, t.share) + lerp(0.0, 0.6, saturate(1.8 * tone - 0.3)) * glow;
        if (solid <= 0.0) open = 1.75 * tone;
        spread = lerp(0.28, 0.20, solid) * (1.0 - 0.75 * glow);
    }
    float dark = saturate(1.0 - open / max(1.22 - filmValue(LOOK_BARE), 0.2));
    // one stone takes a little more than the next
    float own = solid * (1.0 - glow) * lerp(0.10, 0.34, part.away) * (piece_random(part.seed, 77) - 0.5);
    float wet = dark + rough * ((spread * blot + 0.05 * fine) * smoothstep(0.0, 0.2, dark) + own);
    float pigment = washes(sky ? max(wet, 0.24) : wet, sky ? 0.012 : 0.02, edge) * (sky ? 0.85 : 1.0);
    // it also gathers along the outlines of the thing
    pigment *= 1.0 + 0.5 * edge * exp(-edge_near * edge_near / 9.0);
    // a wash is thicker where the brush was full
    pigment *= filmValue(LOOK_DARK) * (1.0 + 0.16 * rough * blot);

    Laid l;
    // The second colour lies in broad patches in the shadow, most of all near candles, whose light leans it.
    float near = smoothstep(-0.45, 0.0, (t.light.r - t.light.b) / max(t.light.r + t.light.b, 1e-4));
    float broad = sky ? strokes_sky(part.home, 9.0 * wide, 51) : strokes(part, way, 5.0 * wide, 51);
    float second = saturate(filmValue(LOOK_SECOND) * (0.45 + 1.1 * broad + 1.3 * near));
    // a warm sky is dawn: rose above, gold at the horizon
    float dawn = sky ? smoothstep(0.02, 0.35, (t.light.r - t.light.b) / max(t.light.r + t.light.b, 1e-4)) : 0.0;
    float sunrise = dawn * (1.0 - smoothstep(0.02, 0.26, part.home.z + 0.10 * blot));
    float cold = pigment * (1.0 - 0.85 * warm) * (1.0 - 0.75 * dawn);
    l.cold = cold * (1.0 - second);
    l.second = cold * second;
    l.dawn = dawn * (0.55 + 0.7 * pigment) * (1.0 - 0.8 * sunrise);
    l.warm = max(sunrise * (0.45 + 0.25 * blot), (sky ? 0.0 : warm) * lerp(0.55, 1.1, dark));
    if (!sky && solid <= 0.0)
    {
        // On water candle light is laid as two washes as well: broken by the waves, each with its dried edge.
        float gold_wet = warm * smoothstep(0.15, 0.75, tone) + 0.20 * blot + 0.20 * strokes(part, way, 0.5 * wide, 13);
        static const float AT[2] = { 0.24, 0.62 }, LOAD[2] = { 0.26, 0.42 };
        l.warm = 0.0;
        // where gold lies there is no blue below it, up to its edge and not in a soft ring around it
        float gold = smoothstep(-0.02, 0.02, gold_wet - AT[0]) * warm;
        l.cold = pigment * (1.0 - 0.85 * gold) * (1.0 - second);
        l.second = pigment * (1.0 - 0.85 * gold) * second;
        for (uint i = 0; i < 2; i++)
        {
            float over = gold_wet - AT[i], body = smoothstep(-0.02, 0.02, over);
            l.warm += warm * LOAD[i] * body * (1.0 + 0.9 * edge * exp(-over * over / 0.0016));
        }
    }
    l.dark = dark;
    return l;
}

float3 film_picture(uint2 pixel, FilmMoment moment)
{
    int2 p = int2(pixel);
    float3 way = pictureWay(float2(pixel));
    Edges e = pictureEdges(p);

    Laid all = { 0, 0, 0, 0, 0 };
    for (uint i = 0; i < PICTURE_PARTS; i++)
    {
        Part part = picturePart(p, i);
        if (part.cover <= 0.0 || part.spared) continue;
        Laid l = laid_on(p, part, way, e.outline);
        float c = part.cover;
        all.cold += c * l.cold; all.second += c * l.second; all.warm += c * l.warm; all.dawn += c * l.dawn; all.dark += c * l.dark;
    }

    // the sheet: its tooth, and a margin the brush did not reach
    float tooth = paper_tooth(float2(pixel)), grain = filmValue(LOOK_GRAIN), edge = filmValue(LOOK_EDGE);
    float2 at = (float2(pixel) + 0.5) / picture.unit, whole = float2(picture.size) / picture.unit;
    float2 side = min(at, whole - at);
    float margin = filmValue(LOOK_MARGIN), inside = 1.0, shore = 0.0;
    if (margin > 0.0)
    {
        float ragged = min(side.x, side.y) - margin * (1.0 + 0.55 * smooth_noise(float3(at / 90.0, 9.5), 7010).height + 0.25 * smooth_noise(float3(at / 21.0, 2.5), 7011).height);
        inside = smoothstep(-1.5, 1.5, ragged);
        shore = inside * exp(-ragged * ragged / 30.0);
    }
    // pigment settles in the hollows of the paper
    float settle = inside * (1.0 + 0.34 * grain * tooth) * (1.0 + 0.6 * edge * shore);
    float3 colour = filmValue3(LOOK_PAPER) * (1.0 + 0.035 * grain * tooth)
        * exp(-settle * (all.cold * taken(filmValue3(LOOK_SHADOW)) + all.second * taken(filmValue3(LOOK_SHADOW_TWO))
                       + all.warm * taken(filmValue3(LOOK_CANDLE)) + all.dawn * taken(filmValue3(LOOK_DAWN))));

    // The pen. Its pressure belongs to the thing it draws.
    float line = filmValue(LOOK_LINE);
    float hand = min(e.outline, min(e.joint, e.crease)) < 20.0 ? strokes(near_side(e), way, 70.0, 21) : 0.0;
    float ink = stroke_ink(pen(e, line, filmValue(LOOK_FAR), hand, 0.85 * filmValue(LOOK_PRESSURE), 0.42), e.outline);
    // Joints and corners are only hinted at: near the edge of the light, and not where they crowd.
    float band = smoothstep(0.02, 0.15, all.dark) * (1.0 - smoothstep(0.35, 0.62, all.dark));
    float hint = saturate(0.55 + 1.1 * hand) * filmValue(LOOK_JOINTS) * lerp(0.10, 1.0, band) * (1.0 - 0.7 * smoothstep(0.17, 0.27, e.grid));
    ink = max(ink, hint * stroke_ink(0.22 * line, min(e.joint, e.crease)));
    // ink skips the hollows of the paper where the pen is light
    ink *= saturate(1.0 + 0.35 * grain * (tooth + 0.2)) * inside;
    return lerp(colour, filmValue3(LOOK_INK), ink);
}
