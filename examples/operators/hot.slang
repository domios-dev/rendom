// Sandstone that glows as hot as `heat` says. The pattern is that of the block, so it runs on through every cut.
import film;
import hit;
import names;
#include "rendom/shading/noise.slang"

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    float3 stone = hit.pattern_point + hit.pattern_offset;
    Relief wide = bumps(stone, 0.6, 0.55, 0.0, 5, pixel, 11), fine = bumps(stone, 0.05, 0.6, 0.0, 4, pixel, 23);
    // layers, as sand has settled
    float layers = 0.5 + 0.5 * sin(stone.z * 26.0 + 5.0 * wide.height);
    float3 colour = lerp(filmValue3(LOOK_DARK), filmValue3(LOOK_LIGHT), saturate(0.45 + 0.5 * wide.height + 0.25 * layers));
    Surface s = plainSurface(colour * (1.0 + 0.10 * fine.height), 0.85, hit.normal);
    float heat = piece_heat(hit);
    // red first, then orange; the pattern stays to be seen in it
    s.glow = filmValue(LOOK_GLOW) * heat * heat * heat * lerp(float3(1.0, 0.10, 0.01), float3(1.0, 0.42, 0.10), heat)
           * (0.25 + 1.2 * saturate(0.5 - wide.height));
    return s;
}
