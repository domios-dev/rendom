// A look of the fixture: a plain check pattern of 25 cm in the solid stone, so that a pattern
// that swims or stretches is seen at once.
import film;
import hit;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    float3 p = floor((hit.pattern_point + hit.pattern_offset) * 4.0);
    float dark = fmod(abs(p.x + p.y + p.z), 2.0) < 1.0 ? 1.0 : 0.6;
    return { hit.colour * 0.35 * dark, 0.8, hit.normal, 0.0, float3(0.0) };
}
