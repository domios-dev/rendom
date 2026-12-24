// The film functions of the fixture: one ball. See crates/rendom-core/slang/film.slang.
import film;
import hit;

static const uint BALL = 0x348f1364u;   // Name "ball"; a test compares it

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 own = place - float3(-0.9, 1.5, 1.0);
    return { length(own) - 1.0, BALL, own };
}

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    // A plain check pattern of 25 cm in the solid stone, so that a pattern that swims is seen.
    float3 p = floor((hit.pattern_point + hit.pattern_offset) * 4.0);
    float dark = fmod(abs(p.x + p.y + p.z), 2.0) < 1.0 ? 1.0 : 0.6;
    return { hit.colour * 0.35 * dark, 0.8, hit.normal, 0.0, float3(0.0) };
}
