// The distance field of the fixture: one ball. See crates/rendom-core/slang/film.slang.
import film;

static const uint BALL = 0x348f1364u;   // the name "ball" as a number; a test compares it

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 own = place - float3(-0.9, 1.5, 1.0);
    return { length(own) - 1.0, BALL, own };
}
