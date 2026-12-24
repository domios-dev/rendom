// Two balls: 81 is matt, 82 a mirror.
import film;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 a = place - float3(-0.85, 0.3, 0.8), b = place - float3(0.75, 0.9, 2.35);
    float matt = length(a) - 0.8, mirror = length(b) - 0.75;
    if (matt < mirror) return { matt, 81, a };
    return { mirror, 82, b };
}
