// The ball of the film: the one thing that everything here meets. `follow` and `attract` ask the same function.
import film;
import names;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 own = place - float3(0.0, 0.0, 2.2);
    return { length(own) - 1.5, OBJECT_BALL, own };
}
