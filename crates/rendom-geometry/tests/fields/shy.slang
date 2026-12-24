// A floor whose distance is given a hundred times too small: right, but far too slow.
import film;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    return { 0.01 * place.z, 7, place };
}
