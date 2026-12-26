// A ball that remembers how often it was asked, and tells it as its object.
import film;

static uint calls;
static int since = 7;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    calls++;
    since++;
    FieldPoint p = { (length(place) - 1.0) * 0.5, 1000 * uint(since) + calls, place };
    return p;
}
