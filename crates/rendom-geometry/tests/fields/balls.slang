// Three balls; the third moves 1 m each second to the right, turns, and was at x = 0 at tick 0.
import film;

static const float RADII[3] = { 1.5, 0.7, 0.9 };

float3 middle(uint i, int tick)
{
    if (i == 0) return float3(-4.0, 3.0, 2.0);
    if (i == 1) return float3(-2.6, 3.0, 2.8);
    return float3(float(tick) / 48000.0, 5.0, 1.5);
}

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    FieldPoint best = { 1e9, 0, float3(0.0) };
    for (uint i = 0; i < 3; i++)
    {
        float3 own = place - middle(i, moment.tick);
        float d = length(own) - RADII[i];
        if (i == 2)
        {
            float a = -float(moment.tick) / 48000.0;
            own = float3(cos(a) * own.x - sin(a) * own.y, sin(a) * own.x + cos(a) * own.y, own.z);
        }
        if (d < best.distance) best = { d, 101 + i, own };
    }
    return best;
}
