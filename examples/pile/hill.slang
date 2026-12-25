// The ground of the pile: a low hill with a flat top at 1 m, folds in the ground, and three boulders.
import names;

float hillHeight(float2 p)
{
    float far = length(p);
    float hill = 1.0 * (1.0 - smoothstep(7.0, 17.0, far));
    float folds = 0.35 * sin(0.31 * p.x + 1.0) * sin(0.27 * p.y) + 0.12 * sin(0.9 * p.x) * sin(0.83 * p.y + 2.0);
    return hill + folds * smoothstep(6.5, 12.0, far);
}

float boulder(float3 p, float3 at, float3 size)
{
    float3 q = (p - at) / size;
    return (length(q) - 1.0) * min(size.x, min(size.y, size.z));
}

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    // the steepest place falls 0.35 m for each metre, so this is never more than the truth
    float ground = 0.94 * (place.z - hillHeight(place.xy));
    float stones = min(boulder(place, float3(9.5, -6.0, 0.4), float3(2.4, 1.8, 1.7)),
                   min(boulder(place, float3(-11.0, -4.0, 0.0), float3(1.9, 2.6, 1.4)),
                       boulder(place, float3(-3.0, -13.0, 0.0), float3(1.7, 1.3, 1.1))));
    return { min(ground, stones), OBJECT_HILL, place };
}
