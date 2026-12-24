// The right one of two equal boxes, standing on the floor.
import film;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 own = place - float3(1.0, 0.0, 0.45);
    const float c = 0.8253356, s = 0.5646425;       // 0.6 rad around Z
    own = float3(c * own.x + s * own.y, c * own.y - s * own.x, own.z);
    float3 d = abs(own) - 0.5 * float3(0.8, 0.6, 0.9);
    return { length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0), 78, own + float3(0, 0, 0.45) };
}
