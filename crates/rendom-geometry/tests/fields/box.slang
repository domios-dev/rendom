// The box of the test `a_box_is_the_same_as_piece_and_as_field`.
import film;
import piece;

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 own = rotateBack(float4(0.18257418, 0.36514837, 0.5477226, 0.73029673), place - float3(0.0, 0.0, 1.2));
    float3 d = abs(own) - 0.5 * float3(1.4, 0.9, 0.6);
    return { length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0), 1, own };
}
