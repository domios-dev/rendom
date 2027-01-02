import film;
import hit;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    float2 p = hit.place.xy;
    float2 phase_a = float2(777.0, 1213.0) * p;
    float2 phase_b = float2(1241.0, 667.0) * p;
    float2 nudge = 0.085 * (sin(phase_a) + sin(phase_b));
    float low = 0.023 + 0.009 * sin(2.7 * p.x) * cos(4.3 * p.y);
    float rough = 0.109;
    Surface surface = plainSurface(low * float3(0.77, 0.86, 1.0), rough,
                                   normalize(hit.normal + float3(nudge, 0.0)));
    surface.mirror = 0.20;
    return surface;
}
