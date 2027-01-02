import film;
import hit;

float sinc(float x)
{
    return abs(x) > 0.0001 ? sin(x) / x : 1.0;
}

float footprint(float2 frequency, float2 dx, float2 dy)
{
    return sinc(0.5 * dot(frequency, dx)) * sinc(0.5 * dot(frequency, dy));
}

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    // Same view and the same continuous normal picture as the baseline.
    const float3 eye = float3(0, -6.8, 1.5);
    float3 forward = normalize(float3(0, 10.8, -0.9));
    const float3 right = float3(1, 0, 0);
    float3 up = cross(right, forward);
    float3 ray = normalize(hit.place - eye);
    float perpendicular_pixel = pixel * dot(ray, forward);
    float3 ray_per_z = ray / min(ray.z, -0.0001);
    float2 dx = (right - ray_per_z * right.z).xy * perpendicular_pixel;
    float2 dy = (up - ray_per_z * up.z).xy * perpendicular_pixel;
    float2 p = hit.place.xy;

    float2 first = float2(777, 1213);
    float2 second = float2(1241, 667);
    float2 mean_slope, mean_square;
    [unroll]
    for (uint axis = 0; axis < 2; ++axis)
    {
        float2 a = 0.0, b = 0.0;
        a[axis] = first[axis];
        b[axis] = second[axis];
        float pa = dot(p, a), pb = dot(p, b);
        mean_slope[axis] = 0.085 * (sin(pa) * footprint(a, dx, dy) + sin(pb) * footprint(b, dx, dy));
        float sa2 = 0.5 - 0.5 * cos(2 * pa) * footprint(2 * a, dx, dy);
        float sb2 = 0.5 - 0.5 * cos(2 * pb) * footprint(2 * b, dx, dy);
        float pair = cos(pa - pb) * footprint(a - b, dx, dy) - cos(pa + pb) * footprint(a + b, dx, dy);
        mean_square[axis] = 0.085 * 0.085 * (sa2 + sb2 + pair);
    }
    // Small-slope normal moments. The two screen axes can have very
    // different world footprints at grazing incidence.
    float variance = max(0.0, mean_square.x + mean_square.y - dot(mean_slope, mean_slope));
    float mean_length = rsqrt(1.0 + variance / (1.0 + dot(mean_slope, mean_slope)));
    const float base_rough = 0.109;
    float rough = base_rough;
#if PROBE_TOKSVIG
    // Convert GGX roughness to the curvature-matched power-cosine
    // exponent. Toksvig widens that exponent by the unresolved variance.
    // The engine evaluates the adjusted roughness with normalized GGX.
    float g = pow(base_rough, 4.0);
    float n = max(1.0, 4.0 * (1.0 - g) / g);
    float filtered = n * mean_length / (mean_length + n * (1.0 - mean_length));
    rough = sqrt(sqrt(4.0 / (filtered + 4.0)));
#endif
    float low = 0.023 + 0.009 * sin(2.7 * p.x) * cos(4.3 * p.y);
    Surface surface = plainSurface(low * float3(0.77, 0.86, 1.0), rough,
                                   normalize(hit.normal + float3(mean_slope, 0.0)));
    surface.mirror = 0.20;
    return surface;
}
