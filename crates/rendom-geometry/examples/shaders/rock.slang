// A rock with a noisy surface, five octaves, like that of the probes (probes/shaders/scene.inc).
import film;
import random;

// The two primes are those of the spatial hash of Teschner and others, 2003.
float corner(int3 p)
{
    return randomUnit(randomOfElement(uint(p.x) * 73856093u ^ uint(p.y) * 19349663u, uint(p.z)));
}

float noise(float3 p)
{
    int3 i = int3(floor(p));
    float3 f = p - floor(p);
    f = f * f * (3.0 - 2.0 * f);
    float4 low = float4(corner(i), corner(i + int3(1, 0, 0)), corner(i + int3(0, 1, 0)), corner(i + int3(1, 1, 0)));
    float4 high = float4(corner(i + int3(0, 0, 1)), corner(i + int3(1, 0, 1)), corner(i + int3(0, 1, 1)), corner(i + int3(1, 1, 1)));
    float4 a = lerp(low, high, f.z);
    float2 b = lerp(a.xy, a.zw, f.y);
    return lerp(b.x, b.y, f.x);
}

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 half_size = float3(12.0, 9.5, 4.0), own = place + float3(0, 0, 1.2);
    float k = length(own / half_size), slope = length(own / (half_size * half_size));
    float d = k * (k - 1.0) / max(slope, 1e-4);
    if (d < 2.6)
    {
        float sum = 0.0, size = 1.0;
        float3 x = place * 0.42;
        for (int octave = 0; octave < 5; octave++)
        {
            sum += size * (1.0 - abs(2.0 * noise(x) - 1.0));
            size *= 0.5;
            x = x * 2.03 + float3(17.1, 3.7, 9.2);
        }
        d = (d - (sum - 0.75)) * 0.55;
    }
    else d -= 1.9;
    return { d, 77, place };
}
