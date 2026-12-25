// Rock and core of tests/fixtures/tower (rock.csv, core.csv), simplified: only to measure and to look.
import film;

static const float2 ROCK[9] = { float2(0.00, 7.40), float2(-0.80, 7.65), float2(-3.00, 8.15), float2(-6.50, 8.95), float2(-10.00, 9.85), float2(-12.20, 10.55), float2(-13.00, 11.00), float2(-16.00, 12.60), float2(-22.00, 16.00) };

float cone(float3 p, float low, float high, float r0, float r1)
{
    float r = lerp(r0, r1, saturate((p.z - low) / (high - low))), slope = (r1 - r0) / (high - low);
    float side = (length(p.xy) - r) / sqrt(1.0 + slope * slope);
    return max(side, max(low - p.z, p.z - high));
}

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float3 p = place - float3(14.0, 4.0, 0.0);
    float rock = 1e9;
    float wide = ROCK[8].y;
    for (uint i = 0; i < 8; i++) if (p.z > ROCK[i + 1].x) { wide = lerp(ROCK[i + 1].y, ROCK[i].y, saturate((p.z - ROCK[i + 1].x) / (ROCK[i].x - ROCK[i + 1].x))); break; }
    rock = max(length(p.xy) - wide, p.z);
    float a = atan2(p.y, p.x);
    rock = 0.6 * (rock + 0.3 + 0.25 * sin(7.0 * a + 1.3 * p.z) * sin(1.9 * p.z + 3.0 * a) + 0.05 * sin(5.0 * p.x) * sin(6.0 * p.y) * sin(7.0 * p.z));
    float rises = saturate((float(moment.tick) / 48000.0 - 0.977) / 3.023) * 50.76;
    float core = cone(p, -0.5, 34.0, 4.7, 4.7);
    core = min(core, cone(p, 34.0, 35.2, 4.7, 4.95));
    core = min(core, cone(p, 35.2, 50.6, 4.95, 0.1));
    core = max(core, p.z - rises);
    if (core < rock) return { core, 76, p };
    return { rock, 77, p };
}
