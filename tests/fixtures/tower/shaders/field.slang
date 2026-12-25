// Made once from core.csv, stones.csv and rock.csv.
// Distance field for the proof tower: rising dark masonry core + rugged cliff rock.
// Both SDFs are provably conservative (d <= true Euclidean distance everywhere).
import film;
#include "rendom/shading/noise.slang"

static const uint TOWER_CORE = 0x6c217c1cu;
static const uint ROCK = 0x3a1b4ab4u;

static const float2 TOWER_AXIS = float2(14.000000, 4.000000);
static const float CORE_Z_MIN = 0.000000;
static const float ROCK_Z_TOP = 0.000000;

struct FrustumSeg
{
    float z_bot;
    float z_top;
    float r_bot;
    float r_top;
};

struct CoreStep
{
    int tick;
    float z_clip;
};

static const int CORE_SEG_COUNT = 3;
static const FrustumSeg CORE_SEGS[CORE_SEG_COUNT] = {
    { 0.000000, 34.000000, 4.780000, 4.780000 },
    { 34.000000, 35.200000, 4.780000, 5.060000 },
    { 35.200000, 50.760000, 5.060000, 0.120000 },
};

static const int CORE_STEP_COUNT = 90;
static const CoreStep CORE_STEPS[CORE_STEP_COUNT] = {
    { 0, 0.0000 },
    { 47313, 0.6137 },
    { 48003, 1.2313 },
    { 48631, 1.8884 },
    { 49304, 2.5358 },
    { 49956, 3.1064 },
    { 50599, 3.7758 },
    { 51256, 4.4271 },
    { 51905, 5.0803 },
    { 79152, 5.6513 },
    { 79605, 6.2603 },
    { 80023, 6.8590 },
    { 80453, 7.5240 },
    { 80905, 8.1541 },
    { 81334, 8.8042 },
    { 81756, 9.4066 },
    { 82204, 9.9818 },
    { 82630, 10.5954 },
    { 83072, 11.1487 },
    { 83491, 11.7930 },
    { 83924, 12.4122 },
    { 109082, 13.0457 },
    { 109426, 13.6295 },
    { 109788, 14.2857 },
    { 110122, 14.9310 },
    { 110484, 15.5621 },
    { 110830, 16.1222 },
    { 111168, 16.7134 },
    { 111518, 17.2528 },
    { 111868, 17.8047 },
    { 112201, 18.4179 },
    { 112554, 19.0371 },
    { 112910, 19.6812 },
    { 113256, 20.2483 },
    { 113603, 20.8202 },
    { 113946, 21.4018 },
    { 137077, 21.9498 },
    { 137390, 22.4897 },
    { 137729, 23.0688 },
    { 138049, 23.6179 },
    { 138375, 24.2171 },
    { 138702, 24.7880 },
    { 139027, 25.4035 },
    { 139350, 26.0025 },
    { 139675, 26.5556 },
    { 139996, 27.1671 },
    { 140317, 27.7735 },
    { 140651, 28.3324 },
    { 140967, 28.8780 },
    { 141301, 29.4674 },
    { 141604, 29.9942 },
    { 141948, 30.5282 },
    { 163095, 31.0359 },
    { 163440, 31.6321 },
    { 163790, 32.2130 },
    { 164138, 32.7976 },
    { 164479, 33.3888 },
    { 164830, 33.9439 },
    { 165172, 34.5310 },
    { 165524, 35.1439 },
    { 165854, 35.6736 },
    { 166212, 36.1990 },
    { 166565, 36.7788 },
    { 166908, 37.3368 },
    { 167246, 37.9026 },
    { 167591, 38.4859 },
    { 167949, 39.0553 },
    { 186991, 39.6144 },
    { 187209, 40.1720 },
    { 187435, 40.7025 },
    { 187670, 41.2045 },
    { 187888, 41.7446 },
    { 188124, 42.2611 },
    { 188349, 42.7950 },
    { 188574, 43.3699 },
    { 188801, 43.8836 },
    { 189019, 44.3783 },
    { 189249, 44.8927 },
    { 189474, 45.4065 },
    { 189701, 45.9535 },
    { 189921, 46.4891 },
    { 190159, 47.0444 },
    { 190385, 47.5860 },
    { 190602, 48.1020 },
    { 190821, 48.6542 },
    { 191048, 49.1531 },
    { 191130, 49.6300 },
    { 191391, 50.0700 },
    { 191685, 50.4900 },
    { 192000, 50.7600 },
};

static const int ROCK_SEG_COUNT = 8;
static const FrustumSeg ROCK_SEGS[ROCK_SEG_COUNT] = {
    { -0.800000, 0.000000, 7.650000, 7.400000 },
    { -3.000000, -0.800000, 8.150000, 7.650000 },
    { -6.500000, -3.000000, 8.950000, 8.150000 },
    { -10.000000, -6.500000, 9.850000, 8.950000 },
    { -12.200000, -10.000000, 10.550000, 9.850000 },
    { -13.000000, -12.200000, 11.000000, 10.550000 },
    { -16.000000, -13.000000, 12.600000, 11.000000 },
    { -22.000000, -16.000000, 16.000000, 12.600000 },
};

// Exact 2D distance from point p to segment a..b.
float sd_seg2(float2 p, float2 a, float2 b)
{
    float2 pa = p - a;
    float2 ba = b - a;
    float t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    return length(pa - ba * t);
}

// Rising core top Z at tick: piecewise constant, never exceeds built wall.
float core_top_at(int tick)
{
    float z_clip = CORE_STEPS[0].z_clip;
    for (int i = 0; i < CORE_STEP_COUNT; ++i)
    {
        if (CORE_STEPS[i].tick <= tick)
            z_clip = CORE_STEPS[i].z_clip;
        else
            break;
    }
    return z_clip;
}

// Exact signed distance to the rising multi-segment core profile (no internal seams).
float sd_core(float3 p, int tick)
{
    float z_clip = core_top_at(tick);
    if (z_clip <= CORE_Z_MIN + 0.01)
        return 1e6;
    float rho = length(p.xy - TOWER_AXIS);
    float2 q = float2(rho, p.z);
    float d = 1e6;
    float z_low = CORE_SEGS[0].z_bot;
    float r_low = CORE_SEGS[0].r_bot;
    float z_high = z_low;
    float r_high = r_low;
    bool inside = false;
    for (int i = 0; i < CORE_SEG_COUNT; ++i)
    {
        FrustumSeg s = CORE_SEGS[i];
        if (s.z_bot >= z_clip)
            continue;
        float z1 = min(s.z_top, z_clip);
        float u1 = (z1 - s.z_bot) / max(s.z_top - s.z_bot, 1e-6);
        float r1 = s.r_bot + (s.r_top - s.r_bot) * u1;
        d = min(d, sd_seg2(q, float2(s.r_bot, s.z_bot), float2(r1, z1)));
        if (p.z >= s.z_bot && p.z <= z1)
        {
            float u = (p.z - s.z_bot) / max(z1 - s.z_bot, 1e-6);
            float r_here = s.r_bot + (r1 - s.r_bot) * u;
            if (rho <= r_here)
                inside = true;
        }
        z_high = z1;
        r_high = r1;
    }
    d = min(d, length(float2(max(rho - r_low, 0.0), p.z - z_low)));
    d = min(d, length(float2(max(rho - r_high, 0.0), p.z - z_high)));
    return inside ? -d : d;
}

// Cliff rock from rock.csv, broken into upright faces. Never more than the true distance.
float sd_rock(float3 p)
{
    float3 q = float3(p.xy - TOWER_AXIS, p.z - ROCK_Z_TOP);
    float wide = ROCK_SEGS[ROCK_SEG_COUNT - 1].r_bot;
    for (int i = 0; i < ROCK_SEG_COUNT; ++i)
    {
        FrustumSeg s = ROCK_SEGS[i];
        if (p.z > s.z_bot) { wide = lerp(s.r_bot, s.r_top, saturate((p.z - s.z_bot) / (s.z_top - s.z_bot))); break; }
    }
    float side = length(q.xy) - wide;
    float far = max(side, q.z);
    // the faces reach 0.9 m at most; farther away nobody asks for them
    if (far > 1.5) return 0.8 * (far - 0.9);
    float split;
    float3 upright = q * float3(1.0, 1.0, 0.42);
    float big = facets(upright, 2.6, 26.0, 0.35, 0.0, 41, split).height;
    float small = facets(upright + 3.1, 0.95, 26.0, 0.3, 0.0, 43, split).height;
    // the top stays level
    float below = smoothstep(0.0, -0.9, q.z);
    return 0.62 * max(side + 0.35 + below * (0.62 * big + 0.24 * small), q.z + 0.05 * (1.0 + small));
}

FieldPoint film_distance(float3 place, FilmMoment moment)
{
    float d_core = sd_core(place, moment.tick);
    float d_rock = sd_rock(place);
    if (d_core < d_rock)
    {
        return { d_core, TOWER_CORE, place - float3(TOWER_AXIS.x, TOWER_AXIS.y, CORE_Z_MIN) };
    }
    return { d_rock, ROCK, place - float3(TOWER_AXIS.x, TOWER_AXIS.y, ROCK_Z_TOP) };
}
