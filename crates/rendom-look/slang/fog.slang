// The fog: how much light it takes, and which light comes out of it.
#ifndef RENDOM_FOG
#define RENDOM_FOG
#include "look.slang"
#if FOG_WIND
#include "fog_wind.slang"
#endif

float fog_top(Fog f)
{
    float top = f.floor + 7.0 * f.height;
#if FOG_WIND
    if (f.cold > 0.0 && fogWindMap.groundGrid.z > 0.0) top = max(top, fogWindMap.originTime.z + 7.0 * fogWindMap.stepGround.z + f.height);
#endif
    return max(top, f.bands > 0.0 ? f.band_high + 2.0 * f.band_thick : -1e9);
}

// Density of the dense layer without its patches.
float fog_layer(Fog f, float z) { return f.cold > 0.0 ? 0.0 : f.dense * exp(-max(z - f.floor, 0.0) / f.height); }

// The even part along a ray from its start to t, exactly: haze and the dense layer.
float fog_even(Fog f, float z, float dz, float t)
{
    if (f.cold > 0.0) return f.haze * t;
    float k = dz / f.height, e = exp(-clamp((z - f.floor) / f.height, 0.0, 60.0)), x = k * t;
    float sum = abs(x) < 1e-3 ? t * (1.0 - 0.5 * x) : (1.0 - exp(-clamp(x, -60.0, 60.0))) / k;
    return f.haze * t + f.dense * min(e * sum, t);
}

float fog_variation(float span) { return 1.0 - smoothstep(0.5, 2.0, span); }
// Means of the clamped patch noise and the shaped band noise.
static const float FILTERED_PATCH_MEAN = -0.20;
static const float FILTERED_BAND_MEAN = 0.135;

static const float COLD_FOG_BELOW = 0.06;
static const float COLD_FOG_TOP = 2.15;

float2 cold_fog_cell_span(Fog f, int2 cell)
{
    float2 surface = float2(f.floor);
#if FOG_WIND
    surface = fog_ground_cell_bounds(cell, f.floor);
#endif
    return surface + float2(-COLD_FOG_BELOW, COLD_FOG_TOP * f.height);
}

// Ground air has a body and a soft, illuminated top. Its folds are advected in
// the shared field. Immediately beyond a lip, part of the upstream bank hangs
// above the lower tread, while the bank thickens where the slope levels off.
float2 cold_fog(Fog f, float3 p, float time)
{
    float a = radians(f.drift_way);
    float2 explicitDrift = float2(cos(a), sin(a)) * (f.drift * time);
    float4 motion = float4(0.0);
    float base = f.floor, lip = f.floor, down = f.floor, banks = 1.0;
#if FOG_WIND
    motion = fog_wind_sample(p);
    if (fogWindMap.carrier.w > 0.0)
    {
        float2 support = fog_ground_surface(p.xy, f.floor);
        float above = p.z - support.x;
        if (support.y < 0.82 || above <= -COLD_FOG_BELOW || above > COLD_FOG_TOP * f.height)
            return float2(0.0, 1.0);
        float3 own = p - fogWindMap.carrier.xyz - motion.xyz;
        float fold = smooth_noise(own * float3(2.4, 3.1, 3.7) / max(f.patch_size, 0.32), 116).height;
        float depth = f.height * (1.0 + 0.44 * fold);
        float density = f.dense * smoothstep(0.82, 1.0, support.y)
            * smoothstep(-COLD_FOG_BELOW, 0.05, above)
            * (1.0 - smoothstep(depth * 0.35, depth * 1.28, above))
            * (0.72 + 0.48 * fold);
        return float2(density, lerp(0.63, 1.27, smoothstep(0.04, depth, above)));
    }
    base = fog_ground_height(p.xy, f.floor);
    float2 flow = length(fogWindMap.travelHeight.xy) > 0.001 ? normalize(fogWindMap.travelHeight.xy) : float2(cos(a), sin(a));
    lip = fog_ground_height(p.xy - flow * 0.23, f.floor);
    down = fog_ground_height(p.xy + flow * 0.28, f.floor);
    if (fogWindMap.groundGrid.z > 0.0)
    {
        float2 local = (p.xy - fogWindMap.groundGrid.xy) / fogWindMap.groundGrid.zw;
        float2 edge = min(local, 95.0 - local) * fogWindMap.groundGrid.zw;
        banks = min(edge.x, edge.y);
    }
#endif
    float above = p.z - base;
    if (above <= -COLD_FOG_BELOW || above > COLD_FOG_TOP * f.height) return float2(0.0, 1.0);
    float3 q = p - motion.xyz - float3(explicitDrift, 0.0);
    float2 uv = q.xy / f.patch_size;
    float big = smooth_noise(float3(uv, 1.6), 116).height;
    float edge = smooth_noise(float3(uv * 2.35, (q.z - base) / f.height * 0.51), 204).height;
    float fold = clamp(1.55 * big + 0.38 * edge, -0.86, 0.85);
    float toe = min(max(lip - base, 0.0), 0.15);
    float fall = saturate((base - down) / max(f.height, 0.01));
    float torn = smoothstep(0.08, 0.57, motion.w);
    float roll = smoothstep(0.04, 0.46, -motion.w);
    float depth = f.height * (1.0 + f.patches * fold + 0.16 * fall
        + roll * (0.32 + 0.32 * edge) - 0.54 * torn) + 0.66 * toe;
    float thick = smoothstep(1.45, 1.90, f.dense);
    float settled = 1.0 - smoothstep(depth * lerp(0.40, 0.55, thick), depth * 1.08, above);
    float wisp = smoothstep(0.45, 0.73, big + 0.80 * edge)
        * smoothstep(depth * 0.68, depth * 0.94, above)
        * (1.0 - smoothstep(depth * 1.07, depth * 1.36, above));
    float heightMask = smoothstep(-COLD_FOG_BELOW, 0.02, above);
    float front = smoothstep(0.015, lerp(1.00, 0.74, thick), banks + 0.46 * fold);
    float onTreads = smoothstep(0.05, 0.39, base - f.floor);
    float density = f.dense * (settled + 0.074 * wisp) * heightMask * front * (1.0 - 0.99 * torn) *
        (0.74 + 0.56 * smoothstep(-0.52, 0.54, fold) + 0.73 * roll) *
        lerp(1.0, 0.62 + 0.22 * fall, onTreads);
    float surface = smoothstep(depth * 0.37, depth * 0.92, above);
    return float2(density, lerp(0.61, 1.34, surface));
}

// What the patches and the bands add to the even part at a place; may be below 0.
// cell is the world-space displacement covered by a single density sample.
float fog_uneven(Fog f, float3 p, float time, float3 cell, out float profileLight)
{
    float2 cold = f.cold > 0.0 ? cold_fog(f, p, time) : float2(0.0, 1.0);
    profileLight = cold.y;
    if (f.cold > 0.0 && f.bands <= 0.0) return cold.x;
#if FOG_WIND
    float3 q = p - fog_wind(p);
#else
    float a = radians(f.drift_way);
    float3 q = p - float3(cos(a), sin(a), 0.0) * (f.drift * time);
#endif
    float sum = cold.x;
    float layer = fog_layer(f, p.z);
    if (f.patches > 0.0 && layer > 1e-6)
    {
        // Seen from the side a patch is a low bank. Long cells see the mean.
        float span = length(float3(cell.xy, 3.0 * cell.z)) / f.patch_size;
        float patch = FILTERED_PATCH_MEAN;
        if (span < 2.0)
        {
            float3 u = float3(q.xy, q.z * 3.0) / f.patch_size;
            float n = smooth_noise(u, 901).height + 0.5 * smooth_noise(u * 2.1 + 5.0, 902).height;
            patch = clamp(3.2 * n - 0.25, -1.0, 1.5);
            if (span > 0.5) patch = lerp(FILTERED_PATCH_MEAN, patch, fog_variation(span));
        }
        sum += layer * f.patches * patch;
    }
    if (f.bands > 0.0)
    {
        float inside = smoothstep(f.band_low - f.band_thick, f.band_low, p.z) * (1.0 - smoothstep(f.band_high, f.band_high + f.band_thick, p.z));
        if (inside > 0.0)
        {
            float span = length(float3(cell.xy / f.band_size, 0.5 * cell.z / f.band_thick));
            float band = FILTERED_BAND_MEAN;
            if (span < 2.0)
            {
                float3 u = float3(q.xy / f.band_size, q.z / f.band_thick * 0.5);
                band = smoothstep(0.05, 0.45, smooth_noise(u, 911).height + 0.35 * smooth_noise(u * 2.3 + 3.0, 912).height);
                if (span > 0.5) band = lerp(FILTERED_BAND_MEAN, band, fog_variation(span));
            }
            sum += f.bands * inside * band;
        }
    }
    return sum;
}
float fog_uneven(Fog f, float3 p, float time, float3 cell)
{
    float profileLight;
    return fog_uneven(f, p, time, cell, profileLight);
}
float fog_uneven(Fog f, float3 p, float time) { return fog_uneven(f, p, time, float3(0.0)); }
float fog_density(Fog f, float3 p, float time) { return max(0.0, f.haze + fog_layer(f, p.z) + fog_uneven(f, p, time)); }

// How much more light goes this way than evenly to all sides; `along`: cosine between the light's way and ours.
float fog_phase(Fog f, float along)
{
    float g = f.forward, d = 1.0 + g * g - 2.0 * g * along;
    return (1.0 - g * g) / (d * sqrt(d));
}

// ---- one point in the beam of a spot, seen from the ray
struct BeamPoint { float t; float chance; };      // chance: how often a point is chosen, for each metre; 0: none

BeamPoint beam_point(Spot s, float3 from, float3 way, float limit, float u)
{
    BeamPoint none = { 0.0, 0.0 };
    // where the ray is inside the cone
    float3 axis = spot_axis(s), o = from - s.place;
    float c = cos(radians(0.5 * s.angle)), c2 = c * c;
    float dv = dot(way, axis), ov = dot(o, axis);
    float a = dv * dv - c2, b = dv * ov - c2 * dot(way, o), k = ov * ov - c2 * dot(o, o);
    float root = b * b - a * k;
    float near = 0.0, far = limit;
    if (root < 0.0) { if (a < 0.0) return none; }
    else if (abs(a) > 1e-7)
    {
        root = sqrt(root);
        float t0 = (-b - root) / a, t1 = (-b + root) / a;
        if (t0 > t1) { float x = t0; t0 = t1; t1 = x; }
        if (a < 0.0)
        {
            // between the two, if they lie on the lit side
            if (ov + dv * 0.5 * (t0 + t1) < 0.0) return none;
            near = max(near, t0); far = min(far, t1);
        }
        // the ray runs more along the axis than the cone opens: it leaves or enters once
        else if (dv > 0.0) near = max(near, t1);
        else far = min(far, t0);
    }
    if (near >= far) return none;
    // more points where the lamp is near, and that exactly cancels its falloff (Kulla and Fajardo 2012)
    float middle = -dot(o, way), h = max(length(o + way * middle), 0.05);
    float lo = atan((near - middle) / h), hi = atan((far - middle) / h);
    float x = h * tan(lerp(lo, hi, u));
    BeamPoint p = { clamp(middle + x, near, far), h / max((hi - lo) * (h * h + x * x), 1e-9) };
    return p;
}

// ---- one point of the fog on the ray, and one of the far lights that it may see
// The fog shines in the light of key, rim and moon as if nothing stood in the way. This finds what of it a thing takes
// away: at the point, if the light is hidden there, `takes` for each unit of fog along the ray.
struct Shaft { float t; float3 to_light; float3 takes; };      // t below 0: there is none

// The even fog and the mean of the bands, for choosing the point only. Both ask for the same point, before and after
// the shadow ray, so nothing in here may drift.
static const float BANDS_MEAN = 0.35;
float fog_choice(Fog f, float z, float dz, float t)
{
    float sum = fog_even(f, z, dz, t);
    if (f.bands > 0.0)
    {
        float a = 0.0, b = t;
        if (abs(dz) > 1e-6)
        {
            float x = (f.band_low - z) / dz, y = (f.band_high - z) / dz;
            a = clamp(min(x, y), 0.0, t);
            b = clamp(max(x, y), 0.0, t);
        }
        else if (z < f.band_low || z > f.band_high) b = 0.0;
        sum += BANDS_MEAN * f.bands * (b - a);
    }
    return sum;
}

// Light of the far lamps in the fog at p, for each unit of what it takes from the ray.
float3 fog_far(Fog f, Far l, float3 p, float3 way, float body)
{
    return far_light(l, p) * (0.25 * body * f.key * fog_phase(f, dot(way, way_of(l))));
}

Shaft shaft_of(LookStage s, float3 from, float3 way, float limit, float u, float pick, float2 wide)
{
    Shaft o = { -1.0, float3(0.0), float3(0.0) };
    Fog f = s.fog;
    float all = fog_choice(f, from.z, way.z, limit);
    if (all <= 1e-7) return o;
    // more points where the fog sends more light to the eye
    float wanted = -log(max(1.0 - u * (1.0 - exp(-all)), 1e-12)), low = 0.0, high = limit;
    for (int i = 0; i < 20; i++)
    {
        float middle = 0.5 * (low + high);
        if (fog_choice(f, from.z, way.z, middle) < wanted) low = middle; else high = middle;
    }
    float t = 0.5 * (low + high);
    float3 p = from + way * t;
    float banks = f.bands > 0.0 && p.z > f.band_low && p.z < f.band_high ? BANDS_MEAN * f.bands : 0.0;
    float thick = fog_layer(f, p.z) + banks, body = thick / max(thick + f.haze, 1e-9);
    bool rim_in_fog = !(s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5);
    float3 lights[3] = { fog_far(f, s.key, p, way, body), rim_in_fog ? fog_far(f, s.rim, p, way, body) : float3(0.0), moon_glow(s.moon, way) * f.glow };
    float b0 = brightness(lights[0]), b1 = brightness(lights[1]), b2 = brightness(lights[2]), sum = b0 + b1 + b2;
    if (sum <= 0.0) return o;
    pick *= sum;
    Far moon = s.key;
    moon.direction = s.moon.way;
    // a narrow key gives sharp shafts, also from a moon as wide as a house
    moon.size = s.key.strength > 0.0 ? min(s.moon.size, s.key.size) : s.moon.size;
    uint which = pick < b0 ? 0 : pick < b0 + b1 ? 1 : 2;
    Far l = moon;
    if (which == 0) l = s.key;
    if (which == 1) l = s.rim;
    o.t = t;
    o.to_light = far_way(l, wide);
    o.takes = lights[which] * (min(f.shafts, 1.0) * sum / max(brightness(lights[which]), 1e-12));
    return o;
}
// Light of the far lamps and of the sky that fog at p sends along `way`, for each unit of what it takes. `body`: the
// share of layer and bands in it; haze shows only its own colour, or the whole night would turn grey under a lamp.
float3 fog_shows(LookStage s, float3 p, float3 way, float body)
{
    float3 c = s.fog.colour + (sky_glow(s.sky, way) + moon_glow(s.moon, way)) * s.fog.glow;
    c += far_light(s.key, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.key))));
    if (!(s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5))
        c += far_light(s.rim, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.rim))));
    return c;
}

// Of that, what comes from key, rim and moon, and is missing behind things.
float3 fog_shines(LookStage s, float3 p, float3 way, float body)
{
    float3 rim = (s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5) ? float3(0.0) : fog_far(s.fog, s.rim, p, way, body);
    return moon_glow(s.moon, way) * s.fog.glow + fog_far(s.fog, s.key, p, way, body) + rim;
}

// Closed-form analytical homogeneous fog fallback for orphaned thin foreground silhouettes (zero loops, zero halo bleed).
void fog_even_fallback(LookStage s, Ray ray, float limit, bool shafts, out float3 sum, out float left, out float shone_b)
{
    Fog f = s.fog;
    float taken = fog_even(f, ray.from.z, ray.way.z, limit);
    float3 p = ray.from + ray.way * (0.5 * limit);
    float body = saturate(1.0 - f.haze * limit / max(taken, 1e-9));
    left = exp(-taken);
    float vis = 1.0 - left;
    sum = fog_shows(s, p, ray.way, body) * vis;
    shone_b = shafts ? brightness(fog_shines(s, p, ray.way, body) * vis) : 0.0;
}

// What comes from a matte face is mixed from all sides; there the shafts are not looked for.
bool has_shaft(float soft) { return SHAFTS != 0 && frame.place_shaft != NONE && (frame.bounce == 0 || abs(soft) < 0.3); }
#endif
