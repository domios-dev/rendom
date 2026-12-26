// Fog between the start of each ray and its hit: takes light from the path and adds its own.
#include "slots.slang"
#include "fog.slang"
#include "kept.slang"
#if FILM_AIR
#include "film_air.slang"
#endif
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;
StructuredBuffer<uint> free;
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float3> bounced;
StructuredBuffer<float4> dull;
RWStructuredBuffer<float> shone_light;   // all that key, rim and moon make shine there, as brightness
RWStructuredBuffer<float4> hidden_light; // what of the fog's light before the first thing is missing; w: its distance
RWStructuredBuffer<float4> veil;        // the fog before the first thing: its light, and the share it lets through

// Patches are looked for in so many places on the way; in a mirror fewer are enough, and what comes from a matte face
// is mixed from all sides, so there the even fog is enough. All samples together see many more places.
static const uint STEPS = 6, STEPS_MIRROR = 4, STEPS_LIT = 16;    // lit: banks before a light show every step
static const float HALO_SIZES = 4.0;       // beyond so many sizes the glow is under a millionth

// Light of the far lamps and of the sky that fog at p sends along `way`, for each unit of what it takes. `body`: the
// share of layer and bands in it; haze shows only its own colour, or the whole night would turn grey under a lamp.
float3 fog_shows(LookStage s, float3 p, float3 way, float body)
{
    float3 c = s.fog.colour + (sky_glow(s.sky, way) + moon_glow(s.moon, way)) * s.fog.glow;
    c += far_light(s.key, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.key))));
    c += far_light(s.rim, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.rim))));
    return c;
}

// Of that, what comes from key, rim and moon, and is missing behind things.
float3 fog_shines(LookStage s, float3 p, float3 way, float body)
{
    return moon_glow(s.moon, way) * s.fog.glow + fog_far(s.fog, s.key, p, way, body) + fog_far(s.fog, s.rim, p, way, body);
}

// The glow around a lamp for its power, as if the fog there had the density `halo`. A chosen value: a lamp high above the layer
// keeps its glow.
float halo(Brief l, Fog f, float3 from, float3 way, float limit, bool one_side)
{
    float near = 0.0, far = limit;
    float3 to = l.place - from;
    float t = dot(to, way);
    // most of many lamps are too far beside the ray to show
    float d2 = max(dot(to, to) - t * t, 0.0) + 0.3 * l.radius * l.radius;
    if (d2 > HALO_SIZES * HALO_SIZES * f.halo_size * f.halo_size) return 0.0;
    if (any(l.normal != 0.0))
    {
        // only on the side of the pane the eye is on
        float h = -dot(l.normal, to), v = dot(l.normal, way);
        if (one_side) { if (h < 0.0) { if (v <= 0.0) return 0.0; near = -h / v; h = 0.0; v = 1.0; } }
        else if (h < 0.0) { h = -h; v = -v; }
        if (h + v * near <= 0.0) return 0.0;
        if (v < 0.0) far = min(far, -h / v);
    }
    if (near >= far) return 0.0;
    float d = sqrt(d2);
    float sum = (atan((far - t) / d) - atan((near - t) / d)) / d;
    float reach = d / f.halo_size;
    return sum * f.halo / (4.0 * PI) * exp(-reach * reach);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    if (slot_empty(id.xy)) return;
    uint2 pixel = pixel_of(id.xy);
    uint at = index_of(id.xy);
    bool known = frame.bounce == 0 && frame.memory == MEMORY_READ && is_kept(remembered(at));
    if (rays[at].farthest <= 0.0 && !known) return;
    Ray ray = rays[at];
    LookStage s = stage[0];
    Fog f = s.fog;
    Path path = paths[at];
    // to the first thing; below 0: there is none
    float thing;
    bool shafts = SHAFTS != 0 && frame.place_shaft != NONE, beam_free = false, sees_light = true;
    if (known)
    {
        float far = asfloat(memory[at].far);
        beam_free = far > 0.0;
        sees_light = shaft_free(memory[at]);
        thing = abs(far) >= SKY ? -1.0 : abs(far);
    }
    else
    {
        thing = hits[at].distance;
        if (frame.place_beam != NONE) beam_free = free[at * frame.places + frame.place_beam] != 0;
        if (shafts) sees_light = free[at * frame.places + frame.place_shaft] != 0;
    }
    float limit = thing >= 0.0 ? min(thing, f.far) : f.far;
    running = frame.bounce > 0 && runs(path.soft);

    // the even part is exact; the patches need steps, and those lie where patches can be
    float low = 0.0, high = limit, top = fog_top(f);
    if (ray.way.z > 1e-6) high = min(high, (top - ray.from.z) / ray.way.z);
    else if (ray.way.z < -1e-6) low = max(low, (top - ray.from.z) / ray.way.z);
    else if (ray.from.z > top) high = 0.0;
#if FILM_AIR
    low = 0.0; high = limit;
#endif
    BeamPoint beam = { 0.0, 0.0 };
    uint which = NONE;
    float weight = 0.0;
    if (frame.place_beam != NONE)
    {
        which = spot_of(spots, even_here(pixel, PAIR_FATE).y, weight);
        if (which != NONE) beam = beam_point(spots[which], ray.from, ray.way, thing >= 0.0 ? thing : f.far, even_here(pixel, PAIR_BEAM).x);
    }
    float3 hidden = float3(0.0);
    if (!sees_light && has_shaft(path.soft))
        hidden = shaft_of(s, ray.from, ray.way, limit, even_here(pixel, PAIR_BEAM).y, even_here(pixel, PAIR_END).y, even_here(pixel, PAIR_KEY)).takes;
    // the choice of the beam's point belongs to its shadow, which is kept; from here on the fog drifts
    running = running || frame.bounce == 0;
    float jitter = even_here(pixel, PAIR_CHOICE).y;
    float3 sum = float3(0.0), shone = float3(0.0);
    float taken = 0.0, before = 0.0, even_before = 0.0, beam_left = 1.0;
    uint steps = frame.bounce != 0 ? STEPS_MIRROR : shafts ? STEPS_LIT : STEPS;
    bool stepped = high > low && (FILM_AIR || path.soft < 0.3);
    uint cells = stepped ? steps + 2 : 1;
    for (uint i = 0; i < cells; i++)
    {
        // the first cell lies before the patches, the last one behind them
        float end = limit;
        if (stepped && i <= steps) { float x = float(i) / float(steps); end = low + (high - low) * x * sqrt(x); }
        if (end <= before) continue;
        float even = fog_even(f, ray.from.z, ray.way.z, end), depth = even - even_before, wide = end - before;
        float3 p = ray.from + ray.way * (before + jitter * wide);
        if (stepped && i >= 1 && i <= steps)
        {
            depth = max(0.05 * depth, depth + fog_uneven(f, p, time_here()) * wide);
#if FILM_AIR
            Air own = film_air(p, moment_here());
            float more = max(own.density, 0.0) * wide;
            sum += exp(-taken - 0.5 * more) * wide * own.glow;
            depth += more;
#endif
        }
        float body = saturate(1.0 - f.haze * wide / max(depth, 1e-9));
        float3 shows = fog_shows(s, p, ray.way, body);
        if (shafts) shone += fog_shines(s, p, ray.way, body) * (exp(-taken) * (1.0 - exp(-depth)));
        if (beam.chance > 0.0 && beam.t >= before && beam.t < end) beam_left = exp(-taken - depth * (beam.t - before) / wide);
        sum += shows * (exp(-taken) * (1.0 - exp(-depth)));
        taken += depth;
        before = end;
        even_before = even;
    }
    // things stand in the light of the fog: dark shafts
    // never more than really shone: patches and bands have gaps
    hidden = min(hidden * (1.0 - exp(-taken)), shone * min(f.shafts, 1.0));
    if (shafts && frame.bounce == 0)
    {
        hidden_light[at] = float4(hidden, limit);
        shone_light[at] = brightness(shone);
    }
    else if (!sees_light) sum = max(sum - hidden, 0.0);
    if (beam.chance > 0.0 && beam_free)
    {
        Spot spot = spots[which];
        float3 p = ray.from + ray.way * beam.t;
        sum += spot_light(spot, p) * (0.25 * spot.beam * weight * beam_left / beam.chance
            * fog_density(f, p, time_here()) * fog_phase(f, dot(ray.way, normalize(spot.place - p))));
    }
    if (f.halo > 0.0)
        for (uint c = 0; c < frame.clusters; c++)
        {
            Cluster k = clusters[c];
            if (k.bright <= 0.0) continue;
            float3 to = k.middle - ray.from;
            float t = dot(to, ray.way), wide = k.reach + HALO_SIZES * f.halo_size;
            if (dot(to, to) - t * t > wide * wide) continue;
            for (uint i = k.first; i < k.first + k.count; i++)
            {
                float glow = halo(briefs[i], f, ray.from, ray.way, limit, SCREENS != 0 && lamps[i].thick < 0.0);
                if (glow > 0.0) sum += lamps[i].power * glow;
            }
        }

    float left = exp(-taken);
    if (frame.bounce == 0 && frame.splits != 0)
    {
        // the pass `join` lays it before the light of the path
        veil[at] = float4(sum, left);
        return;
    }
    light[at] += path.carry * sum;
    if (frame.softens != 0) bounced[at] += path.carry * sum * dull[at].w;
    path.carry *= left;
    path.shine *= left;
    paths[at] = path;
}
