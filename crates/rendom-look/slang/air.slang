// Fog between the start of each ray and its hit: takes light from the path and adds its own.
// AIR_MODE 0: full resolution (exact mode and bounce > 0).
// AIR_MODE 1: half resolution (W/2 x H/2) anchor evaluation on bounce 0.
// AIR_MODE 2: full resolution depth-aware bilateral upsample with inline thin-silhouette fallback on bounce 0.
#ifndef AIR_MODE
#define AIR_MODE 0
#endif
#include "slots.slang"
#include "fog.slang"
#include "kept.slang"
#if FILM_AIR && AIR_MODE != 2
#include "film_air.slang"
#endif
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<LookStage> stage;
#if AIR_MODE != 2
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;
StructuredBuffer<uint> free;
#endif
#if AIR_MODE == 1
StructuredBuffer<Path> paths;
RWStructuredBuffer<float4> half_veil;
RWStructuredBuffer<float> half_depth;
#if SHAFTS
RWStructuredBuffer<float4> half_hidden;
RWStructuredBuffer<float> half_shone;
#endif
#else
#if AIR_MODE == 2
StructuredBuffer<float4> half_veil;
StructuredBuffer<float> half_depth;
#if SHAFTS
StructuredBuffer<float4> half_hidden;
StructuredBuffer<float> half_shone;
#endif
#endif
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float3> bounced;
StructuredBuffer<float4> dull;
RWStructuredBuffer<float> shone_light;   // all that key, rim and moon make shine there, as brightness
RWStructuredBuffer<float4> hidden_light; // what of the fog's light before the first thing is missing; w: its distance
RWStructuredBuffer<float4> veil;        // the fog before the first thing: its light, and the share it lets through
#endif

// Patches are looked for in so many places on the way; in a mirror fewer are enough, and what comes from a matte face
// is mixed from all sides, so there the even fog is enough. All samples together see many more places.
static const uint STEPS = 6, STEPS_MIRROR = 4, STEPS_LIT = 16;    // lit: banks before a light show every step
static const float HALO_SIZES = 4.0;       // beyond so many sizes the glow is under a millionth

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

#if AIR_MODE == 0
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
    if (f.cold > 0.0) steps = frame.bounce == 0 ? 36 : 20;
    bool stepped = high > low && (FILM_AIR || f.cold > 0.0 || path.soft < 0.3);
    uint cells = stepped ? steps + 2 : 1;
    for (uint i = 0; i < cells; i++)
    {
        // the first cell lies before the patches, the last one behind them
        float end = limit;
        if (stepped && i <= steps) { float x = float(i) / float(steps); end = low + (high - low) * x * sqrt(x); }
        if (end <= before) continue;
        float even = fog_even(f, ray.from.z, ray.way.z, end), depth = even - even_before, wide = end - before;
        float3 p = ray.from + ray.way * (before + jitter * wide);
        float profileLight = 1.0;
        if (stepped && i >= 1 && i <= steps)
        {
            depth = max(0.05 * depth, depth + fog_uneven(f, p, time_here(), float3(0.0), profileLight) * wide);
#if FILM_AIR
            Air own = film_air(p, moment_here());
            float more = max(own.density, 0.0) * wide;
            sum += exp(-taken - 0.5 * more) * wide * own.glow;
            depth += more;
#endif
        }
        float body = saturate(1.0 - f.haze * wide / max(depth, 1e-9));
        float3 shows = fog_shows(s, p, ray.way, body) * profileLight;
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
#elif AIR_MODE == 1
// Shared fog evaluation for bounce-0 half-res anchors (identical math to AIR_MODE == 0).
void eval_fog(
    LookStage s, Ray ray, Path path, uint2 pixel, float thing, float limit,
    bool shafts, bool beam_free, bool sees_light,
    out float3 sum, out float left, out float3 hidden, out float shone_b)
{
    Fog f = s.fog;
    running = false;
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
    if (frame.place_beam != NONE && beam_free)
    {
        which = spot_of(spots, even_here(pixel, PAIR_FATE).y, weight);
        if (which != NONE) beam = beam_point(spots[which], ray.from, ray.way, thing >= 0.0 ? thing : f.far, even_here(pixel, PAIR_BEAM).x);
    }
    hidden = float3(0.0);
    if (!sees_light && has_shaft(path.soft))
        hidden = shaft_of(s, ray.from, ray.way, limit, even_here(pixel, PAIR_BEAM).y, even_here(pixel, PAIR_END).y, even_here(pixel, PAIR_KEY)).takes;
    running = true;
    float jitter = even_here(pixel, PAIR_CHOICE).y;
    sum = float3(0.0);
    float3 shone = float3(0.0);
    float taken = 0.0, before = 0.0, even_before = 0.0, beam_left = 1.0;
    uint steps = shafts ? STEPS_LIT : STEPS;
    if (f.cold > 0.0) steps = frame.bounce == 0 ? 36 : 20;
    bool stepped = high > low && (FILM_AIR || f.cold > 0.0 || path.soft < 0.3);
    uint cells = stepped ? steps + 2 : 1;
    for (uint i = 0; i < cells; i++)
    {
        float end = limit;
        if (stepped && i <= steps) { float x = float(i) / float(steps); end = low + (high - low) * x * sqrt(x); }
        if (end <= before) continue;
        float even = fog_even(f, ray.from.z, ray.way.z, end), depth = even - even_before, wide = end - before;
        float3 p = ray.from + ray.way * (before + jitter * wide);
        float profileLight = 1.0;
        if (stepped && i >= 1 && i <= steps)
        {
            depth = max(0.05 * depth, depth + fog_uneven(f, p, time_here(), float3(0.0), profileLight) * wide);
#if FILM_AIR
            Air own = film_air(p, moment_here());
            float more = max(own.density, 0.0) * wide;
            sum += exp(-taken - 0.5 * more) * wide * own.glow;
            depth += more;
#endif
        }
        float body = saturate(1.0 - f.haze * wide / max(depth, 1e-9));
        float3 shows = fog_shows(s, p, ray.way, body) * profileLight;
        if (shafts) shone += fog_shines(s, p, ray.way, body) * (exp(-taken) * (1.0 - exp(-depth)));
        if (beam.chance > 0.0 && beam.t >= before && beam.t < end) beam_left = exp(-taken - depth * (beam.t - before) / wide);
        sum += shows * (exp(-taken) * (1.0 - exp(-depth)));
        taken += depth;
        before = end;
        even_before = even;
    }
    hidden = min(hidden * (1.0 - exp(-taken)), shone * min(f.shafts, 1.0));
    shone_b = brightness(shone);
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
    left = exp(-taken);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 hs = air_half_size();
    if (any(id.xy >= hs)) return;
    uint h_at = id.y * hs.x + id.x;
    uint2 base = min(id.xy * 2u, frame.size - 1u);
    if (slot_empty(base))
    {
        half_veil[h_at] = float4(0.0, 0.0, 0.0, 1.0);
        half_depth[h_at] = -1.0;
#if SHAFTS
        half_hidden[h_at] = float4(0.0);
        half_shone[h_at] = 0.0;
#endif
        return;
    }
    uint2 base_px = pixel_of(base);
    uint sample_idx = frame.tile_x != 0 ? planned_sample : frame.sample;
    uint2 anchor = air_anchor_slot(id.xy, sample_idx);
    uint2 pixel = pixel_of(anchor);
    uint at = index_of(anchor);
    bool known = frame.memory == MEMORY_READ && is_kept(remembered(at));
    if (rays[at].farthest <= 0.0 && !known)
    {
        half_veil[h_at] = float4(0.0, 0.0, 0.0, 1.0);
        half_depth[h_at] = -1.0;
#if SHAFTS
        half_hidden[h_at] = float4(0.0);
        half_shone[h_at] = 0.0;
#endif
        return;
    }
    Ray ray = rays[at];
    LookStage s = stage[0];
    Path path = paths[at];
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
    float limit = thing >= 0.0 ? min(thing, s.fog.far) : s.fog.far;
    float3 sum, hidden;
    float left, shone_b;
    eval_fog(s, ray, path, pixel, thing, limit, shafts, beam_free, sees_light, sum, left, hidden, shone_b);
    half_veil[h_at] = float4(sum, left);
    half_depth[h_at] = limit;
#if SHAFTS
    half_hidden[h_at] = float4(hidden, limit);
    half_shone[h_at] = shone_b;
#endif
}
#else
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    if (slot_empty(id.xy)) return;
    uint at = index_of(id.xy);
    bool known = frame.memory == MEMORY_READ && is_kept(remembered(at));
    if (rays[at].farthest <= 0.0 && !known) return;
    LookStage s = stage[0];
    Fog f = s.fog;
    float thing;
    if (known)
    {
        float far = asfloat(memory[at].far);
        thing = abs(far) >= SKY ? -1.0 : abs(far);
    }
    else
    {
        thing = hits[at].distance;
    }
    float limit = thing >= 0.0 ? min(thing, f.far) : f.far;
    bool shafts = SHAFTS != 0 && frame.place_shaft != NONE;

    uint2 hs = air_half_size();
    float2 hf = (float2(id.xy) + 0.5) * 0.5 - 0.5;
    int2 h0 = int2(floor(hf));
    float2 frac = saturate(hf - float2(h0));
    int2 lo = int2(0), hi = int2(hs) - 1;
    if (frame.tile_x != 0)
    {
        int2 tile_half = int2(frame.tile_x, frame.tile_y) / 2;
        int2 t = int2(id.xy / uint2(frame.tile_x, frame.tile_y));
        lo = t * tile_half;
        hi = min(lo + tile_half - 1, int2(hs) - 1);
    }

    float4 veil_acc = float4(0.0);
    float3 hidden_acc = float3(0.0);
    float shone_acc = 0.0, w_sum = 0.0, best_wd = 0.0;
    float log_me = log(max(limit, 0.05));
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            int2 hc = clamp(h0 + int2(dx, dy), lo, hi);
            uint h_at = uint(hc.y) * hs.x + uint(hc.x);
            float depth_k = half_depth[h_at];
            if (depth_k < 0.0) continue;
            float log_d = abs(log(max(depth_k, 0.05)) - log_me);
            float wd = exp(-log_d * log_d * 8.0);
            best_wd = max(best_wd, wd);
            float ws = lerp(0.05, 1.0, (dx == 0 ? 1.0 - frac.x : frac.x) * (dy == 0 ? 1.0 - frac.y : frac.y));
            float w = ws * wd;
            veil_acc += half_veil[h_at] * w;
#if SHAFTS
            if (shafts)
            {
                hidden_acc += half_hidden[h_at].rgb * w;
                shone_acc += half_shone[h_at] * w;
            }
#endif
            w_sum += w;
        }

    // Only at genuine silhouette depth jumps (best_wd < 0.15): check 4 cardinal half-res neighbours
    // so background pixels beside thin poles still pick up background fog/shafts.
    if (best_wd < 0.15)
    {
        int2 center = clamp(int2(id.xy / 2u), lo, hi);
        int2 ring[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (uint r = 0; r < 4; r++)
        {
            int2 hc = clamp(center + ring[r], lo, hi);
            uint h_at = uint(hc.y) * hs.x + uint(hc.x);
            float depth_k = half_depth[h_at];
            if (depth_k < 0.0) continue;
            float log_d = abs(log(max(depth_k, 0.05)) - log_me);
            float wd = exp(-log_d * log_d * 8.0);
            if (wd >= 0.15)
            {
                best_wd = max(best_wd, wd);
                veil_acc += half_veil[h_at] * (0.25 * wd);
#if SHAFTS
                if (shafts)
                {
                    hidden_acc += half_hidden[h_at].rgb * (0.25 * wd);
                    shone_acc += half_shone[h_at] * (0.25 * wd);
                }
#endif
                w_sum += 0.25 * wd;
            }
        }
    }

    float3 sum, hidden = float3(0.0);
    float left, shone_b = 0.0;
    if (best_wd >= 0.15 && w_sum >= 1e-4)
    {
        float inv = 1.0 / w_sum;
        sum = veil_acc.rgb * inv;
        left = saturate(veil_acc.w * inv);
        hidden = hidden_acc * inv;
        shone_b = shone_acc * inv;
    }
    else
    {
        fog_even_fallback(s, rays[at], limit, shafts, sum, left, shone_b);
    }

    if (shafts)
    {
        hidden_light[at] = float4(hidden, limit);
        shone_light[at] = shone_b;
    }
    if (frame.splits != 0)
    {
        veil[at] = float4(sum, left);
        return;
    }
    Path path = paths[at];
    light[at] += path.carry * sum;
    if (frame.softens != 0) bounced[at] += path.carry * sum * dull[at].w;
    path.carry *= left;
    path.shine *= left;
    paths[at] = path;
}
#endif
