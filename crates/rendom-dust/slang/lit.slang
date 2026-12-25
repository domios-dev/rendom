// The light of each grain, once for each frame: by the lamps, the fog and the sky of the scene, with one shadow ray.
#include "look.slang"
#include "fog.slang"
#include "grain.slang"
struct Lit { Values values; float water; uint has_water; };
ConstantBuffer<Lit> lit;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;
StructuredBuffer<PointRest> rest;
StructuredBuffer<PointNow> now;
RWStructuredBuffer<Ray> asked;
RWStructuredBuffer<Grain> grains;

// The random numbers of a grain belong to it, not to the frame: it asks the same lamp again and again, and stays calm.
static const uint DUST = RANDOM_LOOK + 1000, DUST_CHOICE = DUST, DUST_LAMP = DUST + 1;
static const uint STEPS = 4;                      // in uneven fog
static const float BALL = 0.25;                   // what a white matte ball throws to one side, against a face turned to the lamp

// How much more light goes on in this direction than evenly to all sides; `along`: 1 straight on.
float phase(float along)
{
    float g = lit.values.forward, d = 1.0 + g * g - 2.0 * g * along;
    return (1.0 - g * g) / (d * sqrt(d));
}

// The share of light that the fog lets through from `from` to `to`.
float through(Fog f, float3 from, float3 to)
{
    float3 way = to - from;
    float far = max(length(way), 1e-4);
    way /= far;
    far = min(far, f.far);
    float taken = fog_even(f, from.z, way.z, far);
    if ((f.patches > 0.0 && f.dense > 0.0) || f.bands > 0.0)
    {
        // patches lie below this height only
        float low = 0.0, high = far, top = fog_top(f);
        if (way.z > 1e-6) high = min(high, (top - from.z) / way.z);
        else if (way.z < -1e-6) low = max(low, (top - from.z) / way.z);
        else if (from.z > top) high = 0.0;
        float wide = (high - low) / float(STEPS);
        for (uint i = 0; i < STEPS && wide > 0.0; i++) taken += fog_uneven(f, from + way * (low + wide * (float(i) + 0.5)), frame.time) * wide;
    }
    return exp(-max(taken, 0.0));
}

// Brightness that a small lamp gives to a grain at p, seen along `view`.
float from_lamp(Brief l, float3 p, float3 view)
{
    float3 to = l.place - p;
    float d2 = max(dot(to, to), 1e-6), d = sqrt(d2);
    // a pane gives little to its side
    float there = any(l.normal != 0.0) ? abs(dot(l.normal, to)) / d : 1.0;
    return l.bright * there / (PI * d2 + l.radius * l.radius) * phase(dot(view, to) / d);
}
float from_cluster(Cluster c, float3 p, float3 view)
{
    if (c.bright <= 0.0) return 0.0;
    float sum = 0.0;
    for (uint i = c.first; i < c.first + c.count; i++) sum += from_lamp(briefs[i], p, view);
    return sum;
}

// The lamps in one list: key, rim, spots, clusters of small lamps.
uint kinds() { return 2 + frame.spots + (frame.lamps > 0 ? frame.clusters : 0); }
float gives(uint i, float3 p, float3 view)
{
    if (i < 2)
    {
        Far l = i == 0 ? stage[0].key : stage[0].rim;
        return l.strength > 0.0 ? brightness(far_light(l, p)) * phase(dot(view, way_of(l))) : 0.0;
    }
    if (i < 2 + frame.spots)
    {
        Spot s = spots[i - 2];
        return s.strength > 0.0 ? brightness(spot_light(s, p)) * phase(dot(view, normalize(s.place - p))) : 0.0;
    }
    return from_cluster(clusters[i - 2 - frame.spots], p, view);
}

[shader("compute")] [numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= lit.values.count) return;
    uint row = lit.values.first + id.x;
    PointNow n = now[row];
    if (n.radius <= 0.0) return;
    PointRest r = rest[row];
    Values v = lit.values;
    LookStage s = stage[0];
    float3 p = n.place, view = p - frame.eye;
    float far = max(length(view), 1e-4);
    view /= far;

    // the way to the eye by the water: up from the place where a level mirror shows the grain
    float3 other = view;
    float reaches_other = 0.0;
    if (lit.has_water != 0 && p.z > lit.water && frame.eye.z > lit.water)
    {
        float3 image = float3(p.xy, 2.0 * lit.water - p.z);
        float3 on = lerp(frame.eye, image, (frame.eye.z - lit.water) / (frame.eye.z - image.z));
        other = normalize(p - on);
        reaches_other = v.mirror * through(s.fog, on, p);
    }
    float reaches = through(s.fog, frame.eye, p) * smoothstep(0.25 * v.near, v.near, far);

    float all = 0.0;
    for (uint i = 0; i < kinds(); i++) all += gives(i, p, view);
    // colour of all lamps together, and the part of the small ones
    float3 mixed = float3(0.0);
    float small = 0.0;
    for (uint i = 0; i < kinds() && all > 0.0; i++)
    {
        float g = gives(i, p, view);
        if (g <= 0.0) continue;
        float3 light = i == 0 ? s.key.colour : i == 1 ? s.rim.colour : i < 2 + frame.spots ? spots[i - 2].colour : lamps[clusters[i - 2 - frame.spots].first].power;
        mixed += light * (g / max(brightness(light), 1e-12));
        if (i >= 2 + frame.spots) small += g;
    }
    mixed /= max(all, 1e-12);
    float3 colour = v.colour * r.colour, to = float3(0.0), hue = float3(0.0);
    float length_to = 0.0, turned = 1.0;
    if (all > 0.0)
    {
        // One lamp stands for all: chosen as often as it is bright here, and then as bright as all together. So a
        // grain keeps its brightness, and only the shadow of the chosen lamp decides whether it is lit.
        float wanted = randomUnit(randomOfElement(r.seed, DUST_CHOICE)) * all, own = 0.0;
        uint which = 0;
        for (uint i = 0; i < kinds(); i++)
        {
            float g = gives(i, p, view);
            if (g <= 0.0) continue;
            which = i;
            own = g;
            if (wanted < g) break;
            wanted -= g;
        }
        float2 u = float2(randomUnit(randomOfElement(r.seed, DUST_LAMP)), randomUnit(randomOfElement(r.seed, DUST_LAMP + 1)));
        float3 light;
        if (which < 2)
        {
            Far l = which == 0 ? s.key : s.rim;
            light = far_light(l, p);
            to = far_way(l, u);
            length_to = FARTHEST;
        }
        else if (which < 2 + frame.spots)
        {
            Spot l = spots[which - 2];
            light = spot_light(l, p);
            float3 a, b;
            frame_of(spot_axis(l), a, b);
            float2 d = l.size * on_disc(u);
            to = l.place + a * d.x + b * d.y - p;
            length_to = length(to);
            to /= max(length_to, 1e-6);
        }
        else
        {
            Cluster c = clusters[which - 2 - frame.spots];
            uint lamp = c.first;
            wanted = min(wanted, own);
            for (uint i = c.first; i < c.first + c.count; i++)
            {
                float g = from_lamp(briefs[i], p, view);
                if (g <= 0.0) continue;
                lamp = i;
                if (wanted < g) break;
                wanted -= g;
            }
            Lamp l = lamps[lamp];
            light = l.power;
            if (any(l.across != 0.0))
            {
                float3 face = normalize(cross(l.across, l.along));
                float side = dot(face, p - l.place) < 0.0 ? -1.0 : 1.0;
                to = l.place + face * (side * (l.thick + 0.003)) + l.across * (2.0 * u.x - 1.0) + l.along * (2.0 * u.y - 1.0) - p;
            }
            else
            {
                float3 a, b;
                frame_of(normalize(l.place - p), a, b);
                float2 d = l.radius * on_disc(u);
                to = l.place + a * d.x + b * d.y - p;
            }
            length_to = length(to);
            to /= max(length_to, 1e-6);
        }
        // A lamp that gives nearly all of the light gives its colour as well. The few grains that ask a weak far one would
        // stand out as single dots of its colour among the others; they take the colour of all.
        float part = (which < 2 + frame.spots ? own : small) / all;
        hue = lerp(mixed, light / max(brightness(light), 1e-12), smoothstep(0.05, 0.5, part));
        turned = phase(dot(other, to)) / max(phase(dot(view, to)), 1e-6);
    }
    // the eye sees steps of brightness as their root
    float bright = v.bright * v.bright;
    Grain g;
    g.own = colour * (s.sky.fill * ((1.0 - 0.5 * s.sky.fill_up) * bright) + v.glow * v.glow);
    g.lamp = colour * hue * (all * BALL * bright);
    g.seen = pack(float2(reaches, reaches));
    g.mirrored = pack(float2(reaches_other, reaches_other * min(turned, 1000.0)));
    grains[row] = g;
    Ray ask = { p, length_to, to, far };
    asked[row] = ask;
}
