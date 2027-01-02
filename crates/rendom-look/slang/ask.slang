// Writes the list of shadow rays: for each pixel one place for each kind of light that is on.
#include "slots.slang"
#include "fog.slang"
#include "kept.slang"
#include "bake.slang"
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;
StructuredBuffer<Path> paths;
RWStructuredBuffer<Ray> asked;
RWStructuredBuffer<Pick> picks;

static const uint PARTS = 32;      // sums kept on the way through the clusters

// How much a lamp may give here, roughly; never 0 where it gives something.
float guess(Brief l, float3 p, float3 n, float3 refl, bool calm_pick)
{
    float3 to = l.place - p;
    float d2 = dot(to, to), d = sqrt(d2), inv_d = 1.0 / max(d, 1e-4), open = l.radius * inv_d;
    float here = dot(n, to) * inv_d + open;
    if (here <= 0.0) return 0.0;
    if (calm_pick)
    {
        float spec = saturate(dot(refl, to * inv_d) + open);
        spec *= spec; spec *= spec;
        here = max(here, 0.15 * min(open, 1.0)) + 0.35 * spec;
    }
    float there = 1.0;
    if (any(l.normal != 0.0)) there = min(1.0, abs(dot(l.normal, to)) * inv_d + 0.25 * open + 0.02);
    return l.bright * min(here, 1.0) * there / (d2 + 0.25 * l.radius * l.radius);
}

// The same for a cluster. Near by its lamps are asked one by one; far away it is one lamp in its middle.
float guess(Cluster c, float3 p, float3 n, float3 refl, bool calm_pick)
{
    if (c.bright <= 0.0) return 0.0;
    float3 to = c.middle - p;
    float up = dot(n, to) + c.reach, d2 = dot(to, to);
    if (up <= 0.0) return 0.0;
    if (d2 > 16.0 * c.reach * c.reach)
    {
        float d = sqrt(d2), inv_d = 1.0 / d, open = c.reach * inv_d, w = up * inv_d;
        if (calm_pick)
        {
            float spec = saturate(dot(refl, to * inv_d) + open);
            spec *= spec; spec *= spec;
            w = max(w, 0.15 * min(open, 1.0)) + 0.35 * spec;
        }
        return c.bright * min(w, 1.0) / d2;
    }
    float sum = 0.0;
    for (uint i = c.first; i < c.first + c.count; i++) sum += guess(briefs[i], p, n, refl, calm_pick);
    return sum;
}

// A pane as seen from a point: a patch on the sphere of all directions. Directions spread evenly over this patch give
// no bright dots beside the pane, where places spread evenly over the pane would.
// Urena, Fajardo and King, "An Area-Preserving Parametrization for Spherical Rectangles" (2013); from the formulas.
struct Patch { float angle; float x0, x1, y0, y1, z0, b0, b1, k; float3 x, y, z; };

Patch patch_of(Lamp l, float3 middle, float3 from)
{
    Patch p;
    float wide = length(l.across), high = length(l.along);
    p.x = l.across / wide;
    p.y = l.along / high;
    p.z = cross(p.x, p.y);
    float3 d = middle - l.across - l.along - from;
    p.z0 = dot(d, p.z);
    if (p.z0 > 0.0) { p.z = -p.z; p.z0 = -p.z0; }
    p.x0 = dot(d, p.x); p.y0 = dot(d, p.y);
    p.x1 = p.x0 + 2.0 * wide; p.y1 = p.y0 + 2.0 * high;
    float3 v00 = float3(p.x0, p.y0, p.z0), v01 = float3(p.x0, p.y1, p.z0), v10 = float3(p.x1, p.y0, p.z0), v11 = float3(p.x1, p.y1, p.z0);
    float3 n0 = normalize(cross(v00, v10)), n1 = normalize(cross(v10, v11)), n2 = normalize(cross(v11, v01)), n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0)), g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0)), g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    p.b0 = n0.z;
    p.b1 = n2.z;
    p.k = TURN - g2 - g3;
    p.angle = g0 + g1 - p.k;
    return p;
}

float3 patch_point(Patch p, float2 u)
{
    float a = u.x * p.angle + p.k;
    float sa = sin(a);
    float f = (cos(a) * p.b0 - p.b1) / (abs(sa) > 1e-7 ? sa : (sa >= 0.0 ? 1e-7 : -1e-7));
    float c = clamp((f > 0.0 ? 1.0 : -1.0) / sqrt(f * f + p.b0 * p.b0), -1.0, 1.0);
    float x = clamp(-(c * p.z0) / max(sqrt(1.0 - c * c), 1e-7), p.x0, p.x1);
    float d = sqrt(x * x + p.z0 * p.z0);
    float h0 = p.y0 / sqrt(d * d + p.y0 * p.y0), h1 = p.y1 / sqrt(d * d + p.y1 * p.y1);
    float h = h0 + u.y * (h1 - h0), h2 = h * h;
    float y = h2 < 1.0 - 1e-6 ? h * d / sqrt(1.0 - h2) : p.y1;
    return p.x * x + p.y * y + p.z * p.z0;
}

#if FINAL_RULES_TWO
// A ball presents a cone of constant radiance. When it fits above the
// receiver's horizon, its orthogonal projection is an ellipse. Uniform
// samples in that ellipse have a cosine-weighted solid-angle density.
float3 sphere_way(Lamp lamp, float3 from, float3 normal, float2 u, out float inv_pdf, out float end)
{
    float3 to = lamp.place - from;
    float d2 = dot(to, to);
    float r2 = lamp.radius * lamp.radius;
    bool inside = d2 < r2;
    float3 axis = inside ? normal : to * rsqrt(max(d2, 1e-20));
    float sin2 = saturate(r2 / max(d2, 1e-20));
    float cone_cos = sqrt(1.0 - sin2);
    float facing = dot(axis, normal);
    float3 way;
    if (inside || facing > sqrt(sin2))
    {
        float3 across = axis - normal * facing;
        float3 a, b;
        frame_of(normal, a, b);
        float len2 = dot(across, across);
        if (len2 > 1e-10)
        {
            a = across * rsqrt(len2);
            b = cross(normal, a);
        }
        float2 point = sqrt(sin2) * on_disc(u);
        float3 projected = across * cone_cos + a * (facing * point.x) + b * point.y;
        float cosine = sqrt(max(0.0, 1.0 - dot(projected, projected)));
        way = projected + normal * cosine;
        inv_pdf = PI * facing * sin2 / max(cosine, 1e-6);
    }
    else
    {
        // A cone across the horizon still has a finite density at its rim.
        // This stable expression also handles tiny distant lamps.
        float spread = sin2 / (1.0 + cone_cos);
        float off_axis = u.x * spread;
        float3 a, b;
        frame_of(axis, a, b);
        float phi = TURN * u.y;
        way = axis * (1.0 - off_axis) + sqrt(off_axis * (2.0 - off_axis)) * (a * cos(phi) + b * sin(phi));
        inv_pdf = TURN * spread;
    }
    // Stop visibility at the first luminous surface along this direction.
    float along = dot(to, way);
    float3 across = cross(to, way);
    float reach = sqrt(max(0.0, r2 - dot(across, across)));
    end = max(along + (inside ? reach : -reach), 1e-3);
    return way;
}
#endif

void ask(uint3 id)
{
    uint at = index_of(id.xy), first = at * frame.places;
    // a length of 0 is enough to say that there is no ray
    for (uint i = 0; i < frame.places; i++) asked[first + i].farthest = 0.0;
    if (slot_empty(id.xy) || rays[at].farthest <= 0.0) return;
    picks[at] = { NONE, 0.0 };
    running = runs(paths[at].soft);
    uint2 pixel = pixel_of(id.xy);
    Ray ray = rays[at];
    ray.travelled = abs(ray.travelled);
    Hit h = hits[at];
    float path = ray.travelled + max(h.distance, 0.0);
    uint sample_idx = frame.tile_x != 0 ? planned_sample : frame.sample;
    bool ask_air = frame.half_air == 0 || frame.bounce != 0 || is_air_anchor(id.xy, sample_idx);

    if (ask_air && frame.place_beam != NONE)
    {
        float2 u = even_here(pixel, PAIR_BEAM);
        float weight;
        uint which = spot_of(spots, even_here(pixel, PAIR_FATE).y, weight);
        if (which != NONE)
        {
            Spot s = spots[which];
            BeamPoint b = beam_point(s, ray.from, ray.way, h.distance >= 0.0 ? h.distance : stage[0].fog.far, u.x);
            if (b.chance > 0.0)
            {
                float3 p = ray.from + ray.way * b.t, to = s.place - p;
                asked[first + frame.place_beam] = { p, max(length(to) - s.size, 1e-3), normalize(to), ray.travelled + b.t };
            }
        }
    }
    if (ask_air && has_shaft(paths[at].soft))
    {
        LookStage s = stage[0];
        float limit = h.distance >= 0.0 ? min(h.distance, s.fog.far) : s.fog.far;
        Shaft x = shaft_of(s, ray.from, ray.way, limit, even_here(pixel, PAIR_BEAM).y, even_here(pixel, PAIR_END).y, even_here(pixel, PAIR_KEY));
        if (x.t >= 0.0) asked[first + frame.place_shaft] = { ray.from + ray.way * x.t, FARTHEST, x.to_light, ray.travelled + x.t };
    }
    if (h.distance < 0.0 || ends_baked(h, paths[at].soft)) return;

    bool rim_probe = frame.bounce == 0 && stage[0].rim.screen_width > 0.0
        && stage[0].rim.strength > 0.0 && stage[0].rim.screen_light > 0.0;
    Far far_lights[2] = { stage[0].key, stage[0].rim };
    uint far_places[2] = { frame.place_key, frame.place_rim }, far_pairs[2] = { PAIR_KEY, PAIR_RIM };
    for (uint i = 0; i < 2; i++)
    {
        if (far_places[i] == NONE) continue;
        float3 way = far_way(far_lights[i], even_here(pixel, far_pairs[i]));
        bool screen_only = i == 1 && far_lights[i].screen_width > 0.0 && far_lights[i].screen_marked >= 0.5;
        bool facing = !screen_only && (dot(h.normal, way) > 0.0 || (rim_probe && i == 0 && dot(h.normal, way) > -0.85))
            && pool_of(far_lights[i], h.place) > 0.0;
        float3 origin = (rim_probe && i == 0 && dot(h.normal, way) <= 0.0)
            ? off_surface(h, ray.travelled, h.normal)
            : off_surface(h, ray.travelled, way);
        asked[first + far_places[i]] = { origin, facing ? FARTHEST : 0.0, way, path };
    }
    if (frame.place_spot != NONE)
    {
        float weight;
        uint which = spot_of(spots, even_here(pixel, PAIR_FATE).y, weight);
        if (which != NONE)
        {
            Spot s = spots[which];
            float3 a, b, axis = spot_axis(s);
            frame_of(axis, a, b);
            float2 d = s.size * on_disc(even_here(pixel, PAIR_SPOT));
            float3 from = off_surface(h, ray.travelled, h.normal), to = s.place + a * d.x + b * d.y - from;
            bool facing = (dot(h.normal, to) > 0.0 || (rim_probe && dot(h.normal, normalize(to)) > -0.85))
                && any(spot_light(s, h.place) > 0.0);
            asked[first + frame.place_spot] = { from, facing ? length(to) : 0.0, normalize(to), path };
        }
    }
    if (frame.place_lamp != NONE)
    {
        bool calm_pick = frame.softens != 0;
        float3 refl = reflect(ray.way, h.normal);
        // one lamp of all, chosen by what it may give here: first a cluster, then a lamp in it
        float sum = 0.0;
        // the sum before every part is kept, so the choice looks into one part only
        float before[PARTS];
        uint part = max((frame.clusters + PARTS - 1) / PARTS, 1);
        for (uint i = 0; i < frame.clusters; i++)
        {
            if (i % part == 0) before[i / part] = sum;
            sum += guess(clusters[i], h.place, h.normal, refl, calm_pick);
        }
        if (sum <= 0.0)
        {
            if (!rim_probe) return;
            // For silhouette tops where active lamps sit below the normal, pick by inverse-square reach.
            float gsum = 0.0;
            uint best_l = NONE;
            for (uint i = 0; i < frame.lamps; i++)
            {
                float3 to = briefs[i].place - h.place;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-8));
                if (dot(h.normal, to) / d <= -0.85) continue;
                gsum += briefs[i].bright / (d2 + 0.25 * briefs[i].radius * briefs[i].radius);
            }
            if (gsum <= 0.0) return;
            float pick_u = even_here(pixel, PAIR_CHOICE).x * gsum;
            float acc = 0.0, pick_g = 0.0;
            for (uint i = 0; i < frame.lamps; i++)
            {
                float3 to = briefs[i].place - h.place;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-8));
                if (dot(h.normal, to) / d <= -0.85) continue;
                float g = briefs[i].bright / (d2 + 0.25 * briefs[i].radius * briefs[i].radius);
                best_l = i;
                pick_g = g;
                acc += g;
                if (acc > pick_u) break;
            }
            if (best_l == NONE) return;
            Lamp l = lamps[best_l];
            float3 from = off_surface(h, ray.travelled, h.normal);
#if FINAL_RULES_TWO
            if (!any(l.across != 0.0))
            {
                float inv_pdf, end;
                float3 way = sphere_way(l, from, h.normal, even_here(pixel, PAIR_LAMP), inv_pdf, end);
                asked[first + frame.place_lamp] = { from, end, way, path };
                picks[at] = { best_l, inv_pdf * (gsum / (PI * max(pick_g, 1e-12))) };
                return;
            }
#endif
            float3 to = l.place - from;
            float d = length(to);
            if (d < 1e-3) return;
            float share = (gsum / max(pick_g, 1e-12)) * (l.area / (PI * max(d * d, l.radius * l.radius)));
            asked[first + frame.place_lamp] = { from, max(d - l.radius, 1e-3), to / d, path };
            picks[at] = { best_l, share };
            return;
        }
        float wanted = even_here(pixel, PAIR_CHOICE).x * sum, own = 0.0;
        uint which = NONE, start = 0;
        for (uint g = 0; g * part < frame.clusters && before[g] <= wanted && before[g] < sum; g++) start = g;
        float passed = before[start];
        for (uint i = start * part; i < frame.clusters; i++)
        {
            float g = guess(clusters[i], h.place, h.normal, refl, calm_pick);
            if (g <= 0.0) continue;
            which = i;
            own = g;
            if (passed + g > wanted) break;
            passed += g;
        }
        if (which == NONE) return;
        Cluster c = clusters[which];
        float chance = own / sum, inside = 0.0;
        for (uint i = c.first; i < c.first + c.count; i++) inside += guess(briefs[i], h.place, h.normal, refl, calm_pick);
        // what is left of the number chooses in the cluster
        wanted = saturate((wanted - passed) / own) * inside;
        which = NONE;
        passed = 0.0;
        for (uint i = c.first; i < c.first + c.count; i++)
        {
            float g = guess(briefs[i], h.place, h.normal, refl, calm_pick);
            if (g <= 0.0) continue;
            which = i;
            own = g;
            passed += g;
            if (passed > wanted) break;
        }
        if (which == NONE) return;
        chance *= own / inside;
        Lamp l = lamps[which];
        float2 u = even_here(pixel, PAIR_LAMP);
        float3 from = off_surface(h, ray.travelled, h.normal), to;
        float share = 1.0 / (chance * PI);
        if (any(l.across != 0.0))
        {
            float3 n = normalize(cross(l.across, l.along));
            float beside = dot(n, from - l.place), side = beside < 0.0 ? -1.0 : 1.0;
            // a pane gives no light to its own face
            if (abs(beside) < l.thick + 0.003) return;
            float3 middle = l.place + n * (side * (l.thick + 0.002));
            Patch p = patch_of(l, middle, from);
            // a small far patch has no exact angle in 32 bits, and needs none
            if (p.angle > (calm_pick ? 0.002 : 0.02))
            {
                to = patch_point(p, u);
                share *= p.angle;
            }
            else
            {
                to = middle + l.across * (2.0 * u.x - 1.0) + l.along * (2.0 * u.y - 1.0) - from;
                float d2 = calm_pick ? max(dot(to, to), 0.04 * l.area) : dot(to, to);
                float jac = l.area * abs(dot(n, to)) / (d2 * sqrt(d2));
                if (calm_pick) jac = min(jac, 4.0 * max(p.angle, 1e-4));
                share *= jac;
            }
        }
        else
        {
#if FINAL_RULES_TWO
            float inv_pdf, end;
            float3 way = sphere_way(l, from, h.normal, u, inv_pdf, end);
            if (dot(h.normal, way) <= 0.0) return;
            asked[first + frame.place_lamp] = { from, end, way, path };
            picks[at] = { which, share * inv_pdf };
            return;
#else
            float3 a, b;
            frame_of(normalize(l.place - from), a, b);
            float2 d = l.radius * on_disc(u);
            to = l.place + a * d.x + b * d.y - from;
            if (calm_pick)
            {
                float d2 = max(dot(to, to), l.radius * l.radius);
                share *= min(l.area / d2, 2.0 * PI);
            }
            else share *= l.area / dot(to, to);
#endif
        }
        float d = length(to);
        if (d < 1e-3 || dot(h.normal, to) <= 0.0) return;
        asked[first + frame.place_lamp] = { from, d, to / d, path };
        picks[at] = { which, share };
    }
}

// The answer is known: a ray that is blocked is not there, one that is free meets nothing on so short a way.
void known(uint place, uint lit)
{
    if (asked[place].farthest > 0.0) asked[place].farthest = lit != 0 ? 1e-30 : 0.0;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    ask(id);
    uint at = index_of(id.xy), first = at * frame.places;
    if (frame.bounce > 0 || frame.memory != MEMORY_READ || rays[at].farthest <= 0.0 || !is_water(remembered(at))) return;
    uint lit = memory[at].light.z;
    if (frame.place_key != NONE) known(first + frame.place_key, lit & LIT_KEY);
    if (frame.place_rim != NONE) known(first + frame.place_rim, lit & LIT_RIM);
    if (frame.place_spot != NONE) known(first + frame.place_spot, lit & LIT_SPOT);
    // the fog takes this one from the memory by itself
    if (frame.place_beam != NONE) asked[first + frame.place_beam].farthest = 0.0;
    if (frame.place_shaft != NONE) asked[first + frame.place_shaft].farthest = 0.0;
    if (frame.place_lamp != NONE)
    {
        // a ray of length 0 is free, and without a lamp nobody asks for it
        asked[first + frame.place_lamp].farthest = 0.0;
        if ((lit & LIT_LAMP) == 0) picks[at].lamp = NONE;
    }
}
