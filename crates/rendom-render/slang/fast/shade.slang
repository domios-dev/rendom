// Single-pass fused stylized shading + 1-ray hardware VK_KHR_ray_query shadows +
// deterministic active lamps + 1-ray bounce/spill probe + sky + drifting air.fog.
#include "fog.slang"
#include "edges.slang"
#if MESHES
#include "receiver_faces.slang"
StructuredBuffer<uint> face_normals;
#if SKINS
#include "mesh_skin.slang"
#endif
#endif
#if FILM_LIGHT
#include "film_light.slang"
#endif
#if FILM_AIR
#include "film_air.slang"
#endif

#include "fast_shadows.slang"
#ifndef KEY_SHAFT_GRID
#define KEY_SHAFT_GRID 0
#endif
#if KEY_SHAFT_GRID
#include "shaft_columns.slang"
StructuredBuffer<ShaftColumn> shaft_columns;
#endif
#if WATER_REFLECTION
#include "water_reflection.slang"
#endif
#if SURFACE_BOUNCE
#include "bounce_samples.slang"
StructuredBuffer<BounceSample> bounce_columns;
#endif
#if COLD_COLUMNS
#include "cold_columns.slang"
StructuredBuffer<ColdColumn> cold_columns;

// Truncate each neighbour's optical depth before blending so a farther
// receiver cannot pull fog through a foreground step.
ColdColumn cold_for(uint2 pixel, float depth)
{
    uint2 size = cold_size();
    float2 at = (float2(pixel) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(at));
    float2 share = frac(at);
    float4 moment = float4(0.0);
    float weights = 0.0;
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(base + int2(dx, dy), int2(0), int2(size) - 1));
            ColdColumn column = cold_columns[p.y * size.x + p.x];
            float w = (dx == 0 ? 1.0 - share.x : share.x) * (dy == 0 ? 1.0 - share.y : share.y);
            float dz = (depth - column.slab.z) / (0.12 + 0.08 * min(depth, column.slab.z));
            w *= rcp(1.0 + dz * dz);
            float2 optical = w * cold_prefix(column, depth);
            moment += float4(optical, optical.x * float2(column.slab.x, min(depth, column.slab.y)));
            weights += w;
        }
    ColdColumn result = {};
    result.slab.xy = moment.zw / max(moment.x, 1e-8);
    result.slab.w = moment.x / max(weights, 1e-8);
    result.optical.x = moment.y / max(moment.x, 1e-8);
    return result;
}
#endif

static const float HALO_SIZES = 4.0;

StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<Shown> shown;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;
#if EDGE_PASS
StructuredBuffer<uint> edge_counter;
StructuredBuffer<uint> edge_pixels;
#endif
RWStructuredBuffer<float3> out_light;
#if !EDGE_PASS
RWStructuredBuffer<float> out_share;
#endif

#if MESHES
bool lodAccelHit(RaytracingAccelerationStructure accel, RayDesc ray, uint receiver, float local)
{
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, ray);
    q.Proceed();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    if (q.CommittedInstanceID() != receiver || q.CommittedTriangleFrontFace() || q.CommittedRayT() >= local)
        return true;

    // The simplified surface started just inside the original mesh. Keep
    // looking from the original ray origin so another caster still counts.
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> retry;
    retry.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, ray);
    while (retry.Proceed())
    {
        if (retry.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        if (retry.CandidateInstanceID() != receiver || retry.CandidateTriangleFrontFace() ||
            retry.CandidateTriangleRayT() >= local)
            retry.CommitNonOpaqueTriangleHit();
    }
    return retry.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float lodShadow(Hit hit, float3 way, float far, float local)
{
    float3 from = off_surface(hit, 0.0, way);
    RayDesc ray = {from, 0.0, way, far};
    if (sparams.has_flying != 0u && lodAccelHit(flying, ray, hit.row, local)) return 0.0;
    if (sparams.has_landed != 0u && lodAccelHit(landed, ray, hit.row, local)) return 0.0;
    if (sparams.planes != 0u && anyPlaneHit(from, way, far)) return 0.0;
    return 1.0;
}

// One for clear, zero for a cast shadow, or minus the distance to a local self-hit.
float sunBlocker(RaytracingAccelerationStructure accel, float3 origin, float3 way, uint row, uint at, float reach)
{
    RayDesc desc = {origin, 0.0, way, FARTHEST};
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    q.Proceed();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return 1.0;
    float distance = q.CommittedRayT();
    if (q.CommittedInstanceID() != row || distance >= reach) return 0.0;
#if SKINS
    // A front-face hit on another part is a caster. A back-face hit can be
    // the ray exiting the receiving shell through its lining.
    if (q.CommittedTriangleFrontFace() &&
        meshPartOf(row, q.CommittedPrimitiveIndex()) != meshPartOf(row, skins[at].x))
        return 0.0;
#endif
    return -distance;
}

float meshSunShadow(Hit h, float3 way, float size, uint at, uint packed_face)
{
    if (packed_face == LOD_RECEIVER_FACE)
    {
        // A simplified triangle can be farther inside a rough surface
        // than the ambient probe's offset. Test the original casters, skipping
        // only a back face of this instance within one pixel or eight cm.
        float local = min(0.08, frame.pixel * h.distance);
        return lodShadow(h, way, FARTHEST, local);
    }
    float3 from = off_surface(h, 0.0, way);
    if (packed_face == 0u) return traceShadow(from, way, FARTHEST);

    float3 face = unpack_normal(packed_face);
    float above = dot(face, way);
    float radius = radians(0.5 * size);
    float disagreement = dot(h.normal, way) - above;
    if (above >= 3.0 * radius || disagreement <= radius)
        return traceShadow(from, way, FARTHEST);

    // Narrow lights get a shorter reach. Even very wide lights leave distant
    // parts of a concave mesh free to cast shadows on each other.
    float reach = min(4.0 * radius, 0.28);
    float fly = sparams.has_flying != 0u ? sunBlocker(flying, from, way, h.row, at, reach) : 1.0;
    if (fly == 0.0) return 0.0;
    float land = sparams.has_landed != 0u ? sunBlocker(landed, from, way, h.row, at, reach) : 1.0;
    if (land == 0.0 || (sparams.planes != 0u && anyPlaneHit(from, way, FARTHEST))) return 0.0;
    float distance = -min(fly, land);
    if (distance < 0.0) return 1.0;

    // Keep the center ray for cast shadows. For a self-hit at the terminator, aim above
    // the face by at most the apparent light width, and fade in the recovered light.
    float bend = 1.0 - smoothstep(radius, 3.0 * radius, above);
    float3 raised = normalize(way + (2.0 * radius * bend) * face);
    float local = 1.0 - smoothstep(0.7 * reach, reach, distance);
    return traceShadow(from, raised, FARTHEST) * local * lerp(1.0, 0.9, bend);
}
#endif

float3 leavesLight(Hit h, Shown s, Skin k, float3 view, float lit, float3 way, uint index, float3 colour)
{
#if FILM_LIGHT
    Light l = { way, index, colour };
    return film_light(h, s.surface, view, lit, l, moment_here());
#else
    return lit > 0.0 ? surface_light(k, way, view) * colour : float3(0.0);
#endif
}

float mirrorShows(Far l, float roughness)
{
    return lerp(l.glint * l.glint * l.glint * l.glint, 1.0, smoothstep(0.25, 0.45, roughness));
}

float fromHere(float roughness) { return smoothstep(0.25, 0.45, roughness); }

float3 drawnLight(Far l, Skin k, float3 view, float3 way, float3 col_in, inout float3 colour)
{
    float nl = saturate(dot(k.normal, way));
    if (l.shape > 0.0) colour *= lerp(1.0, 0.8 * smoothstep(0.08, 0.42, nl) / max(nl, 0.02), l.shape);
    if (l.draw <= 0.0) return float3(0.0);
    float side = 1.0 - saturate(dot(k.normal, view));
    return col_in * (fromHere(k.roughness) * l.draw * smoothstep(1.0 - l.draw_wide, 1.0, side) * saturate(3.0 * nl)) * (0.25 + k.colour);
}

float3 edgeLight(Far l, Hit h, Skin k, float3 view, float pixel)
{
    if (l.edges <= 0.0 || l.strength <= 0.0 || h.row == NO_PIECE) return float3(0.0);
    // Final's shape table gives smooth meshes and letters two disjoint faces.
    // They have no block edge to paint across the surface.
    if (shape_at(h.row).y == 2u) return float3(0.0);
    PieceRest r = restOf(h.row);
    float3 p = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
    float3 half_size = 0.5 * r.full_size;
    float3 q = half_size - abs(p);
    uint face = q.x <= q.y && q.x <= q.z ? 0u : q.y <= q.z ? 1u : 2u;
    uint a = (face + 1u) % 3u, b = (face + 2u) % 3u;
    float wide = max(l.edge_wide, 1.2 * pixel), thin = l.edge_wide / wide;
    float worn = 0.55 + 0.9 * smooth_noise((h.pattern_point + h.pattern_offset) / 0.22, 941).height;
    float sum = 0.0;
    [unroll]
    for (uint i = 0; i < 2; i++)
    {
        uint side = i == 0 ? a : b;
        float far = max(q[side], 0.0);
        float3 beyond = float3(0.0);
        beyond[side] = p[side] < 0.0 ? -1.0 : 1.0;
        float line = 1.0 - smoothstep(0.35 * wide, wide, far);
        if (line <= 0.0) continue;
        beyond = rotate(h.turn, rotateBack(r.anchor_turn, beyond));
        sum = max(sum, line * smoothstep(-0.15, 0.75, dot(beyond, way_of(l))));
    }
    float to_light = dot(h.normal, way_of(l));
    float around = lerp(0.12, 1.0, smoothstep(-1.0, 0.1, to_light));
    sum *= (1.0 - smoothstep(0.1, 0.5, to_light)) * smoothstep(0.03, 0.22, dot(h.normal, view));
    return far_light(l, h.place) * (l.edges * thin * sum * around * around * saturate(worn) * fromHere(k.roughness)) * (0.25 + k.colour);
}

float3 fogShows(LookStage s, float3 p, float3 way, float body)
{
    float3 c = s.fog.colour + (sky_glow(s.sky, way) + moon_glow(s.moon, way)) * s.fog.glow;
    c += far_light(s.key, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.key))));
    c += far_light(s.rim, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.rim))));
    return c;
}

#if REFLECTED_LAYER_FOG
// A broad reflection high above a fog layer sees its lit top, even
// on an upward camera ray that has no fog in front of the surface.
float3 reflectedLayerFog(LookStage st, Hit h, Skin k, float3 view)
{
    Fog f = st.fog;
    float height = (h.place.z - f.floor) / f.height;
    float broad = fromHere(k.roughness) * smoothstep(4.0, 8.0, height);
    if (broad <= 0.0) return float3(0.0);

    // Represent the lower hemisphere at 30 degrees below the horizon.
    // Integrate the exponential layer and the constant part below its floor.
    const float fall = 0.5;
    float end = height - fall * f.far / f.height;
    float under = max(-end, 0.0);
    float layer = exp(-max(end, 0.0)) - exp(-height) + under;
    float depth = f.dense * f.height * layer / fall;
    float haze = f.haze * f.far;
    float body = depth / max(depth + haze, 1e-8);
    float3 way = normalize(float3(k.normal.xy, -fall));
    float3 light = fogShows(st, h.place, way, body);
    float3 reflectance = mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness);
    float lower = 0.5 * (1.0 - k.normal.z);
    return reflectance * light * (broad * lower * (1.0 - exp(-depth)));
}
#endif

float3 fogShines(LookStage s, float3 p, float3 way, float body)
{
    return moon_glow(s.moon, way) * s.fog.glow + fog_far(s.fog, s.key, p, way, body) + fog_far(s.fog, s.rim, p, way, body);
}

float fogHalo(Brief l, Fog f, float3 from, float3 way, float limit)
{
    float near = 0.0, far = limit;
    float3 to = l.place - from;
    float t = dot(to, way);
    float d2 = max(dot(to, to) - t * t, 0.0) + 0.3 * l.radius * l.radius;
    if (d2 > HALO_SIZES * HALO_SIZES * f.halo_size * f.halo_size) return 0.0;
    if (any(l.normal != 0.0))
    {
        float h = -dot(l.normal, to), v = dot(l.normal, way);
        if (h < 0.0) { h = -h; v = -v; }
        if (h + v * near <= 0.0) return 0.0;
        if (v < 0.0) far = min(far, -h / v);
    }
    if (near >= far) return 0.0;
    float d = sqrt(d2);
    float sum = (atan((far - t) / d) - atan((near - t) / d)) / d;
    float reach = d / f.halo_size;
    return sum * f.halo / (4.0 * PI) * exp(-reach * reach);
}

// Evaluates exact air.fog along the camera ray using stratified steps + 1-ray shaft shadow.
#if KEY_SHAFT_GRID
float shaft_hidden(uint2 pixel, float depth, uint owner)
{
    uint2 size = shaft_size();
    uint count = size.x * size.y;
    float2 at = (float2(pixel) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(at));
    float2 share = frac(at);
    float total = 0.0, weights = 0.0;
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(base + int2(dx, dy), int2(0), int2(size) - 1));
            ShaftColumn column = shaft_column_at(shaft_columns, p.y * size.x + p.x, count, depth, owner);
            float w = (dx == 0 ? 1.0 - share.x : share.x) * (dy == 0 ? 1.0 - share.y : share.y);
            w *= shaft_receiver_weight(column, depth, owner);
            total += w * shaft_at(column, depth);
            weights += w;
        }
    // At a silhouette the four interpolated columns can all describe the
    // background. Reach into the foreground before reusing those columns.
    if (weights < 0.1)
    {
        int2 center = int2(round(at));
        static const int2 cardinal[4] = {int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2)};
        [unroll]
        for (uint i = 0u; i < 4u; i++)
        {
            uint2 p = uint2(clamp(center + cardinal[i], int2(0), int2(size) - 1));
            ShaftColumn column = shaft_column_at(shaft_columns, p.y * size.x + p.x, count, depth, owner);
            float w = 0.25 * shaft_receiver_weight(column, depth, owner);
            total += w * shaft_at(column, depth);
            weights += w;
        }
    }
    return total / max(weights, 1e-8);
}
#endif

void applyFog(LookStage st, Ray ray, float hit_dist, uint object, uint2 pixel, inout float3 colour)
{
    Fog f = st.fog;
    float limit = hit_dist >= 0.0 ? min(hit_dist, f.far) : f.far;
    float low = 0.0, high = limit, top = fog_top(f);
    if (ray.way.z > 1e-6) high = min(high, (top - ray.from.z) / ray.way.z);
    else if (ray.way.z < -1e-6) low = max(low, (top - ray.from.z) / ray.way.z);
    else if (ray.from.z > top) high = 0.0;
#if FILM_AIR
    low = 0.0; high = limit;
#endif

    // Break up midpoint bands with a small, frame-independent shift. A full
    // cell of jitter puts visible grain into thin fog layers.
    float jitter = (unit(hash(pixel.x, pixel.y)) - 0.5) * 0.25;

    bool do_shafts = SHAFTS != 0 && frame.place_shaft != NONE && f.shafts > 0.0;
    bool key_grid = KEY_SHAFT_GRID != 0 && sparams.shaft_grid != 0u;
    uint steps = do_shafts ? 8u : 6u;
    Fog base_fog = f;
#if COLD_COLUMNS
    bool use_cold = f.cold > 0.0 && f.dense > 0.0;
    ColdColumn cold = {};
    if (use_cold)
    {
        cold = cold_for(pixel, limit);
        // Keep haze, bands and custom air in the existing ray integral.
        base_fog.cold = 0.0;
        base_fog.dense = 0.0;
    }
#endif
    bool stepped = high > low;
    uint cells = stepped ? steps + 2u : 1u;

    float3 sum = float3(0.0);
    float3 shone = float3(0.0);
    float taken = 0.0, before = 0.0, even_before = 0.0;

    for (uint i = 0; i < cells; i++)
    {
        float end = limit;
        if (stepped && i <= steps)
        {
            float x = float(i) / float(steps);
            end = low + (high - low) * x * sqrt(x);
        }
        if (end <= before) continue;
        float ev = fog_even(f, ray.from.z, ray.way.z, end);
        float depth = ev - even_before;
        float wide = end - before;
        float3 p = ray.from + ray.way * (before + 0.5 * wide);
        float profileLight = 1.0;
        if (stepped && i >= 1u && i <= steps)
        {
            float3 cell = ray.way * wide;
            float3 density_at = p + jitter * cell;
#if COLD_COLUMNS
            if (!use_cold || base_fog.bands > 0.0)
#endif
                depth = max(0.05 * depth, depth + fog_uneven(base_fog, density_at, frame.time, cell, profileLight) * wide);
#if FILM_AIR
            FilmMoment m = moment_here();
            Air own;
#if RENDOM_STEADY_FILM_AIR
            // A film with painted fog can ask for fixed three-point quadrature
            // in the custom air. Engine fog keeps its own sampling pattern.
            Air a = film_air(p - 0.3872983 * cell, m);
            Air b = film_air(p, m);
            Air c = film_air(p + 0.3872983 * cell, m);
            own.density = (5.0 * (max(a.density, 0.0) + max(c.density, 0.0)) + 8.0 * max(b.density, 0.0)) / 18.0;
            own.glow = (5.0 * (a.glow + c.glow) + 8.0 * b.glow) / 18.0;
#else
            if (wide > max(0.5, 2.0 * f.height))
            {
                // Film air can contain thin sheets with no engine footprint.
                // Average two samples in long cells before applying attenuation.
                Air a = film_air(density_at - 0.25 * cell, m);
                Air b = film_air(density_at + 0.25 * cell, m);
                own.density = 0.5 * (max(a.density, 0.0) + max(b.density, 0.0));
                own.glow = 0.5 * (a.glow + b.glow);
            }
            else own = film_air(density_at, m);
#endif
            float more = max(own.density, 0.0) * wide;
            sum += exp(-taken - 0.5 * more) * wide * own.glow;
            depth += more;
#endif
        }
#if COLD_COLUMNS
        if (use_cold)
        {
            float overlap = max(0.0, min(end, cold.slab.y) - max(before, cold.slab.x));
            float dense = cold.slab.w * overlap / max(cold.slab.y - cold.slab.x, 1e-6);
            depth += dense;
            profileLight = lerp(1.0, cold.optical.x, dense / max(depth, 1e-8));
        }
#endif
        float body = saturate(1.0 - f.haze * wide / max(depth, 1e-9));
        float3 shows = fogShows(st, p, ray.way, body) * profileLight;
        float weight = exp(-taken) * (1.0 - exp(-depth));
        if (do_shafts)
            shone += (key_grid ? fog_far(f, st.key, p, ray.way, body) : fogShines(st, p, ray.way, body)) * weight;
        sum += shows * weight;
        taken += depth;
        before = end;
        even_before = ev;
    }

    if (do_shafts && any(shone > 1e-6))
    {
#if KEY_SHAFT_GRID
        if (key_grid)
        {
            // Apply the visibility fraction to the full-resolution in-scatter.
            // Fully occluded cells then stay dark at either integration rate.
            float hidden = saturate(shaft_hidden(pixel, limit, shaft_owner(hit_dist, object, f.far)));
            sum = max(sum - shone * hidden * min(f.shafts, 1.0), 0.0);
        }
        else
#endif
        {
            // Legacy shafts for scenes without an active key-light column grid.
            float3 hidden_acc = float3(0.0);
#if EDGE_PASS
            const uint shaft_taps = 1u;
            float us[2] = { 0.50, 0.50 };
#else
            const uint shaft_taps = 2u;
            float us[2] = { 0.30, 0.70 };
#endif
            [unroll]
            for (uint st_i = 0; st_i < shaft_taps; st_i++)
            {
                Shaft sh = shaft_of(st, ray.from, ray.way, limit, us[st_i], 0.5, float2(0.0, 0.0));
                if (sh.t >= 0.0)
                {
                    float shaft_lit = traceShadow(ray.from + ray.way * sh.t, sh.to_light, FARTHEST);
                    if (shaft_lit < 0.5)
                        hidden_acc += min(sh.takes * (1.0 - exp(-taken)), shone * min(f.shafts, 1.0));
                }
            }
            sum = max(sum - hidden_acc / float(shaft_taps), 0.0);
        }
    }

    if (f.halo > 0.0)
    {
        for (uint c = 0; c < frame.clusters; c++)
        {
            Cluster k = clusters[c];
            if (k.bright <= 0.0) continue;
            float3 to = k.middle - ray.from;
            float t = dot(to, ray.way), wide = k.reach + HALO_SIZES * f.halo_size;
            if (dot(to, to) - t * t > wide * wide) continue;
            for (uint i = k.first; i < k.first + k.count; i++)
            {
                float glow = fogHalo(briefs[i], f, ray.from, ray.way, limit);
                if (glow > 0.0) sum += lamps[i].power * glow;
            }
        }
    }

    float left = exp(-taken);
    colour = sum + left * colour;
}

float3 skyProbe(LookStage st, Hit h, Skin k, uint2 pixel, uint packed_face)
{
    float3 t_a, t_b;
    frame_of(k.normal, t_a, t_b);
    float2 u = even(pixel, RANDOM_LOOK + PAIR_NEXT);
    float r = sqrt(u.x);
    float ang = TURN * u.y;
    float3 bdir = normalize(t_a * (r * cos(ang)) + t_b * (r * sin(ang)) + k.normal * sqrt(max(0.0, 1.0 - u.x)));
    float sky_vis;
#if MESHES
    if (packed_face == LOD_RECEIVER_FACE)
        sky_vis = lodShadow(h, bdir, 30.0, min(0.02, 0.5 * frame.pixel * h.distance));
    else
#endif
    sky_vis = traceShadow(off_surface(h, 0.0, bdir), bdir, 30.0);
    float3 amb_sky = sky_light(st.sky, bdir) + moon_glow(st.moon, bdir) + st.sky.fill * lerp(1.0, 0.5 + 0.5 * bdir.z, st.sky.fill_up);
    float3 bounce_spill = st.sky.fill * 0.25 + far_light(st.key, h.place) * 0.04;
    return lerp(bounce_spill, amb_sky, sky_vis);
}

#if SURFACE_BOUNCE
float4 surfaceBounceAt(uint2 pixel, Hit h)
{
    uint2 size = bounceSize();
    float2 at = (float2(pixel) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(at));
    float2 frac = at - floor(at);
    float4 sum = float4(0.0);
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(base + int2(dx, dy), int2(0), int2(size) - 1));
            BounceSample sample = bounce_columns[p.y * size.x + p.x];
            float w = bounceWeight(sample, h.object, h.distance, h.normal)
                * (dx == 0 ? 1.0 - frac.x : frac.x) * (dy == 0 ? 1.0 - frac.y : frac.y);
            sum += w * float4(sample.colour, 1.0);
        }
    return float4(sum.rgb / max(sum.w, 1e-6), smoothstep(0.03, 0.24, sum.w));
}
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#if EDGE_PASS
    if (id.x >= 512u) return;
    uint count = min(edge_counter[0], sparams.max_edges);
    uint at = id.y * 512u + id.x;
    if (at >= count) return;
    // The slot comes from an atomic append. Probe the image pixel, independent of append order.
    uint image_at = edge_pixels[at];
    uint y = image_at / frame.size.x;
    uint2 pixel = uint2(image_at - y * frame.size.x, y);
#else
    if (any(id.xy >= frame.size)) return;
    uint at = id.y * frame.size.x + id.x;
    uint2 pixel = id.xy;
#endif
    running = true;
    Ray ray = rays[at];
    Hit h = hits[at];
    LookStage st = stage[0];

    if (h.distance < 0.0)
    {
        float3 c = sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way) + moon_disc(st.moon, ray.way);
        if (sparams.foggy != 0u) applyFog(st, ray, -1.0, h.object, pixel, c);
        out_light[at] = c;
#if !EDGE_PASS
        out_share[at] = 0.0;
#endif
        return;
    }

    Shown s = shown[at];
    Skin k = skin_of(s);
    float3 view = -ray.way;
    float dim_scale = 1.0 - float(s.is_lamp >> DIM_AT) / 255.0;
    float3 sum = k.glow;
    float arrives = 0.0;
#if SURFACE_BOUNCE
    float key_facing = 0.0;
#endif

    bool has_albedo = any(k.colour > 1e-5) || any(k.mirror > 1e-5);
    Far far_lights[2] = { st.key, st.rim };
    uint packed_face = 0u;
#if MESHES
    packed_face = face_normals[at];
#endif

    // Edge light on box/stone edges.
    [unroll]
    for (uint i = 0; i < 2; i++)
        sum += edgeLight(far_lights[i], h, k, view, frame.pixel * h.distance);

    // Key and rim use a center shadow ray. The key can also probe a mesh terminator.
    [unroll]
    for (uint i = 0; i < 2; i++)
    {
        Far l = far_lights[i];
        if (l.strength <= 0.0) continue;
        float3 way = way_of(l);
        bool facing = dot(h.normal, way) > 0.0 && pool_of(l, h.place) > 0.0;
        if (!facing && !FILM_LIGHT) continue;
        if (!has_albedo && l.draw <= 0.0 && !FILM_LIGHT) continue;

        float lit = 0.0;
        if (facing)
        {
#if MESHES
            if (i == 0) lit = meshSunShadow(h, way, l.size, at, packed_face);
            else
#endif
            lit = traceShadow(off_surface(h, 0.0, way), way, FARTHEST);
        }
        float3 col = far_light(l, h.place);
#if SURFACE_BOUNCE
        if (i == 0u) key_facing = lit * saturate(dot(k.normal, way));
#endif
        arrives += lit * saturate(dot(k.normal, way)) * brightness(col);
        float3 line = drawnLight(l, k, view, way, col, col);
        float3 all = leavesLight(h, s, k, view, lit, way, i, col);
#if !FILM_LIGHT
        float shows = mirrorShows(l, k.roughness);
        if (shows < 1.0 && lit > 0.0)
        {
            Skin only = k;
            only.colour = float3(0.0);
            all = max(all - surface_light(only, way, view) * col * (1.0 - shows), 0.0);
        }
#endif
#if MESHES && !FILM_LIGHT
        all *= lit;
#endif
        sum += all + lit * line;
    }

    // Spot lights: deterministic evaluation with 1 RT shadow ray per facing active spot.
    if (frame.spots > 0u && (has_albedo || FILM_LIGHT))
    {
        for (uint i = 0; i < frame.spots; i++)
        {
            Spot sp = spots[i];
            if (sp.strength <= 0.0) continue;
            float3 col = spot_light(sp, h.place);
            if (!any(col > 1e-5)) continue;
            float3 from = off_surface(h, 0.0, h.normal);
            float3 to = sp.place - from;
            float d = length(to);
            if (d < 1e-3) continue;
            float3 way = to / d;
            if (dot(h.normal, way) <= 0.0 && !FILM_LIGHT) continue;
            float lit = dot(h.normal, way) > 0.0 ? traceShadow(from, way, max(d - sp.size, 1e-3)) : 0.0;
            arrives += lit * saturate(dot(k.normal, way)) * brightness(col);
            sum += leavesLight(h, s, k, view, lit, way, 2u + i, col);
        }
    }

    // Active small lamps (lanterns & glowing panes): deterministic noise-free evaluation!
    // Trace 1 RT shadow ray for the strongest contributing lamp (or up to 2 strongest lamps)
    // so lantern shadows over stairs stay crisp with zero Monte Carlo speckle.
    if (frame.lamps > 0u && (has_albedo || FILM_LIGHT))
    {
        uint max_direct = min(frame.lamps, 32u);
        uint best_idx = NONE;
        float best_score = 0.0;
        float3 from = off_surface(h, 0.0, h.normal);

        // First pass: find strongest lamp if > 4 lamps, else shadow-test each active lamp directly.
        if (max_direct <= 8u)
        {
            for (uint i = 0; i < max_direct; i++)
            {
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to = l.place - from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                float3 way = to / d;
                float nl = dot(h.normal, way);
                if (nl <= 0.0 && !FILM_LIGHT) continue;
                float3 col = l.power / (PI * max(d2, l.radius * l.radius + 1e-4));
                if (any(l.across != 0.0))
                {
                    float3 pn = normalize(cross(l.across, l.along));
                    col *= abs(dot(pn, way));
                }
                if (brightness(col) * max(nl, 0.0) < 1e-4) continue;
                float lit = nl > 0.0 ? traceShadow(from, way, max(d - l.radius, 1e-3)) : 0.0;
                arrives += lit * saturate(dot(k.normal, way)) * brightness(col);
                float3 all = leavesLight(h, s, k, view, lit, way, l.index, col);
                sum += max(all, 0.0);
            }
        }
        else
        {
            for (uint i = 0; i < max_direct; i++)
            {
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to = l.place - from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                float nl = dot(h.normal, to / d);
                if (nl <= 0.0) continue;
                float sc = brightness(l.power) * nl / max(d2, l.radius * l.radius + 1e-4);
                if (sc > best_score) { best_score = sc; best_idx = i; }
            }
            for (uint i = 0; i < max_direct; i++)
            {
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to = l.place - from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                float3 way = to / d;
                float nl = dot(h.normal, way);
                if (nl <= 0.0) continue;
                float3 col = l.power / (PI * max(d2, l.radius * l.radius + 1e-4));
                if (any(l.across != 0.0))
                {
                    float3 pn = normalize(cross(l.across, l.along));
                    col *= abs(dot(pn, way));
                }
                float lit = (i == best_idx) ? traceShadow(from, way, max(d - l.radius, 1e-3)) : 1.0;
                arrives += lit * saturate(dot(k.normal, way)) * brightness(col);
                sum += max(leavesLight(h, s, k, view, lit, way, l.index, col), 0.0);
            }
        }
    }

    // 1-ray lightweight bounce / colored sky-fill probe for non-flat diffuse surfaces.
    if (any(k.colour > 1e-3) && (frame.bounces > 0u || any(st.sky.fill > 1e-5) || any(st.sky.low > 1e-5)))
    {
        float4 indirect = float4(0.0);
#if SURFACE_BOUNCE
        // Keep painted highlights and strongly lit faces on their original
        // path. The sampled return fills the dark sides of those forms.
        float brightest = max(sum.r, max(sum.g, sum.b));
        if (sparams.surface_bounce != 0u && key_facing < 0.12 && brightest < 0.20 && k.normal.z < 0.84 &&
            (s.is_lamp & FAST_WATER) == 0u)
        {
            indirect = surfaceBounceAt(pixel, h);
            indirect.w *= (1.0 - smoothstep(0.02, 0.12, key_facing))
                * (1.0 - smoothstep(0.08, 0.20, brightest));
        }
#endif
        float3 environment = indirect.rgb;
        if (indirect.w < 1.0)
            environment = lerp(skyProbe(st, h, k, pixel, packed_face), environment, indirect.w);
        sum += k.colour * environment;
    }

#if REFLECTED_LAYER_FOG
    if (frame.bounces != 0u && st.fog.dense > 0.0 && st.fog.cold == 0.0 &&
        (s.is_lamp & FAST_WATER) == 0u && any(k.mirror > 1e-5))
        sum += reflectedLayerFog(st, h, k, view);
#endif

#if WATER_REFLECTION
    if ((s.is_lamp & FAST_WATER) != 0u && frame.bounces != 0u)
        sum += water_reflection(st, ray, h, k);
#endif
    sum *= dim_scale;

    if (sparams.foggy != 0u) applyFog(st, ray, h.distance, h.object, pixel, sum);

    out_light[at] = sum;
#if !EDGE_PASS
    out_share[at] = saturate(arrives / frame.strongest);
#endif
}
