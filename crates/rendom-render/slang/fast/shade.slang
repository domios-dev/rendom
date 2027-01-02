// Single-pass fused stylized shading + 1-ray hardware VK_KHR_ray_query shadows +
// deterministic active lamps + filtered indirect light + sky + drifting air.fog.
#include "fog.slang"
#include "edges.slang"
#include "screen_rim.slang"
#include "fast_gbuf.slang"
#if FOLIAGE_COVERAGE
#include "foliage_coverage.slang"
ConstantBuffer<FoliageCam> foliage_cam;
Texture2D<float> foliage_depth;
#endif
#if MESHES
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
#if POINTS && !EDGE_PASS
#include "grain.slang"
#endif
#include "sky_probe.slang"
#ifndef KEY_SHAFT_GRID
#define KEY_SHAFT_GRID 0
#endif
#if KEY_SHAFT_GRID
#include "shaft_columns.slang"
StructuredBuffer<ShaftColumn> shaft_columns;
#endif
#ifndef CLEAR_SCREEN_TRACE
#define CLEAR_SCREEN_TRACE 0
#endif
#if !RULES_TWO && !SHARP_MIRRORS && (WATER_REFLECTION || CLEAR_SCREEN_TRACE)
#include "water_reflection.slang"
#endif
#ifndef USE_LIGHT_GRID
#define USE_LIGHT_GRID 0
#endif
#if USE_LIGHT_GRID
#include "light_grid.slang"
#endif
StructuredBuffer<Spot> spots;
#include "froxel_read.slang"
bool hasFroxelAir() { return (sparams.edge_mode & 8u) != 0u; }
#include "bounce_samples.slang"
StructuredBuffer<BounceSample> bounce_columns;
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

#include "fog_halo.slang"

StructuredBuffer<FastHit> hits;
#if EDGE_PASS
StructuredBuffer<FastHit> primary_hits;
#endif
StructuredBuffer<FastShown> shown;
StructuredBuffer<PieceNow> now;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;

float3 screenRimFast(Far rim, Hit h, uint2 pixel, StructuredBuffer<FastHit> image_hits, uint surface_flags)
{
    Named receiver;
    if (frame.objects == 0 || !find(h.object, receiver) || receiver.mesh == 0) return float3(0.0);
    if (rim.screen_marked >= 0.5 && (surface_flags & RIM_MARKED) == 0u) return float3(0.0);
    float3 way = way_of(rim);
    if (rim.screen_aim > 0.0)
    {
        float3 to_aim = rim.aim - h.place;
        if (dot(to_aim, to_aim) > 1e-6)
            way = lerp(way, normalize(to_aim), rim.screen_aim);
    }
    float2 toward = float2(dot(way, normalize(frame.right)), -dot(way, normalize(frame.up)));
    if (dot(toward, toward) < 1e-4) return float3(0.0);
    toward = normalize(toward);
    float taper = 1.0;
    if (rim.screen_falloff > 0.0)
    {
        float2 normal = float2(dot(h.normal, normalize(frame.right)), -dot(h.normal, normalize(frame.up)));
        float facing = dot(normal, toward);
        taper = smoothstep(0.1 * rim.screen_falloff, 0.1 + 0.65 * rim.screen_falloff, facing);
        if (taper <= 0.0) return float3(0.0);
    }
    float limit = rim.screen_width + 1.0;
    int reach = int(ceil(limit));
    float coverage = 0.0;
    float3 forward = normalize(frame.middle);
    float depth = dot(h.place - frame.eye, forward);
    float clearance = max(rim.screen_depth_gap, 1.5 * frame.pixel * depth);
    for (int dy = -reach; dy <= reach; dy++)
    {
        for (int dx = -reach; dx <= reach; dx++)
        {
            int2 p = int2(pixel) + int2(dx, dy);
            float radius2 = float(dx * dx + dy * dy);
            if (radius2 == 0.0 || radius2 >= limit * limit || any(p < 0) || any(p >= int2(frame.size))) continue;
            FastHit other = image_hits[uint(p.y) * frame.size.x + uint(p.x)];
            bool background = other.distance < 0.0
                || (other.object != h.object && dot(other.place - frame.eye, forward) > depth + clearance);
            if (!background) continue;
            float side = smoothstep(0.2 * rim.screen_falloff, 0.4 + 0.35 * rim.screen_falloff,
                                    dot(float2(dx, dy) * rsqrt(radius2), toward));
            float dist = sqrt(radius2) - 0.5;
            float line = 1.0 - smoothstep(rim.screen_width - 0.5, rim.screen_width + 0.5, dist);
            coverage = max(coverage, side * line);
        }
    }
    return far_light(rim, h.place) * (coverage * taper);
}

#if SOFT_SHADOWS
#include "area_visibility.slang"
StructuredBuffer<AreaVisibility> area_visibility;

float areaShadow(Hit h, uint2 pixel, uint slot, float3 from, float3 way, float end, float slope, uint packed_face)
{
    uint2 size = areaGridSize();
    float2 at = areaGridPosition(pixel);
    int2 base = int2(floor(at));
    float2 share = frac(at);
    float3 point = h.place - frame.eye;
    uint packed = pack_normal(h.normal);
    float plane = dot(unpack_normal(packed), point);
    float lit = 0.0, weight = 0.0, near_blocker = 0.0;
    float pen_sum = 0.0, pen_weight = 0.0;
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 cell = uint2(clamp(base + int2(dx, dy), int2(0), int2(size) - 1));
            AreaVisibility sample = area_visibility[cell.y * size.x + cell.x];
            float w = areaReceiverWeight(sample.guide, h, point, packed, plane)
                * (dx == 0 ? 1.0 - share.x : share.x) * (dy == 0 ? 1.0 - share.y : share.y);
            lit += w * sample.lit[slot];
            weight += w;
            near_blocker += w * sample.near_blocker[slot];
            if (sample.penumbra[slot] > 0.0)
            {
                pen_sum += w * sample.penumbra[slot];
                pen_weight += w;
            }
        }
    // Thin pieces and the ground just behind a silhouette may have no
    // accepted neighbour. A centre-only fallback would flash a hard shadow there.
    bool miss_grid = weight < 1e-4;
    float visibility = miss_grid ? 0.0 : (lit / weight);
    float narrow = 0.0;
    if (!miss_grid)
    {
        if (visibility <= 0.001 && near_blocker <= 1e-4) return 0.0;
        if (visibility >= 0.999 && near_blocker <= 1e-4) return visibility;

        // Where the physical penumbra is narrower than the quarter-res filter footprint
        // (contact edges and modest suns), evaluate the exact cone at full resolution
        // along the shadow border so penumbra stays sharp at contact and grows with distance.
        float3 view = normalize(-point);
        float fx = screenForeshorten(h.normal, view, normalize(frame.right));
        float fy = screenForeshorten(h.normal, view, normalize(frame.up));
        float penumbra = (pen_weight > 0.0 ? pen_sum / pen_weight : 0.0) * min(fx, fy);
        narrow = 1.0 - smoothstep(2.2, 3.6, penumbra);
    }

    bool do_exact = miss_grid || narrow > 0.0;
    if (!do_exact && near_blocker <= 1e-4) return visibility;
    float contact = min(end, 0.15);

#include "hit_area.slang"
    if (do_exact)
    {
        float exact = acc / float(taps);
        return miss_grid ? exact : lerp(visibility, exact, narrow);
    }
    return min(visibility, 1.0 - acc / float(taps));
}
#endif

#include "hit_area_emitters.slang"

StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
#if SHARP_MIRRORS && !LIGHT_VIEW && !AREA_SAMPLE_PASS
RWStructuredBuffer<float> mirror_camera_air;
#endif
#if EDGE_PASS
StructuredBuffer<uint> edge_counter;
StructuredBuffer<uint> edge_pixels;
#if !AREA_SAMPLE_PASS
RWStructuredBuffer<float3> out_light;
#endif
#else
StructuredBuffer<uint> msaa_meta;
#if !AREA_SAMPLE_PASS
StructuredBuffer<float3> edge_light;
#if POINTS
StructuredBuffer<uint> dust_low;
StructuredBuffer<uint> dust_high;
#endif
RWTexture2D<float4> mean_image;
RWStructuredBuffer<float3> linear_out;
RWStructuredBuffer<float> out_share;
RWStructuredBuffer<float4> out_air;

void writePrimaryPixel(uint2 pixel, uint at, uint meta, float3 c)
{
    c = all(isfinite(c)) ? c : float3(0.0);
    uint unique_count = fastMsaaUniqueCount(meta);
    if (unique_count > 1u)
    {
        uint base = fastMsaaEdgeBase(meta);
        float3 acc = c * float(fastMsaaWt0(meta));
        acc += edge_light[base] * float(fastMsaaWt1(meta));
        if (unique_count > 2u) acc += edge_light[base + 1u] * float(fastMsaaWt2(meta));
        if (unique_count > 3u) acc += edge_light[base + 2u] * float(fastMsaaWt3(meta));
        c = acc * 0.25;
    }
#if POINTS
    for (uint i = 0u; i < 3u; i++)
        c[i] += light_of(dust_low[3 * at + i], dust_high[3 * at + i]);
#endif
    mean_image[pixel] = float4(c, 1.0);
    if ((sparams.edge_mode & 1u) != 0u) linear_out[at] = c;
}
#endif
#endif

#if MESHES
// One for clear, zero for a cast shadow, or minus the distance to a local self-hit.
float sunBlocker(RaytracingAccelerationStructure accel, float3 origin, float3 way, uint row, uint at, float reach)
{
    RayDesc desc = {origin, 0.0, way, FARTHEST};
    uint hit_inst = 0u;
    uint hit_prim = 0u;
    bool hit_front = false;
    float distance = FARTHEST;
    bool has_hit = false;
#if CUTS
    bool cheap = cheapLeafShadows();
    uint flags = (cheap && length(origin - frame.eye) > CUT_SHADOW_CAM_DIST)
        ? RAY_FLAG_FORCE_OPAQUE : RAY_FLAG_NONE;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, flags, SHADOW_MASK, desc);
    uint steps = 0u;
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        float rt = q.CandidateTriangleRayT();
        if ((cheap && (rt > CUT_SHADOW_RAY_DIST || steps >= CUT_SHADOW_MAX_STEPS)) ||
            cutThereRay(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics(), origin, way, rt, frame.pixel))
            q.CommitNonOpaqueTriangleHit();
        steps++;
    }
    has_hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (has_hit)
    {
        distance = q.CommittedRayT();
        hit_inst = q.CommittedInstanceID();
        hit_prim = q.CommittedPrimitiveIndex();
        hit_front = q.CommittedTriangleFrontFace();
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(accel, RAY_FLAG_NONE, SHADOW_MASK, desc);
    q.Proceed();
    has_hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (has_hit)
    {
        distance = q.CommittedRayT();
        hit_inst = q.CommittedInstanceID();
        hit_prim = q.CommittedPrimitiveIndex();
        hit_front = q.CommittedTriangleFrontFace();
    }
#endif
    if (!has_hit) return 1.0;
    if (hit_inst != pieceRow(row) || distance >= reach) return 0.0;
#if SKINS
    // A front-face hit on another part is a caster. A back-face hit can be
    // the ray exiting the receiving shell through its lining.
    if (hit_front &&
        meshPartOf(row, hit_prim) != meshPartOf(row, skins[at].x))
        return 0.0;
#endif
    return -distance;
}

// Prepares a mesh key-light shadow query so the caller can share one lodShadowFrom site.
// Returns 0 if already occluded, 1 if already clear, or 2 to trace (ray_way, local_skip, scale).
uint meshSunPrepare(Hit h, float3 from, float3 way, float size, uint at, uint packed_face,
                    out float3 ray_way, out float local_skip, out float scale)
{
    ray_way = way;
    local_skip = 0.0;
    scale = 1.0;
    bool is_lod = packed_face == LOD_RECEIVER_FACE;
    if (is_lod || packed_face == 0u)
    {
        // A simplified triangle can sit inside the original BLAS by up to the
        // LOD pixel error divided by grazing slope. Skip only back-face hits on
        // this instance within that error so real casters keep full shadows.
        float local_far = localSelfSkip(h, way, is_lod);
        if (is_lod || local_far > 0.0)
        {
            local_skip = local_far;
            return 2u;
        }
        return 2u;
    }
    float3 face = unpack_normal(packed_face);
    float above = dot(face, way);
    float radius = radians(0.5 * size);
    float disagreement = dot(h.normal, way) - above;
    if (above < 3.0 * radius && disagreement > radius)
    {
        // Narrow lights get a shorter reach. Even very wide lights leave distant
        // parts of a concave mesh free to cast shadows on each other.
        float reach = min(4.0 * radius, 0.28);
        float fly = sparams.has_flying != 0u ? sunBlocker(flying, from, way, h.row, at, reach) : 1.0;
        if (fly == 0.0) return 0u;
        float land = sparams.has_landed != 0u ? sunBlocker(landed, from, way, h.row, at, reach) : 1.0;
        if (land == 0.0 || (sparams.planes != 0u && anyPlaneHit(from, way, FARTHEST))) return 0u;
        float distance = -min(fly, land);
        if (distance < 0.0) return 1u;

        // Keep the center ray for cast shadows. For a self-hit at the terminator, aim above
        // the face by at most the apparent light width, and fade in the recovered light.
        float bend = 1.0 - smoothstep(radius, 3.0 * radius, above);
        ray_way = normalize(way + (2.0 * radius * bend) * face);
        float local = 1.0 - smoothstep(0.7 * reach, reach, distance);
        scale = local * lerp(1.0, 0.9, bend);
    }
    return 2u;
}
#endif

float shaftStrength(float part, float strong)
{
    return strong > 1.0 && part > 1e-4 ? 1.0 - pow(1.0 - part, strong) : part * min(strong, 1.0);
}

#include "hit_lighting.slang"
#include "fast_surface_dim.slang"

float3 fogShows(LookStage s, float3 p, float3 way, float body)
{
    float3 c = s.fog.colour + (sky_glow(s.sky, way) + moon_glow(s.moon, way)) * s.fog.glow;
    c += far_light(s.key, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.key))));
    if (!(s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5))
        c += far_light(s.rim, p) * (0.25 * body * s.fog.key * fog_phase(s.fog, dot(way, way_of(s.rim))));
    return c;
}

#if !RULES_TWO && !SHARP_MIRRORS && REFLECTED_LAYER_FOG
#define RULES1_FOG 1
#include "rules_1.slang"
#undef RULES1_FOG
#endif

float3 fogShines(LookStage s, float3 p, float3 way, float body)
{
    float3 rim = (s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5) ? float3(0.0) : fog_far(s.fog, s.rim, p, way, body);
    return moon_glow(s.moon, way) * s.fog.glow + fog_far(s.fog, s.key, p, way, body) + rim;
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

float4 applyFog(LookStage st, Ray ray, float hit_dist, uint object, uint2 pixel, inout float3 colour)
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
            sum = max(sum - shone * shaftStrength(hidden, f.shafts), 0.0);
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
            float3 hidden = hidden_acc / float(shaft_taps);
            float part = saturate(brightness(hidden) / max(brightness(shone), 1e-9));
            if (f.shafts > 1.0 && part > 1e-4)
                hidden *= shaftStrength(part, f.shafts) / part;
            sum = max(sum - hidden, 0.0);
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
                float glow = fogHalo(briefs[i], f, ray.from, ray.way, limit, lamps[i].thick < 0.0);
                if (glow > 0.0) sum += lamps[i].power * glow;
            }
        }
    }

    float left = exp(-taken);
    colour = sum + left * colour;
    return (all(isfinite(sum)) && isfinite(left)) ? float4(sum, left) : float4(0.0, 0.0, 0.0, 1.0);
}

void indirectAt(uint2 pixel, Hit h, out float3 sky, out float coverage)
{
    uint2 size = bounceSize();
    float2 at = (float2(pixel) + 0.5) * 0.25 - 0.5;
    int2 base = int2(floor(at));
    float2 share = frac(at);
    sky = float3(0.0);
    float3 loose_sky = float3(0.0);
    float weights = 0.0;
    float loose_weights = 0.0;
    uint packed = pack_normal(h.normal);
    float3 point = h.place - frame.eye;
    float plane = dot(unpack_normal(packed), point);
    float grazing = rcp(max(abs(dot(h.normal, normalize(-point))), 0.08));
    [unroll]
    for (int dy = 0; dy <= 1; dy++)
        [unroll]
        for (int dx = 0; dx <= 1; dx++)
        {
            uint2 p = uint2(clamp(base + int2(dx, dy), int2(0), int2(size) - 1));
            uint slot = p.y * size.x + p.x;
            uint rkey = receiverKey(h);
            BounceSample sample = bounce_columns[slot];
            float bilinear = (dx == 0 ? 1.0 - share.x : share.x) * (dy == 0 ? 1.0 - share.y : share.y);
            float w = bounceWeight(sample.guide, rkey, h.distance, h.normal, packed, point, plane)
                * bilinear;
            sky += w * sample.sky;
            weights += w;
            if (sample.guide.object == rkey)
            {
                float3 neighbour = unpack_normal(sample.guide.normal);
                float ndot = dot(neighbour, h.normal);
                float nd = smoothstep(0.35, 0.90, ndot);
                float sep = length(float2(4.0 * frame.pixel * h.distance, sample.guide.distance - h.distance));
                float curve = sep * (0.004 + 0.75 * sqrt(max(0.0, 1.0 - ndot * ndot)));
                float gap = abs(sample.guide.plane - dot(neighbour, point))
                    / (0.04 + 0.004 * h.distance + 2.0 * frame.pixel * h.distance * grazing + curve);
                float lw = nd * (1.0 - smoothstep(0.3, 1.0, gap)) * bilinear;
                loose_sky += lw * sample.sky;
                loose_weights += lw;
            }
        }
    float strict_cov = smoothstep(0.03, 0.24, weights);
    float loose_cov = smoothstep(0.03, 0.24, loose_weights);
    if (strict_cov >= loose_cov && weights >= 0.03)
    {
        sky /= weights;
        coverage = strict_cov;
    }
    else if (loose_weights >= 0.03)
    {
        float3 loose = loose_sky / loose_weights;
        sky = weights >= 0.03 ? lerp(loose, sky / weights, strict_cov) : loose;
        coverage = max(strict_cov, loose_cov);
    }
    else
    {
        sky = float3(0.0);
        coverage = 0.0;
    }
}

bool foliageCoversReceiver(uint2 pixel, uint at)
{
#if FOLIAGE_COVERAGE
    if ((sparams.edge_mode & FOLIAGE_COVERAGE_FLAG) != 0u)
    {
        float fol_d = foliageViewDepth(foliage_depth.Load(int3(pixel, 0)), foliage_cam.z_near);
        if (fol_d < 1e30)
        {
#if EDGE_PASS
            FastHit receiver = primary_hits[pixel.y * frame.size.x + pixel.x];
#else
            FastHit receiver = hits[at];
#endif
            return fol_d < foliageSceneDepth(foliage_cam, receiver.place, receiver.distance);
        }
    }
#endif
    return false;
}

#if AREA_SAMPLE_PASS
#include "receiver_area_pass.slang"
#else
#if SOFT_SHADOWS && SEPARATE_AREA
StructuredBuffer<float2> receiver_area;
#endif

#if EDGE_PASS
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count = min(edge_counter[0], sparams.max_edges);
    uint at = id.x;
    if (at >= count) return;
    uint2 pixel;
    Ray ray = fastEdgeRay(edge_pixels[at], pixel);
#else
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = id.y * frame.size.x + id.x;
    uint2 pixel = id.xy;
    uint meta = msaa_meta[at];
    Ray ray = fastPrimaryRay(pixel, meta);
#endif
    if (foliageCoversReceiver(pixel, at))
    {
        // The foliage composite replaces the entire pixel after MSAA resolve.
#if EDGE_PASS
        out_light[at] = float3(0.0);
#else
        mean_image[pixel] = float4(0.0);
#endif
        return;
    }
    running = true;
    LookStage st = stage[0];
    float hit_dist = hits[at].distance;
    bool is_sky = hit_dist < 0.0;
    float3 sum;
    float arrives = 0.0;
    float fog_dist = -1.0;
    uint fog_object = 0u;

    if (is_sky)
    {
        sum = sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way) + moon_disc(st.moon, ray.way);
    }
    else
    {
    Hit h = fastUnpackHitBasic(hits[at]);
    fog_dist = h.distance;
    fog_object = h.object;
    Shown s = fastUnpackShown(shown[at]);
#if LIGHT_VIEW
    // Keep the receiver's relief and the film's light transport; display it on matte grey.
    s.surface = { float3(0.18), 1.0, s.surface.normal, 0.0, float3(0.0), 0.0, 0.0 };
    h.colour = float3(1.0);
    s.is_lamp = 0u;
#endif
    Skin k = skin_of(s);
    float3 view = -ray.way;
#if !RULES_TWO && !SHARP_MIRRORS
    bool clear_screen = (s.is_lamp & CLEAR_SCREEN) != 0u;
#endif
    float dim_scale = fastSurfaceDim(s);
    sum = k.glow;
    bool need_rim_light = st.rim.screen_width > 0.0 && st.rim.strength > 0.0 && st.rim.screen_light > 0.0
        && (st.rim.screen_marked < 0.5 || (s.is_lamp & RIM_MARKED) != 0u);
    if (st.rim.screen_width > 0.0 && st.rim.strength > 0.0 && st.rim.screen_light <= 0.0)
    {
#if EDGE_PASS
        sum += screenRimFast(st.rim, h, pixel, primary_hits, s.is_lamp);
#else
        sum += screenRimFast(st.rim, h, pixel, hits, s.is_lamp);
#endif
    }
    float rim_arrives = 0.0;

#include "hit_emitters.slang"

    if (need_rim_light)
    {
        float rim_scale = screenRimScale(st.rim, rim_arrives, screenRimRef(st, spots, lamps));
        if (rim_scale > 0.0)
        {
#if EDGE_PASS
            sum += screenRimFast(st.rim, h, pixel, primary_hits, s.is_lamp) * rim_scale;
#else
            sum += screenRimFast(st.rim, h, pixel, hits, s.is_lamp) * rim_scale;
#endif
        }
    }

    if (sparams.indirect != 0u && any(k.colour > 1e-3))
    {
        float3 environment;
        float coverage;
        indirectAt(pixel, h, environment, coverage);
        if (coverage < 1.0)
        {
            // Thin surfaces can miss the quarter grid. Use the normal to
            // estimate sky fill, with a conservative share in a scene with casters.
            bool casters = sparams.has_landed != 0u || sparams.has_flying != 0u || sparams.planes != 0u;
            float3 fill = ambientSky(st, k.normal);
            if (casters)
            {
                float3 sky_dir = normalize(k.normal + float3(0.0, 0.0, 0.35));
                float sky_open = traceShadow(off_surface(h, 0.0, sky_dir), sky_dir, 30.0);
                fill = (0.5 * fill + 0.125 * st.sky.fill) * sky_open;
            }
#if USE_LIGHT_GRID
            if (lg_direct.coverage > 0.0)
            {
                fill = lerp(fill, lg_direct.irradiance, lg_direct.coverage);
            }
#endif
            environment = lerp(fill, environment, coverage);
        }
        sum += k.colour * environment;
    }

#if !RULES_TWO && !SHARP_MIRRORS
#define RULES1_APPLY 1
#include "rules_1.slang"
#undef RULES1_APPLY
#endif
    sum *= dim_scale;
    }

    float4 air_total = float4(0.0, 0.0, 0.0, 1.0);
#if SHARP_MIRRORS && !LIGHT_VIEW
    float mirror_air = 1.0;
#endif
    bool dense_legacy_fog = !is_sky && (st.fog.dense > 0.0 || st.fog.cold > 0.0);
    bool froxel_on = hasFroxelAir();
    if (sparams.foggy != 0u && (!froxel_on || froxel_params.global_fog == 0u))
    {
        float4 a0 = applyFog(st, ray, fog_dist, fog_object, pixel, sum);
        if (dense_legacy_fog) air_total = a0;
#if SHARP_MIRRORS && !LIGHT_VIEW
        mirror_air *= a0.a;
#endif
    }
    if (froxel_on)
    {
        // On sky pixels, painted styles paint discrete clouds, valley steam, and plumes from applyFroxelAir
        // while keeping their own painted sky gradient (not washed out by legacy global horizon haze).
        float4 a1 = applyFroxelAir(st, ray, fog_dist, pixel, sum);
        air_total = is_sky ? a1 : float4(air_total.rgb * a1.a + a1.rgb, air_total.a * a1.a);
#if SHARP_MIRRORS && !LIGHT_VIEW
        mirror_air *= a1.a;
#endif
    }

#if SHARP_MIRRORS && !LIGHT_VIEW
    mirror_camera_air[at] = mirror_air;
#endif
#if EDGE_PASS
    out_light[at] = all(isfinite(sum)) ? sum : float3(0.0);
#else
    writePrimaryPixel(pixel, at, meta, sum);
    if ((sparams.edge_mode & 2u) != 0u)
    {
        out_share[at] = (!is_sky && frame.strongest > 0.0) ? saturate(arrives / frame.strongest) : 0.0;
        out_air[at] = air_total;
    }
#endif
}

#endif // AREA_SAMPLE_PASS
