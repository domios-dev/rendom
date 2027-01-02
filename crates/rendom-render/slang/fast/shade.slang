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
#if WATER_REFLECTION || CLEAR_SCREEN_TRACE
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

static const float HALO_SIZES = 4.0;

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

    // Evaluate either the full-res exact cone (thin/narrow penumbra) or the short-range
    // contact penumbra in one shared 12-tap loop to keep driver inlining compact.
    float3 a, b;
    areaBasis(way, a, b);
    // Interleaved gradient spin breaks up fixed-tap banding along straight penumbras
    // while staying deterministic and static in screen space.
    float spin = do_exact ? frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715)))) : 0.0;
    float acc = 0.0;
    const uint taps = 12u;
    for (uint i = 0u; i < taps; ++i)
    {
        float2 disc = on_disc(float2((float(i) + 0.5) / float(taps), frac(float(i) * 0.618034 + spin)));
        float3 ray = way + slope * (disc.x * a + disc.y * b);
        float length_scale = length(ray);
        float3 dir = do_exact ? (ray / length_scale) : normalize(ray);
        float far = do_exact ? min(end * length_scale, FARTHEST) : contact;
#if MESHES
        float local_t = localSelfSkip(h, dir, packed_face == LOD_RECEIVER_FACE);
        float blocker = lodBlocker(h, from, dir, far, local_t, !do_exact, do_exact && local_t <= 0.0);
#else
        float blocker = do_exact
            ? (traceShadow(from, dir, far) < 0.5 ? 0.0 : far)
            : closestBlocker(from, dir, far);
#endif
        if (do_exact)
            acc += blocker >= far ? 1.0 : 0.0;
        else if (blocker < contact)
            acc += 1.0 - smoothstep(0.05, 0.15, blocker);
    }
    if (do_exact)
    {
        float exact = acc / float(taps);
        return miss_grid ? exact : lerp(visibility, exact, narrow);
    }
    return min(visibility, 1.0 - acc / float(taps));
}
#endif

float lampShadow(float3 from, float3 to, float3 way, float distance, Lamp lamp)
{
    bool soft = lamp.thick > 0.0 && !any(lamp.across != 0.0);
    // Fixed samples on a carried ball give a stable penumbra as it swings.
    // Test only up to the near surface, where the light begins.
    uint taps = soft ? 13u : 1u;
    float visibility = 0.0;
    for (uint i = 0u; i < taps; ++i)
    {
        float3 ray = way;
        float end = distance - lamp.radius;
        if (i > 0u)
        {
            uint k = i - 1u;
            uint axis = k / 4u;
            // Vertices of an icosahedron inscribed in the emitter.
            float3 offset = float3(0.0);
            offset[(axis + 1u) % 3u] = ((k & 1u) == 0u ? -0.4732 : 0.4732) * lamp.thick;
            offset[(axis + 2u) % 3u] = ((k & 2u) == 0u ? -0.7656 : 0.7656) * lamp.thick;
            float3 sample = to + offset;
            ray = dot(sample, sample) > 1e-8 ? normalize(sample) : way;
            float along = dot(to, ray);
            float3 across = cross(to, ray);
            float across2 = dot(across, across);
            end = along - sqrt(max(lamp.radius * lamp.radius - across2, 0.0));
        }
        visibility += traceShadow(from, ray, max(end, 1e-3));
    }
    return soft ? (visibility / 13.0) : visibility;
}
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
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

// Final deepens only partially shadowed air when the authored strength exceeds one.
float shaftStrength(float part, float strong)
{
    return strong > 1.0 && part > 1e-4 ? 1.0 - pow(1.0 - part, strong) : part * min(strong, 1.0);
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
    PieceNow pn = now[pieceRow(h.row)];
    h.pattern_offset = r.pattern_offset;
    {
        float4 t_a = pn.turn;
#if COPY_BITS
        if (isInCopy(h.row))
        {
            CopyRest ck = copy_rest[pieceRow(h.row)];
            PieceRest body = rest[storedRow(h.row)];
            t_a = turnOf(pn.turn, body.rest_turn);
            float3 m_grown = pn.size / max(rest[pieceRow(h.row)].full_size, float3(1e-8));
            float3 lp = rotateBack(body.rest_turn, rotateBack(pn.turn, leanBy(-ck.lean, h.place - pn.place)) / max(m_grown, float3(1e-8)) - body.rest_place * ck.scale);
            h.pattern_point = rotateBack(r.anchor_turn, lp - r.anchor_place);
        }
        else
#endif
        {
            float3 lp = rotateBack(pn.turn, h.place - pieceMiddle(r, pn)) / max(pn.size / max(r.full_size, float3(1e-8)), float3(1e-8));
            h.pattern_point = rotateBack(r.anchor_turn, lp - r.anchor_place);
        }
        h.turn = float4(t_a.w * r.anchor_turn.xyz + r.anchor_turn.w * t_a.xyz + cross(t_a.xyz, r.anchor_turn.xyz),
                        t_a.w * r.anchor_turn.w - dot(t_a.xyz, r.anchor_turn.xyz));
    }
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
    if (!(s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5))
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
    float3 rim = (s.rim.screen_width > 0.0 && s.rim.screen_marked >= 0.5) ? float3(0.0) : fog_far(s.fog, s.rim, p, way, body);
    return moon_glow(s.moon, way) * s.fog.glow + fog_far(s.fog, s.key, p, way, body) + rim;
}

float fogHalo(Brief l, Fog f, float3 from, float3 way, float limit, bool one_side)
{
    float near = 0.0, far = limit;
    float3 to = l.place - from;
    float t = dot(to, way);
    float d2 = max(dot(to, to) - t * t, 0.0) + 0.3 * l.radius * l.radius;
    if (d2 > HALO_SIZES * HALO_SIZES * f.halo_size * f.halo_size) return 0.0;
    if (any(l.normal != 0.0))
    {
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

#if SOFT_SHADOWS
float2 receiverAreaLight(Hit h, uint2 pixel, Skin k, float3 view, Far key,
                         bool has_albedo, bool need_rim_light, uint packed_face)
{
    bool want_lamps = frame.lamps > 0u && (has_albedo || need_rim_light || FILM_LIGHT ||
        any(mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness) > 1e-5));
    float3 lamp_from = off_surface(h, 0.0, h.normal);
    // Evaluate both soft-shadow emitter slots (key and/or small area lamps) at one shared
    // areaShadow call site so the driver only inlines the 12-tap cone loop once.
    float2 area_lit = float2(0.0);
    for (uint slot = 0u; slot < 2u; slot++)
    {
        uint who = slot == 0u ? sparams.soft_shadows.x : sparams.soft_shadows.y;
        if (who == NONE) continue;
        float3 af = float3(0.0);
        float3 aw = float3(0.0);
        float aend = 0.0;
        float aslope = 0.0;
        bool active = false;
        if (who == AREA_KEY)
        {
            Far l = key;
            if (l.strength > 0.0)
            {
                aw = way_of(l);
                bool facing = dot(h.normal, aw) > 0.0 && pool_of(l, h.place) > 0.0;
                if (facing && (has_albedo || l.draw > 0.0 || FILM_LIGHT))
                {
                    af = off_surface(h, 0.0, aw);
                    aend = FARTHEST;
                    aslope = tan(radians(0.5 * l.size));
                    active = true;
                }
            }
        }
        else if (want_lamps && frame.lamps <= 8u && who < frame.lamps)
        {
            float live_scale = 1.0;
#if USE_LIGHT_GRID
            if (lgIsLampBaked(who)) live_scale = 1.0 - sampleLightGridSurface(h.place, k.normal, view).coverage;
#endif
            Lamp l = lamps[who];
            if (live_scale > 1e-4 && any(l.power > 1e-5))
            {
                float3 to = l.place - lamp_from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                aw = to / d;
                float nl = dot(h.normal, aw);
                if (nl > 0.0)
                {
                    float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    bool emit_ok = true;
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -aw), 0.0) : abs(dot(pn, aw));
                        if (emit <= 0.0) emit_ok = false;
                        else col *= emit;
                    }
                    bool rim_nl = need_rim_light && nl > -0.85;
                    if (emit_ok && brightness(col) * (rim_nl ? 1.0 : max(nl, 0.0)) >= 1e-4)
                    {
                        af = lamp_from;
                        aend = d;
                        aslope = l.radius / d;
                        active = true;
                    }
                }
            }
        }
        if (active)
            area_lit[slot] = areaShadow(h, pixel, slot, af, aw, aend, aslope, packed_face);
    }
    return area_lit;
}
#endif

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
    bool clear_screen = (s.is_lamp & CLEAR_SCREEN) != 0u;
    float dim_scale = clear_screen ? 1.0 : (1.0 - float(s.is_lamp >> DIM_AT) / 255.0);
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

    bool has_albedo = any(k.colour > 1e-5) || any(k.mirror > 1e-5);
    Far far_lights[2] = { st.key, st.rim };
    if (st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5) far_lights[1].strength = 0.0;
    uint packed_face = 0u;
#if MESHES
    packed_face = face_normals[at];
#endif

    // Edge light on box/stone edges.
    [unroll]
    for (uint i = 0; i < 2; i++)
        sum += edgeLight(far_lights[i], h, k, view, frame.pixel * h.distance);

#if USE_LIGHT_GRID
    LightGridSample lg_direct = sampleLightGridSurface(h.place, k.normal, view);
#endif
    bool want_lamps = frame.lamps > 0u && (has_albedo || need_rim_light || FILM_LIGHT ||
        any(mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness) > 1e-5));
    float3 lamp_from = off_surface(h, 0.0, h.normal);

#if SOFT_SHADOWS
#if SEPARATE_AREA
    float2 area_lit = sparams.soft_shadows.x != NONE ? receiver_area[at] : float2(0.0);
#else
    float2 area_lit = receiverAreaLight(h, pixel, k, view, st.key, has_albedo, need_rim_light, packed_face);
#endif
#endif

    // Key and rim use a center shadow ray. The key can also probe a mesh terminator.
    for (uint i = 0; i < 2; i++)
    {
        Far l = far_lights[i];
        if (l.strength <= 0.0) continue;
        float3 way = way_of(l);
        bool facing = dot(h.normal, way) > 0.0 && pool_of(l, h.place) > 0.0;
        bool rim_facing = need_rim_light && i == 0u && dot(h.normal, way) > -0.85 && pool_of(l, h.place) > 0.0;
        if (!facing && !rim_facing && !FILM_LIGHT) continue;
        if (!has_albedo && l.draw <= 0.0 && !rim_facing && !FILM_LIGHT) continue;

        float lit = 0.0;
#if SOFT_SHADOWS
        uint slot = i == 0u ? areaSlot(AREA_KEY) : NONE;
#endif
        uint trace_status = 0u;
        float3 trace_origin = float3(0.0);
        float3 ray_way = way;
        float local_skip = 0.0;
        float shadow_scale = 1.0;
        if (facing)
        {
#if SOFT_SHADOWS
            if (slot != NONE)
                lit = area_lit[slot];
            else
#endif
            {
                trace_origin = off_surface(h, 0.0, way);
#if MESHES
                if (i == 0u)
                    trace_status = meshSunPrepare(h, trace_origin, way, l.size, at, packed_face, ray_way, local_skip, shadow_scale);
                else
#endif
                    trace_status = 2u;
            }
        }
        else if (rim_facing)
        {
            trace_origin = off_surface(h, 0.0, h.normal);
            trace_status = 2u;
        }
        if (trace_status == 1u) lit = 1.0;
        else if (trace_status == 2u)
        {
#if MESHES
            lit = lodShadowFrom(h, trace_origin, ray_way, FARTHEST, local_skip, local_skip <= 0.0) * shadow_scale;
#else
            lit = traceShadow(trace_origin, ray_way, FARTHEST) * shadow_scale;
#endif
        }
        if (hasFroxelAir() && i == 0u && lit > 0.0)
            lit *= airCloudShadow(h.place, way);
        float3 source = far_light(l, h.place);
        float3 col = source;
        float far_b = brightness(col);
        arrives += lit * saturate(dot(k.normal, way)) * far_b;
        if (i == 0u) rim_arrives += lit * far_b * lerp(0.55, 1.0, saturate(dot(h.normal, way)));
        if (!facing && !FILM_LIGHT) continue;
        float3 line = drawnLight(l, k, view, way, col, col);
        float3 all = leavesLight(h, s, k, view, lit, way, i, col);
#if !FILM_LIGHT
        float glint_roughness = (s.is_lamp & RUNS) != 0u ? min(k.roughness, 0.24) : k.roughness;
        float shows = mirrorShows(l, glint_roughness);
        // Final samples the authored light disc. Keep the centre estimate
        // for narrow lights and integrate specular when the disc spans the lobe.
        float disc = i == 0u && shows > 0.0
            ? smoothstep(0.25, 1.0, radians(l.size) / max(k.roughness * k.roughness, 1e-4))
            : 0.0;
        if (lit > 0.0 && (shows < 1.0 || disc > 0.0))
        {
            Skin only = k;
            only.colour = float3(0.0);
            float3 centre = surface_light(only, way, view) * col;
            all = max(all - centre * (1.0 - shows), 0.0);
            if (disc > 0.0)
            {
                float3 spread = 0.0;
                [unroll]
                for (uint j = 0u; j < 8u; j++)
                {
                    float angle = frac(float(j / 2u) * 0.381966 + 0.5 * float(j & 1u));
                    float3 tap = far_way(l, float2((float(j / 2u) + 0.5) * 0.25, angle));
                    float3 tap_colour = source;
                    drawnLight(l, k, view, tap, source, tap_colour);
                    spread += surface_light(only, tap, view) * tap_colour;
                }
                all = max(all + shows * disc * (spread * 0.125 - centre), 0.0);
            }
        }
#endif
#if MESHES && !FILM_LIGHT
        all *= lit;
#elif SOFT_SHADOWS && !FILM_LIGHT
        if (slot != NONE) all *= lit;
#endif
        sum += all + lit * line;
    }

    // Spot lights: deterministic evaluation with 1 RT shadow ray per facing active spot.
    if (frame.spots > 0u && (has_albedo || need_rim_light || FILM_LIGHT))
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
            float nl = dot(h.normal, way);
            if (nl <= 0.0 && !(need_rim_light && nl > -0.85) && !FILM_LIGHT) continue;
            float lit = (nl > 0.0 || (need_rim_light && nl > -0.85)) ? traceShadow(from, way, max(d - sp.size, 1e-3)) : 0.0;
            float spot_b = brightness(col);
            arrives += lit * saturate(dot(k.normal, way)) * spot_b;
            rim_arrives += lit * spot_b * lerp(0.55, 1.0, saturate(nl));
            if (has_albedo || FILM_LIGHT)
                sum += leavesLight(h, s, k, view, lit, way, 2u + i, col);
        }
    }

    // Active small lamps and glowing panes.
    // At some angles a black surface still reflects a lamp with zero base mirror.
    if (want_lamps)
    {
        uint max_direct = min(frame.lamps, 32u);
        uint best_idx = NONE;
        float best_score = 0.0;
        float3 from = lamp_from;
        bool direct_mode = frame.lamps <= 32u || frame.clusters == 0u;
        bool small_set = frame.lamps <= 8u;
        uint c_count = min(frame.clusters, 64u);
        uint top_c[4] = { NONE, NONE, NONE, NONE };
        uint shadow_lamps[8];
        uint shadow_slot_map[8] = { NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE };
        uint shadow_count = 0u;

        // Collect all lamps needing lampShadow (<= 8 small lamps, 1 best direct lamp, or <= 4 cluster reps)
        // so one shared lampShadow loop serves every lamp mode.
        if (direct_mode)
        {
            if (small_set)
            {
                for (uint i = 0u; i < max_direct; i++)
                {
                    float live_scale = 1.0;
#if USE_LIGHT_GRID
                    if (lgIsLampBaked(i))
                    {
                        live_scale = 1.0 - lg_direct.coverage;
                        if (live_scale <= 1e-4) continue;
                    }
#endif
                    Lamp l = lamps[i];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    bool rim_nl = need_rim_light && nl > -0.85;
                    if (nl <= 0.0 && !rim_nl) continue;
                    float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                        col *= emit;
                    }
                    if (brightness(col) * (rim_nl ? 1.0 : max(nl, 0.0)) < 1e-4) continue;
#if SOFT_SHADOWS
                    if (areaSlot(i) != NONE && nl > 0.0) continue;
#endif
                    shadow_slot_map[i] = shadow_count;
                    shadow_lamps[shadow_count++] = i;
                }
            }
            else
            {
                for (uint i = 0u; i < max_direct; i++)
                {
                    Lamp l = lamps[i];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    if (nl <= 0.0 && !(need_rim_light && nl > -0.85)) continue;
                    float emit = 1.0;
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                    }
                    float sc = brightness(l.power) * emit * max(nl, 0.1) / max(d2, l.radius * l.radius + 1e-4);
                    if (sc > best_score) { best_score = sc; best_idx = i; }
                }
                if (best_idx != NONE)
                {
                    shadow_lamps[0] = best_idx;
                    shadow_count = 1u;
                }
            }
        }
        else
        {
            float top_sc[4] = { 0.0, 0.0, 0.0, 0.0 };
            for (uint c = 0u; c < c_count; c++)
            {
                Cluster cl = clusters[c];
                if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                float3 to_c = cl.middle - from;
                float d2 = dot(to_c, to_c);
                float d = sqrt(max(d2, 1e-6));
                float nl_c = dot(h.normal, to_c / d);
                // Allow clusters whose bounding sphere overlaps the receiver's upper hemisphere.
                if (nl_c + cl.reach / max(d, 1e-4) <= 0.0 && !need_rim_light) continue;
                float sc = cl.bright * max(nl_c + 0.5 * cl.reach / max(d, 1e-4), 0.05) / max(d2, cl.reach * cl.reach + 0.04);
                if (sc > top_sc[3])
                {
                    uint ins = 3u;
                    while (ins > 0u && sc > top_sc[ins - 1u])
                    {
                        top_sc[ins] = top_sc[ins - 1u];
                        top_c[ins] = top_c[ins - 1u];
                        ins--;
                    }
                    top_sc[ins] = sc;
                    top_c[ins] = c;
                }
            }
            for (uint s_i = 0u; s_i < 4u; s_i++)
            {
                if (top_c[s_i] == NONE) break;
                Cluster cl = clusters[top_c[s_i]];
                uint rep = cl.first + (cl.count / 2u);
                Lamp rl = lamps[rep];
                float3 to = rl.place - from;
                float d = sqrt(max(dot(to, to), 1e-6));
                if (dot(h.normal, to / d) > -0.1)
                {
                    shadow_slot_map[s_i] = shadow_count;
                    shadow_lamps[shadow_count++] = rep;
                }
            }
        }

        float shadow_lit[8] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        for (uint si = 0u; si < shadow_count; si++)
        {
            Lamp sl = lamps[shadow_lamps[si]];
            float3 sto = sl.place - from;
            float sd = sqrt(max(dot(sto, sto), 1e-6));
            shadow_lit[si] = lampShadow(from, sto, sto / sd, sd, sl);
        }

        if (direct_mode)
        {
            for (uint i = 0u; i < max_direct; i++)
            {
                float live_scale = 1.0;
#if USE_LIGHT_GRID
                if (lgIsLampBaked(i))
                {
                    live_scale = 1.0 - lg_direct.coverage;
                    if (live_scale <= 1e-4) continue;
                }
#endif
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to = l.place - from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                float3 way = to / d;
                float nl = dot(h.normal, way);
                bool rim_nl = need_rim_light && nl > -0.85;
                if (nl <= 0.0 && !rim_nl && (!small_set || !FILM_LIGHT)) continue;
                float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                if (any(l.across != 0.0))
                {
                    float3 pn = normalize(cross(l.across, l.along));
                    float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                    if (emit <= 0.0) continue;
                    col *= emit;
                }
                float lamp_b = brightness(col);
                if (small_set && lamp_b * (rim_nl ? 1.0 : max(nl, 0.0)) < 1e-4) continue;
#if SOFT_SHADOWS
                uint slot = small_set ? areaSlot(i) : NONE;
#endif
                float lit = small_set ? 0.0 : 1.0;
                if (small_set)
                {
                    if (nl > 0.0 || rim_nl)
                    {
#if SOFT_SHADOWS
                        if (slot != NONE && nl > 0.0) lit = area_lit[slot];
                        else
#endif
                            lit = shadow_lit[shadow_slot_map[i]];
                    }
                }
                else if (i == best_idx)
                {
                    lit = shadow_lit[0];
                }
                arrives += lit * saturate(dot(k.normal, way)) * lamp_b;
                rim_arrives += lit * lamp_b * lerp(0.55, 1.0, saturate(nl));
                if (has_albedo || FILM_LIGHT)
                {
                    float3 all = leavesLight(h, s, k, view, lit, way, l.index, col);
#if SOFT_SHADOWS && !FILM_LIGHT
                    if (slot != NONE && nl > 0.0) all *= lit;
#endif
                    sum += max(all, 0.0);
                }
            }
        }
        else
        {
            // Cluster-driven shading for dense arrays & multi-cell screens (96+ cells):
            // cover 100% of clusters with strided cell samples and shadow-test the top 4 clusters.
            for (uint c = 0u; c < c_count; c++)
            {
                Cluster cl = clusters[c];
                if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                float3 to_c = cl.middle - from;
                float dc = sqrt(max(dot(to_c, to_c), 1e-6));
                if (dot(h.normal, to_c / dc) + cl.reach / max(dc, 1e-4) <= 0.0 && !need_rim_light) continue;
                float lit_c = 1.0;
                for (uint s_i = 0u; s_i < 4u; s_i++)
                {
                    if (top_c[s_i] == c)
                    {
                        uint sm = shadow_slot_map[s_i];
                        lit_c = sm != NONE ? shadow_lit[sm] : 1.0;
                        break;
                    }
                }
                uint step = max(1u, (cl.count + 3u) / 4u);
                uint sampled = (cl.count + step - 1u) / step;
                float weight = float(cl.count) / float(sampled);
                for (uint j = 0u; j < cl.count; j += step)
                {
                    Lamp l = lamps[cl.first + j];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    if (nl <= 0.0 && !(need_rim_light && nl > -0.85)) continue;
                    float3 col = (l.power * weight) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                        col *= emit;
                    }
                    float lamp_b = brightness(col);
                    arrives += lit_c * saturate(dot(k.normal, way)) * lamp_b;
                    rim_arrives += lit_c * lamp_b * lerp(0.55, 1.0, saturate(nl));
                    if (has_albedo || FILM_LIGHT)
                    {
                        // Widen GGX lobe to match represented area cell radius on smooth mirrors/floors.
                        Skin area_k = k;
                        float cell_r = l.radius * sqrt(weight);
                        area_k.roughness = saturate(max(k.roughness, atan(cell_r / max(d, 0.05)) * 0.65));
                        sum += max(leavesLight(h, s, area_k, view, lit_c, way, l.index, col), 0.0);
                    }
                }
            }
        }
    }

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

#if REFLECTED_LAYER_FOG
    if (frame.bounces != 0u && st.fog.dense > 0.0 && st.fog.cold == 0.0 &&
        (s.is_lamp & FAST_WATER) == 0u && any(k.mirror > 1e-5))
        sum += reflectedLayerFog(st, h, k, view);
#endif

#if WATER_REFLECTION
    if ((s.is_lamp & FAST_WATER) != 0u && frame.bounces != 0u)
        sum += water_reflection(st, ray, h, k);
#endif
#if CLEAR_SCREEN_TRACE
    if (clear_screen && frame.bounces != 0u)
    {
        float transmit = float((s.is_lamp >> DIM_AT) & 0xffu) / 255.0;
        float fres = mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness).x;
        // Subtle Fresnel environment sheen on the clear glass surface (direct sun/spot/lamp specular is already in `sum`).
        float3 rway = reflect(ray.way, k.normal);
        float3 rsky = sky_light(st.sky, rway) + moon_glow(st.moon, rway) + st.sky.fill;
        sum += fres * min(rsky, float3(st.sampling.dots));
        // Straight-through transmission past the glass slab into the room / fog behind (hardware FORCE_OPAQUE ray query).
        if (transmit > 1e-4)
        {
            float exit_dist = 0.002;
            if (h.row != NO_PIECE)
            {
                float3 sz = restOf(h.row).full_size;
                float thick = min(sz.x, min(sz.y, sz.z));
                exit_dist = thick / max(abs(dot(ray.way, h.normal)), 0.15) + max(0.004, 2e-5 * h.distance);
            }
            float3 bstart = h.place + ray.way * exit_dist;
            RayDesc bdesc = { bstart, 0.0, ray.way, FARTHEST };
            WaterReflectionHit bhit = reflect_scene(bdesc, MIRROR_MASK);
            float3 behind_col;
            float behind_dist;
            if (bhit.object == 0u)
            {
                behind_col = sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way) + moon_disc(st.moon, ray.way);
                behind_dist = -1.0;
            }
            else
            {
                behind_dist = bhit.distance;
                float3 bplace = bstart + ray.way * bhit.distance;
                float bfoot = frame.pixel * (h.distance + bhit.distance);
                float3 bcolour, bglow;
                float bdetail;
                reflected_material(bhit, bplace, bfoot, bcolour, bglow, bdetail);
                float3 bn = dot(ray.way, bhit.normal) > 0.0 ? -bhit.normal : bhit.normal;
                float3 babs = abs(bplace);
                float bgap = max(0.001 + 2e-6 * max(babs.x, max(babs.y, babs.z)), 0.1 * bfoot);
                float3 borig = bplace + bgap * bn;
                float3 blight = float3(0.0);
                // Ambient sky visibility (keeps closed rooms behind glass dark while outdoor fog/land stays lit).
                float3 sky_fill = ambientSky(st, bn);
                bool casters = sparams.has_landed != 0u || sparams.has_flying != 0u || sparams.planes != 0u;
                if (casters)
                {
                    float3 sdir = normalize(bn + float3(0.0, 0.0, 0.35));
                    float sopen = traceShadow(borig, sdir, 30.0);
                    sky_fill = (0.5 * sky_fill + 0.125 * st.sky.fill) * sopen;
                }
                blight += sky_fill;
                // Shadowed key light.
                if (st.key.strength > 0.0)
                {
                    float3 kway = way_of(st.key);
                    float knl = dot(bn, kway);
                    if (knl > 0.0 && pool_of(st.key, bplace) > 0.0)
                    {
                        float klit = traceShadow(borig, kway, FARTHEST);
                        blight += far_light(st.key, bplace) * (klit * knl);
                    }
                }
                // Shadowed spot lights (up to 4).
                for (uint si = 0u; si < min(frame.spots, 4u); si++)
                {
                    Spot sp = spots[si];
                    if (sp.strength <= 0.0) continue;
                    float3 scol = spot_light(sp, bplace);
                    if (!any(scol > 1e-5)) continue;
                    float3 sto = sp.place - borig;
                    float sd = length(sto);
                    if (sd < 1e-3) continue;
                    float3 sway = sto / sd;
                    float snl = dot(bn, sway);
                    if (snl <= 0.0) continue;
                    float slit = traceShadow(borig, sway, max(sd - sp.size, 1e-3));
                    blight += scol * (slit * snl);
                }
                // Screen & room lamps lighting the figure/room behind the clear glass (compact 1-rep-per-cluster).
                if (frame.lamps > 0u)
                {
                    if (frame.lamps <= 8u || frame.clusters == 0u)
                    {
                        uint cnt = min(frame.lamps, 8u);
                        for (uint li = 0u; li < cnt; li++)
                        {
                            Lamp l = lamps[li];
                            if (!any(l.power > 1e-5)) continue;
                            float3 lto = l.place - borig;
                            float ld2 = dot(lto, lto);
                            float ld = sqrt(max(ld2, 1e-6));
                            float3 lway = lto / ld;
                            float lnl = dot(bn, lway);
                            if (lnl <= 0.0) continue;
                            float3 lcol = l.power / (PI * max(ld2, l.radius * l.radius + 1e-4));
                            if (any(l.across != 0.0))
                            {
                                float3 pn = normalize(cross(l.across, l.along));
                                float emit = l.thick < 0.0 ? max(dot(pn, -lway), 0.0) : abs(dot(pn, lway));
                                if (emit <= 0.0) continue;
                                lcol *= emit;
                            }
                            blight += lcol * lnl;
                        }
                    }
                    else
                    {
                        uint c_count = min(frame.clusters, 16u);
                        for (uint c = 0u; c < c_count; c++)
                        {
                            Cluster cl = clusters[c];
                            if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                            float3 to_c = cl.middle - borig;
                            float d2 = dot(to_c, to_c);
                            float dc = sqrt(max(d2, 1e-6));
                            float3 lway = to_c / dc;
                            float lnl = dot(bn, lway);
                            if (lnl <= 0.0) continue;
                            Lamp l = lamps[cl.first + (cl.count >> 1u)];
                            float3 lcol = (l.power * float(cl.count)) / (PI * max(d2, cl.reach * cl.reach + 0.04));
                            if (any(l.across != 0.0))
                            {
                                float3 pn = normalize(cross(l.across, l.along));
                                float emit = l.thick < 0.0 ? max(dot(pn, -lway), 0.0) : abs(dot(pn, lway));
                                if (emit <= 0.0) continue;
                                lcol *= emit;
                            }
                            blight += lcol * lnl;
                        }
                    }
                }
                behind_col = bcolour * blight + bglow * bdetail;
            }
            // Analytical fog behind the clear window (fast closed form, no duplicate 96-brief halo loop).
            if (sparams.foggy != 0u && (!hasFroxelAir() || froxel_params.global_fog == 0u))
            {
                float span = behind_dist >= 0.0 ? min(behind_dist, st.fog.far) : st.fog.far;
                float depth = fog_even(st.fog, bstart.z, ray.way.z, span);
                float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
                float3 air = fog_shows(st, bstart + 0.5 * span * ray.way, ray.way, body);
                behind_col = lerp(air, behind_col, exp(-depth));
            }
            if (hasFroxelAir())
                applyFroxelAirBehind(st, ray, h.distance, behind_dist, pixel, behind_col);
            sum += behind_col * (transmit * (1.0 - fres));
        }
    }
#endif
    sum *= dim_scale;
    }

    float4 air_total = float4(0.0, 0.0, 0.0, 1.0);
    bool dense_legacy_fog = !is_sky && (st.fog.dense > 0.0 || st.fog.cold > 0.0);
    bool froxel_on = hasFroxelAir();
    if (sparams.foggy != 0u && (!froxel_on || froxel_params.global_fog == 0u))
    {
        float4 a0 = applyFog(st, ray, fog_dist, fog_object, pixel, sum);
        if (dense_legacy_fog) air_total = a0;
    }
    if (froxel_on)
    {
        // On sky pixels, painted styles paint discrete clouds, valley steam, and plumes from applyFroxelAir
        // while keeping their own painted sky gradient (not washed out by legacy global horizon haze).
        float4 a1 = applyFroxelAir(st, ray, fog_dist, pixel, sum);
        air_total = is_sky ? a1 : float4(air_total.rgb * a1.a + a1.rgb, air_total.a * a1.a);
    }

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
