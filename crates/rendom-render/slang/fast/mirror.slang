// One reflected segment, evaluated after surface shading and before bloom.
float pick(float roughness) { return smoothstep(0.25, 0.45, roughness); }

#if MIRROR_PICK_TABLE
StructuredBuffer<float> roughness;
RWStructuredBuffer<float> mixture;

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    mixture[id.x] = pick(roughness[id.x]);
}
#else
#define MIRROR_STAGE 1
#include "fog.slang"
#include "named.slang"
#include "fast_gbuf.slang"
#if FOLIAGE_COVERAGE
#include "foliage_coverage.slang"
ConstantBuffer<FoliageCam> foliage_cam;
Texture2D<float> foliage_depth;
#endif
#include "bounce_samples.slang"
#include "fast_shadows.slang"
#include "sky_probe.slang"
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Spot> spots;
#include "water_reflection.slang"
#include "screen.slang"
#include "fog_halo.slang"
#if FILM_LIGHT
#include "film_light.slang"
#endif
#if SKINS
#include "film_mesh.slang"
#endif
#if USE_LIGHT_GRID
#include "light_grid.slang"
#endif

StructuredBuffer<LookStage> stage;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Named> part_named;
#if MIRROR_WATER_HIT
StructuredBuffer<Water> waters;
#endif
#if MESHES
StructuredBuffer<uint> refl_normals;
StructuredBuffer<uint> face_normals;
StructuredBuffer<uint> edge_face_normals;
#if PATTERNS
StructuredBuffer<uint> mesh_pattern_first;
StructuredBuffer<float3> mesh_patterns;
static const uint NO_PATTERNS = 0xffffffffu;
#endif
#endif
StructuredBuffer<FastHit> hits;
StructuredBuffer<FastShown> shown;
StructuredBuffer<FastHit> edge_hits;
StructuredBuffer<FastShown> edge_shown;
StructuredBuffer<uint> edge_pixels;
StructuredBuffer<uint> msaa_meta;
StructuredBuffer<float> mirror_camera_air;
StructuredBuffer<float> mirror_edge_air;
StructuredBuffer<BounceSample> bounce_columns;
RWTexture2D<float4> mean_image;
RWStructuredBuffer<float3> linear_out;

#include "hit_material.slang"

struct MirrorHit
{
    Hit hit;
    uint triangle;
    float2 barycentric;
    float3 shading_normal;
};

MirrorHit closestMirror(RayDesc ray, Hit receiver)
{
    ReflectRawHit raw = {false, true, 0u, 0u, 0u, ray.TMax, float2(0.0)};
    float local = 0.0;
#if MESHES
    if (receiver.row != NO_PIECE && isMesh(receiver.row))
    {
        // The backface retry is limited to the launch offset projected along
        // the reflected ray. Front faces and other instances remain eligible.
        float gap = length(ray.Origin - receiver.place);
        float slope = max(abs(dot(receiver.normal, ray.Direction)), 0.15);
        local = max(localSelfSkip(receiver, ray.Direction, false), min(2.0 * gap / slope, 0.05 * receiver.distance));
    }
#endif
    if (sparams.has_landed != 0u) reflect_accel(landed, ray, true, MIRROR_MASK, receiver.row, local, raw);
    if (sparams.has_flying != 0u) reflect_accel(flying, ray, false, MIRROR_MASK, receiver.row, local, raw);
    if (sparams.has_unlit != 0u) reflect_accel(refl_unlit, ray, false, MIRROR_MASK, receiver.row, local, raw);

    MirrorHit result = {};
    Hit h = {};
    h.distance = ray.TMax;
    h.row = NO_PIECE;
    h.turn = float4(0, 0, 0, 1);
    if (raw.valid)
    {
        WaterReflectionHit old = {};
        reflect_accel_hit(raw.row, raw.triangle, raw.geom_idx, raw.ray_t, raw.uv, raw.at_rest, old);
        uint row = raw.row;
#if COPY_BITS
        if (copy_rest[row].first != NO_COPY)
        {
            uint body = raw.triangle / 12u;
#if MESHES
            if (mesh_of[copy_rest[row].first] != 0u) body = 0u;
#endif
            row = rowInCopy(row, body);
        }
#endif
        PieceRest r = restOf(row);
        h.place = ray.Origin + raw.ray_t * ray.Direction;
        h.distance = raw.ray_t;
        h.normal = old.normal;
        h.object = old.object;
        h.seed = old.seed;
        h.colour = old.colour;
        h.piece = r.id;
        h.row = row;
        PieceNow moment = refl_now[pieceRow(row)];
        if (raw.at_rest)
        {
            PieceRest base = rest[pieceRow(row)];
            moment.place = base.rest_place;
            moment.turn = base.rest_turn;
            moment.size = base.full_size;
        }
        reconstructPattern(h, moment);
        result.triangle = raw.triangle;
#if MESHES
        if (isMesh(row) && raw.geom_idx != 0u) result.triangle += meshOf(row).solid;
#endif
        result.barycentric = raw.uv;
    }

    for (uint i = 0u; i < sparams.planes; ++i)
    {
        PlaneRest plane = planes[i];
        if ((plane.seen & MIRROR_MASK & 15u) == 0u) continue;
        float3 origin = rotateBack(plane.turn, ray.Origin - plane.middle);
        float3 dir = rotateBack(plane.turn, ray.Direction);
        if (abs(dir.z) < 1e-8) continue;
        float distance = (0.5 * plane.size.z - origin.z) / dir.z;
        float3 local = origin + dir * distance;
        if (distance <= ray.TMin || distance >= h.distance || any(abs(local.xy) > 0.5 * plane.size.xy)) continue;
        h = {};
        h.place = ray.Origin + distance * ray.Direction;
        h.distance = distance;
        h.normal = rotate(plane.turn, float3(0, 0, 1));
        h.object = plane.object;
        h.seed = plane.object;
        h.row = NO_PIECE;
        h.colour = 1.0;
        h.turn = plane.turn;
        h.pattern_point = local;
    }
    if (dot(h.normal, ray.Direction) > 0.0) h.normal = -h.normal;
    result.hit = h;
    result.shading_normal = h.normal;
#if MESHES
    if (h.row != NO_PIECE && isMesh(h.row))
    {
        MeshRest m = meshOf(h.row);
        uint3 corners = refl_triangles[m.first_triangle + result.triangle];
        uint3 indices = m.first_corner + corners;
        float3 first = fastUnpackOct16(refl_normals[indices.x]);
        float3 second = fastUnpackOct16(refl_normals[indices.y]);
        float3 third = fastUnpackOct16(refl_normals[indices.z]);
        float2 uv = result.barycentric;
        PieceRest r = restOf(h.row);
        float3 m_size = r.full_size;
        if (!raw.at_rest)
        {
            PieceNow moment = refl_now[pieceRow(h.row)];
#if COPY_BITS
            if (!isInCopy(h.row))
#endif
                m_size = moment.size;
        }
        float3 scale = m.size / max(m_size, 1e-6);
        float3 local = normalize(first * scale) * (1.0 - uv.x - uv.y)
              + normalize(second * scale) * uv.x + normalize(third * scale) * uv.y;
        float4 body_turn = fastTurnAfter(h.turn, float4(-r.anchor_turn.xyz, r.anchor_turn.w));
        float3 normal = rotate(body_turn, normalize(local));
#if COPY_BITS
        if (isInCopy(h.row))
        {
            CopyRest copy = copy_rest[pieceRow(h.row)];
            PieceRest base = rest[pieceRow(h.row)];
            if (!raw.at_rest)
            {
                PieceNow moment = refl_now[pieceRow(h.row)];
                float3 grown = moment.size / max(base.full_size, 1e-6);
                normal = rotate(moment.turn, rotate(rest[storedRow(h.row)].rest_turn, normalize(local)) / max(grown, 1e-6));
            }
            normal.z -= dot(copy.lean, normal.xy);
            normal = normalize(normal);
        }
#endif
        if (dot(normal, h.normal) < 0.0) normal = -normal;
        result.shading_normal = face_eye(normal, -ray.Direction);
#if PATTERNS
        float3 baked;
        if (fastMeshPatternFromTri(h.row, corners, uv, baked)) result.hit.pattern_point = baked;
#endif
    }
#endif
    return result;
}

Shown mirrorMaterial(MirrorHit seen, float3 view, float footprint, float flat_pixel)
{
    Hit h = seen.hit;
    h.normal = seen.shading_normal;
    Shown s = {{h.colour, 0.65, h.normal, 0.0, float3(0), 0.04, 0.0}, 0u};
    Named n;
    if (frame.objects == 0u || !find(h.object, n)) return s;
#if SKINS
    if (n.parts != 0u && h.row != NO_PIECE && isMesh(h.row))
        n = part_named[n.parts - 1u + meshPartOf(h.row, seen.triangle)];
#endif
    if (n.family == PLAIN) s = hitPlain(h, refl_plain[n.slot]);
    else if (n.family == STONE) s = hitStone(h, footprint, refl_stone[n.slot]);
#if MIRROR_WATER_HIT
    else if (n.family == WATER) s = hitWater(h, footprint, waters[n.slot]);
#endif
    else if (n.family == METAL) s = hitMetal(h, footprint, refl_metal[n.slot]);
    else if (n.family == PANE) s = hitPane(h, footprint, refl_pane[n.slot]);
    else if (n.family == 1000u) s = hitScreen(h, view, flat_pixel, screens[n.slot]);
#if SKINS
    else if (n.family == 1001u && h.row != NO_PIECE && isMesh(h.row))
    {
        uint2 bary = uint2(round(saturate(seen.barycentric) * 65535.0));
        mesh_is_here(uint2(seen.triangle, bary.x | (bary.y << 16)), view, flat_pixel);
        s.surface = meshSurface(h);
        Mesh m = refl_mesh_look[n.slot];
        s.surface.colour = saturate(s.surface.colour * m.tint);
        s.surface.roughness = clamp(s.surface.roughness * m.roughness, 0.03, 1.0);
        s.surface.glow *= m.glow;
        s.surface.mirror = m.mirror;
        s.surface.chalk = m.chalk;
    }
#endif
    if (n.family == PLAIN || n.family == STONE || n.family == METAL || n.family == 1001u)
        snow_over(s, h, n.snow, footprint);
    s.surface.normal = face_eye(s.surface.normal, view);
    if (frame.unlit != 0u && (n.unlit != 0u || s.surface.roughness < A_MIRROR)) s.is_lamp |= RUNS;
    return fastUnpackShown(fastPackShown(s));
}

#if SOFT_SHADOWS
#include "area_visibility.slang"

float areaShadow(Hit h, uint2 pixel, uint slot, float3 from, float3 way, float end, float slope, uint packed_face)
{
    pixel.x = frame.size.x - 1u - pixel.x;
    const bool do_exact = true;
    const float contact = 0.0;
#include "hit_area.slang"
    return acc / float(taps);
}
#endif
#include "hit_lighting.slang"
#if USE_LIGHT_GRID
#include "hit_contact.slang"
#endif

float3 reflectedDiffuse(LookStage st, Hit h, Skin k)
{
    float3 from = off_surface(h, 0.0, h.normal);
    float3 to_sky = normalize(h.normal + float3(0, 0, 0.35));
#if TRACE_SURFACE_BOUNCE
    if (sparams.surface_bounce != 0u)
    {
        RayDesc ray = {from, 0.0, to_sky, 30.0};
        WaterReflectionHit hit = reflect_scene_bounce(ray, SHADOW_MASK, h.row, 0.0);
        if (hit.object != 0u) return bounceReturn(st, h, from, to_sky, hit, 19u);
        return bounceSky(st, to_sky);
    }
#endif
    float open = traceShadow(from, to_sky, 30.0);
    return open * (0.5 * ambientSky(st, k.normal) + 0.125 * st.sky.fill);
}

float3 reflectedLight(LookStage st, Hit h, Shown s, float3 view, uint2 pixel)
{
    Skin k = skin_of(s);
    float3 sum = k.glow;
    float arrives = 0.0, rim_arrives = 0.0;
    const bool need_rim_light = false;
#include "hit_emitters.slang"
    if (sparams.indirect != 0u && any(k.colour > 1e-3))
    {
#if USE_LIGHT_GRID
        float3 fill = lg_direct.coverage > 0.001
            ? ambientProbe(st, h, k, 0u, uint2(0), view)
            : reflectedDiffuse(st, h, k);
#else
        float3 fill = reflectedDiffuse(st, h, k);
#endif
        sum += shadeContact(k, fill);
    }
    return sum;
}

float3 mirrorSky(LookStage st, float3 way)
{
    return sky_light(st.sky, way) + moon_glow(st.moon, way) + moon_disc(st.moon, way);
}

float3 mirrorHaze(LookStage st, float3 from, float3 way, float distance, float3 colour)
{
    if (sparams.foggy == 0u) return colour;
    float span = min(distance, st.fog.far);
    float depth = fog_even(st.fog, from.z, way.z, span);
    float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
    colour = lerp(fog_shows(st, from + 0.5 * span * way, way, body), colour, exp(-depth));
    if (st.fog.halo > 0.0)
    {
        for (uint c = 0; c < frame.clusters; ++c)
        {
            Cluster group = clusters[c];
            float3 offset = group.middle - from;
            float along = dot(offset, way);
            float reach = group.reach + HALO_SIZES * st.fog.halo_size;
            if (group.bright <= 0.0 || dot(offset, offset) - along * along > reach * reach) continue;
            for (uint i = group.first; i < group.first + group.count; ++i)
                colour += lamps[i].power * fogHalo(briefs[i], st.fog, from, way, span, lamps[i].thick < 0.0);
        }
    }
    return colour;
}

float3 surroundings(LookStage st, Hit h, uint2 pixel, float3 from, float3 way, float roughness)
{
    float broad = pick(roughness);
    float3 sharp = 0.0;
    if (broad < 1.0)
    {
        RayDesc ray = {from, 0.0, way, FARTHEST};
        MirrorHit seen = closestMirror(ray, h);
        if (seen.hit.object == 0u)
            sharp = mirrorSky(st, way);
        else
        {
            float path = h.distance + seen.hit.distance;
            Hit receiver = seen.hit;
            receiver.normal = fastUnpackOct16(fastPackOct16(seen.shading_normal));
            receiver.colour = fastUnpackRgb10E2(fastPackRgb10E2(receiver.colour));
            seen.hit.colour = receiver.colour;
            seen.shading_normal = receiver.normal;
            float footprint = pixel_size(path, frame.pixel, dot(receiver.normal, -way));
            Shown material = mirrorMaterial(seen, -way, footprint, frame.pixel * path);
            sharp = reflectedLight(st, receiver, material, -way, pixel);
        }
        sharp = mirrorHaze(st, from, way, seen.hit.distance, sharp);
    }
    if (broad <= 0.0) return sharp;
    // Sample open sky only beyond geometry. A baked zone supplies room light.
    float3 up = normalize(h.normal + float3(0, 0, 0.65));
    float open = traceShadow(off_surface(h, 0.0, up), up, FARTHEST);
    float3 stand_in = open * (sky_light(st.sky, way) + st.sky.fill);
    if (sparams.indirect != 0u && open < 1.0)
    {
        uint2 cell = pixel / 4u;
        BounceSample room = bounce_columns[cell.y * bounceSize().x + cell.x];
        float3 relative = h.place - frame.eye;
        float agreement = bounceWeight(room.guide, receiverKey(h), h.distance, h.normal,
                                       pack_normal(h.normal), relative, dot(h.normal, relative));
        stand_in += (1.0 - open) * agreement * room.sky;
    }
#if USE_LIGHT_GRID
    LightGridSample zone = sampleLightGridSurface(h.place, way, -way);
    stand_in = lerp(stand_in, zone.irradiance, zone.coverage);
#endif
    return lerp(sharp, stand_in, broad);
}

float3 mirrorSample(LookStage st, uint2 pixel, FastHit hit, FastShown packed, Ray ray, uint face)
{
    if (hit.distance < 0.0 || frame.bounces == 0u) return 0.0;
    Shown shown = fastUnpackShown(packed);
    Skin k = skin_of(shown);
    bool clear = (shown.is_lamp & CLEAR_SCREEN) != 0u;
    if (!clear && all(k.mirror <= 0.0)) return 0.0;
    Hit h = fastUnpackHitBasic(hit);
#if MESHES
    if (face != 0u && face != 0x80000000u)
    {
        float3 normal = unpack_normal(face);
        h.normal = dot(normal, ray.way) > 0.0 ? -normal : normal;
    }
#endif
    float3 way = reflect(ray.way, k.normal);
    // Relief may send a ray into the receiver at grazing incidence. Fold
    // toward the geometric reflection before the ray crosses that horizon.
    float above = dot(way, h.normal);
    if (above < 0.02)
    {
        float3 geometric = reflect(ray.way, h.normal);
        way = normalize(lerp(geometric, way, smoothstep(-0.2, 0.02, above)));
        way = normalize(way + h.normal * max(0.001 - dot(way, h.normal), 0.0));
    }
    float3 weight = mirrored(k.mirror, saturate(dot(k.normal, -ray.way)), k.roughness);
    float transmit = clear ? float((shown.is_lamp >> DIM_AT) & 0xffu) / 255.0 : 0.0;
    uint segments = transmit > 0.0 ? 2u : 1u;
    float3 result = 0.0;
    // Keep reflection and transmission at one call site for the shared hit
    // shader. A normal mirror submits only its reflected segment.
    [loop]
    for (uint segment = 0u; segment < segments; ++segment)
    {
        bool straight = segment == 1u;
        float3 amount = straight ? transmit * (1.0 - weight) : weight;
        if (all(amount <= 0.0) || (!straight && dot(way, h.normal) <= 0.0)) continue;
        float3 origin;
        if (straight)
        {
            float thickness = 0.0;
            if (h.row != NO_PIECE)
            {
                float3 size = restOf(h.row).full_size;
                thickness = min(size.x, min(size.y, size.z));
            }
            float exit = thickness / max(abs(dot(ray.way, h.normal)), 0.15) + max(0.004, 2e-5 * h.distance);
            origin = h.place + ray.way * exit;
        }
        else origin = off_surface(h, 0.0, way);
        result += amount * surroundings(st, h, pixel, origin, straight ? ray.way : way, straight ? 0.0 : k.roughness);
    }
    if (!clear)
    {
        result *= 1.0 - float(shown.is_lamp >> DIM_AT) / 255.0;
    }
    return all(isfinite(result)) ? max(result, 0.0) : 0.0;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 pixel = id.xy;
    if (any(pixel >= frame.size)) return;
    running = true;
    uint at = index_of(pixel);
#if FOLIAGE_COVERAGE
    float leaf_depth = foliageViewDepth(foliage_depth.Load(int3(pixel, 0)), foliage_cam.z_near);
    FastHit primary = hits[at];
    if (leaf_depth < foliageSceneDepth(foliage_cam, primary.place, primary.distance)) return;
#endif
    uint meta = msaa_meta[at];
    LookStage st = stage[0];
    float3 sum = 0.0;
    uint count = max(1u, fastMsaaUniqueCount(meta));
    uint first_edge = fastMsaaEdgeBase(meta);
    uint3 edge_weights = uint3(fastMsaaWt1(meta), fastMsaaWt2(meta), fastMsaaWt3(meta));
    [loop]
    for (uint sample = 0; sample < count; ++sample)
    {
        FastHit hit;
        FastShown surface;
        Ray ray;
        float weight;
        float air;
        uint face = 0u;
        if (sample == 0u)
        {
            hit = hits[at];
            surface = shown[at];
            ray = fastPrimaryRay(pixel, meta);
            air = mirror_camera_air[at];
            weight = count > 1u ? float(fastMsaaWt0(meta)) : 1.0;
#if MESHES
            face = face_normals[at];
#endif
        }
        else
        {
            uint edge = first_edge + sample - 1u;
            uint2 edge_pixel;
            hit = edge_hits[edge];
            surface = edge_shown[edge];
            ray = fastEdgeRay(edge_pixels[edge], edge_pixel);
            air = mirror_edge_air[edge];
            weight = float(edge_weights[sample - 1u]);
#if MESHES
            face = edge_face_normals[edge];
#endif
        }
        sum += weight * (mirrorSample(st, pixel, hit, surface, ray, face) * air);
    }
    if (count > 1u) sum *= 0.25;
    bool debug = (sparams.edge_mode & 16u) != 0u;
    if (debug || any(sum > 0.0))
    {
        mean_image[pixel] = float4(debug ? sum : mean_image[pixel].rgb + sum, 1.0);
        if ((sparams.edge_mode & 1u) != 0u) linear_out[at] = debug ? sum : linear_out[at] + sum;
    }
}
#endif
