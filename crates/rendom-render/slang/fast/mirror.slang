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
#include "bounce_samples.slang"
#include "fast_shadows.slang"
#include "sky_probe.slang"
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Spot> spots;
#include "water_reflection.slang"
#include "screen.slang"
#include "fog_halo.slang"
#include "finite_lamp.slang"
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

struct MirrorHit
{
    Hit hit;
    uint triangle;
    float2 barycentric;
    float3 shading_normal;
};

MirrorHit closestMirror(RayDesc ray, uint receiver)
{
    ReflectRawHit raw = {false, true, 0u, 0u, 0u, ray.TMax, float2(0.0)};
    if (sparams.has_landed != 0u) reflect_accel(landed, ray, true, MIRROR_MASK, receiver, 0.0, raw);
    if (sparams.has_flying != 0u) reflect_accel(flying, ray, false, MIRROR_MASK, receiver, 0.0, raw);
    if (sparams.has_unlit != 0u) reflect_accel(refl_unlit, ray, false, MIRROR_MASK, receiver, 0.0, raw);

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
        h.turn = raw.at_rest ? r.rest_turn : refl_now[pieceRow(row)].turn;
        float3 centre = raw.at_rest ? r.rest_place : refl_now[pieceRow(row)].place;
#if COPY_BITS
        if (!raw.at_rest && isInCopy(row))
        {
            PieceRest body = scaledBody(rest[storedRow(row)], copy_rest[pieceRow(row)].scale);
            centre += leanBy(copy_rest[pieceRow(row)].lean, rotate(h.turn, body.rest_place));
            h.turn = turnOf(h.turn, body.rest_turn);
        }
#endif
        h.pattern_point = rotateBack(r.anchor_turn, rotateBack(h.turn, h.place - centre) - r.anchor_place);
        h.pattern_offset = r.pattern_offset;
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
        float3 local = first + uv.x * (second - first) + uv.y * (third - first);
        float3 scale = m.size / max(restOf(h.row).full_size, 1e-6);
        float3 normal = rotate(h.turn, normalize(local * scale));
        if (dot(normal, h.normal) < 0.0) normal = -normal;
        result.shading_normal = face_eye(normal, -ray.Direction);
    }
#endif
    return result;
}

Skin mirrorMaterial(MirrorHit seen, float3 view, float footprint)
{
    Hit h = seen.hit;
    h.normal = seen.shading_normal;
    Skin result = {h.normal, h.colour, float3(0.04), 0.65, 0.0, float3(0)};
    Named n;
    if (frame.objects == 0u || !find(h.object, n)) return result;
#if SKINS
    if (n.parts != 0u && h.row != NO_PIECE && isMesh(h.row))
        n = part_named[n.parts - 1u + meshPartOf(h.row, seen.triangle)];
#endif
    float3 own_normal = rotateBack(h.turn, h.normal);
    float3 point = h.pattern_point + h.pattern_offset;
    float3 local = h.pattern_point;
    if (h.row != NO_PIECE)
    {
        PieceRest r = restOf(h.row);
        local = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
    }
    if (n.family == PLAIN)
    {
        Plain p = refl_plain[n.slot];
        return skin_of({{p.colour * h.colour, p.roughness, h.normal, p.metal, p.glow, p.mirror, p.chalk}, 0u});
    }
    if (n.family == STONE)
    {
        float3 up = rotateBack(h.turn, float3(0, 0, 1));
        result = stone(point, own_normal, up, FARTHEST, footprint, h.seed, refl_stone[n.slot]);
        result.colour *= h.colour;
    }
#if MIRROR_WATER_HIT
    else if (n.family == WATER)
    {
        result = water(h.place.xy, time_here(), footprint, h.seed, waters[n.slot]);
        result.normal = face_eye(result.normal, view);
        return result;
    }
#endif
    else if (n.family == METAL)
    {
        result = metal(point, own_normal, footprint, h.seed, refl_metal[n.slot]);
    }
    else if (n.family == PANE)
    {
        result = pane(point, local, own_normal, footprint, h.seed, refl_pane[n.slot]);
        result.colour *= h.colour;
        result.glow *= h.colour;
    }
    else if (n.family == 1000u)
    {
        ScreenAt material = screens[n.slot];
        float3 rest_place = h.place;
        float3 rest_normal = h.normal;
        float3 rest_view = view;
        if (h.row != NO_PIECE)
        {
            PieceRest r = restOf(h.row);
            rest_place = r.rest_place + rotate(r.rest_turn, local);
            rest_normal = rotate(r.rest_turn, own_normal);
            rest_view = rotate(r.rest_turn, rotateBack(h.turn, view));
        }
        Surface s = screen(material, rest_place, rest_normal, rest_view, footprint);
        s.normal = h.normal;
        s.glow *= h.colour;
        return skin_of({s, 0u});
    }
#if SKINS
    else if (n.family == 1001u && h.row != NO_PIECE && isMesh(h.row))
    {
        uint2 bary = uint2(round(saturate(seen.barycentric) * 65535.0));
        mesh_is_here(uint2(seen.triangle, bary.x | (bary.y << 16)), view, footprint);
        Surface s = meshSurface(h);
        Mesh m = refl_mesh_look[n.slot];
        s.colour = saturate(s.colour * m.tint);
        s.roughness = clamp(s.roughness * m.roughness, 0.03, 1.0);
        s.glow *= m.glow;
        s.mirror = m.mirror;
        s.chalk = m.chalk;
        return skin_of({s, 0u});
    }
#endif
    else return result;
    result.normal = face_eye(rotate(h.turn, result.normal), view);
    return result;
}

float lampVisibility(float3 from, float3 offset, float3 way, float distance,
                     float radius, float3 across, float3 along)
{
    float end = max(distance - radius, 0.001);
    if (radius <= 0.001 || radius <= distance * frame.pixel)
        return traceShadow(from, way, end);

    // Sample the projected emitter across both axes. Ball taps terminate
    // on the near hemisphere, and pane taps terminate on the pane.
    bool ball = all(across == 0.0);
    if (ball)
    {
        frame_of(way, across, along);
        across *= radius;
        along *= radius;
    }
    float spread = ball ? 0.5 : 0.57735027;
    float near = ball ? radius * 0.70710678 : 0.0;
    float visible = 0.0;
    [loop]
    for (uint tap = 0u; tap < 4u; ++tap)
    {
        float2 sign = select((uint2(tap, tap >> 1u) & 1u) != 0u, float2(1.0), float2(-1.0));
        float3 to = offset + spread * (sign.x * across + sign.y * along) - near * way;
        float length_to = length(to);
        visible += traceShadow(from, to / max(length_to, 1e-6), max(length_to - 0.001, 0.0));
    }
    return visible * 0.25;
}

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

float3 reflectedLight(LookStage st, Hit h, Skin k, float3 view)
{
    float3 colour = k.glow;
    float3 from = off_surface(h, 0.0, h.normal);
#if USE_LIGHT_GRID
    LightGridSample zone = sampleLightGridSurface(h.place, k.normal, view);
#endif
    float3 key = way_of(st.key);
    if (st.key.strength > 0.0 && dot(k.normal, key) > 0.0)
        colour += far_light(st.key, h.place) * traceShadow(from, key, FARTHEST) * surface_light(k, key, view);
    for (uint i = 0; i < frame.spots; ++i)
    {
        Spot spot = spots[i];
        float3 offset = spot.place - from;
        float distance = length(offset);
        float3 way = offset / max(distance, 0.001);
        float3 incident = spot_light(spot, h.place);
        if (dot(k.normal, way) > 0.0 && any(incident > 0.0))
            colour += incident * lampVisibility(from, offset, way, distance, spot.size, 0.0, 0.0)
                * surface_light(finiteLampSkin(k, spot.size, distance), way, view);
    }
    for (uint i = 0; i < frame.lamps; ++i)
    {
        Lamp lamp = lamps[i];
        float3 offset = lamp.place - from;
        float squared = dot(offset, offset);
        float distance = sqrt(max(squared, 1e-6));
        float3 way = offset / distance;
        if (dot(k.normal, way) <= 0.0 || all(lamp.power <= 0.0)) continue;
        float emit = 1.0;
        if (any(lamp.across != 0.0))
        {
            float cos_panel = dot(normalize(cross(lamp.across, lamp.along)), -way);
            emit = lamp.thick < 0.0 ? max(cos_panel, 0.0) : abs(cos_panel);
        }
        float live = 1.0;
#if USE_LIGHT_GRID
        if (lgIsLampBaked(i)) live -= zone.coverage;
#endif
        float3 incident = live * emit * lamp.power / (PI * max(squared, lamp.radius * lamp.radius + 1e-4));
        if (any(incident > 0.0))
            colour += incident * lampVisibility(from, offset, way, distance, lamp.radius, lamp.across, lamp.along)
                * surface_light(finiteLampSkin(k, lamp.radius, distance), way, view);
    }
    if (all(k.colour <= 1e-5)) return colour;
#if USE_LIGHT_GRID
    if (zone.coverage >= 0.999) return colour + k.colour * zone.irradiance;
#endif
    float3 fill = reflectedDiffuse(st, h, k);
#if USE_LIGHT_GRID
    fill = lerp(fill, zone.irradiance, zone.coverage);
#endif
    return colour + k.colour * fill;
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
        MirrorHit seen = closestMirror(ray, h.row);
        if (seen.hit.object == 0u)
            sharp = mirrorSky(st, way);
        else
        {
            float footprint = pixel_size(h.distance + seen.hit.distance, frame.pixel, dot(seen.hit.normal, -way));
            Skin material = mirrorMaterial(seen, -way, footprint);
            sharp = reflectedLight(st, seen.hit, material, -way);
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
    float3 result = 0.0;
    if (any(weight > 0.0) && dot(way, h.normal) > 0.0)
        result = weight * surroundings(st, h, pixel, off_surface(h, 0.0, way), way, k.roughness);
    if (clear)
    {
        float transmit = float((shown.is_lamp >> DIM_AT) & 0xffu) / 255.0;
        if (transmit > 0.0)
        {
            float thickness = 0.0;
            if (h.row != NO_PIECE)
            {
                float3 size = restOf(h.row).full_size;
                thickness = min(size.x, min(size.y, size.z));
            }
            float exit = thickness / max(abs(dot(ray.way, h.normal)), 0.15) + max(0.004, 2e-5 * h.distance);
            result += transmit * (1.0 - weight) * surroundings(st, h, pixel, h.place + ray.way * exit, ray.way, 0.0);
        }
    }
    else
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
